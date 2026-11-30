# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What every pipeline job shares: the schema check, the pipeline lease and
the job's publication points.

The lease itself is :mod:`auto_ontology.store.lease`: one row in ``job_lease``,
taken with a token of its own, renewed from a background thread, expired by the
database's clock. A job killed with its pod stops renewing, so its lease
expires after :data:`LEASE_SECONDS` and the next run proceeds.

A job runs inside :func:`pipeline`, which yields its :class:`Run`. With the
ontology in RonDB the run holds the lease and nothing more: every write
commits as it is made, and the publication points do nothing. With the
ontology on relate (:func:`~auto_ontology._dal_switch.graph_mode`) the job is
a writer (:func:`pipeline_writer`, plan D15): it reads and writes a candidate
of the graph that nobody else sees, :meth:`Run.publish` makes what it holds
the next accepted generation, and :meth:`Run.discard` drops what was written
since the last publication, so the part a failed source or database wrote
never rides along with the next one.
"""

from __future__ import annotations

import logging
import shutil
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from auto_ontology._dal_switch import graph_mode
from auto_ontology.dal.schema_version import require_current_schema
from auto_ontology.store import lease as leases
from auto_ontology.store.errors import LeaseHeldError
from auto_ontology.store.garbage import GRAPH_RETENTION, Retention
from auto_ontology.store.lease import (
    LEASE_SECONDS,
    PIPELINE_LEASE,
    RENEW_SECONDS,
    Lease,
    default_holder,
)
from auto_ontology.store.lineage import Lineage
from auto_ontology.store.writer import Writer

logger = logging.getLogger(__name__)

WAIT_POLL_SECONDS = leases.POLL_SECONDS
#: Under a job's local directory: the head checked out to build the
#: project's copy from.
_COPY_SOURCE = "project-copy-source"

__all__ = [
    "LEASE_SECONDS",
    "PIPELINE_LEASE",
    "RENEW_SECONDS",
    "UNPUBLISHED",
    "WAIT_POLL_SECONDS",
    "JobStore",
    "LeaseHeldError",
    "Run",
    "acquire",
    "job_store",
    "pipeline",
    "pipeline_lease",
    "pipeline_writer",
    "release",
    "renew",
]

#: The acquisitions made through the holder-keyed calls below, which have no
#: lease object to hand back.
_acquired: dict[tuple[str, str], leases.Lease] = {}


def acquire(name: str, holder: str) -> bool:
    """Take the lease if it is free or expired; returns whether this call got it."""
    lease = leases.try_acquire(name, holder, LEASE_SECONDS)
    if lease is None:
        return False
    _acquired[(name, holder)] = lease
    return True


def renew(name: str, holder: str) -> bool:
    """Extend the lease ``holder`` took with :func:`acquire`; returns False
    when that acquisition no longer has it."""
    lease = _acquired.get((name, holder))
    return lease is not None and lease.renew()


def release(name: str, holder: str) -> None:
    lease = _acquired.pop((name, holder), None)
    if lease is not None:
        lease.release()


@contextmanager
def pipeline_lease(wait_seconds: float = 0) -> Iterator[None]:
    """Hold the pipeline lease for the block. Raises :class:`LeaseHeldError`
    when another holder still has it after ``wait_seconds``, and the schema
    error when the schema is behind."""
    require_current_schema()
    with leases.held(
        PIPELINE_LEASE,
        default_holder(),
        wait_seconds=wait_seconds,
        ttl_seconds=LEASE_SECONDS,
        renew_seconds=RENEW_SECONDS,
        poll_seconds=WAIT_POLL_SECONDS,
    ):
        yield


@dataclass(frozen=True)
class JobStore:
    """Where a job's writer works.

    ``base`` is the job's local directory, ``project_copies`` where the
    project's copies of the graph go, ``legacy_store`` where the earlier
    layout published its graph, and ``retention`` what the job's garbage
    collection keeps.
    """

    lineage: Lineage
    base: Path
    project_copies: Path
    legacy_store: Path
    lease_name: str = PIPELINE_LEASE
    retention: Retention = GRAPH_RETENTION


def job_store() -> JobStore:
    """The system's, as ``ontology.yaml`` places it
    (:mod:`auto_ontology.hopsworks.ontology_store`). Raises what
    :func:`~auto_ontology.hopsworks.config.load` and
    :func:`~auto_ontology.hopsworks.ontology_store.graph_lineage` raise."""
    from auto_ontology.hopsworks.config import graph_path, load
    from auto_ontology.hopsworks.ontology_store import (
        graph_lineage,
        job_base,
        project_copy_root,
    )

    config = load()
    return JobStore(
        lineage=graph_lineage(config),
        base=job_base(config),
        project_copies=project_copy_root(config),
        legacy_store=graph_path(),
    )


@contextmanager
def pipeline_writer(kind: str, wait_seconds: float = 0) -> Iterator[Writer]:
    """Hold the pipeline lease and a candidate of the system's graph
    (:func:`job_store`) for the block, bound as a job of ``kind``
    (:func:`auto_ontology.store.context.job`).

    On entry the graph is initialised when it is at generation 0, and the
    candidate gets the graph schema steps it lacks; a :meth:`Writer.reset
    <auto_ontology.store.writer.Writer.reset>` in the block has to be followed
    by :func:`~auto_ontology.store.graph_schema.migrate` again, which
    :meth:`Run.discard` does. The block publishes at its own points; what it
    has not published when it ends is discarded. However the block ends, the
    store's garbage is then collected under the lease and, once the lease is
    given up, the project's copy of the head is built when it is missing;
    neither fails the job.

    Raises the schema error when the RonDB schema is behind,
    :class:`LeaseHeldError` when another holder still has the lease after
    ``wait_seconds``, :class:`~auto_ontology.store.errors.LegacyStoreError`
    over a system built with the earlier layout, ``ValueError`` for a
    ``kind`` without a provenance source, and what the check-out raises.
    """
    from auto_ontology.store import context, graph_schema
    from auto_ontology.store.writer import first_start, writer

    require_current_schema()
    store = job_store()
    holder = default_holder()
    lease_options = {
        "holder": holder,
        "wait_seconds": wait_seconds,
        "poll_seconds": WAIT_POLL_SECONDS,
        "lease_name": store.lease_name,
    }
    first_start(
        store.lineage,
        store.base,
        graph_schema.initialise,
        legacy_store=store.legacy_store,
        **lease_options,
    )
    entered = False
    try:
        with writer(store.lineage, store.base, **lease_options) as job_writer:
            entered = True
            try:
                with context.job(job_writer, kind):
                    applied = graph_schema.migrate()
                    if applied:
                        logger.info("Applied the graph schema steps %s", applied)
                    yield job_writer
            finally:
                _collect_garbage(store, job_writer.lease)
    finally:
        if entered:
            _copy_for_project(store)


def _collect_garbage(store: JobStore, lease: Lease) -> None:
    from auto_ontology.store import garbage

    try:
        _, swept = garbage.collect(store.lineage, lease, store.retention)
    except Exception:
        logger.exception("Could not collect the garbage of the graph store")
        return
    if swept.deleted:
        logger.info(
            "Removed %d checkpoint(s) of the graph store past retention",
            len(swept.deleted),
        )


def _copy_for_project(store: JobStore) -> None:
    """Build the project's copy of the head, unless it has one (plan D16).
    Never raises: the copy is derived, and the next job builds it."""
    from auto_ontology.store import history, project_copy
    from auto_ontology.store.allowlist import ALLOWLIST
    from auto_ontology.store.checkout import checkout
    from auto_ontology.store.files import CHECKPOINT_PREFIX

    source = store.base / _COPY_SOURCE
    try:
        head = history.head(store.lineage.store)
        newest = project_copy.latest(store.project_copies)
        # Checked before the check-out, which downloads the whole head.
        if newest is not None and newest.name.removeprefix(
            CHECKPOINT_PREFIX
        ) >= project_copy.copy_name(head):
            return
        shutil.rmtree(source, ignore_errors=True)
        found = checkout(store.lineage, source)
        built = project_copy.publish(
            source,
            found.head,
            store.project_copies,
            ALLOWLIST,
            system=store.lineage.system,
            model=store.lineage.model,
            scratch=store.base,
        )
    except Exception:
        logger.exception("Could not build the project's copy of the graph")
        return
    finally:
        shutil.rmtree(source, ignore_errors=True)
    if built is not None:
        logger.info("Built the project's copy of the graph: %s", built)


class Run(Protocol):
    """A job's publication points (plan D15)."""

    #: Whether the job's writes reach readers only when it publishes: the
    #: ontology on relate. With it in RonDB every write is visible as it is
    #: made, and the graph job rebuilds the graph after the job.
    publishes: bool
    #: The generation this run last published; ``None`` before its first
    #: publication, and always with the ontology in RonDB.
    generation: int | None

    def publish(self, what: str) -> None:
        """Make what the job wrote since the last publication the next
        generation; ``what`` names it in the log. Raises what
        :meth:`Writer.publish <auto_ontology.store.writer.Writer.publish>`
        raises, after which the job has no candidate and has to end."""
        ...

    def discard(self, what: str) -> None:
        """Drop what the job wrote since the last publication, after the
        failure ``what`` names, and go on from that publication. Raises what
        :meth:`Writer.reset <auto_ontology.store.writer.Writer.reset>` and
        :func:`~auto_ontology.store.graph_schema.migrate` raise."""
        ...


class _Unpublished:
    publishes = False
    generation: int | None = None

    def publish(self, what: str) -> None:
        pass

    def discard(self, what: str) -> None:
        pass


#: The run of a job on RonDB, and the default where a run is optional.
UNPUBLISHED: Run = _Unpublished()


class _Publishing:
    publishes = True

    def __init__(self, job_writer: Writer) -> None:
        self._writer = job_writer
        self.generation: int | None = None

    def publish(self, what: str) -> None:
        head = self._writer.publish()
        self.generation = head.generation
        logger.info("Published %s as generation %d", what, head.generation)

    def discard(self, what: str) -> None:
        from auto_ontology.store import graph_schema

        logger.warning("Discarding what %s wrote since the last publication", what)
        self._writer.reset()
        graph_schema.migrate()


@contextmanager
def pipeline(kind: str, wait_seconds: float = 0) -> Iterator[Run]:
    """Run a job of ``kind`` for the block: as a writer
    (:func:`pipeline_writer`) with the ontology on relate, under
    :func:`pipeline_lease` with it in RonDB. Raises what they raise."""
    if graph_mode():
        with pipeline_writer(kind, wait_seconds) as job_writer:
            yield _Publishing(job_writer)
    else:
        with pipeline_lease(wait_seconds):
            yield UNPUBLISHED
