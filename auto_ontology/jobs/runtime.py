# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What every pipeline job shares: the schema check, the pipeline lease and
the job's publication points.

The lease itself is :mod:`auto_ontology.store.lease`: one row in ``job_lease``,
taken with a token of its own, renewed from a background thread, expired by the
database's clock. A job killed with its pod stops renewing, so its lease
expires after :data:`LEASE_SECONDS` and the next run proceeds.

A job runs inside :func:`pipeline`, which yields its :class:`Run`. The job
is a writer (:func:`pipeline_writer`, plan D15): it reads and writes a
candidate of the graph that nobody else sees, :meth:`Run.publish` makes what
it holds the next accepted generation, and :meth:`Run.discard` drops what was
written since the last publication, so the part a failed source or database
wrote never rides along with the next one.

Beside the graph's candidate it holds one of the vectors lineage
(:class:`JobVectors`, plan D17), under the same lease, bound with the graph
so that what the job writes refreshes its vectors as it goes
(:mod:`auto_ontology.vectors.bound`). At each publication point the graph is
published, the vectors recorded as built for that generation, and then
published; a discard resets both.
"""

from __future__ import annotations

import logging
import shutil
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from auto_ontology.dal.schema_version import require_current_schema
from auto_ontology.store import lease as leases
from auto_ontology.store.errors import LeaseHeldError
from auto_ontology.store.garbage import GRAPH_RETENTION, VECTORS_RETENTION, Retention
from auto_ontology.store.history import Head
from auto_ontology.store.lease import (
    LEASE_SECONDS,
    PIPELINE_LEASE,
    RENEW_SECONDS,
    Lease,
    default_holder,
)
from auto_ontology.store.lineage import Lineage
from auto_ontology.store.writer import Writer
from auto_ontology.vectors.bound import LocalVectors
from auto_ontology.vectors.documents import EmbeddingSpace
from auto_ontology.vectors.reconcile import Embedder
from auto_ontology.vectors.store import StaleGraphError, VectorsStore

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
    "JobVectors",
    "LeaseHeldError",
    "Run",
    "VectorsLineage",
    "acquire",
    "job_store",
    "pipeline",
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


@dataclass(frozen=True)
class VectorsLineage:
    """The vectors lineage a job writes beside the graph's: in ``space``,
    embedding with ``embed``."""

    lineage: Lineage
    space: EmbeddingSpace
    embed: Embedder
    retention: Retention = VECTORS_RETENTION


@dataclass(frozen=True)
class JobStore:
    """Where a job's writer works.

    ``base`` is the job's local directory, ``project_copies`` where the
    project's copies of the graph go, ``legacy_store`` where the earlier
    layout published its graph, ``retention`` what the job's garbage
    collection keeps, and ``vectors`` the vectors lineage, without which the
    job keeps no vectors.
    """

    lineage: Lineage
    base: Path
    project_copies: Path
    legacy_store: Path
    lease_name: str = PIPELINE_LEASE
    retention: Retention = GRAPH_RETENTION
    vectors: VectorsLineage | None = None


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
        vectors_lineage,
    )
    from auto_ontology.vectors.reconcile import passages

    config = load()
    space = EmbeddingSpace.current(config.embedding.dimension)
    return JobStore(
        lineage=graph_lineage(config),
        base=job_base(config),
        project_copies=project_copy_root(config),
        legacy_store=graph_path(),
        vectors=VectorsLineage(vectors_lineage(config), space, passages(space)),
    )


class JobVectors(LocalVectors):
    """A job's vectors: a candidate of the vectors lineage, checked out by
    ``writer``, which holds the graph writer's lease.

    Its methods other than those of :class:`LocalVectors` are the job's
    runtime's, called outside any transaction of either candidate.
    """

    def __init__(self, writer: Writer, space: EmbeddingSpace, embed: Embedder):
        super().__init__(VectorsStore.on(writer), embed, space)
        self.writer = writer

    def check_out(self, graph: Head) -> None:
        """Check the vectors head out again, in ``space``, and reconcile it
        with the bound graph, generation ``graph``, unless it was built for
        that generation: a writer starts from vectors that match its graph
        (plan D17). Raises what the check-out and the reconciliation raise,
        but not :class:`StaleGraphError`, which leaves the vectors behind."""
        self.writer.reset()
        self.store.forget()
        if self.store.prepare(self.space):
            logger.info("The vectors store was of another space: emptied")
        built = self.store.state().graph
        if built is not None and built.checkpoint == graph.id:
            self.behind = False
            return
        logger.info(
            "The vectors were built for graph generation %s, the graph is at %d: "
            "reconciling",
            None if built is None else built.generation,
            graph.generation,
        )
        try:
            found = self.reconcile(graph=graph)
        except StaleGraphError:
            logger.exception("The vectors are of a newer graph than the head")
            self.behind = True
            return
        logger.info("Reconciled the vectors at check-out: %s", found)

    def publish(self, graph: Head) -> None:
        """Record the vectors as built for ``graph``, unless a refresh left
        some behind, and publish them. Never raises: on a failure the
        candidate is checked out again and the vectors stay behind the
        graph, which the next writer reconciles."""
        try:
            if not self.behind:
                self.store.built_for(graph)
            head = self.writer.publish()
        except Exception:
            logger.exception(
                "Graph generation %d is published and its vectors are not; the "
                "next writer reconciles them",
                graph.generation,
            )
            self.behind = True
            try:
                self.writer.reset()
                self.store.forget()
                self.store.prepare(self.space)
            except Exception:
                logger.exception("Could not check the vectors out again")
            return
        logger.info(
            "Published the vectors as generation %d, built for graph generation %d%s",
            head.generation,
            graph.generation,
            " (behind it)" if self.behind else "",
        )


#: How long a job waits for the lease another job holds before it gives up.
#: Jobs start each other (ingest starts compile, a certification starts
#: resolve), so a job started while another runs waits for it to end.
JOB_LEASE_WAIT_SECONDS = 900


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

    With a vectors lineage (:attr:`JobStore.vectors`) the block also holds
    its :class:`JobVectors`, bound with the graph: generation 1 of the
    vectors lineage is published first when it has none, and the vectors are
    reconciled with the graph at check-out when they were built for another
    generation (:meth:`JobVectors.check_out`); their garbage is collected
    with the graph's.

    Raises the schema error when the RonDB schema is behind,
    :class:`LeaseHeldError` when another holder still has the lease after
    ``wait_seconds``, :class:`~auto_ontology.store.errors.LegacyStoreError`
    over a system built with the earlier layout, ``ValueError`` for a
    ``kind`` without a provenance source, and what the check-outs raise.
    """
    from auto_ontology.store import context, graph_schema
    from auto_ontology.store.writer import first_start, writer
    from auto_ontology.vectors import schema as vectors_schema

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
    if store.vectors is not None:
        first_start(
            store.vectors.lineage,
            store.base / _VECTORS,
            vectors_schema.initialise,
            **lease_options,
        )
    entered = False
    try:
        with writer(store.lineage, store.base, **lease_options) as job_writer:
            entered = True
            vectors = _job_vectors(store, job_writer)
            try:
                with context.job(job_writer, kind, vectors=vectors):
                    applied = graph_schema.migrate()
                    if applied:
                        logger.info("Applied the graph schema steps %s", applied)
                    if vectors is not None:
                        vectors.check_out(job_writer.head)
                    yield job_writer
            finally:
                if vectors is not None:
                    vectors.writer.close()
                _collect_garbage(store.lineage, job_writer.lease, store.retention)
                if store.vectors is not None:
                    _collect_garbage(
                        store.vectors.lineage, job_writer.lease, store.vectors.retention
                    )
    finally:
        if entered:
            _copy_for_project(store)


#: Under a job's local directory: the vectors' candidate.
_VECTORS = "vectors"


def _job_vectors(store: JobStore, job_writer: Writer) -> JobVectors | None:
    if store.vectors is None:
        return None
    return JobVectors(
        Writer(store.vectors.lineage, job_writer.lease, store.base / _VECTORS),
        store.vectors.space,
        store.vectors.embed,
    )


def _collect_garbage(lineage: Lineage, lease: Lease, retention: Retention) -> None:
    from auto_ontology.store import garbage

    try:
        _, swept = garbage.collect(lineage, lease, retention)
    except Exception:
        logger.exception("Could not collect the garbage of the %s store", lineage.store)
        return
    if swept.deleted:
        logger.info(
            "Removed %d checkpoint(s) of the %s store past retention",
            len(swept.deleted),
            lineage.store,
        )


def _copy_for_project(store: JobStore) -> None:
    """Build the project's copy of the head, unless it has one (plan D16),
    and remove the copies a reader must not take
    (:func:`~auto_ontology.store.project_copy.reconcile`). Never raises: the
    copy is derived, and the app or the next job builds it."""
    from auto_ontology.store import history, project_copy
    from auto_ontology.store.allowlist import ALLOWLIST
    from auto_ontology.store.checkout import checkout

    source = store.base / _COPY_SOURCE
    accepted = project_copy.accepted_in(store.lineage.store)
    root = store.project_copies
    try:
        head = history.head(store.lineage.store)
        # Checked before the check-out, which downloads the whole head.
        if project_copy.holds(root, head, accepted, ALLOWLIST.version):
            project_copy.reconcile(root, accepted, ALLOWLIST.version)
            return
        shutil.rmtree(source, ignore_errors=True)
        found = checkout(store.lineage, source)
        built = project_copy.publish(
            source,
            found.head,
            root,
            ALLOWLIST,
            system=store.lineage.system,
            model=store.lineage.model,
            accepted=accepted,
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

    #: Whether :meth:`publish` publishes: false only for :data:`UNPUBLISHED`.
    publishes: bool
    #: The graph generation this run last published; ``None`` before its
    #: first publication, and always for :data:`UNPUBLISHED`.
    generation: int | None

    def publish(self, what: str) -> None:
        """Make what the job wrote since the last publication the next
        generation, then publish the vectors built for it
        (:meth:`JobVectors.publish`); ``what`` names it in the log. Raises
        what :meth:`Writer.publish <auto_ontology.store.writer.Writer.publish>`
        raises for the graph, after which the job has no candidate and has to
        end."""
        ...

    def publish_vectors(self, what: str) -> None:
        """Publish the vectors alone, built for the graph generation the job
        holds, which it has not written since its last publication: the
        embed job's publication."""
        ...

    def discard(self, what: str) -> None:
        """Drop what the job wrote since the last publication, after the
        failure ``what`` names, and go on from that publication, the graph's
        and the vectors'. Raises what :meth:`Writer.reset
        <auto_ontology.store.writer.Writer.reset>` and
        :func:`~auto_ontology.store.graph_schema.migrate` raise."""
        ...


class _Unpublished:
    publishes = False
    generation: int | None = None

    def publish(self, what: str) -> None:
        pass

    def publish_vectors(self, what: str) -> None:
        pass

    def discard(self, what: str) -> None:
        pass


#: A run whose publication points do nothing, the default where a run is
#: optional: a pass run inside a job that publishes it as a whole.
UNPUBLISHED: Run = _Unpublished()


class _Publishing:
    publishes = True

    def __init__(self, job_writer: Writer, vectors: JobVectors | None) -> None:
        self._writer = job_writer
        self._vectors = vectors
        self.generation: int | None = None

    def publish(self, what: str) -> None:
        head = self._writer.publish()
        self.generation = head.generation
        logger.info("Published %s as generation %d", what, head.generation)
        if self._vectors is not None:
            self._vectors.publish(head)

    def publish_vectors(self, what: str) -> None:
        if self._vectors is not None and self._writer.head is not None:
            logger.info("Publishing the vectors of %s", what)
            self._vectors.publish(self._writer.head)

    def discard(self, what: str) -> None:
        from auto_ontology.store import graph_schema

        logger.warning("Discarding what %s wrote since the last publication", what)
        self._writer.reset()
        graph_schema.migrate()
        if self._vectors is not None:
            self._vectors.check_out(self._writer.head)


@contextmanager
def pipeline(kind: str, wait_seconds: float = 0) -> Iterator[Run]:
    """Run a job of ``kind`` for the block as a writer
    (:func:`pipeline_writer`). Raises what it raises."""
    from auto_ontology.store import context

    with pipeline_writer(kind, wait_seconds) as job_writer:
        yield _Publishing(job_writer, context.vectors())
