# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The graph the test suite binds, for code that reaches it through
:mod:`auto_ontology.store.context` (switch design S2).

  SessionLineage  one lineage per test session, at generation 1: the empty
                  store with the graph schema
  LazyCandidate   a test's candidate of it, bound as an ingest job, checked
                  out when the test first reaches the graph and discarded
                  unpublished when the test ends
  app_graph       a running graph service of a lineage of the test's own, for
                  the app's routes, which read accepted generations only: a
                  test seeds it through a write of the service
                  (:meth:`AppGraph.seed`), never through a job, whose
                  candidate the routes do not see, and never under a lease it
                  holds, which the routes would wait for

Each lineage keeps its history and its lease under a store name of its own,
apart from the ``graph`` store and the ``pipeline`` lease that the lineage
tests take; a test that empties the whole history makes the session's
lineage start again (:meth:`SessionLineage.ensure`). Needs the migrated RonDB
test store, which holds the history.
"""

from __future__ import annotations

import threading
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from auto_ontology.dal.types import new_id
from auto_ontology.store import context, graph_schema, history
from auto_ontology.store.errors import HistoryMissingError
from auto_ontology.store.files import LocalFileStore
from auto_ontology.store.lease import LEASE_SECONDS, Lease
from auto_ontology.store.lineage import Lineage
from auto_ontology.store.serving import GraphService, Write
from auto_ontology.store.writer import Writer, first_start

SESSION_STORE = "graph-test"
APP_STORE = "graph-app"
_QUICK = {"poll_seconds": 0.05}


def _forget(store_name: str) -> None:
    """Delete the history of ``store_name`` and the lease of the same name."""
    from auto_ontology.dal import schema as s
    from auto_ontology.dal.session import store

    checkpoint, lease = s.ontology_checkpoint, s.job_lease
    store().query_write(checkpoint.delete().where(checkpoint.c.store == store_name))
    store().query_write(lease.delete().where(lease.c.name == store_name))


def _lineage(root: Path, store_name: str) -> Lineage:
    return Lineage(
        system=f"test-{store_name}",
        store=store_name,
        files=LocalFileStore(root / "store"),
        model=graph_schema.GRAPH_MODEL,
    )


def _start(lineage: Lineage, root: Path) -> None:
    """Publish generation 1 of ``lineage`` unless its history has a
    generation. The lease of the lineage's store name is its own."""
    try:
        head = history.head(lineage.store)
    except HistoryMissingError:
        history.ensure_generation_zero(lineage.store)
        head = history.head(lineage.store)
    if not head.initialised:
        first_start(
            lineage,
            root / "first",
            graph_schema.initialise,
            lease_name=lineage.store,
            **_QUICK,
        )


class SessionLineage:
    """The lineage every test's candidate is checked out from, in ``root``.

    Nothing publishes to it after its generation 1, so every candidate starts
    from the empty store with the schema. Not safe for concurrent tests.
    """

    def __init__(self, root: Path) -> None:
        self.root = root
        self.lineage = _lineage(root, SESSION_STORE)

    def ensure(self) -> None:
        """Publish generation 1 again if a test emptied the history."""
        _start(self.lineage, self.root)

    def candidate(self, holder: str) -> Writer:
        """A candidate of generation 1, checked out under ``root``.

        The writer holds no lease, since it never publishes: a publish fails
        with :class:`~auto_ontology.store.errors.LeaseLostError`. ``holder``
        is the ``by`` of what it writes. The caller closes it.
        """
        self.ensure()
        unheld = Lease(SESSION_STORE, new_id(), holder, LEASE_SECONDS)
        job = Writer(self.lineage, unheld, self.root / "jobs")
        try:
            job.reset()
        except BaseException:
            job.close()
            raise
        return job


class LazyCandidate:
    """The writer of one test's candidate, as :func:`context.job
    <auto_ontology.store.context.job>` uses it, checked out from ``session``
    at the first statement, from whichever thread runs it."""

    def __init__(self, session: SessionLineage, holder: str) -> None:
        self._session = session
        self._holder = holder
        self._lock = threading.Lock()
        self._writer: Writer | None = None

    @property
    def checked_out(self) -> bool:
        return self._writer is not None

    def writer(self) -> Writer:
        with self._lock:
            if self._writer is None:
                self._writer = self._session.candidate(self._holder)
            return self._writer

    def execute(
        self, query: str, parameters: dict[str, Any] | None = None
    ) -> list[dict[str, Any]]:
        return self.writer().execute(query, parameters)

    @contextmanager
    def transaction(self) -> Iterator[None]:
        with self.writer().transaction():
            yield

    @property
    def lease(self) -> Lease:
        return self.writer().lease

    @property
    def operation_id(self) -> str:
        return self.writer().operation_id

    def close(self) -> None:
        """Discard the candidate, if it was checked out."""
        with self._lock:
            writer, self._writer = self._writer, None
        if writer is not None:
            writer.close()


@contextmanager
def bound_candidate(session: SessionLineage, holder: str) -> Iterator[LazyCandidate]:
    """Bind a :class:`LazyCandidate` of ``session`` as an ingest job for the
    block, and discard it when the block ends."""
    candidate = LazyCandidate(session, holder)
    try:
        with context.job(candidate, "ingest"):  # type: ignore[arg-type]
            yield candidate
    finally:
        candidate.close()


@dataclass(frozen=True)
class AppGraph:
    """A running graph service, as the app's ``app.state.graph``, of a
    lineage at generation 1 that is the test's alone."""

    service: GraphService
    lineage: Lineage
    #: The lease the service writes under: a job of this lineage takes it.
    lease_name: str

    @contextmanager
    def seed(self, operation_id: str = "seed", *, by: str = "test") -> Iterator[Write]:
        """A write of the service, bound as a writing request
        (:func:`context.writing <auto_ontology.store.context.writing>`):
        what the block writes is the served generation when it ends."""
        with context.writing(self.service, operation_id, by=by) as write:
            yield write


@contextmanager
def app_graph(root: Path) -> Iterator[AppGraph]:
    """A new lineage under ``root`` at generation 1, served for the block by
    a :class:`GraphService` whose head check is off: a test that has a job
    publish calls ``catch_up()``.

    Empties the history and the lease of :data:`APP_STORE` first, so what an
    earlier test left there is gone.
    """
    _forget(APP_STORE)
    lineage = _lineage(root, APP_STORE)
    _start(lineage, root)
    service = GraphService(
        lineage,
        root / "app",
        holder="app",
        lease_name=APP_STORE,
        follow_seconds=3600.0,
        **_QUICK,
    )
    with service:
        yield AppGraph(service, lineage, APP_STORE)


@contextmanager
def earlier_rondb_ontology(*, holding_a_database: bool = True) -> Iterator[None]:
    """RonDB holds an ontology of the earlier layout for the block
    (:func:`auto_ontology.store.legacy.legacy_rondb_ontology`): its first
    table, with a database in it unless ``holding_a_database`` is false, and
    the schema step that created it. This build declares no such table; the
    block ends by dropping it."""
    from unittest import mock

    from sqlalchemy import text

    from auto_ontology.dal import migrations
    from auto_ontology.dal import schema as s
    from auto_ontology.dal.session import store
    from auto_ontology.store.legacy import LEGACY_STEP

    table = f"{s.TABLE_PREFIX}catalog_database"
    store().query_write(text(f"DROP TABLE IF EXISTS `{table}`"))
    store().query_write(
        text(
            f"CREATE TABLE `{table}` (`id` VARCHAR(64) NOT NULL, "
            "`name` VARCHAR(191) NOT NULL, PRIMARY KEY (`id`)) ENGINE=ndbcluster"
        )
    )
    try:
        if holding_a_database:
            database_id = new_id()
            store().query_write(
                text(f"INSERT INTO `{table}` (`id`, `name`) VALUES (:id, :name)"),
                {"id": database_id, "name": f"legacy-{database_id}"},
            )
        applied = migrations.applied_steps()
        with mock.patch.object(
            migrations, "applied_steps", lambda: {*applied, LEGACY_STEP}
        ):
            yield
    finally:
        store().query_write(text(f"DROP TABLE IF EXISTS `{table}`"))
