# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The app's vectors (plan D17): refreshed by an accepted edit, published on
a debounce and at its stop, following what a job published; and searched
from a chat worker over the local socket, the hits checked against the
worker's own generation (P1b exit 2, on the wired system)."""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest

from auto_ontology.dal.datasources import store_column_uniqueness
from auto_ontology.server.graph_lifecycle import open_vectors
from auto_ontology.store import context, history
from auto_ontology.store import lease as leases
from auto_ontology.store.lineage import Lineage
from auto_ontology.store.testing import AppGraph
from auto_ontology.store.writer import Writer
from auto_ontology.vdb import SEMANTIC_VDB_COLLECTION, get_semantic_vdb
from auto_ontology.vdb.relate import RelateVDB
from auto_ontology.vectors import bound as bound_vectors
from auto_ontology.vectors import render, schema
from auto_ontology.vectors.documents import EmbeddingSpace
from auto_ontology.vectors.remote import RemoteVectors, VectorsServer
from auto_ontology.vectors.serving import VectorsService
from auto_ontology.vectors.store import VectorsNotReadyError, VectorsStore
from auto_ontology.vectors.tests import support
from auto_ontology.vectors.tests.support import SPACE, FakeEmbedder

VECTORS_STORE = "vectors-app"


def _until(condition: Callable[[], bool], seconds: float = 10.0) -> None:
    deadline = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < deadline, "the condition did not come true"
        time.sleep(0.05)


@pytest.fixture
def lineage(app_graph: AppGraph, tmp_path: Path) -> Iterator[Lineage]:
    """The vectors lineage of the test's app, at generation 0."""
    support.forget(VECTORS_STORE)
    history.ensure_generation_zero(VECTORS_STORE)
    yield support.lineage_at(tmp_path / "vectors", VECTORS_STORE, schema.VECTORS_MODEL)
    support.forget(VECTORS_STORE)


@pytest.fixture
def embedder() -> FakeEmbedder:
    return FakeEmbedder()


@pytest.fixture
def vectors(
    app_graph: AppGraph, lineage: Lineage, tmp_path: Path, embedder: FakeEmbedder
) -> Iterator[VectorsService]:
    """The app's vectors at their first start, published on a short debounce."""
    support.start(lineage, tmp_path / "first", schema.initialise, app_graph.lease_name)
    service = VectorsService(
        lineage,
        tmp_path / "app",
        app_graph.service,
        space=SPACE,
        embed=embedder,
        holder="app",
        lease_name=app_graph.lease_name,
        debounce_seconds=0.3,
        follow_seconds=0.05,
        **support.QUICK,
    )
    service.start()
    try:
        yield service
    finally:
        service.stop()


def _seed(app_graph: AppGraph, vectors: VectorsService) -> dict[str, str]:
    """The shop, written as an edit of the app is, refreshed once accepted."""
    with context.writing(app_graph.service, "seed", by="test", vectors=vectors):
        shop = support.seed_shop()
        context.after_commit(
            lambda: bound_vectors.refresh(
                {
                    kind: [row["metadata"]["id"] for row in render.rows(kind)]
                    for kind in render.KINDS
                }
            )
        )
    return shop


def _search(
    vectors: object, embedder: FakeEmbedder, text: str, **where: object
) -> list[str]:
    [hits] = get_semantic_vdb().retrieval(
        [embedder.vector(text)], top_k=3, where=where or None
    )
    return [hit["metadata"]["id"] for hit in hits]


def test_the_first_start_publishes_generation_1_and_chat_waits_for_vectors(
    app_graph: AppGraph, lineage: Lineage, tmp_path: Path
) -> None:
    started = open_vectors(
        lineage,
        tmp_path / "app",
        app_graph.service,
        space=SPACE,
        embed=FakeEmbedder(),
        holder="app",
        lease_name=app_graph.lease_name,
        wait_seconds=1,
    )
    try:
        assert history.head(VECTORS_STORE).generation == 1
        # The background reconciliation of the empty graph builds them.
        _until(started.ready)
    finally:
        started.stop()


def test_an_accepted_edit_is_searchable_when_the_write_returns_and_is_published(
    app_graph: AppGraph, vectors: VectorsService, embedder: FakeEmbedder
) -> None:
    shop = _seed(app_graph, vectors)

    with context.reading(app_graph.service, vectors=vectors):
        found = _search(
            vectors,
            embedder,
            "Term: Customer. Someone who buys.",
            label="Term",
            database_name="shop",
        )
    assert found[0] == shop["Customer"]

    _until(lambda: history.head(VECTORS_STORE).generation >= 2)
    assert vectors._store.state().graph.checkpoint == app_graph.service.head.id
    assert vectors.ready()


def test_vectors_a_job_publishes_are_followed(
    app_graph: AppGraph, vectors: VectorsService, lineage: Lineage, tmp_path: Path
) -> None:
    _until(lambda: vectors.ready())
    with leases.held(
        app_graph.lease_name, "job", wait_seconds=5, **support.QUICK
    ) as lease:
        job = Writer(lineage, lease, tmp_path / "job")
        try:
            job.reset()
            store = VectorsStore.on(job)
            store.prepare(SPACE)
            made = support.FakeEmbedder()
            bound = bound_vectors.LocalVectors(store, made, SPACE)
            with context.reading(app_graph.service, vectors=bound):
                bound_vectors.reconcile()
            job.publish()
        finally:
            job.close()
    head = history.head(VECTORS_STORE)

    _until(
        lambda: vectors._writer.head is not None and vectors._writer.head.id == head.id
    )


def test_the_stop_publishes_what_the_debounce_had_not(
    app_graph: AppGraph, lineage: Lineage, tmp_path: Path
) -> None:
    support.start(lineage, tmp_path / "first", schema.initialise, app_graph.lease_name)
    service = VectorsService(
        lineage,
        tmp_path / "app",
        app_graph.service,
        space=SPACE,
        embed=FakeEmbedder(),
        holder="app",
        lease_name=app_graph.lease_name,
        debounce_seconds=3600,
        follow_seconds=0.05,
        **support.QUICK,
    )
    service.start()
    try:
        _until(service.ready)
        before = history.head(VECTORS_STORE).generation
        _seed(app_graph, service)
        assert history.head(VECTORS_STORE).generation == before
    finally:
        service.stop()

    assert history.head(VECTORS_STORE).generation == before + 1


def test_a_restored_generation_has_its_vectors_reconciled_and_published(
    app_graph: AppGraph, vectors: VectorsService
) -> None:
    """D21: a restore publishes an earlier generation, which the vectors were
    refreshed away from; they are reconciled with it, and published as
    built for it."""
    _until(vectors.ready)
    shop = _seed(app_graph, vectors)
    seeded = app_graph.service.head
    with context.writing(app_graph.service, "later", by="test", vectors=vectors):
        later = support.node("Term", name="Supplier", description="Sells to us.")
        context.after_commit(lambda: bound_vectors.refresh({render.TERM: [later]}))
    assert later in vectors._store.fingerprints(ids=[later])

    restored = app_graph.service.restore(seeded.id)

    def published_for_the_restore() -> bool:
        head = history.head(VECTORS_STORE)
        built = vectors._store.state().graph
        return (
            built is not None
            and built.checkpoint == restored.id
            and vectors._writer.head == head
            and vectors._dirty_since is None
        )

    _until(published_for_the_restore)
    assert vectors._store.fingerprints(ids=[later]) == {}
    assert shop["Customer"] in vectors._store.fingerprints(ids=[shop["Customer"]])


def test_a_chat_worker_searches_the_apps_vectors_and_checks_its_own_generation(
    app_graph: AppGraph, vectors: VectorsService, embedder: FakeEmbedder
) -> None:
    """P1b exit 2 on the wired system: what a worker's search returns over
    the socket is what the app's own search returns for the same graph; and
    a hit whose object changed after the worker's generation is dropped."""
    shop = _seed(app_graph, vectors)
    server = VectorsServer(vectors, SPACE)
    remote = RemoteVectors(server.start())
    keys = {"label": "ColumnAttribute", "database_name": "shop", "is_unique": True}
    query = "ColumnAttribute: Customer id"
    try:
        with app_graph.service.lend() as loan:
            with context.reading(app_graph.service, vectors=vectors):
                in_app = get_semantic_vdb().retrieval(
                    [embedder.vector(query)], top_k=3, where=keys
                )
            with context.reading_snapshot(loan.path, vectors=remote):
                in_worker = get_semantic_vdb().retrieval(
                    [embedder.vector(query)], top_k=3, where=keys
                )
            assert in_worker == in_app
            assert {hit["metadata"]["id"] for hit in in_worker[0]} == {
                shop["Order id"],
                shop["Customer id"],
            }

            # An edit the worker's generation does not have yet.
            with context.writing(app_graph.service, "unique", vectors=vectors):
                store_column_uniqueness(shop["customers"], {"id": False})
                context.after_commit(
                    lambda: bound_vectors.refresh(
                        {render.COLUMN: [shop["customers.id"]]}, dependents=True
                    )
                )

            with context.reading_snapshot(loan.path, vectors=remote):
                [stale] = get_semantic_vdb().retrieval(
                    [embedder.vector(query)], top_k=3, where=keys
                )
            assert [hit["metadata"]["id"] for hit in stale] == [shop["Order id"]]
            assert stale.dropped == 0

            with context.reading_snapshot(loan.path, vectors=remote):
                [served] = get_semantic_vdb().retrieval(
                    [embedder.vector(query)],
                    top_k=3,
                    where={"label": "ColumnAttribute"},
                )
            # The app's vector of Customer id is of the newer generation: the
            # worker's graph says another fingerprint, so it is dropped.
            assert shop["Customer id"] not in [h["metadata"]["id"] for h in served]
            assert served.dropped == 1
    finally:
        remote.close()
        server.stop()


def test_the_socket_answers_the_errors_of_the_store(
    app_graph: AppGraph, vectors: VectorsService
) -> None:
    server = VectorsServer(vectors, SPACE)
    remote = RemoteVectors(server.start())
    try:
        with pytest.raises(VectorsNotReadyError):
            remote.search_documents(
                EmbeddingSpace("another", SPACE.dimension, False),
                SEMANTIC_VDB_COLLECTION,
                [1.0] * SPACE.dimension,
                3,
            )
        _until(vectors.ready)
        with pytest.raises(ValueError, match="cannot filter on 'colour'"):
            remote.search_documents(
                SPACE,
                SEMANTIC_VDB_COLLECTION,
                [1.0] * SPACE.dimension,
                3,
                {"colour": "red"},
            )
        with pytest.raises(bound_vectors.ReadOnlyError):
            remote.refresh({render.TERM: ["x"]})
    finally:
        remote.close()
        server.stop()


def test_a_search_without_vectors_bound_says_so(app_graph: AppGraph) -> None:
    with context.reading(app_graph.service):
        with pytest.raises(bound_vectors.VectorsNotBoundError):
            RelateVDB.bound(SEMANTIC_VDB_COLLECTION).retrieval(
                [[1.0] * SPACE.dimension]
            )
