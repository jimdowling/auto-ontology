# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Reconciliation and refresh, and the vectors store rebuilt from the
accepted graph alone (plan D17, P1b exit 1)."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from auto_ontology.dal_graph.datasources import store_column_uniqueness
from auto_ontology.store import context
from auto_ontology.store.checkout import checkout
from auto_ontology.store.history import Head
from auto_ontology.store.writer import Writer
from auto_ontology.vectors import render, schema
from auto_ontology.vectors.documents import EmbeddingSpace
from auto_ontology.vectors.reconcile import Reconciled, reconcile, refresh
from auto_ontology.vectors.store import (
    DimensionError,
    StaleGraphError,
    VectorsNotReadyError,
    VectorsStore,
)
from auto_ontology.vectors.tests import support
from auto_ontology.vectors.tests.support import SPACE, FakeEmbedder, LocalStore

#: Objects of :func:`support.seed_shop` with a document: three Terms, three
#: ColumnAttributes, two Tables, five Columns, a SqlAttribute, two
#: CustomAnalyses (the rejected suggestion has none) and a PqlAnalysis.
DOCUMENTS = 17


def test_a_first_pass_embeds_everything_and_a_second_nothing(
    shop: dict[str, str], local_vectors: LocalStore
) -> None:
    vectors = VectorsStore.on(local_vectors)
    embed = FakeEmbedder()

    first = reconcile(vectors, embed, SPACE, batch=5)
    second = reconcile(vectors, embed, SPACE, batch=5)

    assert first == Reconciled(DOCUMENTS, 0, DOCUMENTS, 0, 0, emptied=True)
    assert second == Reconciled(DOCUMENTS, DOCUMENTS, 0, 0, 0)
    assert [len(call) for call in embed.calls] == [5, 5, 5, 2]
    assert {thread.name for thread in embed.threads} == {"MainThread"}


def test_a_change_of_metadata_alone_embeds_again_and_a_gone_object_is_deleted(
    shop: dict[str, str], local_vectors: LocalStore
) -> None:
    vectors = VectorsStore.on(local_vectors)
    embed = FakeEmbedder()
    reconcile(vectors, embed, SPACE)
    text = vectors.stored([shop["Customer id"]])[shop["Customer id"]].text
    store_column_uniqueness(shop["customers"], {"id": False})
    context.graph().write(
        "MATCH (p:PqlAnalysis) WHERE p.id = $id DETACH DELETE p", {"id": shop["churn"]}
    )
    embed.calls.clear()

    found = reconcile(vectors, embed, SPACE)

    assert found == Reconciled(DOCUMENTS - 1, DOCUMENTS - 2, 1, 0, 1)
    assert embed.embedded == [text]
    stored = vectors.stored([shop["Customer id"], shop["churn"]])
    assert list(stored) == [shop["Customer id"]]
    assert stored[shop["Customer id"]].metadata["is_unique"] is False


def test_a_failed_embedding_keeps_the_rest_and_does_not_record_the_graph(
    shop: dict[str, str], local_vectors: LocalStore
) -> None:
    vectors = VectorsStore.on(local_vectors)
    working = FakeEmbedder()
    calls = 0

    def flaky(texts: list[str]) -> list[list[float] | None]:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise ConnectionError("endpoint down")
        vectors_ = working(texts)
        vectors_[0] = None
        return vectors_

    head = Head("graph-1", 1, 1, "digest")
    found = reconcile(vectors, flaky, SPACE, graph=head, batch=5)

    assert found.failed == 5 + 3 and found.embedded == DOCUMENTS - 8
    assert vectors.state().graph is None
    again = reconcile(vectors, FakeEmbedder(), SPACE, graph=head)
    assert (again.embedded, again.failed) == (8, 0)
    assert vectors.state().graph.checkpoint == "graph-1"
    with pytest.raises(StaleGraphError):
        reconcile(vectors, FakeEmbedder(), SPACE, graph=Head("old", 0, 1, None))


def test_another_space_empties_the_store_and_embeds_everything_again(
    shop: dict[str, str], local_vectors: LocalStore
) -> None:
    vectors = VectorsStore.on(local_vectors)
    reconcile(vectors, FakeEmbedder(), SPACE)
    wider = EmbeddingSpace(SPACE.model, 32, SPACE.prefix)

    with pytest.raises(VectorsNotReadyError):
        refresh(vectors, FakeEmbedder(32), wider, {render.TERM: [shop["Order"]]})
    found = reconcile(vectors, FakeEmbedder(32), wider)

    assert found == Reconciled(DOCUMENTS, 0, DOCUMENTS, 0, 0, emptied=True)


def test_a_refresh_embeds_the_objects_named_and_deletes_the_gone(
    shop: dict[str, str], local_vectors: LocalStore
) -> None:
    vectors = VectorsStore.on(local_vectors)
    vectors.prepare(SPACE)
    embed = FakeEmbedder()

    found = refresh(
        vectors,
        embed,
        SPACE,
        {render.TERM: [shop["Order"], shop["Orphan"]], render.TABLE: [shop["orders"]]},
    )
    context.graph().write(
        "MATCH (t:Term) WHERE t.id = $id DETACH DELETE t", {"id": shop["Orphan"]}
    )
    again = refresh(vectors, embed, SPACE, {render.TERM: [shop["Orphan"]]})

    assert found == Reconciled(3, 0, 3, 0, 0)
    assert again == Reconciled(0, 0, 0, 0, 1)
    assert set(vectors.fingerprints()) == {shop["Order"], shop["orders"]}


def _contents(vectors: VectorsStore) -> dict[str, tuple]:
    ids = list(vectors.fingerprints())
    stored = vectors.stored(ids)
    found = vectors.vectors(ids)
    return {
        node_id: (
            stored[node_id].label,
            stored[node_id].text,
            stored[node_id].metadata,
            stored[node_id].fingerprint,
            found[node_id].tolist(),
        )
        for node_id in ids
    }


def test_the_vectors_store_rebuilt_from_the_accepted_graph_alone_is_the_same(
    tmp_path: Path, graph: Writer, shop: dict[str, str]
) -> None:
    """P1b exit 1: the vectors the write path kept current, published as a
    lineage of their own, against a store deleted and built again from the
    accepted graph checkpoint and nothing else."""
    lineage = support.lineage_at(
        tmp_path / "vectors", "vectors-test-vectors", schema.VECTORS_MODEL
    )
    support.start(lineage, tmp_path / "vectors-first", schema.initialise, lineage.store)
    embed = FakeEmbedder()

    # The write path: each writer refreshes what it wrote, under the graph's
    # lease, and the vectors are published right after the graph.
    candidate = Writer(lineage, graph.lease, tmp_path / "vectors-writer")
    try:
        candidate.reset()
        written = VectorsStore.on(candidate)
        written.prepare(SPACE)
        for kind in render.KINDS:
            ids = [row["metadata"]["id"] for row in render.rows(kind)]
            refresh(written, embed, SPACE, {kind: ids})
        head = graph.publish()
        written.built_for(head)
        candidate.publish()
        before = _contents(written)
    finally:
        candidate.close()

    support.forget(lineage.store)
    shutil.rmtree(tmp_path / "vectors")
    support.start(lineage, tmp_path / "vectors-first", schema.initialise, lineage.store)
    accepted = checkout(graph.lineage, tmp_path / "accepted")
    rebuilt = Writer(lineage, graph.lease, tmp_path / "vectors-rebuild")
    try:
        rebuilt.reset()
        vectors = VectorsStore.on(rebuilt)
        with context.reading_snapshot(accepted.path):
            found = reconcile(vectors, FakeEmbedder(), SPACE, graph=accepted.head)
        rebuilt.publish()
        after = _contents(vectors)
    finally:
        rebuilt.close()

    assert found == Reconciled(DOCUMENTS, 0, DOCUMENTS, 0, 0, emptied=True)
    assert after == before
    assert {label for label, *_ in after.values()} == set(render.KINDS)
    assert vectors.state().graph.checkpoint == head.id


def test_a_model_answering_another_dimension_stops_the_pass(
    shop: dict[str, str], local_vectors: LocalStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    from auto_ontology.utils.embedding import EmbedParams
    from auto_ontology.vectors import reconcile as reconciling

    monkeypatch.setattr(
        reconciling,
        "embed_texts",
        lambda texts, params, input_type: [
            [0.5] * (SPACE.dimension * 2) for _ in texts
        ],
    )
    embed = reconciling.passages(
        SPACE, EmbedParams(model_name="m", embed_invoke_url="x")
    )

    with pytest.raises(DimensionError, match="answered 32 dimensions"):
        reconcile(VectorsStore.on(local_vectors), embed, SPACE)
