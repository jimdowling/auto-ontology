# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The vectors store: its space, its graph checkpoint, its writes and its
in-memory index, on a store of local disk."""

from __future__ import annotations

import math

import numpy as np
import pytest

from auto_ontology.store.history import Head
from auto_ontology.store.serving import Snapshot
from auto_ontology.vectors import schema
from auto_ontology.vectors.documents import DATA, SEMANTIC, Document, EmbeddingSpace
from auto_ontology.vectors.store import (
    DimensionError,
    ReadOnlyError,
    StaleGraphError,
    VectorsNotReadyError,
    VectorsStore,
)
from auto_ontology.vectors.tests.support import SPACE, FakeEmbedder, LocalStore


def _document(node_id: str, label: str = "Column", **metadata: object) -> Document:
    fields = {"id": node_id, "label": label, "name": node_id, **metadata}
    return Document(
        node_id,
        label,
        SEMANTIC if label != "Column" else DATA,
        f"text of {node_id}",
        fields,
        1,
    )


def _head(generation: int, epoch: int = 1) -> Head:
    return Head(f"checkpoint-{generation}", generation, epoch, "digest")


def test_a_new_store_takes_the_schema_and_a_space(local_vectors: LocalStore) -> None:
    vectors = VectorsStore.on(local_vectors)

    assert vectors.prepare(SPACE) is True
    assert vectors.prepare(SPACE) is False

    assert vectors.state().space == SPACE
    assert vectors.state().graph is None
    [stored] = local_vectors.execute(
        f"MATCH (s:{schema.STORE_NODE}) RETURN s.vectors_model AS model, "
        "s.schema_steps AS steps"
    )
    assert stored == {"model": schema.VECTORS_MODEL, "steps": ["vectors-1"]}


def test_a_store_of_another_space_is_emptied_and_forgets_its_graph(
    local_vectors: LocalStore,
) -> None:
    vectors = VectorsStore.on(local_vectors)
    vectors.prepare(SPACE)
    vectors.put([(_document("a"), FakeEmbedder().vector("a"))])
    vectors.built_for(_head(3))

    other = EmbeddingSpace(SPACE.model, SPACE.dimension, prefix=True)
    assert vectors.prepare(other) is True

    assert vectors.fingerprints() == {}
    assert VectorsStore.on(local_vectors).state() == vectors.state()
    assert vectors.state().graph is None and vectors.state().space == other


def test_a_vector_of_another_length_or_not_finite_writes_nothing(
    local_vectors: LocalStore,
) -> None:
    vectors = VectorsStore.on(local_vectors)
    with pytest.raises(VectorsNotReadyError):
        vectors.put([(_document("a"), [0.0] * SPACE.dimension)])
    vectors.prepare(SPACE)
    good = (_document("a"), FakeEmbedder().vector("a"))

    with pytest.raises(DimensionError):
        vectors.put([good, (_document("b"), [1.0] * (SPACE.dimension + 1))])
    with pytest.raises(DimensionError):
        vectors.put([good, (_document("b"), [math.nan] * SPACE.dimension)])

    assert vectors.fingerprints() == {}


def test_a_write_replaces_everything_stored_under_the_id(
    local_vectors: LocalStore,
) -> None:
    vectors = VectorsStore.on(local_vectors)
    vectors.prepare(SPACE)
    vectors.put([(_document("a", is_unique=True, table_id=7), [1.0] * 16)])
    vectors.put([(_document("a", "ColumnAttribute"), [2.0] * 16)])

    [node] = local_vectors.execute(
        f"MATCH (n:{schema.VECTOR}) RETURN properties(n) AS p"
    )
    assert "is_unique" not in node["p"] and "table_id" not in node["p"]
    assert node["p"]["label"] == "ColumnAttribute"
    assert node["p"]["collection"] == SEMANTIC
    stored = vectors.stored(["a", "gone"])
    assert list(stored) == ["a"]
    assert stored["a"].metadata == _document("a", "ColumnAttribute").metadata
    assert stored["a"].fingerprint == _document("a", "ColumnAttribute").fingerprint(
        SPACE
    )
    assert vectors.vectors(["a"])["a"].tolist() == [2.0] * 16


def test_the_index_follows_the_writes_made_through_it_and_reloads_the_same(
    local_vectors: LocalStore,
) -> None:
    vectors = VectorsStore.on(local_vectors)
    vectors.prepare(SPACE)
    embed = FakeEmbedder()
    names = [f"c{n:02d}" for n in range(30)]
    vectors.put([(_document(name), embed.vector(name)) for name in names])
    query = embed.vector("query")
    before = vectors.search(DATA, query, 5)

    vectors.remove([before[0].id])
    vectors.put([(_document("new"), query)])
    after = vectors.search(DATA, query, 5)

    assert after[0].id == "new" and after[0].distance == pytest.approx(0.0, abs=1e-7)
    assert [hit.id for hit in after[1:]] == [hit.id for hit in before[1:]]
    assert VectorsStore.on(local_vectors).search(DATA, query, 5) == after


def test_a_search_filters_before_it_takes_the_top_results(
    local_vectors: LocalStore,
) -> None:
    vectors = VectorsStore.on(local_vectors)
    vectors.prepare(SPACE)
    query = np.ones(16)
    near = [(_document(f"near{n}", database_name="a"), query) for n in range(20)]
    far = (_document("far", database_name="b"), -query)
    vectors.put([*near, far])

    [hit] = vectors.search(DATA, query, 1, {"database_name": "b"})

    assert hit.id == "far" and hit.distance == pytest.approx(2.0)
    assert vectors.search(DATA, query, 3, {"database_name": "c"}) == []
    assert len(vectors.search(DATA, query, 50, {"database_name": ["a", "b"]})) == 21
    assert vectors.search(SEMANTIC, query, 3) == []
    with pytest.raises(ValueError, match="cannot filter on 'conversation_id'"):
        vectors.search(DATA, query, 3, {"conversation_id": "x"})
    with pytest.raises(DimensionError):
        vectors.search(DATA, [1.0, 2.0], 3)


def test_the_graph_a_store_is_built_for_only_moves_forward(
    local_vectors: LocalStore,
) -> None:
    vectors = VectorsStore.on(local_vectors)
    vectors.prepare(SPACE)
    vectors.built_for(_head(5))

    with pytest.raises(StaleGraphError):
        vectors.built_for(_head(4))
    vectors.check_graph(_head(5))
    vectors.built_for(_head(1, epoch=2))

    assert VectorsStore.on(local_vectors).state().graph.position == (2, 1)


def test_a_read_only_snapshot_searches_and_refuses_writes(tmp_path) -> None:
    writable = LocalStore(tmp_path / "vectors")
    vectors = VectorsStore.on(writable)
    vectors.prepare(SPACE)
    embed = FakeEmbedder()
    vectors.put([(_document(name), embed.vector(name)) for name in ("a", "b")])
    expected = vectors.search(DATA, embed.vector("a"), 2)
    writable.close()

    with Snapshot(tmp_path / "vectors") as snapshot:
        reading = VectorsStore.on(snapshot)
        assert reading.state().space == SPACE
        assert reading.search(DATA, embed.vector("a"), 2) == expected
        with pytest.raises(ReadOnlyError):
            reading.remove(["a"])


def test_searches_run_at_once_beside_writes(local_vectors: LocalStore) -> None:
    from concurrent.futures import ThreadPoolExecutor

    vectors = VectorsStore.on(local_vectors)
    vectors.prepare(SPACE)
    embed = FakeEmbedder()
    names = [f"c{n:03d}" for n in range(200)]
    vectors.put([(_document(name), embed.vector(name)) for name in names])
    queries = [embed.vector(f"q{n}") for n in range(40)]
    alone = [vectors.search(DATA, query, 5) for query in queries]

    with ThreadPoolExecutor(8) as pool:
        written = pool.submit(
            vectors.put,
            [(_document(f"x{n}", "Term"), embed.vector(f"x{n}")) for n in range(50)],
        )
        together = list(pool.map(lambda query: vectors.search(DATA, query, 5), queries))
        written.result()

    assert together == alone
    assert len(vectors.search(SEMANTIC, queries[0], 100)) == 50
