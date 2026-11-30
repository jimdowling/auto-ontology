# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The vector seam on the vectors store: today's contract, held against an
exact filtered search over identical vectors (plan D17, P1b exit 2), and the
search's check against the caller's graph."""

from __future__ import annotations

import random
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from auto_ontology.dal.datasources import store_column_uniqueness
from auto_ontology.retrieval.data_access.semantic_search import (
    _build_metadata_where_clause,
    search_semantic_index,
)
from auto_ontology.semantic.semantic_fk import _vector_hits
from auto_ontology.utils.embedding import EmbedParams
from auto_ontology.utils.retriever import Retriever
from auto_ontology.vdb import (
    CONVERSATION_VDB_COLLECTION,
    DATA_VDB_COLLECTION,
    SEMANTIC_VDB_COLLECTION,
)
from auto_ontology.vdb.memory import MemoryVDB
from auto_ontology.vdb.records import to_vdb_records
from auto_ontology.vdb.relate import Hits, RelateVDB
from auto_ontology.vectors import render
from auto_ontology.vectors.documents import EmbeddingSpace
from auto_ontology.vectors.reconcile import reconcile
from auto_ontology.vectors.store import VectorsNotReadyError, VectorsStore
from auto_ontology.vectors.tests.conftest import graph, local_vectors, shop
from auto_ontology.vectors.tests.support import SPACE, FakeEmbedder, LocalStore

__all__ = ["graph", "local_vectors", "shop"]

LABELS = ("Term", "ColumnAttribute", "SqlAttribute", "CustomAnalysis", "PqlAnalysis")
DATABASES = ("sales", "hr", "ops", None)
SCHEMAS = ("public", "archive")
DIMENSION = 24
SYNTHETIC = EmbeddingSpace("test-model", DIMENSION, False)


def _rows(count: int, seed: int) -> list[dict[str, Any]]:
    """Embedded semantic-layer rows with every filter value mixed, some
    sharing a vector, so that ties and near ties occur."""
    rng = random.Random(seed)
    vectors = np.random.default_rng(seed).standard_normal((count, DIMENSION))
    rows = []
    for n in range(count):
        label = rng.choice(LABELS)
        fields = {
            "id": f"object-{n:04d}",
            "label": label,
            "name": f"name {n}",
            "database_name": rng.choice(DATABASES),
            "schema_name": rng.choice(SCHEMAS),
            "source_path": f"auto_ontology:object-{n:04d}",
        }
        if label == "ColumnAttribute":
            fields["is_unique"] = rng.choice((True, False, None))
            fields["table_id"] = f"table-{n % 7}"
            fields["source_column"] = "id"
        vector = vectors[n if n % 50 else max(n - 1, 0)]
        fields["embedding"] = vector.astype(np.float32).tolist()
        rows.append(
            {
                "text": f"text {n}",
                "path": fields["source_path"],
                "page_number": -1,
                "metadata": fields,
            }
        )
    return rows


class _Fixed(Retriever):
    """A retriever whose queries embed to fixed vectors."""

    def __init__(self, vdb: Any, vectors: dict[str, list[float]]) -> None:
        super().__init__(vdb, EmbedParams(model_name="m", embed_invoke_url="http://x"))
        self._vectors = vectors

    def _embed_query(self, text: str) -> list[float]:
        return self._vectors[text]


@pytest.fixture
def synthetic(local_vectors: LocalStore) -> Iterator[tuple[RelateVDB, MemoryVDB]]:
    """The same 1,500 embedded rows in the relate adapter and in the
    in-memory store, which is an exact filtered search."""
    records = to_vdb_records(_rows(1500, seed=7))
    vectors = VectorsStore.on(local_vectors)
    vectors.prepare(SYNTHETIC)
    relate = RelateVDB(
        vectors, collection_name=SEMANTIC_VDB_COLLECTION, space=SYNTHETIC, check=False
    )
    exact = MemoryVDB(SEMANTIC_VDB_COLLECTION)
    assert relate.run(records) == exact.run(records) == 1500
    yield relate, exact


def _exact(rows: list[dict[str, Any]], query: np.ndarray, where: dict | None) -> list:
    """Brute force: filter, then score every row in double precision."""
    kept = []
    for row in rows:
        metadata = row["metadata"]
        if all(
            (
                str(metadata.get(key)) in {str(v) for v in value}
                if isinstance(value, list)
                else metadata.get(key) == value
            )
            for key, value in (where or {}).items()
        ):
            stored = np.asarray(metadata["embedding"], dtype=np.float64)
            cosine = stored @ query / (np.linalg.norm(stored) * np.linalg.norm(query))
            kept.append((1.0 - cosine, metadata["id"]))
    return sorted(kept)


def _shapes() -> list[dict[str, Any] | None]:
    """Every filter shape the callers build: semantic search's, per label,
    with and without a database and a schema, and of several labels; the
    semantic-key search's on uniqueness; and none."""
    shapes: list[dict[str, Any] | None] = [None]
    for labels, database, schema in (
        (["ColumnAttribute"], None, None),
        (["Term"], "sales", None),
        (["SqlAttribute"], "hr", "public"),
        (["Term", "CustomAnalysis"], None, None),
        (["PqlAnalysis", "Term"], "ops", None),
        (None, "sales", None),
        (None, None, "archive"),
        (["Term"], "nowhere", None),
    ):
        shapes.append(
            _build_metadata_where_clause(labels, database, schema, fmt="dict")
        )
    for database in ("sales", "hr"):
        shapes.append(
            {"label": "ColumnAttribute", "database_name": database, "is_unique": True}
        )
    return shapes


def test_a_search_is_the_exact_filtered_search_for_every_filter_shape(
    synthetic: tuple[RelateVDB, MemoryVDB],
) -> None:
    relate, exact = synthetic
    rows = _rows(1500, seed=7)
    queries = np.random.default_rng(11).standard_normal((12, DIMENSION))
    # A query on a stored vector, whose twin shares it: a tie.
    queries[0] = rows[50]["metadata"]["embedding"]

    for where in _shapes():
        for top_k in (1, 3, 10, 2000):
            for query in queries:
                [ours] = relate.retrieval([query.tolist()], top_k=top_k, where=where)
                [theirs] = exact.retrieval([query.tolist()], top_k=top_k, where=where)
                reference = _exact(rows, query, where)[:top_k]
                assert isinstance(ours, Hits) and ours.dropped == 0
                assert [hit["_distance"] for hit in ours] == pytest.approx(
                    [distance for distance, _ in reference], abs=1e-9
                )
                assert [hit["_distance"] for hit in theirs] == pytest.approx(
                    [hit["_distance"] for hit in ours], abs=1e-9
                )
                # Equal distances may come in another order; the set of ids
                # and what each hit carries are the same.
                assert sorted(hit["metadata"]["id"] for hit in ours) == sorted(
                    node_id for _, node_id in reference
                ), (where, top_k)
                by_id = {hit["metadata"]["id"]: hit for hit in theirs}
                for hit in ours:
                    twin = by_id[hit["metadata"]["id"]]
                    assert (hit["text"], hit["metadata"]) == (
                        twin["text"],
                        twin["metadata"],
                    )


def _same(ours: list[dict], theirs: list[dict], distance: str) -> None:
    """The same hits in the same order, the distances equal but for the
    last bits of a sum taken in another order."""
    assert [{**hit, distance: None} for hit in ours] == [
        {**hit, distance: None} for hit in theirs
    ]
    assert [hit[distance] for hit in ours] == pytest.approx(
        [hit[distance] for hit in theirs], abs=1e-12
    )


def test_the_callers_get_the_same_candidates_from_either_store(
    synthetic: tuple[RelateVDB, MemoryVDB],
) -> None:
    relate, exact = synthetic
    queries = np.random.default_rng(5).standard_normal((3, DIMENSION))
    texts = {f"q{n}": query.tolist() for n, query in enumerate(queries)}
    texts |= {"column_name: id": queries[0].tolist()}
    texts |= {"column_name: id, description: the key": queries[1].tolist()}
    ours, theirs = _Fixed(relate, texts), _Fixed(exact, texts)

    for text in ("q0", "q1", "q2"):
        for labels, database, schema in (
            (["Term", "ColumnAttribute", "CustomAnalysis"], None, None),
            (["ColumnAttribute"], "sales", "public"),
            (None, None, None),
        ):
            arguments = {"label_filter": labels, "database_name": database}
            arguments["schema_name"] = schema
            _same(
                search_semantic_index(ours, text, **arguments),
                search_semantic_index(theirs, text, **arguments),
                "score",
            )
    column = {"name": "id", "description": "the key", "table_id": "table-3"}
    for database in ("sales", "hr", "ops"):
        _same(
            _vector_hits(column, ours, database),
            _vector_hits(column, theirs, database),
            "_distance",
        )


def test_the_seam_writes_replace_and_deletes_report(
    synthetic: tuple[RelateVDB, MemoryVDB],
) -> None:
    relate, exact = synthetic
    rows = [{**row, "metadata": dict(row["metadata"])} for row in _rows(10, seed=7)]
    for row in rows:
        row["metadata"].pop("embedding")

    changed, ids = relate.split_changed(rows)
    assert changed == [] and ids == [row["metadata"]["id"] for row in rows]
    rows[0]["text"] = "edited"
    rows[1]["metadata"]["name"] = "renamed"
    assert relate.split_changed([*rows, {"text": "", "metadata": {"id": "x"}}]) == (
        rows[:2],
        ids,
    )

    sales = relate.vectors.ids(SEMANTIC_VDB_COLLECTION, database_name="sales")
    kept = sales[:3]
    removed = relate.delete_missing("sales", kept, labels=["Term"])
    assert removed == exact.delete_missing("sales", kept, labels=["Term"])
    assert sorted(relate.delete_by_database("hr")) == sorted(
        exact.delete_by_database("hr")
    )
    assert relate.delete_by_id(kept[0]) == exact.delete_by_id(kept[0]) == 1
    assert relate.delete_by_id(kept[0]) == 0
    first = [row["metadata"]["id"] for row in rows[2:6]]
    assert relate.ids_with_content_containing(
        [*reversed(first), "gone"], "text"
    ) == exact.ids_with_content_containing([*reversed(first), "gone"], "text")
    assert relate.delete_by_conversation("sales", "c1") == 0
    assert relate.delete_all() == exact.delete_all()
    assert relate.vectors.fingerprints() == {}


def test_a_data_layer_collection_sees_none_of_the_semantic_one(
    synthetic: tuple[RelateVDB, MemoryVDB],
) -> None:
    relate, _ = synthetic
    data = RelateVDB(
        relate.vectors,
        collection_name=DATA_VDB_COLLECTION,
        space=SYNTHETIC,
        check=False,
    )
    some = relate.vectors.ids(SEMANTIC_VDB_COLLECTION)[0]

    assert data.retrieval([[1.0] * DIMENSION], top_k=5) == [[]]
    assert data.delete_by_id(some) == 0 and data.delete_all() == 0
    assert data.metadata_filter_format == "dict" and data.create_index() == (
        DATA_VDB_COLLECTION
    )
    with pytest.raises(ValueError, match="not 'conversation'"):
        RelateVDB(
            relate.vectors, collection_name=CONVERSATION_VDB_COLLECTION, space=SYNTHETIC
        )
    with pytest.raises(VectorsNotReadyError):
        RelateVDB(
            relate.vectors,
            collection_name=SEMANTIC_VDB_COLLECTION,
            space=EmbeddingSpace("another-model", DIMENSION, False),
        ).retrieval([[1.0] * DIMENSION])


@pytest.mark.parametrize("top_k", [0, -3])
def test_a_search_for_no_hits_returns_none(
    synthetic: tuple[RelateVDB, MemoryVDB], top_k: int
) -> None:
    relate, _ = synthetic

    [hits] = relate.retrieval([[1.0] * DIMENSION], top_k=top_k)

    assert hits == [] and not hits.cut_short and hits.dropped == 0


def test_a_hit_whose_object_changed_under_the_same_id_is_dropped_and_the_search_widens(
    shop: dict[str, str], tmp_path: Path
) -> None:
    store = LocalStore(tmp_path / "shop-vectors")
    try:
        embed = FakeEmbedder()
        vectors = VectorsStore.on(store)
        reconcile(vectors, embed, SPACE)
        semantic = RelateVDB(
            vectors, collection_name=SEMANTIC_VDB_COLLECTION, space=SPACE
        )
        unchecked = RelateVDB(
            vectors, collection_name=SEMANTIC_VDB_COLLECTION, space=SPACE, check=False
        )
        query = vectors.vectors([shop["Customer id"]])[shop["Customer id"]].tolist()
        keys = {"label": "ColumnAttribute", "database_name": "shop", "is_unique": True}

        def ids(hits: list[dict]) -> list[str]:
            return [hit["metadata"]["id"] for hit in hits]

        [served] = semantic.retrieval([query], top_k=1, where=keys)
        assert ids(served) == [shop["Customer id"]]

        # Compilation finds the column is not unique, and has not embedded
        # the attribute again yet.
        store_column_uniqueness(shop["customers"], {"id": False})

        [stale] = unchecked.retrieval([query], top_k=1, where=keys)
        [one] = semantic.retrieval([query], top_k=1, where=keys)
        [many] = semantic.retrieval([query], top_k=5, where=keys)
        assert ids(stale) == [shop["Customer id"]]
        assert ids(one) == [shop["Order id"]]
        assert (one.dropped, one.cut_short) == (1, False)
        assert ids(many) == [shop["Order id"]]
        assert (many.dropped, many.cut_short) == (1, True)
        assert many[0]["metadata"]["is_unique"] is True

        reconcile(vectors, embed, SPACE)
        [current] = semantic.retrieval([query], top_k=5, where=keys)
        assert ids(current) == [shop["Order id"]] and current.dropped == 0
        nearest = semantic.retrieval(
            [query], top_k=1, where={"label": "ColumnAttribute"}
        )
        assert ids(nearest[0]) == [shop["Customer id"]]
        assert nearest[0][0]["metadata"]["is_unique"] is False
    finally:
        store.close()


def test_a_record_written_through_the_seam_is_current_when_it_is_the_renderers(
    shop: dict[str, str], local_vectors: LocalStore
) -> None:
    vectors = VectorsStore.on(local_vectors)
    vectors.prepare(SPACE)
    semantic = RelateVDB(vectors, collection_name=SEMANTIC_VDB_COLLECTION, space=SPACE)
    embed = FakeEmbedder()
    rows = render.rows(render.TERM)
    for row in rows:
        row["metadata"]["embedding"] = embed.vector(row["text"])
    rows[0]["text"] = "Term: an older wording."
    semantic.write_to_index(to_vdb_records(rows))

    found = reconcile(vectors, embed, SPACE, kinds=[render.TERM])

    assert (found.unchanged, found.embedded) == (len(rows) - 1, 1)
