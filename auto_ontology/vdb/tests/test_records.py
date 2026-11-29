# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Embedded rows must reach the store in the shape retrieval reads back.

Retrieval reads a hit's ``metadata["id"]``, ``label``, ``name`` and friends
from the *top level* of the stored metadata, so a converter that tucked them
away, or a search that returned something else, would make every hit look
empty without raising. The round trip below writes through the in-memory
store, which shares the feature-group store's interface, and reads back
through the real :class:`Retriever`; only the embedding endpoint is replaced.
"""

from __future__ import annotations

import uuid
from typing import Any, Iterator

import pytest

from auto_ontology.utils.embedding import EmbedParams
from auto_ontology.utils.embedding_rows import build_embed_row
from auto_ontology.vdb.records import to_vdb_records, write_embedded_rows

_DIMENSIONS = 2048


def _row(node_id: str, embedding: Any, text: str = "orders table") -> dict:
    row = build_embed_row(
        text=text,
        node_id=node_id,
        label="Table",
        name=node_id,
        schema_name="public",
        database_name="shop",
    )
    if embedding is not None:
        row["metadata"]["embedding"] = embedding
    return row


def test_a_record_keeps_the_metadata_retrieval_reads() -> None:
    [[record]] = to_vdb_records([_row("t1", [0.5, 0.25])])

    assert record["document_type"] == "text"
    metadata = record["metadata"]
    assert {k: metadata[k] for k in ("id", "label", "name", "database_name")} == {
        "id": "t1",
        "label": "Table",
        "name": "t1",
        "database_name": "shop",
    }
    assert metadata["embedding"] == [0.5, 0.25]
    assert metadata["content"] == "orders table"
    assert metadata["content_metadata"]["page_number"] == -1
    assert metadata["content_metadata"]["id"] == "t1"
    assert metadata["source_metadata"] == {
        "source_id": "auto_ontology:t1",
        "source_name": "auto_ontology:t1",
    }


def test_the_callers_row_is_not_mutated() -> None:
    row = _row("t1", [0.5])
    to_vdb_records([row])
    assert "content" not in row["metadata"]


@pytest.mark.parametrize(
    "row",
    [
        _row("missing", None),
        # What a failed request leaves: present, but empty.
        _row("empty", []),
        _row("blank", [0.5], text="   "),
    ],
    ids=["missing", "empty", "blank-text"],
)
def test_rows_that_cannot_be_searched_are_dropped(row: dict) -> None:
    assert to_vdb_records([row]) == []


def test_nothing_to_write_is_falsy() -> None:
    """``[[]]`` is truthy, and callers use truthiness to decide whether to write."""
    assert to_vdb_records([]) == []
    assert to_vdb_records([_row("empty", [])]) == []


def test_a_dataframe_is_accepted() -> None:
    import pandas as pd

    [[record]] = to_vdb_records(pd.DataFrame([_row("t1", [0.5])]))
    assert record["metadata"]["id"] == "t1"


# ---------------------------------------------------------------------------
# Round trip through a store with the vector-store interface
# ---------------------------------------------------------------------------


def _unit(axis: int) -> list[float]:
    vector = [0.0] * _DIMENSIONS
    vector[axis] = 1.0
    return vector


@pytest.fixture
def vdb() -> Iterator[Any]:
    from auto_ontology.vdb.memory import MemoryVDB

    MemoryVDB.clear()
    yield MemoryVDB.collection(f"probe_{uuid.uuid4().hex[:8]}")
    MemoryVDB.clear()


def test_written_rows_come_back_from_a_search(
    vdb: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from auto_ontology.utils import retriever as retriever_mod

    written = write_embedded_rows(
        vdb,
        [
            _row("orders", _unit(0), text="orders table"),
            _row("customers", _unit(1), text="customers table"),
            _row("failed", [], text="never embedded"),
        ],
    )
    assert written == 2

    sent: list[tuple[list[str], str, dict]] = []

    def _embed(texts: list[str], params: Any, input_type: str, **kw: Any) -> list:
        sent.append((texts, input_type, kw))
        return [_unit(1)]

    monkeypatch.setattr(retriever_mod, "embed_texts", _embed)
    retriever = retriever_mod.Retriever(vdb, EmbedParams("m", "http://unused"))

    hits = retriever.query(
        "who buys", top_k=5, vdb_kwargs={"where": {"database_name": "shop"}}
    )

    # Retriever.query's own retry is the only one on this path, and each
    # attempt is bounded, so a dead endpoint cannot hold a question for long.
    assert sent == [(["who buys"], "query", {"timeout": 60.0, "retries": 0})]
    assert [hit["metadata"]["id"] for hit in hits] == ["customers", "orders"]
    best = hits[0]
    assert best["text"] == "customers table"
    assert best["metadata"]["label"] == "Table"
    assert best["_distance"] == pytest.approx(0.0, abs=1e-3)
    assert "embedding" not in best["metadata"]
    # The filter is applied by the store, not after the fact.
    assert (
        retriever.query("who buys", vdb_kwargs={"where": {"database_name": "x"}}) == []
    )


def _turn(node_id: str, conversation_id: str, axis: int) -> dict:
    row = build_embed_row(
        text=f"turn {node_id}",
        node_id=node_id,
        label="Conversation",
        name=node_id,
        schema_name="",
        database_name="shared",
        extra={"conversation_id": conversation_id},
    )
    row["metadata"]["embedding"] = _unit(axis)
    return row


def test_an_upsert_replaces_the_vector_rather_than_adding_a_copy(vdb: Any) -> None:
    vdb.run(to_vdb_records([_turn("t1", "c1", 0)]), upsert=True)
    vdb.run(to_vdb_records([_turn("t1", "c1", 1)]), upsert=True)

    assert list(vdb.rows) == ["t1"]
    # The second vector, not the first. One row with the right id is also what
    # a write that did nothing on conflict would leave behind.
    assert vdb.rows["t1"]["embedding"] == _unit(1)


def test_an_id_is_kept_as_given(vdb: Any) -> None:
    """Padding is part of the id everywhere else that reads this metadata, so
    folding it away here would have one record replace the other."""
    vdb.run(to_vdb_records([_turn("t1", "c1", 0)]), upsert=True)
    vdb.run(to_vdb_records([_turn(" t1", "c1", 1)]), upsert=True)

    assert len(vdb.rows) == 2


def test_a_plain_write_replaces_too(vdb: Any) -> None:
    """Upstream's pgvector store appends unless asked to upsert. The stores
    here are keyed by the record's id, so every write replaces."""
    vdb.run(to_vdb_records([_turn("t1", "c1", 0)]))
    vdb.run(to_vdb_records([_turn("t1", "c1", 0)]))

    assert len(vdb.rows) == 1


def test_clearing_one_conversation_leaves_the_others(vdb: Any) -> None:
    vdb.run(to_vdb_records([_turn("a", "c1", 0), _turn("b", "c2", 1)]), upsert=True)

    assert vdb.delete_by_conversation("shared", "c1") == 1
    assert [row["metadata"]["conversation_id"] for row in vdb.rows.values()] == ["c2"]
