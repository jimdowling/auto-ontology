# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Suggested custom analyses: the reads and writes on them, through the public
surface on both stores. The RonDB columns and checks that hold them are in
``test_custom_analyses_sql_only.py``."""

from __future__ import annotations

import uuid
from collections.abc import Iterator
from typing import Any
from unittest import mock

import pytest

from auto_ontology.dal import custom_analyses as ca
from auto_ontology.dal import schema as s
from auto_ontology.dal.tests.builders import Ontology


@pytest.fixture
def database(ontology: Ontology) -> Iterator[str]:
    """A database name of this test's own; its analyses are removed after it."""
    name = f"db_{uuid.uuid4().hex[:8]}"
    yield name
    ids = {row["id"] for row in ca.list_suggestions(name)}
    ids |= {row["id"] for row in ca.list_custom_analyses(search=name)}
    for analysis_id in ids:
        ca.delete_custom_analysis_node(analysis_id)


def _embedded_texts(analysis_id: str) -> list[str]:
    """The texts ``embed_custom_analyses`` hands the embedder for
    *analysis_id*."""
    rows: list[dict[str, Any]] = []

    def record(batch: list[dict[str, Any]], *_: object, **__: object) -> int:
        rows.extend(batch)
        return len(batch)

    with mock.patch("auto_ontology.utils.embedding.embed_rows_into_vdb", record):
        ca.embed_custom_analyses(None, None, analysis_id)  # type: ignore[arg-type]
    return [row["text"] for row in rows]


def _query(database: str, name: str = "revenue_by_country", **parts: object) -> dict:
    return {
        "database": database,
        "name": name,
        "question": f"Revenue by country in {database}",
        "metrics": ["total_revenue"],
        "group_by": ["customer_id__country"],
        "where": [],
        "order_by": ["-total_revenue"],
        "limit": 10,
        "why": "Where the money comes from.",
        "source": "model",
        "model": "test-model",
        **parts,
    }


def test_an_analysis_a_person_writes_is_theirs_and_certified(
    ontology: Ontology, database: str
) -> None:
    ontology.custom_analysis(f"by hand {database}", description="x")

    [row] = ca.list_custom_analyses(search=database)
    assert (row["origin"], row["state"]) == ("person", "certified")


def test_a_suggestion_is_stored_and_read_back(database: str) -> None:
    row = ca.insert_suggestion("Revenue by country", "Why.", _query(database))

    assert row["origin"] == s.ANALYSIS_SUGGESTED
    assert row["state"] == s.ANALYSIS_STATE_SUGGESTED
    assert row["structured_query"] == _query(database)
    assert ca.get_suggestion(row["id"]) == row
    assert ca.list_suggestions(database) == [row]
    assert ca.list_suggestions(f"{database}_other") == []


def test_a_name_in_use_is_refused(database: str) -> None:
    ca.insert_suggestion(f"Q {database}", None, _query(database))
    with pytest.raises(ca.CustomAnalysisNameConflict):
        ca.insert_suggestion(f"Q {database}", None, _query(database, "other"))


def test_the_state_moves_and_filters_the_reads(database: str) -> None:
    first = ca.insert_suggestion(f"A {database}", None, _query(database, "a"))
    second = ca.insert_suggestion(f"B {database}", None, _query(database, "b"))

    certified = ca.set_suggestion_state(first["id"], s.ANALYSIS_STATE_CERTIFIED)
    rejected = ca.set_suggestion_state(second["id"], s.ANALYSIS_STATE_REJECTED)

    assert certified is not None and certified["state"] == "certified"
    assert rejected is not None and rejected["state"] == "rejected"
    assert [
        row["id"] for row in ca.list_suggestions(database, states=["certified"])
    ] == [first["id"]]
    assert {row["id"] for row in ca.list_suggestions(database)} == {
        first["id"],
        second["id"],
    }


def test_only_a_suggestion_changes_state(ontology: Ontology, database: str) -> None:
    person = ontology.custom_analysis(f"mine {database}")
    assert ca.set_suggestion_state(person, "rejected") is None
    assert ca.set_suggestion_state(str(uuid.uuid4()), "rejected") is None
    assert ca.get_suggestion(person) is None
    with pytest.raises(ValueError):
        ca.set_suggestion_state(person, "maybe")


def test_the_analyses_list_shows_suggestions_but_not_rejected_ones(
    database: str,
) -> None:
    kept = ca.insert_suggestion(f"Kept {database}", None, _query(database, "k"))
    gone = ca.insert_suggestion(f"Gone {database}", None, _query(database, "g"))
    ca.set_suggestion_state(gone["id"], s.ANALYSIS_STATE_REJECTED)

    listed = {row["id"]: row for row in ca.list_custom_analyses(search=database)}

    assert set(listed) == {kept["id"]}
    assert listed[kept["id"]]["sql"] is None
    assert listed[kept["id"]]["origin"] == "suggested"
    assert listed[kept["id"]]["structured_query"]["name"] == "k"
    assert ca.count_custom_analyses(search=database) == 1


def test_only_a_certified_suggestion_is_embedded_and_found(database: str) -> None:
    row = ca.insert_suggestion(f"Embed {database}", "Why.", _query(database))

    assert _embedded_texts(row["id"]) == []
    assert not ca.custom_analysis_exists(database)

    ca.set_suggestion_state(row["id"], s.ANALYSIS_STATE_CERTIFIED)

    [text] = _embedded_texts(row["id"])
    assert text == (
        f"custom_analysis: Embed {database}, description: Why., semantic_query: "
        "metrics total_revenue by customer_id__country order by -total_revenue "
        "limit 10"
    )
    assert ca.custom_analysis_exists(database)
