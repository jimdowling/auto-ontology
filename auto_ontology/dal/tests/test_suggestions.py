# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Suggested custom analyses: the columns the suggestions step added, and the
reads and writes on them, against the store the session migrated."""

from __future__ import annotations

import os
import uuid
from collections.abc import Iterator

import pytest

pytest.importorskip("sqlalchemy")

from sqlalchemy import delete, select, text  # noqa: E402
from sqlalchemy.exc import DBAPIError  # noqa: E402

from auto_ontology.dal import custom_analyses as ca  # noqa: E402
from auto_ontology.dal import migrations  # noqa: E402
from auto_ontology.dal import schema as s  # noqa: E402
from auto_ontology.dal.ops import insert_returning  # noqa: E402
from auto_ontology.dal.session import store  # noqa: E402

STEP = "alter:custom_analysis:suggestions"


@pytest.fixture(scope="module", autouse=True)
def require_schema() -> None:
    if not os.environ.get("MYSQL_USER"):
        pytest.skip("MYSQL_* not set")


@pytest.fixture
def database() -> Iterator[str]:
    """A database name of this test's own; its analyses are removed after it."""
    name = f"db_{uuid.uuid4().hex[:8]}"
    yield name
    ids = [row["id"] for row in ca.list_suggestions(name)]
    ids += [
        row["id"]
        for row in store().query_read(
            select(s.custom_analysis.c.id).where(
                s.custom_analysis.c.name.like(f"%{name}%")
            )
        )
    ]
    if ids:
        store().query_write(
            delete(s.custom_analysis).where(s.custom_analysis.c.id.in_(ids))
        )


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


def test_the_step_adds_its_columns_after_the_create() -> None:
    by_id = {step.id: step for step in migrations.steps()}
    create = by_id["create:custom_analysis"].sql
    alter = by_id[STEP].sql
    for added in ("origin", "state", "structured_query"):
        assert f"`{added}`" not in create and f" {added} " not in create
        assert f"ADD COLUMN `{added}`" in alter
    assert "ck_custom_analysis_origin_value" in alter
    assert "ck_custom_analysis_state_value" in alter


def test_the_step_is_applied_and_the_table_has_its_columns() -> None:
    assert STEP in migrations.applied_steps()
    columns = {
        row["COLUMN_NAME"]: row
        for row in store().query_read(
            text(
                "SELECT COLUMN_NAME, IS_NULLABLE, COLUMN_DEFAULT "
                "FROM information_schema.COLUMNS "
                "WHERE TABLE_SCHEMA = DATABASE() AND TABLE_NAME = :table"
            ).bindparams(table=s.custom_analysis.name)
        )
    }
    assert columns["origin"]["IS_NULLABLE"] == "NO"
    assert columns["state"]["IS_NULLABLE"] == "NO"
    assert columns["structured_query"]["IS_NULLABLE"] == "YES"


def test_an_analysis_a_person_writes_is_theirs_and_certified(database: str) -> None:
    [row] = insert_returning(
        s.custom_analysis,
        {"name": f"by hand {database}", "description": "x"},
        [s.custom_analysis.c.origin, s.custom_analysis.c.state],
    )
    assert row == {"origin": "person", "state": "certified"}


@pytest.mark.parametrize(
    "values", [{"origin": "robot"}, {"state": "maybe"}], ids=["origin", "state"]
)
def test_the_checks_refuse_a_value_outside_the_vocabulary(
    database: str, values: dict[str, str]
) -> None:
    with pytest.raises(DBAPIError):
        store().query_write(
            s.custom_analysis.insert().values(
                id=str(uuid.uuid4()), name=f"bad {database}", **values
            )
        )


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


def test_only_a_suggestion_changes_state(database: str) -> None:
    [person] = insert_returning(
        s.custom_analysis, {"name": f"mine {database}"}, [s.custom_analysis.c.id]
    )
    assert ca.set_suggestion_state(person["id"], "rejected") is None
    assert ca.set_suggestion_state(str(uuid.uuid4()), "rejected") is None
    assert ca.get_suggestion(person["id"]) is None
    with pytest.raises(ValueError):
        ca.set_suggestion_state(person["id"], "maybe")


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

    assert ca._custom_analysis_docs(row["id"]) == []
    assert not ca.custom_analysis_exists(database)

    ca.set_suggestion_state(row["id"], s.ANALYSIS_STATE_CERTIFIED)

    [doc] = ca._custom_analysis_docs(row["id"])
    assert doc["text"] == (
        f"custom_analysis: Embed {database}, description: Why., semantic_query: "
        "metrics total_revenue by customer_id__country order by -total_revenue "
        "limit 10"
    )
    assert ca.custom_analysis_exists(database)
