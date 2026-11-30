# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CustomAnalysis, PqlAnalysis, and the ontology's sources.

The zone rule on ``list_custom_analyses`` is the sharpest thing here. It is
all-or-nothing for a more concrete reason than the Term or SqlAttribute rules:
the analysis's **SQL text is returned to the caller**, so showing one that
touches an out-of-zone table discloses that table's name and columns even though
no rows are ever read.

Built and read through the public surface
(:mod:`auto_ontology.dal.tests.builders`), so it runs on both stores.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any
from unittest import mock

import pytest

from auto_ontology.catalog.store.queries import get_sql_by_full_query
from auto_ontology.dal import connections as conn
from auto_ontology.dal import custom_analyses as ca
from auto_ontology.dal import pql_analyses as pa
from auto_ontology.dal.reset import delete_data_layer
from auto_ontology.dal.tests.builders import Ontology


class World:
    def __init__(self, ontology: Ontology) -> None:
        self.ontology = ontology
        self.prefix = ontology.prefix
        self.database = ontology.database(self.prefix)
        self.schema = ontology.schema(self.database, "public")
        self.tables: dict[str, str] = {}
        self.analyses: dict[str, str] = {}

    def table(self, name: str, columns: tuple[str, ...] = ("id",)) -> str:
        tid = self.ontology.table(self.schema, name)
        self.tables[name] = tid
        for position, column in enumerate(columns, start=1):
            self.ontology.column(
                tid, column, data_type="integer", ordinal_position=position
            )
        return tid

    def analysis(
        self,
        name: str,
        *,
        sql: str | None = None,
        tables: tuple[str, ...] = (),
        description: str | None = None,
    ) -> str:
        """An analysis whose statement *sql* reads *tables*; with no *sql*,
        one whose statement was detached."""
        aid = self.ontology.custom_analysis(
            f"{self.prefix}-{name}",
            sql=sql,
            tables=[self.tables[table] for table in tables],
            description=description,
        )
        if sql is None:
            ca.detach_existing_sql_edges(aid)
        self.analyses[name] = aid
        return aid

    def zone(self, name: str, *, table: str) -> str:
        return self.ontology.zone(f"{self.prefix}-{name}", items=[self.tables[table]])


@pytest.fixture
def world(ontology: Ontology) -> World:
    return World(ontology)


def _embedded(
    embed: Callable[..., None], analysis_id: str, fields: tuple[str, ...]
) -> list[dict[str, Any]]:
    """The documents *embed* hands the embedder for *analysis_id*: each row's
    text and the *fields* of its metadata."""
    rows: list[dict[str, Any]] = []

    def record(batch: list[dict[str, Any]], *_: object, **__: object) -> int:
        rows.extend(batch)
        return len(batch)

    with mock.patch("auto_ontology.utils.embedding.embed_rows_into_vdb", record):
        embed(None, None, analysis_id)
    return [
        {"text": row["text"], **{name: row["metadata"][name] for name in fields}}
        for row in rows
    ]


def _analysis_docs(analysis_id: str) -> list[dict[str, Any]]:
    return _embedded(ca.embed_custom_analyses, analysis_id, ("name", "label", "id"))


def _pql_docs(analysis_id: str) -> list[dict[str, Any]]:
    return _embedded(pa.embed_pql_analyses, analysis_id, ("name", "id"))


def _mine(rows, world):
    return [r for r in rows if str(r.get("name", "")).startswith(world.prefix)]


# --------------------------------------------------------------------------
# CustomAnalysis — zone scoping
# --------------------------------------------------------------------------


@pytest.fixture
def scoped(world):
    world.table("orders")
    world.table("secrets")
    world.analysis("inside", sql="SELECT 1", tables=("orders",))
    world.analysis("outside", sql="SELECT 2", tables=("secrets",))
    world.analysis("both", sql="SELECT 3", tables=("orders", "secrets"))
    world.zone_id = world.zone("Sales", table="orders")
    return world


def test_an_analysis_touching_one_out_of_zone_table_is_hidden(scoped) -> None:
    """The SQL text is the payload, so partial visibility leaks a schema."""
    visible = {r["name"] for r in ca.list_custom_analyses(zone_ids=[scoped.zone_id])}
    assert visible == {f"{scoped.prefix}-inside"}


def test_no_zone_ids_means_unscoped_not_empty(scoped) -> None:
    assert len(_mine(ca.list_custom_analyses(None), scoped)) == 3
    assert ca.list_custom_analyses(zone_ids=[]) == []


# --------------------------------------------------------------------------
# CustomAnalysis — reads
# --------------------------------------------------------------------------


def test_an_analysis_with_no_sql_is_invisible_to_the_list(world) -> None:
    world.analysis("orphan")
    world.analysis("real", sql="SELECT 1")
    assert {r["name"] for r in _mine(ca.list_custom_analyses(), world)} == {
        f"{world.prefix}-real"
    }


def test_but_fetch_with_sql_still_returns_it(world) -> None:
    """The one place the statement join is optional.

    The caller asked for specific ids, and a silently absent entry is harder to
    notice than one with an empty ``sql``.
    """
    orphan = world.analysis("orphan")
    rows = ca.fetch_custom_analyses_with_sql([orphan])
    assert rows == [
        {
            "id": orphan,
            "name": f"{world.prefix}-orphan",
            "description": "",
            "sql": "",
        }
    ]


def test_domain_rules_fold_the_sql_into_the_description(world) -> None:
    """The `description` here is a rendered blob, not the column."""
    world.analysis("revenue", sql="SELECT 1", description="how revenue is counted")

    rule = next(
        r for r in ca.fetch_custom_analyses() if r["name"].startswith(world.prefix)
    )
    assert rule == {
        "name": f"{world.prefix}-revenue",
        "description": "how revenue is counted\nSQL: SELECT 1",
    }


def test_a_rule_with_no_description_is_still_a_rule(world) -> None:
    world.analysis("bare", sql="SELECT 1")
    rule = next(
        r for r in ca.fetch_custom_analyses() if r["name"].startswith(world.prefix)
    )
    assert rule["description"] == "SQL: SELECT 1"


def test_find_by_name_excludes_the_analysis_being_edited(world) -> None:
    analysis = world.analysis("revenue", sql="SELECT 1")
    assert ca.find_analysis_by_name(f"{world.prefix}-revenue", analysis) is None
    assert ca.find_analysis_by_name(f"{world.prefix}-revenue", None) == {
        "id": analysis,
        "name": f"{world.prefix}-revenue",
    }


def test_find_by_sql_matches_exact_text_only(world) -> None:
    """Unlike find_attr_by_expression, which normalises. Inherited, not chosen.

    Loosening it here would start rejecting saves that succeed today.
    """
    analysis = world.analysis("revenue", sql="SELECT  1")
    assert ca.find_analysis_by_sql("SELECT  1", None) == {
        "id": analysis,
        "name": f"{world.prefix}-revenue",
    }
    assert ca.find_analysis_by_sql("select 1", None) is None


def test_get_by_id_is_an_existence_check(world) -> None:
    analysis = world.analysis("revenue", sql="SELECT 1")
    assert ca.get_custom_analysis_by_id(analysis) == analysis
    assert ca.get_custom_analysis_by_id("no-such-analysis") is None


def test_tables_from_analyses_nests_columns(world) -> None:
    world.table("orders", columns=("id", "amount"))
    first = world.analysis("one", sql="SELECT 1", tables=("orders",))
    second = world.analysis("two", sql="SELECT 2", tables=("orders",))

    tables = ca.fetch_tables_from_custom_analyses([first, second])
    assert len(tables) == 1
    assert [c["name"] for c in tables[0]["columns"]] == ["id", "amount"]


def test_empty_id_lists_short_circuit() -> None:
    assert ca.fetch_custom_analyses_with_sql([]) == []
    assert ca.fetch_tables_from_custom_analyses([]) == []
    assert pa.fetch_pql_analyses_by_ids([]) == {}


# --------------------------------------------------------------------------
# CustomAnalysis — writes
# --------------------------------------------------------------------------


def test_detaching_sql_leaves_the_statement_alone(world) -> None:
    statement = f"SELECT 1 -- {world.prefix}"
    analysis = world.analysis("revenue", sql=statement)

    ca.detach_existing_sql_edges(analysis)

    assert ca.fetch_custom_analyses_with_sql([analysis])[0]["sql"] == ""
    assert get_sql_by_full_query(statement) is not None


def test_delete_removes_the_analysis_and_its_statement(world) -> None:
    """`DETACH DELETE ca, sql` deleted both, and that is preserved.

    An analysis's statement is not shared — it is parsed from text typed into
    this analysis — so leaving it behind accumulates unreachable rows that still
    surface in query-history reads.
    """
    statement = f"SELECT 1 -- {world.prefix}"
    analysis = world.analysis("revenue", sql=statement)

    ca.delete_custom_analysis_node(analysis)

    assert ca.get_custom_analysis_by_id(analysis) is None
    assert get_sql_by_full_query(statement) is None


def test_delete_cascades_the_link_row(world) -> None:
    world.table("orders")
    analysis = world.analysis("revenue", sql="SELECT 1", tables=("orders",))
    ca.delete_custom_analysis_node(analysis)
    assert ca.fetch_custom_analyses_with_sql([analysis]) == []
    assert ca.fetch_tables_from_custom_analyses([analysis]) == []


# --------------------------------------------------------------------------
# CustomAnalysis — embedding docs
# --------------------------------------------------------------------------


def test_analysis_doc_text_is_reproduced_exactly(world) -> None:
    """Changing a separator silently invalidates every stored vector."""
    analysis = world.analysis("revenue", sql="SELECT 1", description="total revenue")

    assert _analysis_docs(analysis) == [
        {
            "text": (
                f"custom_analysis: {world.prefix}-revenue, "
                f"description: total revenue, sql: SELECT 1"
            ),
            "name": f"{world.prefix}-revenue",
            "label": "CustomAnalysis",
            "id": analysis,
        }
    ]


def test_a_blank_analysis_description_is_omitted(world) -> None:
    analysis = world.analysis("revenue", sql="SELECT 1", description="   ")
    text = _analysis_docs(analysis)[0]["text"]
    assert "description:" not in text


# --------------------------------------------------------------------------
# PqlAnalysis
# --------------------------------------------------------------------------


@pytest.fixture
def pql(world):
    world.pql_id = world.ontology.pql_analysis(
        f"{world.prefix}-churn", pql="PREDICT x", description="who will churn"
    )
    assert pa.find_pql_analysis_by_name(f"{world.prefix}-churn", None) is not None
    return world


def test_pql_upsert_is_by_id_and_overwrites(pql) -> None:
    """A PUT: every field is assigned, because the conflict checks already ran."""
    pa.upsert_pql_analysis_node(
        pql.pql_id, f"{pql.prefix}-churn", "revised", "PREDICT y"
    )
    rows = [r for r in pa.list_pql_analyses() if r["name"].startswith(pql.prefix)]
    assert rows == [
        {
            "id": pql.pql_id,
            "name": f"{pql.prefix}-churn",
            "description": "revised",
            "pql": "PREDICT y",
        }
    ]


def test_pql_conflict_lookups_exclude_the_row_being_edited(pql) -> None:
    assert pa.find_pql_analysis_by_name(f"{pql.prefix}-churn", pql.pql_id) is None
    assert pa.find_pql_analysis_by_pql("PREDICT x", pql.pql_id) is None
    assert pa.find_pql_analysis_by_pql("PREDICT x", None)["id"] == pql.pql_id


def test_pql_fetch_by_ids_strips_and_defaults(pql) -> None:
    """These go into a prompt, where None would render as the word "None"."""
    pa.upsert_pql_analysis_node(pql.pql_id, f"{pql.prefix}-churn", "  ", " PREDICT x ")
    row = pa.fetch_pql_analyses_by_ids([pql.pql_id])[pql.pql_id]
    assert row["description"] == ""
    assert row["pql"] == "PREDICT x"


def test_pql_delete(pql) -> None:
    pa.delete_pql_analysis_node(pql.pql_id)
    assert pa.get_pql_analysis_by_id(pql.pql_id) is None


def test_pql_docs_embed_the_question_not_the_pql(pql) -> None:
    """Retrieval here is question-to-question; the PQL is payload.

    Embedding the query body would pull the vector toward syntax and away from
    the question a user actually types.
    """
    docs = _pql_docs(pql.pql_id)
    assert docs == [
        {
            "text": f"{pql.prefix}-churn: who will churn",
            "name": f"{pql.prefix}-churn",
            "id": pql.pql_id,
        }
    ]
    assert "PREDICT" not in docs[0]["text"]


def test_a_blank_pql_description_is_omitted(pql) -> None:
    pa.upsert_pql_analysis_node(pql.pql_id, f"{pql.prefix}-churn", "  ", "PREDICT x")
    assert _pql_docs(pql.pql_id)[0]["text"] == f"{pql.prefix}-churn"


# --------------------------------------------------------------------------
# Sources
# --------------------------------------------------------------------------


def test_insert_connection_creates_the_database_if_absent(world) -> None:
    """A source is normally configured *before* anything is ingested."""
    name = f"{world.prefix}-fresh"
    try:
        result = conn.insert_connection(
            connection='{"data_source": "sales", "schemas": ["public"]}',
            database_name=name,
        )
        assert result["name"] == name
        assert result["connection"] == {
            "data_source": "sales",
            "schemas": ["public"],
            "table_regex": None,
        }
    finally:
        delete_data_layer(name)


def test_insert_connection_updates_an_existing_database(world) -> None:
    conn.insert_connection(
        connection={"data_source": "first"}, database_name=world.prefix
    )
    conn.insert_connection(
        connection={"data_source": "second"}, database_name=world.prefix
    )
    [source] = [
        row for row in conn.list_connections() if row["database_name"] == world.prefix
    ]
    assert source["data_source"] == "second"


def test_a_source_refuses_credentials(world) -> None:
    """Credentials come from the Hopsworks data source and never reach the row."""
    with pytest.raises(ValueError, match="credentials"):
        conn.insert_connection(
            connection={"data_source": "sales", "password": "secret"},
            database_name=world.prefix,
        )


def test_databases_without_a_source_are_skipped(world) -> None:
    """These are sources, not databases: an imported catalog with none is not one."""
    before = conn.list_connections()

    conn.insert_connection(connection={"data_source": "db"}, database_name=world.prefix)
    after = conn.list_connections()

    assert {
        "data_source": "db",
        "schemas": [],
        "table_regex": None,
        "database_name": world.prefix,
    } in after
    assert len(after) == len(before) + 1


def test_verify_connectivity_succeeds_against_a_live_store() -> None:
    conn.verify_connectivity()


def test_the_project_copy_admits_the_analyses_the_list_returns(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from auto_ontology.store.allowlist import ALLOWLIST

    listed = ca.listed
    asked: list[str] = []

    def recorded(variable: str) -> str:
        asked.append(variable)
        return listed(variable)

    monkeypatch.setattr(ca, "listed", recorded)
    ca.list_custom_analyses()
    ca.count_custom_analyses()

    assert ALLOWLIST.where["CustomAnalysis"] is listed
    assert asked == ["ca", "ca"]
