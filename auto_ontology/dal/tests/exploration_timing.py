# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The reads of exploration, connections and entity_columns at the reference
size, against a threshold.

Not collected with the suite: run it by naming the file, with the suite's
environment:

    uv run pytest auto_ontology/dal/tests/exploration_timing.py -s -p no:cacheprovider

The catalog is :mod:`.catalog_timing`'s: 3 databases of 500 tables of 23
columns, 17,250 foreign keys, a Term on every fifth table with an attribute
one of its columns has and a column of the next table references. On it
:mod:`.analyses_timing` hangs 600 SQL attributes and 200 analyses, each with a
statement reading two tables, 100 suggestions, and a zone over the second
database. This adds
what Exploration and the entity columns read besides: each statement reads
``col_1`` of both its tables, each database is a source, and each Term has two
``NAMES`` links, one certified and one proposed. Each read runs 20 times
after one run that is not counted; the table prints the median and the worst
in milliseconds, and the test fails when a median is over its threshold in
:data:`THRESHOLDS_MS` (:mod:`.catalog_timing`).
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from auto_ontology.dal.tests import analyses_timing, catalog_timing, support
from auto_ontology.dal.tests.catalog_timing import COLUMNS
from auto_ontology.store import cypher

Catalog = dict[str, list[dict[str, Any]]]
_AT = datetime(2026, 11, 30, tzinfo=UTC)


def _exploration(catalog: Catalog, extra: Catalog) -> Catalog:
    position = {table["id"]: index for index, table in enumerate(catalog["tables"])}
    out: Catalog = {"sql_columns": [], "names": []}
    for row in extra["sql_tables"]:
        column = catalog["columns"][position[row["table"]] * COLUMNS + 1]
        out["sql_columns"].append({"sql": row["sql"], "column": column["id"]})
    for link in catalog["represents"]:
        at = position[link["source"]]
        for offset, state in ((2, "certified"), (4, "proposed")):
            out["names"].append(
                {
                    "column": catalog["columns"][at * COLUMNS + offset]["id"],
                    "term": link["target"],
                    "state": state,
                    "proposed_by": "model",
                    "proposer": "timing-model",
                    "proposed_at": _AT,
                    "decided_by": "ada" if state == "certified" else None,
                    "decided_at": _AT if state == "certified" else None,
                }
            )
    return out


def _load_relate(catalog: Catalog, more: Catalog) -> None:
    cypher.write_rows(
        "UNWIND $rows AS row MATCH (a:Sql {id: row.sql})\n"
        "MATCH (b:Column {id: row.column})\n"
        "CREATE (a)-[r:SQL]->(b) SET r += $prov",
        more["sql_columns"],
    )
    cypher.write_rows(
        "UNWIND $rows AS row MATCH (c:Column {id: row.column})\n"
        "MATCH (t:Term {id: row.term})\n"
        "CREATE (c)-[r:NAMES]->(t)\n"
        "SET r = {state: row.state, proposed_by: row.proposed_by,\n"
        "  proposer: row.proposer, proposed_at: row.proposed_at,\n"
        "  decided_by: row.decided_by, decided_at: row.decided_at}\n"
        "SET r += $prov",
        more["names"],
    )
    cypher.write_rows(
        "UNWIND $rows AS row MATCH (d:Database {id: row.id})\n"
        "SET d.connection = row.connection",
        _sources(catalog),
    )


def _sources(catalog: Catalog) -> list[dict[str, Any]]:
    return [
        {
            "id": database["id"],
            "connection": (
                f'{{"data_source": "ds_{n}", "schemas": [], "table_regex": null}}'
            ),
        }
        for n, database in enumerate(catalog["databases"])
    ]


def _reads(catalog: Catalog, extra: Catalog) -> list[tuple[str, Callable[[], Any]]]:
    """``(name, call)`` for the reads of the three modules."""
    from auto_ontology.dal import connections as c
    from auto_ontology.dal import entity_columns as ec
    from auto_ontology.dal import exploration as e

    zone = [extra["zone"][0]["id"]]
    database = catalog["databases"][1]
    position = 775
    table = catalog["tables"][position]["id"]
    key = catalog["columns"][position * COLUMNS]["id"]
    attribute_column = catalog["columns"][position * COLUMNS + 1]["id"]
    term = next(r["target"] for r in catalog["represents"] if r["source"] == table)
    other = catalog["represents"][160]["target"]
    attribute = next(a["id"] for a in catalog["attributes"] if a["term_id"] == term)
    sql_attribute = extra["attributes"][250]["id"]
    sql = next(
        r["sql"] for r in extra["attribute_sqls"] if r["attribute"] == sql_attribute
    )
    named = catalog["columns"][position * COLUMNS + 2]["id"]
    return [
        ("fetch_data_exploration_edges", lambda: e.fetch_data_exploration_edges()),
        (
            "fetch_data_exploration_edges(zone)",
            lambda: e.fetch_data_exploration_edges(zone),
        ),
        (
            "fetch_data_exploration_graph (500)",
            lambda: e.fetch_data_exploration_graph(),
        ),
        (
            "fetch_data_exploration_graph(zone, 500)",
            lambda: e.fetch_data_exploration_graph(zone),
        ),
        (
            "fetch_data_exploration_graph(database)",
            lambda: e.fetch_data_exploration_graph(database_id=database["id"]),
        ),
        (
            "fetch_table_exploration_details",
            lambda: e.fetch_table_exploration_details(table),
        ),
        (
            "fetch_table_exploration_details(zone)",
            lambda: e.fetch_table_exploration_details(table, zone, limit=10),
        ),
        (
            "fetch_term_exploration_details",
            lambda: e.fetch_term_exploration_details(term),
        ),
        (
            "fetch_term_exploration_details(zone)",
            lambda: e.fetch_term_exploration_details(term, zone, limit=10),
        ),
        (
            "fetch_column_exploration_details(key)",
            lambda: e.fetch_column_exploration_details(key),
        ),
        (
            "fetch_column_exploration_details(attribute, zone)",
            lambda: e.fetch_column_exploration_details(attribute_column, zone),
        ),
        (
            "fetch_column_attribute_exploration_details",
            lambda: e.fetch_column_attribute_exploration_details(attribute),
        ),
        (
            "fetch_sql_attribute_exploration_details(zone)",
            lambda: e.fetch_sql_attribute_exploration_details(sql_attribute, zone),
        ),
        (
            "fetch_sql_exploration_details(zone)",
            lambda: e.fetch_sql_exploration_details(sql, zone),
        ),
        (
            "related nodes(data)",
            lambda: e.fetch_exploration_related_nodes(table, "data", limit=20),
        ),
        (
            "related nodes(data, zone)",
            lambda: e.fetch_exploration_related_nodes(table, "data", zone, limit=20),
        ),
        (
            "related nodes(semantic)",
            lambda: e.fetch_exploration_related_nodes(term, "semantic", limit=20),
        ),
        (
            "fetch_semantic_exploration_graph (300)",
            lambda: e.fetch_semantic_exploration_graph(),
        ),
        (
            "fetch_semantic_exploration_graph(zone)",
            lambda: e.fetch_semantic_exploration_graph(zone),
        ),
        (
            "fetch_semantic_exploration_graph(database)",
            lambda: e.fetch_semantic_exploration_graph(database_id=database["id"]),
        ),
        (
            "fetch_semantic_link_path (no path)",
            lambda: e.fetch_semantic_link_path(term, other),
        ),
        ("fetch_table_zones_map", lambda: e.fetch_table_zones_map()),
        ("list_connections (3)", c.list_connections),
        ("get_link", lambda: ec.get_link(named, term)),
        ("list_by_term", lambda: ec.list_by_term(term)),
        ("list_for_table", lambda: ec.list_for_table(table)),
        ("list_certified (300)", ec.list_certified),
        ("tables_with_terms(db, 100)", lambda: ec.tables_with_terms(database["name"])),
    ]


@pytest.fixture
def catalog() -> tuple[Catalog, Catalog, Catalog]:
    from auto_ontology.infra.mysql import store_configured

    if not store_configured():
        pytest.skip("MYSQL_* not set")
    built = catalog_timing._catalog()
    extra = analyses_timing._analyses(built)
    return built, extra, _exploration(built, extra)


#: Milliseconds each read's median may take.
THRESHOLDS_MS: dict[str, float] = {
    "fetch_data_exploration_edges": 1050,
    "fetch_data_exploration_edges(zone)": 700,
    "fetch_data_exploration_graph (500)": 1200,
    "fetch_data_exploration_graph(zone, 500)": 870,
    "fetch_data_exploration_graph(database)": 1350,
    "fetch_table_exploration_details": 7.0,
    "fetch_table_exploration_details(zone)": 15,
    "fetch_term_exploration_details": 5.0,
    "fetch_term_exploration_details(zone)": 17,
    "fetch_column_exploration_details(key)": 5.3,
    "fetch_column_exploration_details(attribute, zone)": 17,
    "fetch_column_attribute_exploration_details": 5.4,
    "fetch_sql_attribute_exploration_details(zone)": 9.2,
    "fetch_sql_exploration_details(zone)": 14,
    "related nodes(data)": 23,
    "related nodes(data, zone)": 36,
    "related nodes(semantic)": 9.3,
    "fetch_semantic_exploration_graph (300)": 400,
    "fetch_semantic_exploration_graph(zone)": 275,
    "fetch_semantic_exploration_graph(database)": 340,
    "fetch_semantic_link_path (no path)": 14,
    "fetch_table_zones_map": 11,
    "list_connections (3)": 5.0,
    "get_link": 5.0,
    "list_by_term": 5.0,
    "list_for_table": 5.0,
    "list_certified (300)": 29,
    "tables_with_terms(db, 100)": 8.4,
}


def test_exploration_reads_within_their_thresholds(
    catalog: tuple[Catalog, Catalog, Catalog], tmp_path: Path
) -> None:
    built, extra, more = catalog
    with support.graph_job(tmp_path) as job:
        catalog_timing._load_relate(built)
        analyses_timing._load_relate(built, extra)
        _load_relate(built, more)
        support.settle(job)
        counts = support.graph_counts()
        timings = catalog_timing._time(_reads(built, extra))

    print(f"\nrelate store: {counts[0]} nodes, {counts[1]} relationships")
    over = support.over_thresholds("exploration reads", timings, THRESHOLDS_MS)
    assert not over, over
