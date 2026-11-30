# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The reads of exploration, connections and entity_columns at the reference
size, on relate and on RonDB.

Not collected with the suite: run it by naming the file, with the suite's
environment:

    uv run pytest auto_ontology/dal_graph/tests/exploration_timing.py -s -p no:cacheprovider

The catalog is :mod:`.catalog_timing`'s: 3 databases of 500 tables of 23
columns, 17,250 foreign keys, a Term on every fifth table with an attribute
one of its columns has and a column of the next table references. On it
:mod:`.analyses_timing` hangs 600 SQL attributes and 200 analyses, each with a
statement reading two tables, 100 suggestions, and a zone over the second
database. This adds
what Exploration and the entity columns read besides: each statement reads
``col_1`` of both its tables, each database is a source, and each Term has two
``NAMES`` links, one certified and one proposed. Each read runs 20 times on
each store after one run that is not counted, or as often as fits in
:data:`BUDGET_SECONDS` and at least once; the table prints RonDB's runs, the
median and the worst in milliseconds.
"""

from __future__ import annotations

import importlib
import statistics
import time
from collections.abc import Callable, Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from auto_ontology.dal_graph.tests import analyses_timing, catalog_timing, support
from auto_ontology.dal_graph.tests.catalog_timing import COLUMNS
from auto_ontology.store import cypher

Catalog = dict[str, list[dict[str, Any]]]
_AT = datetime(2026, 11, 30, tzinfo=UTC)

#: What one read may take on one store: RonDB's data graph counts each
#: table's Terms in a correlated subquery that takes seconds a table.
BUDGET_SECONDS = 60.0


def _time(
    reads: list[tuple[str, Callable[[], Any]]],
) -> dict[str, tuple[int, float, float]]:
    """``{name: (runs, median ms, worst ms)}``."""
    found: dict[str, tuple[int, float, float]] = {}
    for name, read in reads:
        read()
        times: list[float] = []
        while not times or (
            len(times) < catalog_timing.RUNS and sum(times) < BUDGET_SECONDS * 1000
        ):
            started = time.perf_counter()
            read()
            times.append((time.perf_counter() - started) * 1000)
        found[name] = (len(times), statistics.median(times), max(times))
    return found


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


def _load_rondb(catalog: Catalog, more: Catalog) -> None:
    import json

    from auto_ontology.dal import schema as s
    from auto_ontology.dal.session import store

    for table, rows in (
        (
            s.sql_query__column,
            [
                {"sql_query_id": r["sql"], "column_id": r["column"]}
                for r in more["sql_columns"]
            ],
        ),
        (
            s.column__names,
            [
                {
                    "column_id": r["column"],
                    "term_id": r["term"],
                    **{k: v for k, v in r.items() if k not in {"column", "term"}},
                }
                for r in more["names"]
            ],
        ),
    ):
        for batch in cypher.batches(rows, 1000):
            store().query_write(table.insert(), batch)
    for source in _sources(catalog):
        store().query_write(
            s.catalog_database.update()
            .where(s.catalog_database.c.id == source["id"])
            .values(connection=json.loads(source["connection"]))
        )


def _reads(
    catalog: Catalog, extra: Catalog, prefix: str
) -> list[tuple[str, Callable[[], Any]]]:
    """``(name, call)`` for the reads of the three modules under *prefix*."""
    e = importlib.import_module(f"{prefix}.exploration")
    c = importlib.import_module(f"{prefix}.connections")
    ec = importlib.import_module(f"{prefix}.entity_columns")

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
def catalog() -> Iterator[tuple[Catalog, Catalog, Catalog]]:
    from auto_ontology.infra.mysql import store_configured

    if not store_configured():
        pytest.skip("MYSQL_* not set")
    built = catalog_timing._catalog()
    extra = analyses_timing._analyses(built)
    more = _exploration(built, extra)
    analyses_timing._unload_rondb(extra)
    catalog_timing._unload_rondb(built)
    yield built, extra, more
    analyses_timing._unload_rondb(extra)
    catalog_timing._unload_rondb(built)


def test_print_exploration_read_timings(
    catalog: tuple[Catalog, Catalog, Catalog], tmp_path: Path
) -> None:
    built, extra, more = catalog
    catalog_timing._load_rondb(built)
    analyses_timing._load_rondb(built, extra)
    _load_rondb(built, more)
    rondb = _time(_reads(built, extra, "auto_ontology.dal"))

    with support.graph_job(tmp_path):
        catalog_timing._load_relate(built)
        analyses_timing._load_relate(built, extra)
        _load_relate(built, more)
        counts = support.graph_counts()
        graph = _time(_reads(built, extra, "auto_ontology.dal_graph"))

    print(f"\nrelate store: {counts[0]} nodes, {counts[1]} relationships")
    print(
        f"{'read':50} {'relate med':>10} {'worst':>8} "
        f"{'RonDB med':>10} {'worst':>9} {'runs':>5}"
    )
    for name, (_, median, worst) in graph.items():
        runs, sql_median, sql_worst = rondb[name]
        print(
            f"{name:50} {median:10.2f} {worst:8.2f} "
            f"{sql_median:10.2f} {sql_worst:9.2f} {runs:5d}"
        )
