# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Every read of the catalog group at the reference size, on relate and on RonDB.

Not collected with the suite: it builds some 36,800 nodes and 87,900
relationships twice and asserts no threshold. Run it by naming the file, with
the suite's environment:

    uv run pytest auto_ontology/dal_graph/tests/catalog_timing.py -s -p no:cacheprovider

The catalog is 3 databases of 5 schemas of 100 tables of 23 columns, and
between them 17,250 foreign keys and about 9,250 table joins, 15,000 column
joins and 5,000 unions. On it hang what the group's reads reach in other
groups: 200 tags with 5,000 labels, and for every fifth table a term it
represents and an attribute one of its columns has and a column of the next
table references. Each read runs 20 times on each store,
after one run that is not counted; the table prints the median and the worst
in milliseconds.
"""

from __future__ import annotations

import random
import statistics
import time
import uuid
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from auto_ontology.dal_graph.tests import support
from auto_ontology.store import cypher

RUNS = 20
DATABASES, SCHEMAS, TABLES, COLUMNS, TAGS = 3, 5, 100, 23, 200


def _catalog(seed: int = 7) -> dict[str, list[dict[str, Any]]]:
    rng = random.Random(seed)

    def uid() -> str:
        return str(uuid.UUID(int=rng.getrandbits(128), version=4))

    out: dict[str, list[dict[str, Any]]] = {
        key: []
        for key in (
            "databases",
            "schemas",
            "tables",
            "columns",
            "tags",
            "fks",
            "table_joins",
            "joins",
            "unions",
            "tagged_tables",
            "tagged_columns",
            "terms",
            "attributes",
            "represents",
            "has_attribute",
            "semantic_fk",
        )
    }
    for d in range(DATABASES):
        database = {"id": uid(), "name": f"timing_db_{d}"}
        out["databases"].append(database)
        db_columns: list[dict[str, Any]] = []
        db_tables: list[dict[str, Any]] = []
        for s in range(SCHEMAS):
            schema = {"id": uid(), "database_id": database["id"], "name": f"schema_{s}"}
            out["schemas"].append(schema)
            for t in range(TABLES):
                table = {
                    "id": uid(),
                    "schema_id": schema["id"],
                    "name": f"table_{s}_{t}",
                    "pk": [f"table_{s}_{t}_id"],
                    "table_type": "base table",
                    "description": f"Table {t} of schema {s}.",
                }
                out["tables"].append(table)
                db_tables.append(table)
                for c in range(COLUMNS):
                    column = {
                        "id": uid(),
                        "table_id": table["id"],
                        "name": f"table_{s}_{t}_id" if c == 0 else f"col_{c}",
                        "data_type": "integer" if c < 3 else "text",
                        "ordinal_position": c + 1,
                        "is_nullable": c > 0,
                        "is_unique": c == 0,
                        "description": f"Column {c}." if c % 2 else None,
                        "sample_values": '["a", "b", "c"]',
                    }
                    out["columns"].append(column)
                    db_columns.append(column)
        keys = [column for column in db_columns if column["ordinal_position"] == 1]
        for column in db_columns:
            if column["ordinal_position"] % 2 == 0 and len(out["fks"]) < 17_250:
                out["fks"].append(
                    {"source": column["id"], "target": rng.choice(keys)["id"]}
                )
        for _ in range(9_250 // DATABASES + (1 if d < 9_250 % DATABASES else 0)):
            a, b = rng.sample(db_tables, 2)
            out["table_joins"].append({"source": a["id"], "target": b["id"]})
        for kind, total in (("joins", 15_000), ("unions", 5_000)):
            for _ in range(total // DATABASES + (1 if d < total % DATABASES else 0)):
                a, b = rng.sample(db_columns, 2)
                out[kind].append({"source": a["id"], "target": b["id"]})
    out["table_joins"] = list(
        {(r["source"], r["target"]): r for r in out["table_joins"]}.values()
    )
    for kind in ("joins", "unions"):
        out[kind] = list({(r["source"], r["target"]): r for r in out[kind]}.values())
    for position in range(0, len(out["tables"]) - 1, 5):
        table = out["tables"][position]
        term = {
            "id": uid(),
            "name": f"timing term {position}",
            "description": "A term.",
            "source": "semantic",
        }
        attribute = {
            "id": uid(),
            "name": f"timing attribute {position}",
            "description": "An attribute.",
            "source_column": "col_1",
            "term_name": term["name"],
            "table_id": table["id"],
            "source": "semantic",
            "term_id": term["id"],
        }
        out["terms"].append(term)
        out["attributes"].append(attribute)
        out["represents"].append({"source": table["id"], "target": term["id"]})
        out["has_attribute"].append(
            {
                "source": out["columns"][position * COLUMNS + 1]["id"],
                "target": attribute["id"],
            }
        )
        out["semantic_fk"].append(
            {
                "source": out["columns"][(position + 1) * COLUMNS + 3]["id"],
                "target": attribute["id"],
            }
        )
    out["tags"] = [{"id": uid(), "name": f"timing tag {g}"} for g in range(TAGS)]
    for kind, nodes, total in (
        ("tagged_tables", out["tables"], 1_000),
        ("tagged_columns", out["columns"], 4_000),
    ):
        pairs = {
            (rng.choice(nodes)["id"], rng.choice(out["tags"])["id"])
            for _ in range(total)
        }
        out[kind] = [{"item": item, "tag": tag} for item, tag in pairs]
    return out


# ---------------------------------------------------------------------------
# Loading it
# ---------------------------------------------------------------------------


def _load_relate(catalog: dict[str, list[dict[str, Any]]]) -> None:
    from auto_ontology.store import graph_schema

    for label, key in (
        ("Database", "databases"),
        ("Schema", "schemas"),
        ("Table", "tables"),
        ("Column", "columns"),
    ):
        model = graph_schema.node(label)
        parent = model.parent
        statement = "UNWIND $rows AS row\n"
        if parent is not None:
            statement += f"MATCH (p:{parent[0]} {{id: row.{parent[1]}}})\n"
        statement += f"CREATE (n:{label}) SET n = row SET n += $prov\n"
        if parent is not None:
            statement += "CREATE (p)-[c:CONTAINS]->(n) SET c += $prov"
        cypher.write_rows(statement, [model.created(row) for row in catalog[key]])
    support.index_foreign_lookups()
    cypher.write_rows(
        "UNWIND $rows AS row CREATE (g:Tag) SET g = row SET g += $prov",
        [{**tag, "name_key": tag["name"]} for tag in catalog["tags"]],
    )
    cypher.write_rows(
        "UNWIND $rows AS row CREATE (m:Term) SET m = row SET m += $prov",
        catalog["terms"],
    )
    cypher.write_rows(
        "UNWIND $rows AS row MATCH (m:Term {id: row.term_id})\n"
        "CREATE (a:ColumnAttribute) SET a = row SET a += $prov\n"
        "CREATE (a)-[r:PROPERTY_OF]->(m) SET r += $prov",
        catalog["attributes"],
    )
    for key, source, kind, target in (
        ("fks", "Column", "FOREIGN_KEY", "Column"),
        ("table_joins", "Table", "JOIN", "Table"),
        ("joins", "Column", "JOIN", "Column"),
        ("unions", "Column", "UNION", "Column"),
        ("represents", "Table", "REPRESENTS", "Term"),
        ("has_attribute", "Column", "HAS_ATTRIBUTE", "ColumnAttribute"),
        ("semantic_fk", "Column", "SEMANTIC_FK", "ColumnAttribute"),
    ):
        cypher.write_rows(
            f"UNWIND $rows AS row MATCH (a:{source} {{id: row.source}})\n"
            f"MATCH (b:{target} {{id: row.target}})\n"
            f"CREATE (a)-[r:{kind}]->(b) SET r += $prov",
            catalog[key],
        )
    for key, label in (("tagged_tables", "Table"), ("tagged_columns", "Column")):
        cypher.write_rows(
            f"UNWIND $rows AS row MATCH (a:{label} {{id: row.item}})\n"
            "MATCH (g:Tag {id: row.tag}) CREATE (a)-[r:TAGGED]->(g) SET r += $prov",
            catalog[key],
        )


def _rondb_rows(catalog: dict[str, list[dict[str, Any]]]) -> list[tuple[Any, list]]:
    from auto_ontology.dal import schema as s

    return [
        (s.catalog_database, catalog["databases"]),
        (s.catalog_schema, catalog["schemas"]),
        (s.catalog_table, catalog["tables"]),
        (s.catalog_column, catalog["columns"]),
        (s.tag, catalog["tags"]),
        (s.term, catalog["terms"]),
        (
            s.column_attribute,
            [
                {k: v for k, v in a.items() if k != "term_id"}
                for a in catalog["attributes"]
            ],
        ),
        (
            s.column_attribute__term,
            [
                {"attribute_id": a["id"], "term_id": a["term_id"]}
                for a in catalog["attributes"]
            ],
        ),
        (
            s.table__term,
            [
                {"table_id": r["source"], "term_id": r["target"]}
                for r in catalog["represents"]
            ],
        ),
        *(
            (
                table,
                [
                    {"column_id": r["source"], "attribute_id": r["target"]}
                    for r in catalog[key]
                ],
            )
            for table, key in (
                (s.column__has_attribute, "has_attribute"),
                (s.column__semantic_fk, "semantic_fk"),
            )
        ),
        (
            s.column__foreign_key,
            [
                {"source_column_id": r["source"], "target_column_id": r["target"]}
                for r in catalog["fks"]
            ],
        ),
        (
            s.table__join,
            [
                {"source_table_id": r["source"], "target_table_id": r["target"]}
                for r in catalog["table_joins"]
            ],
        ),
        *(
            (
                table,
                [
                    {"source_column_id": r["source"], "target_column_id": r["target"]}
                    for r in catalog[key]
                ],
            )
            for table, key in ((s.column__join, "joins"), (s.column__union, "unions"))
        ),
        (
            s.tag_target,
            [
                {
                    "id": str(uuid.uuid4()),
                    "tag_id": r["tag"],
                    "table_id": r["item"] if key == "tagged_tables" else None,
                    "column_id": r["item"] if key == "tagged_columns" else None,
                }
                for key in ("tagged_tables", "tagged_columns")
                for r in catalog[key]
            ],
        ),
    ]


def _load_rondb(catalog: dict[str, list[dict[str, Any]]]) -> None:
    from auto_ontology.dal.session import store

    for table, rows in _rondb_rows(catalog):
        for batch in cypher.batches(rows, 1000):
            store().query_write(table.insert(), batch)


def _unload_rondb(catalog: dict[str, list[dict[str, Any]]]) -> None:
    """Children first, a batch per transaction: one cascade from the
    databases would change more rows than NDB allows in one."""
    from auto_ontology.dal import schema as s
    from auto_ontology.dal.session import store

    for table, key, size in (
        (s.tag, "tags", 50),
        (s.column_attribute, "attributes", 500),
        (s.term, "terms", 500),
    ):
        for batch in cypher.batches([row["id"] for row in catalog[key]], size):
            store().query_write(table.delete().where(table.c.id.in_(batch)))
    for table, key in (
        (s.catalog_column, "columns"),
        (s.catalog_table, "tables"),
        (s.catalog_schema, "schemas"),
        (s.catalog_database, "databases"),
    ):
        for batch in cypher.batches([row["id"] for row in catalog[key]], 500):
            store().query_write(table.delete().where(table.c.id.in_(batch)))


# ---------------------------------------------------------------------------
# The reads
# ---------------------------------------------------------------------------


def _reads(
    catalog: dict[str, list[dict[str, Any]]], prefix: str
) -> list[tuple[str, Callable[[], Any]]]:
    """``(name, call)`` for every read of the group, on the modules under
    *prefix*: ``auto_ontology`` or ``auto_ontology.dal_graph``."""
    import importlib

    ds = importlib.import_module(
        "auto_ontology.dal.datasources"
        if prefix == "auto_ontology"
        else f"{prefix}.datasources"
    )
    schemas = importlib.import_module(f"{prefix}.catalog.store.schemas")
    db = importlib.import_module(f"{prefix}.catalog.store.db")
    rows = importlib.import_module(f"{prefix}.catalog.store.rows")
    queries = importlib.import_module(f"{prefix}.catalog.store.queries")

    database = catalog["databases"][1]
    schema = catalog["schemas"][7]
    # A table that represents a term, and its column that has an attribute.
    table = catalog["tables"][775]
    column = catalog["columns"][775 * COLUMNS + 1]
    tables_df = pd.DataFrame(
        [
            {"table_schema": "schema_2", "table_name": f"table_2_{t}"}
            for t in range(TABLES)
        ]
    )
    columns_df = pd.DataFrame(
        [
            {
                "table_schema": "schema_2",
                "table_name": "table_2_5",
                "column_name": f"col_{c}",
            }
            for c in range(1, COLUMNS)
        ]
    )
    named = type("Named", (), {"get_name": lambda self: database["name"]})()
    some_tables = [t["id"] for t in catalog["tables"][700:710]]
    some_columns = [c["id"] for c in catalog["columns"][9000:9023]]
    return [
        ("fetch_databases", lambda: ds.fetch_databases()),
        (
            "fetch_schemas_for_database",
            lambda: ds.fetch_schemas_for_database(database["id"]),
        ),
        ("fetch_all_schema_ids", lambda: ds.fetch_all_schema_ids()),
        (
            "fetch_schema_ids_for_database",
            lambda: ds.fetch_schema_ids_for_database(database["name"]),
        ),
        (
            "fetch_schemas_by_ids(1 schema)",
            lambda: ds.fetch_schemas_by_ids([schema["id"]]),
        ),
        ("fetch_schemas_by_ids(all 34,500 rows)", lambda: ds.fetch_schemas_by_ids()),
        ("fetch_sorted_tables (1,500)", lambda: ds.fetch_sorted_tables()),
        ("fetch_table_by_id", lambda: ds.fetch_table_by_id(table["id"])),
        ("fetch_table_by_name", lambda: ds.fetch_table_by_name(table["name"])),
        ("fetch_join_neighbors", lambda: ds.fetch_join_neighbors(table["id"])),
        ("fetch_join_edges (9,250)", lambda: ds.fetch_join_edges()),
        ("count_columns_for_table", lambda: ds.count_columns_for_table(table["id"])),
        (
            "fetch_parent_table_id_for_column",
            lambda: ds.fetch_parent_table_id_for_column(column["id"]),
        ),
        (
            "fetch_col_table_contexts(23)",
            lambda: ds.fetch_col_table_contexts(some_columns),
        ),
        (
            "fetch_tables_for_schema (100)",
            lambda: ds.fetch_tables_for_schema(schema["id"]),
        ),
        (
            "fetch_all_tables_without_term (500)",
            lambda: ds.fetch_all_tables_without_term(database["name"]),
        ),
        ("fetch_columns_for_table", lambda: ds.fetch_columns_for_table(table["id"])),
        (
            "fetch_columns_for_table(page)",
            lambda: ds.fetch_columns_for_table(table["id"], skip=10, limit=5),
        ),
        ("fetch_tables_by_ids(10)", lambda: ds.fetch_tables_by_ids(some_tables)),
        (
            "fetch_table_column_names(db, 11,500)",
            lambda: ds.fetch_table_column_names(database["name"]),
        ),
        ("fetch_table_context", lambda: ds.fetch_table_context(table["id"])),
        (
            "fetch_tables_and_columns_by_node_ids(33)",
            lambda: ds.fetch_tables_and_columns_by_node_ids(some_tables + some_columns),
        ),
        (
            "fetch_bridge_table_candidates(db)",
            lambda: ds.fetch_bridge_table_candidates(database["name"]),
        ),
        (
            "find_column_id_by_table_and_name(db)",
            lambda: ds.find_column_id_by_table_and_name(
                table["name"].upper(), "COL_5", database["name"]
            ),
        ),
        (
            "find_column_id_by_table_and_name",
            lambda: ds.find_column_id_by_table_and_name(table["name"], "col_5"),
        ),
        (
            "find_table_id_by_name(db)",
            lambda: ds.find_table_id_by_name(table["name"].upper(), database["name"]),
        ),
        ("find_table_id_by_name", lambda: ds.find_table_id_by_name(table["name"])),
        (
            "find_table_key_columns",
            lambda: ds.find_table_key_columns(table["name"], database["name"]),
        ),
        ("fetch_table_key_profile", lambda: ds.fetch_table_key_profile(table["id"])),
        (
            "fetch_node_properties_by_id(Column)",
            lambda: ds.fetch_node_properties_by_id(column["id"], ["Table", "Column"]),
        ),
        ("fetch_item_by_id(Table)", lambda: ds.fetch_item_by_id(table["id"], "Table")),
        (
            "get_schema_tables",
            lambda: schemas.get_schema_tables(database["name"], "schema_2"),
        ),
        (
            "get_schema_columns (2,300)",
            lambda: schemas.get_schema_columns(database["name"], "schema_2"),
        ),
        (
            "get_schemas_ids_and_names",
            lambda: schemas.get_schemas_ids_and_names(database_name=database["name"]),
        ),
        (
            "get_table_ids",
            lambda: schemas.get_table_ids(tables_df.copy(), database["name"]),
        ),
        (
            "get_column_ids",
            lambda: schemas.get_column_ids(columns_df.copy(), database["name"]),
        ),
        (
            "load_schema_from_graph",
            lambda: schemas.load_schema_from_graph(database["name"], "schema_2"),
        ),
        ("db_exists", lambda: db.db_exists(named)),
        (
            "resolve_id(Column, by id)",
            lambda: rows.resolve_id("Column", {"id": column["id"]}),
        ),
        (
            "resolve_id(Schema, by name)",
            lambda: rows.resolve_id(
                "Schema", {"database_name": database["name"], "name": "schema_2"}
            ),
        ),
        ("get_sql_by_full_query", lambda: queries.get_sql_by_full_query("SELECT 1")),
        ("load_sqls_to_tables", lambda: queries.load_sqls_to_tables()),
    ]


def _time(reads: list[tuple[str, Callable[[], Any]]]) -> dict[str, tuple[float, float]]:
    found: dict[str, tuple[float, float]] = {}
    for name, read in reads:
        read()
        times = []
        for _ in range(RUNS):
            started = time.perf_counter()
            read()
            times.append((time.perf_counter() - started) * 1000)
        found[name] = (statistics.median(times), max(times))
    return found


@pytest.fixture
def catalog() -> Iterator[dict[str, list[dict[str, Any]]]]:
    from auto_ontology.infra.mysql import store_configured

    if not store_configured():
        pytest.skip("MYSQL_* not set")
    built = _catalog()
    _unload_rondb(built)
    yield built
    _unload_rondb(built)


def test_print_catalog_read_timings(
    catalog: dict[str, list[dict[str, Any]]], tmp_path: Path
) -> None:
    started = time.perf_counter()
    _load_rondb(catalog)
    rondb_load = time.perf_counter() - started
    rondb = _time(_reads(catalog, "auto_ontology"))

    with support.graph_job(tmp_path):
        started = time.perf_counter()
        _load_relate(catalog)
        relate_load = time.perf_counter() - started
        counts = support.graph_counts()
        graph = _time(_reads(catalog, "auto_ontology.dal_graph"))

    print(f"\nrelate store: {counts[0]} nodes, {counts[1]} relationships")
    print(f"loaded in {relate_load:.1f} s on relate, {rondb_load:.1f} s on RonDB")
    print(f"{'read':45} {'relate med':>10} {'worst':>8} {'RonDB med':>10} {'worst':>8}")
    for name, (median, worst) in graph.items():
        sql_median, sql_worst = rondb[name]
        print(
            f"{name:45} {median:10.2f} {worst:8.2f} {sql_median:10.2f} {sql_worst:8.2f}"
        )
