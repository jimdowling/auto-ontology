# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The analyses group's reads at the reference size, on relate and on RonDB.

Not collected with the suite: run it by naming the file, with the suite's
environment:

    uv run pytest auto_ontology/dal_graph/tests/analyses_timing.py -s -p no:cacheprovider

The catalog is :mod:`.catalog_timing`'s: 3 databases of 500 tables of 23
columns with a Term on every fifth table. On it this adds two SQL attributes
per Term, each with a statement of its own that reads the Term's table and the
next one; 200 custom analyses reading two tables each and 100 suggestions;
200 PQL analyses, 100 acronyms, and a zone over the second database. Each
read runs 20 times on each store after one run that is not counted; the table
prints the median and the worst in milliseconds.
"""

from __future__ import annotations

import importlib
import random
import uuid
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest

from auto_ontology.dal_graph.tests import catalog_timing, support
from auto_ontology.store import cypher, graph_schema

Catalog = dict[str, list[dict[str, Any]]]


def _analyses(catalog: Catalog, seed: int = 11) -> Catalog:
    rng = random.Random(seed)

    def uid() -> str:
        return str(uuid.UUID(int=rng.getrandbits(128), version=4))

    tables = catalog["tables"]
    position = {table["id"]: index for index, table in enumerate(tables)}
    out: Catalog = {
        key: []
        for key in (
            "sqls",
            "sql_tables",
            "attributes",
            "attribute_terms",
            "attribute_sqls",
            "analyses",
            "analysis_sqls",
            "pqls",
            "acronyms",
        )
    }

    def statement(text: str, table_ids: list[str]) -> str:
        sql = {"id": uid(), "sql_full_query": text}
        out["sqls"].append(sql)
        out["sql_tables"] += [{"sql": sql["id"], "table": t} for t in table_ids]
        return sql["id"]

    for link in catalog["represents"]:
        at = position[link["source"]]
        read = [tables[at]["id"], tables[at + 1]["id"]]
        for n in range(2):
            attribute = {
                "id": uid(),
                "name": f"timing sql attribute {at} {n}",
                "description": "A measure.",
                "expression": f"SELECT count(*) AS m{n} FROM {tables[at]['name']}",
                "source": "manual",
            }
            out["attributes"].append(attribute)
            out["attribute_terms"].append(
                {"attribute": attribute["id"], "term": link["target"]}
            )
            out["attribute_sqls"].append(
                {
                    "attribute": attribute["id"],
                    "sql": statement(f"{attribute['expression']} -- {at} {n}", read),
                }
            )
    for n in range(200):
        read = [t["id"] for t in rng.sample(tables, 2)]
        analysis = {"id": uid(), "name": f"timing analysis {n}", "description": "Q."}
        out["analyses"].append(analysis)
        out["analysis_sqls"].append(
            {"analysis": analysis["id"], "sql": statement(f"SELECT {n} AS a", read)}
        )
    database = catalog["databases"][1]["name"]
    for n in range(100):
        out["analyses"].append(
            {
                "id": uid(),
                "name": f"timing suggestion {n}",
                "description": "Why.",
                "origin": "suggested",
                "state": ("suggested", "certified", "rejected")[n % 3],
                "structured_query": {"database": database, "metrics": [f"m{n}"]},
            }
        )
    out["pqls"] = [
        {"id": uid(), "name": f"timing pql {n}", "description": "Who?", "pql": f"P {n}"}
        for n in range(200)
    ]
    out["acronyms"] = [
        {"id": uid(), "name": f"TA{n}", "description": f"Timing {n}"}
        for n in range(100)
    ]
    out["zone"] = [{"id": uid(), "name": "timing zone"}]
    return out


def _load_relate(catalog: Catalog, extra: Catalog) -> None:
    def created(label: str, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [graph_schema.node(label).created(row) for row in rows]

    for label, key in (
        ("Sql", "sqls"),
        ("SqlAttribute", "attributes"),
        ("CustomAnalysis", "analyses"),
        ("PqlAnalysis", "pqls"),
        ("Acronym", "acronyms"),
        ("Zone", "zone"),
    ):
        cypher.write_rows(
            f"UNWIND $rows AS row CREATE (n:{label}) SET n = row SET n += $prov",
            created(label, extra[key]),
        )
    for key, source, kind, target, ends in (
        ("sql_tables", "Sql", "SQL", "Table", ("sql", "table")),
        (
            "attribute_terms",
            "SqlAttribute",
            "PROPERTY_OF",
            "Term",
            ("attribute", "term"),
        ),
        ("attribute_sqls", "SqlAttribute", "HAS_SQL", "Sql", ("attribute", "sql")),
        ("analysis_sqls", "CustomAnalysis", "HAS_SQL", "Sql", ("analysis", "sql")),
    ):
        cypher.write_rows(
            f"UNWIND $rows AS row MATCH (a:{source} {{id: row.{ends[0]}}})\n"
            f"MATCH (b:{target} {{id: row.{ends[1]}}})\n"
            f"CREATE (a)-[r:{kind}]->(b) SET r += $prov",
            extra[key],
        )
    cypher.write(
        "MATCH (z:Zone {id: $zone}) MATCH (d:Database {id: $database})\n"
        "CREATE (z)-[r:ZONE_OF]->(d) SET r += $prov",
        zone=extra["zone"][0]["id"],
        database=catalog["databases"][1]["id"],
    )


def _rondb_rows(catalog: Catalog, extra: Catalog) -> list[tuple[Any, list]]:
    from auto_ontology.dal import schema as s

    return [
        (s.sql_query, extra["sqls"]),
        (
            s.sql_query__table,
            [
                {"sql_query_id": r["sql"], "table_id": r["table"]}
                for r in extra["sql_tables"]
            ],
        ),
        (s.sql_attribute, extra["attributes"]),
        (
            s.sql_attribute__term,
            [
                {"attribute_id": r["attribute"], "term_id": r["term"]}
                for r in extra["attribute_terms"]
            ],
        ),
        (
            s.sql_attribute__sql,
            [
                {"attribute_id": r["attribute"], "sql_query_id": r["sql"]}
                for r in extra["attribute_sqls"]
            ],
        ),
        (
            s.custom_analysis,
            [
                {
                    "origin": "person",
                    "state": "certified",
                    "structured_query": None,
                    **r,
                }
                for r in extra["analyses"]
            ],
        ),
        (
            s.custom_analysis__sql,
            [
                {"analysis_id": r["analysis"], "sql_query_id": r["sql"]}
                for r in extra["analysis_sqls"]
            ],
        ),
        (s.pql_analysis, extra["pqls"]),
        (s.acronyms, extra["acronyms"]),
        (s.zone, extra["zone"]),
        (
            s.zone_target,
            [
                {
                    "id": str(uuid.uuid4()),
                    "zone_id": extra["zone"][0]["id"],
                    "database_id": catalog["databases"][1]["id"],
                }
            ],
        ),
    ]


def _load_rondb(catalog: Catalog, extra: Catalog) -> None:
    from auto_ontology.dal.session import store

    for table, rows in _rondb_rows(catalog, extra):
        for batch in cypher.batches(rows, 1000):
            store().query_write(table.insert(), batch)


def _unload_rondb(extra: Catalog) -> None:
    from auto_ontology.dal import schema as s
    from auto_ontology.dal.session import store

    for table, key in (
        (s.sql_attribute, "attributes"),
        (s.custom_analysis, "analyses"),
        (s.sql_query, "sqls"),
        (s.pql_analysis, "pqls"),
        (s.acronyms, "acronyms"),
        (s.zone, "zone"),
    ):
        for batch in cypher.batches([row["id"] for row in extra[key]], 500):
            store().query_write(table.delete().where(table.c.id.in_(batch)))


def _reads(
    catalog: Catalog, extra: Catalog, prefix: str
) -> list[tuple[str, Callable[[], Any]]]:
    """``(name, call)`` for the group's reads on the modules under *prefix*."""
    sa = importlib.import_module(f"{prefix}.sql_attributes")
    ca = importlib.import_module(f"{prefix}.custom_analyses")
    pa = importlib.import_module(f"{prefix}.pql_analyses")
    ac = importlib.import_module(
        f"{prefix}.{'settings' if prefix == 'auto_ontology.dal' else 'acronyms'}"
    )
    candidates = importlib.import_module(f"{prefix}.candidates")

    zone = [extra["zone"][0]["id"]]
    database = catalog["databases"][1]["name"]
    attribute = extra["attributes"][250]
    term = next(
        r["term"] for r in extra["attribute_terms"] if r["attribute"] == attribute["id"]
    )
    terms = [r["term"] for r in extra["attribute_terms"][:40:2]]
    attribute_ids = [a["id"] for a in extra["attributes"][:50]]
    analysis = extra["analyses"][10]
    analysis_sql = next(
        s["sql_full_query"]
        for s in extra["sqls"]
        if s["id"]
        == next(
            r["sql"] for r in extra["analysis_sqls"] if r["analysis"] == analysis["id"]
        )
    )
    analysis_ids = [a["id"] for a in extra["analyses"][:20]]
    suggestion = extra["analyses"][-1]
    pql = extra["pqls"][50]
    pql_ids = [p["id"] for p in extra["pqls"][:20]]
    return [
        ("list_sql_attributes (600)", sa.list_sql_attributes),
        ("fetch_sql_attribute_counts (300 terms)", sa.fetch_sql_attribute_counts),
        (
            "fetch_sql_attribute_counts(zone)",
            lambda: sa.fetch_sql_attribute_counts(zone),
        ),
        (
            "fetch_sql_attribute_counts(20 terms)",
            lambda: sa.fetch_sql_attribute_counts(None, term_ids=terms),
        ),
        (
            "get_full_sql_attribute_by_id",
            lambda: sa.get_full_sql_attribute_by_id(attribute["id"]),
        ),
        (
            "get_full_sql_attribute_by_id(zone)",
            lambda: sa.get_full_sql_attribute_by_id(attribute["id"], zone),
        ),
        (
            "fetch_sql_attributes_by_term_id",
            lambda: sa.fetch_sql_attributes_by_term_id(term),
        ),
        (
            "fetch_sql_attributes_by_term_id(zone)",
            lambda: sa.fetch_sql_attributes_by_term_id(term, zone),
        ),
        (
            "count_sql_attributes_by_term_id(zone)",
            lambda: sa.count_sql_attributes_by_term_id(term, zone),
        ),
        ("find_attr_by_name", lambda: sa.find_attr_by_name(attribute["name"], None)),
        (
            "find_attr_by_expression",
            lambda: sa.find_attr_by_expression(
                term_id=term, expression="SELECT 1", exclude_id=None
            ),
        ),
        (
            "get_sql_attribute_by_id",
            lambda: sa.get_sql_attribute_by_id(attribute["id"]),
        ),
        (
            "fetch_sql_attributes_with_sql(50)",
            lambda: sa.fetch_sql_attributes_with_sql(attribute_ids),
        ),
        (
            "fetch_tables_from_sql_attributes(50)",
            lambda: sa.fetch_tables_from_sql_attributes(attribute_ids),
        ),
        (
            "fetch_sql_attribute_docs",
            lambda: sa.fetch_sql_attribute_docs(attribute["id"]),
        ),
        ("list_custom_analyses (all)", lambda: ca.list_custom_analyses()),
        (
            "list_custom_analyses(page)",
            lambda: ca.list_custom_analyses(skip=40, limit=20),
        ),
        ("list_custom_analyses(zone)", lambda: ca.list_custom_analyses(zone)),
        ("count_custom_analyses(zone)", lambda: ca.count_custom_analyses(zone)),
        (
            "find_analysis_by_name",
            lambda: ca.find_analysis_by_name(analysis["name"], None),
        ),
        ("find_analysis_by_sql", lambda: ca.find_analysis_by_sql(analysis_sql, None)),
        (
            "get_custom_analysis_by_id",
            lambda: ca.get_custom_analysis_by_id(analysis["id"]),
        ),
        ("fetch_custom_analyses (200)", ca.fetch_custom_analyses),
        (
            "fetch_custom_analyses_with_sql(20)",
            lambda: ca.fetch_custom_analyses_with_sql(analysis_ids),
        ),
        (
            "fetch_tables_from_custom_analyses(20)",
            lambda: ca.fetch_tables_from_custom_analyses(analysis_ids),
        ),
        ("custom_analysis_exists(db)", lambda: ca.custom_analysis_exists(database)),
        ("_custom_analysis_docs (all)", lambda: ca._custom_analysis_docs(None)),
        (
            "fetch_database_name_for_analysis",
            lambda: ca.fetch_database_name_for_analysis(analysis["id"]),
        ),
        ("list_suggestions(db)", lambda: ca.list_suggestions(database)),
        ("get_suggestion", lambda: ca.get_suggestion(suggestion["id"])),
        ("list_pql_analyses(page)", lambda: pa.list_pql_analyses(skip=40, limit=20)),
        ("count_pql_analyses(search)", lambda: pa.count_pql_analyses(search="pql 1")),
        (
            "find_pql_analysis_by_name",
            lambda: pa.find_pql_analysis_by_name(pql["name"], None),
        ),
        (
            "find_pql_analysis_by_pql",
            lambda: pa.find_pql_analysis_by_pql(pql["pql"], None),
        ),
        (
            "fetch_pql_analyses_by_ids(20)",
            lambda: pa.fetch_pql_analyses_by_ids(pql_ids),
        ),
        ("_pql_analysis_docs (all)", lambda: pa._pql_analysis_docs(None)),
        ("list_acronyms (100)", ac.list_acronyms),
        ("find_acronym", lambda: ac.find_acronym("TA50")),
        (
            "expand_info(10 SqlAttributes, 10 CustomAnalyses)",
            lambda: candidates.expand_info(
                [{"id": a, "label": "SqlAttribute"} for a in attribute_ids[:10]]
                + [{"id": a, "label": "CustomAnalysis"} for a in analysis_ids[:10]]
            ),
        ),
    ]


@pytest.fixture
def catalog() -> Iterator[tuple[Catalog, Catalog]]:
    from auto_ontology.infra.mysql import store_configured

    if not store_configured():
        pytest.skip("MYSQL_* not set")
    built = catalog_timing._catalog()
    extra = _analyses(built)
    _unload_rondb(extra)
    catalog_timing._unload_rondb(built)
    yield built, extra
    _unload_rondb(extra)
    catalog_timing._unload_rondb(built)


def test_print_analyses_read_timings(
    catalog: tuple[Catalog, Catalog], tmp_path: Path
) -> None:
    built, extra = catalog
    catalog_timing._load_rondb(built)
    _load_rondb(built, extra)
    rondb = catalog_timing._time(_reads(built, extra, "auto_ontology.dal"))

    with support.graph_job(tmp_path):
        catalog_timing._load_relate(built)
        _load_relate(built, extra)
        counts = support.graph_counts()
        graph = catalog_timing._time(_reads(built, extra, "auto_ontology.dal_graph"))

    print(f"\nrelate store: {counts[0]} nodes, {counts[1]} relationships")
    print(f"{'read':50} {'relate med':>10} {'worst':>8} {'RonDB med':>10} {'worst':>8}")
    for name, (median, worst) in graph.items():
        sql_median, sql_worst = rondb[name]
        print(
            f"{name:50} {median:10.2f} {worst:8.2f} {sql_median:10.2f} {sql_worst:8.2f}"
        )
