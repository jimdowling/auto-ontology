# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The model interchange's reads and the largest import at the reference
size, and a reset of one database, on relate and on RonDB.

Not collected with the suite: run it by naming the file, with the suite's
environment:

    uv run pytest auto_ontology/dal_graph/tests/interchange_timing.py -s -p no:cacheprovider

The store is :mod:`.analyses_timing`'s: 3 databases of 500 tables of 23
columns with their keys, joins and tags, a Term with an attribute on every
fifth table, 600 SQL attributes, 300 analyses. Each read runs 20 times on
each store after one run that is not counted; the table prints the median and
the worst in milliseconds.

The largest import is the export of the whole store, every id rewritten, into
an empty one: once as one transaction, which is what a writing request makes
of it, with the bytes its commit added to the WAL against relate's 256 MiB
cap per record, and once committing statement by statement, as the import job
does outside a transaction block (whose WAL the checkpoints between commits
truncate, so it has no size to compare). The analyses' statements name no table, so
the document gives each one that reads a table of its database. Last, the
semantic layer and then the catalog of one database are reset once on each
store.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest

from auto_ontology.dal_graph.tests import (
    analyses_timing,
    catalog_timing,
    layers,
    support,
)
from auto_ontology.dal_graph.tests.interchange_scenario import reid

Catalog = dict[str, list[dict[str, Any]]]
WAL_CAP = 256 * 1024 * 1024


def _reads(catalog: Catalog, prefix: str) -> list[tuple[str, Callable[[], Any]]]:
    import importlib

    mi = importlib.import_module(f"{prefix}.model_interchange")
    database = catalog["databases"][1]["id"]
    every = [row["id"] for row in catalog["databases"]]
    return [
        ("validate_database_ids(3)", lambda: mi.validate_database_ids(every)),
        ("fetch_export_rows(one database)", lambda: mi.fetch_export_rows([database])),
        ("fetch_export_rows(all three)", lambda: mi.fetch_export_rows([])),
    ]


def _wal_bytes(job: Any) -> int:
    return sum(
        path.stat().st_size
        for path in (job._candidate / "wal").rglob("*")
        if path.is_file()
    )


def _document(catalog: Catalog, seed: str) -> Any:
    """The export of the whole store under foreign ids, its analyses each
    reading one of their database's tables."""
    from auto_ontology.dal_graph import model_interchange as mi

    document = mi.assemble_export_document(
        mi.fetch_export_rows([]),
        dialect_by_db_name={},
        sql_column_resolver=lambda sql, database_name: [],
    )
    first_column = {
        table.name: table.columns[0].id
        for database in document.data_layer.databases
        for schema in database.schemas
        for table in schema.tables
    }
    for n, analysis in enumerate(document.semantic_layer.custom_analyses):
        name = catalog["tables"][(n * 7) % 500]["name"]
        analysis.sql = f"SELECT count(*) AS a{n} FROM {name}"
        analysis.sql_column_is = [first_column[name]]
    names = [
        database.schemas[0].database_name for database in document.data_layer.databases
    ]
    copied = reid(document, seed, "")
    for database, name in zip(copied.data_layer.databases, names, strict=True):
        for schema in database.schemas:
            schema.database_name = f"{seed} {name}"
    return copied


def _import(document: Any, *, one_transaction: bool) -> tuple[dict[str, Any], float]:
    from auto_ontology.dal_graph import model_interchange as mi
    from auto_ontology.store.context import graph_transaction

    started = time.perf_counter()
    if one_transaction:
        with graph_transaction():
            summary = mi.apply_import_model(document, replace=False)
    else:
        summary = mi.apply_import_model(document, replace=False)
    return summary, time.perf_counter() - started


@pytest.fixture
def catalog() -> Iterator[tuple[Catalog, Catalog]]:
    from auto_ontology.infra.mysql import store_configured

    if not store_configured():
        pytest.skip("MYSQL_* not set")
    built = catalog_timing._catalog()
    extra = analyses_timing._analyses(built)
    analyses_timing._unload_rondb(extra)
    catalog_timing._unload_rondb(built)
    yield built, extra
    analyses_timing._unload_rondb(extra)
    catalog_timing._unload_rondb(built)


def test_print_interchange_timings(
    catalog: tuple[Catalog, Catalog], tmp_path: Path
) -> None:
    from auto_ontology.dal import reset as sql_reset
    from auto_ontology.dal_graph import reset

    built, extra = catalog
    catalog_timing._load_rondb(built)
    analyses_timing._load_rondb(built, extra)
    rondb = catalog_timing._time(_reads(built, "auto_ontology.dal"))
    database = built["databases"][0]["name"]
    started = time.perf_counter()
    sql_reset._delete_semantic_rows(database)
    rondb_semantic = time.perf_counter() - started
    started = time.perf_counter()
    sql_reset._delete_data_rows(database)
    rondb_data = time.perf_counter() - started

    with support.graph_job(tmp_path / "reads"), layers._routed_to_relate():
        catalog_timing._load_relate(built)
        analyses_timing._load_relate(built, extra)
        counts = support.graph_counts()
        graph = catalog_timing._time(_reads(built, "auto_ontology.dal_graph"))
        documents = [_document(built, seed) for seed in ("one", "many")]
        started = time.perf_counter()
        reset.delete_semantic_graph(database)
        relate_semantic = time.perf_counter() - started
        started = time.perf_counter()
        reset.delete_data_graph(database)
        relate_data = time.perf_counter() - started

    with support.graph_job(tmp_path / "one") as job, layers._routed_to_relate():
        before = _wal_bytes(job)
        one, one_seconds = _import(documents[0], one_transaction=True)
        wal = _wal_bytes(job) - before
        imported = support.graph_counts()

    with support.graph_job(tmp_path / "many"), layers._routed_to_relate():
        many, many_seconds = _import(documents[1], one_transaction=False)

    print(f"\nrelate store: {counts[0]} nodes, {counts[1]} relationships")
    print(f"{'read':45} {'relate med':>10} {'worst':>8} {'RonDB med':>10} {'worst':>8}")
    for name, (median, worst) in graph.items():
        sql_median, sql_worst = rondb[name]
        print(
            f"{name:45} {median:10.2f} {worst:8.2f} {sql_median:10.2f} {sql_worst:8.2f}"
        )
    print(
        f"reset semantic layer of {database}: relate {relate_semantic:.2f} s, "
        f"RonDB {rondb_semantic:.2f} s"
    )
    print(
        f"reset catalog of {database}: relate {relate_data:.2f} s, "
        f"RonDB {rondb_data:.2f} s"
    )
    print(
        f"import of the whole store, one transaction: {one_seconds:.1f} s, "
        f"{imported[0]} nodes, {imported[1]} relationships, created {one['created']}"
    )
    print(
        f"  WAL bytes of its commit: {wal} ({wal / 2**20:.1f} MiB, "
        f"{100 * wal / WAL_CAP:.1f}% of the 256 MiB cap)"
    )
    print(
        f"import of the whole store, statement by statement: {many_seconds:.1f} s, "
        f"created {many['created']}"
    )
    assert one["created"] == many["created"]
    assert wal < WAL_CAP
