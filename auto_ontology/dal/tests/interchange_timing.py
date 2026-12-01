# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The model interchange's reads and the largest import at the reference
size, and a reset of one database, against thresholds, with the import's
transaction size against the WAL cap.

Not collected with the suite: run it by naming the file, with the suite's
environment:

    uv run pytest auto_ontology/dal/tests/interchange_timing.py -s -p no:cacheprovider

The store is :mod:`.analyses_timing`'s: 3 databases of 500 tables of 23
columns with their keys, joins and tags, a Term with an attribute on every
fifth table, 600 SQL attributes, 300 analyses. Each read runs 20 times after
one run that is not counted; the table prints the median and the worst in
milliseconds, and the test fails when a median is over its threshold in
:data:`THRESHOLDS_MS` (:mod:`.catalog_timing`).

The largest import is the export of the whole store, every id rewritten, into
an empty one: once as one transaction, the most any import could put in one
record, in a store opened with a record limit of half relate's 256 MiB cap
per record, so that it commits only under it, with the bytes its commit
added to the WAL; and once committing statement by statement on the candidate,
as the app and the import job run it (plan D30; the checkpoints between
commits truncate the WAL, so it has no size to compare). The analyses'
statements name no table, so the document gives each one that reads a table
of its database. Last, the semantic layer and then the catalog of one
database are reset once. The two imports and the resets are timed once each,
against :data:`ONCE_THRESHOLDS_S`.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from auto_ontology.dal.tests import analyses_timing, catalog_timing, support

Catalog = dict[str, list[dict[str, Any]]]


def _reads(catalog: Catalog) -> list[tuple[str, Callable[[], Any]]]:
    from auto_ontology.dal import model_interchange as mi

    database = catalog["databases"][1]["id"]
    every = [row["id"] for row in catalog["databases"]]
    return [
        ("validate_database_ids(3)", lambda: mi.validate_database_ids(every)),
        ("fetch_export_rows(one database)", lambda: mi.fetch_export_rows([database])),
        ("fetch_export_rows(all three)", lambda: mi.fetch_export_rows([])),
    ]


def _document(catalog: Catalog, seed: str) -> Any:
    """The export of the whole store under foreign ids, its analyses each
    reading one of their database's tables."""
    from auto_ontology.dal import model_interchange as mi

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
    copied = support.reid(document, seed, "")
    for database, name in zip(copied.data_layer.databases, names, strict=True):
        for schema in database.schemas:
            schema.database_name = f"{seed} {name}"
    return copied


def _import(document: Any, *, one_transaction: bool) -> tuple[dict[str, Any], float]:
    from auto_ontology.dal import model_interchange as mi
    from auto_ontology.store.context import graph_transaction

    started = time.perf_counter()
    if one_transaction:
        with graph_transaction():
            summary = mi.apply_import_model(document, replace=False)
    else:
        summary = mi.apply_import_model(document, replace=False)
    return summary, time.perf_counter() - started


@pytest.fixture
def catalog() -> tuple[Catalog, Catalog]:
    from auto_ontology.infra.mysql import store_configured

    if not store_configured():
        pytest.skip("MYSQL_* not set")
    built = catalog_timing._catalog()
    return built, analyses_timing._analyses(built)


#: Milliseconds each read's median may take.
THRESHOLDS_MS: dict[str, float] = {
    "validate_database_ids(3)": 5.0,
    "fetch_export_rows(one database)": 1000,
    "fetch_export_rows(all three)": 3200,
}
#: Seconds each of the steps timed once may take.
ONCE_THRESHOLDS_S: dict[str, float] = {
    "reset the semantic layer of a database": 1.0,
    "reset the catalog of a database": 2.4,
    "import the whole store, one transaction": 1650,
    "import the whole store, statement by statement": 420,
}


def test_interchange_within_its_thresholds(
    catalog: tuple[Catalog, Catalog], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from auto_ontology.dal import reset

    monkeypatch.setenv("RELATE_WAL_PAYLOAD_LIMIT", str(support.HALF_WAL_CAP))
    built, extra = catalog
    database = built["databases"][0]["name"]
    once: dict[str, float] = {}
    with support.graph_job(tmp_path / "reads") as job:
        catalog_timing._load_relate(built)
        analyses_timing._load_relate(built, extra)
        support.settle(job)
        counts = support.graph_counts()
        timings = catalog_timing._time(_reads(built))
        documents = [_document(built, seed) for seed in ("one", "many")]
        started = time.perf_counter()
        reset.delete_semantic_graph(database)
        once["reset the semantic layer of a database"] = time.perf_counter() - started
        started = time.perf_counter()
        reset.delete_data_graph(database)
        once["reset the catalog of a database"] = time.perf_counter() - started

    with support.graph_job(tmp_path / "one") as job:
        before = support.wal_bytes(job)
        one, once["import the whole store, one transaction"] = _import(
            documents[0], one_transaction=True
        )
        wal = support.wal_bytes(job) - before
        imported = support.graph_counts()

    with support.graph_job(tmp_path / "many"):
        many, once["import the whole store, statement by statement"] = _import(
            documents[1], one_transaction=False
        )

    print(f"\nrelate store: {counts[0]} nodes, {counts[1]} relationships")
    over = support.over_thresholds("interchange reads", timings, THRESHOLDS_MS)
    print(f"\n{'timed once':56} {'s':>9} {'limit':>9}")
    for name, seconds in once.items():
        limit = ONCE_THRESHOLDS_S.get(name)
        shown = "-" if limit is None else f"{limit:.0f}"
        print(f"{name:56} {seconds:9.1f} {shown:>9}")
        if limit is None or seconds > limit:
            over.append(f"{name}: {seconds:.1f} s against {shown}")
    print(
        f"the import made {imported[0]} nodes, {imported[1]} relationships, "
        f"created {one['created']}"
    )
    print(
        f"WAL bytes of the one transaction: {wal} ({wal / 2**20:.1f} MiB, "
        f"{100 * wal / support.WAL_CAP:.1f}% of the 256 MiB cap); it committed "
        f"under a record limit of {support.HALF_WAL_CAP // 2**20} MiB"
    )
    assert one["created"] == many["created"]
    assert not over, over
