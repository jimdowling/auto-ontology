# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The vectors store at the reference size: 36,000 objects.

Not collected with the suite, and needs no RonDB: run it as a module, with a
scratch directory and a dimension,

    uv run python -m auto_ontology.vectors.tests.vectors_timing <dir> 1024

It builds a graph of 3 databases of 500 tables of 20 columns, a Term per
table, 2,500 ColumnAttributes, 300 SqlAttributes, 150 CustomAnalyses and 50
PqlAnalyses, and prints what reconciling it into an empty vectors store
takes with an embedder that answers at once, what the store costs on disk, to
open and in memory in a fresh process, a search's latency per filter shape
with the check against the graph, with four searches at once and through a
chat worker's socket, and what a copy of the closed store takes: ``relate
clone``, a plain copy, and the digests a publication's manifest computes.
"""

from __future__ import annotations

import json
import os
import shutil
import statistics
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import relate

from auto_ontology.store import context, graph_schema, manifest
from auto_ontology.store.files import copy_tree
from auto_ontology.vdb import DATA_VDB_COLLECTION, SEMANTIC_VDB_COLLECTION
from auto_ontology.vdb.relate import RelateVDB
from auto_ontology.vectors import render, schema
from auto_ontology.vectors.documents import EmbeddingSpace
from auto_ontology.vectors.reconcile import reconcile
from auto_ontology.vectors.remote import RemoteVectors, VectorsServer
from auto_ontology.vectors.store import VectorsStore
from auto_ontology.vectors.tests.support import LocalStore

DATABASES, TABLES, COLUMNS = 3, 500, 20
ATTRIBUTES, SQL_ATTRIBUTES, ANALYSES, PQL = 2500, 300, 150, 50
SEARCHES = 60


def _rss_mb() -> float:
    with open("/proc/self/status") as status:
        for line in status:
            if line.startswith("VmRSS"):
                return int(line.split()[1]) / 1024
    return 0.0


def _du(path: Path) -> int:
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())


def _write(db: relate.Connection, statement: str, rows: list[dict[str, Any]]) -> None:
    for start in range(0, len(rows), 2000):
        db.execute(statement, {"rows": rows[start : start + 2000]})


def build_graph(path: Path) -> None:
    """The reference graph, written straight to a closed store at ``path``."""
    rng = np.random.default_rng(3)
    db = relate.connect(str(path))
    graph_schema.initialise(db)
    databases = [{"id": f"db{d}", "name": f"db{d}"} for d in range(DATABASES)]
    schemas = [
        {"id": f"s{d}", "database_id": f"db{d}", "name": "public"}
        for d in range(DATABASES)
    ]
    tables, columns, terms, represents = [], [], [], []
    for d in range(DATABASES):
        for t in range(TABLES):
            table = f"t{d}_{t}"
            tables.append(
                {
                    "id": table,
                    "schema_id": f"s{d}",
                    "name": f"table_{t}",
                    "description": f"Table {t} of database {d}." if t % 2 else None,
                }
            )
            terms.append(
                {
                    "id": f"term{d}_{t}",
                    "name": f"Term {d} {t}",
                    "description": f"What table {t} holds.",
                }
            )
            represents.append({"source": table, "target": f"term{d}_{t}"})
            for c in range(COLUMNS):
                columns.append(
                    {
                        "id": f"c{d}_{t}_{c}",
                        "table_id": table,
                        "name": f"column_{c}",
                        "data_type": "integer" if c % 3 else "text",
                        "description": f"Column {c} of table {t}." if c % 2 else None,
                        "sample_values": json.dumps(
                            [int(v) for v in rng.integers(0, 1000, 6)]
                        ),
                        "ordinal_position": c + 1,
                        "is_unique": c == 0,
                    }
                )
    _write(db, "UNWIND $rows AS r CREATE (n:Database) SET n = r", databases)
    _write(db, "UNWIND $rows AS r CREATE (n:Schema) SET n = r", schemas)
    _write(db, "UNWIND $rows AS r CREATE (n:Table) SET n = r", tables)
    _write(db, "UNWIND $rows AS r CREATE (n:Column) SET n = r", columns)
    _write(
        db, "UNWIND $rows AS r CREATE (n:Term) SET n = r, n.source = 'semantic'", terms
    )
    contains = (
        [{"source": s["database_id"], "target": s["id"]} for s in schemas],
        [{"source": t["schema_id"], "target": t["id"]} for t in tables],
        [{"source": c["table_id"], "target": c["id"]} for c in columns],
    )
    for parent, child, rows in zip(
        ("Database", "Schema", "Table"),
        ("Schema", "Table", "Column"),
        contains,
        strict=True,
    ):
        _write(
            db,
            f"UNWIND $rows AS r MATCH (a:{parent}) WHERE a.id = r.source MATCH (b:{child}) WHERE b.id = r.target CREATE (a)-[:CONTAINS]->(b)",
            rows,
        )
    _write(
        db,
        "UNWIND $rows AS r MATCH (a:Table) WHERE a.id = r.source MATCH (b:Term) WHERE b.id = r.target CREATE (a)-[:REPRESENTS]->(b)",
        represents,
    )
    attributes, has, of = [], [], []
    for n in range(ATTRIBUTES):
        table = tables[n % len(tables)]
        column = n // len(tables)
        term = represents[n % len(tables)]["target"]
        attributes.append(
            {
                "id": f"a{n}",
                "name": f"attribute {n}",
                "term_name": terms[n % len(tables)]["name"],
                "source_column": f"column_{column}",
                "table_id": table["id"],
                "datatype": "integer",
                "source": "semantic",
            }
        )
        has.append({"source": f"c{table['id'][1:]}_{column}", "target": f"a{n}"})
        of.append({"source": f"a{n}", "target": term})
    _write(db, "UNWIND $rows AS r CREATE (n:ColumnAttribute) SET n = r", attributes)
    _write(
        db,
        "UNWIND $rows AS r MATCH (a:Column) WHERE a.id = r.source MATCH (b:ColumnAttribute) WHERE b.id = r.target CREATE (a)-[:HAS_ATTRIBUTE]->(b)",
        has,
    )
    _write(
        db,
        "UNWIND $rows AS r MATCH (a:ColumnAttribute) WHERE a.id = r.source MATCH (b:Term) WHERE b.id = r.target CREATE (a)-[:PROPERTY_OF]->(b)",
        of,
    )
    sqls, analyses, links = [], [], []
    for n in range(SQL_ATTRIBUTES + ANALYSES):
        table = tables[n * 7 % len(tables)]
        text = f"SELECT count(*) FROM {table['name']} WHERE n = {n}"
        sqls.append(
            {
                "id": f"sql{n}",
                "sql_full_query": text,
                "sql_hash": graph_schema.md5_hex(text),
            }
        )
        links.append(
            {
                "owner": f"q{n}",
                "sql": f"sql{n}",
                "table": table["id"],
                "term": represents[n * 7 % len(tables)]["target"],
            }
        )
    _write(db, "UNWIND $rows AS r CREATE (n:Sql) SET n = r", sqls)
    sql_attributes = [
        {
            "id": f"q{n}",
            "name": f"measure {n}",
            "description": f"Measure {n}.",
            "source": "sql",
            "certified": False,
            "pii_processed": False,
        }
        for n in range(SQL_ATTRIBUTES)
    ]
    analyses = [
        {
            "id": f"q{n}",
            "name": f"analysis {n}",
            "description": f"Analysis {n}.",
            "origin": "person",
            "state": "certified",
        }
        for n in range(SQL_ATTRIBUTES, SQL_ATTRIBUTES + ANALYSES)
    ]
    _write(db, "UNWIND $rows AS r CREATE (n:SqlAttribute) SET n = r", sql_attributes)
    _write(db, "UNWIND $rows AS r CREATE (n:CustomAnalysis) SET n = r", analyses)
    for label, owned in (
        ("SqlAttribute", links[:SQL_ATTRIBUTES]),
        ("CustomAnalysis", links[SQL_ATTRIBUTES:]),
    ):
        _write(
            db,
            f"UNWIND $rows AS r MATCH (a:{label}) WHERE a.id = r.owner MATCH (s:Sql) WHERE s.id = r.sql CREATE (a)-[:HAS_SQL]->(s)",
            owned,
        )
    _write(
        db,
        "UNWIND $rows AS r MATCH (s:Sql) WHERE s.id = r.sql MATCH (t:Table) WHERE t.id = r.table CREATE (s)-[:SQL]->(t)",
        links,
    )
    _write(
        db,
        "UNWIND $rows AS r MATCH (a:SqlAttribute) WHERE a.id = r.owner MATCH (t:Term) WHERE t.id = r.term CREATE (a)-[:PROPERTY_OF]->(t)",
        links[:SQL_ATTRIBUTES],
    )
    _write(
        db,
        "UNWIND $rows AS r CREATE (n:PqlAnalysis) SET n = r",
        [
            {
                "id": f"p{n}",
                "name": f"Question {n}?",
                "description": f"Answer {n}.",
                "pql": "PREDICT",
            }
            for n in range(PQL)
        ],
    )
    db.close()


class Embedder:
    """Answers at once: a random vector per text."""

    def __init__(self, dimension: int) -> None:
        self.dimension = dimension
        self.rng = np.random.default_rng(1)
        self.seconds = 0.0

    def __call__(self, texts: list[str]) -> list[list[float]]:
        started = time.perf_counter()
        vectors = (
            self.rng.standard_normal((len(texts), self.dimension))
            .astype(np.float32)
            .tolist()
        )
        self.seconds += time.perf_counter() - started
        return vectors


def _percentiles(samples: list[float]) -> str:
    ordered = sorted(samples)
    p95 = ordered[min(len(ordered) - 1, int(len(ordered) * 0.95))]
    return f"median {statistics.median(ordered) * 1e3:.1f} ms, p95 {p95 * 1e3:.1f} ms"


def _searches(
    vdb: RelateVDB, where: dict[str, Any] | None, dimension: int, seed: int
) -> list[float]:
    rng = np.random.default_rng(seed)
    times = []
    for _ in range(SEARCHES):
        query = rng.standard_normal(dimension).tolist()
        started = time.perf_counter()
        vdb.retrieval([query], top_k=10, where=where)
        times.append(time.perf_counter() - started)
    return times


SHAPES: list[tuple[str, str, dict[str, Any] | None]] = [
    ("Column, no filter but the label", DATA_VDB_COLLECTION, {"label": "Column"}),
    (
        "Column of one database",
        DATA_VDB_COLLECTION,
        {"label": "Column", "database_name": "db1"},
    ),
    ("Table", DATA_VDB_COLLECTION, {"label": "Table"}),
    (
        "ColumnAttribute, database, is_unique",
        SEMANTIC_VDB_COLLECTION,
        {"label": "ColumnAttribute", "database_name": "db1", "is_unique": True},
    ),
    (
        "Term or CustomAnalysis",
        SEMANTIC_VDB_COLLECTION,
        {"label": ["Term", "CustomAnalysis"]},
    ),
    ("semantic layer, no filter", SEMANTIC_VDB_COLLECTION, None),
]


def open_and_search(vectors_path: Path, graph_path: Path, dimension: int) -> None:
    """In a fresh process: open the closed vectors store read-only, load its
    index, and time the searches."""
    from auto_ontology.store.serving import Snapshot

    space = EmbeddingSpace("timing", dimension, False)
    before = _rss_mb()
    started = time.perf_counter()
    snapshot = Snapshot(vectors_path)
    opened = time.perf_counter() - started
    after_open = _rss_mb()
    vectors = VectorsStore.on(snapshot)
    started = time.perf_counter()
    vectors.search(DATA_VDB_COLLECTION, [1.0] * dimension, 1)
    indexed = time.perf_counter() - started
    print(f"  read-only open: {opened:.2f} s, RSS {before:.0f} -> {after_open:.0f} MB")
    print(
        f"  index loaded at the first search: {indexed:.2f} s, RSS {_rss_mb():.0f} MB"
    )
    with context.reading_snapshot(graph_path, readers=4):
        print(f"  RSS with the graph open too: {_rss_mb():.0f} MB")
        for name, collection, where in SHAPES:
            for check in (True, False):
                vdb = RelateVDB(
                    vectors, collection_name=collection, space=space, check=check
                )
                label = "checked" if check else "unchecked"
                print(
                    f"  search {name}, {label}: {_percentiles(_searches(vdb, where, dimension, 5))}"
                )
        vdb = RelateVDB(vectors, collection_name=DATA_VDB_COLLECTION, space=space)
        where = {"label": "Column", "database_name": "db1"}
        found: list[list[float]] = [[] for _ in range(4)]
        carried = [
            context.carry(
                lambda n=n: found[n].extend(_searches(vdb, where, dimension, n))
            )
            for n in range(4)
        ]
        threads = [threading.Thread(target=work) for work in carried]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        print(
            f"  search Column of one database, checked, four at once: {_percentiles([t for times in found for t in times])}"
        )
        _through_the_socket(vectors, space, where, dimension)
    snapshot.close()


def _through_the_socket(
    vectors: VectorsStore,
    space: EmbeddingSpace,
    where: dict[str, Any],
    dimension: int,
) -> None:
    """A chat worker's search: over the app's socket, its hits checked
    against the graph bound here, and the round trip of one search alone."""
    server = VectorsServer(vectors, space)
    remote = RemoteVectors(server.start())
    try:
        with context.with_vectors(remote):
            vdb = RelateVDB.bound(DATA_VDB_COLLECTION)
            print(
                "  search Column of one database, checked, through the socket: "
                f"{_percentiles(_searches(vdb, where, dimension, 9))}"
            )
        rng = np.random.default_rng(13)
        for name, searcher in (("in the process", vectors), ("socket", remote)):
            times = []
            for _ in range(SEARCHES):
                query = rng.standard_normal(dimension).tolist()
                started = time.perf_counter()
                searcher.search_documents(space, DATA_VDB_COLLECTION, query, 10, where)
                times.append(time.perf_counter() - started)
            print(f"  one search with its documents, {name}: {_percentiles(times)}")
    finally:
        remote.close()
        server.stop()


def main(root: Path, dimension: int) -> None:
    root.mkdir(parents=True, exist_ok=True)
    graph_path, vectors_path = (
        root / f"graph-{dimension}",
        root / f"vectors-{dimension}",
    )
    shutil.rmtree(graph_path, ignore_errors=True)
    shutil.rmtree(vectors_path, ignore_errors=True)
    started = time.perf_counter()
    build_graph(graph_path)
    print(
        f"dimension {dimension}: graph built in {time.perf_counter() - started:.1f} s"
    )
    space = EmbeddingSpace("timing", dimension, False)
    store = LocalStore(vectors_path)
    with context.reading_snapshot(graph_path):
        started = time.perf_counter()
        documents = render.documents()
        print(
            f"  render {len(documents)} documents from the graph: {time.perf_counter() - started:.2f} s"
        )
        embed = Embedder(dimension)
        vectors = VectorsStore.on(store)
        started = time.perf_counter()
        found = reconcile(vectors, embed, space)
        print(
            f"  reconcile into an empty store: {time.perf_counter() - started:.1f} s ({embed.seconds:.1f} s of it the embedder): {found}"
        )
        print(
            f"  RSS of the writer, graph snapshot and vectors candidate open, index not loaded: {_rss_mb():.0f} MB"
        )
        started = time.perf_counter()
        again = reconcile(vectors, embed, space)
        print(
            f"  reconcile again, nothing changed: {time.perf_counter() - started:.1f} s: {again}"
        )
    started = time.perf_counter()
    store.close()
    print(
        f"  close (checkpoint): {time.perf_counter() - started:.2f} s; on disk {_du(vectors_path) / 1e6:.0f} MB in {sum(1 for f in vectors_path.rglob('*') if f.is_file())} files"
    )
    copies: dict[str, Callable[[Path], Any]] = {
        "relate clone": lambda target: subprocess.run(
            ["relate", "clone", str(vectors_path), str(target)],
            check=True,
            capture_output=True,
        ),
        "copy": lambda target: copy_tree(vectors_path, target),
    }
    for name, copy in copies.items():
        target = root / f"copy-{dimension}"
        shutil.rmtree(target, ignore_errors=True)
        started = time.perf_counter()
        copy(target)
        print(f"  {name}: {time.perf_counter() - started:.2f} s")
        shutil.rmtree(target, ignore_errors=True)
    started = time.perf_counter()
    manifest.scan(vectors_path)
    print(
        f"  sha256 of every file (the manifest): {time.perf_counter() - started:.2f} s"
    )
    subprocess.run(
        [
            sys.executable,
            "-m",
            "auto_ontology.vectors.tests.vectors_timing",
            "--search",
            str(vectors_path),
            str(graph_path),
            str(dimension),
        ],
        check=True,
        env={**os.environ, "RELATE_LOAD_THREADS": "1"},
    )
    print(f"  vectors schema model {schema.VECTORS_MODEL}")


if __name__ == "__main__":
    if sys.argv[1] == "--search":
        open_and_search(Path(sys.argv[2]), Path(sys.argv[3]), int(sys.argv[4]))
    else:
        main(Path(sys.argv[1]), int(sys.argv[2]))
