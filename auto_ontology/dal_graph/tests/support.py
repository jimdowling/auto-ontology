# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What the tests of the relate data-access layer share.

:data:`SEAMS` is the switch of the catalog group, applied for the length of a
block instead of in the source: every place where storage-agnostic code
(``catalog/services``, ``catalog/parsers``, ``catalog/sql_parse``,
``catalog/diff``) reaches the store through ``auto_ontology.catalog.store``,
and every thread pool it hands store work to, which has to carry the graph
binding. The final switch makes these same changes in the source.
"""

from __future__ import annotations

import contextlib
import importlib
from collections.abc import Callable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any
from unittest import mock

from auto_ontology.store import context, graph_schema, history
from auto_ontology.store.files import LocalFileStore
from auto_ontology.store.lineage import Lineage
from auto_ontology.store.writer import Writer, first_start, writer

QUICK = {"poll_seconds": 0.05}


class CarryingExecutor(ThreadPoolExecutor):
    """A thread pool whose work runs with the submitter's graph binding."""

    def submit(self, fn: Callable[..., Any], /, *args: Any, **kwargs: Any) -> Future:
        return super().submit(context.carry(fn), *args, **kwargs)


_STORE = "auto_ontology.catalog.store"
_GRAPH = "auto_ontology.dal_graph.catalog.store"

#: ``(module, attribute, replacement)``: a replacement is ``module:attribute``
#: or the executor above.
SEAMS: tuple[tuple[str, str, Any], ...] = (
    *(
        ("auto_ontology.catalog.services.schema", name, f"{_GRAPH}.schemas:{name}")
        for name in (
            "PendingRows",
            "add_schemas_edge",
            "merge_schema_edges",
            "merge_schema_nodes",
        )
    ),
    ("auto_ontology.catalog.services.schema", "ThreadPoolExecutor", CarryingExecutor),
    *(
        (
            "auto_ontology.catalog.parsers.schemas_parser",
            name,
            f"{_GRAPH}.schemas:{name}",
        )
        for name in ("get_table_ids", "get_column_ids")
    ),
    *(
        ("auto_ontology.catalog.sql_parse", name, f"{_GRAPH}.queries:{name}")
        for name in (
            "add_query",
            "get_sql_by_full_query",
            "load_sqls_to_tables",
            "update_counters_and_timestamps_for_query_and_affected_data",
        )
    ),
    ("auto_ontology.catalog.sql_parse", "ThreadPoolExecutor", CarryingExecutor),
    # `catalog.diff` imports these inside its function, from the modules
    # themselves, so the modules' own attributes are what it finds.
    *(
        (f"{_STORE}.db", name, f"{_GRAPH}.db:{name}")
        for name in (
            "add_schemas_edge_batch",
            "delete_columns_batch",
            "delete_table",
            "update_properties_in_graph_batch",
        )
    ),
    *(
        (f"{_STORE}.schemas", name, f"{_GRAPH}.schemas:{name}")
        for name in ("add_schemas_edge", "load_schema_from_graph")
    ),
    (
        "auto_ontology.retrieval.data_access.graph_schemas",
        "fetch_schemas_by_ids",
        "auto_ontology.dal_graph.datasources:fetch_schemas_by_ids",
    ),
)


def _resolve(target: Any) -> Any:
    if not isinstance(target, str):
        return target
    module, name = target.split(":")
    return getattr(importlib.import_module(module), name)


@contextlib.contextmanager
def routed() -> Iterator[None]:
    """The storage-agnostic catalog code on the relate implementation, for
    the block."""
    with contextlib.ExitStack() as stack:
        for module, name, replacement in SEAMS:
            stack.enter_context(
                mock.patch.object(
                    importlib.import_module(module), name, _resolve(replacement)
                )
            )
        yield


def lineage_at(root: Path) -> Lineage:
    return Lineage(
        system="port-sample",
        store="graph",
        files=LocalFileStore(root),
        model=graph_schema.GRAPH_MODEL,
    )


@contextlib.contextmanager
def graph_job(base: Path) -> Iterator[Writer]:
    """A new, empty ontology store with the graph schema, written by an ingest
    job of its own: the history is emptied, generation 1 published, and the
    writer's candidate bound for the block.

    Needs the migrated RonDB test store, which holds the history and the lease.
    """
    from auto_ontology.dal import schema as s
    from auto_ontology.dal.session import store

    store().query_write(s.ontology_checkpoint.delete())
    store().query_write(s.job_lease.delete())
    history.ensure_generation_zero("graph")
    lineage = lineage_at(base / "root")
    first_start(lineage, base / "first", graph_schema.initialise, **QUICK)
    with writer(lineage, base / "writer", **QUICK) as job, context.job(job, "ingest"):
        yield job


#: What the catalog group's statements look up in other groups' labels, as
#: ``(label, property)``. Those groups' schema steps have to index each: the
#: catalog's reads and deletes seek by them, and scan the label without.
FOREIGN_LOOKUPS = (
    ("Tag", "id"),
    ("Tag", "name_key"),
    ("Term", "id"),
    ("ColumnAttribute", "id"),
    ("SqlAttribute", "id"),
    ("Zone", "id"),
)


def index_foreign_lookups() -> None:
    """Index :data:`FOREIGN_LOOKUPS` in the bound graph, as the other groups'
    schema steps will."""
    for label, name in FOREIGN_LOOKUPS:
        context.graph().write(
            f"CREATE CONSTRAINT port_{label.lower()}_{name} IF NOT EXISTS "
            f"FOR (n:{label}) REQUIRE n.{name} IS UNIQUE"
        )


class _Recording:
    """A writer that keeps every statement run through it."""

    def __init__(self, job: Writer) -> None:
        self._job = job
        self.transaction = job.transaction
        self.lease = job.lease
        self.statements: list[tuple[str, dict[str, Any] | None]] = []

    @property
    def operation_id(self) -> str:
        return self._job.operation_id

    def execute(
        self, query: str, parameters: dict[str, Any] | None = None
    ) -> list[dict[str, Any]]:
        self.statements.append((query, parameters))
        return self._job.execute(query, parameters)


def _scans(node: dict[str, Any]) -> Iterator[str]:
    """The operators under *node* that read a whole label, relationship type
    or graph: a ``...Scan``, and an ``Expand`` nothing feeds, which walks
    every relationship of its type."""
    children = node.get("children") or []
    operator = node["operator"]
    if operator.endswith("Scan") or (operator.startswith("Expand") and not children):
        yield f"{operator} {node.get('details') or ''}"
    for child in children:
        yield from _scans(child)


def scans(job: Writer, call: Callable[[], Any]) -> list[str]:
    """The scans in the plans of the statements *call* runs on *job*'s graph:
    one ``operator details | statement`` per plan operator that reads a whole
    label, relationship type or graph.

    The plan is relate's ``EXPLAIN``. It shows how each ``MATCH`` finds its
    nodes and nothing of what a pattern comprehension walks, so an empty
    answer says the lookups seek, not that the statement is fast.
    """
    recording = _Recording(job)
    with context.job(recording, "ingest"):  # type: ignore[arg-type]
        call()
    found: list[str] = []
    for query, parameters in recording.statements:
        plan = job.call(
            lambda db, q=query, p=parameters: (
                db.execute(f"EXPLAIN {q}", p).consume().plan
            )
        )
        found.extend(
            f"{scan} | {' '.join(query.split())[:120]}" for scan in _scans(plan["root"])
        )
    return found


def graph_counts() -> tuple[int, int]:
    """Nodes and relationships in the bound graph, the ``Ontology`` node left out."""
    nodes = context.graph().read("MATCH (n) WHERE NOT n:Ontology RETURN count(n) AS n")[
        0
    ]["n"]
    relationships = context.graph().read("MATCH ()-[r]->() RETURN count(r) AS n")[0][
        "n"
    ]
    return int(nodes), int(relationships)
