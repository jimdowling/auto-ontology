# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Storing parsed SQL statements and what they reference.

``get_sql_counters`` and ``get_candidate_sql_ids`` are pure and live in
:mod:`auto_ontology.catalog.query_stats`, re-exported here.

Per-month counters are not written: no reader has ever been able to parse
their names. ``total_counter`` is kept.

What this module writes was learnt from the query history, and is stamped so
(:attr:`~auto_ontology.store.provenance.Source.QUERY_HISTORY`), in whichever
binding it runs, except a statement written together with the SqlAttribute
or CustomAnalysis that has it, which takes its caller's stamp.
"""

from __future__ import annotations

import contextlib
import logging
from collections.abc import Iterable
from typing import Any

import pandas as pd

from auto_ontology.catalog.constants import Edges, Props
from auto_ontology.catalog.model.node import CatalogNode

# Pure, so it lives outside this module rather than being reimplemented.
from auto_ontology.catalog.query_stats import (  # noqa: F401
    get_candidate_sql_ids,
    get_sql_counters,
)
from auto_ontology.dal_graph.catalog.store import registry
from auto_ontology.dal_graph.catalog.store.rows import upsert_row
from auto_ontology.store import cypher, graph_schema, provenance
from auto_ontology.store.context import graph_transaction
from auto_ontology.store.provenance import Source

logger = logging.getLogger(__name__)

_EMPTY_SQLS_COLUMNS = [
    "sql_id",
    "tbls",
    "cols",
    "nodes_count",
    "join_count",
    "union_count",
    "sql_full_query",
]

#: Relationship properties that **accumulate** on a repeated link instead of
#: being overwritten: each statement joining two columns adds its own
#: reference.
_ACCUMULATING = frozenset({"refs"})

#: What each relationship property is stored as.
_ENCODERS = {
    "refs": graph_schema.encode_refs,
    "join_columns": graph_schema.encode_join_columns,
}


def _link_kind(properties: dict) -> str:
    """Which relationship a set of link properties describes: the kind is
    inferred from the properties, the shape ``sql_parse`` produces."""
    if Props.JOIN in properties:
        return Edges.JOIN
    if Props.UNION in properties:
        return Edges.UNION
    if Props.SQL_ID in properties:
        return Edges.SQL
    if Props.ANALYSIS_ID in properties:
        return Edges.HAS_SQL
    return next(iter(properties))


def _reject_nested(properties: dict) -> None:
    for key, value in properties.items():
        nested = isinstance(value, dict) or (
            isinstance(value, list)
            and any(isinstance(item, list | dict) for item in value)
        )
        if nested:
            raise ValueError(
                f"Invalid property name: {key}\nThe property value: {value}"
            )


def add_query(edges: Iterable[tuple[CatalogNode, CatalogNode, dict]]) -> None:
    """Write a parsed statement, the nodes it references, and the
    relationships between them.

    Each edge is one unit: both endpoints and their relationship, or nothing.
    A statement from the query history is stamped as the query history's. One
    with a ``HAS_SQL`` edge is the statement a SqlAttribute or a
    CustomAnalysis is created or edited with: it is a person's, a model's or
    an import's, so its writes take the caller's binding and source block.

    Raises ``ValueError`` for a nested property value and
    :class:`~auto_ontology.dal_graph.catalog.store.registry.UnknownLink` for a
    relationship between labels the store has no mapping for.
    """
    edges = list(edges)
    owned = any(_link_kind(properties) == Edges.HAS_SQL for *_, properties in edges)
    with contextlib.nullcontext() if owned else provenance.source(Source.QUERY_HISTORY):
        for source, target, properties in edges:
            _write_link(source, target, properties)


def _write_link(source: CatalogNode, target: CatalogNode, properties: dict) -> None:
    for endpoint in (source, target):
        _reject_nested(endpoint.get_properties())
        if endpoint.get_override_existing_props():
            _reject_nested(endpoint.get_override_existing_props())
    _reject_nested(properties)

    spec = registry.link_spec(
        _link_kind(properties), source.get_label(), target.get_label()
    )

    # One unit: committed separately, a failure on the relationship leaves two
    # endpoints nothing joins, which no reader can tell from a statement that
    # never referenced the table.
    with graph_transaction():
        source_id = upsert_row(
            source.get_label(),
            source.get_match_props(),
            source.get_properties(),
            on_match=source.get_override_existing_props() or {},
        )
        target_id = upsert_row(
            target.get_label(),
            target.get_match_props(),
            target.get_properties(),
            parent_id=source_id if spec.is_parent_link else None,
            on_match=target.get_override_existing_props() or {},
        )

        if spec.is_parent_link:
            return

        payload = {k: v for k, v in properties.items() if k in spec.property_columns}
        replaced = {
            k: _ENCODERS[k](v) for k, v in payload.items() if k not in _ACCUMULATING
        }
        additions = {k: v for k, v in payload.items() if k in _ACCUMULATING}
        # `refs` is never absent on a relationship that has the property.
        empty = {k: [] for k in spec.property_columns if k in _ACCUMULATING}
        stored = cypher.write(
            f"MATCH (a:{spec.from_label} {{id: $source_id}})\n"
            f"MATCH (b:{spec.to_label} {{id: $target_id}})\n"
            f"MERGE (a)-[r:{spec.edge_label}]->(b)\n"
            "ON CREATE SET r += $created, r += $prov\n"
            # On create $replaced is part of $created, and changes nothing.
            f"{cypher.changing('r', 'SET r += $replaced')}\n"
            "RETURN properties(r) AS stored",
            source_id=source_id,
            target_id=target_id,
            created={**empty, **replaced},
            replaced=replaced,
        )[0]["stored"]
        changed = _accumulated(stored, additions)
        if changed:
            cypher.write(
                f"MATCH (a:{spec.from_label} {{id: $source_id}})\n"
                f"MATCH (b:{spec.to_label} {{id: $target_id}})\n"
                f"MATCH (a)-[r:{spec.edge_label}]->(b)\n"
                + cypher.changing("r", "SET r += $changed"),
                source_id=source_id,
                target_id=target_id,
                changed=changed,
            )


def _distinct(values: list) -> list:
    return list(dict.fromkeys(values))


def _accumulated(stored: dict[str, Any], additions: dict[str, list]) -> dict[str, list]:
    """Each list of *additions* appended to the stored one without repeats,
    for the properties this changes."""
    changed = {}
    for name, values in additions.items():
        merged = _distinct([*(stored.get(name) or []), *values])
        if merged != stored.get(name):
            changed[name] = _ENCODERS[name](merged)
    return changed


def get_sql_by_full_query(sql_full_query: str) -> str | None:
    """The id of the statement with exactly this text, or ``None``."""
    rows = cypher.read(
        "MATCH (q:Sql {sql_hash: $sql_hash}) RETURN q.id AS id",
        sql_hash=registry.md5_hex(sql_full_query),
    )
    return rows[0]["id"] if rows else None


def update_counters_and_timestamps_for_query_and_affected_data(
    identical_sql_id: str,
    sql_node: CatalogNode,
    update_data_last_query_timestamp: bool = True,
) -> None:
    """Add this sighting's count to the stored statement, and stamp the time.

    *update_data_last_query_timestamp* is accepted for callers and has no
    effect: only statements carry a last-query timestamp.
    """
    latest_timestamp = sql_node.get_properties()["last_query_timestamp"]
    total_counter, _unreadable_month_counters = get_sql_counters(sql_node)

    with provenance.source(Source.QUERY_HISTORY):
        cypher.write(
            "MATCH (q:Sql {id: $id})\n"
            + cypher.changing(
                "q",
                "SET q.last_query_timestamp = $latest,\n"
                "  q.total_counter = q.total_counter + $seen",
            ),
            id=identical_sql_id,
            latest=latest_timestamp,
            seen=total_counter,
        )


def load_sqls_to_tables() -> pd.DataFrame:
    """Every stored statement with the table and column ids it references.

    One row per statement: ``sql_id``, ``tbls``, ``cols``, ``nodes_count``,
    ``join_count``, ``union_count`` and ``sql_full_query``. An empty frame
    with those columns when nothing is stored.
    """
    rows = cypher.read(
        "MATCH (q:Sql)\n"
        "RETURN q.id AS sql_id, q.nodes_count AS nodes_count,\n"
        "  q.join_count AS join_count, q.union_count AS union_count,\n"
        "  q.sql_full_query AS sql_full_query,\n"
        "  [(q)-[:SQL]->(t:Table) | t.id] AS tbls,\n"
        "  [(q)-[:SQL]->(c:Column) | c.id] AS cols"
    )
    if not rows:
        return pd.DataFrame(columns=_EMPTY_SQLS_COLUMNS)

    return pd.DataFrame(
        [
            {
                "sql_id": row["sql_id"],
                "tbls": row["tbls"],
                "cols": row["cols"],
                "nodes_count": row["nodes_count"],
                "join_count": row["join_count"] or 0,
                "union_count": row["union_count"] or 0,
                "sql_full_query": row["sql_full_query"],
            }
            for row in rows
        ]
    )
