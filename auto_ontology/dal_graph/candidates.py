# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Candidate enrichment: turn vector hits into the rows a prompt needs.

Retrieval returns ``(label, id)`` pairs and nothing else. This resolves each
one into the properties and surrounding context the generator reads, notably
``relevant_tables``, the tables and columns a candidate implies.

**The branches disagree with each other, deliberately.** A SqlAttribute with
no statement or no Term vanishes; a CustomAnalysis with no statement comes
back blank.

A node's properties are its row as the SQL table had it: every column, absent
ones ``None``. SqlAttribute and CustomAnalysis have no node model yet; until
their group adds one, :data:`_ROWS` names their columns.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

from auto_ontology.catalog.constants import Labels
from auto_ontology.dal_graph.datasources import _column_description
from auto_ontology.store import cypher, graph_schema
from auto_ontology.utils.sample_values import stringify_sample_values

logger = logging.getLogger(__name__)

_SQL_ATTRIBUTE = "SqlAttribute"

#: Columns of a row whose label has no node model, with their SQL defaults.
_ROWS: dict[str, dict[str, Any]] = {
    _SQL_ATTRIBUTE: {
        "id": None,
        "name": None,
        "description": None,
        "expression": None,
        "source": None,
        "certified": False,
        "owner_id": None,
        "description_suggestion": None,
        "pii_processed": False,
        "created": None,
        "modified": None,
        "created_by": None,
        "modified_by": None,
        "imported_id": None,
    },
    Labels.CUSTOM_ANALYSIS: {
        "id": None,
        "name": None,
        "description": None,
        "imported_id": None,
        "origin": "person",
        "state": "certified",
        "structured_query": None,
    },
}

#: Labels that resolve to a node here. The others in ``Labels.LIST_OF_ALL``
#: are accepted and fall through to the plain-properties branch.
_NODE_LABELS = (
    Labels.DB,
    Labels.SCHEMA,
    Labels.TABLE,
    Labels.COLUMN,
    Labels.SQL,
    Labels.CUSTOM_ANALYSIS,
)


def _row(label: str, properties: dict[str, Any]) -> dict[str, Any]:
    """The SQL row of a node of *label* from its stored properties."""
    model = graph_schema.MODELS.get(label)
    if model is not None:
        row = model.row(properties)
        if label == Labels.SQL:
            row["sql_hash"] = properties.get("sql_hash")
        return row
    return {
        name: default if properties.get(name) is None else properties[name]
        for name, default in _ROWS[label].items()
    }


def _table_payloads(table_ids: list[str]) -> dict[str, dict[str, Any]]:
    """``{table_id: table row with schema_name, database_name, label and its
    columns nested}``, built once for every table the batch needs.

    Columns come by ordinal position, none first, ties by id: ``name``,
    ``data_type`` (``""`` for none: callers concatenate it), ``description``
    (the column's, else an attribute's), ``format`` and ``sample_values``
    rendered as text, ``None`` when empty: an empty list in a prompt reads as
    "this column has no values".
    """
    if not table_ids:
        return {}

    tables: dict[str, dict[str, Any]] = {}
    for row in cypher.read_rows(
        "UNWIND $rows AS table_id\n"
        "MATCH (x:Table {id: table_id})\n"
        "MATCH (s:Schema)-[:CONTAINS]->(x)\n"
        "MATCH (d:Database)-[:CONTAINS]->(s)\n"
        "RETURN properties(x) AS x, s.name AS schema_name, d.name AS database_name",
        table_ids,
    ):
        payload = _row(Labels.TABLE, row["x"])
        payload["schema_name"] = row["schema_name"]
        payload["database_name"] = row["database_name"]
        payload["label"] = Labels.TABLE
        payload["columns"] = []
        tables[payload["id"]] = payload

    columns = cypher.read_rows(
        "UNWIND $rows AS table_id\n"
        "MATCH (x:Table {id: table_id})\n"
        "MATCH (x)-[:CONTAINS]->(c:Column)\n"
        "RETURN table_id, c.id AS id, c.name AS name, c.data_type AS data_type,\n"
        "  c.sample_values AS sample_values, c.format AS format,\n"
        "  c.description AS description, c.ordinal_position AS position,\n"
        "  [(c)-[:HAS_ATTRIBUTE]->(a:ColumnAttribute) | [a.id, a.description]]"
        " AS attributes,\n"
        "  [(c)-[:SEMANTIC_FK]->(a:ColumnAttribute) | [a.id, a.description]]"
        " AS referenced",
        table_ids,
    )
    columns.sort(
        key=lambda c: (
            c["table_id"],
            c["position"] is not None,
            c["position"] or 0,
            c["id"],
        )
    )
    for row in columns:
        sample_values = stringify_sample_values(row["sample_values"])
        tables[row["table_id"]]["columns"].append(
            {
                "name": row["name"],
                "data_type": str(row["data_type"] or ""),
                "description": _column_description(
                    row["description"], row["attributes"], row["referenced"]
                ),
                "format": row["format"],
                "sample_values": sample_values if sample_values else None,
            }
        )
    return tables


def _statements(label: str, owner_ids: list[str]) -> dict[str, list[tuple[str, str]]]:
    """``{owner_id: [(sql id, text), ...]}`` by statement id, for owners of
    *label* by ``HAS_SQL``."""
    found: dict[str, list[tuple[str, str]]] = {}
    for row in cypher.read_rows(
        "UNWIND $rows AS owner_id\n"
        f"MATCH (o:{label} {{id: owner_id}})\n"
        "MATCH (o)-[:HAS_SQL]->(q:Sql)\n"
        "RETURN owner_id, q.id AS sql_id, q.sql_full_query AS text",
        owner_ids,
    ):
        found.setdefault(row["owner_id"], []).append((row["sql_id"], row["text"]))
    return {owner: sorted(sqls) for owner, sqls in found.items()}


def _owned_tables(label: str, owner_ids: list[str]) -> dict[str, list[str]]:
    """``{owner_id: [table_id, ...]}``, sorted, each once, for owners of
    *label* that reach tables through their SQL."""
    found: dict[str, set[str]] = {}
    for row in cypher.read_rows(
        "UNWIND $rows AS owner_id\n"
        f"MATCH (o:{label} {{id: owner_id}})\n"
        "MATCH (o)-[:HAS_SQL]->(:Sql)-[:SQL]->(x:Table)\n"
        "RETURN owner_id, x.id AS table_id",
        owner_ids,
    ):
        found.setdefault(row["owner_id"], set()).add(row["table_id"])
    return {owner: sorted(tables) for owner, tables in found.items()}


def _expand_custom_analyses(ids: list[str]) -> dict[str, dict[str, Any]]:
    """Analysis properties plus its SQL, the lowest-id statement's, and the
    tables that SQL reads. An analysis with no statement still comes back,
    with ``sql: ""`` and no ``relevant_tables``."""
    rows = cypher.read_rows(
        "UNWIND $rows AS id\n"
        f"MATCH (n:{Labels.CUSTOM_ANALYSIS} {{id: id}})\n"
        "RETURN properties(n) AS n",
        ids,
    )
    sql = _statements(Labels.CUSTOM_ANALYSIS, ids)
    owned = _owned_tables(Labels.CUSTOM_ANALYSIS, ids)
    tables = _table_payloads(sorted({t for v in owned.values() for t in v}))

    result: dict[str, dict[str, Any]] = {}
    for row in rows:
        analysis = _row(Labels.CUSTOM_ANALYSIS, row["n"])
        analysis_id = analysis["id"]
        result[analysis_id] = {
            **analysis,
            "sql": sql[analysis_id][0][1] if analysis_id in sql else "",
            "relevant_tables": [
                tables[t] for t in owned.get(analysis_id, []) if t in tables
            ],
        }
    return result


def _expand_sql_attributes(ids: list[str]) -> dict[str, dict[str, Any]]:
    """Attribute properties plus its SQL, the lowest-id statement's, the
    tables it reads, and its Term, the lowest-id one. An attribute with no
    statement or no Term does not appear: it has nothing to give a prompt."""
    rows = cypher.read_rows(
        "UNWIND $rows AS id\n"
        f"MATCH (n:{_SQL_ATTRIBUTE} {{id: id}})\n"
        "WHERE EXISTS { MATCH (n)-[:HAS_SQL]->(:Sql) }\n"
        "MATCH (n)-[:PROPERTY_OF]->(t:Term)\n"
        "RETURN properties(n) AS n, t.id AS term_id, t.name AS term_name\n"
        "ORDER BY id, term_id",
        ids,
    )
    sql = _statements(_SQL_ATTRIBUTE, ids)
    owned = _owned_tables(_SQL_ATTRIBUTE, ids)
    tables = _table_payloads(sorted({t for v in owned.values() for t in v}))

    result: dict[str, dict[str, Any]] = {}
    for row in rows:
        attribute = _row(_SQL_ATTRIBUTE, row["n"])
        attribute_id = attribute["id"]
        result.setdefault(
            attribute_id,
            {
                **attribute,
                "sql": sql[attribute_id][0][1] if attribute_id in sql else "",
                "relevant_tables": [
                    tables[t] for t in owned.get(attribute_id, []) if t in tables
                ],
                "term_name": row["term_name"],
                "term_id": row["term_id"],
            },
        )
    return result


def _expand_columns(ids: list[str]) -> dict[str, dict[str, Any]]:
    """Column properties plus its table's name and type, and the whole parent
    table, with all its columns, as the one relevant table."""
    rows = cypher.read_rows(
        "UNWIND $rows AS id\n"
        "MATCH (c:Column {id: id})\n"
        "MATCH (x:Table)-[:CONTAINS]->(c)\n"
        "RETURN properties(c) AS c, x.name AS table_name,\n"
        "  x.table_type AS table_type, x.id AS parent_id",
        ids,
    )
    tables = _table_payloads(sorted({row["parent_id"] for row in rows}))

    result: dict[str, dict[str, Any]] = {}
    for row in rows:
        payload = _row(Labels.COLUMN, row["c"])
        payload["table_name"] = row["table_name"]
        payload["table_type"] = row["table_type"]
        payload["parent_id"] = row["parent_id"]
        payload["sample_values"] = stringify_sample_values(payload["sample_values"])
        parent = tables.get(row["parent_id"])
        result[payload["id"]] = {
            **payload,
            "relevant_tables": [parent] if parent else [],
        }
    return result


def _expand_plain(label: str) -> Callable[[list[str]], dict[str, dict[str, Any]]]:
    """The default branch: the node's row and nothing else."""

    def expand(ids: list[str]) -> dict[str, dict[str, Any]]:
        found: dict[str, dict[str, Any]] = {}
        for row in cypher.read_rows(
            f"UNWIND $rows AS id\nMATCH (n:{label} {{id: id}})\nRETURN properties(n) AS n",
            ids,
        ):
            node = _row(label, row["n"])
            found[node["id"]] = node
        return found

    return expand


_EXPANDERS: dict[str, Callable[[list[str]], dict[str, dict[str, Any]]]] = {
    Labels.CUSTOM_ANALYSIS: _expand_custom_analyses,
    _SQL_ATTRIBUTE: _expand_sql_attributes,
    Labels.COLUMN: _expand_columns,
}


def expand_info(ids_and_labels: list | None) -> dict:
    """``{id: properties}`` for each ``{"id", "label"}`` pair given.

    Malformed entries are dropped rather than raising: these arrive from
    vector-store metadata, where one bad row should not cost the whole
    retrieval. An unknown label is logged and skipped for the same reason. A
    missing id has no entry.
    """
    by_label: dict[str, list[str]] = {}
    for item in ids_and_labels or []:
        if not isinstance(item, dict) or item.get("id") is None:
            continue
        label = str(item.get("label") or "").strip()
        if not label:
            continue
        by_label.setdefault(label, []).append(item["id"])

    results: dict[str, Any] = {}
    allowed = set(Labels.LIST_OF_ALL) | set(_EXPANDERS)
    for label, ids in by_label.items():
        if label not in allowed:
            logger.warning("Skipping unknown label %r in expand_info", label)
            continue
        expander = _EXPANDERS.get(label)
        if expander is None:
            if label not in _NODE_LABELS:
                logger.warning("No table for label %r in expand_info", label)
                continue
            expander = _expand_plain(label)
        results |= expander(sorted(set(ids)))
    return results
