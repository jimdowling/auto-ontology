# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Catalog reads and writes: databases, schemas, tables, columns.

The functions at the bottom of the file reach the semantic tier: they read
``Term``, ``ColumnAttribute`` and ``SqlAttribute`` nodes over ``REPRESENTS``,
``HAS_ATTRIBUTE``, ``SEMANTIC_FK``, ``PROPERTY_OF`` and ``HAS_SQL``, which the
semantic group writes.

Two shapes recur and are easy to break:

* **A database with no schemas, or a schema with no tables, does not appear.**
  Callers treat absence as "nothing here".
* **Zone scoping filters the counted nodes, not just the returned ones**, so a
  scoped user sees a schema count covering only the tables they can see.

A statement matches each hop of the hierarchy in a ``MATCH`` clause of its
own: relate plans one long pattern from the wrong end once an id drives it.
Where SQL picked "the lowest-id row" in a correlated subquery, the candidates
are read with the row and the pick is made here.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Sequence
from typing import Any

import pandas as pd

from auto_ontology.dal_graph.tags import TARGET_COLUMN, TARGET_TABLE, fetch_tags_map
from auto_ontology.dal_graph.users import resolve_accessible_catalog_ids
from auto_ontology.semantic.constants import SQL_ATTR_SOURCE_BRIDGE
from auto_ontology.store import cypher, graph_schema
from auto_ontology.store.context import graph_transaction
from auto_ontology.utils.sample_values import (
    dump_sample_values,
    parse_sample_values,
    stringify_sample_values,
)

logger = logging.getLogger(__name__)

#: Labels ``fetch_node_properties_by_id`` will look up, in the order
#: ``patch_catalog_node`` tries them.
_NODE_LABELS = (
    graph_schema.DATABASE,
    graph_schema.SCHEMA,
    graph_schema.TABLE,
    graph_schema.COLUMN,
)

_COLUMN = graph_schema.node(graph_schema.COLUMN)
_TABLE = graph_schema.node(graph_schema.TABLE)

#: Schema and database of a bound table ``t``.
_TABLE_PARENTS = (
    "MATCH (s:Schema)-[:CONTAINS]->(t)\nMATCH (d:Database)-[:CONTAINS]->(s)\n"
)

#: ``[id, description]`` of the terms a bound table ``t`` represents.
_TERM_DESCRIPTIONS = "[(t)-[:REPRESENTS]->(m:Term) | [m.id, m.description]]"
#: ``[id, description]`` of the attributes a bound column ``c`` has, and of
#: the ones it references.
_OWN_ATTRIBUTES = "[(c)-[:HAS_ATTRIBUTE]->(a:ColumnAttribute) | [a.id, a.description]]"
_REFERENCED_ATTRIBUTES = (
    "[(c)-[:SEMANTIC_FK]->(a:ColumnAttribute) | [a.id, a.description]]"
)


def _non_blank(text: str | None) -> str | None:
    """*text* without surrounding spaces, or ``None`` when nothing is left.

    Spaces only, as MySQL's ``TRIM`` took: a description of a single newline
    counts as one.
    """
    stripped = (text or "").strip(" ")
    return stripped or None


def _first_description(candidates: Iterable[Sequence[Any]]) -> str | None:
    """The description of the lowest-id candidate that has a non-blank one,
    as stored. *candidates* are ``[id, description]`` pairs."""
    described = [pair for pair in candidates if _non_blank(pair[1]) is not None]
    return min(described, key=lambda pair: pair[0])[1] if described else None


def _table_description(own: str | None, terms: Iterable[Sequence[Any]]) -> str | None:
    """A table's description, falling back to a Term it represents."""
    return _non_blank(own) or _first_description(terms)


def _column_description(
    own: str | None,
    attributes: Iterable[Sequence[Any]],
    referenced: Iterable[Sequence[Any]],
) -> str | None:
    """A column's description: its own, else an attribute's it has, else one
    it references. An attribute the column *is* an instance of describes it
    better than one it merely references."""
    return (
        _non_blank(own)
        or _first_description(attributes)
        or _first_description(referenced)
    )


def _ordinal(row: dict[str, Any]) -> tuple[bool, int]:
    """Sort key of a column within its table: no position sorts last."""
    position = row["ordinal_position"]
    return (position is None, position or 0)


# ---------------------------------------------------------------------------
# Database
# ---------------------------------------------------------------------------


def fetch_databases(zone_ids: list[str] | None = None) -> list[dict[str, Any]]:
    """Databases that have a schema, by name, each with its schema count.

    ``schemas`` is always empty (the tree is lazy) and ``description`` always
    ``None``. With *zone_ids*, only the databases and schemas the zones reach
    are returned and counted; an empty list reaches nothing.
    """
    scoped = resolve_accessible_catalog_ids(zone_ids)
    where, parameters = "", {}
    if scoped is not None:
        where = "WHERE d.id IN $db_ids AND s.id IN $schema_ids\n"
        parameters = {
            "db_ids": sorted(scoped["db_ids"]),
            "schema_ids": sorted(scoped["schema_ids"]),
        }
    rows = cypher.read(
        "MATCH (d:Database)-[:CONTAINS]->(s:Schema)\n"
        f"{where}"
        "RETURN d.id AS id, d.name AS name, d.owner_id AS owner_id,\n"
        "  count(s) AS schema_count\n"
        "ORDER BY name",
        **parameters,
    )
    return [
        {
            "id": r["id"],
            "name": r["name"],
            # None whatever is stored: the SQL read never selected it, and
            # callers read the key.
            "description": None,
            "owner_id": r["owner_id"],
            "num_of_schemas": int(r["schema_count"]),
            "schemas": [],
        }
        for r in rows
    ]


# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------


def fetch_schemas_for_database(
    db_id: str,
    zone_ids: list[str] | None = None,
) -> dict[str, Any] | None:
    """``{schemas_count, schemas}`` for a database, schemas by name, or
    ``None`` when it has no schema that holds a table.

    A schema without a table is not listed. With *zone_ids*, only the schemas
    and tables the zones reach are listed and counted.
    """
    scoped = resolve_accessible_catalog_ids(zone_ids)
    where, parameters = "", {}
    if scoped is not None:
        where = "WHERE s.id IN $schema_ids AND t.id IN $table_ids\n"
        parameters = {
            "schema_ids": sorted(scoped["schema_ids"]),
            "table_ids": sorted(scoped["table_ids"]),
        }
    rows = cypher.read(
        "MATCH (d:Database {id: $db_id})\n"
        "MATCH (d)-[:CONTAINS]->(s:Schema)\n"
        "MATCH (s)-[:CONTAINS]->(t:Table)\n"
        f"{where}"
        "RETURN s.id AS id, s.name AS schema_name, s.owner_id AS owner_id,\n"
        "  count(t) AS tables_count\n"
        "ORDER BY schema_name",
        db_id=db_id,
        **parameters,
    )
    if not rows:
        return None
    return {
        "schemas_count": len(rows),
        "schemas": [
            {
                "id": r["id"],
                "schema_name": r["schema_name"],
                "description": None,
                "owner_id": r["owner_id"],
                "tables_count": int(r["tables_count"]),
            }
            for r in rows
        ],
    }


def fetch_all_schema_ids() -> list[str]:
    return [r["id"] for r in cypher.read("MATCH (s:Schema) RETURN s.id AS id")]


def fetch_schema_ids_for_database(database_name: str) -> list[str]:
    """The ids of one database's schemas; ``[]`` for an unknown name."""
    return [
        r["id"]
        for r in cypher.read(
            "MATCH (d:Database {name: $database_name})\n"
            "MATCH (d)-[:CONTAINS]->(s:Schema)\n"
            "RETURN s.id AS id",
            database_name=database_name,
        )
    ]


def fetch_schemas_by_ids(
    relevant_schemas_ids: list | None = None,
) -> list[dict[str, str]]:
    """Flat column rows for the catalog map SQL validation is built from.

    An empty or absent id list means *every* schema, not none. Rows are in no
    particular order.
    """
    returned = (
        "MATCH (d:Database)-[:CONTAINS]->(s)\n"
        "MATCH (s)-[:CONTAINS]->(t:Table)\n"
        "MATCH (t)-[:CONTAINS]->(c:Column)\n"
        "RETURN c.name AS column_name, c.id AS column_id, t.name AS table_name,\n"
        "  t.id AS table_id, d.name AS database_name, s.name AS table_schema,\n"
        "  c.data_type AS data_type"
    )
    schema_ids = list(dict.fromkeys(relevant_schemas_ids or []))
    if schema_ids:
        return cypher.read_rows(
            f"UNWIND $rows AS schema_id\nMATCH (s:Schema {{id: schema_id}})\n{returned}",
            schema_ids,
        )
    return cypher.read(f"MATCH (s:Schema)\n{returned}")


# ---------------------------------------------------------------------------
# Table
# ---------------------------------------------------------------------------

_TABLE_ROW = (
    "RETURN t.id AS id, t.name AS name, s.name AS schema_name,\n"
    "  t.description AS description, t.pk AS pk"
)


def fetch_sorted_tables() -> list[dict[str, Any]]:
    """Every table, busiest first: by the number of statements that read it,
    then name, then id, which makes the order total."""
    rows = cypher.read(
        "MATCH (s:Schema)-[:CONTAINS]->(t:Table)\n"
        "RETURN t.id AS id, t.name AS name, s.name AS schema_name,\n"
        "  t.description AS description, t.pk AS pk,\n"
        "  COUNT { (:Sql)-[:SQL]->(t) } AS query_count\n"
        "ORDER BY query_count DESC, name, id"
    )
    return [
        {
            "id": r["id"],
            "name": r["name"],
            "schema_name": r["schema_name"],
            "description": r["description"] or "",
            "query_count": int(r["query_count"] or 0),
            "pk": r["pk"] or [],
        }
        for r in rows
    ]


def fetch_table_by_id(table_id: str) -> dict[str, Any] | None:
    rows = cypher.read(
        "MATCH (t:Table {id: $table_id})\n"
        f"MATCH (s:Schema)-[:CONTAINS]->(t)\n{_TABLE_ROW}",
        table_id=table_id,
    )
    return rows[0] if rows else None


def fetch_table_by_name(name: str) -> dict[str, Any] | None:
    """The table of that name with the lowest id, in *any* schema or database.

    Ambiguous by construction: a name is not unique across schemas. The pick
    is arbitrary and the same on every call.
    """
    rows = cypher.read(
        "MATCH (t:Table {name_lower: $name_lower})\n"
        "WHERE t.name = $name\n"
        f"MATCH (s:Schema)-[:CONTAINS]->(t)\n{_TABLE_ROW}\n"
        "ORDER BY id LIMIT 1",
        name=name,
        name_lower=name.lower(),
    )
    return rows[0] if rows else None


def fetch_join_neighbors(table_id: str) -> list[dict[str, Any]]:
    """``{id, name, description}`` of the tables joined to this one, in either
    direction, each once."""
    return cypher.read(
        "MATCH (t:Table {id: $table_id})\n"
        "MATCH (t)-[:JOIN]-(other:Table)\n"
        "RETURN DISTINCT other.id AS id, other.name AS name,\n"
        "  other.description AS description",
        table_id=table_id,
    )


def fetch_join_edges() -> list[dict[str, Any]]:
    """Every table-to-table join with both tables' names and ids and its
    ``join_columns``."""
    rows = cypher.read(
        "MATCH (source:Table)-[j:JOIN]->(target:Table)\n"
        "RETURN source.name AS source_table, source.id AS source_table_id,\n"
        "  target.name AS target_table, target.id AS target_table_id,\n"
        "  j.join_columns AS join_columns"
    )
    for row in rows:
        row["join_columns"] = graph_schema.decode_join_columns(row["join_columns"])
    return rows


# ---------------------------------------------------------------------------
# Column
# ---------------------------------------------------------------------------


def count_columns_for_table(table_id: str) -> int:
    rows = cypher.read(
        "MATCH (t:Table {id: $table_id})\n"
        "RETURN COUNT { (t)-[:CONTAINS]->(:Column) } AS total",
        table_id=table_id,
    )
    return int(rows[0]["total"]) if rows else 0


def fetch_parent_table_id_for_column(column_id: str) -> str | None:
    rows = cypher.read(
        "MATCH (c:Column {id: $column_id}) RETURN c.table_id AS table_id",
        column_id=column_id,
    )
    return rows[0]["table_id"] if rows else None


def fetch_col_table_contexts(col_ids: list[str]) -> dict[str, dict[str, str]]:
    """Column id to its database, schema and table, ids and names.

    Returns ``{}`` on failure rather than raising: callers use this to
    decorate results, and losing the decoration beats losing the result. In a
    writing request the failed statement has still doomed the request's
    transaction.
    """
    if not col_ids:
        return {}
    try:
        rows = cypher.read_rows(
            "UNWIND $rows AS col_id\n"
            "MATCH (c:Column {id: col_id})\n"
            "MATCH (t:Table)-[:CONTAINS]->(c)\n"
            f"{_TABLE_PARENTS}"
            "RETURN c.id AS col_id, t.id AS table_id, t.name AS table_name,\n"
            "  s.id AS schema_id, s.name AS schema_name,\n"
            "  d.id AS database_id, d.name AS database_name",
            list(dict.fromkeys(col_ids)),
        )
    except Exception:
        logger.warning("fetch_col_table_contexts: query failed", exc_info=True)
        return {}

    return {
        r["col_id"]: {
            "table_id": r.get("table_id") or "",
            "table_name": r.get("table_name") or "",
            "schema_id": r.get("schema_id") or "",
            "schema_name": r.get("schema_name") or "",
            "database_id": r.get("database_id") or "",
            "database_name": r.get("database_name") or "",
        }
        for r in rows
        if r.get("col_id")
    }


def _set_column_property(table_id: str, values: dict[str, Any], column: str) -> None:
    """Set the property *column* on the table's columns named in *values*.
    Names the table does not have are skipped."""
    if not values:
        return
    encode = _COLUMN.property(column).encode
    with graph_transaction():
        cypher.write_rows(
            "UNWIND $rows AS row\n"
            "MATCH (c:Column {table_id: $table_id, name: row.name})\n"
            + cypher.changing("c", f"SET c.{column} = row.value"),
            [{"name": name, "value": encode(value)} for name, value in values.items()],
            table_id=table_id,
        )


def store_column_sample_values(table_id: str, samples: dict[str, list]) -> None:
    """Write sample values, JSON-encoded, onto a table's columns.

    The values keep the type profiling reported, so a numeric column persists
    as ``[10, 20, 30]``. A column whose samples are all null is left alone.
    """
    if not samples:
        return
    encoded = {
        name: dumped
        for name, values in samples.items()
        if (dumped := dump_sample_values(values)) is not None
    }
    _set_column_property(table_id, encoded, "sample_values")


#: What profiling derives from a column's values.
VALUE_PROFILE_COLUMNS = (
    "sample_values",
    "distinct_values",
    "is_unique",
    "distinct_ratio",
    "format",
)
#: Those of them in the column's row.
INLINE_VALUE_PROFILE_COLUMNS = tuple(
    name for name in VALUE_PROFILE_COLUMNS if name in _COLUMN.names
)


def clear_column_values(table_id: str, column_names: Sequence[str]) -> None:
    """Remove everything profiling derived from the values of the named
    columns: every property in :data:`VALUE_PROFILE_COLUMNS`. One unit.

    A stale ``is_unique`` is not harmless: it keeps the column a semantic FK
    target, whose values are probed live when none are stored.
    """
    names = list(column_names)
    if not names:
        return
    cleared = ", ".join(f"c.{name} = null" for name in VALUE_PROFILE_COLUMNS)
    with graph_transaction():
        cypher.write_rows(
            "UNWIND $rows AS name\n"
            "MATCH (c:Column {table_id: $table_id, name: name})\n"
            + cypher.changing("c", f"SET {cleared}"),
            names,
            table_id=table_id,
        )


def store_column_uniqueness(table_id: str, uniqueness: dict[str, bool]) -> None:
    """Write ``is_unique`` flags onto a table's columns."""
    if not uniqueness:
        return
    _set_column_property(
        table_id,
        {name: bool(flag) for name, flag in uniqueness.items()},
        "is_unique",
    )


def store_column_distinct_values(table_id: str, values: dict[str, list]) -> None:
    """Write each column's lowest distinct values, JSON-encoded.

    Encoded like ``sample_values`` (types kept, nulls dropped), and a column
    whose list holds nothing is left alone.
    """
    encoded = {
        name: dumped
        for name, column_values in values.items()
        if (dumped := dump_sample_values(column_values)) is not None
    }
    _set_column_property(table_id, encoded, "distinct_values")


def store_column_distinct_ratios(table_id: str, ratios: dict[str, float]) -> None:
    """Write the measured share of distinct sampled values onto columns."""
    _set_column_property(
        table_id,
        {name: float(ratio) for name, ratio in ratios.items()},
        "distinct_ratio",
    )


def store_column_descriptions(table_id: str, descriptions: dict[str, str]) -> list[str]:
    """Write generated descriptions onto columns that lack a real one.

    A column lacks one when its description is not certified and is blank or
    merely repeats its name (case-insensitively). Returns the ids of the
    columns written. The check and the write are one unit.
    """
    if not descriptions:
        return []
    with graph_transaction():
        candidates = cypher.read_rows(
            "UNWIND $rows AS name\n"
            "MATCH (c:Column {table_id: $table_id, name: name})\n"
            "WHERE NOT coalesce(c.description_certified, false)\n"
            "RETURN c.id AS id, c.name AS name, c.description AS description",
            list(descriptions),
            table_id=table_id,
        )
        encode = _COLUMN.property("description").encode
        rows = []
        for candidate in candidates:
            current = (candidate["description"] or "").strip(" ")
            if current == "" or current.lower() == candidate["name"].lower():
                rows.append(
                    {
                        "id": candidate["id"],
                        "description": encode(descriptions[candidate["name"]]),
                    }
                )
        cypher.write_rows(
            "UNWIND $rows AS row\n"
            "MATCH (c:Column {id: row.id})\n"
            + cypher.changing(
                "c",
                "SET c.description = row.description, c.description_certified = false",
            ),
            rows,
        )
    return [row["id"] for row in rows]


def store_column_date_formats(table_id: str, date_formats: dict[str, str]) -> None:
    """Write inferred value notations onto Column ``format``.

    ``format`` is how values are written (``YYMMDD``, ``YYYY-MM-DD``), not
    what they are. A column whose notation could not be inferred is left
    alone rather than cleared.
    """
    _set_column_property(
        table_id,
        {name: str(fmt) for name, fmt in date_formats.items() if fmt},
        "format",
    )


# ---------------------------------------------------------------------------
# Metadata writes
# ---------------------------------------------------------------------------


def mark_table_as_junction(table_id: str) -> None:
    """Promote a catalog table to a junction table without ever clearing it."""
    cypher.write(
        "MATCH (t:Table {id: $table_id})\n"
        "WHERE NOT coalesce(t.is_junction_table, false)\n"
        + cypher.changing("t", "SET t.is_junction_table = true"),
        table_id=table_id,
    )


def apply_metadata_batch(
    database_name: str,
    table_rows: list[dict],
    column_rows: list[dict],
) -> None:
    """Write descriptions and sample values, **without overwriting with
    nothing**: a value the batch does not give keeps the stored one.

    One unit. A table name matches that name in every schema of the database.
    A key repeated in the batch takes the last value given for it.
    """
    table_description = _TABLE.property("description").encode
    column_description = _COLUMN.property("description").encode
    sample_values = _COLUMN.property("sample_values").encode
    with graph_transaction():
        cypher.write_rows(
            "UNWIND $rows AS row\n"
            "MATCH (d:Database {name: $database_name})\n"
            "MATCH (d)-[:CONTAINS]->(s:Schema)\n"
            "MATCH (t:Table {schema_id: s.id, name: row.table_name})\n"
            + cypher.changing("t", "SET t.description = row.description"),
            [
                {
                    "table_name": row["table_name"],
                    "description": table_description(row["description"]),
                }
                for row in table_rows or []
                if row.get("description") is not None
            ],
            database_name=database_name,
        )
        cypher.write_rows(
            "UNWIND $rows AS row\n"
            "MATCH (d:Database {name: $database_name})\n"
            "MATCH (d)-[:CONTAINS]->(s:Schema)\n"
            "MATCH (t:Table {schema_id: s.id, name: row.table_name})\n"
            "MATCH (c:Column {table_id: t.id, name: row.column_name})\n"
            + cypher.changing(
                "c",
                "SET c.description = coalesce(row.description, c.description),\n"
                "  c.sample_values = coalesce(row.sample_values, c.sample_values)",
            ),
            [
                {
                    "table_name": row["table_name"],
                    "column_name": row["column_name"],
                    "description": column_description(row.get("description")),
                    "sample_values": sample_values(row.get("sample_values")),
                }
                for row in column_rows or []
                if row.get("description") is not None
                or row.get("sample_values") is not None
            ],
            database_name=database_name,
        )


# ---------------------------------------------------------------------------
# Any catalog node
# ---------------------------------------------------------------------------


def _node_properties(label: str, node_id: str) -> dict[str, Any] | None:
    rows = cypher.read(
        f"MATCH (n:{label} {{id: $id}}) RETURN properties(n) AS props", id=node_id
    )
    return rows[0]["props"] if rows else None


def patch_catalog_node(
    node_id: str,
    properties: dict[str, Any],
) -> dict[str, Any] | None:
    """Write properties onto whichever catalog node carries *node_id*:
    a database, schema, table or column.

    Returns ``{id, label, props}`` with the node's whole row after the write,
    or ``None`` when no catalog node has the id. Properties the label does not
    have are dropped rather than rejected, and so is ``id``. The id of another
    parent moves the node under it, and raises
    :class:`~auto_ontology.store.cypher.MissingNodeError` when there is no such
    parent.

    ``sample_values`` given as a list is JSON-encoded as profiling writes it;
    a list with no value clears the samples.
    """
    for label in _NODE_LABELS:
        model = graph_schema.node(label)
        values = {k: v for k, v in properties.items() if k in model.names and k != "id"}
        if isinstance(values.get("sample_values"), list):
            values["sample_values"] = dump_sample_values(values["sample_values"])
        stored = _node_properties(label, node_id)
        if stored is None:
            continue
        if model.parent is not None and model.parent[1] in values:
            cypher.move_node(model, node_id, values.pop(model.parent[1]))
            stored = _node_properties(label, node_id) or stored
        if values:
            stored = cypher.write(
                f"MATCH (n:{label} {{id: $id}})\n"
                f"{cypher.changing('n', 'SET n += $values')}\n"
                "RETURN properties(n) AS props",
                id=node_id,
                values=model.stored(values),
            )[0]["props"]
        return {"id": node_id, "label": label, "props": model.row(stored)}
    return None


def fetch_node_properties_by_id(id: str, label: str | list[str]) -> dict | None:
    """A node's whole row plus its ``label``, or ``None``.

    With several labels the first that has the id wins. An unknown label is
    answered with ``None`` and a warning, not an exception: the label often
    arrives straight from a URL.
    """
    labels = label if isinstance(label, list) else [label]
    for candidate in labels:
        if candidate not in _NODE_LABELS:
            logger.warning(
                "Rejecting unknown label %r in fetch_node_properties_by_id", candidate
            )
            return None

    for candidate in labels:
        stored = _node_properties(candidate, id)
        if stored is not None:
            props = graph_schema.node(candidate).row(stored)
            props["label"] = candidate
            return props
    return None


def fetch_item_by_id(item_id: str, label: str | list[str]) -> dict | None:
    """As :func:`fetch_node_properties_by_id`, but logs when nothing matches."""
    result = fetch_node_properties_by_id(item_id, label)
    if result is None:
        logger.error("Required item with id %r not found.", item_id)
    return result


# ---------------------------------------------------------------------------
# Reads that reach the semantic tier
# ---------------------------------------------------------------------------


def fetch_tables_for_schema(
    schema_id: str,
    *,
    database_name: str | None = None,
    zone_ids: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Tables in a schema, by name, with column, SQL and Term counts and tags.

    ``description`` is the table's own, else that of a Term it represents.
    ``terms_count`` counts each Term once that the table represents or that
    one of its columns reaches through an attribute it has or references.
    *database_name* is accepted and ignored: a schema id is unique. With
    *zone_ids*, only the tables the zones reach are returned.
    """
    scoped = resolve_accessible_catalog_ids(zone_ids)
    where, parameters = "", {}
    if scoped is not None:
        where = "WHERE t.id IN $table_ids\n"
        parameters = {"table_ids": sorted(scoped["table_ids"])}
    found = cypher.read(
        "MATCH (s:Schema {id: $schema_id})\n"
        "MATCH (d:Database)-[:CONTAINS]->(s)\n"
        "MATCH (s)-[:CONTAINS]->(t:Table)\n"
        f"{where}"
        "RETURN t.id AS id, t.name AS name, t.table_type AS table_type,\n"
        "  d.name AS database_name, s.name AS schema_name,\n"
        "  t.description AS description,\n"
        "  t.description_certified AS description_certified,\n"
        "  t.owner_id AS owner_id,\n"
        "  COUNT { (t)-[:CONTAINS]->(:Column) } AS columns_count,\n"
        "  COUNT { (:Sql)-[:SQL]->(t) } AS sql_count,\n"
        f"  {_TERM_DESCRIPTIONS} AS terms,\n"
        "  [(t)-[:CONTAINS]->(:Column)-[:HAS_ATTRIBUTE|SEMANTIC_FK]->"
        "(:ColumnAttribute)-[:PROPERTY_OF]->(m:Term) | m.id] AS attribute_terms\n"
        "ORDER BY name",
        schema_id=schema_id,
        **parameters,
    )
    tags = fetch_tags_map(TARGET_TABLE, [row["id"] for row in found])
    rows = []
    for row in found:
        terms = row.pop("terms")
        reached = {term[0] for term in terms} | set(row.pop("attribute_terms"))
        row["description"] = _table_description(row["description"], terms)
        row["description_certified"] = bool(row["description_certified"])
        row["terms_count"] = len(reached)
        row["tags"] = tags.get(row["id"], [])
        rows.append(row)
    return rows


def fetch_all_tables_without_term(
    database_name: str | None = None,
) -> list[dict[str, Any]]:
    """Tables that represent no Term, by name: the work list for term
    compilation. One database's when *database_name* is given.

    ``description`` is the table's own.
    """
    database = "{name: $database_name}" if database_name is not None else ""
    parameters = {"database_name": database_name} if database_name is not None else {}
    return cypher.read(
        f"MATCH (d:Database {database})\n"
        "MATCH (d)-[:CONTAINS]->(s:Schema)\n"
        "MATCH (s)-[:CONTAINS]->(t:Table)\n"
        "WHERE NOT EXISTS { (t)-[:REPRESENTS]->(:Term) }\n"
        "RETURN t.id AS id, t.name AS name, t.description AS description,\n"
        "  t.pk AS pk, s.name AS schema_name\n"
        "ORDER BY name, id",
        **parameters,
    )


def fetch_columns_for_table(
    table_id: str,
    *,
    skip: int = 0,
    limit: int | None = None,
) -> dict[str, Any] | None:
    """A table with its columns nested, or ``None`` if the table is missing.

    Columns come back by ordinal position, a column without one last, ties
    broken by id, so *skip* and *limit* read one page of a total order; pair
    them with ``count_columns_for_table`` for the total. Omit *limit* for
    every column.

    **``None`` means the table is missing, never that the page is empty.**
    """
    header = cypher.read(
        "MATCH (t:Table {id: $table_id})\n"
        f"{_TABLE_PARENTS}"
        "RETURN t.name AS table_name, t.table_type AS table_type,\n"
        "  s.name AS schema_name, d.name AS database_name",
        table_id=table_id,
    )
    if not header:
        return None

    order, paging = cypher.page(["c.ordinal_position"], "c.id", skip=skip, limit=limit)
    columns = cypher.read(
        "MATCH (t:Table {id: $table_id})\n"
        "MATCH (t)-[:CONTAINS]->(c:Column)\n"
        "RETURN c.id AS id, c.ordinal_position AS ordinal_position,\n"
        "  c.name AS column_name, c.data_type AS data_type,\n"
        "  c.description AS description,\n"
        "  c.description_certified AS description_certified,\n"
        "  c.sample_values AS sample_values,\n"
        f"  {_OWN_ATTRIBUTES} AS attributes,\n"
        f"  {_REFERENCED_ATTRIBUTES} AS referenced\n"
        f"{order}",
        table_id=table_id,
        **paging,
    )
    tags = fetch_tags_map(TARGET_COLUMN, [column["id"] for column in columns])

    table = dict(header[0])
    table["columns"] = [
        {
            "id": column["id"],
            "ordinal_position": column["ordinal_position"],
            "column_name": column["column_name"],
            "data_type": column["data_type"],
            "description": _column_description(
                column["description"], column["attributes"], column["referenced"]
            ),
            "description_certified": bool(column["description_certified"]),
            # Rendered, not just decoded: a client gets display text.
            "sample_values": stringify_sample_values(column["sample_values"]),
            "tags": tags.get(column["id"], []),
        }
        for column in columns
    ]
    return table


def _semantic_fk_targets(
    attribute_ids: Iterable[str],
) -> dict[str, list[tuple[str, str, str, str]]]:
    """Where a semantic foreign key to each attribute lands: ``(schema,
    table, column, table id)`` of every column that owns the attribute.

    A statement of its own, by attribute id. As one pattern from the
    referencing column, in a comprehension, relate walks it from the schema
    end: 9.8 s for the 230 columns of ten tables at the reference size, where
    this is 7 ms.
    """
    found: dict[str, list[tuple[str, str, str, str]]] = {}
    for row in cypher.read_rows(
        "UNWIND $rows AS attribute_id\n"
        "MATCH (a:ColumnAttribute {id: attribute_id})\n"
        "MATCH (o:Column)-[:HAS_ATTRIBUTE]->(a)\n"
        "MATCH (ot:Table)-[:CONTAINS]->(o)\n"
        "MATCH (os:Schema)-[:CONTAINS]->(ot)\n"
        "RETURN attribute_id, os.name AS schema_name, ot.name AS table_name,\n"
        "  o.name AS column_name, ot.id AS table_id",
        sorted(set(attribute_ids)),
    ):
        found.setdefault(row["attribute_id"], []).append(
            (row["schema_name"], row["table_name"], row["column_name"], row["table_id"])
        )
    return found


def fetch_tables_by_ids(table_ids: list[str]) -> list[dict[str, Any]]:
    """Tables, by id, each with its columns' ids, names, types, descriptions
    and samples, in ordinal order, ties broken by column id.

    A table with no columns does not appear. A column's ``semantic_fk`` is the
    ``schema.table.column`` its semantic foreign key lands on, the first by
    those names when there are several, or ``None``. ``is_nullable`` ``None``
    means the connector could not determine it.

    Returns ``[]`` rather than raising if the read fails: this decorates
    retrieval results. In a writing request the failed statement has still
    doomed the request's transaction.
    """
    if not table_ids:
        return []
    try:
        rows = cypher.read_rows(
            "UNWIND $rows AS table_id\n"
            "MATCH (t:Table {id: table_id})\n"
            f"WITH t, {_TERM_DESCRIPTIONS} AS terms\n"
            f"{_TABLE_PARENTS}"
            "MATCH (t)-[:CONTAINS]->(c:Column)\n"
            "RETURN t.id AS id, t.name AS name, t.description AS description,\n"
            "  terms, t.pk AS pk, d.name AS database_name, s.name AS schema_name,\n"
            "  c.id AS column_id, c.name AS column_name, c.data_type AS data_type,\n"
            "  c.description AS column_description,\n"
            f"  {_OWN_ATTRIBUTES} AS attributes,\n"
            f"  {_REFERENCED_ATTRIBUTES} AS referenced,\n"
            "  c.format AS format, c.sample_values AS sample_values,\n"
            "  c.is_nullable AS is_nullable,\n"
            "  c.ordinal_position AS ordinal_position",
            list(dict.fromkeys(table_ids)),
        )
        landing = _semantic_fk_targets(
            attribute[0] for row in rows for attribute in row["referenced"]
        )
    except Exception:
        logger.warning("fetch_tables_by_ids: query failed", exc_info=True)
        return []

    rows.sort(key=lambda row: (row["id"], _ordinal(row), row["column_id"]))
    tables: dict[str, dict[str, Any]] = {}
    for row in rows:
        table = tables.setdefault(
            row["id"],
            {
                "id": row["id"],
                "name": row["name"] or "",
                "description": _table_description(row["description"], row["terms"])
                or "",
                "database_name": row["database_name"] or "",
                "schema_name": row["schema_name"] or "",
                "label": "Table",
                # The prediction graph keys its entities on this, so it has
                # to survive every path to relevant_tables.
                "pk": row.get("pk") or [],
                "columns": [],
            },
        )
        targets = sorted(
            target[:3]
            for attribute in row["referenced"]
            for target in landing.get(attribute[0], ())
        )
        table["columns"].append(
            {
                "id": row["column_id"],
                "name": row["column_name"],
                "data_type": row["data_type"],
                "description": _column_description(
                    row["column_description"], row["attributes"], row["referenced"]
                ),
                "format": row["format"],
                "sample_values": parse_sample_values(row["sample_values"]),
                "is_nullable": row["is_nullable"],
                "semantic_fk": ".".join(targets[0]) if targets else None,
            }
        )
    return list(tables.values())


def fetch_table_column_names(database_name: str | None) -> list[dict[str, Any]]:
    """Every table in *database_name* (all databases when ``None`` or empty)
    that has a column: ``{id, name, schema_name, database_name, columns}``.

    Tables by id, each one's column names by ordinal position, a column
    without one first.
    """
    database = "{name: $database_name}" if database_name else ""
    parameters = {"database_name": database_name} if database_name else {}
    rows = cypher.read(
        f"MATCH (d:Database {database})\n"
        "MATCH (d)-[:CONTAINS]->(s:Schema)\n"
        "MATCH (s)-[:CONTAINS]->(t:Table)\n"
        "MATCH (t)-[:CONTAINS]->(c:Column)\n"
        "RETURN t.id AS id, t.name AS name, d.name AS database_name,\n"
        "  s.name AS schema_name, c.name AS column_name\n"
        f"ORDER BY id, {cypher.nulls_first('c.ordinal_position')}",
        **parameters,
    )

    tables: dict[str, dict[str, Any]] = {}
    for row in rows:
        table = tables.setdefault(
            str(row["id"]),
            {
                "id": str(row["id"]),
                "name": row["name"] or "",
                "schema_name": row["schema_name"] or "",
                "database_name": row["database_name"] or "",
                "columns": [],
            },
        )
        table["columns"].append(row["column_name"])
    return list(tables.values())


def fetch_table_context(table_id: str) -> dict[str, Any]:
    """``{columns, fks}`` for one table: what the SQL generator is handed.

    Columns are in ordinal order, ties broken by id. ``description`` falls
    back through the column's attributes; ``own_description`` is the column's
    alone. ``is_foreign_key_target`` marks a column some other column's
    foreign key points at. Both lists are empty for an unknown table.
    """
    columns = [
        {
            "id": r["id"],
            "name": r["name"],
            "data_type": r["data_type"],
            "description": _column_description(
                r["own_description"], r["attributes"], r["referenced"]
            ),
            "own_description": r["own_description"],
            "ordinal_position": r["ordinal_position"],
            "sample_values": r["sample_values"],
            "format": r["format"],
            "is_foreign_key_target": bool(r["is_foreign_key_target"]),
        }
        for r in cypher.read(
            "MATCH (t:Table {id: $table_id})\n"
            "MATCH (t)-[:CONTAINS]->(c:Column)\n"
            "RETURN c.id AS id, c.name AS name, c.data_type AS data_type,\n"
            "  c.description AS own_description,\n"
            f"  {_OWN_ATTRIBUTES} AS attributes,\n"
            f"  {_REFERENCED_ATTRIBUTES} AS referenced,\n"
            "  c.ordinal_position AS ordinal_position,\n"
            "  c.sample_values AS sample_values, c.format AS format,\n"
            "  EXISTS { (:Column)-[:FOREIGN_KEY]->(c) } AS is_foreign_key_target\n"
            "ORDER BY ordinal_position, id",
            table_id=table_id,
        )
    ]
    fks = cypher.read(
        "MATCH (t:Table {id: $table_id})\n"
        "MATCH (t)-[:CONTAINS]->(source:Column)\n"
        "MATCH (source)-[:FOREIGN_KEY]->(target:Column)\n"
        "MATCH (target_table:Table)-[:CONTAINS]->(target)\n"
        "RETURN source.name AS source_column, target.name AS target_column,\n"
        "  target_table.name AS target_table, target_table.id AS target_table_id",
        table_id=table_id,
    )
    return {"columns": columns, "fks": fks}


def fetch_tables_and_columns_by_node_ids(
    node_ids: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    """Table and column frames for ``CatalogEmbeddingRowsOp``.

    *node_ids* mixes table and column ids freely. A table id pulls in all of
    its columns; a column id pulls in only itself. Both frames carry
    ``database_name``, and the third return value is the first one found, or
    ``""``: the caller assumes a single database and nothing here enforces it.
    A column's description falls back through its attributes; a table's is
    its own.
    """
    ids = list(dict.fromkeys(node_ids))
    column = (
        f"{_TABLE_PARENTS}"
        "RETURN c.id AS id, t.name AS table_name, s.name AS table_schema,\n"
        "  c.name AS column_name, c.data_type AS data_type,\n"
        "  c.description AS description,\n"
        f"  {_OWN_ATTRIBUTES} AS attributes,\n"
        f"  {_REFERENCED_ATTRIBUTES} AS referenced,\n"
        "  c.sample_values AS sample_values, d.name AS database_name"
    )
    # An id is a table's or a column's: one lookup on each key, never an OR
    # across the two, which relate plans as a scan.
    of_tables = cypher.read_rows(
        "UNWIND $rows AS node_id\n"
        "MATCH (t:Table {id: node_id})\n"
        f"MATCH (t)-[:CONTAINS]->(c:Column)\n{column}",
        ids,
    )
    by_id = cypher.read_rows(
        "UNWIND $rows AS node_id\n"
        "MATCH (c:Column {id: node_id})\n"
        f"MATCH (t:Table)-[:CONTAINS]->(c)\n{column}",
        ids,
    )
    columns = {row["id"]: row for row in (*of_tables, *by_id)}
    columns_df = pd.DataFrame(
        [
            {
                "id": row["id"],
                "table_name": row["table_name"],
                "table_schema": row["table_schema"],
                "column_name": row["column_name"],
                "data_type": row["data_type"],
                "description": _column_description(
                    row["description"], row["attributes"], row["referenced"]
                ),
                # Rendered here: the operator downstream slices it to five
                # values, and on JSON text that takes five characters.
                "sample_values": stringify_sample_values(row["sample_values"]),
                "database_name": row["database_name"],
            }
            for row in columns.values()
        ]
    )
    tables_df = pd.DataFrame(
        cypher.read_rows(
            "UNWIND $rows AS node_id\n"
            "MATCH (t:Table {id: node_id})\n"
            f"{_TABLE_PARENTS}"
            "RETURN t.id AS id, t.name AS table_name, s.name AS table_schema,\n"
            "  t.table_type AS table_type, t.description AS description,\n"
            "  d.name AS database_name",
            ids,
        )
    )

    database_name = ""
    for frame in (tables_df, columns_df):
        if not frame.empty:
            database_name = str(frame.iloc[0].get("database_name") or "")
            break
    return tables_df, columns_df, database_name


def fetch_bridge_table_candidates(database_name: str) -> list[dict[str, Any]]:
    """Pure-FK junction tables eligible for a bridge SqlAttribute, by name.

    A table qualifies when it has at least two columns, **every** column
    resolves to exactly one target column, none of its columns has a
    ColumnAttribute, and no bridge SqlAttribute reads it yet. A column
    resolves through its foreign keys, or, when it has none, through its
    semantic foreign keys: to the columns that own the attribute it
    references. Self-referential bridges count.

    Each row is ``{table_id, table_name, schema_name, description, fk_pairs}``
    with one ``{source_column, target_table, target_schema, target_column,
    target_table_id}`` per column, in no particular order.
    """
    candidates = cypher.read(
        "MATCH (d:Database {name: $database_name})\n"
        "MATCH (d)-[:CONTAINS]->(s:Schema)\n"
        "MATCH (s)-[:CONTAINS]->(t:Table)\n"
        "WHERE NOT EXISTS { (t)-[:CONTAINS]->(:Column)-[:HAS_ATTRIBUTE]->() }\n"
        "  AND NOT EXISTS {\n"
        "    MATCH (t)<-[:SQL]-(:Sql)<-[:HAS_SQL]-(a:SqlAttribute)\n"
        "    WHERE a.source = $bridge\n"
        "  }\n"
        "  AND NOT EXISTS {\n"
        "    MATCH (t)-[:CONTAINS]->(c:Column)\n"
        "    WHERE NOT EXISTS { (c)-[:FOREIGN_KEY|SEMANTIC_FK]->() }\n"
        "  }\n"
        "RETURN t.id AS table_id, t.name AS table_name, s.name AS schema_name,\n"
        "  t.description AS description\n"
        "ORDER BY table_name, table_id",
        database_name=database_name,
        bridge=SQL_ATTR_SOURCE_BRIDGE,
    )
    if not candidates:
        return []

    columns = cypher.read_rows(
        "UNWIND $rows AS table_id\n"
        "MATCH (t:Table {id: table_id})\n"
        "MATCH (t)-[:CONTAINS]->(c:Column)\n"
        "RETURN t.id AS table_id, c.name AS source_column,\n"
        "  [(c)-[:FOREIGN_KEY]->(o:Column)<-[:CONTAINS]-(ot:Table)"
        "<-[:CONTAINS]-(os:Schema) | [os.name, ot.name, o.name, ot.id]]"
        " AS fk_targets,\n"
        "  [(c)-[:SEMANTIC_FK]->(a:ColumnAttribute) | a.id] AS referenced",
        [candidate["table_id"] for candidate in candidates],
    )
    landing = _semantic_fk_targets(
        attribute_id for row in columns for attribute_id in row["referenced"]
    )

    pairs: dict[str, list[dict[str, Any]]] = {}
    unresolved: set[str] = set()
    for row in columns:
        # A real key wins over a semantic one, and a target counts once
        # however many keys or attribute owners lead to it.
        targets = {tuple(target) for target in row["fk_targets"]} or {
            target
            for attribute_id in row["referenced"]
            for target in landing.get(attribute_id, ())
        }
        # Exactly one: a column resolving twice would hand the bridge a join
        # to a table the junction does not connect.
        if len(targets) != 1:
            unresolved.add(row["table_id"])
            continue
        schema_name, table_name, column_name, target_table_id = next(iter(targets))
        pairs.setdefault(row["table_id"], []).append(
            {
                "source_column": row["source_column"],
                "target_table": table_name,
                "target_schema": schema_name,
                "target_column": column_name,
                "target_table_id": target_table_id,
            }
        )

    return [
        {**candidate, "fk_pairs": pairs[candidate["table_id"]]}
        for candidate in candidates
        if candidate["table_id"] not in unresolved
        and len(pairs.get(candidate["table_id"], [])) >= 2
    ]


def _tables_named(table_name: str, database_name: str | None) -> list[str]:
    """Ids of the tables with that name, compared without case, in one
    database when it is named; lowest id first."""
    scope = (
        "MATCH (s:Schema {id: t.schema_id})\n"
        "MATCH (d:Database {id: s.database_id})\n"
        "WHERE d.name = $database_name\n"
        if database_name
        else ""
    )
    parameters = {"database_name": database_name} if database_name else {}
    rows = cypher.read(
        f"MATCH (t:Table {{name_lower: $name_lower}})\n{scope}"
        "RETURN t.id AS id ORDER BY id",
        name_lower=table_name.lower(),
        **parameters,
    )
    return [row["id"] for row in rows]


def find_column_id_by_table_and_name(
    table_name: str,
    column_name: str,
    database_name: str | None = None,
) -> str | None:
    """Resolve a ``table.column`` reference from generated SQL to its Column id.

    Case-insensitive on both names. With *database_name* the match is scoped
    to that database, and the lowest-id match is returned. Without it, a
    reference that matches columns of several tables is ambiguous and answers
    ``None``, as no match does: callers treat "can't verify" like "no known
    edge".
    """
    if not table_name or not column_name:
        return None
    table_ids = _tables_named(table_name, database_name)
    wanted = column_name.lower()
    found = sorted(
        row["id"]
        for row in cypher.read_rows(
            "UNWIND $rows AS table_id\n"
            "MATCH (t:Table {id: table_id})\n"
            "MATCH (t)-[:CONTAINS]->(c:Column)\n"
            "RETURN c.id AS id, c.name AS name",
            table_ids,
        )
        if row["name"].lower() == wanted
    )
    if not database_name and len(found) > 1:
        logger.info(
            "find_column_id_by_table_and_name: ambiguous match for %s.%s "
            "with no database_name given — treating as unresolved",
            table_name,
            column_name,
        )
        return None
    return found[0] if found else None


def find_table_id_by_name(
    table_name: str, database_name: str | None = None
) -> str | None:
    """Resolve a bare table name (from a join-path hop) to its Table id.

    Case-insensitive. With *database_name* the lowest-id match in that
    database is returned; without it a name several tables share answers
    ``None``.
    """
    if not table_name:
        return None
    found = _tables_named(table_name, database_name)
    if not database_name and len(found) > 1:
        logger.info(
            "find_table_id_by_name: ambiguous match for %s with no "
            "database_name given — treating as unresolved",
            table_name,
        )
        return None
    return found[0] if found else None


def find_table_key_columns(
    table_name: str, database_name: str | None = None
) -> dict[str, list[str]]:
    """``{"pk": [...], "unique": [...]}`` column names, lowercased, of the
    lowest-id table with that name (case-insensitive), in *database_name*
    when given.

    ``pk`` is the declared key. ``unique`` holds the columns profiling found
    fully distinct: flagged unique with a ``distinct_ratio`` of 1.0, or with
    none measured. Both are empty when no table matches.
    """
    empty: dict[str, list[str]] = {"pk": [], "unique": []}
    if not table_name:
        return empty
    found = _tables_named(table_name, database_name)
    if not found:
        return empty
    rows = cypher.read(
        "MATCH (t:Table {id: $table_id})\n"
        "RETURN t.pk AS pk,\n"
        "  [(t)-[:CONTAINS]->(c:Column)\n"
        "   WHERE c.is_unique = true\n"
        "     AND (c.distinct_ratio IS NULL OR c.distinct_ratio >= 1.0)\n"
        "   | [c.ordinal_position, c.id, c.name]] AS unique_columns",
        table_id=found[0],
    )
    pk_cols = [str(c).lower() for c in (rows[0]["pk"] or [])]
    ordered = sorted(
        rows[0]["unique_columns"], key=lambda c: (c[0] is None, c[0] or 0, c[1])
    )
    unique_cols = list(dict.fromkeys(c[2].lower() for c in ordered if c[2]))
    return {"pk": pk_cols, "unique": unique_cols}


def fetch_table_key_profile(table_id: str) -> dict[str, Any] | None:
    """Declared key and profiled uniqueness of one catalog table, by id.

    ``{"pk": [...], "columns": {name: (is_unique, distinct_ratio)}}``, names
    lowercased, or ``None`` when no table has *table_id*. It keeps the columns
    that are not unique: a ``distinct_ratio`` below 1.0 means profiling saw a
    value repeat.
    """
    rows = cypher.read(
        "MATCH (t:Table {id: $table_id})\n"
        "RETURN t.pk AS pk,\n"
        "  [(t)-[:CONTAINS]->(c:Column)"
        " | [c.name, c.is_unique, c.distinct_ratio]] AS columns",
        table_id=table_id,
    )
    if not rows:
        return None
    return {
        "pk": [str(c).lower() for c in (rows[0]["pk"] or [])],
        "columns": {
            name.lower(): (is_unique, distinct_ratio)
            for name, is_unique, distinct_ratio in rows[0]["columns"]
            if name
        },
    }
