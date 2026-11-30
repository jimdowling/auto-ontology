# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""ColumnAttribute and SEMANTIC_FK reads and writes, plus join-path traversal.

``find_join_path`` and ``find_table_bridge`` both project semantic FK and
owner relationships into undirected table edges (``_find_table_join_hops``),
then run BFS over tables while keeping the join columns on every edge.

A statement matches each hop in a ``MATCH`` clause of its own. Where SQL
picked "the lowest-id row", the candidates are read with the row and the
pick is made here.
"""

from __future__ import annotations

import itertools
import logging
from collections import defaultdict, deque
from typing import Any

from auto_ontology.dal.types import utcnow
from auto_ontology.dal_graph.datasources import fetch_col_table_contexts
from auto_ontology.dal_graph.term_families import ATTRIBUTE_FAMILY_PREFIXES
from auto_ontology.semantic.constants import SEMANTIC_SOURCE
from auto_ontology.store import cypher, graph_schema
from auto_ontology.store.context import GraphContextError, graph_transaction
from auto_ontology.utils.sample_values import stringify_sample_values

logger = logging.getLogger(__name__)

#: Path length ceiling, in **edges**: a hop from one FK column to the next is
#: four edges (Column -SEMANTIC_FK-> ColumnAttribute -HAS_ATTRIBUTE-> Column
#: -CONTAINS- Table -CONTAINS- Column), so an n-hop path is ``4n - 2``.
MAX_PATH_DEPTH = 30

_ATTRIBUTE = graph_schema.node(graph_schema.COLUMN_ATTRIBUTE)

#: A SEMANTIC_FK ``r`` that join paths may use. The SQL column was NOT NULL
#: with default true.
_USED = "coalesce(r.use_in_join_paths, true) = true"

#: Name of the PII tag, as ``auto_ontology.dal.tags`` has it.
_PII = "pii"

#: The table ``x``, schema ``s`` and database ``d`` of a bound column ``c``,
#: when that database is ``$database_name``. The reads by database start
#: from the attributes and their links, which are few, and climb to the
#: database: from the database down they would walk every column.
_COLUMN_IN_DATABASE = (
    "MATCH (x:Table {id: c.table_id})\n"
    "MATCH (s:Schema {id: x.schema_id})\n"
    "MATCH (d:Database {id: s.database_id})\n"
    "WHERE d.name = $database_name\n"
)


def _blank(text: str | None) -> bool:
    """MySQL's ``trim(coalesce(text, '')) = ''``: spaces only are trimmed."""
    return (text or "").strip(" ") == ""


# ---------------------------------------------------------------------------
# ColumnAttribute
# ---------------------------------------------------------------------------


def merge_column_attribute(
    *,
    term_name: str,
    table_id: str,
    source_column: str,
    attr_name: str,
    datatype: str,
    description: str | None = None,
) -> str | None:
    """Upsert a ``semantic`` ColumnAttribute on its five-part key, link it to
    its column (``HAS_ATTRIBUTE``) and its Term (``PROPERTY_OF``), and return
    its id.

    Returns ``None``, writing nothing, when the table has no column
    *source_column* or there is no ``semantic`` Term *term_name*. An existing
    attribute takes *datatype*, and *description* only when one is given. An
    attribute that already is a property of a Term keeps that Term. One
    transaction.
    """
    found = cypher.read(
        "OPTIONAL MATCH (c:Column {table_id: $table_id, name: $source_column})\n"
        "OPTIONAL MATCH (t:Term {name: $term_name, source: $semantic})\n"
        "RETURN c.id AS column_id, t.id AS term_id",
        table_id=table_id,
        source_column=source_column,
        term_name=term_name,
        semantic=SEMANTIC_SOURCE,
    )
    if not found or not found[0]["column_id"] or not found[0]["term_id"]:
        return None
    column_id, term_id = found[0]["column_id"], found[0]["term_id"]

    values = {
        "name": attr_name,
        "source_column": source_column,
        "term_name": term_name,
        "table_id": table_id,
        "source": SEMANTIC_SOURCE,
        "datatype": datatype,
        "description": description,
    }
    on_match: dict[str, Any] = {"datatype": datatype}
    if description is not None:
        on_match["description"] = description
    with graph_transaction():
        attribute_id = cypher.merge_node(_ATTRIBUTE, values, on_match)
        cypher.write(
            "MATCH (c:Column {id: $column_id})\n"
            "MATCH (a:ColumnAttribute {id: $attribute_id})\n"
            "MERGE (c)-[r:HAS_ATTRIBUTE]->(a) ON CREATE SET r += $prov",
            column_id=column_id,
            attribute_id=attribute_id,
        )
        # One Term per attribute: a link to another Term is left as it is, as
        # the SQL insert that collided on UNIQUE(attribute_id) did.
        cypher.write(
            "MATCH (a:ColumnAttribute {id: $attribute_id})\n"
            "MATCH (t:Term {id: $term_id})\n"
            "WITH a, t WHERE NOT EXISTS { MATCH (a)-[:PROPERTY_OF]->(:Term) }\n"
            "CREATE (a)-[r:PROPERTY_OF]->(t) SET r += $prov",
            attribute_id=attribute_id,
            term_id=term_id,
        )
    return attribute_id


def fetch_column_attribute_column(attr_id: str) -> dict[str, Any] | None:
    """``{id, data_type}`` of the lowest-id Column that has the attribute, or
    ``None`` when there is none or the attribute is missing."""
    rows = cypher.read(
        "MATCH (a:ColumnAttribute {id: $attr_id})\n"
        "MATCH (c:Column)-[:HAS_ATTRIBUTE]->(a)\n"
        "RETURN c.id AS id, c.data_type AS data_type\n"
        "ORDER BY id LIMIT 1",
        attr_id=attr_id,
    )
    return dict(rows[0]) if rows else None


def update_column_attribute(
    attr_id: str,
    term_id: str,
    *,
    name: str | None = None,
    description: str | None = None,
    certified: bool | None = None,
    modified_by: str | None = None,
    touch: bool = False,
) -> dict[str, Any] | None:
    """Update an attribute's metadata and return the context an embed needs.

    ``None``, changing nothing, when the attribute does not exist or is not a
    property of *term_id*. A ``None`` argument leaves its property alone.
    *touch* marks a person's edit: ``modified`` and ``modified_by`` are set.

    The context is that of the lowest-id column that has the attribute, with
    ``None`` column and database fields when there is none. Raises
    ``relate.IntegrityError`` when a rename lands on another attribute's
    five-part key.
    """
    values: dict[str, Any] = {
        key: value
        for key, value in (
            ("name", name),
            ("description", description),
            ("certified", certified),
        )
        if value is not None
    }
    if touch:
        values["modified"] = utcnow()
        values["modified_by"] = modified_by
    updated = cypher.write(
        "MATCH (a:ColumnAttribute {id: $attr_id})\n"
        "MATCH (a)-[:PROPERTY_OF]->(:Term {id: $term_id})\n"
        + cypher.changing("a", "SET a += $values")
        + "\nRETURN a.id AS id",
        attr_id=attr_id,
        term_id=term_id,
        values=_ATTRIBUTE.stored(values),
    )
    if not updated:
        return None

    rows = cypher.read(
        "MATCH (a:ColumnAttribute {id: $attr_id})\n"
        "MATCH (a)-[:PROPERTY_OF]->(t:Term {id: $term_id})\n"
        "OPTIONAL MATCH (c:Column)-[:HAS_ATTRIBUTE]->(a)\n"
        "OPTIONAL MATCH (x:Table)-[:CONTAINS]->(c)\n"
        "OPTIONAL MATCH (s:Schema)-[:CONTAINS]->(x)\n"
        "OPTIONAL MATCH (d:Database)-[:CONTAINS]->(s)\n"
        "RETURN a.id AS id, a.name AS name, a.description AS description,\n"
        "  a.term_name AS term_name, a.source_column AS source_column,\n"
        "  coalesce(a.certified, false) AS certified, c.id AS column_id,\n"
        "  c.description AS column_description,\n"
        "  c.sample_values AS sample_values,\n"
        f"  {ATTRIBUTE_FAMILY_PREFIXES} AS family_prefixes,\n"
        "  t.id AS term_id, t.synonyms AS term_synonyms,\n"
        "  d.name AS database_name\n"
        f"ORDER BY {cypher.nulls_first('c.id')} LIMIT 1",
        attr_id=attr_id,
        term_id=term_id,
    )
    if not rows:
        return None
    row = dict(rows[0])
    prefixes = [prefix for prefix in row.pop("family_prefixes") if prefix is not None]
    row["family_prefix"] = min(prefixes, default=None)
    return row


def find_column_attribute_by_column_id(column_id: str) -> str | None:
    """The lowest-id ``semantic`` ColumnAttribute the column has, if any."""
    rows = cypher.read(
        "MATCH (c:Column {id: $column_id})\n"
        "MATCH (c)-[:HAS_ATTRIBUTE]->(a:ColumnAttribute)\n"
        "WHERE a.source = $semantic\n"
        "RETURN a.id AS id ORDER BY id LIMIT 1",
        column_id=column_id,
        semantic=SEMANTIC_SOURCE,
    )
    return rows[0]["id"] if rows else None


def fetch_attr_sample_values(attr_ids: list[str]) -> dict[str, list[str]]:
    """Profiled sample values of each attribute's owning column, keyed by attribute id.

    The owning column is the one linked by ``HAS_ATTRIBUTE``. Values are the
    column's persisted ``sample_values``: the full distinct set for a
    low-cardinality text column, the most common few otherwise, so a value that
    is absent here may still exist in the warehouse. PII-tagged columns and
    empty profiles are left out, including samples stored before a column was
    tagged. An attribute with several owning columns gets their values in
    column id order.

    Returns ``{}`` on a failed read rather than raising, like its neighbours:
    this only widens what counts as covered. A missing graph binding raises
    :class:`~auto_ontology.store.context.GraphContextError`.
    """
    if not attr_ids:
        return {}
    try:
        rows = cypher.read_rows(
            "UNWIND $rows AS attr_id\n"
            "MATCH (a:ColumnAttribute) WHERE a.id = attr_id\n"
            "WITH attr_id, a MATCH (c:Column)-[:HAS_ATTRIBUTE]->(a)\n"
            "WHERE c.sample_values IS NOT NULL\n"
            "RETURN attr_id, c.id AS column_id, c.sample_values AS sample_values,\n"
            "  [(c)-[:TAGGED]->(g:Tag) | g.name] AS tags\n"
            "ORDER BY attr_id, column_id",
            list(dict.fromkeys(attr_ids)),
        )
    except GraphContextError:
        raise
    except Exception:
        logger.warning("fetch_attr_sample_values: query failed", exc_info=True)
        return {}

    result: dict[str, list[str]] = {}
    for row in rows:
        # MySQL's lower(trim(name)): spaces only are trimmed.
        if any((name or "").strip(" ").lower() == _PII for name in row["tags"]):
            continue
        values = stringify_sample_values(row["sample_values"])
        if values:
            result.setdefault(row["attr_id"], []).extend(values)
    return result


def fetch_attr_column_contexts(
    attr_ids: list[str],
    *,
    database_name: str | None,
) -> dict[str, dict]:
    """Catalog context for each attribute id, keyed by that id.

    The column is the lowest-id one that has the attribute
    (``HAS_ATTRIBUTE``), else the lowest-id one that references it
    (``SEMANTIC_FK``): the attribute describes its owning column. An
    attribute with neither still gets an entry, with empty names. With
    *database_name*, a column of another database keeps its column, table
    and schema and has an empty ``database_name``.

    Returns ``{}`` on failure rather than raising: this decorates results.
    """
    if not attr_ids:
        return {}
    try:
        rows = cypher.read_rows(
            "UNWIND $rows AS attr_id\n"
            "MATCH (a:ColumnAttribute {id: attr_id})\n"
            "RETURN attr_id, a.name AS attr_name,\n"
            "  a.description AS attr_description, a.datatype AS datatype,\n"
            "  [(c:Column)-[:HAS_ATTRIBUTE]->(a) | c.id] AS owners,\n"
            "  [(c:Column)-[:SEMANTIC_FK]->(a) | c.id] AS referrers,\n"
            "  [(a)-[:PROPERTY_OF]->(t:Term) | t.name] AS terms",
            list(dict.fromkeys(attr_ids)),
        )
        picked = {
            row["attr_id"]: (min(row["owners"]) if row["owners"] else None)
            or (min(row["referrers"]) if row["referrers"] else None)
            for row in rows
        }
        contexts = _column_contexts(
            [column_id for column_id in picked.values() if column_id]
        )
    except Exception:
        logger.warning("fetch_attr_column_contexts: query failed", exc_info=True)
        return {}

    result: dict[str, dict] = {}
    for row in rows:
        column = contexts.get(picked[row["attr_id"]], {})
        database = column.get("database_name")
        if database_name is not None and database != database_name:
            database = None
        result[row["attr_id"]] = {
            "attr_name": row["attr_name"] or "",
            "attr_description": row["attr_description"] or "",
            "col_id": column.get("col_id"),
            "col_name": column.get("col_name") or "",
            "table_id": column.get("table_id"),
            "table_name": column.get("table_name") or "",
            "schema_name": column.get("schema_name") or "",
            "database_name": database or "",
            "term_name": min(row["terms"], default=None) or "",
            "datatype": row["datatype"] or "",
        }
    return result


def _column_contexts(column_ids: list[str]) -> dict[str, dict[str, Any]]:
    """Column id to its name and its table, schema and database names."""
    return {
        row["col_id"]: row
        for row in cypher.read_rows(
            "UNWIND $rows AS column_id\n"
            "MATCH (c:Column {id: column_id})\n"
            "MATCH (x:Table)-[:CONTAINS]->(c)\n"
            "MATCH (s:Schema)-[:CONTAINS]->(x)\n"
            "MATCH (d:Database)-[:CONTAINS]->(s)\n"
            "RETURN c.id AS col_id, c.name AS col_name, x.id AS table_id,\n"
            "  x.name AS table_name, s.name AS schema_name,\n"
            "  d.name AS database_name",
            sorted(set(column_ids)),
        )
    }


# ---------------------------------------------------------------------------
# Column lookup by name (for verifying a join predicate already written in SQL)
# ---------------------------------------------------------------------------


def column_participates_in_semantic_fk(col_id: str) -> bool:
    """Whether *col_id* has an outgoing ``SEMANTIC_FK``, or has a
    ColumnAttribute some column's ``SEMANTIC_FK`` points at."""
    if not col_id:
        return False
    rows = cypher.read(
        "MATCH (c:Column {id: $col_id})\n"
        "RETURN EXISTS { MATCH (c)-[:SEMANTIC_FK]->(:ColumnAttribute) }\n"
        "  OR EXISTS { MATCH (c)-[:HAS_ATTRIBUTE]->(a:ColumnAttribute)\n"
        "    MATCH (:Column)-[:SEMANTIC_FK]->(a) } AS participates",
        col_id=col_id,
    )
    return bool(rows and rows[0]["participates"])


# ---------------------------------------------------------------------------
# SEMANTIC_FK
# ---------------------------------------------------------------------------


def find_unlinked_fk_columns(
    database_name: str | None = None,
) -> list[dict[str, Any]]:
    """Columns with neither a ``SEMANTIC_FK`` nor a ``HAS_ATTRIBUTE``, in no
    order: the work list for FK resolution, one database's with
    *database_name*.

    One row per declared foreign key of the column, ``fk_target_col_id``
    naming its target, or one with ``None`` when it declares none.
    """
    database = "{name: $database_name}" if database_name is not None else ""
    parameters = {"database_name": database_name} if database_name is not None else {}
    return cypher.read(
        f"MATCH (d:Database {database})\n"
        "MATCH (d)-[:CONTAINS]->(s:Schema)\n"
        "MATCH (s)-[:CONTAINS]->(x:Table)\n"
        "MATCH (x)-[:CONTAINS]->(c:Column)\n"
        "WHERE NOT EXISTS { MATCH (c)-[:SEMANTIC_FK]->(:ColumnAttribute) }\n"
        "  AND NOT EXISTS { MATCH (c)-[:HAS_ATTRIBUTE]->(:ColumnAttribute) }\n"
        "OPTIONAL MATCH (c)-[:FOREIGN_KEY]->(o:Column)\n"
        "RETURN c.id AS id, c.name AS name, c.description AS description,\n"
        "  c.sample_values AS sample_values,\n"
        "  c.distinct_values AS distinct_values, c.data_type AS data_type,\n"
        "  c.is_unique AS is_unique, x.id AS table_id, x.name AS table_name,\n"
        "  s.name AS schema_name, o.id AS fk_target_col_id",
        **parameters,
    )


def fetch_value_key_candidates(database_name: str) -> list[dict[str, Any]]:
    """Every column of *database_name* a semantic FK may point at: one that
    has a ColumnAttribute and was profiled unique, and is not tagged ``PII``.

    One row per column, by table name, column name, then column id, with the
    lowest-id attribute it has and its stored ``distinct_values``, ``None``
    until a probe wrote them. Rows carry ``attribute_id``, ``column_id``,
    ``column_name``, ``data_type``, ``distinct_values``, ``table_id``,
    ``table_name`` and ``schema_name``.
    """
    rows = cypher.read(
        "MATCH (a:ColumnAttribute)\n"
        "WITH a MATCH (c:Column)-[:HAS_ATTRIBUTE]->(a)\n"
        # The filter in a WITH of its own: as the MATCH's WHERE, before the
        # aggregation, relate 1.4.0 takes 65 ms here instead of 3.
        "WITH c, a WHERE c.is_unique = true\n"
        "WITH c, min(a.id) AS attribute_id\n"
        f"{_COLUMN_IN_DATABASE}"
        "RETURN attribute_id, c.id AS column_id,\n"
        "  c.name AS column_name, c.data_type AS data_type,\n"
        "  c.distinct_values AS distinct_values, x.id AS table_id,\n"
        "  x.name AS table_name, s.name AS schema_name,\n"
        "  [(c)-[:TAGGED]->(g:Tag) | g.name] AS tags\n"
        "ORDER BY table_name, column_name, column_id",
        database_name=database_name,
    )
    found = []
    for row in rows:
        # MySQL's lower(trim(name)): spaces only are trimmed.
        if any((name or "").strip(" ").lower() == _PII for name in row.pop("tags")):
            continue
        found.append(row)
    return found


def fetch_attributes_to_describe(database_name: str) -> list[dict[str, Any]]:
    """Every ``semantic`` ColumnAttribute of *database_name* with no
    description yet, one row per column that has it, by table name, then
    ordinal position (none first), then attribute and column id.

    Rows carry ``attribute_id``, ``attribute_name``, ``term_name``,
    ``term_description``, ``table_id``, ``table_name``,
    ``table_description``, ``column_id``, ``column_name``,
    ``column_description``, ``data_type``, ``sample_values``, ``format`` and
    ``family_prefix``.
    """
    rows = cypher.read(
        "MATCH (a:ColumnAttribute {source: $semantic})\n"
        # A superset of the blank ones: Cypher's trim takes all whitespace.
        "WHERE a.description IS NULL OR trim(a.description) = ''\n"
        "WITH a MATCH (c:Column)-[:HAS_ATTRIBUTE]->(a)\n"
        f"{_COLUMN_IN_DATABASE}"
        "MATCH (a)-[:PROPERTY_OF]->(t:Term)\n"
        "RETURN a.id AS attribute_id, a.name AS attribute_name,\n"
        "  a.description AS description,\n"
        "  t.name AS term_name, t.description AS term_description,\n"
        "  x.id AS table_id, x.name AS table_name,\n"
        "  x.description AS table_description, c.id AS column_id,\n"
        "  c.name AS column_name, c.description AS column_description,\n"
        "  c.data_type AS data_type, c.sample_values AS sample_values,\n"
        "  c.format AS format, c.ordinal_position AS ordinal_position,\n"
        f"  {ATTRIBUTE_FAMILY_PREFIXES} AS family_prefixes\n"
        "ORDER BY table_name, "
        f"{cypher.nulls_first('ordinal_position')}, attribute_id, column_id",
        database_name=database_name,
        semantic=SEMANTIC_SOURCE,
    )
    found = []
    for row in rows:
        if not _blank(row.pop("description")):
            continue
        del row["ordinal_position"]
        prefixes = [p for p in row.pop("family_prefixes") if p is not None]
        row["family_prefix"] = min(prefixes, default=None)
        found.append(row)
    return found


def fetch_semantic_fk_ends(database_name: str) -> list[dict[str, Any]]:
    """Both ends of every SEMANTIC_FK whose source column is in
    *database_name*: one row per column that has the referenced attribute, by
    source table name, source column name, then the ids.

    Rows carry ``source_column_id``, ``source_table_name``,
    ``source_column_name``, ``target_attribute_id``, ``target_table_name``
    and ``target_column_name``.
    """
    rows = cypher.read(
        "MATCH (a:ColumnAttribute)\n"
        "WITH a MATCH (c:Column)-[:SEMANTIC_FK]->(a)\n"
        f"{_COLUMN_IN_DATABASE}"
        "MATCH (o:Column)-[:HAS_ATTRIBUTE]->(a)\n"
        "MATCH (y:Table {id: o.table_id})\n"
        "RETURN c.id AS source_column_id, x.name AS source_table_name,\n"
        "  c.name AS source_column_name, a.id AS target_attribute_id,\n"
        "  y.name AS target_table_name, o.name AS target_column_name,\n"
        "  o.id AS target_column_id\n"
        "ORDER BY source_table_name, source_column_name, source_column_id,\n"
        "  target_attribute_id, target_column_id",
        database_name=database_name,
    )
    for row in rows:
        del row["target_column_id"]
    return rows


def store_attribute_descriptions(descriptions: dict[str, str]) -> int:
    """Write descriptions, keyed by attribute id, onto attributes that still
    have none, and return how many were written.

    An attribute described in the meantime, by a person editing it while a
    compile runs, keeps its description; a missing id is skipped.
    """
    if not descriptions:
        return 0
    written = 0
    for batch in cypher.batches(list(descriptions)):
        rows = cypher.read_rows(
            "UNWIND $rows AS attr_id\n"
            "MATCH (a:ColumnAttribute {id: attr_id})\n"
            "RETURN attr_id, a.description AS description",
            batch,
        )
        blank = [
            {"id": row["attr_id"], "description": descriptions[row["attr_id"]]}
            for row in rows
            if _blank(row["description"])
        ]
        cypher.write_rows(
            "UNWIND $rows AS row\n"
            "MATCH (a:ColumnAttribute {id: row.id})\n"
            + cypher.changing("a", "SET a.description = row.description"),
            blank,
        )
        written += len(blank)
    return written


def _same_database(src_column_id: str, tgt_attr_id: str) -> bool:
    """Whether *src_column_id* and *tgt_attr_id* belong to the same database."""
    col_ctx = fetch_col_table_contexts([src_column_id])
    attr_ctx = fetch_attr_column_contexts([tgt_attr_id], database_name=None)
    col_db = col_ctx.get(src_column_id, {}).get("database_name")
    attr_db = attr_ctx.get(tgt_attr_id, {}).get("database_name")
    return bool(col_db) and col_db == attr_db


def merge_semantic_fk(src_column_id: str, tgt_attr_id: str) -> bool:
    """Point a column at the attribute it references, ``use_in_join_paths``
    true on a new link and kept on an existing one. Idempotent.

    Refuses, writing nothing and returning ``False``, when the two belong to
    different databases: this is the one place a ``SEMANTIC_FK`` is created,
    so the one place that keeps it inside a database.
    """
    if not _same_database(src_column_id, tgt_attr_id):
        logger.warning(
            "merge_semantic_fk: refusing cross-database edge %s -> %s",
            src_column_id,
            tgt_attr_id,
        )
        return False
    cypher.write(
        "MATCH (c:Column {id: $column_id})\n"
        "MATCH (a:ColumnAttribute {id: $attribute_id})\n"
        "MERGE (c)-[r:SEMANTIC_FK]->(a)\n"
        "ON CREATE SET r.use_in_join_paths = true, r += $prov",
        column_id=src_column_id,
        attribute_id=tgt_attr_id,
    )
    return True


def fetch_semantic_fk_join_groups(database_name: str) -> list[dict[str, Any]]:
    """Semantic FKs whose source column is in *database_name*, with the
    context needed to choose one join default: one row per column that has
    the referenced attribute. By source table id, attribute id, lowered
    source column name, source column id, then target column id."""
    return cypher.read(
        "MATCH (a:ColumnAttribute)\n"
        "WITH a MATCH (c:Column)-[r:SEMANTIC_FK]->(a)\n"
        f"{_COLUMN_IN_DATABASE}"
        "MATCH (o:Column)-[:HAS_ATTRIBUTE]->(a)\n"
        "MATCH (y:Table {id: o.table_id})\n"
        "MATCH (ys:Schema {id: y.schema_id})\n"
        "RETURN x.id AS source_table_id, x.name AS source_table_name,\n"
        "  x.description AS source_table_description,\n"
        "  s.name AS source_schema_name, c.id AS source_column_id,\n"
        "  c.name AS source_column_name,\n"
        "  c.description AS source_column_description,\n"
        "  a.id AS target_attribute_id, a.name AS target_attribute_name,\n"
        "  a.description AS target_attribute_description,\n"
        "  y.id AS target_table_id, y.name AS target_table_name,\n"
        "  y.description AS target_table_description,\n"
        "  ys.name AS target_schema_name, o.id AS target_column_id,\n"
        "  o.name AS target_column_name,\n"
        "  o.description AS target_column_description,\n"
        f"  {_USED} AS use_in_join_paths\n"
        "ORDER BY source_table_id, target_attribute_id,\n"
        "  toLower(source_column_name), source_column_id, target_column_id",
        database_name=database_name,
    )


def set_semantic_fk_join_default(
    source_table_id: str,
    target_attribute_id: str,
    selected_column_id: str,
) -> None:
    """Of the semantic FKs from the columns of *source_table_id* to
    *target_attribute_id*, let only *selected_column_id*'s be used in join
    paths. One transaction: raises ``ValueError``, changing nothing, when the
    selected column has no such FK."""
    with graph_transaction():
        updated = cypher.write(
            "MATCH (a:ColumnAttribute {id: $attribute_id})\n"
            "MATCH (c:Column)-[r:SEMANTIC_FK]->(a)\n"
            "WHERE c.table_id = $table_id\n"
            + cypher.changing(
                "r", "SET r.use_in_join_paths = (c.id = $selected_column_id)"
            )
            + "\nRETURN c.id AS column_id",
            attribute_id=target_attribute_id,
            table_id=source_table_id,
            selected_column_id=selected_column_id,
        )
        if selected_column_id not in {row["column_id"] for row in updated}:
            raise ValueError(
                "Selected semantic FK column does not belong to the requested group"
            )


def _column_path_dict(row: dict[str, Any]) -> dict[str, Any]:
    """The API's column-ref shape: path ids for navigation, names for display."""
    return {
        "id": row["id"],
        "column_name": row["column_name"],
        "table_id": row["table_id"],
        "table_name": row["table_name"],
        "schema_id": row["schema_id"],
        "db_id": row["db_id"],
    }


def fetch_column_attribute_columns_map(
    attr_ids: list[str],
) -> dict[str, dict[str, Any]]:
    """``attr_id -> {primary_column, referenced_columns}``.

    The primary column is the lowest-id column that *has* the attribute; the
    referenced columns point at it, by table name, column name, then id.
    Every requested id gets an entry, defaulted rather than omitted.
    """
    if not attr_ids:
        return {}
    ids = list(attr_ids)
    rows = cypher.read_rows(
        "UNWIND $rows AS attr_id\n"
        "MATCH (a:ColumnAttribute {id: attr_id})\n"
        "MATCH (c:Column)-[r:HAS_ATTRIBUTE|SEMANTIC_FK]->(a)\n"
        "MATCH (x:Table)-[:CONTAINS]->(c)\n"
        "MATCH (s:Schema)-[:CONTAINS]->(x)\n"
        "RETURN attr_id, type(r) AS link, c.id AS id, c.name AS column_name,\n"
        "  x.id AS table_id, x.name AS table_name, s.id AS schema_id,\n"
        "  s.database_id AS db_id",
        list(dict.fromkeys(ids)),
    )
    result: dict[str, dict[str, Any]] = {
        attr_id: {"primary_column": None, "referenced_columns": []} for attr_id in ids
    }
    owners = sorted(
        (row for row in rows if row["link"] == graph_schema.HAS_ATTRIBUTE),
        key=lambda row: row["id"],
    )
    for row in owners:
        entry = result[row["attr_id"]]
        if entry["primary_column"] is None:
            entry["primary_column"] = _column_path_dict(row)
    referrers = sorted(
        (row for row in rows if row["link"] == graph_schema.SEMANTIC_FK),
        key=lambda row: (row["table_name"], row["column_name"], row["id"]),
    )
    for row in referrers:
        result[row["attr_id"]]["referenced_columns"].append(_column_path_dict(row))
    return result


# ---------------------------------------------------------------------------
# Join path traversal
# ---------------------------------------------------------------------------


def _semantic_table_edges(database_id: str) -> list[dict[str, Any]]:
    """Every usable SEMANTIC_FK of the database as a table edge, each once:
    ``fk_table_id``, ``fk_column_id``, ``owner_table_id``,
    ``owner_column_id`` and ``owner_is_pk``, whether the owning column is in
    its table's declared primary key."""
    return cypher.read(
        "MATCH (a:ColumnAttribute)\n"
        "WITH a MATCH (c:Column)-[r:SEMANTIC_FK]->(a)\n"
        f"WHERE {_USED}\n"
        "MATCH (x:Table {id: c.table_id})\n"
        "MATCH (s:Schema {id: x.schema_id})\n"
        "WHERE s.database_id = $database_id\n"
        "MATCH (o:Column)-[:HAS_ATTRIBUTE]->(a)\n"
        "MATCH (y:Table {id: o.table_id})\n"
        "MATCH (ys:Schema {id: y.schema_id})\n"
        "WHERE ys.database_id = $database_id\n"
        "RETURN DISTINCT x.id AS fk_table_id, c.id AS fk_column_id,\n"
        "  y.id AS owner_table_id, o.id AS owner_column_id,\n"
        "  o.name IN coalesce(y.pk, []) AS owner_is_pk",
        database_id=database_id,
    )


def _find_table_join_hops(
    anchor_table_id: str,
    dest_table_id: str,
    database_id: str,
) -> list[tuple[str, str]]:
    """Table-to-table joins from the anchor table to the destination, as
    ``(source column id, target column id)`` hops; ``[]`` for none.

    A semantic FK is an edge from its column's table to the table of the
    column that has the attribute, both ways when that column is its table's
    declared primary key, one way otherwise: two FK columns that merely
    reference one non-identity attribute do not join each other.
    """
    adjacency: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
    for row in _semantic_table_edges(database_id):
        fk_table_id = row["fk_table_id"]
        owner_table_id = row["owner_table_id"]
        if fk_table_id == owner_table_id:
            continue
        adjacency[fk_table_id].append(
            (owner_table_id, row["fk_column_id"], row["owner_column_id"])
        )
        if row["owner_is_pk"]:
            adjacency[owner_table_id].append(
                (fk_table_id, row["owner_column_id"], row["fk_column_id"])
            )
    for edges in adjacency.values():
        edges.sort()

    max_hops = (MAX_PATH_DEPTH + 2) // 4
    parents: dict[str, tuple[str, str, str] | None] = {anchor_table_id: None}
    frontier: deque[tuple[str, int]] = deque([(anchor_table_id, 0)])
    while frontier:
        table_id, depth = frontier.popleft()
        if depth >= max_hops:
            continue
        for next_table_id, source_col_id, target_col_id in adjacency.get(table_id, []):
            if next_table_id in parents:
                continue
            parents[next_table_id] = (table_id, source_col_id, target_col_id)
            if next_table_id == dest_table_id:
                hops: list[tuple[str, str]] = []
                current = dest_table_id
                while parents[current] is not None:
                    previous, source_col_id, target_col_id = parents[current]
                    hops.append((source_col_id, target_col_id))
                    current = previous
                hops.reverse()
                return hops
            frontier.append((next_table_id, depth + 1))
    return []


def _table_database_id(table_id: str) -> str | None:
    """The database a table belongs to."""
    rows = cypher.read(
        "MATCH (x:Table {id: $table_id})\n"
        "MATCH (s:Schema)-[:CONTAINS]->(x)\n"
        "RETURN s.database_id AS database_id",
        table_id=table_id,
    )
    return rows[0]["database_id"] if rows else None


def _names(label: str, node_ids: list[str]) -> dict[str, str]:
    if not node_ids:
        return {}
    return {
        row["id"]: row["name"]
        for row in cypher.read_rows(
            f"UNWIND $rows AS id\nMATCH (n:{label} {{id: id}})\n"
            "RETURN n.id AS id, n.name AS name",
            list(dict.fromkeys(node_ids)),
        )
    }


def _hop(
    source_id: str,
    target_id: str,
    names: dict[str, str],
    contexts: dict[str, dict[str, str]],
    *,
    databases: bool,
) -> dict[str, str]:
    source = contexts.get(source_id, {})
    target = contexts.get(target_id, {})
    hop = {
        "source_database": source.get("database_name", ""),
        "source_schema": source.get("schema_name", ""),
        "source_table": source.get("table_name", ""),
        "source_column": names.get(source_id, ""),
        "target_database": target.get("database_name", ""),
        "target_schema": target.get("schema_name", ""),
        "target_table": target.get("table_name", ""),
        "target_column": names.get(target_id, ""),
    }
    if not databases:
        del hop["source_database"], hop["target_database"]
    return hop


def find_connected_junction_tables(
    table_ids: list[str],
) -> tuple[list[dict], list[list[dict]]]:
    """Junction tables with a one-hop foreign key into any of *table_ids*.

    A declared ``FOREIGN_KEY`` from a junction column to a column of the
    table counts, and so does a usable ``SEMANTIC_FK`` from a junction column
    to an attribute a column of the table has, within one database. Returns
    ``(junctions, paths)``: ``{id, name}`` per junction table, and a
    one-hop path per link, by junction name and id, then column ids. Both
    empty when the read fails.
    """
    kept_ids = list(dict.fromkeys(table_id for table_id in table_ids if table_id))
    if not kept_ids:
        return [], []

    junction = (
        "MATCH (j:Table)-[:CONTAINS]->(jc)\n"
        "WHERE j.is_junction_table = true AND j <> x\n"
        "MATCH (js:Schema)-[:CONTAINS]->(j)\n"
        "MATCH (xs:Schema)-[:CONTAINS]->(x)\n"
        "WHERE js.database_id = xs.database_id\n"
        "RETURN DISTINCT j.id AS junction_table_id, j.name AS junction_table_name,\n"
        "  jc.id AS source_column_id, tc.id AS target_column_id"
    )
    anchor = (
        "UNWIND $rows AS table_id\n"
        "MATCH (x:Table {id: table_id})\n"
        "MATCH (x)-[:CONTAINS]->(tc:Column)\n"
    )
    try:
        found = {
            tuple(row.values()): row
            for row in [
                *cypher.read_rows(
                    f"{anchor}MATCH (jc:Column)-[:FOREIGN_KEY]->(tc)\n{junction}",
                    kept_ids,
                ),
                *cypher.read_rows(
                    f"{anchor}MATCH (tc)-[:HAS_ATTRIBUTE]->(a:ColumnAttribute)\n"
                    f"MATCH (jc:Column)-[r:SEMANTIC_FK]->(a)\nWHERE {_USED}\n"
                    f"{junction}",
                    kept_ids,
                ),
            ]
        }
    except Exception:
        logger.warning(
            "find_connected_junction_tables: query failed for %d table(s)",
            len(kept_ids),
            exc_info=True,
        )
        return [], []

    rows = sorted(
        found.values(),
        key=lambda row: (
            row["junction_table_name"] or "",
            row["junction_table_id"] or "",
            row["source_column_id"] or "",
            row["target_column_id"] or "",
        ),
    )
    column_ids = list(
        dict.fromkeys(
            column_id
            for row in rows
            for column_id in (row["source_column_id"], row["target_column_id"])
        )
    )
    names = _names("Column", column_ids)
    contexts = fetch_col_table_contexts(column_ids)
    junctions: dict[str, dict] = {}
    paths: list[list[dict]] = []
    for row in rows:
        junction_id = row["junction_table_id"]
        source_id = row["source_column_id"]
        target_id = row["target_column_id"]
        if not junction_id or source_id not in contexts or target_id not in contexts:
            continue
        junctions.setdefault(
            junction_id,
            {"id": junction_id, "name": row["junction_table_name"] or ""},
        )
        paths.append([_hop(source_id, target_id, names, contexts, databases=True)])
    return list(junctions.values()), paths


def find_join_path(anchor_col_id: str, dest_col_id: str) -> list[dict]:
    """The shortest semantic join route between the columns' tables, as hops
    naming the columns each crossing joins on.

    ``[]`` when both columns are in one table, no route exists, either is
    missing, the read fails, or they are in different databases.
    """
    if anchor_col_id == dest_col_id:
        return []

    endpoint_contexts = fetch_col_table_contexts([anchor_col_id, dest_col_id])
    anchor_context = endpoint_contexts.get(anchor_col_id)
    dest_context = endpoint_contexts.get(dest_col_id)
    if not anchor_context or not dest_context:
        return []
    if anchor_context["table_id"] == dest_context["table_id"]:
        return []
    if anchor_context["database_id"] != dest_context["database_id"]:
        logger.warning(
            "find_join_path: rejected cross-database path %s -> %s",
            anchor_col_id,
            dest_col_id,
        )
        return []

    try:
        hop_pairs = _find_table_join_hops(
            anchor_context["table_id"],
            dest_context["table_id"],
            anchor_context["database_id"],
        )
    except Exception:
        logger.warning(
            "find_join_path: query failed for %s -> %s",
            anchor_col_id,
            dest_col_id,
            exc_info=True,
        )
        return []

    if not hop_pairs:
        return []

    col_ids = list(dict.fromkeys(col_id for pair in hop_pairs for col_id in pair))
    names = _names("Column", col_ids)
    contexts = fetch_col_table_contexts(col_ids)
    return [
        _hop(source_id, target_id, names, contexts, databases=True)
        for source_id, target_id in hop_pairs
    ]


def find_shared_hub_bridge(col_a_id: str, col_b_id: str) -> dict:
    """``{hub_table, hub_column}`` of a primary-key hub both columns reach by
    a usable ``SEMANTIC_FK`` to the same attribute, or ``{}``.

    The shared attribute has to be had by a column in its table's declared
    primary key: two FK columns that merely reference the same non-identity
    attribute are not bridged. Of several hubs, the first by table name,
    column name and ids. ``{}`` also for one column twice and when the read
    fails.
    """
    if col_a_id == col_b_id:
        return {}
    try:
        rows = cypher.read(
            "MATCH (ca:Column {id: $col_a})\n"
            "MATCH (cb:Column {id: $col_b})\n"
            "MATCH (ca)-[r:SEMANTIC_FK]->(a:ColumnAttribute)\n"
            f"WHERE {_USED}\n"
            "MATCH (cb)-[rb:SEMANTIC_FK]->(a)\n"
            "WHERE coalesce(rb.use_in_join_paths, true) = true\n"
            "MATCH (o:Column)-[:HAS_ATTRIBUTE]->(a)\n"
            "MATCH (y:Table {id: o.table_id})\n"
            "WHERE o.name IN coalesce(y.pk, [])\n"
            "RETURN y.name AS hub_table, o.name AS hub_column\n"
            "ORDER BY hub_table, hub_column, y.id, o.id LIMIT 1",
            col_a=col_a_id,
            col_b=col_b_id,
        )
    except Exception:
        logger.warning(
            "find_shared_hub_bridge: query failed for %s / %s",
            col_a_id,
            col_b_id,
            exc_info=True,
        )
        return {}
    if not rows:
        return {}
    return {
        "hub_table": rows[0]["hub_table"] or "",
        "hub_column": rows[0]["hub_column"] or "",
    }


def find_anchor_hub_siblings(
    anchor_table_id: str, max_siblings: int | None = 6
) -> tuple[list[dict], int]:
    """Tables that share a primary-key hub table with *anchor_table_id*.

    From the anchor's own usable ``SEMANTIC_FK``s to an attribute had by a
    column in its table's declared primary key (the hub), to the other tables
    whose columns reference the same attribute (the siblings). A discovery
    signal, not a join path.

    Returns ``(results, truncated_count)``: per hub, by name then id, a hub
    entry and then its siblings, by name then id, at most *max_siblings* of
    them (``None`` for all). Each result is ``{source_table, target_table,
    id, hub_table, is_hub}``; ``truncated_count`` counts the siblings the cap
    dropped. ``([], 0)`` when the read fails.
    """
    try:
        rows = cypher.read(
            "MATCH (x:Table {id: $anchor_table_id})\n"
            "MATCH (x)-[:CONTAINS]->(c:Column)\n"
            "MATCH (c)-[r:SEMANTIC_FK]->(a:ColumnAttribute)\n"
            f"WHERE {_USED}\n"
            "MATCH (o:Column)-[:HAS_ATTRIBUTE]->(a)\n"
            "MATCH (h:Table {id: o.table_id})\n"
            "WHERE o.name IN coalesce(h.pk, [])\n"
            "MATCH (sc:Column)-[sr:SEMANTIC_FK]->(a)\n"
            "WHERE coalesce(sr.use_in_join_paths, true) = true\n"
            "MATCH (y:Table {id: sc.table_id})\n"
            "WHERE y.id <> x.id\n"
            "RETURN DISTINCT y.id AS sibling_id, y.name AS sibling_table,\n"
            "  h.id AS hub_id, h.name AS hub_table, x.name AS anchor_table",
            anchor_table_id=anchor_table_id,
        )
    except Exception:
        logger.warning(
            "find_anchor_hub_siblings: query failed for table %s",
            anchor_table_id,
            exc_info=True,
        )
        return [], 0

    anchor_name = ""
    hubs: dict[str, str] = {}
    siblings_by_hub: dict[str, dict[str, str]] = {}
    for row in rows:
        anchor_name = row["anchor_table"] or anchor_name
        hubs[row["hub_id"]] = row["hub_table"] or ""
        siblings_by_hub.setdefault(row["hub_id"], {})[row["sibling_id"]] = (
            row["sibling_table"] or ""
        )

    results: list[dict] = []
    truncated = 0
    for hub_id, hub_name in sorted(hubs.items(), key=lambda item: (item[1], item[0])):
        results.append(
            {
                "source_table": anchor_name,
                "target_table": hub_name,
                "id": hub_id,
                "hub_table": hub_name,
                "is_hub": True,
            }
        )
        sibs = sorted(
            siblings_by_hub.get(hub_id, {}).items(), key=lambda item: (item[1], item[0])
        )
        if max_siblings is not None and len(sibs) > max_siblings:
            truncated += len(sibs) - max_siblings
            sibs = sibs[:max_siblings]
        for sib_id, sib_name in sibs:
            results.append(
                {
                    "source_table": anchor_name,
                    "target_table": sib_name,
                    "id": sib_id,
                    "hub_table": hub_name,
                    "is_hub": False,
                }
            )
    return results, truncated


def find_table_bridge(
    table_a_id: str,
    table_b_id: str,
    allowed_table_ids: set[str] | None = None,
) -> tuple[list[dict], list[dict]]:
    """Bridge tables, and the join hops through them, that connect two
    tables: ``(bridge_tables, hops)``.

    Tried from each table in turn, since entering a table from its owner side
    needs that table's primary key. ``bridge_tables`` are the ``{id, name}``
    of the tables strictly between the two on the shortest path; ``hops``
    name the columns each crossing joins on. With *allowed_table_ids*, a path
    through a table outside it is discarded: this restores a bridge the
    relevance filter had, never discovers a new one. Both empty when the
    tables are in different databases or nothing connects them.
    """
    for src, dst in ((table_a_id, table_b_id), (table_b_id, table_a_id)):
        database_id = _table_database_id(src)
        if not database_id:
            continue
        try:
            hop_pairs = _find_table_join_hops(src, dst, database_id)
        except Exception:
            logger.warning(
                "find_table_bridge: query failed for %s -> %s",
                src,
                dst,
                exc_info=True,
            )
            continue
        if not hop_pairs:
            continue

        col_ids = list(dict.fromkeys(cid for pair in hop_pairs for cid in pair))
        names = _names("Column", col_ids)
        col_ctx = fetch_col_table_contexts(col_ids)

        bridge_ids = list(
            dict.fromkeys(
                col_ctx.get(target_id, {}).get("table_id")
                for _, target_id in hop_pairs[:-1]
            )
        )
        bridge_ids = [tid for tid in bridge_ids if tid]
        if not bridge_ids:
            continue
        if allowed_table_ids is not None and not set(bridge_ids).issubset(
            allowed_table_ids
        ):
            logger.info(
                "find_table_bridge: discarding path %s -> %s; bridge table(s) "
                "were never a candidate, not just restoring a dropped one",
                src,
                dst,
            )
            continue

        hops = [
            _hop(source_id, target_id, names, col_ctx, databases=False)
            for source_id, target_id in hop_pairs
        ]
        table_names = _names("Table", bridge_ids)
        bridge_tables = [
            {"id": tid, "name": table_names.get(tid, "")} for tid in bridge_ids
        ]
        return bridge_tables, hops
    return [], []


def find_kept_table_bridges(
    table_ids: list[str],
    allowed_table_ids: set[str] | None = None,
    max_bridge_tables: int = 5,
) -> tuple[list[dict], list[list[dict]], int]:
    """Bridge tables, and their join hops, that connect pairs of already-kept
    tables: ``(bridge_tables, bridge_paths, skipped_pairs)``.

    Every pair is checked, in :func:`itertools.combinations` order, until
    *max_bridge_tables* distinct bridges were found; ``skipped_pairs`` counts
    the pairs left unchecked. A table already in *table_ids* is not counted
    as a bridge, but its pair's hops are still returned.
    *allowed_table_ids* is passed to :func:`find_table_bridge`.
    """
    if len(table_ids) < 2:
        return [], [], 0

    already_kept = set(table_ids)
    pairs = list(itertools.combinations(table_ids, 2))
    found: dict[str, dict] = {}
    bridge_paths: list[list[dict]] = []
    checked = 0
    for a_id, b_id in pairs:
        if len(found) >= max_bridge_tables:
            break
        checked += 1
        bridge_tables, hops = find_table_bridge(a_id, b_id, allowed_table_ids)
        for t in bridge_tables:
            if t["id"] in already_kept:
                continue
            found.setdefault(t["id"], t)
        if bridge_tables and hops:
            bridge_paths.append(hops)

    skipped = len(pairs) - checked
    if skipped:
        logger.info(
            "find_kept_table_bridges: cap of %d bridge table(s) hit; "
            "skipped %d/%d remaining pair(s)",
            max_bridge_tables,
            skipped,
            len(pairs),
        )
    return list(found.values()), bridge_paths, skipped
