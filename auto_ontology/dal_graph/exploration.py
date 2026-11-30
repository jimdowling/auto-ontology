# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The data- and semantic-layer Exploration graphs on the relate store.

Exploration owns no label: it reads the catalog's, the terms', the analyses'
and the zones'. The semantic graph is almost entirely calls into
:mod:`~auto_ontology.dal_graph.terms` and
:mod:`~auto_ontology.dal_graph.sql_attributes`.

**One invariant runs through all of it:** a table's ``relationship_count`` in
the graph payload equals the ``total`` its related-nodes page reports. The
graph counts edges (:func:`fetch_data_exploration_edges`), the page counts
neighbours (:func:`_neighbours`), so "related" means the same in both: a
statement with text that reads both tables, or a foreign key in either
direction between columns of two different tables. "With text" is what
MySQL's ``TRIM``, which strips spaces only, left non-empty.

The counts are computed **before** truncation: ``limit`` can leave a neighbour
out of the payload, and a node whose degree shrank because its neighbour was
not drawn would contradict the page behind it.

A read whose SQL took one row of several with ``LIMIT 1`` and no order takes
one by a stated rule here: the lowest id, or for a column's attribute the one
it has (``HAS_ATTRIBUTE``) before one it references (``SEMANTIC_FK``).
"""

from __future__ import annotations

import logging
from collections import Counter
from collections.abc import Iterable
from typing import Any

from auto_ontology.catalog.constants import Edges, Labels
from auto_ontology.dal_graph.datasources import _TERM_DESCRIPTIONS, _table_description
from auto_ontology.dal_graph.sql_attributes import fetch_sql_attribute_counts
from auto_ontology.dal_graph.terms import (
    build_term_table_maps,
    fetch_all_terms,
    fetch_column_attribute_counts,
    fetch_related_term_ids,
    fetch_related_terms_counts,
    fetch_term_table_pairs,
    fetch_terms_by_ids,
    find_term_link_path,
    term_is_in_scope,
)
from auto_ontology.dal_graph.users import resolve_accessible_catalog_ids

# Re-exported, not reimplemented: one zone-resolution rule for every screen.
from auto_ontology.dal_graph.zones import fetch_table_zones_map
from auto_ontology.semantic.constants import (
    LABEL_COLUMN_ATTRIBUTE,
    LABEL_TERM,
    REL_HAS_ATTRIBUTE,
    SEMANTIC_SOURCE,
)
from auto_ontology.store import cypher
from auto_ontology.utils.sample_values import stringify_sample_values

logger = logging.getLogger(__name__)

#: Hard ceiling on nodes returned by an unfiltered Exploration graph, whatever
#: a caller asks for. A *database_id* filter skips this cap and returns every
#: table (or every term linked to a table) in that database.
MAX_EXPLORATION_GRAPH_NODES = 500

#: Cap on the referencing columns one Column expansion returns: a lookup-style
#: column can be referenced by very many, and the field is capped, not paged.
_MAX_REFERENCING_COLUMNS = 50

#: Schema and database of a bound table ``x``.
_TABLE_PARENTS = (
    "MATCH (s:Schema)-[:CONTAINS]->(x)\nMATCH (d:Database)-[:CONTAINS]->(s)\n"
)
#: Table, schema and database of a bound column ``c``.
_COLUMN_PARENTS = f"MATCH (x:Table)-[:CONTAINS]->(c)\n{_TABLE_PARENTS}"

#: A column ``c``, with the catalog path a client needs to expand it further.
_COLUMN_REF = (
    "c.id AS id, c.name AS name, c.description AS description,\n"
    "  c.data_type AS data_type, x.id AS table_id, x.name AS table_name,\n"
    "  d.id AS database_id, d.name AS database_name,\n"
    "  s.id AS schema_id, s.name AS schema_name"
)
#: A table ``x``, in the shape the graph's own table nodes use.
_TABLE_REF = (
    "x.id AS id, x.name AS name, x.table_type AS table_type,\n"
    "  d.id AS database_id, d.name AS database_name,\n"
    "  s.id AS schema_id, s.name AS schema_name"
)


def _non_empty(text: str | None) -> bool:
    """A statement with text makes a data-layer edge."""
    return bool((text or "").strip(" "))


#: :func:`_non_empty` of a bound statement ``q``, in Cypher, whose ``trim``
#: strips every kind of whitespace.
_HAS_TEXT = "replace(coalesce(q.sql_full_query, ''), ' ', '') <> ''"


def _visible(resolved: dict[str, set[str]] | None) -> set[str] | None:
    return None if resolved is None else set(resolved["table_ids"])


def _relationship_types(raw: Iterable[str | None]) -> list[str]:
    return sorted({value for value in raw if value})


def _in_scope(tables: Iterable[str], visible: set[str] | None) -> bool:
    """A statement is visible only when **every** table it reads is: one half
    of whose tables are out of zone would leak the other half's names through
    its own text. The same all-or-nothing rule as the SqlAttribute reads."""
    return visible is None or set(tables) <= visible


# ---------------------------------------------------------------------------
# What "related" means, in one place
# ---------------------------------------------------------------------------


def _neighbours(table_ids: list[str], visible: set[str] | None) -> dict[str, set[str]]:
    """``{table id: ids of the tables related to it}`` for *table_ids*, every
    one of which the caller has checked is visible; a table with none is
    absent.

    **The page's definition of a data-layer relationship**, which
    :func:`fetch_data_exploration_edges` states again for the whole graph.
    """
    if not table_ids:
        return {}
    found: dict[str, set[str]] = {}
    for row in cypher.read_rows(
        "UNWIND $rows AS id\n"
        "MATCH (t:Table) WHERE t.id = id\n"
        "MATCH (q:Sql)-[:SQL]->(t)\n"
        f"WHERE {_HAS_TEXT}\n"
        "MATCH (q)-[:SQL]->(o:Table)\n"
        "WHERE o.id <> id\n"
        "RETURN DISTINCT id, o.id AS other",
        table_ids,
    ):
        found.setdefault(row["id"], set()).add(row["other"])
    # A foreign key is stored one way round, and relatedness is not.
    for row in cypher.read_rows(
        "UNWIND $rows AS id\n"
        "MATCH (t:Table) WHERE t.id = id\n"
        "MATCH (t)-[:CONTAINS]->(c:Column)\n"
        "MATCH (c)-[:FOREIGN_KEY]-(o:Column)\n"
        "WHERE o.table_id <> id\n"
        "RETURN DISTINCT id, o.table_id AS other",
        table_ids,
    ):
        found.setdefault(row["id"], set()).add(row["other"])
    if visible is not None:
        found = {
            table_id: others & visible
            for table_id, others in found.items()
            if others & visible
        }
    return found


# ---------------------------------------------------------------------------
# Data layer
# ---------------------------------------------------------------------------


def fetch_data_exploration_edges(
    zone_ids: list[str] | None = None,
    data_ids_by_zone: dict[str, set[str]] | None = None,
) -> list[dict[str, Any]]:
    """Table pairs connected by a shared statement or a foreign key.

    A statement becomes an edge when it has text and reads at least two
    visible tables; the edge carries the text of each such statement, in text
    order. A foreign key between columns of two different tables also makes
    an edge, flagged ``via_foreign_key``, and every edge carries a
    ``foreign_keys`` list naming the column pairs that join it. A pair
    connected both ways is one merged edge.

    Edge keys are normalised to ``(min id, max id)``, and a foreign key that
    arrives reversed relative to that order has its column pair swapped with
    it, so ``foreign_keys[].source_column`` always names a column on
    ``edge["source"]``. Ordered by ``(source, target)``. With *zone_ids*,
    both ends must be visible; an empty zone list gives no edge.
    """
    resolved = resolve_accessible_catalog_ids(zone_ids, data_ids_by_zone)
    visible = _visible(resolved)
    if visible is not None and not visible:
        return []

    def shown(table_id: str) -> bool:
        return visible is None or table_id in visible

    queries: dict[tuple[str, str], set[str]] = {}
    for row in cypher.read(
        "MATCH (q:Sql)\n"
        "MATCH (q)-[:SQL]->(x:Table)\n"
        "WITH q, collect(DISTINCT x.id) AS tables\n"
        "WHERE size(tables) > 1\n"
        "RETURN q.sql_full_query AS sql, tables"
    ):
        if not _non_empty(row["sql"]):
            continue
        tables = sorted(table_id for table_id in row["tables"] if shown(table_id))
        for position, source in enumerate(tables):
            for target in tables[position + 1 :]:
                queries.setdefault((source, target), set()).add(row["sql"])

    edges: dict[tuple[str, str], dict[str, Any]] = {
        key: {
            "source": key[0],
            "target": key[1],
            "queries": sorted(texts),
            "via_foreign_key": False,
            "foreign_keys": [],
            "relationship_types": [Edges.SQL],
        }
        for key, texts in queries.items()
    }

    keys = cypher.read(
        "MATCH (a:Column)-[:FOREIGN_KEY]->(b:Column)\n"
        "WHERE a.table_id <> b.table_id\n"
        "RETURN DISTINCT a.table_id AS source, b.table_id AS target,\n"
        "  a.name AS source_column, b.name AS target_column,\n"
        "  a.sample_values AS source_sample_values,\n"
        "  b.sample_values AS target_sample_values"
    )
    keys.sort(
        key=lambda row: tuple(
            str(row[name])
            for name in (
                "source",
                "target",
                "source_column",
                "target_column",
                "source_sample_values",
                "target_sample_values",
            )
        )
    )
    for row in keys:
        a, b = row["source"], row["target"]
        if not (shown(a) and shown(b)):
            continue
        flipped = a > b
        key = (b, a) if flipped else (a, b)
        detail = {
            "source_column": row["target_column" if flipped else "source_column"],
            "target_column": row["source_column" if flipped else "target_column"],
            "source_sample_values": stringify_sample_values(
                row["target_sample_values" if flipped else "source_sample_values"]
            ),
            "target_sample_values": stringify_sample_values(
                row["source_sample_values" if flipped else "target_sample_values"]
            ),
        }
        edge = edges.get(key)
        if edge is None:
            edge = {
                "source": key[0],
                "target": key[1],
                "queries": [],
                "via_foreign_key": True,
                "foreign_keys": [],
                "relationship_types": [Edges.FOREIGN_KEY],
            }
            edges[key] = edge
        else:
            edge["via_foreign_key"] = True
            if Edges.FOREIGN_KEY not in edge["relationship_types"]:
                edge["relationship_types"].append(Edges.FOREIGN_KEY)
        if detail not in edge["foreign_keys"]:
            edge["foreign_keys"].append(detail)

    return sorted(edges.values(), key=lambda edge: (edge["source"], edge["target"]))


def fetch_table_exploration_details(
    table_id: str,
    zone_ids: list[str] | None = None,
    *,
    skip: int = 0,
    limit: int | None = None,
) -> dict[str, Any]:
    """The statements reading a table, by id, and one page of its Terms, by
    name then id, with ``terms_total``.

    A Term is one :func:`~auto_ontology.dal_graph.terms.fetch_term_table_pairs`
    links to the table: ``semantic``, reached by ``REPRESENTS`` or through a
    ``semantic`` attribute a column has or references. Each carries
    ``relationship_types``, the link types that reach it. The table's own
    ColumnAttributes are left out: they are two hops away.

    **The statement filter here is looser than the edge set's**, inherited:
    only a statement with no text at all is dropped, so a whitespace-only one
    is listed here and makes no edge. An empty page when the table is outside
    *zone_ids*.
    """
    resolved = resolve_accessible_catalog_ids(zone_ids)
    if resolved is not None and table_id not in resolved["table_ids"]:
        return {"queries": [], "terms": [], "terms_total": 0}

    queries = cypher.read(
        "MATCH (t:Table {id: $id})\n"
        "MATCH (q:Sql)-[:SQL]->(t)\n"
        "RETURN DISTINCT q.id AS id, q.sql_full_query AS sql\n"
        "ORDER BY id",
        id=table_id,
    )

    paths: dict[str, set[str]] = {}
    for row in fetch_term_table_pairs(table_ids=[table_id]):
        paths.setdefault(row["term_id"], set()).add(row["path"])
    terms: list[dict[str, Any]] = []
    if paths:
        order, paging = cypher.page(["t.name"], "t.id", skip=skip, limit=limit)
        terms = cypher.read(
            "UNWIND $ids AS id\n"
            "MATCH (t:Term) WHERE t.id = id\n"
            "RETURN t.id AS id, t.name AS name, t.description AS description\n"
            f"{order}",
            ids=sorted(paths),
            **paging,
        )

    return {
        "queries": [
            {"id": row["id"] or "", "sql": row["sql"] or ""}
            for row in queries
            if row["sql"]
        ],
        "terms": [
            {**row, "relationship_types": _relationship_types(paths[row["id"]])}
            for row in terms
        ],
        "terms_total": len(paths),
    }


def fetch_term_exploration_details(
    term_id: str,
    zone_ids: list[str] | None = None,
    *,
    skip: int = 0,
    limit: int | None = None,
) -> dict[str, Any]:
    """One page of the Tables linked to a visible Term, by name then id, with
    ``tables_total``.

    The reverse of :func:`fetch_table_exploration_details`'s Term list, down
    to the ``relationship_types`` each row carries. Empty when the Term is
    outside *zone_ids*; otherwise only the tables the zones reach.
    """
    resolved = resolve_accessible_catalog_ids(zone_ids)
    if not term_is_in_scope(term_id, zone_ids, resolved):
        return {"tables": [], "tables_total": 0}

    paths: dict[str, set[str]] = {}
    for row in fetch_term_table_pairs(zone_ids, resolved, term_ids=[term_id]):
        paths.setdefault(row["table_id"], set()).add(row["path"])
    if not paths:
        return {"tables": [], "tables_total": 0}

    order, paging = cypher.page(["x.name"], "x.id", skip=skip, limit=limit)
    tables = cypher.read(
        "UNWIND $ids AS id\n"
        "MATCH (x:Table) WHERE x.id = id\n"
        f"{_TABLE_PARENTS}RETURN {_TABLE_REF}\n{order}",
        ids=sorted(paths),
        **paging,
    )
    return {
        "tables": [
            {**row, "relationship_types": _relationship_types(paths[row["id"]])}
            for row in tables
        ],
        "tables_total": len(paths),
    }


def _column_refs(statement: str, visible: set[str] | None, **parameters: Any) -> list:
    """The rows of *statement*, which returns :data:`_COLUMN_REF` ordered,
    whose table is visible."""
    return [
        row
        for row in cypher.read(statement, **parameters)
        if row["id"] and (visible is None or row["table_id"] in visible)
    ]


def fetch_column_exploration_details(
    column_id: str,
    zone_ids: list[str] | None = None,
) -> dict[str, Any]:
    """Everything one hop off a visible Column.

    ``column_attribute``
        The ``semantic`` attribute the column has (``HAS_ATTRIBUTE``) or
        references (``SEMANTIC_FK``), ``relationship_type`` naming which; of
        several, one it has before one it references, then the lowest id.
        ``None`` for most columns.
    ``foreign_key_column``
        The visible column its own foreign key points at, with that column's
        catalog path; of several, the first by table name, name and id.
    ``referencing_columns``
        Every visible column whose foreign key points at this one, by table
        name, name and id, at most :data:`_MAX_REFERENCING_COLUMNS`.
    ``sql_queries``
        Every visible statement that read this column, by id. A statement is
        visible when every table it reads is.

    All four are empty when the column does not exist or its table is
    outside *zone_ids*.
    """
    resolved = resolve_accessible_catalog_ids(zone_ids)
    visible = _visible(resolved)
    empty: dict[str, Any] = {
        "column_attribute": None,
        "foreign_key_column": None,
        "referencing_columns": [],
        "sql_queries": [],
    }
    owner = cypher.read(
        "MATCH (c:Column {id: $id}) RETURN c.table_id AS table_id", id=column_id
    )
    if not owner or (visible is not None and owner[0]["table_id"] not in visible):
        return empty

    attributes = cypher.read(
        "MATCH (c:Column {id: $id})\n"
        "MATCH (c)-[r:HAS_ATTRIBUTE|SEMANTIC_FK]->(a:ColumnAttribute)\n"
        "WHERE a.source = $semantic\n"
        "RETURN a.id AS id, a.name AS name, a.description AS description,\n"
        "  type(r) AS relationship_type",
        id=column_id,
        semantic=SEMANTIC_SOURCE,
    )
    targets = _column_refs(
        "MATCH (o:Column {id: $id})\n"
        "MATCH (o)-[:FOREIGN_KEY]->(c:Column)\n"
        f"{_COLUMN_PARENTS}RETURN DISTINCT {_COLUMN_REF}\n"
        "ORDER BY table_name, name, id",
        visible,
        id=column_id,
    )
    referencing = _column_refs(
        "MATCH (o:Column {id: $id})\n"
        "MATCH (c:Column)-[:FOREIGN_KEY]->(o)\n"
        f"{_COLUMN_PARENTS}RETURN DISTINCT {_COLUMN_REF}\n"
        "ORDER BY table_name, name, id",
        visible,
        id=column_id,
    )
    statements = cypher.read(
        "MATCH (c:Column {id: $id})\n"
        "MATCH (q:Sql)-[:SQL]->(c)\n"
        "RETURN DISTINCT q.id AS id, q.sql_full_query AS sql,\n"
        "  [(q)-[:SQL]->(x:Table) | x.id] AS tables\n"
        "ORDER BY id",
        id=column_id,
    )
    return {
        "column_attribute": (
            min(
                attributes,
                key=lambda row: (
                    row["relationship_type"] != REL_HAS_ATTRIBUTE,
                    row["id"],
                ),
            )
            if attributes
            else None
        ),
        "foreign_key_column": targets[0] if targets else None,
        "referencing_columns": referencing[:_MAX_REFERENCING_COLUMNS],
        "sql_queries": [
            {"id": row["id"], "sql": row["sql"]}
            for row in statements
            if row["id"] and row["sql"] and _in_scope(row["tables"], visible)
        ],
    }


def fetch_column_attribute_exploration_details(
    attr_id: str,
    zone_ids: list[str] | None = None,
    *,
    skip: int = 0,
    limit: int | None = None,
) -> dict[str, Any]:
    """The Term owning a ColumnAttribute, and one page of every visible Column
    carrying it, by table name, name and id, with ``columns_total``.

    A column carries the attribute by ``HAS_ATTRIBUTE`` or ``SEMANTIC_FK``;
    ``relationship_types`` names which. ``term`` is ``None`` when the
    attribute has no owning Term, or that Term falls outside *zone_ids*.
    """
    resolved = resolve_accessible_catalog_ids(zone_ids)
    visible = _visible(resolved)
    owners = cypher.read(
        "MATCH (a:ColumnAttribute {id: $id})\n"
        "MATCH (a)-[:PROPERTY_OF]->(t:Term)\n"
        "RETURN t.id AS id, t.name AS name, t.description AS description\n"
        "ORDER BY id LIMIT 1",
        id=attr_id,
    )
    term = (
        owners[0]
        if owners and term_is_in_scope(owners[0]["id"], zone_ids, resolved)
        else None
    )

    paths: dict[str, list[str]] = {}
    for row in cypher.read(
        "MATCH (a:ColumnAttribute {id: $id})\n"
        "MATCH (c:Column)-[r:HAS_ATTRIBUTE|SEMANTIC_FK]->(a)\n"
        "RETURN c.id AS id, c.table_id AS table_id,\n"
        "  collect(DISTINCT type(r)) AS rel_types",
        id=attr_id,
    ):
        if visible is None or row["table_id"] in visible:
            paths[row["id"]] = row["rel_types"]
    if not paths:
        return {"term": term, "columns": [], "columns_total": 0}

    order, paging = cypher.page(["table_name", "name"], "id", skip=skip, limit=limit)
    columns = cypher.read(
        "UNWIND $ids AS column_id\n"
        "MATCH (c:Column) WHERE c.id = column_id\n"
        f"{_COLUMN_PARENTS}RETURN {_COLUMN_REF}\n{order}",
        ids=sorted(paths),
        **paging,
    )
    return {
        "term": term,
        "columns": [
            {**row, "relationship_types": _relationship_types(paths[row["id"]])}
            for row in columns
        ],
        "columns_total": len(paths),
    }


def _statements_of(anchor: str, **parameters: Any) -> list[dict[str, Any]]:
    """``{id, sql, tables}`` of the statements *anchor* binds as ``q``."""
    return cypher.read(
        f"{anchor}RETURN DISTINCT q.id AS id, q.sql_full_query AS sql,\n"
        "  [(q)-[:SQL]->(x:Table) | x.id] AS tables\n"
        "ORDER BY id",
        **parameters,
    )


def fetch_sql_attribute_exploration_details(
    attr_id: str,
    zone_ids: list[str] | None = None,
) -> dict[str, Any]:
    """The statement and owning Term behind a SqlAttribute.

    ``sql`` is the lowest-id statement of the attribute that is visible, or
    ``None`` when there is none: a statement is visible when every table it
    reads is, even where the attribute and its Term are. ``term`` is the
    owning Term, whatever the zones.
    """
    resolved = resolve_accessible_catalog_ids(zone_ids)
    visible = _visible(resolved)
    statements = [
        {"id": row["id"], "sql": row["sql"]}
        for row in _statements_of(
            "MATCH (a:SqlAttribute {id: $id})\nMATCH (a)-[:HAS_SQL]->(q:Sql)\n",
            id=attr_id,
        )
        if _in_scope(row["tables"], visible)
    ]
    owners = cypher.read(
        "MATCH (a:SqlAttribute {id: $id})\n"
        "MATCH (a)-[:PROPERTY_OF]->(t:Term)\n"
        "RETURN t.id AS id, t.name AS name, t.description AS description\n"
        "ORDER BY id LIMIT 1",
        id=attr_id,
    )
    return {
        "sql": statements[0] if statements else None,
        "term": owners[0] if owners else None,
    }


def fetch_sql_exploration_details(
    sql_id: str,
    zone_ids: list[str] | None = None,
) -> dict[str, Any]:
    """The custom analyses, columns, tables and SqlAttributes hanging off a
    statement.

    A SqlAttribute's statement is identified by its text, so a custom analysis
    saved from that same text shares the statement. The analyses, by name,
    are listed only when every table the statement reads is visible; the
    columns, by table name, name and id, and the tables, by name and id, each
    when its own table is. The SqlAttributes, by name, carry their owning
    Term's id and name, ``None`` without one; one whose Term falls outside
    *zone_ids* is dropped.
    """
    resolved = resolve_accessible_catalog_ids(zone_ids)
    visible = _visible(resolved)
    anchor = "MATCH (q:Sql {id: $id})\n"

    statement = cypher.read(
        f"{anchor}RETURN [(q)-[:SQL]->(x:Table) | x.id] AS tables", id=sql_id
    )
    analyses: list[dict[str, Any]] = []
    if statement and _in_scope(statement[0]["tables"], visible):
        analyses = cypher.read(
            f"{anchor}MATCH (ca:CustomAnalysis)-[:HAS_SQL]->(q)\n"
            "RETURN DISTINCT ca.id AS id, ca.name AS name,\n"
            "  ca.description AS description\n"
            "ORDER BY name, id",
            id=sql_id,
        )
    columns = _column_refs(
        f"{anchor}MATCH (q)-[:SQL]->(c:Column)\n"
        f"{_COLUMN_PARENTS}RETURN DISTINCT {_COLUMN_REF}\n"
        "ORDER BY table_name, name, id",
        visible,
        id=sql_id,
    )
    tables = [
        row
        for row in cypher.read(
            f"{anchor}MATCH (q)-[:SQL]->(x:Table)\n"
            f"{_TABLE_PARENTS}RETURN DISTINCT {_TABLE_REF}\n"
            "ORDER BY name, id",
            id=sql_id,
        )
        if visible is None or row["id"] in visible
    ]
    attributes = cypher.read(
        f"{anchor}MATCH (a:SqlAttribute)-[:HAS_SQL]->(q)\n"
        "OPTIONAL MATCH (a)-[:PROPERTY_OF]->(t:Term)\n"
        "RETURN DISTINCT a.id AS id, a.name AS name, a.description AS description,\n"
        "  t.id AS term_id, t.name AS term_name\n"
        "ORDER BY name, id, term_id",
        id=sql_id,
    )
    return {
        "custom_analyses": [row for row in analyses if row["id"]],
        "columns": columns,
        "tables": [row for row in tables if row["id"]],
        "sql_attributes": [
            row
            for row in attributes
            if row["id"]
            and (
                row["term_id"] is None
                or term_is_in_scope(row["term_id"], zone_ids, resolved)
            )
        ],
    }


def _fetch_data_exploration_related_nodes(
    node_id: str,
    zone_ids: list[str] | None,
    *,
    skip: int,
    limit: int | None,
) -> dict[str, Any]:
    """Page the tables related to *node_id*, by name then id, each with its
    own ``relationship_count`` under the same definition. A related table is
    listed with no schema or database above it rather than dropped, so the
    page and the count agree."""
    resolved = resolve_accessible_catalog_ids(zone_ids)
    visible = _visible(resolved)
    if visible is not None and node_id not in visible:
        return {"nodes": [], "total": 0}

    related = _neighbours([node_id], visible).get(node_id, set())
    if not related:
        return {"nodes": [], "total": 0}

    order, paging = cypher.page(["x.name"], "x.id", skip=skip, limit=limit)
    rows = cypher.read(
        "UNWIND $ids AS id\n"
        "MATCH (x:Table) WHERE x.id = id\n"
        "OPTIONAL MATCH (s:Schema)-[:CONTAINS]->(x)\n"
        "OPTIONAL MATCH (d:Database)-[:CONTAINS]->(s)\n"
        "RETURN x.id AS id, x.name AS name, x.table_type AS table_type,\n"
        "  d.id AS database_id, s.id AS schema_id\n"
        f"{order}",
        ids=sorted(related),
        **paging,
    )
    counts = _neighbours([row["id"] for row in rows], visible)
    return {
        "nodes": [
            {**row, "relationship_count": len(counts.get(row["id"], ()))}
            for row in rows
        ],
        "total": len(related),
    }


# ---------------------------------------------------------------------------
# Semantic layer
# ---------------------------------------------------------------------------


def _fetch_term_relationship_counts(
    term_ids: list[str],
    zone_ids: list[str] | None,
    data_ids_by_zone: dict[str, set[str]] | None = None,
) -> dict[str, int]:
    """``{term_id: related count}``, the Terms list's own count."""
    return {
        row["term_id"]: row["count"]
        for row in fetch_related_terms_counts(
            zone_ids, term_ids=term_ids, data_ids_by_zone=data_ids_by_zone
        )
    }


def _fetch_semantic_exploration_related_nodes(
    node_id: str,
    zone_ids: list[str] | None,
    *,
    skip: int,
    limit: int | None,
) -> dict[str, Any]:
    """Page the Terms related to *node_id*: all of them resolved for
    ``total``, only the page's rows read, by lowered name then id. *zone_ids*
    is resolved once for the whole request."""
    resolved = resolve_accessible_catalog_ids(zone_ids)
    if not term_is_in_scope(node_id, zone_ids, resolved):
        return {"nodes": [], "total": 0}

    related_ids = fetch_related_term_ids(node_id, zone_ids, resolved)
    if not related_ids:
        return {"nodes": [], "total": 0}

    page = fetch_terms_by_ids(related_ids, skip=skip, limit=limit)
    counts = _fetch_term_relationship_counts(
        [term["id"] for term in page], zone_ids=zone_ids, data_ids_by_zone=resolved
    )
    return {
        "nodes": [
            {
                "id": term["id"],
                "name": term.get("name") or "",
                "relationship_count": counts.get(term["id"], 0),
            }
            for term in page
        ],
        "total": len(related_ids),
    }


def fetch_exploration_related_nodes(
    node_id: str,
    layer: str,
    zone_ids: list[str] | None = None,
    *,
    skip: int = 0,
    limit: int | None = None,
) -> dict[str, Any]:
    """One page of nodes related to an Exploration node, ``layer`` ``data``
    (tables) or ``semantic`` (Terms).

    Resolved from the uncapped definitions, not from either graph's payload:
    a neighbour :data:`MAX_EXPLORATION_GRAPH_NODES` dropped is still a
    neighbour. Raises ``ValueError`` for any other layer.
    """
    if layer == "data":
        return _fetch_data_exploration_related_nodes(
            node_id, zone_ids=zone_ids, skip=skip, limit=limit
        )
    if layer == "semantic":
        return _fetch_semantic_exploration_related_nodes(
            node_id, zone_ids=zone_ids, skip=skip, limit=limit
        )
    raise ValueError(f"Unsupported Exploration layer: {layer}")


# ---------------------------------------------------------------------------
# Whole-graph payloads
# ---------------------------------------------------------------------------


def fetch_data_exploration_graph(
    zone_ids: list[str] | None = None,
    limit: int = MAX_EXPLORATION_GRAPH_NODES,
    database_id: str | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """The whole data-layer graph in one payload.

    Without *database_id*, *limit* is clamped to between 1 and
    :data:`MAX_EXPLORATION_GRAPH_NODES` and the first tables by name, then
    id, are drawn. With *database_id*, every table in that database is drawn
    and *limit* is ignored. Each node carries its description (its own, else
    a Term's it represents), its column, statement and Term counts, its zones
    and its ``relationship_count``, computed over the whole visible edge set
    before truncation. Links are kept where both ends are drawn.
    """
    resolved = resolve_accessible_catalog_ids(zone_ids)
    visible = _visible(resolved)

    if database_id is not None:
        drawn = [
            row["id"]
            for row in cypher.read(
                "MATCH (d:Database {id: $database_id})\n"
                "MATCH (d)-[:CONTAINS]->(s:Schema)\n"
                "MATCH (s)-[:CONTAINS]->(x:Table)\n"
                "RETURN x.id AS id ORDER BY x.name, x.id",
                database_id=database_id,
            )
            if visible is None or row["id"] in visible
        ]
    else:
        parameters: dict[str, Any] = {}
        match = "MATCH (x:Table)\n"
        if visible is not None:
            match = "UNWIND $ids AS id\nMATCH (x:Table) WHERE x.id = id\n"
            parameters["ids"] = sorted(visible)
        order, paging = cypher.page(
            ["x.name"], "x.id", limit=max(1, min(limit, MAX_EXPLORATION_GRAPH_NODES))
        )
        drawn = [
            row["id"]
            for row in cypher.read(
                f"{match}{_TABLE_PARENTS}RETURN x.id AS id\n{order}",
                **parameters,
                **paging,
            )
        ]

    found = {
        row["id"]: row
        for row in cypher.read(
            "UNWIND $ids AS id\n"
            "MATCH (t:Table) WHERE t.id = id\n"
            "MATCH (s:Schema)-[:CONTAINS]->(t)\n"
            "MATCH (d:Database)-[:CONTAINS]->(s)\n"
            "RETURN t.id AS id, t.name AS name, t.table_type AS table_type,\n"
            "  d.id AS database_id, d.name AS database_name,\n"
            "  s.id AS schema_id, s.name AS schema_name,\n"
            "  t.description AS description,\n"
            "  COUNT { (t)-[:CONTAINS]->(:Column) } AS columns_count,\n"
            "  COUNT { (:Sql)-[:SQL]->(t) } AS sql_count,\n"
            f"  {_TERM_DESCRIPTIONS} AS terms,\n"
            "  [(t)-[:CONTAINS]->(:Column)-[:HAS_ATTRIBUTE|SEMANTIC_FK]->"
            "(:ColumnAttribute)-[:PROPERTY_OF]->(m:Term) | m.id] AS attribute_terms",
            ids=drawn,
        )
    }
    nodes = []
    for table_id in drawn:
        row = found[table_id]
        terms = row.pop("terms")
        reached = {term[0] for term in terms} | set(row.pop("attribute_terms"))
        row["description"] = _table_description(row["description"], terms)
        row["columns_count"] = int(row.pop("columns_count"))
        row["sql_count"] = int(row.pop("sql_count"))
        row["terms_count"] = len(reached)
        nodes.append(row)

    zones_by_table = fetch_table_zones_map(zone_ids, data_ids_by_zone=resolved)
    edges = fetch_data_exploration_edges(zone_ids=zone_ids, data_ids_by_zone=resolved)
    degree: Counter[str] = Counter()
    for edge in edges:
        degree[edge["source"]] += 1
        degree[edge["target"]] += 1

    shown = set(drawn)
    return {
        "nodes": [
            {
                **row,
                "zones": zones_by_table.get(row["id"], []),
                "relationship_count": degree[row["id"]],
            }
            for row in nodes
        ],
        "links": [
            edge
            for edge in edges
            if edge["source"] in shown and edge["target"] in shown
        ],
    }


def _table_ids_for_database(database_id: str) -> set[str]:
    """Catalog tables that live under *database_id*."""
    return {
        row["id"]
        for row in cypher.read(
            "MATCH (d:Database {id: $id})\n"
            "MATCH (d)-[:CONTAINS]->(s:Schema)\n"
            "MATCH (s)-[:CONTAINS]->(x:Table)\n"
            "RETURN x.id AS id",
            id=database_id,
        )
    }


def fetch_semantic_exploration_graph(
    zone_ids: list[str] | None = None,
    limit: int = MAX_EXPLORATION_GRAPH_NODES,
    database_id: str | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """The whole semantic-layer graph in one payload.

    The nodes are the visible Terms of the glossary, by name; two are linked
    when they share a table, and the link carries ``relationship_types``, the
    link types by which either reaches a table they share. Every count reuses
    the helper of the list it stands for, from the untruncated graph. Without
    *database_id*, *limit* is clamped as in
    :func:`fetch_data_exploration_graph`; with it, every Term linked to a
    table of that database is returned. Links are kept where both ends are.
    """
    resolved = resolve_accessible_catalog_ids(zone_ids)

    terms = fetch_all_terms(zone_ids=zone_ids, data_ids_by_zone=resolved)
    column_counts = {
        row["term_id"]: row["count"]
        for row in fetch_column_attribute_counts(
            zone_ids=zone_ids, data_ids_by_zone=resolved
        )
    }
    sql_counts = {
        row["term_id"]: row["count"]
        for row in fetch_sql_attribute_counts(
            zone_ids=zone_ids, data_ids_by_zone=resolved
        )
    }

    pairs = fetch_term_table_pairs(zone_ids, data_ids_by_zone=resolved)
    term_tables, table_terms = build_term_table_maps(pairs)
    # Kept per pair rather than folded into the maps above, so a term-to-term
    # edge can report why each of its two ends reaches the table they share.
    paths_by_pair: dict[tuple[str, str], set[str]] = {}
    for row in pairs:
        term_id, table_id, path = (
            row.get("term_id"),
            row.get("table_id"),
            row.get("path"),
        )
        if term_id and table_id and path:
            paths_by_pair.setdefault((term_id, table_id), set()).add(path)

    if database_id is not None:
        table_ids = _table_ids_for_database(database_id)
        term_ids_in_db = {
            row["term_id"]
            for row in pairs
            if row.get("term_id") and row.get("table_id") in table_ids
        }
        terms = [term for term in terms if term["id"] in term_ids_in_db]

    visible = {term["id"] for term in terms}
    degree: dict[str, int] = {}
    link_keys: set[tuple[str, str]] = set()
    link_types: dict[tuple[str, str], set[str]] = {}
    for term_id, tables in term_tables.items():
        related: set[str] = set()
        for table_id in tables:
            related.update(table_terms.get(table_id, set()))
        related.discard(term_id)
        degree[term_id] = len(related)
        if term_id not in visible:
            continue
        for other_id in related:
            if other_id not in visible:
                continue
            key = (min(term_id, other_id), max(term_id, other_id))
            link_keys.add(key)
            types = link_types.setdefault(key, set())
            for table_id in tables & term_tables.get(other_id, set()):
                types.update(paths_by_pair.get((term_id, table_id), ()))
                types.update(paths_by_pair.get((other_id, table_id), ()))

    nodes = sorted(
        (
            {
                "id": term["id"],
                "name": term["name"],
                "description": term.get("description"),
                "synonyms": term.get("synonyms") or [],
                "zones": term.get("zones") or [],
                "relationship_count": degree.get(term["id"], 0),
                "column_attributes_count": column_counts.get(term["id"], 0),
                "sql_attributes_count": sql_counts.get(term["id"], 0),
            }
            for term in terms
        ),
        key=lambda node: (node["name"], node["id"]),
    )
    if database_id is None:
        limit = max(1, min(limit, MAX_EXPLORATION_GRAPH_NODES))
        nodes = nodes[:limit]
    kept = {node["id"] for node in nodes}
    return {
        "nodes": nodes,
        "links": [
            {
                "source": source,
                "target": target,
                "relationship_types": sorted(link_types.get((source, target), set())),
            }
            for source, target in sorted(link_keys)
            if source in kept and target in kept
        ],
    }


#: A path node's label to the lowerCamelCase ``type`` the client's own node
#: kinds use (``NodeType`` in ``GraphCanvas.tsx``).
_LINK_PATH_NODE_TYPE = {
    LABEL_TERM: "term",
    Labels.TABLE: "table",
    Labels.COLUMN: "column",
    LABEL_COLUMN_ATTRIBUTE: "columnAttribute",
}


def _link_path_node(node: dict[str, Any]) -> dict[str, Any]:
    """One :func:`find_term_link_path` node, in the API's node-ref shape: a
    Table or Column with the catalog path that lets a client expand it."""
    label = node.get("label")
    result = {
        "id": node.get("id"),
        "name": node.get("name"),
        "type": _LINK_PATH_NODE_TYPE.get(label, (label or "").lower()),
    }
    if label in (Labels.TABLE, Labels.COLUMN):
        result["database_id"] = node.get("database_id")
        result["database_name"] = node.get("database_name")
        result["schema_id"] = node.get("schema_id")
        result["schema_name"] = node.get("schema_name")
    if label == Labels.COLUMN:
        result["table_id"] = node.get("table_id")
        result["table_name"] = node.get("table_name")
    return result


def fetch_semantic_link_path(
    source_term_id: str,
    target_term_id: str,
    zone_ids: list[str] | None = None,
) -> dict[str, Any]:
    """The hop chain behind one term-to-term edge of the semantic graph:
    :func:`~auto_ontology.dal_graph.terms.find_term_link_path`'s ordered
    nodes, for a client to graft on.

    Every Table and Column the path passes through has to fall inside
    *zone_ids*, or the whole path is dropped (``{"hops": []}``): the walk goes
    undirected through attributes, so a path can reach a column without
    passing its table.
    """
    hops = find_term_link_path(source_term_id, target_term_id)
    if not hops:
        return {"hops": []}

    resolved = resolve_accessible_catalog_ids(zone_ids)
    if resolved is not None:
        table_ids = resolved["table_ids"]
        for hop in hops:
            for side in (hop["source"], hop["target"]):
                label = side.get("label")
                if label == Labels.TABLE and side.get("id") not in table_ids:
                    return {"hops": []}
                if label == Labels.COLUMN and side.get("table_id") not in table_ids:
                    return {"hops": []}

    return {
        "hops": [
            {
                "relationship": hop["relationship"],
                "source": _link_path_node(hop["source"]),
                "target": _link_path_node(hop["target"]),
            }
            for hop in hops
        ]
    }


#: Spelled out because ``fetch_table_zones_map`` is re-exported from
#: ``zones``, and the surface freeze finds a re-export through ``__all__``.
__all__ = [
    "MAX_EXPLORATION_GRAPH_NODES",
    "fetch_column_attribute_exploration_details",
    "fetch_column_exploration_details",
    "fetch_data_exploration_edges",
    "fetch_data_exploration_graph",
    "fetch_exploration_related_nodes",
    "fetch_semantic_exploration_graph",
    "fetch_semantic_link_path",
    "fetch_sql_attribute_exploration_details",
    "fetch_sql_exploration_details",
    "fetch_table_exploration_details",
    "fetch_table_zones_map",
    "fetch_term_exploration_details",
]
