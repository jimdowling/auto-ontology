# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SqlAttribute reads and writes on the relate store.

A SqlAttribute is a property of one Term (``PROPERTY_OF``) computed by a SQL
snippet, whose parsed statement it has by ``HAS_SQL``. Creating one goes
through ``add_query`` (:mod:`auto_ontology.dal_graph.catalog.store.queries`),
which writes the attribute, its statement and the tables and columns the
statement reads; this module reads it and changes it.

Two rules run through every read here:

* **An attribute is scoped by the tables its own statement reads**, not by its
  Term's tables.
* **The scope check is all-or-nothing.** One table outside the zones hides the
  whole attribute.

An attribute with no statement, or with no Term, is invisible to every read
but :func:`find_attr_by_expression`, :func:`find_attr_by_name` and
:func:`get_sql_attribute_by_id`.

The reads that feed retrieval answer empty when the store fails, as on RonDB;
one called with no graph bound still raises
:class:`~auto_ontology.store.context.GraphContextError`: that is a thread
started without ``carry()``, a programming error.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable
from typing import Any

import relate

from auto_ontology.dal.types import utcnow
from auto_ontology.dal_graph import zones
from auto_ontology.dal_graph.datasources import _column_description
from auto_ontology.dal_graph.tags import TARGET_SQL_ATTRIBUTE, fetch_tags_map
from auto_ontology.dal_graph.users import resolve_accessible_catalog_ids
from auto_ontology.server.sql_utils import SqlParseError
from auto_ontology.store import cypher, graph_schema
from auto_ontology.store.context import GraphContextError
from auto_ontology.utils.sql_equivalence import sql_equivalence_key

logger = logging.getLogger(__name__)

_LABEL = graph_schema.SQL_ATTRIBUTE
_MODEL = graph_schema.node(_LABEL)


# ---------------------------------------------------------------------------
# Domain errors
# ---------------------------------------------------------------------------


class SqlAttributeNameConflict(Exception):
    """Raised when a write would collide with another SqlAttribute name."""


class SqlAttributeExpressionConflict(Exception):
    """Raised when a Term already has another SqlAttribute with this SQL."""


SqlAttributeSqlError = SqlParseError


# ---------------------------------------------------------------------------
# Shared traversal
# ---------------------------------------------------------------------------

#: The attribute ``q`` has a statement.
_HAS_SQL = "EXISTS { MATCH (q)-[:HAS_SQL]->(:Sql) }"
#: No statement of ``q`` reads a table outside ``$scope_table_ids``.
_IN_SCOPE = (
    "NOT EXISTS { MATCH (q)-[:HAS_SQL]->(:Sql)-[:SQL]->(x:Table)"
    " WHERE NOT x.id IN $scope_table_ids }"
)
#: The statements of ``q`` as ``[id, text]`` pairs.
_STATEMENTS = "[(q)-[:HAS_SQL]->(s:Sql) | [s.id, s.sql_full_query]]"


def _scope_table_ids(
    zone_ids: list[str] | None,
    data_ids_by_zone: dict[str, set[str]] | None = None,
) -> list[str] | None:
    resolved = resolve_accessible_catalog_ids(zone_ids, data_ids_by_zone)
    return None if resolved is None else sorted(resolved["table_ids"])


def _sql_text(statements: Iterable[list[Any]]) -> str | None:
    """The text of the lowest-id statement among ``[id, text]`` pairs, or
    ``None``: one row per owner however many statements it has."""
    pairs = list(statements)
    return min(pairs, key=lambda pair: pair[0])[1] if pairs else None


def _visible(
    anchor: str,
    zone_ids: list[str] | None,
    data_ids_by_zone: dict[str, set[str]] | None = None,
) -> tuple[str, dict[str, Any]]:
    """``MATCH ... WHERE`` binding the visible attributes as ``q`` and their
    Term as ``t``, from *anchor*'s ``MATCH`` lines, and its parameters."""
    parameters: dict[str, Any] = {}
    conditions = [_HAS_SQL]
    table_ids = _scope_table_ids(zone_ids, data_ids_by_zone)
    if table_ids is not None:
        conditions.append(_IN_SCOPE)
        parameters["scope_table_ids"] = table_ids
    return f"{anchor}WHERE {' AND '.join(conditions)}\n", parameters


_ALL = "MATCH (q:SqlAttribute)\nMATCH (q)-[:PROPERTY_OF]->(t:Term)\n"
_ONE = "MATCH (q:SqlAttribute {id: $attr_id})\nMATCH (q)-[:PROPERTY_OF]->(t:Term)\n"
_OF_TERM = "MATCH (t:Term {id: $term_id})\nMATCH (q:SqlAttribute)-[:PROPERTY_OF]->(t)\n"

_FIELDS = (
    "q.id AS id, q.name AS name, q.description AS description,\n"
    "  q.description_suggestion AS description_suggestion,\n"
    "  q.expression AS expression, q.source AS source,\n"
    f"  {_STATEMENTS} AS statements,\n"
    "  q.certified AS certified, q.owner_id AS owner_id, q.created AS created,\n"
    "  q.modified AS modified, q.created_by AS created_by,\n"
    "  q.modified_by AS modified_by, t.id AS term_id, t.name AS term_name"
)


def _attribute(row: dict[str, Any]) -> dict[str, Any]:
    """The shared projection: the attribute, its SQL text and its Term."""
    return {
        "id": row["id"],
        "name": row["name"],
        "description": row["description"],
        "description_suggestion": row["description_suggestion"],
        "expression": row["expression"],
        "source": row["source"],
        "sql": _sql_text(row["statements"]),
        "certified": bool(row["certified"]),
        "owner_id": row["owner_id"],
        "created": row["created"],
        "modified": row["modified"],
        "created_by": row["created_by"],
        "modified_by": row["modified_by"],
        "term_id": row["term_id"],
        "term_name": row["term_name"],
    }


def _query_sql_attributes(
    anchor: str,
    zone_ids: list[str] | None,
    *,
    skip: int = 0,
    limit: int | None = None,
    **parameters: Any,
) -> list[dict[str, Any]]:
    """Every SqlAttribute read goes through here: the visible attributes from
    *anchor*, by name then id, *skip* and *limit* a window of that order."""
    match, scope = _visible(anchor, zone_ids)
    order, paging = cypher.page(["q.name"], "q.id", skip=skip, limit=limit)
    rows = cypher.read(
        f"{match}RETURN {_FIELDS}\n{order}", **parameters, **scope, **paging
    )
    return [_attribute(row) for row in rows]


# ---------------------------------------------------------------------------
# Reads
# ---------------------------------------------------------------------------


def list_sql_attributes() -> list[dict[str, Any]]:
    """Every SqlAttribute with a statement and a Term, with both, by name."""
    return _query_sql_attributes(_ALL, None)


def fetch_sql_attribute_counts(
    zone_ids: list[str] | None = None,
    data_ids_by_zone: dict[str, set[str]] | None = None,
    term_ids: list[str] | None = None,
) -> list[dict[str, Any]]:
    """``[{term_id, count}]`` by Term id, under the same zone scoping as every
    read. *term_ids* narrows the count to those Terms; ``None`` counts every
    Term. A Term with no visible attribute is left out."""
    if term_ids is not None and not term_ids:
        return []
    match, scope = _visible(
        _ALL
        if term_ids is None
        else "MATCH (t:Term) WHERE t.id = term_id\n"
        "MATCH (q:SqlAttribute)-[:PROPERTY_OF]->(t)\n",
        zone_ids,
        data_ids_by_zone,
    )
    returned = "RETURN t.id AS term_id, count(DISTINCT q) AS count\n"
    if term_ids is None:
        rows = cypher.read(f"{match}{returned}", **scope)
    else:
        rows = cypher.read_rows(
            f"UNWIND $rows AS term_id\n{match}{returned}",
            list(dict.fromkeys(term_ids)),
            **scope,
        )
    return sorted(
        ({"term_id": row["term_id"], "count": int(row["count"])} for row in rows),
        key=lambda row: row["term_id"],
    )


def _attribute_table_ids(attr_id: str) -> list[str]:
    rows = cypher.read(
        "MATCH (q:SqlAttribute {id: $attr_id})\n"
        "MATCH (q)-[:HAS_SQL]->(:Sql)-[:SQL]->(x:Table)\n"
        "RETURN DISTINCT x.id AS table_id",
        attr_id=attr_id,
    )
    return sorted(row["table_id"] for row in rows)


def get_full_sql_attribute_by_id(
    attr_id: str,
    zone_ids: list[str] | None = None,
) -> dict[str, Any] | None:
    """One SqlAttribute with its Term, SQL text, zones and tags.

    The zones are those covering a table the attribute's **own statement**
    reads, through the table, its schema or its database, each once, by name
    then id. With *zone_ids* the attribute must pass the scope check
    (``None`` otherwise) and only the enabled zones among *zone_ids* are
    shown; ``None`` shows every zone, a disabled one with ``enabled`` false.
    """
    rows = _query_sql_attributes(_ONE, zone_ids, attr_id=attr_id)
    if not rows:
        return None
    result = rows[0]
    table_ids = _attribute_table_ids(attr_id)
    covering = (
        zones.fetch_table_zones_map(zone_ids, table_ids=table_ids) if table_ids else {}
    )
    found = {zone["id"]: zone for chips in covering.values() for zone in chips}
    result["zones"] = sorted(found.values(), key=lambda z: (z["name"], z["id"]))
    result["tags"] = fetch_tags_map(TARGET_SQL_ATTRIBUTE, [attr_id]).get(attr_id, [])
    return result


def fetch_sql_attributes_by_term_id(
    term_id: str,
    zone_ids: list[str] | None = None,
    *,
    skip: int = 0,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """One Term's SqlAttributes with their tags, each scoped by its own
    statement, by name then id; *skip* and *limit* page that order. Pair with
    :func:`count_sql_attributes_by_term_id` for the total."""
    rows = _query_sql_attributes(
        _OF_TERM, zone_ids, skip=skip, limit=limit, term_id=term_id
    )
    tags = fetch_tags_map(TARGET_SQL_ATTRIBUTE, [row["id"] for row in rows])
    return [{**row, "tags": tags.get(row["id"], [])} for row in rows]


def count_sql_attributes_by_term_id(
    term_id: str,
    zone_ids: list[str] | None = None,
) -> int:
    """The unpaged size of :func:`fetch_sql_attributes_by_term_id`."""
    match, scope = _visible(_OF_TERM, zone_ids)
    rows = cypher.read(
        f"{match}RETURN count(DISTINCT q) AS total", term_id=term_id, **scope
    )
    return int(rows[0]["total"]) if rows else 0


def find_attr_by_name(name: str, exclude_id: str | None) -> dict[str, str] | None:
    """Another SqlAttribute named exactly *name*, or ``None``. *exclude_id* is
    the attribute being edited."""
    rows = cypher.read(
        "MATCH (q:SqlAttribute {name: $name})\n"
        "WHERE $exclude_id IS NULL OR q.id <> $exclude_id\n"
        "RETURN q.id AS id, q.name AS name ORDER BY id LIMIT 1",
        name=name,
        exclude_id=exclude_id,
    )
    return {"id": rows[0]["id"], "name": rows[0]["name"]} if rows else None


def find_attr_by_expression(
    *,
    term_id: str,
    expression: str,
    exclude_id: str | None,
) -> dict[str, str] | None:
    """A SqlAttribute of the Term whose expression is equivalent to
    *expression* (:func:`sql_equivalence_key`), the lowest id of several, or
    ``None``. An attribute with no statement counts."""
    normalized = sql_equivalence_key(expression)
    rows = cypher.read(
        "MATCH (t:Term {id: $term_id})\n"
        "MATCH (q:SqlAttribute)-[:PROPERTY_OF]->(t)\n"
        "WHERE $exclude_id IS NULL OR q.id <> $exclude_id\n"
        "RETURN q.id AS id, q.name AS name, q.expression AS expression\n"
        "ORDER BY id",
        term_id=term_id,
        exclude_id=exclude_id,
    )
    for row in rows:
        candidate = row["expression"]
        if not isinstance(candidate, str):
            continue
        if sql_equivalence_key(candidate) == normalized:
            return {"id": row["id"], "name": row["name"]}
    return None


def get_sql_attribute_by_id(attr_id: str) -> str | None:
    """The attribute's id if it exists, else ``None``."""
    rows = cypher.read(
        "MATCH (q:SqlAttribute {id: $attr_id}) RETURN q.id AS id", attr_id=attr_id
    )
    return rows[0]["id"] if rows else None


# ---------------------------------------------------------------------------
# Writes
# ---------------------------------------------------------------------------


def detach_existing_sql_edges(attr_id: str) -> None:
    """Delete the attribute's ``HAS_SQL`` relationships. The statements stay:
    the query history and other owners share them."""
    cypher.write(
        "MATCH (q:SqlAttribute {id: $attr_id})\n"
        "MATCH (q)-[r:HAS_SQL]->(:Sql)\n"
        "DELETE r",
        attr_id=attr_id,
    )


def link_to_term(attr_id: str, term_id: str) -> None:
    """Make *term_id* the attribute's one Term, in one statement: its other
    ``PROPERTY_OF`` relationships go, and the one to *term_id* is made unless
    it is there.

    Raises ``relate.IntegrityError``, writing nothing, when the attribute or
    the Term does not exist, where the link table's foreign keys refused the
    row.
    """
    rows = cypher.write(
        "MATCH (q:SqlAttribute {id: $attr_id})\n"
        "MATCH (t:Term {id: $term_id})\n"
        "OPTIONAL MATCH (q)-[old:PROPERTY_OF]->(other:Term)\n"
        "WHERE other.id <> $term_id\n"
        "DELETE old\n"
        "WITH DISTINCT q, t\n"
        "MERGE (q)-[r:PROPERTY_OF]->(t) ON CREATE SET r += $prov\n"
        "RETURN count(r) AS linked",
        attr_id=attr_id,
        term_id=term_id,
    )
    if not rows or not rows[0]["linked"]:
        raise relate.IntegrityError(
            f"no SqlAttribute {attr_id!r} or no Term {term_id!r} to link"
        )


def update_sql_attribute(
    attr_id: str,
    *,
    name: str | None = None,
    description: str | None = None,
    expression: str | None = None,
    source: str | None = None,
    certified: bool | None = None,
    owner_id: str | None = None,
    set_owner: bool = False,
    modified_by: str | None = None,
    touch: bool = False,
) -> None:
    """Set properties on an existing attribute; ``None`` leaves a field
    unchanged.

    ``owner_id`` is written only with ``set_owner``, so ``None`` there clears
    the owner. ``touch`` sets ``modified`` to now and ``modified_by`` in the
    same write. With nothing to set, nothing runs; a missing attribute is not
    an error. Raises ``relate.IntegrityError`` when *name* is another
    attribute's, and ``ValueError`` for a *source* outside the vocabulary the
    SQL column's CHECK held.
    """
    values: dict[str, Any] = {
        column: value
        for column, value in (
            ("name", name),
            ("description", description),
            ("expression", expression),
            ("source", source),
            ("certified", certified),
        )
        if value is not None
    }
    if set_owner:
        values["owner_id"] = owner_id
    if touch:
        values["modified"] = utcnow()
        values["modified_by"] = modified_by
    if not values:
        return
    cypher.write(
        "MATCH (q:SqlAttribute {id: $attr_id})\n"
        + cypher.changing("q", "SET q += $values"),
        attr_id=attr_id,
        values=_MODEL.stored(values),
    )


def _set_suggestion(attr_id: str, suggestion: str | None) -> None:
    cypher.write(
        "MATCH (q:SqlAttribute {id: $attr_id})\n"
        + cypher.changing("q", "SET q.description_suggestion = $suggestion"),
        attr_id=attr_id,
        suggestion=suggestion,
    )


def set_sql_attribute_description_suggestion(
    attr_id: str,
    description_suggestion: str,
) -> None:
    """Cache a model's description suggestion on the attribute."""
    _set_suggestion(attr_id, description_suggestion)


def clear_sql_attribute_description_suggestion(attr_id: str) -> None:
    """Drop the cached suggestion."""
    _set_suggestion(attr_id, None)


def clear_sql_attribute_description_suggestions_for_term(term_id: str) -> None:
    """Drop the cached suggestion of every SqlAttribute of a Term."""
    cypher.write(
        "MATCH (t:Term {id: $term_id})\n"
        "MATCH (q:SqlAttribute)-[:PROPERTY_OF]->(t)\n"
        + cypher.changing("q", "SET q.description_suggestion = null"),
        term_id=term_id,
    )


def delete_sql_attribute_node(attr_id: str) -> None:
    """Delete the attribute with every relationship it has: ``PROPERTY_OF``,
    ``HAS_SQL`` and ``TAGGED``. Its Term and statements stay."""
    cypher.delete_nodes(_LABEL, [attr_id])


# ---------------------------------------------------------------------------
# Retrieval-time helpers
# ---------------------------------------------------------------------------


def fetch_sql_attributes_with_sql(attr_ids: list[str]) -> list[dict[str, str]]:
    """``{id, name, description, expression, sql, term_name}`` per attribute
    with a statement and a Term, by id, missing values as ``""``.

    Returns ``[]`` on failure: this feeds retrieval context, where losing the
    context beats losing the answer.
    """
    if not attr_ids:
        return []
    try:
        rows = cypher.read_rows(
            "UNWIND $rows AS attr_id\n"
            "MATCH (q:SqlAttribute {id: attr_id})\n"
            f"WHERE {_HAS_SQL}\n"
            "MATCH (q)-[:PROPERTY_OF]->(t:Term)\n"
            "RETURN q.id AS id, q.name AS name, q.description AS description,\n"
            f"  q.expression AS expression, {_STATEMENTS} AS statements,\n"
            "  t.id AS term_id, t.name AS term_name",
            list(dict.fromkeys(attr_ids)),
        )
    except GraphContextError:
        raise
    except Exception:
        logger.warning("fetch_sql_attributes_with_sql: query failed", exc_info=True)
        return []

    result: list[dict[str, str]] = []
    seen: set[str] = set()
    for row in sorted(rows, key=lambda row: (row["id"], row["term_id"])):
        if row["id"] in seen:
            continue
        seen.add(row["id"])
        result.append(
            {
                "id": row["id"] or "",
                "name": row["name"] or "",
                "description": row["description"] or "",
                "expression": row["expression"] or "",
                "sql": _sql_text(row["statements"]) or "",
                "term_name": row["term_name"] or "",
            }
        )
    return result


def _tables_read_by(label: str, owner_ids: Iterable[str]) -> list[dict[str, Any]]:
    """The tables the statements of the *label* nodes *owner_ids* read, each
    once, by table id: ``{id, name, description, database_name, schema_name,
    label, pk, columns}``, columns ``{name, data_type, description}`` by
    ordinal position (none first). A table with no column is left out."""
    table_ids = sorted(
        {
            row["table_id"]
            for row in cypher.read_rows(
                "UNWIND $rows AS owner_id\n"
                f"MATCH (o:{label} {{id: owner_id}})\n"
                "MATCH (o)-[:HAS_SQL]->(:Sql)-[:SQL]->(x:Table)\n"
                "RETURN DISTINCT x.id AS table_id",
                list(dict.fromkeys(owner_ids)),
            )
        }
    )
    if not table_ids:
        return []
    columns: dict[str, list[dict[str, Any]]] = {}
    for row in cypher.read_rows(
        "UNWIND $rows AS table_id\n"
        "MATCH (x:Table {id: table_id})\n"
        "MATCH (x)-[:CONTAINS]->(c:Column)\n"
        "RETURN table_id, c.id AS id, c.name AS name, c.data_type AS data_type,\n"
        "  c.ordinal_position AS position, c.description AS description,\n"
        "  [(c)-[:HAS_ATTRIBUTE]->(a:ColumnAttribute) | [a.id, a.description]]"
        " AS attributes,\n"
        "  [(c)-[:SEMANTIC_FK]->(a:ColumnAttribute) | [a.id, a.description]]"
        " AS referenced",
        table_ids,
    ):
        columns.setdefault(row["table_id"], []).append(row)

    tables: list[dict[str, Any]] = []
    for row in sorted(
        cypher.read_rows(
            "UNWIND $rows AS table_id\n"
            "MATCH (x:Table {id: table_id})\n"
            "MATCH (s:Schema)-[:CONTAINS]->(x)\n"
            "MATCH (d:Database)-[:CONTAINS]->(s)\n"
            "RETURN x.id AS id, x.name AS name, x.description AS description,\n"
            "  x.pk AS pk, s.name AS schema_name, d.name AS database_name",
            table_ids,
        ),
        key=lambda row: row["id"],
    ):
        found = sorted(
            columns.get(row["id"], []),
            key=lambda c: (c["position"] is not None, c["position"] or 0, c["id"]),
        )
        if not found:
            continue
        tables.append(
            {
                "id": row["id"],
                "name": row["name"] or "",
                "description": row["description"] or "",
                "database_name": row["database_name"] or "",
                "schema_name": row["schema_name"] or "",
                "label": "Table",
                # The prediction graph keys its entities on this: a table
                # that arrives without a pk reaches KumoRFM with no identity.
                "pk": row["pk"] or [],
                "columns": [
                    {
                        "name": column["name"],
                        "data_type": column["data_type"],
                        "description": _column_description(
                            column["description"],
                            column["attributes"],
                            column["referenced"],
                        ),
                    }
                    for column in found
                    if column["name"]
                ],
            }
        )
    return tables


def fetch_tables_from_sql_attributes(
    attr_ids: list[str],
) -> list[dict[str, Any]]:
    """The tables these attributes' statements read, with their columns
    (:func:`_tables_read_by`). Returns ``[]`` on failure."""
    if not attr_ids:
        return []
    try:
        return _tables_read_by(_LABEL, attr_ids)
    except GraphContextError:
        raise
    except Exception:
        logger.warning("fetch_tables_from_sql_attributes: query failed", exc_info=True)
        return []


# ---------------------------------------------------------------------------
# Embedding
# ---------------------------------------------------------------------------


def fetch_sql_attribute_docs(attr_id: str) -> list[dict[str, Any]]:
    """The attribute as an embedding-ready doc, or ``[]`` when it has no
    statement or no Term.

    The text is what gets embedded, so its separators and the order of its
    parts are fixed; a blank description is left out.
    """
    rows = cypher.read(
        "MATCH (q:SqlAttribute {id: $attr_id})\n"
        f"WHERE {_HAS_SQL}\n"
        "MATCH (q)-[:PROPERTY_OF]->(t:Term)\n"
        "RETURN q.id AS id, q.name AS name, q.description AS description,\n"
        "  q.source AS source, t.name AS term_name,\n"
        f"  {_STATEMENTS} AS statements\n"
        "ORDER BY t.id",
        attr_id=attr_id,
    )
    docs: list[dict[str, Any]] = []
    for row in rows:
        description = row["description"]
        text = f"sql_attribute: {row['name']}"
        if description is not None and str(description).strip():
            text += f", description: {description}"
        if row["term_name"] is not None:
            text += f", term: {row['term_name']}"
        text += f", sql: {_sql_text(row['statements'])}"
        docs.append(
            {
                "text": text,
                "name": row["name"],
                "label": "SqlAttribute",
                "id": row["id"],
                "source": row["source"] or "",
            }
        )
    return docs


#: ``SqlAttributeSqlError`` is an alias of a class defined elsewhere, so only
#: this list makes it part of the module's surface.
__all__ = [
    "SqlAttributeExpressionConflict",
    "SqlAttributeNameConflict",
    "SqlAttributeSqlError",
    "clear_sql_attribute_description_suggestion",
    "clear_sql_attribute_description_suggestions_for_term",
    "count_sql_attributes_by_term_id",
    "delete_sql_attribute_node",
    "detach_existing_sql_edges",
    "fetch_sql_attribute_counts",
    "fetch_sql_attribute_docs",
    "fetch_sql_attributes_by_term_id",
    "fetch_sql_attributes_with_sql",
    "fetch_tables_from_sql_attributes",
    "find_attr_by_expression",
    "find_attr_by_name",
    "get_full_sql_attribute_by_id",
    "get_sql_attribute_by_id",
    "link_to_term",
    "list_sql_attributes",
    "set_sql_attribute_description_suggestion",
    "update_sql_attribute",
]
