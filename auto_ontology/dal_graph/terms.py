# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Term reads and writes.

ColumnAttribute and SEMANTIC_FK operations live in
:mod:`auto_ontology.dal_graph.attributes`.

Three rules are shared by almost everything here:

* **What counts as a Term**: a ``semantic`` Term that a table represents
  (:func:`_visible_terms`). The list, its total and the single-id check all
  read it from one place.
* **All-or-nothing table visibility** (:data:`_IN_SCOPE`). A Term represented
  by *any* table outside the caller's zones is hidden entirely: an
  authorization boundary, not a relevance filter.
* **What "related" means** (:func:`fetch_term_table_pairs`): three paths from
  a table to a Term, counted the same by the related list, the per-term badge
  and the Exploration graph.

Where SQL picked "the lowest-id row" in a correlated subquery, the candidates
are read with the row and the pick is made here.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable
from typing import Any

from auto_ontology.catalog.constants import Edges, Labels
from auto_ontology.dal.types import new_id, utcnow
from auto_ontology.dal_graph.attributes import fetch_column_attribute_columns_map
from auto_ontology.dal_graph.datasources import fetch_col_table_contexts
from auto_ontology.dal_graph.tags import (
    TARGET_COLUMN_ATTRIBUTE,
    TARGET_TERM,
    fetch_tags_map,
)
from auto_ontology.dal_graph.term_families import ATTRIBUTE_FAMILY_PREFIXES
from auto_ontology.dal_graph import zones
from auto_ontology.dal_graph.users import resolve_accessible_catalog_ids
from auto_ontology.semantic.constants import (
    LABEL_COLUMN_ATTRIBUTE,
    LABEL_TERM,
    REL_HAS_ATTRIBUTE,
    REL_PROPERTY_OF,
    REL_REPRESENTS,
    REL_SEMANTIC_FK,
    SEMANTIC_SOURCE,
)
from auto_ontology.store import cypher, graph_schema
from auto_ontology.store.context import GraphContextError, graph_transaction
from auto_ontology.utils.sample_values import stringify_sample_values

logger = logging.getLogger(__name__)

_TERM = graph_schema.node(graph_schema.TERM)

#: The Term ``t`` is represented by no table outside ``$scope_table_ids``.
_IN_SCOPE = (
    "NOT EXISTS { MATCH (x:Table)-[:REPRESENTS]->(t)"
    " WHERE NOT x.id IN $scope_table_ids }"
)

#: Schema and database of a bound table ``x``.
_TABLE_PARENTS = (
    "MATCH (s:Schema)-[:CONTAINS]->(x)\nMATCH (d:Database)-[:CONTAINS]->(s)\n"
)


def _with_parsed_sample_values(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Render ``sample_values`` on each row as the string list callers expect."""
    for row in rows:
        row["sample_values"] = stringify_sample_values(row.get("sample_values"))
    return rows


def _family_prefix(prefixes: Iterable[str | None]) -> str | None:
    """The prefix SQL's ``ORDER BY prefix LIMIT 1`` picked: the smallest."""
    return min((prefix for prefix in prefixes if prefix is not None), default=None)


# ---------------------------------------------------------------------------
# The shared filters
# ---------------------------------------------------------------------------


def _scope_table_ids(
    zone_ids: list[str] | None,
    data_ids_by_zone: dict[str, set[str]] | None = None,
) -> list[str] | None:
    resolved = resolve_accessible_catalog_ids(zone_ids, data_ids_by_zone)
    return None if resolved is None else sorted(resolved["table_ids"])


def _visible_terms(
    zone_ids: list[str] | None = None,
    search: str | None = None,
    data_ids_by_zone: dict[str, set[str]] | None = None,
    *,
    term_id: str | None = None,
) -> tuple[str, dict[str, Any]]:
    """``MATCH (t:Term) WHERE ...`` for the visible Term set, and its
    parameters.

    ``fetch_all_terms``, ``count_terms`` and ``term_is_in_scope`` all take
    their filter from here, so the total describes the list and the single-id
    check answers as the list would.
    """
    table_ids = _scope_table_ids(zone_ids, data_ids_by_zone)
    parameters: dict[str, Any] = {"semantic": SEMANTIC_SOURCE}
    if term_id is not None:
        match = "MATCH (t:Term {id: $term_id})"
        parameters["term_id"] = term_id
    else:
        match = "MATCH (t:Term {source: $semantic})"
    conditions = [
        "t.source = $semantic",
        "EXISTS { MATCH (:Table)-[:REPRESENTS]->(t) }",
    ]
    if table_ids is not None:
        conditions.append(_IN_SCOPE)
        parameters["scope_table_ids"] = table_ids
    if search:
        # A literal, case-insensitive substring, as the escaped ILIKE was.
        conditions.append("toLower(t.name) CONTAINS toLower($search)")
        parameters["search"] = search.strip()
    return f"{match}\nWHERE {' AND '.join(conditions)}\n", parameters


def _sql_attributes_reaching_outside(
    attribute_ids: Iterable[str], table_ids: set[str]
) -> set[str]:
    """The SQL attributes whose statements read a table outside *table_ids*."""
    outside: set[str] = set()
    for row in cypher.read_rows(
        "UNWIND $rows AS attribute_id\n"
        "MATCH (q:SqlAttribute {id: attribute_id})\n"
        "MATCH (q)-[:HAS_SQL]->(s:Sql)\n"
        "MATCH (s)-[:SQL]->(x:Table)\n"
        "RETURN attribute_id, x.id AS table_id",
        sorted(set(attribute_ids)),
    ):
        if row["table_id"] not in table_ids:
            outside.add(row["attribute_id"])
    return outside


def _certifications(
    term_ids: Iterable[str], table_ids: list[str] | None
) -> dict[str, str]:
    """Each Term's aggregate certification: ``certified``, ``partial`` or
    ``pending``.

    The flags are the Term's own two plus one per column and SQL attribute, so
    a Term with no attributes is decided by its own two. With *table_ids*, a
    column attribute counts when its ``table_id`` is among them, and a SQL
    attribute when no statement of it reads a table outside them: what the
    endpoints listing them show.
    """
    rows = cypher.read_rows(
        "UNWIND $rows AS term_id\n"
        "MATCH (t:Term {id: term_id})\n"
        "RETURN term_id, t.name_certified AS name_certified,\n"
        "  t.description_certified AS description_certified,\n"
        "  [(a:ColumnAttribute)-[:PROPERTY_OF]->(t) | [a.table_id, a.certified]]"
        " AS columns,\n"
        "  [(q:SqlAttribute)-[:PROPERTY_OF]->(t) | [q.id, q.certified]] AS sqls",
        list(dict.fromkeys(term_ids)),
    )
    scope = None if table_ids is None else set(table_ids)
    hidden: set[str] = set()
    if scope is not None:
        hidden = _sql_attributes_reaching_outside(
            (sql[0] for row in rows for sql in row["sqls"]), scope
        )
    found: dict[str, str] = {}
    for row in rows:
        columns = [
            certified
            for table_id, certified in row["columns"]
            if scope is None or table_id in scope
        ]
        sqls = [
            certified
            for attribute_id, certified in row["sqls"]
            if attribute_id not in hidden
        ]
        certified = (
            (row["name_certified"] is True)
            + (row["description_certified"] is True)
            + sum(flag is True for flag in columns)
            + sum(flag is True for flag in sqls)
        )
        total = 2 + len(columns) + len(sqls)
        if certified == total:
            found[row["term_id"]] = "certified"
        elif certified == 0:
            found[row["term_id"]] = "pending"
        else:
            found[row["term_id"]] = "partial"
    return found


# ---------------------------------------------------------------------------
# Single-term reads
# ---------------------------------------------------------------------------


def get_term_certification(
    term_id: str,
    zone_ids: list[str] | None = None,
) -> str | None:
    """One Term's aggregate certification, or ``None`` when it is missing or
    represented by a table outside *zone_ids*."""
    table_ids = _scope_table_ids(zone_ids)
    where, parameters = "", {}
    if table_ids is not None:
        where = f"WHERE {_IN_SCOPE}\n"
        parameters["scope_table_ids"] = table_ids
    found = cypher.read(
        f"MATCH (t:Term {{id: $term_id}})\n{where}RETURN t.id AS id",
        term_id=term_id,
        **parameters,
    )
    if not found:
        return None
    return _certifications([term_id], table_ids).get(term_id)


def term_is_in_scope(
    term_id: str,
    zone_ids: list[str] | None = None,
    data_ids_by_zone: dict[str, set[str]] | None = None,
) -> bool:
    """Would ``fetch_all_terms`` return this Term?"""
    match, parameters = _visible_terms(
        zone_ids, data_ids_by_zone=data_ids_by_zone, term_id=term_id
    )
    return bool(cypher.read(f"{match}RETURN t.id AS id LIMIT 1", **parameters))


def semantic_layer_calculated() -> bool:
    """Has the semantic layer been built at all: is there a ``semantic`` Term?"""
    return bool(
        cypher.read(
            "MATCH (t:Term {source: $semantic}) RETURN t.id AS id LIMIT 1",
            semantic=SEMANTIC_SOURCE,
        )
    )


def get_term_record_for_table(table_id: str) -> dict[str, str] | None:
    """``{id, name, description}`` of the lowest-id ``semantic`` Term the
    table represents, ``description`` ``""`` when it has none; ``None`` when
    the table represents none."""
    rows = cypher.read(
        "MATCH (x:Table {id: $table_id})\n"
        "MATCH (x)-[:REPRESENTS]->(t:Term)\n"
        "WHERE t.source = $semantic\n"
        "RETURN t.id AS id, t.name AS name,\n"
        "  coalesce(t.description, '') AS description\n"
        "ORDER BY id LIMIT 1",
        table_id=table_id,
        semantic=SEMANTIC_SOURCE,
    )
    return dict(rows[0]) if rows else None


def get_slim_term_by_id(term_id: str) -> dict[str, str] | None:
    """``{id, name}``, for callers that only need to name a Term."""
    rows = cypher.read(
        "MATCH (t:Term {id: $term_id}) RETURN t.id AS id, t.name AS name",
        term_id=term_id,
    )
    return dict(rows[0]) if rows else None


def update_term(
    term_id: str,
    *,
    name: str | None = None,
    description: str | None = None,
    name_certified: bool | None = None,
    description_certified: bool | None = None,
    owner_id: str | None = None,
    set_owner: bool = False,
    modified_by: str | None = None,
    touch: bool = False,
) -> dict[str, Any] | None:
    """Update a Term and return ``{id, name, description, name_certified,
    description_certified, owner_id, old_name}``, or ``None`` when it is
    missing.

    A ``None`` argument leaves its property alone; *owner_id* is written,
    ``None`` clearing it, only with *set_owner*. *touch* marks a person's edit
    in the app: ``modified`` and ``modified_by`` are set, and a written
    description or a certified one makes the Term ``generated``.

    A rename rewrites ``term_name`` on every ColumnAttribute of the Term, in
    the same transaction. Raises ``relate.IntegrityError`` when the new name,
    or an attribute's new key, is taken.
    """
    values: dict[str, Any] = {
        key: value
        for key, value in (
            ("name", name),
            ("description", description),
            ("name_certified", name_certified),
            ("description_certified", description_certified),
        )
        if value is not None
    }
    if set_owner:
        values["owner_id"] = owner_id
    if touch:
        values["modified"] = utcnow()
        values["modified_by"] = modified_by
        # A person who writes or certifies the description has replaced
        # compilation's placeholder with meaning.
        if description is not None or description_certified:
            values["generation_status"] = "generated"
            values["generation_note"] = None

    with graph_transaction():
        previous = cypher.read(
            "MATCH (t:Term {id: $term_id}) RETURN t.name AS name", term_id=term_id
        )
        if not previous:
            return None
        old_name = previous[0]["name"]

        rows = cypher.write(
            "MATCH (t:Term {id: $term_id})\n"
            + cypher.changing("t", "SET t += $values")
            + "\nRETURN properties(t) AS t",
            term_id=term_id,
            values=_TERM.stored(values),
        )
        term = _TERM.row(rows[0]["t"])
        result = {
            name: term[name]
            for name in (
                "id",
                "name",
                "description",
                "name_certified",
                "description_certified",
                "owner_id",
            )
        }
        result["old_name"] = old_name

        cypher.write(
            "MATCH (t:Term {id: $term_id})\n"
            "MATCH (a:ColumnAttribute)-[:PROPERTY_OF]->(t)\n"
            + cypher.changing("a", "SET a.term_name = $term_name"),
            term_id=term_id,
            term_name=result["name"],
        )
    return result


def _table_names(table_id: str) -> dict[str, Any] | None:
    rows = cypher.read(
        "MATCH (x:Table {id: $table_id})\n"
        f"{_TABLE_PARENTS}"
        "RETURN d.name AS database_name, s.name AS schema_name,\n"
        "  x.name AS table_name",
        table_id=table_id,
    )
    return rows[0] if rows else None


def upsert_table_term(
    name: str,
    description: str,
    table_id: str,
    synonyms: list[str] | None = None,
    fallback_reason: str | None = None,
) -> tuple[str, str] | None:
    """Upsert a compilation Term owned by one table, and return
    ``(term_id, persisted_name)``, or ``None`` for a missing table.

    The proposed name, stripped, or the table's own name when nothing is left,
    is kept unless another table already owns it, or a Term without a table
    has it; then ``name (database.schema.table)`` and ``name (table id)`` are
    tried. A Term only this table represents is updated in place:
    description, synonyms (``[]`` for none) and generation status. A new one
    gets the ``REPRESENTS`` relationship. One transaction.

    *fallback_reason* stores the Term as a ``fallback`` placeholder and says
    why; without it the Term is ``generated``. Raises ``RuntimeError`` when
    all three names are taken.
    """
    generation = {
        "generation_status": "fallback" if fallback_reason else "generated",
        "generation_note": fallback_reason,
    }
    with graph_transaction():
        table = _table_names(table_id)
        if table is None:
            return None

        name = name.strip() or table["table_name"]
        qualified_table = ".".join(
            part
            for part in (
                table["database_name"],
                table["schema_name"],
                table["table_name"],
            )
            if part
        )
        candidate_names = (
            name,
            f"{name} ({qualified_table})",
            f"{name} ({table_id})",
        )

        for candidate_name in candidate_names:
            existing = cypher.read(
                "MATCH (t:Term {name: $name, source: $semantic})\n"
                "RETURN t.id AS id, [(x:Table)-[:REPRESENTS]->(t) | x.id] AS tables",
                name=candidate_name,
                semantic=SEMANTIC_SOURCE,
            )
            if existing and set(existing[0]["tables"]) == {table_id}:
                term_id = existing[0]["id"]
                cypher.write(
                    "MATCH (t:Term {id: $term_id})\n"
                    + cypher.changing("t", "SET t += $values"),
                    term_id=term_id,
                    values=_TERM.stored(
                        {
                            "description": description,
                            "synonyms": synonyms or [],
                            **generation,
                        }
                    ),
                )
                return term_id, candidate_name
            if existing:
                continue

            term_id = cypher.merge_node(
                _TERM,
                {
                    "id": new_id(),
                    "name": candidate_name,
                    "source": SEMANTIC_SOURCE,
                    "description": description,
                    "synonyms": synonyms or [],
                    **generation,
                },
            )
            cypher.write(
                "MATCH (x:Table {id: $table_id})\n"
                "MATCH (t:Term {id: $term_id})\n"
                "MERGE (x)-[r:REPRESENTS]->(t) ON CREATE SET r += $prov",
                table_id=table_id,
                term_id=term_id,
            )
            return term_id, candidate_name

    raise RuntimeError(f"Could not allocate a private Term name for table {table_id}")


def fetch_fallback_term_names(table_ids: list[str]) -> list[str]:
    """Names of the placeholder Terms these tables represent, sorted, each
    once."""
    if not table_ids:
        return []
    rows = cypher.read_rows(
        "UNWIND $rows AS table_id\n"
        "MATCH (x:Table {id: table_id})\n"
        "MATCH (x)-[:REPRESENTS]->(t:Term)\n"
        "WHERE t.generation_status = 'fallback'\n"
        "RETURN t.name AS name",
        list(dict.fromkeys(table_ids)),
    )
    return sorted({row["name"] for row in rows})


def fetch_fallback_term_names_for_database(database_name: str) -> list[str]:
    """Names of every placeholder Term a table of *database_name* represents,
    sorted, each once."""
    rows = cypher.read(
        "MATCH (d:Database {name: $database_name})\n"
        "MATCH (d)-[:CONTAINS]->(s:Schema)\n"
        "MATCH (s)-[:CONTAINS]->(x:Table)\n"
        "MATCH (x)-[:REPRESENTS]->(t:Term)\n"
        "WHERE t.generation_status = 'fallback'\n"
        "RETURN t.name AS name",
        database_name=database_name,
    )
    return sorted({row["name"] for row in rows})


def fetch_term_synonyms(attr_ids: list[str]) -> dict[str, list[str]]:
    """``{term_name: [synonym, ...]}`` for the Terms behind these attributes.

    Keyed by name. A Term with no non-empty synonym is left out. Returns
    ``{}`` rather than raising when the read fails.
    """
    if not attr_ids:
        return {}
    try:
        rows = cypher.read_rows(
            "UNWIND $rows AS attribute_id\n"
            "MATCH (a:ColumnAttribute {id: attribute_id})\n"
            "MATCH (a)-[:PROPERTY_OF]->(t:Term)\n"
            "WHERE t.synonyms IS NOT NULL\n"
            "RETURN t.name AS name, t.synonyms AS synonyms",
            list(attr_ids),
        )
    except Exception:
        logger.warning("fetch_term_synonyms: query failed", exc_info=True)
        return {}

    result: dict[str, list[str]] = {}
    for row in rows:
        synonyms = [synonym for synonym in (row["synonyms"] or []) if synonym]
        if row["name"] and synonyms:
            result[row["name"]] = synonyms
    return result


# ---------------------------------------------------------------------------
# The Term list
# ---------------------------------------------------------------------------

_TERM_FIELDS = (
    "t.name AS name, t.description AS description, t.synonyms AS synonyms,\n"
    "  t.id AS id, coalesce(t.name_certified, false) AS name_certified,\n"
    "  coalesce(t.description_certified, false) AS description_certified,\n"
    "  t.owner_id AS owner_id"
)


def fetch_all_terms(
    zone_ids: list[str] | None = None,
    search: str | None = None,
    data_ids_by_zone: dict[str, set[str]] | None = None,
    *,
    skip: int = 0,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """The glossary, paged.

    *zone_ids* is a hard authorization boundary: a Term is returned only when
    **every** table representing it is reachable. ``None`` returns
    everything. *search* keeps the Terms whose name contains it, ignoring
    case.

    Each row carries its ``schema_names``, ``zones``, ``tags``, ``owner_id``
    and aggregate ``certification``, all under the same boundary. Ordered by
    lowered name then id, so pages neither repeat nor skip a Term. Pair with
    ``count_terms`` for the total.
    """
    table_ids = _scope_table_ids(zone_ids, data_ids_by_zone)
    match, parameters = _visible_terms(zone_ids, search, data_ids_by_zone)
    order, paging = cypher.page(["toLower(t.name)"], "t.id", skip=skip, limit=limit)
    terms = cypher.read(
        f"{match}RETURN {_TERM_FIELDS}\n{order}", **parameters, **paging
    )
    term_ids = [row["id"] for row in terms]
    certifications = _certifications(term_ids, table_ids)
    schemas_by_term = _schema_names_by_term(term_ids)
    zones_by_term = fetch_term_zones_map(zone_ids, term_ids=term_ids)
    tags_by_term = fetch_tags_map(TARGET_TERM, term_ids)
    for row in terms:
        row["certification"] = certifications[row["id"]]
        row["schema_names"] = schemas_by_term.get(row["id"], [])
        row["zones"] = zones_by_term.get(row["id"], [])
        row["tags"] = tags_by_term.get(row["id"], [])
    return terms


def _schema_names_by_term(term_ids: list[str]) -> dict[str, list[str]]:
    """``{term_id: [schema name, ...]}``, sorted and distinct, over the tables
    representing each Term. A Term with no table is absent."""
    found: dict[str, set[str]] = {}
    for row in cypher.read_rows(
        "UNWIND $rows AS term_id\n"
        "MATCH (t:Term {id: term_id})\n"
        "MATCH (x:Table)-[:REPRESENTS]->(t)\n"
        "MATCH (s:Schema)-[:CONTAINS]->(x)\n"
        "RETURN term_id, s.name AS name",
        term_ids,
    ):
        found.setdefault(row["term_id"], set()).add(row["name"])
    return {term_id: sorted(names) for term_id, names in found.items()}


def count_terms(
    zone_ids: list[str] | None = None,
    search: str | None = None,
    data_ids_by_zone: dict[str, set[str]] | None = None,
) -> int:
    """The unpaged size of :func:`fetch_all_terms`, from the same filter."""
    match, parameters = _visible_terms(zone_ids, search, data_ids_by_zone)
    rows = cypher.read(f"{match}RETURN count(DISTINCT t.id) AS total", **parameters)
    return int(rows[0]["total"]) if rows else 0


def fetch_all_terms_and_attributes(
    zone_ids: list[str] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Every visible Term, as :func:`fetch_all_terms`, and one row per
    ``semantic`` ColumnAttribute and column that has it, for a bulk re-embed.

    With *zone_ids*, only the attributes on a column of a reachable table.
    """
    terms = fetch_all_terms(zone_ids=zone_ids)
    table_ids = _scope_table_ids(zone_ids)
    where, parameters = "", {}
    if table_ids is not None:
        where = "WHERE x.id IN $scope_table_ids\n"
        parameters["scope_table_ids"] = table_ids
    rows = cypher.read(
        "MATCH (a:ColumnAttribute {source: $semantic})\n"
        "MATCH (c:Column)-[:HAS_ATTRIBUTE]->(a)\n"
        "MATCH (x:Table)-[:CONTAINS]->(c)\n"
        "MATCH (s:Schema)-[:CONTAINS]->(x)\n"
        f"{where}"
        "RETURN a.name AS name, a.description AS description,\n"
        "  a.term_name AS term_name, a.source_column AS source_column,\n"
        "  c.name AS column_name, c.description AS column_description,\n"
        f"  {ATTRIBUTE_FAMILY_PREFIXES} AS family_prefixes,\n"
        "  c.sample_values AS sample_values, c.is_unique AS is_unique,\n"
        "  x.id AS table_id, x.name AS table_name, a.id AS id,\n"
        "  s.name AS schema_name, a.datatype AS datatype",
        semantic=SEMANTIC_SOURCE,
        **parameters,
    )
    return terms, [_with_family_prefix(row) for row in rows]


def _with_family_prefix(row: dict[str, Any]) -> dict[str, Any]:
    """*row* with its ``family_prefixes`` list replaced by the one prefix."""
    row["family_prefix"] = _family_prefix(row.pop("family_prefixes"))
    return row


def get_full_term_by_id(
    term_id: str,
    zone_ids: list[str] | None = None,
) -> dict[str, Any] | None:
    """One Term with its tables, table count, zones, tags and certification,
    or ``None`` when it is missing or represented by a table outside
    *zone_ids*.

    ``tables`` are ordered by id. ``zones`` are reached through both of the
    Term's attribute paths: ColumnAttribute to its column's table, and
    SqlAttribute to the tables its statement reads.
    """
    table_ids = _scope_table_ids(zone_ids)
    where, parameters = "", {}
    if table_ids is not None:
        where = f"WHERE {_IN_SCOPE}\n"
        parameters["scope_table_ids"] = table_ids
    rows = cypher.read(
        "MATCH (t:Term {id: $term_id})\n"
        f"{where}"
        f"RETURN {_TERM_FIELDS},\n"
        "  t.created AS created, t.modified AS modified,\n"
        "  t.created_by AS created_by, t.modified_by AS modified_by",
        term_id=term_id,
        **parameters,
    )
    if not rows:
        return None
    result = dict(rows[0])
    result["certification"] = _certifications([term_id], table_ids)[term_id]

    tables = cypher.read(
        "MATCH (t:Term {id: $term_id})\n"
        "MATCH (x:Table)-[:REPRESENTS]->(t)\n"
        f"{_TABLE_PARENTS}"
        "RETURN x.id AS id, x.name AS name, s.id AS schema_id, d.id AS db_id\n"
        "ORDER BY id",
        term_id=term_id,
    )
    result["tables"] = tables
    result["table_count"] = len(tables)
    result["zones"] = fetch_term_zones_map(zone_ids, term_ids=[term_id]).get(
        term_id, []
    )
    result["tags"] = fetch_tags_map(TARGET_TERM, [term_id]).get(term_id, [])
    return result


# ---------------------------------------------------------------------------
# Zones of tables and Terms
# ---------------------------------------------------------------------------


def fetch_term_zones_map(
    zone_ids: list[str] | None = None,
    term_ids: list[str] | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """``{term_id: [zone, ...]}``, each zone once, sorted by name.

    A Term is in a zone that covers a table its ColumnAttributes' columns
    belong to, or that one of its SqlAttributes' statements reads. *term_ids*
    narrows the read (an empty list means no Terms); *zone_ids* alone decides
    access: only the enabled zones among them are shown.
    """
    if term_ids is not None and not term_ids:
        return {}
    statements = (
        "MATCH (a:ColumnAttribute)-[:PROPERTY_OF]->(t)\n"
        "MATCH (c:Column)-[:HAS_ATTRIBUTE]->(a)\n"
        "MATCH (x:Table)-[:CONTAINS]->(c)\n",
        "MATCH (q:SqlAttribute)-[:PROPERTY_OF]->(t)\n"
        "MATCH (q)-[:HAS_SQL]->(:Sql)-[:SQL]->(x:Table)\n",
    )
    tables_by_term: dict[str, set[str]] = {}
    for path in statements:
        if term_ids is None:
            rows = cypher.read(
                f"MATCH (t:Term)\n{path}RETURN DISTINCT t.id AS term_id, x.id AS table_id"
            )
        else:
            rows = cypher.read_rows(
                "UNWIND $rows AS term_id\n"
                "MATCH (t:Term {id: term_id})\n"
                f"{path}RETURN DISTINCT term_id, x.id AS table_id",
                list(dict.fromkeys(term_ids)),
            )
        for row in rows:
            tables_by_term.setdefault(row["term_id"], set()).add(row["table_id"])

    table_ids = sorted(
        {table_id for tables in tables_by_term.values() for table_id in tables}
    )
    # The caller's zones always admit the tables they cover, so narrowing the
    # tables to what the zones allow drops no zone the caller may see.
    zones_by_table = (
        zones.fetch_table_zones_map(zone_ids, table_ids=table_ids) if table_ids else {}
    )
    result: dict[str, list[dict[str, Any]]] = {}
    for term_id, tables in tables_by_term.items():
        found = {
            zone["id"]: zone
            for table_id in tables
            for zone in zones_by_table.get(table_id, [])
        }
        if found:
            result[term_id] = sorted(
                found.values(), key=lambda zone: (zone["name"], zone["id"])
            )
    return result


# ---------------------------------------------------------------------------
# Suggester and embedding inputs
# ---------------------------------------------------------------------------


def fetch_table_schema_map(database_name: str) -> dict[str, str]:
    """``{table_name_lower: schema_name}`` for one database. On a collision
    the table with the highest id wins."""
    rows = cypher.read(
        "MATCH (d:Database {name: $database_name})\n"
        "MATCH (d)-[:CONTAINS]->(s:Schema)\n"
        "MATCH (s)-[:CONTAINS]->(x:Table)\n"
        "RETURN x.name AS table_name, s.name AS schema_name\n"
        "ORDER BY x.id",
        database_name=database_name,
    )
    return {
        row["table_name"].lower(): row["schema_name"]
        for row in rows
        if row["table_name"] and row["schema_name"]
    }


_SQL = graph_schema.node(graph_schema.SQL)


def _sql_row(properties: dict[str, Any]) -> dict[str, Any]:
    """A statement's whole SQL row: its properties, ``sql_hash`` included."""
    return {**_SQL.row(properties), "sql_hash": properties.get("sql_hash")}


def fetch_terms_with_sqls(
    source: str = SEMANTIC_SOURCE,
    database_name: str | None = None,
) -> list[dict[str, Any]]:
    """Every Term of *source* with the **ingestion** statements that read
    the tables it represents: ``{term_id, term_name, term_description,
    sqls: [{sql_text, sql_id, props}]}``, by Term id, statements by id.

    A statement a SqlAttribute or a CustomAnalysis has is left out, so
    generated SQL never feeds the next round of suggestions. A Term with no
    such statement is left out. With *database_name*, only the tables of that
    database count. ``props`` is the statement's whole row.
    """
    if database_name is None:
        tables = "MATCH (x:Table)-[:REPRESENTS]->(t)\n"
        parameters: dict[str, Any] = {}
    else:
        tables = (
            "MATCH (x:Table)-[:REPRESENTS]->(t)\n"
            "MATCH (s:Schema {id: x.schema_id})\n"
            "MATCH (d:Database {id: s.database_id})\n"
            "WHERE d.name = $database_name\n"
        )
        parameters = {"database_name": database_name}
    rows = cypher.read(
        "MATCH (t:Term {source: $source})\n"
        f"{tables}"
        "MATCH (q:Sql)-[:SQL]->(x)\n"
        "WHERE NOT EXISTS { MATCH (o)-[:HAS_SQL]->(q)"
        " WHERE o:SqlAttribute OR o:CustomAnalysis }\n"
        "RETURN DISTINCT t.id AS term_id, t.name AS term_name,\n"
        "  t.description AS term_description, q.id AS sql_id,\n"
        "  properties(q) AS sql\n"
        "ORDER BY term_id, sql_id",
        source=source,
        **parameters,
    )
    grouped: dict[str, dict[str, Any]] = {}
    for row in rows:
        entry = grouped.setdefault(
            row["term_id"],
            {
                "term_id": row["term_id"],
                "term_name": row["term_name"],
                "term_description": row["term_description"],
                "sqls": [],
            },
        )
        props = _sql_row(row["sql"])
        entry["sqls"].append(
            {
                "sql_text": props.get("sql_full_query"),
                "sql_id": props.get("id"),
                "props": props,
            }
        )
    return list(grouped.values())


_EMBEDDING_ATTRIBUTE_FIELDS = (
    "a.name AS name, a.description AS description, a.term_name AS term_name,\n"
    "  a.source_column AS source_column,\n"
    "  c.description AS column_description,\n"
    f"  {ATTRIBUTE_FAMILY_PREFIXES} AS family_prefixes,\n"
    "  c.sample_values AS sample_values, c.is_unique AS is_unique,\n"
    "  x.id AS table_id, x.name AS table_name, a.id AS id"
)


def fetch_terms_and_attributes_for_table(
    table_id: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """``(terms, attrs)`` of one table, the inline embedding input: the
    ``semantic`` Terms it represents, and one row per ``semantic``
    ColumnAttribute and column of the table that has it."""
    rows = cypher.read(
        "MATCH (x:Table {id: $table_id})\n"
        "MATCH (x)-[:REPRESENTS]->(t:Term)\n"
        "WHERE t.source = $semantic\n"
        "MATCH (s:Schema)-[:CONTAINS]->(x)\n"
        "RETURN t.name AS name, t.description AS description,\n"
        "  t.synonyms AS synonyms, t.id AS id, s.name AS schema_name",
        table_id=table_id,
        semantic=SEMANTIC_SOURCE,
    )
    terms = [
        {
            "name": row["name"],
            "description": row["description"],
            "synonyms": row["synonyms"],
            "id": row["id"],
            "schema_names": [row["schema_name"]],
        }
        for row in rows
    ]
    attrs = cypher.read(
        "MATCH (x:Table {id: $table_id})\n"
        "MATCH (s:Schema)-[:CONTAINS]->(x)\n"
        "MATCH (x)-[:CONTAINS]->(c:Column)\n"
        "MATCH (c)-[:HAS_ATTRIBUTE]->(a:ColumnAttribute)\n"
        "WHERE a.source = $semantic\n"
        f"RETURN {_EMBEDDING_ATTRIBUTE_FIELDS}, s.name AS schema_name",
        table_id=table_id,
        semantic=SEMANTIC_SOURCE,
    )
    return terms, [_with_family_prefix(row) for row in attrs]


def fetch_term_and_column_attributes_for_embedding(
    term_id: str,
) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    """One Term and its ColumnAttributes, for a semantic re-embed; ``(None,
    [])`` when the Term is missing.

    ``database_name`` is that of the lowest-id database among the Term's
    tables, ``None`` without one. One attribute row per column that has the
    attribute, or one with ``None`` column and table fields; by attribute id,
    then column id.
    """
    terms = cypher.read(
        "MATCH (t:Term {id: $term_id})\n"
        "OPTIONAL MATCH (x:Table)-[:REPRESENTS]->(t)\n"
        "OPTIONAL MATCH (s:Schema)-[:CONTAINS]->(x)\n"
        "OPTIONAL MATCH (d:Database)-[:CONTAINS]->(s)\n"
        "RETURN t.name AS name, t.description AS description,\n"
        "  t.synonyms AS synonyms, t.id AS id, d.name AS database_name\n"
        f"ORDER BY {cypher.nulls_first('d.id')} LIMIT 1",
        term_id=term_id,
    )
    if not terms:
        return None, []

    attrs = cypher.read(
        "MATCH (t:Term {id: $term_id})\n"
        "MATCH (a:ColumnAttribute)-[:PROPERTY_OF]->(t)\n"
        "OPTIONAL MATCH (c:Column)-[:HAS_ATTRIBUTE]->(a)\n"
        "OPTIONAL MATCH (x:Table)-[:CONTAINS]->(c)\n"
        f"RETURN {_EMBEDDING_ATTRIBUTE_FIELDS}\n"
        f"ORDER BY id, {cypher.nulls_first('c.id')}",
        term_id=term_id,
    )
    return dict(terms[0]), [_with_family_prefix(row) for row in attrs]


def fetch_column_attribute_embedding_contexts_by_column_id(
    column_id: str,
) -> list[tuple[dict[str, Any], list[dict[str, Any]]]]:
    """The ``(term, attributes)`` contexts an edit of the column's description
    or sample values invalidates: every ColumnAttribute the column has, under
    its Term. By Term id, then attribute id."""
    rows = cypher.read(
        "MATCH (c:Column {id: $column_id})\n"
        "MATCH (c)-[:HAS_ATTRIBUTE]->(a:ColumnAttribute)\n"
        "MATCH (a)-[:PROPERTY_OF]->(t:Term)\n"
        "OPTIONAL MATCH (x:Table)-[:CONTAINS]->(c)\n"
        "OPTIONAL MATCH (s:Schema)-[:CONTAINS]->(x)\n"
        "OPTIONAL MATCH (d:Database)-[:CONTAINS]->(s)\n"
        "RETURN t.name AS t_name, t.description AS t_description,\n"
        "  t.synonyms AS t_synonyms, t.id AS term_id,\n"
        "  d.name AS database_name,\n"
        f"  {_EMBEDDING_ATTRIBUTE_FIELDS}, s.name AS schema_name\n"
        "ORDER BY term_id, id",
        column_id=column_id,
    )
    contexts: dict[str, tuple[dict[str, Any], list[dict[str, Any]]]] = {}
    for row in rows:
        term_id = row["term_id"]
        if not term_id:
            continue
        if term_id not in contexts:
            contexts[term_id] = (
                {
                    "name": row["t_name"] or "",
                    "description": row["t_description"] or "",
                    "synonyms": row["t_synonyms"] or [],
                    "id": term_id,
                    "database_name": row["database_name"] or "",
                },
                [],
            )
        contexts[term_id][1].append(
            {
                "name": row["name"],
                "description": row["description"],
                # SQL selected the Term's name and the attribute's copy under
                # one label, and the first, the Term's, won.
                "term_name": row["t_name"],
                "source_column": row["source_column"],
                "column_description": row["column_description"],
                "family_prefix": _family_prefix(row["family_prefixes"]),
                "sample_values": row["sample_values"],
                "is_unique": row["is_unique"],
                "table_id": row["table_id"],
                "table_name": row["table_name"],
                "schema_name": row["schema_name"],
                "id": row["id"],
            }
        )
    return list(contexts.values())


# ---------------------------------------------------------------------------
# ColumnAttributes of a Term
# ---------------------------------------------------------------------------


def _column_attribute_scope(
    term_id: str, zone_ids: list[str] | None
) -> tuple[str, dict[str, Any]]:
    """``MATCH ... WHERE ...`` binding ``a``, a Term's ColumnAttributes: the
    ``semantic`` ones whose ``term_name`` is the Term's name. With *zone_ids*,
    those whose ``table_id`` the zones reach: a plain membership test, since
    an attribute belongs to one table."""
    parameters: dict[str, Any] = {"term_id": term_id, "semantic": SEMANTIC_SOURCE}
    where = "WHERE a.source = $semantic"
    table_ids = _scope_table_ids(zone_ids)
    if table_ids is not None:
        where += " AND a.table_id IN $scope_table_ids"
        parameters["scope_table_ids"] = table_ids
    return (
        "MATCH (t:Term {id: $term_id})\n"
        "MATCH (a:ColumnAttribute {term_name: t.name})\n"
        f"{where}\n",
        parameters,
    )


def fetch_column_attribute_counts(
    zone_ids: list[str] | None = None,
    data_ids_by_zone: dict[str, set[str]] | None = None,
    term_ids: list[str] | None = None,
) -> list[dict[str, Any]]:
    """``[{term_id, count}]`` of ``semantic`` ColumnAttributes per Term, by
    ``PROPERTY_OF``. A Term with none is left out; *term_ids* narrows."""
    if term_ids is not None and not term_ids:
        return []
    table_ids = _scope_table_ids(zone_ids, data_ids_by_zone)
    where = "WHERE a.source = $semantic"
    parameters: dict[str, Any] = {"semantic": SEMANTIC_SOURCE}
    if table_ids is not None:
        where += " AND a.table_id IN $scope_table_ids"
        parameters["scope_table_ids"] = table_ids
    returned = "RETURN t.id AS term_id, count(DISTINCT a.id) AS count"
    if term_ids is None:
        rows = cypher.read(
            f"MATCH (a:ColumnAttribute)-[:PROPERTY_OF]->(t:Term)\n{where}\n{returned}",
            **parameters,
        )
    else:
        rows = cypher.read_rows(
            "UNWIND $rows AS term_id\n"
            "MATCH (t:Term {id: term_id})\n"
            "MATCH (a:ColumnAttribute)-[:PROPERTY_OF]->(t)\n"
            f"{where}\n{returned}",
            list(dict.fromkeys(term_ids)),
            **parameters,
        )
    return [{"term_id": r["term_id"], "count": int(r["count"])} for r in rows]


def fetch_column_attributes_by_term_id(
    term_id: str,
    zone_ids: list[str] | None = None,
    *,
    skip: int = 0,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """One Term's ColumnAttributes, with their columns, zones and tags.

    One row per attribute; ``sample_values`` come from the lowest-id column
    that has it, rendered as text. By name then id, so *skip* and *limit*
    page it stably; pair with ``count_column_attributes_by_term_id``.
    """
    match, parameters = _column_attribute_scope(term_id, zone_ids)
    order, paging = cypher.page(["a.name"], "a.id", skip=skip, limit=limit)
    found = cypher.read(
        f"{match}"
        "RETURN a.id AS id, a.name AS name, a.description AS description,\n"
        "  a.term_name AS term_name, a.source_column AS source_column,\n"
        "  a.datatype AS datatype, a.table_id AS table_id,\n"
        "  [(c:Column)-[:HAS_ATTRIBUTE]->(a) | [c.id, c.sample_values]] AS samples,\n"
        "  coalesce(a.certified, false) AS certified, a.created AS created,\n"
        "  a.modified AS modified, a.created_by AS created_by,\n"
        "  a.modified_by AS modified_by\n"
        f"{order}",
        **parameters,
        **paging,
    )
    rows = []
    for row in found:
        samples = row.pop("samples")
        row["sample_values"] = (
            min(samples, key=lambda pair: pair[0])[1] if samples else None
        )
        rows.append(row)

    table_ids = [row["table_id"] for row in rows if row["table_id"]]
    zones_by_table = (
        zones.fetch_table_zones_map(zone_ids, table_ids=sorted(set(table_ids)))
        if table_ids
        else {}
    )
    columns_by_attr = fetch_column_attribute_columns_map([row["id"] for row in rows])
    tags_by_attr = fetch_tags_map(TARGET_COLUMN_ATTRIBUTE, [row["id"] for row in rows])
    empty = {"primary_column": None, "referenced_columns": []}
    return [
        {
            **row,
            "zones": zones_by_table.get(row["table_id"], []),
            "tags": tags_by_attr.get(row["id"], []),
            **columns_by_attr.get(row["id"], empty),
        }
        for row in _with_parsed_sample_values(rows)
    ]


def count_column_attributes_by_term_id(
    term_id: str,
    zone_ids: list[str] | None = None,
) -> int:
    """The unpaged size of :func:`fetch_column_attributes_by_term_id`."""
    match, parameters = _column_attribute_scope(term_id, zone_ids)
    rows = cypher.read(f"{match}RETURN count(DISTINCT a.id) AS total", **parameters)
    return int(rows[0]["total"]) if rows else 0


def find_column_attribute_by_column_id(column_id: str) -> str | None:
    """The semantic ColumnAttribute a column carries: callers import it from
    both modules, so both keep it."""
    from auto_ontology.dal_graph.attributes import (
        find_column_attribute_by_column_id as delegate,
    )

    return delegate(column_id)


# ---------------------------------------------------------------------------
# Related terms
# ---------------------------------------------------------------------------


def fetch_semantic_coverage(
    column_ids: list[str], table_ids: list[str]
) -> tuple[set[str], set[str]]:
    """``(column ids with a ColumnAttribute, table ids a semantic Term
    represents)``, among the given ones."""
    columns: set[str] = set()
    tables: set[str] = set()
    if column_ids:
        columns = {
            str(row["id"])
            for row in cypher.read_rows(
                "UNWIND $rows AS column_id\n"
                "MATCH (c:Column {id: column_id})\n"
                "WHERE EXISTS { MATCH (c)-[:HAS_ATTRIBUTE]->(:ColumnAttribute) }\n"
                "RETURN DISTINCT c.id AS id",
                list(dict.fromkeys(column_ids)),
            )
        }
    if table_ids:
        tables = {
            str(row["id"])
            for row in cypher.read_rows(
                "UNWIND $rows AS table_id\n"
                "MATCH (x:Table {id: table_id})\n"
                "WHERE EXISTS { MATCH (x)-[:REPRESENTS]->(t:Term)"
                " WHERE t.source = $semantic }\n"
                "RETURN DISTINCT x.id AS id",
                list(dict.fromkeys(table_ids)),
                semantic=SEMANTIC_SOURCE,
            )
        }
    return columns, tables


_PAIR_PARAMETERS = {"semantic": SEMANTIC_SOURCE, "represents": REL_REPRESENTS}


def _pairs_from_terms(term_ids: list[str]) -> list[dict[str, Any]]:
    anchor = "UNWIND $rows AS term_id\nMATCH (t:Term {id: term_id})\n"
    return [
        *cypher.read_rows(
            f"{anchor}MATCH (x:Table)-[:REPRESENTS]->(t)\n"
            "WHERE t.source = $semantic\n"
            "RETURN DISTINCT t.id AS term_id, x.id AS table_id, $represents AS path",
            term_ids,
            **_PAIR_PARAMETERS,
        ),
        *cypher.read_rows(
            f"{anchor}MATCH (a:ColumnAttribute)-[:PROPERTY_OF]->(t)\n"
            "WHERE t.source = $semantic AND a.source = $semantic\n"
            "MATCH (c:Column)-[r:HAS_ATTRIBUTE|SEMANTIC_FK]->(a)\n"
            "RETURN DISTINCT t.id AS term_id, c.table_id AS table_id,"
            " type(r) AS path",
            term_ids,
            **_PAIR_PARAMETERS,
        ),
    ]


def _pairs_from_tables(table_ids: list[str]) -> list[dict[str, Any]]:
    anchor = "UNWIND $rows AS table_id\nMATCH (x:Table {id: table_id})\n"
    return [
        *cypher.read_rows(
            f"{anchor}MATCH (x)-[:REPRESENTS]->(t:Term)\n"
            "WHERE t.source = $semantic\n"
            "RETURN DISTINCT t.id AS term_id, x.id AS table_id, $represents AS path",
            table_ids,
            **_PAIR_PARAMETERS,
        ),
        *cypher.read_rows(
            f"{anchor}MATCH (x)-[:CONTAINS]->(c:Column)\n"
            "MATCH (c)-[r:HAS_ATTRIBUTE|SEMANTIC_FK]->(a:ColumnAttribute)\n"
            "WHERE a.source = $semantic\n"
            "MATCH (a)-[:PROPERTY_OF]->(t:Term)\n"
            "WHERE t.source = $semantic\n"
            "RETURN DISTINCT t.id AS term_id, x.id AS table_id, type(r) AS path",
            table_ids,
            **_PAIR_PARAMETERS,
        ),
    ]


def _all_pairs() -> list[dict[str, Any]]:
    parameters = _PAIR_PARAMETERS
    return [
        *cypher.read(
            "MATCH (t:Term {source: $semantic})\n"
            "MATCH (x:Table)-[:REPRESENTS]->(t)\n"
            "RETURN DISTINCT t.id AS term_id, x.id AS table_id, $represents AS path",
            **parameters,
        ),
        *cypher.read(
            "MATCH (t:Term {source: $semantic})\n"
            "MATCH (a:ColumnAttribute)-[:PROPERTY_OF]->(t)\n"
            "WHERE a.source = $semantic\n"
            "MATCH (c:Column)-[r:HAS_ATTRIBUTE|SEMANTIC_FK]->(a)\n"
            "RETURN DISTINCT t.id AS term_id, c.table_id AS table_id,"
            " type(r) AS path",
            **parameters,
        ),
    ]


def _representing_tables(term_ids: Iterable[str]) -> dict[str, set[str]]:
    found: dict[str, set[str]] = {}
    for row in cypher.read_rows(
        "UNWIND $rows AS term_id\n"
        "MATCH (t:Term {id: term_id})\n"
        "MATCH (x:Table)-[:REPRESENTS]->(t)\n"
        "RETURN term_id, x.id AS table_id",
        sorted(set(term_ids)),
    ):
        found.setdefault(row["term_id"], set()).add(row["table_id"])
    return found


def _database_table_ids(database_name: str) -> set[str]:
    return {
        row["id"]
        for row in cypher.read(
            "MATCH (d:Database {name: $database_name})\n"
            "MATCH (d)-[:CONTAINS]->(s:Schema)\n"
            "MATCH (s)-[:CONTAINS]->(x:Table)\n"
            "RETURN x.id AS id",
            database_name=database_name,
        )
    }


def fetch_term_table_pairs(
    zone_ids: list[str] | None = None,
    data_ids_by_zone: dict[str, set[str]] | None = None,
    database_name: str | None = None,
    *,
    term_ids: list[str] | None = None,
    table_ids: list[str] | None = None,
) -> list[dict[str, Any]]:
    """``{term_id, table_id, path}``: the one definition of "related", each
    row once, in no order.

    A ``semantic`` Term reaches a table by ``REPRESENTS``, or through a
    ``semantic`` ColumnAttribute that a column of the table has
    (``HAS_ATTRIBUTE``) or references (``SEMANTIC_FK``); ``path`` names which.
    With *zone_ids*, the table has to be reachable and so does every table
    representing the Term. *database_name*, *term_ids* and *table_ids* narrow
    the rows; none of them widens access, and an empty list matches nothing.
    """
    scope = _scope_table_ids(zone_ids, data_ids_by_zone)
    if (term_ids is not None and not term_ids) or (
        table_ids is not None and not table_ids
    ):
        return []
    tables: set[str] | None = None
    for narrowing in (
        None if table_ids is None else set(table_ids),
        None if scope is None else set(scope),
        None if database_name is None else _database_table_ids(database_name),
    ):
        if narrowing is not None:
            tables = narrowing if tables is None else tables & narrowing
    if tables is not None and not tables:
        return []

    # From the given Terms or tables when there are some; otherwise from every
    # Term, which is cheaper than from the tables of a database or a zone:
    # those would walk each of their columns.
    if term_ids is not None:
        rows = _pairs_from_terms(list(dict.fromkeys(term_ids)))
    elif table_ids is not None:
        rows = _pairs_from_tables(sorted(tables or ()))
    else:
        rows = _all_pairs()

    if tables is not None:
        rows = [row for row in rows if row["table_id"] in tables]
    if term_ids is not None:
        wanted = set(term_ids)
        rows = [row for row in rows if row["term_id"] in wanted]
    if scope is not None:
        allowed = set(scope)
        representing = _representing_tables(row["term_id"] for row in rows)
        rows = [
            row for row in rows if representing.get(row["term_id"], set()) <= allowed
        ]
    unique = {(row["term_id"], row["table_id"], row["path"]) for row in rows}
    return [
        {"term_id": term_id, "table_id": table_id, "path": path}
        for term_id, table_id, path in sorted(unique)
    ]


def build_term_table_maps(
    pairs: list[dict[str, Any]],
) -> tuple[dict[str, set[str]], dict[str, set[str]]]:
    """Split ``{term_id, table_id}`` rows into term→tables and table→terms."""
    term_tables: dict[str, set[str]] = {}
    table_terms: dict[str, set[str]] = {}
    for row in pairs:
        term_id, table_id = row.get("term_id"), row.get("table_id")
        if term_id and table_id:
            term_tables.setdefault(term_id, set()).add(table_id)
            table_terms.setdefault(table_id, set()).add(term_id)
    return term_tables, table_terms


def fetch_related_term_ids(
    term_id: str,
    zone_ids: list[str] | None = None,
    data_ids_by_zone: dict[str, set[str]] | None = None,
) -> list[str]:
    """Ids of every Term sharing a table with *term_id*, sorted."""
    resolved = resolve_accessible_catalog_ids(zone_ids, data_ids_by_zone)
    own_pairs = fetch_term_table_pairs(zone_ids, resolved, term_ids=[term_id])
    shared = sorted({r["table_id"] for r in own_pairs if r.get("table_id")})
    if not shared:
        return []

    _, table_terms = build_term_table_maps(
        fetch_term_table_pairs(zone_ids, resolved, table_ids=shared)
    )
    related: set[str] = set()
    for table_id in shared:
        related.update(table_terms.get(table_id, set()))
    related.discard(term_id)
    return sorted(related)


def fetch_terms_by_ids(
    term_ids: list[str],
    *,
    skip: int = 0,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """``{id, name, description}`` for *term_ids*, by lowered name then id,
    paged. Whatever produced *term_ids* owns the zone scoping."""
    if not term_ids:
        return []
    order, paging = cypher.page(["toLower(t.name)"], "t.id", skip=skip, limit=limit)
    return cypher.read(
        "UNWIND $term_ids AS term_id\n"
        "MATCH (t:Term {id: term_id})\n"
        "WITH DISTINCT t\n"
        "RETURN t.id AS id, t.name AS name, t.description AS description\n"
        f"{order}",
        term_ids=list(term_ids),
        **paging,
    )


def fetch_related_terms(
    term_id: str,
    zone_ids: list[str] | None = None,
    data_ids_by_zone: dict[str, set[str]] | None = None,
    *,
    skip: int = 0,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """Terms that share a table with *term_id*, by any of the three paths of
    :func:`fetch_term_table_pairs`, paged by name. With *zone_ids* both steps
    apply the all-or-nothing rule."""
    related_ids = fetch_related_term_ids(term_id, zone_ids, data_ids_by_zone)
    return fetch_terms_by_ids(related_ids, skip=skip, limit=limit)


def fetch_related_terms_counts(
    zone_ids: list[str] | None = None,
    term_ids: list[str] | None = None,
    data_ids_by_zone: dict[str, set[str]] | None = None,
) -> list[dict[str, Any]]:
    """``[{term_id, count}]``: how many Terms each one shares a table with.

    *term_ids* restricts which Terms get an entry, not what counts as
    related, so a count does not shrink with the page.
    """
    resolved = resolve_accessible_catalog_ids(zone_ids, data_ids_by_zone)
    if term_ids is None:
        term_tables, table_terms = build_term_table_maps(
            fetch_term_table_pairs(zone_ids, resolved)
        )
        wanted = list(term_tables)
    else:
        if not term_ids:
            return []
        own_pairs = fetch_term_table_pairs(zone_ids, resolved, term_ids=term_ids)
        term_tables, _ = build_term_table_maps(own_pairs)
        touched = sorted({r["table_id"] for r in own_pairs})
        _, table_terms = build_term_table_maps(
            fetch_term_table_pairs(zone_ids, resolved, table_ids=touched)
            if touched
            else []
        )
        wanted = term_ids

    result: list[dict[str, Any]] = []
    for term_id in wanted:
        related: set[str] = set()
        for table_id in term_tables.get(term_id, set()):
            related.update(table_terms.get(table_id, set()))
        related.discard(term_id)
        result.append({"term_id": term_id, "count": len(related)})
    return result


# ---------------------------------------------------------------------------
# Term-to-term link paths
# ---------------------------------------------------------------------------

#: Path length ceiling, in **edges**.
_MAX_LINK_PATH_DEPTH = 10

#: Node kind (as carried through the traversal below) to the label the API
#: reports.
_LINK_PATH_LABELS = {
    "term": LABEL_TERM,
    "table": Labels.TABLE,
    "column": Labels.COLUMN,
    "column_attribute": LABEL_COLUMN_ATTRIBUTE,
}

#: Per kind: its label, and each neighbour as ``(column, kind, relationship
#: type)``, read in one statement by comprehensions of one hop each. Every
#: relationship is walked both ways: SEMANTIC_FK too, for the join-table
#: shape where both Terms reach their shared table only through it.
_NEIGHBOURS: dict[str, tuple[str, tuple[tuple[str, str, str, str], ...]]] = {
    "term": (
        "Term",
        (
            ("[(x:Table)-[:REPRESENTS]->(n) | x.id]", "table", REL_REPRESENTS, "a"),
            (
                "[(x:ColumnAttribute)-[:PROPERTY_OF]->(n) | x.id]",
                "column_attribute",
                REL_PROPERTY_OF,
                "b",
            ),
        ),
    ),
    "table": (
        "Table",
        (
            ("[(n)-[:REPRESENTS]->(x:Term) | x.id]", "term", REL_REPRESENTS, "a"),
            ("[(n)-[:CONTAINS]->(x:Column) | x.id]", "column", Edges.CONTAINS, "b"),
        ),
    ),
    "column": (
        "Column",
        (
            ("[(x:Table)-[:CONTAINS]->(n) | x.id]", "table", Edges.CONTAINS, "a"),
            (
                "[(n)-[:HAS_ATTRIBUTE]->(x:ColumnAttribute) | x.id]",
                "column_attribute",
                REL_HAS_ATTRIBUTE,
                "b",
            ),
            (
                "[(n)-[:SEMANTIC_FK]->(x:ColumnAttribute) | x.id]",
                "column_attribute",
                REL_SEMANTIC_FK,
                "c",
            ),
        ),
    ),
    "column_attribute": (
        "ColumnAttribute",
        (
            (
                "[(x:Column)-[:HAS_ATTRIBUTE]->(n) | x.id]",
                "column",
                REL_HAS_ATTRIBUTE,
                "a",
            ),
            (
                "[(x:Column)-[:SEMANTIC_FK]->(n) | x.id]",
                "column",
                REL_SEMANTIC_FK,
                "b",
            ),
            ("[(n)-[:PROPERTY_OF]->(x:Term) | x.id]", "term", REL_PROPERTY_OF, "c"),
        ),
    ),
}


def _expand(
    frontier: dict[str, str], visited: dict[str, Any]
) -> list[tuple[str, str, str, str]]:
    """``(source id, neighbour kind, neighbour id, relationship)`` for every
    edge out of *frontier* (``{id: kind}``) to a node not in *visited*, each
    once, sorted: SQL's order here was the server's, so which of two
    same-length routes won was not reproducible."""
    found: set[tuple[str, str, str, str]] = set()
    by_kind: dict[str, list[str]] = {}
    for node_id, kind in frontier.items():
        by_kind.setdefault(kind, []).append(node_id)
    for kind, ids in by_kind.items():
        label, neighbours = _NEIGHBOURS[kind]
        columns = ", ".join(
            f"{pattern} AS {name}" for pattern, _, _, name in neighbours
        )
        for row in cypher.read_rows(
            f"UNWIND $rows AS id\nMATCH (n:{label} {{id: id}})\nRETURN id, {columns}",
            sorted(ids),
        ):
            for _, neighbour_kind, relationship, name in neighbours:
                for neighbour in row[name]:
                    if neighbour not in visited:
                        found.add((row["id"], neighbour_kind, neighbour, relationship))
    return sorted(found)


def _link_path_bfs(anchor_id: str, dest_id: str) -> list[dict[str, Any]] | None:
    """Shortest Term-to-Term path as a node list, or ``None`` when there is
    none within :data:`_MAX_LINK_PATH_DEPTH` edges.

    Level-at-a-time BFS with one visited set, which bounds the work by the
    reachable component. Each entry is ``{id, kind, relationship}``, the
    relationship walked to reach the node, ``None`` on the anchor. Of two
    edges into one node in a level, the first in :func:`_expand`'s order wins.
    """
    visited: dict[str, tuple[str, str | None, str | None]] = {
        anchor_id: ("term", None, None)
    }
    frontier = {anchor_id: "term"}

    for _ in range(_MAX_LINK_PATH_DEPTH):
        if not frontier:
            return None
        next_frontier: dict[str, str] = {}
        for source, kind, node, relationship in _expand(frontier, visited):
            if node in visited:
                continue
            visited[node] = (kind, source, relationship)
            next_frontier[node] = kind
            if node == dest_id:
                path: list[dict[str, Any]] = []
                current: str | None = node
                while current is not None:
                    kind, parent, walked = visited[current]
                    path.append({"id": current, "kind": kind, "relationship": walked})
                    current = parent
                path.reverse()
                return path
        frontier = next_frontier

    logger.warning(
        "find_term_link_path: gave up after %s levels for %s -> %s",
        _MAX_LINK_PATH_DEPTH,
        anchor_id,
        dest_id,
    )
    return None


def _name_link_path_nodes(path: list[dict[str, Any]]) -> dict[str, str]:
    """``node id -> name`` for every node on the path, one read per kind."""
    names: dict[str, str] = {}
    for kind, (label, _) in _NEIGHBOURS.items():
        ids = [node["id"] for node in path if node["kind"] == kind]
        if not ids:
            continue
        names.update(
            {
                row["id"]: row["name"]
                for row in cypher.read_rows(
                    f"UNWIND $rows AS id\nMATCH (n:{label} {{id: id}})\n"
                    "RETURN n.id AS id, n.name AS name",
                    ids,
                )
            }
        )
    return names


def _enrich_catalog_path_nodes(path_nodes: list[dict[str, Any]]) -> None:
    """Attach catalog ids and names onto each Table and Column node, in
    place: a Table's database and schema, a Column's table, schema and
    database. Best-effort: a failed lookup leaves the nodes as they were."""
    table_ids = list(
        {n["id"] for n in path_nodes if n.get("label") == Labels.TABLE and n.get("id")}
    )
    if table_ids:
        try:
            rows = cypher.read_rows(
                "UNWIND $rows AS table_id\n"
                "MATCH (x:Table {id: table_id})\n"
                f"{_TABLE_PARENTS}"
                "RETURN table_id, d.id AS database_id, d.name AS database_name,\n"
                "  s.id AS schema_id, s.name AS schema_name",
                table_ids,
            )
        except Exception:
            logger.warning(
                "find_term_link_path: table catalog lookup failed for %s",
                table_ids,
                exc_info=True,
            )
            rows = []
        by_table_id = {row["table_id"]: row for row in rows}
        for node in path_nodes:
            if node.get("label") != Labels.TABLE:
                continue
            info = by_table_id.get(node["id"])
            if info is not None:
                node["database_id"] = info["database_id"]
                node["database_name"] = info["database_name"]
                node["schema_id"] = info["schema_id"]
                node["schema_name"] = info["schema_name"]

    column_ids = list(
        {n["id"] for n in path_nodes if n.get("label") == Labels.COLUMN and n.get("id")}
    )
    if column_ids:
        contexts = fetch_col_table_contexts(column_ids)
        for node in path_nodes:
            if node.get("label") != Labels.COLUMN:
                continue
            info = contexts.get(node["id"])
            if info is not None:
                node.update(
                    {
                        key: info.get(key)
                        for key in (
                            "table_id",
                            "table_name",
                            "database_id",
                            "database_name",
                            "schema_id",
                            "schema_name",
                        )
                    }
                )


def find_term_link_path(term_a_id: str, term_b_id: str) -> list[dict[str, Any]]:
    """The shortest semantic path from one Term to another, as ordered hops
    ``[{relationship, source: {id, name, label, ...}, target: {...}}]``.

    Walks REPRESENTS, CONTAINS (table to column), HAS_ATTRIBUTE, SEMANTIC_FK
    and PROPERTY_OF (column attribute to Term), each either way. Of several
    shortest paths, the one :func:`_expand`'s order reaches first. ``[]``
    when the ids are equal, a Term is missing, nothing connects them, or the
    read fails; a missing binding raises
    :class:`~auto_ontology.store.context.GraphContextError`.
    """
    if not term_a_id or not term_b_id or term_a_id == term_b_id:
        return []

    try:
        path = _link_path_bfs(term_a_id, term_b_id)
    except GraphContextError:
        raise
    except Exception:
        logger.warning(
            "find_term_link_path: query failed for %s -> %s",
            term_a_id,
            term_b_id,
            exc_info=True,
        )
        return []
    if not path or len(path) < 2:
        return []

    names = _name_link_path_nodes(path)
    nodes = [
        {
            "id": node["id"],
            "name": names.get(node["id"], ""),
            "label": _LINK_PATH_LABELS[node["kind"]],
        }
        for node in path
    ]
    _enrich_catalog_path_nodes(nodes)
    return [
        {
            "relationship": path[index + 1]["relationship"],
            "source": nodes[index],
            "target": nodes[index + 1],
        }
        for index in range(len(nodes) - 1)
    ]
