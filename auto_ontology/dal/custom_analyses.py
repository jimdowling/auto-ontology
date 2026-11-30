# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``CustomAnalysis`` reads and writes on the relate store.

A CustomAnalysis is a person's named SQL statement, which it has by
``HAS_SQL``, or a question the ontology suggested (``origin`` suggested),
which carries the semantic-layer query that answers it in
``structured_query`` and has no statement. A suggestion is ``suggested`` until
a member certifies or rejects it; a rejected one is kept so that it is never
suggested again, and no list of analyses shows it.

The zone rule is SqlAttribute's all-or-nothing one: the analysis's SQL text is
returned to the caller, so one that reads a table outside the zones would
disclose that table.

Creating and editing an analysis goes through ``add_query``
(:mod:`auto_ontology.catalog.store.queries`), which writes the
analysis, its statement and the tables and columns the statement reads.

The reads that feed retrieval answer empty, or ``True`` for
:func:`custom_analysis_exists`, when the store fails, as on RonDB; one called
with no graph bound still raises
:class:`~auto_ontology.store.context.GraphContextError`: that is a thread
started without ``carry()``, a programming error.
"""

from __future__ import annotations

import logging
from collections.abc import Collection, Mapping
from typing import TYPE_CHECKING, Any

from auto_ontology.dal.schema import (
    ANALYSIS_STATE_CERTIFIED,
    ANALYSIS_STATE_REJECTED,
    ANALYSIS_STATE_SUGGESTED,
    ANALYSIS_SUGGESTED,
)
from auto_ontology.dal.sql_attributes import _sql_text, _tables_read_by
from auto_ontology.dal.users import resolve_accessible_catalog_ids
from auto_ontology.server.sql_utils import SqlParseError
from auto_ontology.store import cypher, graph_schema
from auto_ontology.store.context import GraphContextError, graph_transaction

if TYPE_CHECKING:
    from auto_ontology.utils.embedding import EmbedParams
    from auto_ontology.vdb.feature_group import FeatureGroupVDB

logger = logging.getLogger(__name__)

_LABEL = graph_schema.CUSTOM_ANALYSIS
_MODEL = graph_schema.node(_LABEL)
_structured_query = _MODEL.property("structured_query").decode


class CustomAnalysisNameConflict(Exception):
    """Raised when a write would collide with another CustomAnalysis name."""


class CustomAnalysisSqlConflict(Exception):
    """Raised when the submitted SQL is already linked to a different analysis."""


class CustomAnalysisSqlError(SqlParseError):
    """Raised when the SQL can't be parsed against the current catalog."""


# ---------------------------------------------------------------------------
# Shared traversal
# ---------------------------------------------------------------------------

#: The analysis ``ca`` has a statement.
_HAS_SQL = "EXISTS { MATCH (ca)-[:HAS_SQL]->(:Sql) }"
#: The statements of ``ca`` as ``[id, text]`` pairs.
_STATEMENTS = "[(ca)-[:HAS_SQL]->(s:Sql) | [s.id, s.sql_full_query]]"


def listed(variable: str) -> str:
    """Cypher that holds for the CustomAnalysis bound to *variable* when a
    list of analyses shows it to every role: it has a statement or a
    structured query, and is not a rejected suggestion.

    The project's copy holds the analyses it admits
    (:data:`auto_ontology.store.allowlist.ALLOWLIST`), so the copy holds what
    ``GET /api/custom-analyses`` returns to a reader: a change here bumps
    :data:`~auto_ontology.store.allowlist.POLICY_VERSION`.
    """
    return (
        f"(EXISTS {{ MATCH ({variable})-[:HAS_SQL]->(:Sql) }}"
        f" OR {variable}.structured_query IS NOT NULL)"
        f" AND {variable}.state <> '{ANALYSIS_STATE_REJECTED}'"
    )


def _matching(
    zone_ids: list[str] | None, search: str | None
) -> tuple[str, dict[str, Any]]:
    """The ``WHERE`` on ``ca`` of every read of the visible analysis set, and
    its parameters: what :func:`listed` admits, no table outside *zone_ids*,
    a name containing *search* in any case.

    One function, so :func:`list_custom_analyses` and
    :func:`count_custom_analyses` cannot disagree about what matches.
    """
    conditions = [listed("ca")]
    parameters: dict[str, Any] = {}
    resolved = resolve_accessible_catalog_ids(zone_ids)
    if resolved is not None:
        conditions.append(
            "NOT EXISTS { MATCH (ca)-[:HAS_SQL]->(:Sql)-[:SQL]->(x:Table)"
            " WHERE NOT x.id IN $scope_table_ids }"
        )
        parameters["scope_table_ids"] = sorted(resolved["table_ids"])
    if search and search.strip():
        # A literal substring in any case, as the escaped ILIKE was.
        conditions.append("toLower(ca.name) CONTAINS toLower($search)")
        parameters["search"] = search.strip()
    return f"WHERE {' AND '.join(conditions)}\n", parameters


# ---------------------------------------------------------------------------
# Reads
# ---------------------------------------------------------------------------


def list_custom_analyses(
    zone_ids: list[str] | None = None,
    *,
    search: str | None = None,
    skip: int = 0,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """Analyses as ``{id, name, description, sql, origin, state,
    structured_query}``, rejected suggestions left out; a suggestion's
    ``sql`` is ``None``.

    *zone_ids* is an authorization boundary: an analysis reading one table
    outside it is left out. ``None`` returns everything, for admin callers.
    *search* keeps the names containing it in any case. By name in lower case
    then id; *skip* and *limit* select a window of that order. Pair with
    :func:`count_custom_analyses` for the total.
    """
    where, parameters = _matching(zone_ids, search)
    order, paging = cypher.page(["toLower(ca.name)"], "ca.id", skip=skip, limit=limit)
    rows = cypher.read(
        f"MATCH (ca:CustomAnalysis)\n{where}"
        "RETURN ca.id AS id, ca.name AS name, ca.description AS description,\n"
        f"  {_STATEMENTS} AS statements, ca.origin AS origin, ca.state AS state,\n"
        "  ca.structured_query AS structured_query\n"
        f"{order}",
        **parameters,
        **paging,
    )
    return [
        {
            "id": row["id"],
            "name": row["name"],
            "description": row["description"],
            "sql": _sql_text(row["statements"]),
            "origin": row["origin"],
            "state": row["state"],
            "structured_query": _structured_query(row["structured_query"]),
        }
        for row in rows
    ]


def count_custom_analyses(
    zone_ids: list[str] | None = None,
    *,
    search: str | None = None,
) -> int:
    """The unpaged size of :func:`list_custom_analyses`, from the same filter."""
    where, parameters = _matching(zone_ids, search)
    rows = cypher.read(
        f"MATCH (ca:CustomAnalysis)\n{where}RETURN count(ca) AS total", **parameters
    )
    return int(rows[0]["total"]) if rows else 0


def find_analysis_by_name(
    name: str,
    exclude_id: str | None,
) -> dict[str, str] | None:
    """Another analysis named exactly *name*, or ``None``."""
    rows = cypher.read(
        "MATCH (ca:CustomAnalysis {name: $name})\n"
        "WHERE $exclude_id IS NULL OR ca.id <> $exclude_id\n"
        "RETURN ca.id AS id, ca.name AS name ORDER BY id LIMIT 1",
        name=name,
        exclude_id=exclude_id,
    )
    return {"id": rows[0]["id"], "name": rows[0]["name"]} if rows else None


def find_analysis_by_sql(
    sql: str,
    exclude_id: str | None,
) -> dict[str, str] | None:
    """Another analysis with a statement of exactly this text, the lowest id
    of several, or ``None``. Exact text, unlike ``find_attr_by_expression``."""
    rows = cypher.read(
        "MATCH (q:Sql {sql_hash: $sql_hash})\n"
        "MATCH (ca:CustomAnalysis)-[:HAS_SQL]->(q)\n"
        "WHERE q.sql_full_query = $sql AND ($exclude_id IS NULL OR ca.id <> $exclude_id)\n"
        "RETURN ca.id AS id, ca.name AS name ORDER BY id LIMIT 1",
        sql_hash=graph_schema.md5_hex(sql),
        sql=sql,
        exclude_id=exclude_id,
    )
    return {"id": rows[0]["id"], "name": rows[0]["name"]} if rows else None


def get_custom_analysis_by_id(analysis_id: str) -> str | None:
    """The analysis id if it exists, else ``None``."""
    rows = cypher.read(
        "MATCH (ca:CustomAnalysis {id: $id}) RETURN ca.id AS id", id=analysis_id
    )
    return rows[0]["id"] if rows else None


def fetch_custom_analyses() -> list[dict[str, str]]:
    """Analyses with a statement as domain rules, by name: ``{name,
    description}``, where ``description`` is the description and the SQL
    joined by a newline. An analysis with neither, or with no name, is left
    out.

    Returns ``[]`` on failure: missing domain rules degrade a prompt, a raised
    exception loses the request.
    """
    try:
        rows = cypher.read(
            "MATCH (ca:CustomAnalysis)\n"
            f"WHERE {_HAS_SQL}\n"
            "RETURN ca.name AS name, ca.description AS description,\n"
            f"  {_STATEMENTS} AS statements\n"
            "ORDER BY name, ca.id"
        )
    except GraphContextError:
        raise
    except Exception as exc:  # noqa: BLE001
        logger.warning("Failed to fetch custom analyses: %s", exc)
        return []

    rules: list[dict[str, str]] = []
    for row in rows:
        if not row["name"]:
            continue
        parts = []
        if row["description"]:
            parts.append(row["description"])
        sql_code = _sql_text(row["statements"])
        if sql_code:
            parts.append(f"SQL: {sql_code}")
        if parts:
            rules.append({"name": row["name"], "description": "\n".join(parts)})
    logger.info("Fetched %d custom analyses as domain rules", len(rules))
    return rules


def fetch_custom_analyses_with_sql(analysis_ids: list[str]) -> list[dict[str, str]]:
    """``{id, name, description, sql}`` per analysis, by id, values stripped.

    An analysis with no statement still comes back, with ``sql`` empty: the
    caller asked for it by id. Returns ``[]`` on failure.
    """
    if not analysis_ids:
        return []
    try:
        rows = cypher.read_rows(
            "UNWIND $rows AS analysis_id\n"
            "MATCH (ca:CustomAnalysis {id: analysis_id})\n"
            "RETURN ca.id AS id, ca.name AS name, ca.description AS description,\n"
            f"  {_STATEMENTS} AS statements",
            list(dict.fromkeys(analysis_ids)),
        )
    except GraphContextError:
        raise
    except Exception:
        logger.warning("fetch_custom_analyses_with_sql: query failed", exc_info=True)
        return []

    return [
        {
            "id": row["id"] or "",
            "name": (row["name"] or "").strip(),
            "description": (row["description"] or "").strip(),
            "sql": (_sql_text(row["statements"]) or "").strip(),
        }
        for row in sorted(rows, key=lambda row: row["id"])
    ]


def fetch_tables_from_custom_analyses(analysis_ids: list[str]) -> list[dict[str, Any]]:
    """The tables these analyses' statements read, with their columns, by
    table id. Returns ``[]`` on failure."""
    if not analysis_ids:
        return []
    try:
        return _tables_read_by(_LABEL, analysis_ids)
    except GraphContextError:
        raise
    except Exception:
        logger.warning("fetch_tables_from_custom_analyses: query failed", exc_info=True)
        return []


def custom_analysis_exists(database_name: str | None = None) -> bool:
    """Is there at least one custom analysis, optionally in *database_name*?

    With *database_name*: one whose statement reads a table of that database,
    or a certified suggestion asked of it. **Fails open**: a failed probe
    returns ``True``.
    """
    try:
        if not database_name:
            return bool(cypher.read("MATCH (ca:CustomAnalysis) RETURN 1 AS n LIMIT 1"))
        schema_ids = [
            row["id"]
            for row in cypher.read(
                "MATCH (d:Database {name: $database_name})\n"
                "MATCH (d)-[:CONTAINS]->(s:Schema)\n"
                "RETURN s.id AS id",
                database_name=database_name,
            )
        ]
        # A table keeps its schema's id: the probe needs no hop past it.
        found = schema_ids and cypher.read(
            "MATCH (ca:CustomAnalysis)\n"
            "MATCH (ca)-[:HAS_SQL]->(:Sql)-[:SQL]->(x:Table)\n"
            "WHERE x.schema_id IN $schema_ids\n"
            "RETURN 1 AS n LIMIT 1",
            schema_ids=schema_ids,
        )
        if found:
            return True
        return bool(list_suggestions(database_name, states=[ANALYSIS_STATE_CERTIFIED]))
    except GraphContextError:
        raise
    except Exception:
        logger.warning("custom_analysis_exists: query failed", exc_info=True)
        return True


# ---------------------------------------------------------------------------
# Writes
# ---------------------------------------------------------------------------


def detach_existing_sql_edges(analysis_id: str) -> None:
    """Delete the analysis's ``HAS_SQL`` relationships; the statements stay."""
    cypher.write(
        "MATCH (ca:CustomAnalysis {id: $id})\nMATCH (ca)-[r:HAS_SQL]->(:Sql)\nDELETE r",
        id=analysis_id,
    )


def delete_custom_analysis_node(analysis_id: str) -> None:
    """Delete the analysis **and the statements it has**, with every
    relationship of both, as one unit.

    A statement goes whoever else has it: the query history's ``SQL``
    relationships and another owner's ``HAS_SQL`` go with it, as the SQL
    cascade took them. A reset or an import deletes analyses and keeps their
    statements: that is why the statement is not owned in the graph schema.
    """
    with graph_transaction():
        sql_ids = [
            row["id"]
            for row in cypher.read(
                "MATCH (ca:CustomAnalysis {id: $id})\n"
                "MATCH (ca)-[:HAS_SQL]->(q:Sql)\n"
                "RETURN q.id AS id",
                id=analysis_id,
            )
        ]
        cypher.delete_nodes(_LABEL, [analysis_id])
        if sql_ids:
            cypher.delete_nodes(graph_schema.SQL, sql_ids)


# ---------------------------------------------------------------------------
# Embedding
# ---------------------------------------------------------------------------


def _semantic_query_text(query: Mapping[str, Any]) -> str:
    text = "metrics " + ", ".join(query.get("metrics") or [])
    if query.get("group_by"):
        text += " by " + ", ".join(query["group_by"])
    if query.get("where"):
        text += " where " + " and ".join(query["where"])
    if query.get("order_by"):
        text += " order by " + ", ".join(query["order_by"])
    if query.get("limit") is not None:
        text += f" limit {query['limit']}"
    return text


def _custom_analysis_docs(analysis_id: str | None) -> list[dict[str, Any]]:
    """Embedding-ready docs, by id: the analyses with a statement, and the
    certified suggestions, with their semantic-layer query in place of SQL.

    The text is what gets embedded, so its separators and the order of its
    parts are fixed; a blank description is left out.
    """
    anchor = (
        "MATCH (ca:CustomAnalysis)\n"
        if analysis_id is None
        else "MATCH (ca:CustomAnalysis {id: $id})\n"
    )
    rows = cypher.read(
        f"{anchor}"
        f"WHERE {_HAS_SQL}\n"
        "  OR (ca.structured_query IS NOT NULL AND ca.state = $certified)\n"
        "RETURN ca.id AS id, ca.name AS name, ca.description AS description,\n"
        f"  {_STATEMENTS} AS statements, ca.structured_query AS structured_query\n"
        "ORDER BY id",
        id=analysis_id,
        certified=ANALYSIS_STATE_CERTIFIED,
    )
    docs: list[dict[str, Any]] = []
    for row in rows:
        description = row["description"]
        text = f"custom_analysis: {row['name']}"
        if description is not None and str(description).strip():
            text += f", description: {description}"
        sql = _sql_text(row["statements"])
        query = _structured_query(row["structured_query"])
        if sql is not None:
            text += f", sql: {sql}"
        elif query:
            text += f", semantic_query: {_semantic_query_text(query)}"
        docs.append(
            {
                "text": text,
                "name": row["name"],
                "label": "CustomAnalysis",
                "id": row["id"],
            }
        )
    return docs


def embed_custom_analyses(
    embed_params: "EmbedParams",
    vdb: "FeatureGroupVDB",
    analysis_id: str | None = None,
    database_name: str | None = None,
) -> None:
    """Embed CustomAnalysis docs and append them to *vdb*."""
    from auto_ontology.utils.embedding import embed_rows_into_vdb

    docs = _custom_analysis_docs(analysis_id)
    if not docs:
        logger.info(
            "No CustomAnalysis rows found for analysis_id=%r; skipping VDB upsert.",
            analysis_id,
        )
        return

    rows = []
    for item in docs:
        node_id = item.get("id")
        # A stored row key, not a reference to the store.
        path = (
            f"auto_ontology:{node_id}"
            if node_id is not None
            else "auto_ontology:unknown"
        )
        tabular_fields = {
            "id": node_id,
            "label": item.get("label", ""),
            "name": item.get("name", ""),
            "source_path": path,
            "database_name": database_name,
        }
        rows.append(
            {
                "text": (item.get("text") or "").strip(),
                "path": path,
                "page_number": -1,
                "metadata": {
                    **tabular_fields,
                    "content_metadata": dict(tabular_fields),
                },
            }
        )
    embed_rows_into_vdb(rows, embed_params, vdb, what="CustomAnalysis")


def fetch_database_name_for_analysis(analysis_id: str) -> str | None:
    """The database whose tables the analysis's statements read, or ``None``.
    Of several, the first by name: the column it feeds holds one."""
    rows = cypher.read(
        "MATCH (ca:CustomAnalysis {id: $id})\n"
        "MATCH (ca)-[:HAS_SQL]->(:Sql)-[:SQL]->(x:Table)\n"
        "MATCH (s:Schema)-[:CONTAINS]->(x)\n"
        "MATCH (d:Database)-[:CONTAINS]->(s)\n"
        "RETURN DISTINCT d.name AS name ORDER BY name LIMIT 1",
        id=analysis_id,
    )
    return str(rows[0]["name"]) if rows else None


# ---------------------------------------------------------------------------
# Suggestions
# ---------------------------------------------------------------------------

_SUGGESTION_FIELDS = (
    "ca.id AS id, ca.name AS name, ca.description AS description,\n"
    "  ca.origin AS origin, ca.state AS state,\n"
    "  ca.structured_query AS structured_query"
)


def _suggestion(row: dict[str, Any]) -> dict[str, Any]:
    return {**row, "structured_query": _structured_query(row["structured_query"])}


def list_suggestions(
    database_name: str | None = None,
    *,
    states: Collection[str] | None = None,
) -> list[dict[str, Any]]:
    """The suggested analyses, in every state unless *states* narrows them,
    as ``{id, name, description, origin, state, structured_query}``.

    *database_name* keeps those asked of that database, which their
    ``structured_query`` names. By name in lower case, then id.
    """
    parameters: dict[str, Any] = {"suggested": ANALYSIS_SUGGESTED}
    where = "WHERE ca.structured_query IS NOT NULL"
    if states is not None:
        where += " AND ca.state IN $states"
        parameters["states"] = list(states)
    rows = cypher.read(
        "MATCH (ca:CustomAnalysis {origin: $suggested})\n"
        f"{where}\n"
        f"RETURN {_SUGGESTION_FIELDS}\n"
        "ORDER BY toLower(name), id",
        **parameters,
    )
    return [
        found
        for found in (_suggestion(row) for row in rows)
        if database_name is None
        or (found["structured_query"] or {}).get("database") == database_name
    ]


def get_suggestion(analysis_id: str) -> dict[str, Any] | None:
    """One suggested analysis as :func:`list_suggestions` returns it, or
    ``None`` when *analysis_id* is no suggestion."""
    rows = cypher.read(
        "MATCH (ca:CustomAnalysis {id: $id})\n"
        "WHERE ca.origin = $suggested AND ca.structured_query IS NOT NULL\n"
        f"RETURN {_SUGGESTION_FIELDS}",
        id=analysis_id,
        suggested=ANALYSIS_SUGGESTED,
    )
    return _suggestion(rows[0]) if rows else None


def insert_suggestion(
    name: str,
    description: str | None,
    structured_query: Mapping[str, Any],
) -> dict[str, Any]:
    """Store a suggested analysis in state ``suggested``; returns it as
    :func:`list_suggestions` does. Stamped as the caller's binding and source
    block say: the model's or the query history's.

    Raises :class:`CustomAnalysisNameConflict` when *name* is taken, and
    ``relate.IntegrityError`` when another writer took it since the check.
    """
    if find_analysis_by_name(name, exclude_id=None) is not None:
        raise CustomAnalysisNameConflict(
            f"another CustomAnalysis already uses name {name!r}"
        )
    props = _MODEL.created(
        {
            "name": name,
            "description": description,
            "origin": ANALYSIS_SUGGESTED,
            "state": ANALYSIS_STATE_SUGGESTED,
            "structured_query": dict(structured_query),
        }
    )
    rows = cypher.write(
        f"CREATE (ca:CustomAnalysis) SET ca = $props SET ca += $prov\n"
        f"RETURN {_SUGGESTION_FIELDS}",
        props=props,
    )
    return _suggestion(rows[0])


def set_suggestion_state(analysis_id: str, state: str) -> dict[str, Any] | None:
    """Move a suggested analysis to *state* and return it, or ``None`` when
    *analysis_id* is no suggestion. Raises ``ValueError`` for a state that is
    not one of the three."""
    if state not in graph_schema.ANALYSIS_STATES:
        raise ValueError(f"no analysis state {state!r}")
    with graph_transaction():
        if get_suggestion(analysis_id) is None:
            return None
        cypher.write(
            "MATCH (ca:CustomAnalysis {id: $id})\n"
            + cypher.changing("ca", "SET ca.state = $state"),
            id=analysis_id,
            state=state,
        )
        return get_suggestion(analysis_id)
