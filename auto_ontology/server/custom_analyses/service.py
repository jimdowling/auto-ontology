# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Data Access Layer — CustomAnalysis write orchestration.

All direct store access lives in auto_ontology/dal/custom_analyses.py.
This module only keeps orchestration: SQL validation, node
persistence, and VDB embedding — the three concerns that can't be
cleanly separated into a pure-graph layer.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

from auto_ontology.catalog.store.queries import add_query
from auto_ontology.catalog.model import CatalogNode
from auto_ontology.catalog.constants import (
    Labels,
    Props,
)
from auto_ontology.dal.custom_analyses import (
    CustomAnalysisNameConflict,
    CustomAnalysisSqlConflict,
    CustomAnalysisSqlError,
    count_custom_analyses,
    delete_custom_analysis_node,
    detach_existing_sql_edges,
    find_analysis_by_name,
    find_analysis_by_sql,
    get_custom_analysis_by_id,
    list_custom_analyses,
)
from auto_ontology.server import graph_binding
from auto_ontology.server.sql_utils import get_dialects, get_schemas, validate_sql
from auto_ontology.vectors import bound as bound_vectors
from auto_ontology.vectors import render

if TYPE_CHECKING:
    pass

logger = logging.getLogger(__name__)

__all__ = [
    "CustomAnalysisNameConflict",
    "CustomAnalysisSqlConflict",
    "CustomAnalysisSqlError",
    "count_custom_analyses",
    "list_custom_analyses",
    "validate_custom_analysis_sql",
    "create_custom_analysis",
    "update_custom_analysis",
    "delete_custom_analysis",
]


# ---------------------------------------------------------------------------
# Validation API
# ---------------------------------------------------------------------------


def validate_custom_analysis_sql(sql: str) -> dict[str, Any]:
    """Validate a SQL expression against the full catalog.

    Does not persist anything — used by the "Validate SQL" step before a
    CustomAnalysis is created or updated.

    Raises :class:`CustomAnalysisSqlError` when the SQL can't be resolved.
    """
    validate_sql(sql, get_dialects(), get_schemas())
    return {"valid": True, "sql": sql}


# ---------------------------------------------------------------------------
# Write helpers (private)
# ---------------------------------------------------------------------------


def _refresh_vector(analysis_id: str) -> None:
    """Once the write is accepted, the analysis's vector is refreshed, or
    deleted when the analysis is gone."""
    graph_binding.after_commit(
        lambda: bound_vectors.refresh({render.CUSTOM_ANALYSIS: [analysis_id]})
    )


def _persist_analysis_with_sql(
    analysis_node: CatalogNode,
    sql: str,
    query_obj: Any,
) -> dict[str, Any]:
    """Link a pre-parsed ``query_obj`` to ``analysis_node`` via HAS_SQL."""
    query_obj.sql_node.match_props = {"sql_full_query": sql}

    edge_props = {Props.ANALYSIS_ID: analysis_node.get_id()}
    query_obj.edges.append((analysis_node, query_obj.sql_node, edge_props))

    add_query(query_obj.get_edges())

    props = analysis_node.get_properties()
    return {
        "id": analysis_node.get_id(),
        "name": props["name"],
        "description": props["description"],
        "sql": sql,
    }


# ---------------------------------------------------------------------------
# Write API
# ---------------------------------------------------------------------------


def create_custom_analysis(
    name: str,
    description: str,
    sql: str,
    *,
    embed: bool = True,
) -> dict[str, Any]:
    """Create a fresh ``CustomAnalysis`` linked to its ``Sql`` node.

    Raises :class:`CustomAnalysisNameConflict` when ``name`` is already used.
    Raises :class:`CustomAnalysisSqlConflict` when ``sql`` is already attached.
    Raises :class:`CustomAnalysisSqlError` when the SQL can't be resolved.
    Returns ``{id, name, description, sql}``.

    *embed* exists for bulk loaders, and defaults to the interactive
    behaviour. Embedding is an effect of the write
    (:func:`~auto_ontology.server.graph_binding.after_commit`), right when a
    user creates one analysis -- it has to be searchable when the request
    returns. It is wrong when a
    seeder creates nineteen: each embed is its own network round trip, so the
    load costs one latency per analysis (~2s each, ~40s for nineteen)
    regardless of how little work the database does.

    Passing ``embed=False`` makes the caller responsible for the vectors,
    which :func:`auto_ontology.vectors.bound.refresh` brings up to date for
    the whole set in one pass.
    """
    name_conflict = find_analysis_by_name(name, exclude_id=None)
    if name_conflict is not None:
        raise CustomAnalysisNameConflict(
            f"another CustomAnalysis already uses name {name!r} "
            f"(id={name_conflict['id']!r})",
        )

    sql_conflict = find_analysis_by_sql(sql, exclude_id=None)
    if sql_conflict is not None:
        raise CustomAnalysisSqlConflict(
            f"this SQL is already used by CustomAnalysis {sql_conflict['name']!r} "
            f"(id={sql_conflict['id']!r})",
        )

    query_obj = validate_sql(sql, get_dialects(), get_schemas())
    analysis_node = CatalogNode(
        name=name,
        label=Labels.CUSTOM_ANALYSIS,
        props={"name": name, "description": description},
        match_props={"name": name},
    )

    row = _persist_analysis_with_sql(analysis_node, sql, query_obj)

    if embed:
        _refresh_vector(row["id"])

    return row


def update_custom_analysis(
    analysis_id: str,
    name: str,
    description: str,
    sql: str,
) -> dict[str, Any] | None:
    """Replace name/description/sql of an existing ``CustomAnalysis`` by id.

    Returns the updated row or ``None`` when no analysis with ``analysis_id`` exists.
    Raises :class:`CustomAnalysisNameConflict`, :class:`CustomAnalysisSqlConflict`,
    or :class:`CustomAnalysisSqlError` on constraint violations.
    """
    if get_custom_analysis_by_id(analysis_id) is None:
        return None

    name_conflict = find_analysis_by_name(name, exclude_id=analysis_id)
    if name_conflict is not None:
        raise CustomAnalysisNameConflict(
            f"another CustomAnalysis already uses name {name!r} "
            f"(id={name_conflict['id']!r})",
        )

    sql_conflict = find_analysis_by_sql(sql, exclude_id=analysis_id)
    if sql_conflict is not None:
        raise CustomAnalysisSqlConflict(
            f"this SQL is already used by CustomAnalysis {sql_conflict['name']!r} "
            f"(id={sql_conflict['id']!r})",
        )

    # Validate BEFORE touching the graph so a parse failure can't orphan
    # the analysis from its Sql node.
    query_obj = validate_sql(sql, get_dialects(), get_schemas())

    detach_existing_sql_edges(analysis_id)

    analysis_node = CatalogNode(
        name=name,
        label=Labels.CUSTOM_ANALYSIS,
        props={"name": name, "description": description},
        match_props={"id": analysis_id},
        existing_id=analysis_id,
        override_existing_props={"name": name, "description": description},
    )

    row = _persist_analysis_with_sql(analysis_node, sql, query_obj)
    _refresh_vector(analysis_id)
    return row


def delete_custom_analysis(analysis_id: str) -> dict[str, str] | None:
    """Remove a CustomAnalysis, its Sql node, and its VDB embedding.

    Returns ``{"id": analysis_id}`` on success, or ``None`` when not found.
    """
    if get_custom_analysis_by_id(analysis_id) is None:
        return None

    delete_custom_analysis_node(analysis_id)
    _refresh_vector(analysis_id)
    return {"id": analysis_id}
