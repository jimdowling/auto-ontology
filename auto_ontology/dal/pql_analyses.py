# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``PqlAnalysis`` reads and writes on the relate store: the predictive twin
of CustomAnalysis.

A PqlAnalysis is a verified natural-language question paired with a KumoRFM
PQL query. PQL resolves its tables against the prediction graph at predict
time, so the PQL text is a property and the node has no relationship. These
are kept out of text-to-SQL retrieval; they are embedded and retrieved only as
few-shot examples for PQL generation.

:func:`fetch_pql_analyses_by_ids` answers empty when the store fails, as on
RonDB, and raises :class:`~auto_ontology.store.context.GraphContextError`
when no graph is bound: a programming error.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

from auto_ontology.semantic.constants import LABEL_PQL_ANALYSIS
from auto_ontology.store import cypher, graph_schema
from auto_ontology.store.context import GraphContextError

if TYPE_CHECKING:
    from auto_ontology.utils.embedding import EmbedParams
    from auto_ontology.vdb.feature_group import FeatureGroupVDB

logger = logging.getLogger(__name__)

_LABEL = LABEL_PQL_ANALYSIS
_MODEL = graph_schema.node(graph_schema.PQL_ANALYSIS)

_FIELDS = "p.id AS id, p.name AS name, p.description AS description, p.pql AS pql"


class PqlAnalysisNameConflict(Exception):
    """Raised when a write would collide with another PqlAnalysis name."""


class PqlAnalysisPqlConflict(Exception):
    """Raised when the submitted PQL is already linked to a different analysis."""


# ---------------------------------------------------------------------------
# Reads
# ---------------------------------------------------------------------------


def _matching(search: str | None) -> tuple[str, dict[str, Any]]:
    """The ``WHERE`` on ``p`` for *search*, a name containing it in any case,
    or nothing when there is none: one function, so the list and its count
    cannot disagree."""
    if not search or not search.strip():
        return "", {}
    return "WHERE toLower(p.name) CONTAINS toLower($search)\n", {
        "search": search.strip()
    }


def list_pql_analyses(
    *,
    search: str | None = None,
    skip: int = 0,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """PqlAnalyses as ``{id, name, description, pql}``, by name in lower case
    then id; *search* keeps the names containing it in any case, *skip* and
    *limit* select a window of that order. Pair with
    :func:`count_pql_analyses` for the total."""
    where, parameters = _matching(search)
    order, paging = cypher.page(["toLower(p.name)"], "p.id", skip=skip, limit=limit)
    return cypher.read(
        f"MATCH (p:PqlAnalysis)\n{where}RETURN {_FIELDS}\n{order}",
        **parameters,
        **paging,
    )


def count_pql_analyses(*, search: str | None = None) -> int:
    """The unpaged size of :func:`list_pql_analyses`, from the same filter."""
    where, parameters = _matching(search)
    rows = cypher.read(
        f"MATCH (p:PqlAnalysis)\n{where}RETURN count(p) AS total", **parameters
    )
    return int(rows[0]["total"]) if rows else 0


def _find_conflict(
    prop: str, value: str, exclude_id: str | None
) -> dict[str, str] | None:
    """Another analysis whose *prop* is exactly *value*, the lowest id of
    several, or ``None``. *exclude_id* is the analysis being edited."""
    rows = cypher.read(
        f"MATCH (p:PqlAnalysis {{{prop}: $value}})\n"
        "WHERE $exclude_id IS NULL OR p.id <> $exclude_id\n"
        "RETURN p.id AS id, p.name AS name ORDER BY id LIMIT 1",
        value=value,
        exclude_id=exclude_id,
    )
    return {"id": rows[0]["id"], "name": rows[0]["name"]} if rows else None


def find_pql_analysis_by_name(
    name: str,
    exclude_id: str | None,
) -> dict[str, str] | None:
    return _find_conflict("name", name, exclude_id)


def find_pql_analysis_by_pql(
    pql: str,
    exclude_id: str | None,
) -> dict[str, str] | None:
    return _find_conflict("pql", pql, exclude_id)


def get_pql_analysis_by_id(analysis_id: str) -> str | None:
    """The analysis id if it exists, else ``None``."""
    rows = cypher.read(
        "MATCH (p:PqlAnalysis {id: $id}) RETURN p.id AS id", id=analysis_id
    )
    return rows[0]["id"] if rows else None


def fetch_pql_analyses_by_ids(analysis_ids: list[str]) -> dict[str, dict[str, str]]:
    """``{id: {id, name, description, pql}}``, values stripped and a missing
    one ``""``: they go into a prompt.

    Returns ``{}`` on failure: this decorates retrieval results, and losing
    the examples beats losing the answer.
    """
    if not analysis_ids:
        return {}
    try:
        rows = cypher.read_rows(
            "UNWIND $rows AS analysis_id\n"
            "MATCH (p:PqlAnalysis {id: analysis_id})\n"
            f"RETURN {_FIELDS}",
            list(dict.fromkeys(analysis_ids)),
        )
    except GraphContextError:
        raise
    except Exception:
        logger.warning("fetch_pql_analyses_by_ids: query failed", exc_info=True)
        return {}

    return {
        row["id"]: {
            "id": row["id"],
            "name": (row["name"] or "").strip(),
            "description": (row["description"] or "").strip(),
            "pql": (row["pql"] or "").strip(),
        }
        for row in sorted(rows, key=lambda row: row["id"])
        if row["id"]
    }


# ---------------------------------------------------------------------------
# Writes
# ---------------------------------------------------------------------------


def upsert_pql_analysis_node(
    analysis_id: str,
    name: str,
    description: str,
    pql: str,
) -> None:
    """Create the analysis *analysis_id*, or overwrite every field of the one
    that has it: a PUT by id, after the conflict checks have run. A ``None``
    field is cleared."""
    values = {"name": name, "description": description, "pql": pql}
    cypher.merge_node(_MODEL, {"id": analysis_id, **values}, values)


def delete_pql_analysis_node(analysis_id: str) -> None:
    """Delete the analysis. Nothing hangs off it."""
    cypher.delete_nodes(graph_schema.PQL_ANALYSIS, [analysis_id])


# ---------------------------------------------------------------------------
# Embedding
# ---------------------------------------------------------------------------


def _pql_analysis_docs(analysis_id: str | None) -> list[dict[str, Any]]:
    """Embedding-ready docs, by id: **the question text only**, the name and
    a non-blank description. Retrieval is question to question; the PQL is
    payload, fetched by id once a question matches."""
    anchor = (
        "MATCH (p:PqlAnalysis)"
        if analysis_id is None
        else "MATCH (p:PqlAnalysis {id: $id})"
    )
    docs: list[dict[str, Any]] = []
    for row in cypher.read(
        f"{anchor}\nRETURN p.id AS id, p.name AS name, p.description AS description\n"
        "ORDER BY id",
        id=analysis_id,
    ):
        description = row["description"]
        text = row["name"]
        if description is not None and str(description).strip():
            text += f": {description}"
        docs.append({"text": text, "name": row["name"], "id": row["id"]})
    return docs


def embed_pql_analyses(
    embed_params: "EmbedParams",
    vdb: "FeatureGroupVDB",
    analysis_id: str | None = None,
    database_name: str | None = None,
) -> None:
    """Embed PqlAnalysis docs and append them to *vdb*."""
    from auto_ontology.utils.embedding import embed_rows_into_vdb

    docs = _pql_analysis_docs(analysis_id)
    if not docs:
        logger.info(
            "No PqlAnalysis rows found for analysis_id=%r; skipping VDB upsert.",
            analysis_id,
        )
        return

    rows = []
    for item in docs:
        node_id = item.get("id")
        # An opaque provenance key. Nothing matches on it: deletes go through
        # `metadata["id"]`, but changing it leaves rows already written with
        # the old value.
        path = (
            f"auto_ontology:{node_id}"
            if node_id is not None
            else "auto_ontology:unknown"
        )
        tabular_fields = {
            "id": node_id,
            "label": _LABEL,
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
    embed_rows_into_vdb(rows, embed_params, vdb, what="PqlAnalysis")
