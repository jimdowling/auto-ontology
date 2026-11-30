# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The questions the ontology suggests: list them, certify or reject one, run one.

A suggestion is a custom analysis whose ``structured_query`` is a question of a
database's semantic project, published there as a saved query by the compile
job. Certifying or rejecting one changes it in the store at once and starts
the compile job with ``--publish-only``, which publishes that database's saved
queries again: the job holds the pipeline lease, so a semantic project is
never written by two writers at once, and a run already queued or running
makes the start a no-op. Running one asks the semantic layer for the rows of
its saved query, as the app's Hopsworks login. Every route that calls
Hopsworks is a plain ``def`` so FastAPI runs it on a worker thread.
"""

from __future__ import annotations

import logging
from typing import Any

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.encoders import jsonable_encoder

from auto_ontology._dal_switch import graph_mode
from auto_ontology.dal import schema as s
from auto_ontology.dal.custom_analyses import (
    embed_custom_analyses,
    get_suggestion,
    list_suggestions,
    set_suggestion_state,
)
from auto_ontology.dal.types import utcnow
from auto_ontology.server import graph_binding
from auto_ontology.server.authz import current_caller
from auto_ontology.server.chat.sources import build_sources, current_generation
from auto_ontology.server.models import SourceSemanticQuery
from auto_ontology.store import context
from auto_ontology.server.responses import (
    CustomAnalysisListResponse,
    SavedQueryRowsResponse,
    SuggestionDecisionResponse,
)

logger = logging.getLogger(__name__)

router = APIRouter()

#: Rows of a saved query a response carries, at most.
MAX_ROWS = 1000

STARTED = "started"
JOB_ACTIVE = "job_active"
NOT_STARTED = "not_started"


def _generation() -> str | None:
    """The ontology checkpoint this request reads: the generation its binding
    pinned on the relate store, the published projection otherwise."""
    if not graph_mode():
        return current_generation()
    head = context.bound_head()
    return head.id if head is not None else None


def republish() -> str:
    """Start the compile job's ``--publish-only`` run; returns
    :data:`STARTED`, :data:`JOB_ACTIVE` or :data:`NOT_STARTED`."""
    from auto_ontology.hopsworks.jobs import start_pipeline_job

    try:
        return (
            STARTED if start_pipeline_job("compile", "--publish-only") else JOB_ACTIVE
        )
    except Exception:
        logger.exception("Could not start the compile job to publish suggestions")
        return NOT_STARTED


def _embed(row: dict[str, Any]) -> None:
    """Write the certified suggestion ``row``'s vector, replacing any."""
    from auto_ontology.utils import get_embed_params
    from auto_ontology.vdb import get_semantic_vdb

    vdb = get_semantic_vdb()
    vdb.delete_by_id(row["id"])
    embed_custom_analyses(
        embed_params=get_embed_params(),
        vdb=vdb,
        analysis_id=row["id"],
        database_name=row["structured_query"].get("database"),
    )


def _unembed(analysis_id: str) -> None:
    from auto_ontology.vdb import get_semantic_vdb

    get_semantic_vdb().delete_by_id(analysis_id)


def _update_vector(row: dict[str, Any], state: str) -> None:
    try:
        if state == s.ANALYSIS_STATE_CERTIFIED:
            _embed(row)
        else:
            _unembed(row["id"])
    except Exception:
        # The decision stands without its vector: chat only loses the example.
        logger.exception("Could not update the vector of analysis %s", row["id"])


def _decide(analysis_id: str, state: str, request: Request) -> dict[str, Any]:
    # A write of its own rather than the request's: the response says whether
    # the compile job started, which only a start after the acceptance knows.
    with graph_binding.writing(request):
        row = set_suggestion_state(analysis_id, state)
        if row is None:
            raise HTTPException(
                status_code=404, detail=f"No suggested analysis {analysis_id!r}"
            )
        graph_binding.after_commit(lambda: _update_vector(row, state))
    # The table has no column for who decided; the log is the record until
    # the graph store carries it (D29).
    logger.info(
        "Suggested analysis %s %s by %s",
        analysis_id,
        state,
        current_caller(request).username,
    )
    return {"data": {"analysis": row, "publication": republish()}}


@router.get("/custom-analyses/suggestions", response_model=CustomAnalysisListResponse)
def list_suggested_analyses(
    database: str | None = Query(
        default=None,
        description="Only the questions asked of this catalog database, by name.",
    ),
    state: list[str] | None = Query(
        default=None,
        description=(
            "Only these states (suggested, certified, rejected), repeated or "
            "comma-separated. Omit for all."
        ),
    ),
) -> dict:
    """The questions the ontology suggested, ordered by name.

    Each is a custom analysis with ``origin`` suggested, its ``state``, and
    in ``structured_query`` the semantic-layer query that answers it, whose
    ``name`` is its saved query in the database's semantic project.
    """
    states = (
        None
        if state is None
        else [part for value in state for part in value.split(",") if part]
    )
    rows = list_suggestions(database, states=states)
    return {"data": rows, "count": len(rows)}


@router.post(
    "/custom-analyses/{analysis_id}/certify",
    response_model=SuggestionDecisionResponse,
)
def certify_suggestion(analysis_id: str, request: Request) -> dict:
    """Certify a suggested question.

    It becomes an example the chat retrieves, and its saved query loses the
    mark of a generated one when the compile job publishes it again, which
    this starts. ``publication`` says whether that run started. 404 when the
    analysis is not a suggestion.
    """
    return _decide(analysis_id, s.ANALYSIS_STATE_CERTIFIED, request)


@router.post(
    "/custom-analyses/{analysis_id}/reject",
    response_model=SuggestionDecisionResponse,
)
def reject_suggestion(analysis_id: str, request: Request) -> dict:
    """Reject a suggested question.

    It is kept so that it is never suggested again, leaves the chat's
    examples and the analyses list, and its saved query leaves the semantic
    project when the compile job publishes it again, which this starts.
    ``publication`` says whether that run started. 404 when the analysis is
    not a suggestion.
    """
    return _decide(analysis_id, s.ANALYSIS_STATE_REJECTED, request)


@router.post(
    "/custom-analyses/{analysis_id}/run",
    response_model=SavedQueryRowsResponse,
)
def run_suggestion(analysis_id: str) -> dict:
    """Run a suggested or certified question's saved query in the semantic
    layer and return its rows, :data:`MAX_ROWS` at most, with ``sources``:
    the question, the semantic project, saved query and serving build, the
    ontology generation, and when it ran. The app runs no SQL of its own and
    asks no model for these rows, so the record lists neither.

    404 when the analysis is not a suggestion or its database has no
    semantic project, 409 when it was rejected, 502 when the semantic layer
    refuses or fails the query.
    """
    from auto_ontology.hopsworks.client import login
    from auto_ontology.hopsworks.config import load
    from auto_ontology.hopsworks.semantic_bridge import project_name

    row = get_suggestion(analysis_id)
    if row is None:
        raise HTTPException(
            status_code=404, detail=f"No suggested analysis {analysis_id!r}"
        )
    if row["state"] == s.ANALYSIS_STATE_REJECTED:
        raise HTTPException(status_code=409, detail="This question was rejected")
    query = row["structured_query"]
    name = project_name(f"{load().name}_{query['database']}")
    started_at = utcnow()
    try:
        project = login().get_semantic_layer_api().get_project(name)
        if project is None:
            raise HTTPException(
                status_code=404, detail=f"No semantic project {name} yet"
            )
        rows = project.query(saved_query=query["name"], dataframe_type="python")
    except HTTPException:
        raise
    except Exception as error:
        logger.warning("Saved query %s of %s failed: %s", query["name"], name, error)
        raise HTTPException(
            status_code=502, detail=f"The semantic layer did not answer: {error}"
        ) from error
    finished_at = utcnow()
    columns = list(rows[0]) if rows else []
    record = build_sources(
        question=query.get("question") or row["name"],
        started_at=started_at,
        finished_at=finished_at,
        semantic_query=SourceSemanticQuery(
            project=name, saved_query=query["name"], build=_serving_build(project)
        ),
        ontology_generation=_generation(),
    )
    return {
        "data": {
            "semantic_project": name,
            "saved_query": query["name"],
            "columns": columns,
            "rows": jsonable_encoder(rows[:MAX_ROWS]),
            "truncated": len(rows) > MAX_ROWS,
            "sources": record.model_dump(mode="json"),
        }
    }


def _serving_build(project: Any) -> int | None:
    """The build ``project`` answers from, or ``None`` when that cannot be read."""
    try:
        return project.serving().build_id
    except Exception:  # noqa: BLE001 — the rows are the answer, the build a detail
        logger.warning("Could not read the serving build of %s", project, exc_info=True)
        return None
