# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Entity resolution under a Term: which columns name its entities, and the
entities with their spellings.

Reading needs ``catalog:read``. Certifying, rejecting and proposing a column,
and merging and splitting entities, need what editing the Term needs
(:func:`~auto_ontology.server.owners.enforce_edit_of`), and are recorded as
the caller's decision. An id no Term, column, entity or spelling has answers
404 before anything is written.

Merging and splitting rewrite alias rows, which the resolve job rewrites too:
they bind themselves (``manual`` in ``route_graph.json``) and, after the edit
check on the accepted generation, hold the writer lease while they read and
write the rows, so a resolve run in progress refuses them (423) and none
starts until they end. Right before each write of the rows they check that
they hold the lease still (423 when another writer took it over) and that
none of the rows was decided again since they read it (409).
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from contextlib import contextmanager

from fastapi import APIRouter, HTTPException, Query, Request
from pydantic import BaseModel, Field

from auto_ontology.dal import entity_columns as links
from auto_ontology.dal import schema as s
from auto_ontology.dal.datasources import fetch_parent_table_id_for_column
from auto_ontology.entities.aliases import AliasStore, EntityType
from auto_ontology.entities.errors import (
    AliasesUnavailable,
    CertifiedForAnotherTerm,
    DecidedMeanwhile,
)
from auto_ontology.server import graph_binding
from auto_ontology.server.authz import current_caller
from auto_ontology.server.entities import service
from auto_ontology.server.owners import enforce_edit_of
from auto_ontology.server.pagination import MAX_PAGE_SIZE, SKIP_QUERY
from auto_ontology.server.responses import (
    EntityColumnListResponse,
    EntityColumnResponse,
    EntityPageResponse,
    EntityResponse,
)

router = APIRouter()
logger = logging.getLogger(__name__)

_TERM_MISSING = "Term not found"


class ColumnProposal(BaseModel):
    column_id: str = Field(min_length=1)
    reason: str | None = Field(default=None, max_length=500)


class EntityMerge(BaseModel):
    into: str = Field(min_length=1, description="The entity that stays.")
    others: list[str] = Field(
        min_length=1, description="The entities joined to it, which end."
    )
    name: str | None = Field(
        default=None,
        min_length=1,
        max_length=255,
        description="The merged entity's name; omitted, it keeps that of ``into``.",
    )


class SpellingSplit(BaseModel):
    source: str
    source_version: int
    column_name: str
    raw_value: str
    into: str | None = Field(
        default=None,
        description="The entity the spelling joins; omitted, a new one of its own.",
    )
    name: str | None = Field(
        default=None,
        min_length=1,
        max_length=255,
        description="The name of the new entity; omitted, the spelling.",
    )


def _entity_type(term_id: str) -> EntityType:
    kind = service.entity_type(term_id)
    if kind is None:
        raise HTTPException(status_code=404, detail=_TERM_MISSING)
    return kind


def _editable(request: Request, term_id: str) -> EntityType:
    kind = _entity_type(term_id)
    enforce_edit_of(request, term_id, _TERM_MISSING)
    return kind


def _column(column_id: str) -> None:
    if fetch_parent_table_id_for_column(column_id) is None:
        raise HTTPException(status_code=404, detail="Column not found")


def _store() -> AliasStore:
    try:
        return service.alias_store()
    except AliasesUnavailable as error:
        logger.warning("Cannot open the entity aliases: %s", error)
        raise HTTPException(
            status_code=503, detail="The entity aliases cannot be opened"
        ) from error


@contextmanager
def _aliases_answering() -> Iterator[None]:
    """Answer 503 when Hopsworks fails a read of the alias feature groups,
    which is never an empty result, and 409 when a decision finds a row it
    read decided again."""
    try:
        yield
    except AliasesUnavailable as error:
        logger.warning("Cannot read the entity aliases: %s", error)
        raise HTTPException(
            status_code=503, detail="The entity aliases cannot be read"
        ) from error
    except DecidedMeanwhile as error:
        raise HTTPException(
            status_code=409,
            detail="The entities changed since they were read: read them again",
        ) from error


def _link(column_id: str, term_id: str) -> dict:
    found = next(
        (
            row
            for row in service.entity_columns(term_id, None)
            if row["column_id"] == column_id
        ),
        None,
    )
    if found is None:
        raise HTTPException(status_code=404, detail="Column not found")
    return found


@router.get("/terms/{term_id}/entity-columns", response_model=EntityColumnListResponse)
def list_entity_columns(
    term_id: str,
    state: list[str] | None = Query(
        default=None,
        description=(
            "Only these states (proposed, certified, rejected), repeated or "
            "comma-separated. Omit for all."
        ),
    ),
) -> dict:
    """The columns whose values name entities of a Term, ordered by database,
    schema, table and column.

    Entity resolution resolves the values of certified columns only. A
    column tagged ``PII`` (``pii``) is resolved only while entity resolution
    of personal data is switched on. 404 when no Term has the id, 422 for an
    unknown state.
    """
    _entity_type(term_id)
    states = (
        None
        if state is None
        else [part for value in state for part in value.split(",") if part]
    )
    if states is not None and not set(states) <= set(s.NAMES_STATES):
        raise HTTPException(status_code=422, detail=f"Unknown state in {states}")
    rows = service.entity_columns(term_id, states)
    return {"data": rows, "count": len(rows)}


@router.post("/terms/{term_id}/entity-columns", response_model=EntityColumnResponse)
def propose_entity_column(request: Request, term_id: str, body: ColumnProposal) -> dict:
    """Propose, as the caller, that a column names entities of a Term.

    The proposal waits to be certified. 404 when no Term or column has the
    id; 409 when the link was already certified or rejected, or the column
    is certified for another Term.
    """
    _editable(request, term_id)
    _column(body.column_id)
    stored = links.propose(
        body.column_id,
        term_id,
        proposed_by=s.NAMES_BY_PERSON,
        proposer=current_caller(request).username,
        reason=body.reason,
    )
    if not stored:
        raise HTTPException(
            status_code=409,
            detail="A person already decided this column's link to a Term",
        )
    return {"data": _link(body.column_id, term_id)}


@router.post(
    "/terms/{term_id}/entity-columns/{column_id}/certify",
    response_model=EntityColumnResponse,
)
def certify_entity_column(request: Request, term_id: str, column_id: str) -> dict:
    """Certify, as the caller, that a column names entities of a Term.

    Once the certification is stored the resolve job is started, unless a
    run is already queued or running, and resolves its values; a link nobody
    proposed is created certified. 404 when no Term or column has the id;
    409 when the column is certified for another Term.
    """
    _editable(request, term_id)
    _column(column_id)
    try:
        links.certify(column_id, term_id, by=current_caller(request).username)
    except CertifiedForAnotherTerm as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    graph_binding.after_commit(_start_resolve)
    return {"data": _link(column_id, term_id)}


def _start_resolve() -> None:
    from auto_ontology.hopsworks.jobs import start_pipeline_job

    try:
        start_pipeline_job("resolve")
    except Exception:
        # The certification stands; the next compile resolves its values.
        logger.exception("Could not start the resolve job")


@router.post(
    "/terms/{term_id}/entity-columns/{column_id}/reject",
    response_model=EntityColumnResponse,
)
def reject_entity_column(request: Request, term_id: str, column_id: str) -> dict:
    """Reject, as the caller, that a column names entities of a Term.

    The link is kept rejected, so compilation never proposes it again. The
    aliases its values already have stay until the next resolution run
    removes them. 404 when no Term or column has the id.
    """
    _editable(request, term_id)
    _column(column_id)
    links.reject(column_id, term_id, by=current_caller(request).username)
    return {"data": _link(column_id, term_id)}


@router.get("/terms/{term_id}/entities", response_model=EntityPageResponse)
def list_entities(
    request: Request,
    term_id: str,
    skip: int = SKIP_QUERY,
    limit: int = Query(default=25, ge=1, le=MAX_PAGE_SIZE, description="Page size."),
) -> dict:
    """One page of a Term's entities, ordered by name, each with its
    spellings: where each is stored, how it was matched, and who decided it
    and when. ``total`` counts the Term's entities.

    A spelling the caller may not read is left out and counted in
    ``withheld``: one from a column tagged ``PII`` now or no longer linked
    to the Term, and every spelling for a reader. ``name`` is then null too.
    404 when no Term has the id; 503 when the alias feature groups cannot be
    opened or read.
    """
    kind = _entity_type(term_id)
    store = _store()
    with _aliases_answering():
        return service.entities_page(
            store, kind, current_caller(request), skip=skip, limit=limit
        )


@router.post("/terms/{term_id}/entities/merge", response_model=EntityResponse)
def merge_entities(request: Request, term_id: str, body: EntityMerge) -> dict:
    """Join entities of a Term into one, as the caller's decision.

    Every spelling of them is pinned to ``into``: no later resolution run
    moves it. Returns the joined entity as the caller may see it. 404 when no
    Term or entity has an id; 409 when a spelling of them was decided again
    while the merge ran; 422 when nothing is left to join; 423 while a
    pipeline job, the resolve job among them, holds the ontology; 503 when
    the alias feature groups cannot be opened or read. A merge stopped by
    409 or 423 may have pinned some of the spellings already.
    """
    others = sorted({other for other in body.others if other != body.into})
    with graph_binding.reading(request):
        _editable(request, term_id)
    if not others:
        raise HTTPException(status_code=422, detail="No other entity to merge")
    with graph_binding.writing(request):
        kind = _editable(request, term_id)
        store = _store()
        try:
            with _aliases_answering():
                merged = service.merge(
                    store,
                    kind,
                    body.into,
                    others,
                    caller=current_caller(request),
                    name=body.name,
                    fence=lambda: graph_binding.confirm_writer(request),
                )
        except LookupError as error:
            raise HTTPException(status_code=404, detail="Entity not found") from error
    return {"data": merged}


@router.post(
    "/terms/{term_id}/entities/{entity_id}/split", response_model=EntityResponse
)
def split_spelling(
    request: Request, term_id: str, entity_id: str, body: SpellingSplit
) -> dict:
    """Move one spelling out of an entity of a Term, as the caller's decision:
    into entity ``into``, or into a new entity of its own.

    The spelling is pinned there: no later resolution run moves it back.
    Returns the entity it moved into as the caller may see it. 404 when no
    Term or entity has an id, or the entity has no such spelling the caller
    may read; 409 when the spelling, or the entity it joins, was decided
    again while the split ran; 423 while a pipeline job, the resolve job
    among them, holds the ontology; 503 when the alias feature groups cannot
    be opened or read.
    """
    with graph_binding.reading(request):
        _editable(request, term_id)
    key = (body.source, body.source_version, body.column_name, body.raw_value)
    with graph_binding.writing(request):
        kind = _editable(request, term_id)
        store = _store()
        try:
            with _aliases_answering():
                moved = service.split(
                    store,
                    kind,
                    entity_id,
                    key,
                    caller=current_caller(request),
                    into=body.into,
                    name=body.name,
                    fence=lambda: graph_binding.confirm_writer(request),
                )
        except LookupError as error:
            raise HTTPException(
                status_code=404, detail="Entity or spelling not found"
            ) from error
    return {"data": moved}
