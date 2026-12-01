# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Which generation of the ontology graph the app serves, where it is read
without the app, and the earlier generations a Data owner can restore.

The app serves one accepted generation of the graph store
(:class:`~auto_ontology.store.serving.GraphService`).
"""

from __future__ import annotations

import logging
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from auto_ontology.graph import reader
from auto_ontology.server import graph_binding
from auto_ontology.server.authz import current_caller
from auto_ontology.store import history, manifest
from auto_ontology.store.allowlist import ALLOWLIST
from auto_ontology.store.errors import (
    CheckpointError,
    CheckpointMissingError,
    UnknownCheckpointError,
)
from auto_ontology.store.files import CHECKPOINT_PREFIX
from auto_ontology.store.history import ACCEPTED, LOST, RETIRED
from auto_ontology.store.serving import GraphService

logger = logging.getLogger(__name__)

router = APIRouter()

#: The states of a generation that a restore takes, while its directory is
#: in the store root.
RESTORABLE = (ACCEPTED, RETIRED, LOST)


class RestoreRequest(BaseModel):
    checkpoint_id: str = Field(
        pattern=r"^[0-9a-f]{32}$",
        description="The id of a generation, as GET /api/graph/history lists it.",
    )


def _service(request: Request) -> GraphService:
    service = getattr(request.app.state, "graph", None)
    if service is None:
        raise HTTPException(status_code=503, detail="The app serves no ontology graph")
    return service


def _served(request: Request) -> dict[str, Any]:
    service = _service(request)
    with service.reading() as view:
        document, _ = manifest.read(view.path)
        generation = view.head.generation
    head = history.head(document.store)
    # A reader may call this route: the counts cover the labels and types the
    # project's copy holds, which a reader may see, and nothing else.
    return {
        "published": True,
        "path": str(reader.store_root()),
        "name": document.system,
        "checkpoint": f"{CHECKPOINT_PREFIX}{document.checkpoint_id}",
        "checkpoint_id": document.checkpoint_id,
        "generation": generation,
        "head_generation": head.generation,
        "published_at": document.published_at.isoformat(),
        "graph_model": document.model,
        "nodes": {
            label: count
            for label, count in document.counts.nodes.items()
            if label in ALLOWLIST.nodes
        },
        "relationships": {
            kind: count
            for kind, count in document.counts.relationships.items()
            if kind in ALLOWLIST.relationships
        },
        "project_copy": str(reader.project_copy_root()),
    }


@router.get("/graph")
def get_graph(request: Request) -> dict[str, Any]:
    """Which generation of the ontology graph the app serves, and where to
    read it with Cypher.

    ``generation`` is the generation the app reads and ``head_generation``
    the newest the history accepted; they differ for the seconds the app
    takes to install what a job published. ``path`` is the graph store's
    root in the owner's home, and ``checkpoint`` the directory there that
    holds the served generation, which only the owner can read.
    ``project_copy`` is where every member reads the project's copy of the
    graph, which leaves out what an Observer may not see: the newest
    ``checkpoint-<generation>-v<allowlist version>-<id>`` directory there,
    built when a job ends and shortly after the app serves an edit.
    ``checkpoint_id``, ``published_at``, ``graph_model`` and the counts per
    label and relationship type come from the served checkpoint's
    publication manifest; the counts cover the labels and types of the
    project's copy. 503 when the app serves no graph.
    """
    return _served(request)


@router.get("/graph/history")
def get_graph_history(request: Request) -> dict[str, Any]:
    """The generations of the ontology graph a restore can publish again,
    newest first: each accepted, retired or lost generation whose checkpoint
    directory is in the graph store's root.

    Each has its ``checkpoint_id``, ``generation``, ``epoch`` (a restore
    starts the next one), ``state``, ``accepted_at`` and ``origin`` (what a
    restored generation was restored from, else ``null``); ``head`` marks the
    newest accepted one. Retention keeps the last five generations, every
    generation younger than an hour and the last of each of the previous
    seven days; a retired one is listed until its directory is deleted. A
    lost one was found missing or damaged by an earlier restore, and is
    restored only if what is left of it verifies. 503 when the app serves no
    graph.
    """
    lineage = _service(request).lineage
    present = set(lineage.files.checkpoint_ids())
    head = history.head(lineage.store)
    rows = [
        row
        for row in history.rows(lineage.store)
        if row["state"] in RESTORABLE and row["generation"] and row["id"] in present
    ]
    rows.sort(key=lambda row: (row["epoch"], row["generation"]), reverse=True)
    return {
        "generations": [
            {
                "checkpoint_id": row["id"],
                "generation": row["generation"],
                "epoch": row["epoch"],
                "state": row["state"],
                "accepted_at": row["accepted_at"].isoformat(),
                "origin": row["origin"],
                "head": row["id"] == head.id,
            }
            for row in rows
        ]
    }


@router.post("/graph/restore")
def restore_graph(request: Request, body: RestoreRequest) -> dict[str, Any]:
    """Publish an earlier generation of the ontology graph again, as the next
    generation, and serve it.

    The generation is named by its ``checkpoint_id`` in the history (GET
    /api/graph/history); its directory must still be in the graph store's
    root, as retention left it or as a copy put back there under its
    ``checkpoint-<id>`` name. It is verified against the manifest digest the
    history recorded, published under the writer's lease as the generation
    after the current head and the first of a new epoch, and served; the
    generation it replaces stays in the history and can be restored in turn.
    The vectors are reconciled with it in the background, and a job checks
    them against it when it starts.

    Returns the new generation's ``checkpoint_id``, ``generation`` and
    ``epoch``, and the ``restored_from`` id and ``restored_generation``. 404
    when the history has no accepted, retired or lost generation of that id,
    or its directory is not in the store root; 409 when the directory does
    not verify, or this build cannot read its graph model, relate version or
    store format; 423 while a job holds the lease; 503 when the app serves
    no graph.
    """
    service = _service(request)
    graph_binding.refuse_if_held(request)
    logger.info(
        "%s restores checkpoint %s",
        current_caller(request).username,
        body.checkpoint_id,
    )
    try:
        restored = service.restore(body.checkpoint_id)
    except CheckpointMissingError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except (CheckpointError, UnknownCheckpointError) as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    source = history.row(body.checkpoint_id)
    return {
        "checkpoint_id": restored.id,
        "generation": restored.generation,
        "epoch": restored.epoch,
        "restored_from": body.checkpoint_id,
        "restored_generation": source["generation"] if source else None,
    }
