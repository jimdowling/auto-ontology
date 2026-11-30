# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Which generation of the ontology graph the app serves, and where it is
read without the app.

With the ontology on relate the app serves one accepted generation of the
graph store (:class:`~auto_ontology.store.serving.GraphService`). While it is
in RonDB the route describes the projection the graph job publishes beside
``ontology.yaml`` (until the switch, S9).
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Request

from auto_ontology._dal_switch import graph_mode
from auto_ontology.graph import reader
from auto_ontology.hopsworks.config import graph_path
from auto_ontology.store import history, manifest
from auto_ontology.store.allowlist import ALLOWLIST
from auto_ontology.store.files import CHECKPOINT_PREFIX

router = APIRouter()


def _served(request: Request) -> dict[str, Any]:
    service = getattr(request.app.state, "graph", None)
    if service is None:
        raise HTTPException(status_code=503, detail="The app serves no ontology graph")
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


def _projection() -> dict[str, Any]:
    path = graph_path()
    try:
        db = reader.open_projection(path)
    except reader.GraphNotPublishedError:
        return {"path": str(path), "published": False}
    try:
        return {"path": str(path), "published": True, **reader.describe(db)}
    finally:
        db.close()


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
    ``checkpoint-<generation>-<id>`` directory there, built when a job ends.
    ``checkpoint_id``, ``published_at``, ``graph_model`` and the counts per
    label and relationship type come from the served checkpoint's
    publication manifest; the counts cover the labels and types of the
    project's copy.

    While the ontology is in RonDB the response describes the graph job's
    projection instead: its ``path``, and ``published`` false before the job
    first ran. 503 when the app serves no graph.
    """
    if graph_mode():
        return _served(request)
    return _projection()
