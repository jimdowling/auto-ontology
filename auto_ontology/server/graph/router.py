# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The ontology graph the graph job publishes beside ``ontology.yaml``.

The app never writes the graph: publishing starts the graph job, the graph's
only writer.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException

from auto_ontology.graph.reader import GraphNotPublishedError, describe, open_graph
from auto_ontology.hopsworks.config import graph_path
from auto_ontology.hopsworks.jobs import UnknownJobError, start_pipeline_job
from auto_ontology.server.responses import StatusResponse

router = APIRouter()


@router.get("/graph")
def get_graph() -> dict[str, Any]:
    """Where the graph is published and what it holds: the checkpoint, the
    publish time, the graph model version, and the count of each label and
    relationship type.

    ``published`` is false, with no counts, before the graph job first ran.
    """
    path = graph_path()
    try:
        db = open_graph(path)
    except GraphNotPublishedError:
        return {"path": str(path), "published": False}
    try:
        return {"path": str(path), "published": True, **describe(db)}
    finally:
        db.close()


@router.post("/graph/publish", status_code=202, response_model=StatusResponse)
def publish_graph() -> dict[str, str]:
    """Start the graph job, unless a run is already queued or running.

    404 when the system has no graph job, which a system built before the
    graph job existed does not.
    """
    try:
        start_pipeline_job("graph")
    except UnknownJobError:
        raise HTTPException(
            status_code=404, detail="This ontology system has no graph job"
        ) from None
    return {"status": "accepted"}
