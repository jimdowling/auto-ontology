# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Health endpoints.

Two, deliberately. ``/health`` proves the dependencies are usable and backs
**readiness**. ``/health/live`` proves only that this process is serving and
backs **liveness** — a liveness probe that depends on the store asks the kubelet
to restart a healthy backend whenever the database is slow or its pool is
saturated, which removes capacity exactly when there is least to spare and can
kill a process mid-write.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from auto_ontology._dal_switch import graph_mode
from auto_ontology.server.health.checks import check_graph, check_schema, check_store
from auto_ontology.server.responses import HealthResponse

router = APIRouter()


@router.get(
    "/health",
    # Infrastructure, not API surface: Kubernetes and Docker poll these URLs
    # directly and never read the spec, so publishing them only adds noise a
    # client might mistake for something to call.
    include_in_schema=False,
    responses={
        200: {"model": HealthResponse, "description": "All dependencies reachable"},
        503: {"model": HealthResponse, "description": "Store unreachable"},
    },
)
def health(request: Request) -> JSONResponse:
    """Readiness probe for the API service.

    Two independent checks, because they fail independently and only one of
    them used to be made:

    * **store** — can this process get a usable connection out of its pool.
    * **migrations** — has that database every schema step this build expects.

    A reachable database with no tables in it passes the first and fails the
    second, and until the second existed this endpoint answered
    ``200 {"status": "ok"}`` for exactly that state while every catalog
    endpoint returned 500. A readiness probe that a load balancer believes has
    to be right about the second case too.

    On the graph store a third, **graph**: the generation the app serves
    answers a read.

    This backs **readiness** only. Liveness is /health/live, which checks
    nothing: restarting the process cannot fix an unreachable database, so a
    liveness probe gated on one turns a database blip into a rolling restart.
    """
    checks: dict[str, Any] = {"store": check_store(), "migrations": check_schema()}
    if graph_mode():
        checks["graph"] = check_graph(getattr(request.app.state, "graph", None))
    healthy = all(check["status"] == "ok" for check in checks.values())
    body: dict[str, Any] = {"status": "ok" if healthy else "degraded", **checks}
    return JSONResponse(status_code=200 if healthy else 503, content=body)


@router.get(
    "/health/live",
    include_in_schema=False,
    responses={200: {"description": "The process is serving requests"}},
)
def liveness() -> JSONResponse:
    """Liveness only: no dependency is checked, and this must never fail.

    Restarting the process cannot fix an unreachable database, so making this
    depend on one converts a database blip into a rolling restart.
    """
    return JSONResponse(status_code=200, content={"status": "ok"})
