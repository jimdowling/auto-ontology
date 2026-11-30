# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``POST /semantic-compilation/reset`` honours ``database_name``.

The DAL, the ingestion service and the proxy all scope a semantic reset to one
database when asked. This route is the only way through the public API, so if
it drops the parameter a request to reset one database silently wipes every
database's semantic layer and custom analyses.
"""

from __future__ import annotations

import asyncio

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from auto_ontology.server.semantic_compilation import router as module


@pytest.fixture
def resets(monkeypatch: pytest.MonkeyPatch) -> list[str | None]:
    calls: list[str | None] = []

    def started(database_name: str | None = None) -> bool:
        calls.append(database_name)
        return True

    monkeypatch.setattr(module, "trigger_semantic_reset", started)
    monkeypatch.setattr(module, "start_semantic_reset", started)
    return calls


@pytest.fixture
def client() -> TestClient:
    app = FastAPI()
    app.include_router(module.router, prefix="/api")
    return TestClient(app)


def test_scoped_reset_forwards_the_database(
    client: TestClient, resets: list[str | None]
) -> None:
    resp = client.post(
        "/api/semantic-compilation/reset", params={"database_name": "sales"}
    )
    assert resp.status_code == 202
    assert resp.json() == {"status": "accepted"}
    assert resets == ["sales"]


def test_unscoped_reset_still_resets_everything(
    client: TestClient, resets: list[str | None]
) -> None:
    resp = client.post("/api/semantic-compilation/reset")
    assert resp.status_code == 202
    assert resets == [None]


def test_reset_proxy_runs_outside_the_event_loop(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    worker_calls: list[str | None] = []

    def blocking_reset(database_name: str | None = None) -> bool:
        # Synchronous HTTP must run in FastAPI's worker, not its event loop.
        with pytest.raises(RuntimeError, match="no running event loop"):
            asyncio.get_running_loop()
        worker_calls.append(database_name)
        return True

    monkeypatch.setattr(module, "trigger_semantic_reset", blocking_reset)
    monkeypatch.setattr(module, "start_semantic_reset", blocking_reset)
    resp = client.post(
        "/api/semantic-compilation/reset", params={"database_name": "sales"}
    )
    assert resp.status_code == 202
    assert resp.json() == {"status": "accepted"}
    assert worker_calls == ["sales"]


def test_a_reset_that_would_not_run_is_refused_on_the_graph(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A reset run already queued or running makes the start a no-op: the
    request is answered 409, never 202 for a reset that does not happen."""
    monkeypatch.setattr(module, "graph_mode", lambda: True)
    monkeypatch.setattr(module, "start_semantic_reset", lambda database_name: False)
    resp = client.post(
        "/api/semantic-compilation/reset", params={"database_name": "sales"}
    )
    assert resp.status_code == 409
    assert "already" in resp.json()["detail"]


def test_a_compile_start_runs_outside_the_event_loop(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    started: list[bool] = []

    def blocking_compile() -> None:
        with pytest.raises(RuntimeError, match="no running event loop"):
            asyncio.get_running_loop()
        started.append(True)

    monkeypatch.setattr(module, "trigger_semantic_compile", blocking_compile)
    resp = client.post("/api/semantic-compilation/trigger")
    assert resp.status_code == 202
    assert started == [True]
