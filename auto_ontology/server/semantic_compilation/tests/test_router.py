# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The semantic compilation routes.

``POST /semantic-compilation/reset`` honours ``database_name``. The DAL, the
ingestion service and the proxy all scope a semantic reset to one database
when asked. This route is the only way through the public API, so if it drops
the parameter a request to reset one database silently wipes every database's
semantic layer and custom analyses.

``GET /semantic-compilation/status`` reports the latest pass as the compile
job recorded it in ``semantic_compilation_history``.
"""

from __future__ import annotations

from types import SimpleNamespace

import asyncio
from collections.abc import Iterator

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from auto_ontology.ingestion_service import history
from auto_ontology.server.semantic_compilation import router as module


@pytest.fixture
def resets(monkeypatch: pytest.MonkeyPatch) -> list[str | None]:
    calls: list[str | None] = []

    def started(database_name: str | None = None) -> bool:
        calls.append(database_name)
        return True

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

    monkeypatch.setattr(module, "start_semantic_reset", blocking_reset)
    resp = client.post(
        "/api/semantic-compilation/reset", params={"database_name": "sales"}
    )
    assert resp.status_code == 202
    assert resp.json() == {"status": "accepted"}
    assert worker_calls == ["sales"]


def test_a_reset_that_would_not_run_is_refused(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A reset run already queued or running makes the start a no-op: the
    request is answered 409, never 202 for a reset that does not happen."""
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


# status


@pytest.fixture
def history_rows(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """An empty ``semantic_compilation_history``, and a compile job that is
    running; skips without the RonDB store."""
    from auto_ontology.dal import schema as s
    from auto_ontology.dal.session import store
    from auto_ontology.infra.mysql import store_configured

    if not store_configured():
        pytest.skip("MYSQL_* not set: the compile history is in RonDB")
    monkeypatch.setattr(module, "semantic_layer_calculated", lambda: True)
    monkeypatch.setattr(module, "is_semantic_compilation_running", lambda: True)
    store().query_write(s.semantic_compilation_history.delete())
    yield
    store().query_write(s.semantic_compilation_history.delete())


def _status(client: TestClient) -> dict[str, object]:
    resp = client.get("/api/semantic-compilation/status")
    assert resp.status_code == 200
    return resp.json()


def test_status_before_any_pass_has_no_run(
    client: TestClient, history_rows: None
) -> None:
    assert _status(client)["run"] is None


def test_status_reports_a_running_pass_and_its_tables(
    client: TestClient, history_rows: None
) -> None:
    run_id = history.record_run_start()
    history.record_progress(run_id, "compiling sales (database 1 of 2)", 3, 8)

    status = _status(client)

    assert status["running"] is True
    run = status["run"]
    assert run["stage"] == "compiling sales (database 1 of 2)"
    assert (run["tables_done"], run["tables_total"]) == (3, 8)
    assert run["outcome"] is None
    assert run["finished_at"] is None
    assert run["started_at"].endswith("+00:00")


def test_status_reports_a_succeeded_pass(
    client: TestClient, history_rows: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(module, "is_semantic_compilation_running", lambda: False)
    run_id = history.record_run_start()
    history.record_progress(run_id, "published as generation 4")
    history.record_run_finish(run_id, history.RUN_SUCCEEDED)

    status = _status(client)

    assert status["running"] is False
    run = status["run"]
    assert run["outcome"] == history.RUN_SUCCEEDED
    assert run["finished_at"] == status["last_success_at"]
    assert run["stage"] == "published as generation 4"
    assert (run["tables_done"], run["tables_total"]) == (None, None)
    assert status["last_failure_at"] is None


def test_status_reports_the_latest_pass_when_it_failed(
    client: TestClient, history_rows: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(module, "is_semantic_compilation_running", lambda: False)
    earlier = history.record_run_start()
    history.record_run_finish(earlier, history.RUN_SUCCEEDED)
    run_id = history.record_run_start()
    history.record_progress(run_id, "compiling crm (database 2 of 2)", 1, 4)
    history.record_run_finish(run_id, history.RUN_FAILED)

    status = _status(client)

    run = status["run"]
    assert run["outcome"] == history.RUN_FAILED
    assert run["finished_at"] == status["last_failure_at"]
    assert run["stage"] == "compiling crm (database 2 of 2)"
    assert (run["tables_done"], run["tables_total"]) == (1, 4)


def test_a_stage_longer_than_its_column_is_cut_to_fit(
    client: TestClient, history_rows: None
) -> None:
    """A database name near its own limit must not lose the stage's write."""
    from auto_ontology.dal.schema import semantic_compilation_history

    stage = f"compiling {'x' * 200} (database 1 of 1)"
    history.record_progress(history.record_run_start(), stage, 0, 1)

    run = _status(client)["run"]

    assert run["stage"] == stage[: semantic_compilation_history.c.stage.type.length]
    assert (run["tables_done"], run["tables_total"]) == (0, 1)


@pytest.mark.parametrize(
    ("active", "expected"),
    [
        ({}, False),
        ({"compile": "--config c.yaml"}, True),
        ({"reset": "--config c.yaml --semantic --database sales"}, True),
        ({"reset": "--config c.yaml --all --database sales"}, False),
        ({"ingest": "--config c.yaml"}, False),
    ],
)
def test_a_running_semantic_reset_counts_as_compilation_running(
    monkeypatch: pytest.MonkeyPatch, active: dict[str, str], expected: bool
) -> None:
    """A semantic reset rebuilds the layer with a compile pass, so the page
    shows its progress as it does a compile job's; the reset that removes a
    source compiles nothing."""
    from auto_ontology.hopsworks import jobs
    from auto_ontology.server.ingestion import proxy

    def job(step: str) -> SimpleNamespace:
        execution = SimpleNamespace(
            state="RUNNING", submission_time="2026-11-30", args=active.get(step)
        )
        return SimpleNamespace(
            get_executions=lambda: [execution] if step in active else []
        )

    monkeypatch.setattr(jobs, "_job", job)
    assert proxy.is_semantic_compilation_running() is expected
