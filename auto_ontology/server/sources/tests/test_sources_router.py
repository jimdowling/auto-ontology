# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Adding a source connects to it before the write, and starts its job and
drops the connector cache only once the source is stored (plan D14)."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from auto_ontology.server import graph_binding
from auto_ontology.server.sources import router as module


@pytest.fixture
def events(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    seen: list[str] = []

    @contextmanager
    def writing(request: Any) -> Iterator[None]:
        seen.append("write")
        yield
        seen.append("accepted")

    def store(name: str, schemas: Any, regex: Any, database_name: str) -> dict:
        seen.append(f"store {database_name}")
        return {
            "name": name,
            "schemas": [],
            "table_regex": None,
            "database_name": database_name,
        }

    monkeypatch.setattr(graph_binding, "writing", writing)
    monkeypatch.setattr(
        graph_binding, "after_commit", lambda effect: seen.append("defer") or effect()
    )
    monkeypatch.setattr(
        module, "invalidate_connectors_cache", lambda: seen.append("invalidate")
    )
    monkeypatch.setattr(module.sources, "store_source", store)
    monkeypatch.setattr(
        module.proxy, "trigger_ingest", lambda source: seen.append("ingest")
    )
    return seen


@pytest.fixture
def client() -> TestClient:
    app = FastAPI()
    app.include_router(module.router, prefix="/api")
    return TestClient(app)


def test_the_source_is_probed_before_the_write_and_ingested_after_it(
    client: TestClient, events: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def probe(name: str, schemas: Any, regex: Any) -> str:
        events.append("probe")
        return "sales"

    monkeypatch.setattr(module.sources, "probe_source", probe)
    response = client.post("/api/sources", json={"name": "sales_mysql"})
    assert response.status_code == 201
    assert events == [
        "probe",
        "write",
        "store sales",
        "defer",
        "invalidate",
        "accepted",
        "ingest",
    ]


def test_a_source_that_does_not_answer_never_takes_the_write(
    client: TestClient, events: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def unreachable(name: str, schemas: Any, regex: Any) -> str:
        raise ConnectionError("timed out")

    monkeypatch.setattr(module.sources, "probe_source", unreachable)
    response = client.post("/api/sources", json={"name": "sales_mysql"})
    assert response.status_code == 502
    assert events == []
