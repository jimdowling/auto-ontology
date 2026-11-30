# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``POST /api/model/import`` imports off the event loop, as one write, and
hands a document too large for a request to the import job (plan D30)."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

import pytest
import yaml
from fastapi import FastAPI
from fastapi.testclient import TestClient

from auto_ontology.server import graph_binding
from auto_ontology.server.model_interchange import router as module
from auto_ontology.server.model_interchange import service

DOCUMENT = {
    "data_layer": {
        "databases": [
            {
                "id": "db",
                "schemas": [
                    {
                        "id": "s",
                        "name": "public",
                        "database_name": "shop",
                        "tables": [
                            {"id": "t", "name": "orders", "columns": [{"id": "c"}]}
                        ],
                    }
                ],
            }
        ]
    }
}


@pytest.fixture
def client() -> TestClient:
    app = FastAPI()
    app.include_router(module.router, prefix="/api")
    return TestClient(app)


@pytest.fixture
def events(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    seen: list[str] = []
    effects: list[Callable[[], object]] = []

    @contextmanager
    def writing(request: Any) -> Iterator[None]:
        seen.append("write")
        yield
        seen.append("accepted")
        for effect in effects:
            effect()

    def apply(document: Any, *, replace: bool) -> dict:
        with pytest.raises(RuntimeError, match="no running event loop"):
            asyncio.get_running_loop()
        seen.append("apply")
        return {"created": {}}

    def embedded() -> dict:
        seen.append("embed")
        return {"embedded": 0}

    monkeypatch.setattr(graph_binding, "writing", writing)
    monkeypatch.setattr(graph_binding, "after_commit", effects.append)
    monkeypatch.setattr(service, "apply_document", apply)
    monkeypatch.setattr(service, "embed_imported", embedded)
    return seen


def _post(client: TestClient) -> Any:
    return client.post(
        "/api/model/import?embed=true",
        content=yaml.safe_dump(DOCUMENT),
        headers={"Content-Type": "application/x-yaml"},
    )


def test_an_import_is_one_write_off_the_event_loop_embedded_after_it(
    client: TestClient, events: list[str]
) -> None:
    response = _post(client)
    assert response.status_code == 200, response.text
    assert events == ["write", "apply", "accepted", "embed"]
    assert response.json()["summary"]["embeddings"] == {"embedded": 0}


def test_a_document_too_large_for_a_request_goes_to_the_import_job(
    client: TestClient, events: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    handed: list[bool] = []

    def start(yaml_text: str, *, replace: bool) -> dict:
        handed.append(replace)
        return {"job": "started", "file": "Resources/ontology/imports/x.yaml"}

    monkeypatch.setattr(module, "IMPORT_IN_REQUEST_LIMIT", 3)
    monkeypatch.setattr(service, "start_import_job", start)
    response = _post(client)

    assert response.status_code == 202, response.text
    assert response.json()["summary"] == {
        "job": "started",
        "file": "Resources/ontology/imports/x.yaml",
        "objects": 4,
        "format": "auto_ontology",
    }
    assert handed == [True]
    assert events == []


def test_a_large_document_while_an_import_job_runs_is_refused(
    client: TestClient, events: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def active(yaml_text: str, *, replace: bool) -> dict:
        raise service.ImportJobActive("An import job is already queued or running")

    monkeypatch.setattr(module, "IMPORT_IN_REQUEST_LIMIT", 3)
    monkeypatch.setattr(service, "start_import_job", active)
    assert _post(client).status_code == 409
    assert events == []
