# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The graph routes; permissions are covered by the authz tests."""

from __future__ import annotations

from pathlib import Path

import pytest
import relate
from fastapi import FastAPI
from fastapi.testclient import TestClient

from auto_ontology.hopsworks.jobs import UnknownJobError
from auto_ontology.server.graph import router as graph


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.setattr(graph, "graph_path", lambda: tmp_path / "relate.db")
    app = FastAPI()
    app.include_router(graph.router, prefix="/api")
    return TestClient(app)


def test_before_the_first_publish_the_graph_is_not_published(
    client: TestClient, tmp_path: Path
) -> None:
    assert client.get("/api/graph").json() == {
        "path": str(tmp_path / "relate.db"),
        "published": False,
    }


def test_a_published_graph_is_described(client: TestClient, tmp_path: Path) -> None:
    db = relate.connect(
        str(tmp_path / "relate.db" / "checkpoint-20261128T000000000000Z-a")
    )
    db.execute(
        "CREATE (:Ontology {name: 'sales', published_at: '2026-11-28T00:00:00', "
        "graph_model: 1})"
    )
    db.close()
    body = client.get("/api/graph").json()
    assert body["published"] is True
    assert body["name"] == "sales"
    assert body["nodes"] == {"Ontology": 1}


def test_publishing_starts_the_graph_job(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    started: list[str] = []
    monkeypatch.setattr(graph, "start_pipeline_job", started.append)
    assert client.post("/api/graph/publish").status_code == 202
    assert started == ["graph"]


def test_a_system_without_a_graph_job_cannot_publish(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    def no_job(step: str) -> None:
        raise UnknownJobError(step)

    monkeypatch.setattr(graph, "start_pipeline_job", no_job)
    assert client.post("/api/graph/publish").status_code == 404
