# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``GET /api/graph``; its permission is covered by the authz tests."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
import relate
from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient

from auto_ontology.graph import reader
from auto_ontology.server import graph_binding
from auto_ontology.server.graph import router as graph
from auto_ontology.store import context, manifest
from auto_ontology.store.graph_schema import GRAPH_MODEL
from auto_ontology.store.testing import AppGraph
from auto_ontology.store.writer import writer


@pytest.fixture
def projection(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.setattr(graph, "graph_mode", lambda: False)
    monkeypatch.setattr(graph, "graph_path", lambda: tmp_path / "relate.db")
    app = FastAPI()
    app.include_router(graph.router, prefix="/api")
    return TestClient(app)


def test_before_the_first_publish_the_projection_is_not_published(
    projection: TestClient, tmp_path: Path
) -> None:
    assert projection.get("/api/graph").json() == {
        "path": str(tmp_path / "relate.db"),
        "published": False,
    }


def test_a_published_projection_is_described(
    projection: TestClient, tmp_path: Path
) -> None:
    db = relate.connect(
        str(tmp_path / "relate.db" / "checkpoint-20261128T000000000000Z-a")
    )
    db.execute(
        "CREATE (:Ontology {name: 'sales', published_at: '2026-11-28T00:00:00', "
        "graph_model: 1})"
    )
    db.close()
    body = projection.get("/api/graph").json()
    assert body["published"] is True
    assert body["name"] == "sales"
    assert body["nodes"] == {"Ontology": 1}


@pytest.fixture
def served(
    app_graph: AppGraph, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[TestClient]:
    """The app's dependencies and route table, serving ``app_graph``."""
    monkeypatch.setattr(graph, "graph_mode", lambda: True)
    monkeypatch.setattr(graph_binding, "graph_mode", lambda: True)
    monkeypatch.setattr(reader, "store_root", lambda: tmp_path / "relate" / "graph")
    monkeypatch.setattr(reader, "project_copy_root", lambda: tmp_path / "copies")
    app = FastAPI(dependencies=[Depends(graph_binding.bind_graph, scope="function")])
    graph_binding.install(
        app, app_graph.service, lease_name=app_graph.lease_name, holder="app"
    )
    app.include_router(graph.router, prefix="/api")
    with TestClient(app) as client:
        yield client


def _job_publishes(graph_: AppGraph, base: Path) -> int:
    with writer(
        graph_.lineage,
        base,
        holder="job",
        lease_name=graph_.lease_name,
        poll_seconds=0.05,
    ) as job:
        job.execute("CREATE (:Probe {name: 'from-a-job'})")
        return job.publish().generation


def test_the_served_generation_is_described_from_its_manifest(
    served: TestClient, app_graph: AppGraph, tmp_path: Path
) -> None:
    with app_graph.seed():
        context.graph().write(
            "CREATE (:Term {id: 't1', name: 'Customer', source: 'manual'})"
        )
        context.graph().write("CREATE (:Probe {name: 'withheld from readers'})")
    head = app_graph.service.head
    with app_graph.service.reading() as view:
        document, _ = manifest.read(view.path)

    body = served.get("/api/graph").json()

    assert body == {
        "published": True,
        "path": str(tmp_path / "relate" / "graph"),
        "name": app_graph.lineage.system,
        "checkpoint": f"checkpoint-{head.id}",
        "checkpoint_id": head.id,
        "generation": 2,
        "head_generation": 2,
        "published_at": document.published_at.isoformat(),
        "graph_model": GRAPH_MODEL,
        "nodes": {"Term": 1},
        "relationships": {},
        "project_copy": str(tmp_path / "copies"),
    }


def test_a_generation_a_job_published_is_the_head_until_the_app_serves_it(
    served: TestClient, app_graph: AppGraph, tmp_path: Path
) -> None:
    published = _job_publishes(app_graph, tmp_path / "job")

    body = served.get("/api/graph").json()
    assert (body["generation"], body["head_generation"]) == (1, published)

    app_graph.service.catch_up()
    body = served.get("/api/graph").json()
    assert (body["generation"], body["head_generation"]) == (published, published)
    assert body["checkpoint_id"] == app_graph.service.head.id


def test_without_a_graph_service_the_route_answers_503(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(graph, "graph_mode", lambda: True)
    app = FastAPI()
    app.include_router(graph.router, prefix="/api")
    assert TestClient(app).get("/api/graph").status_code == 503
