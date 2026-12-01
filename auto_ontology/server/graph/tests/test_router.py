# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``GET /api/graph``, whose permission is covered by the authz tests, and
the history and restore routes, through the app's permissions."""

from __future__ import annotations

import dataclasses
import shutil
import time
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest
from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient

from auto_ontology.graph import reader
from auto_ontology.hopsworks import identity
from auto_ontology.server import authz, graph_binding
from auto_ontology.server.graph import router as graph
from auto_ontology.store import context, history, manifest
from auto_ontology.store import lease as leases
from auto_ontology.store.files import CHECKPOINT_PREFIX
from auto_ontology.store.graph_schema import GRAPH_MODEL
from auto_ontology.store.history import Head
from auto_ontology.store.serving import WRITE_DEADLINE_SECONDS
from auto_ontology.store.testing import AppGraph
from auto_ontology.store.writer import writer


@pytest.fixture
def served(
    app_graph: AppGraph, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[TestClient]:
    """The app's dependencies and route table, serving ``app_graph``."""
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
    app = FastAPI()
    app.include_router(graph.router, prefix="/api")
    assert TestClient(app).get("/api/graph").status_code == 503


# ---------------------------------------------------------------------------
# History and restore
# ---------------------------------------------------------------------------


@pytest.fixture
def as_role(
    app_graph: AppGraph, monkeypatch: pytest.MonkeyPatch
) -> Callable[[str], TestClient]:
    """A client of the app's identity, permissions and graph binding, as a
    member of the given role."""
    monkeypatch.delenv(identity.KEY_ENV, raising=False)
    monkeypatch.setenv("ONTOLOGY_DEV_USER", "member")
    app = FastAPI(
        dependencies=[
            Depends(authz.authorize),
            Depends(graph_binding.bind_graph, scope="function"),
        ]
    )
    app.add_middleware(authz.IdentityMiddleware)
    graph_binding.register_handlers(app)
    graph_binding.install(
        app, app_graph.service, lease_name=app_graph.lease_name, holder="app"
    )
    app.include_router(graph.router, prefix="/api")

    def client(role: str) -> TestClient:
        monkeypatch.setenv("ONTOLOGY_DEV_ROLE", role)
        return TestClient(app)

    return client


def _probe(app_graph: AppGraph, name: str) -> Head:
    with app_graph.seed(name):
        context.graph().write("CREATE (:Probe {name: $name})", {"name": name})
    return app_graph.service.head


def _probes(app_graph: AppGraph) -> list[str]:
    with app_graph.service.reading() as view:
        rows = view.read("MATCH (p:Probe) RETURN p.name AS name")
    return sorted(row["name"] for row in rows)


def _directory(app_graph: AppGraph, head: Head) -> Path:
    return app_graph.lineage.files.root / f"{CHECKPOINT_PREFIX}{head.id}"


def test_an_admin_restores_a_generation_the_history_lists(
    as_role: Callable[[str], TestClient], app_graph: AppGraph
) -> None:
    first = app_graph.service.head
    good = _probe(app_graph, "good")
    bad = _probe(app_graph, "bad")
    admin = as_role("admin")

    listed = admin.get("/api/graph/history").json()["generations"]
    assert [(g["checkpoint_id"], g["generation"], g["head"]) for g in listed] == [
        (bad.id, 3, True),
        (good.id, 2, False),
        (first.id, 1, False),
    ]
    assert {g["state"] for g in listed} == {"accepted"}

    answer = admin.post("/api/graph/restore", json={"checkpoint_id": good.id})

    assert answer.status_code == 200, answer.text
    body = answer.json()
    assert body == {
        "checkpoint_id": body["checkpoint_id"],
        "generation": 4,
        "epoch": 1,
        "restored_from": good.id,
        "restored_generation": 2,
    }
    assert app_graph.service.head.id == body["checkpoint_id"]
    assert _probes(app_graph) == ["good"]
    [newest, *_] = admin.get("/api/graph/history").json()["generations"]
    assert newest["checkpoint_id"] == body["checkpoint_id"]
    assert newest["origin"] == f"checkpoint {good.id}, generation 2"
    assert history.state(bad.id) == history.ACCEPTED


@pytest.mark.parametrize("role", ["reader", "editor"])
def test_a_reader_and_an_editor_can_neither_list_nor_restore(
    as_role: Callable[[str], TestClient], app_graph: AppGraph, role: str
) -> None:
    good = _probe(app_graph, "good")
    _probe(app_graph, "bad")
    before = history.rows(app_graph.lineage.store)
    member = as_role(role)

    assert member.get("/api/graph/history").status_code == 403
    refused = member.post("/api/graph/restore", json={"checkpoint_id": good.id})

    assert refused.status_code == 403
    assert history.rows(app_graph.lineage.store) == before
    assert _probes(app_graph) == ["bad", "good"]


@pytest.mark.parametrize(
    "checkpoint_id",
    ["../" + "0" * 29, "a" * 16 + "/" + "b" * 15, "..", "", "A" * 32, "a" * 33],
)
def test_an_id_that_is_not_a_checkpoint_id_is_refused(
    as_role: Callable[[str], TestClient], app_graph: AppGraph, checkpoint_id: str
) -> None:
    before = history.rows(app_graph.lineage.store)

    refused = as_role("admin").post(
        "/api/graph/restore", json={"checkpoint_id": checkpoint_id}
    )

    assert refused.status_code == 422
    assert history.rows(app_graph.lineage.store) == before


def test_an_unknown_id_and_a_generation_whose_directory_is_gone_are_not_found(
    as_role: Callable[[str], TestClient], app_graph: AppGraph
) -> None:
    gone = _probe(app_graph, "gone")
    head = _probe(app_graph, "head")
    shutil.rmtree(_directory(app_graph, gone))
    admin = as_role("admin")

    for checkpoint_id in ("f" * 32, gone.id):
        refused = admin.post(
            "/api/graph/restore", json={"checkpoint_id": checkpoint_id}
        )
        assert refused.status_code == 404, refused.text
    listed = admin.get("/api/graph/history").json()["generations"]
    assert gone.id not in {g["checkpoint_id"] for g in listed}
    assert app_graph.service.head == head


def test_a_checkpoint_this_build_cannot_read_or_that_is_damaged_conflicts(
    as_role: Callable[[str], TestClient],
    app_graph: AppGraph,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    damaged = _probe(app_graph, "damaged")
    older = _probe(app_graph, "older-model")
    head = _probe(app_graph, "head")
    [shard] = (_directory(app_graph, damaged) / "nodes").iterdir()
    shard.write_bytes(shard.read_bytes()[::-1])
    admin = as_role("admin")

    refused = admin.post("/api/graph/restore", json={"checkpoint_id": damaged.id})
    assert refused.status_code == 409, refused.text

    lineage = app_graph.service.lineage
    newer = dataclasses.replace(lineage, model=lineage.model + 1)
    monkeypatch.setattr(app_graph.service, "_lineage", newer)
    refused = admin.post("/api/graph/restore", json={"checkpoint_id": older.id})
    assert refused.status_code == 409, refused.text
    assert "graph model" in refused.json()["detail"]
    assert history.head(lineage.store) == head


def test_a_restore_while_a_job_holds_the_lease_is_refused_at_once(
    as_role: Callable[[str], TestClient], app_graph: AppGraph
) -> None:
    good = _probe(app_graph, "good")
    head = _probe(app_graph, "bad")
    admin = as_role("admin")

    with leases.held(app_graph.lease_name, "compile#7@job", poll_seconds=0.05):
        started = time.monotonic()
        refused = admin.post("/api/graph/restore", json={"checkpoint_id": good.id})
        waited = time.monotonic() - started

    assert refused.status_code == 423
    assert waited < WRITE_DEADLINE_SECONDS / 2
    assert refused.json()["holder"] == "compile#7@job"
    assert int(refused.headers["Retry-After"]) >= 1
    assert history.head(app_graph.lineage.store) == head
