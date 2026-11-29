# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The suggestion routes, behind the app's identity check and the route
permissions it ships, against the session's store."""

from __future__ import annotations

import hashlib
import hmac
import os
import time
import uuid
from collections.abc import Iterator
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient

from auto_ontology.dal import custom_analyses as ca
from auto_ontology.hopsworks import identity
from auto_ontology.server import authz
from auto_ontology.server.custom_analyses import router as module

KEY = "app-secret"
SYSTEM = "sales-ontology"


def _signed(username: str) -> dict[str, str]:
    now = int(time.time())
    signature = hmac.new(
        KEY.encode(), f"{username}\n{now}".encode(), hashlib.sha256
    ).hexdigest()
    return {
        "X-Hopsworks-User": username,
        "X-Hopsworks-User-Time": str(now),
        "X-Hopsworks-User-Signature": signature,
    }


# The app refuses a signature older than a few minutes, so each request signs
# anew rather than reusing headers made when the module was imported.
OWNER, SCIENTIST, OBSERVER = "owner", "scientist", "observer"


class Jobs:
    """Records the job starts; ``result`` is what a start returns or raises."""

    def __init__(self) -> None:
        self.started: list[tuple[str, str | None]] = []
        self.result: bool | Exception = True

    def __call__(self, step: str, args: str | None = None) -> bool:
        self.started.append((step, args))
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


class Project:
    def __init__(
        self, rows: list[dict[str, Any]] | Exception, build: int | None = 7
    ) -> None:
        self.rows = rows
        self.build = build
        self.asked: list[dict[str, Any]] = []

    def query(self, **request: Any) -> list[dict[str, Any]]:
        self.asked.append(request)
        if isinstance(self.rows, Exception):
            raise self.rows
        return self.rows

    def serving(self) -> SimpleNamespace:
        if self.build is None:
            raise RuntimeError("no valid build")
        return SimpleNamespace(build_id=self.build, stale=False)


@pytest.fixture(autouse=True)
def require_store() -> None:
    if not os.environ.get("MYSQL_USER"):
        pytest.skip("MYSQL_* not set")


@pytest.fixture
def database() -> Iterator[str]:
    name = f"retail_{uuid.uuid4().hex[:8]}"
    yield name
    for row in ca.list_suggestions(name):
        ca.delete_custom_analysis_node(row["id"])


@pytest.fixture
def jobs(monkeypatch: pytest.MonkeyPatch) -> Jobs:
    from auto_ontology.hopsworks import jobs as hopsworks_jobs

    found = Jobs()
    monkeypatch.setattr(hopsworks_jobs, "start_pipeline_job", found)
    return found


@pytest.fixture
def vectors(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, str]]:
    seen: list[tuple[str, str]] = []
    monkeypatch.setattr(
        module,
        "_embed",
        lambda row: seen.append(("embed", row["structured_query"]["database"])),
    )
    monkeypatch.setattr(
        module, "_unembed", lambda found: seen.append(("unembed", found))
    )
    return seen


@pytest.fixture
def projects(monkeypatch: pytest.MonkeyPatch) -> dict[str, Project]:
    from auto_ontology.hopsworks import client, config

    found: dict[str, Project] = {}
    layer = SimpleNamespace(get_project=found.get)
    monkeypatch.setattr(
        client, "login", lambda: SimpleNamespace(get_semantic_layer_api=lambda: layer)
    )
    monkeypatch.setattr(config, "load", lambda: SimpleNamespace(name=SYSTEM))
    return found


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.setenv(identity.KEY_ENV, KEY)
    monkeypatch.delenv("ONTOLOGY_DEV_USER", raising=False)
    roles = {"owner": "admin", "scientist": "editor", "observer": "reader"}
    monkeypatch.setattr(identity.member_roles, "role", roles.get)
    app = FastAPI(dependencies=[Depends(authz.authorize)])
    app.add_middleware(authz.IdentityMiddleware)
    app.include_router(module.router, prefix="/api")
    return TestClient(app)


def _suggest(database: str, name: str = "by_country") -> dict[str, Any]:
    return ca.insert_suggestion(
        f"Revenue by country {name} {database}",
        "Where the money comes from.",
        {
            "database": database,
            "name": name,
            "question": "Revenue by country?",
            "metrics": ["total_revenue"],
            "group_by": ["customer_id__country"],
            "where": [],
            "order_by": [],
            "limit": None,
            "why": "Where the money comes from.",
            "source": "model",
            "model": "m",
        },
    )


def test_members_who_chat_list_a_databases_suggestions(
    client: TestClient, database: str
) -> None:
    first = _suggest(database, "a")
    second = _suggest(database, "b")
    ca.set_suggestion_state(second["id"], "certified")
    _suggest(f"{database}_other")

    for caller in (OWNER, SCIENTIST):
        response = client.get(
            "/api/custom-analyses/suggestions",
            params={"database": database},
            headers=_signed(caller),
        )
        assert response.status_code == 200
        assert [row["id"] for row in response.json()["data"]] == [
            first["id"],
            second["id"],
        ]
    certified = client.get(
        "/api/custom-analyses/suggestions",
        params={"database": database, "state": "certified,rejected"},
        headers=_signed(SCIENTIST),
    ).json()
    assert [row["id"] for row in certified["data"]] == [second["id"]]
    assert certified["count"] == 1
    ca.delete_custom_analysis_node(ca.list_suggestions(f"{database}_other")[0]["id"])


def test_an_observer_cannot_list_certify_reject_or_run(
    client: TestClient, database: str, jobs: Jobs
) -> None:
    row = _suggest(database)

    assert (
        client.get(
            "/api/custom-analyses/suggestions", headers=_signed(OBSERVER)
        ).status_code
        == 403
    )
    for action in ("certify", "reject", "run"):
        response = client.post(
            f"/api/custom-analyses/{row['id']}/{action}", headers=_signed(OBSERVER)
        )
        assert response.status_code == 403, action
    assert ca.get_suggestion(row["id"])["state"] == "suggested"
    assert jobs.started == []


def test_certifying_embeds_it_and_starts_the_publication(
    client: TestClient, database: str, jobs: Jobs, vectors: list
) -> None:
    row = _suggest(database)

    response = client.post(
        f"/api/custom-analyses/{row['id']}/certify", headers=_signed(SCIENTIST)
    )

    assert response.status_code == 200
    body = response.json()["data"]
    assert body["analysis"]["state"] == "certified"
    assert body["publication"] == module.STARTED
    assert ca.get_suggestion(row["id"])["state"] == "certified"
    assert vectors == [("embed", database)]
    assert jobs.started == [("compile", "--publish-only")]


@pytest.mark.parametrize(
    ("result", "publication"),
    [(False, module.JOB_ACTIVE), (RuntimeError("401"), module.NOT_STARTED)],
)
def test_rejecting_removes_its_vector_and_says_how_publication_went(
    client: TestClient,
    database: str,
    jobs: Jobs,
    vectors: list,
    result: bool | Exception,
    publication: str,
) -> None:
    row = _suggest(database)
    jobs.result = result

    response = client.post(
        f"/api/custom-analyses/{row['id']}/reject", headers=_signed(OWNER)
    )

    assert response.status_code == 200
    assert response.json()["data"]["publication"] == publication
    assert ca.get_suggestion(row["id"])["state"] == "rejected"
    assert vectors == [("unembed", row["id"])]


def test_only_a_suggestion_is_certified(
    client: TestClient, jobs: Jobs, vectors: list
) -> None:
    missing = str(uuid.uuid4())

    response = client.post(
        f"/api/custom-analyses/{missing}/certify", headers=_signed(OWNER)
    )

    assert response.status_code == 404
    assert (jobs.started, vectors) == ([], [])


def test_running_one_returns_its_saved_querys_rows(
    client: TestClient, database: str, projects: dict[str, Project], monkeypatch
) -> None:
    from auto_ontology.hopsworks.semantic_bridge import project_name

    monkeypatch.setattr(module, "MAX_ROWS", 2)
    row = _suggest(database)
    name = project_name(f"{SYSTEM}_{database}")
    project = projects[name] = Project(
        [{"country": "SE", "total_revenue": 3}, {"country": "DE", "total_revenue": 2}]
        + [{"country": "FR", "total_revenue": 1}]
    )

    response = client.post(
        f"/api/custom-analyses/{row['id']}/run", headers=_signed(SCIENTIST)
    )

    assert response.status_code == 200
    data = response.json()["data"]
    sources = data.pop("sources")
    assert data == {
        "semantic_project": name,
        "saved_query": "by_country",
        "columns": ["country", "total_revenue"],
        "rows": [
            {"country": "SE", "total_revenue": 3},
            {"country": "DE", "total_revenue": 2},
        ],
        "truncated": True,
    }
    assert project.asked == [{"saved_query": "by_country", "dataframe_type": "python"}]
    assert sources["question"] == "Revenue by country?"
    assert sources["semantic_query"] == {
        "project": name,
        "saved_query": "by_country",
        "build": 7,
    }
    assert (sources["statements"], sources["analyses_used"]) == ([], [])
    assert set(sources["models"].values()) == {None}
    assert sources["started_at"] <= sources["finished_at"]


def test_a_run_whose_build_cannot_be_read_still_names_its_project(
    client: TestClient, database: str, projects: dict[str, Project]
) -> None:
    from auto_ontology.hopsworks.semantic_bridge import project_name

    row = _suggest(database)
    name = project_name(f"{SYSTEM}_{database}")
    projects[name] = Project([{"country": "SE", "total_revenue": 3}], build=None)

    response = client.post(
        f"/api/custom-analyses/{row['id']}/run", headers=_signed(SCIENTIST)
    )

    assert response.status_code == 200
    assert response.json()["data"]["sources"]["semantic_query"] == {
        "project": name,
        "saved_query": "by_country",
        "build": None,
    }


def test_running_one_fails_plainly(
    client: TestClient, database: str, projects: dict[str, Project]
) -> None:
    from auto_ontology.hopsworks.semantic_bridge import project_name

    row = _suggest(database)
    url = f"/api/custom-analyses/{row['id']}/run"

    assert client.post(url, headers=_signed(SCIENTIST)).status_code == 404

    projects[project_name(f"{SYSTEM}_{database}")] = Project(RuntimeError("Trino down"))
    failed = client.post(url, headers=_signed(SCIENTIST))
    assert failed.status_code == 502
    assert "Trino down" in failed.json()["detail"]

    ca.set_suggestion_state(row["id"], "rejected")
    assert client.post(url, headers=_signed(SCIENTIST)).status_code == 409
