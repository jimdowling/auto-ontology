# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``GET /api/analytics`` as a client sees it: the questions asked, newest
first, paged, with their total.

The questions are files in a directory of the test's own
(``chat_directory``). The bodies asserted here are the ones the route
answered while the questions were a RonDB table.
"""

from __future__ import annotations

import hashlib
import hmac
import os
import re
import time
import uuid
from typing import Any

import pytest
from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient

from auto_ontology.hopsworks import identity
from auto_ontology.server import authz
from auto_ontology.server.chat import conversation_dal
from auto_ontology.server.settings import router as settings

pytestmark = [
    pytest.mark.skipif(not os.environ.get("MYSQL_USER"), reason="MYSQL_* not set"),
    pytest.mark.usefixtures("chat_directory"),
]

KEY = "app-secret"
ADMIN = "analytics_admin"
FIELDS = [
    "id",
    "user_id",
    "source",
    "question",
    "question_timestamp",
    "response",
    "response_timestamp",
    "sql",
    "username",
]
INSTANT = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\.\d{1,6})?Z$")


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


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.setenv(identity.KEY_ENV, KEY)
    monkeypatch.delenv("ONTOLOGY_DEV_USER", raising=False)
    monkeypatch.setattr(identity.member_roles, "role", lambda _user: "admin")
    app = FastAPI(dependencies=[Depends(authz.authorize)])
    app.add_middleware(authz.IdentityMiddleware)
    app.include_router(settings.router, prefix="/api")
    return TestClient(app)


def _listed(client: TestClient, **params: int) -> dict[str, Any]:
    response = client.get("/api/analytics", params=params, headers=_signed(ADMIN))
    assert response.status_code == 200
    assert list(response.json()) == ["data", "total"]
    return response.json()


def _ask() -> None:
    """Three questions, oldest first: a one-shot question that was answered,
    one that was not, and a turn of a conversation."""
    answered = conversation_dal.create_stateless_analytics(
        user_id="alice", question="How many films?", source="cli"
    )
    conversation_dal.persist_analytics_result(
        analytics_id=answered,
        user_id="alice",
        response="1000",
        sql_code="SELECT count(film_id) FROM film",
    )
    conversation_dal.create_stateless_analytics(
        user_id="bob", question="How many actors?", source="api"
    )
    conversation_id = uuid.uuid4()
    turn = conversation_dal.prepare_conversation(
        conversation_id=conversation_id,
        user_id="carol",
        question="Revenue in June?",
        source="app",
    )
    conversation_dal.persist_assistant_result(
        conversation_id=conversation_id,
        user_id="carol",
        analytics_id=turn.analytics_id,
        response="It was 12.",
        sql_code=None,
    )


def test_no_question_asked_lists_nothing(client: TestClient) -> None:
    assert _listed(client) == {"data": [], "total": 0}
    assert _listed(client, skip=0, limit=10) == {"data": [], "total": 0}


def test_the_questions_are_listed_newest_first_with_who_asked(
    client: TestClient,
) -> None:
    _ask()
    listed = _listed(client)

    assert listed["total"] == 3
    rows = listed["data"]
    for row in rows:
        assert list(row) == FIELDS
        assert row["username"] == row["user_id"]
        assert INSTANT.match(row["question_timestamp"])
        uuid.UUID(row["id"])
    assert len({row["id"] for row in rows}) == 3
    assert [
        (
            row["user_id"],
            row["source"],
            row["question"],
            row["response"],
            row["sql"],
            row["response_timestamp"] is not None,
        )
        for row in rows
    ] == [
        ("carol", "app", "Revenue in June?", "It was 12.", None, True),
        ("bob", "api", "How many actors?", None, None, False),
        (
            "alice",
            "cli",
            "How many films?",
            "1000",
            "SELECT count(film_id) FROM film",
            True,
        ),
    ]
    for row in rows:
        answered_at = row["response_timestamp"]
        assert answered_at is None or INSTANT.match(answered_at)


def test_the_listing_is_paged_and_the_total_is_of_all_of_it(
    client: TestClient,
) -> None:
    _ask()
    everything = _listed(client)["data"]

    assert _listed(client, skip=0, limit=2) == {"data": everything[:2], "total": 3}
    assert _listed(client, skip=2, limit=2) == {"data": everything[2:], "total": 3}
    assert _listed(client, skip=1) == {"data": everything[1:], "total": 3}
    assert _listed(client, skip=3, limit=2) == {"data": [], "total": 3}
    assert _listed(client, limit=0) == {"data": [], "total": 3}


def test_an_answer_for_another_member_s_question_is_not_recorded(
    client: TestClient,
) -> None:
    asked = conversation_dal.create_stateless_analytics(
        user_id="alice", question="How many films?", source="cli"
    )
    conversation_dal.persist_analytics_result(
        analytics_id=asked, user_id="mallory", response="42", sql_code=None
    )
    conversation_dal.persist_analytics_result(
        analytics_id=str(uuid.uuid4()), user_id="alice", response="42", sql_code=None
    )

    [row] = _listed(client)["data"]
    assert (row["user_id"], row["response"], row["response_timestamp"]) == (
        "alice",
        None,
        None,
    )


def test_listing_needs_the_permission(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(identity.member_roles, "role", lambda _user: "editor")
    response = client.get("/api/analytics", headers=_signed("an_editor"))
    assert response.status_code == 403
