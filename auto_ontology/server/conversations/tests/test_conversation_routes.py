# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The conversations routes as a client sees them: what each answers, field
for field, through the app's identity check.

A conversation's row is on the session's store and its messages are files in
a directory of the test's own (``chat_directory``). The bodies asserted here
are the ones the routes answered while the messages were a RonDB table.
"""

from __future__ import annotations

import hashlib
import hmac
import os
import re
import time
import uuid
from datetime import datetime
from typing import Any

import pytest
from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient

from auto_ontology.hopsworks import identity
from auto_ontology.server import authz
from auto_ontology.server.conversations import router as conversations

pytestmark = [
    pytest.mark.skipif(not os.environ.get("MYSQL_USER"), reason="MYSQL_* not set"),
    pytest.mark.usefixtures("chat_directory"),
]

KEY = "app-secret"
OWNER, OTHER = "owner_member", "other_member"

CONVERSATION_FIELDS = ["id", "user_id", "title", "created_at", "updated_at"]
MESSAGE_FIELDS = [
    "id",
    "conversation_id",
    "role",
    "content",
    "sql_code",
    "sql_response",
    "created_at",
    "sources",
]
#: A UTC instant as the routes answer it.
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
    app.include_router(conversations.router, prefix="/api")
    return TestClient(app)


def _create(client: TestClient, title: str | None, user: str = OWNER) -> dict[str, Any]:
    response = client.post(
        "/api/conversations", json={"title": title}, headers=_signed(user)
    )
    assert response.status_code == 201
    return response.json()


def _post(client: TestClient, conversation_id: str, body: dict[str, Any]) -> Any:
    return client.post(
        f"/api/conversations/{conversation_id}/messages",
        json=body,
        headers=_signed(OWNER),
    )


def test_a_conversation_is_created_listed_renamed_and_deleted(
    client: TestClient,
) -> None:
    created = _create(client, "Revenue")
    assert list(created) == CONVERSATION_FIELDS
    assert (created["user_id"], created["title"]) == (OWNER, "Revenue")
    assert INSTANT.match(created["created_at"]) and INSTANT.match(created["updated_at"])
    uuid.UUID(created["id"])
    untitled = _create(client, None)
    assert untitled["title"] == ""

    listed = client.get("/api/conversations", headers=_signed(OWNER)).json()
    assert [list(row) for row in listed] == [CONVERSATION_FIELDS] * 2
    assert {row["id"] for row in listed} == {created["id"], untitled["id"]}
    assert client.get("/api/conversations", headers=_signed(OTHER)).json() == []

    path = f"/api/conversations/{created['id']}"
    renamed = client.patch(path, json={"title": "Margin"}, headers=_signed(OWNER))
    assert renamed.status_code == 200
    assert list(renamed.json()) == CONVERSATION_FIELDS
    assert renamed.json()["title"] == "Margin"
    assert (
        client.patch(path, json={"title": "x"}, headers=_signed(OTHER)).status_code
        == 404
    )

    assert client.delete(path, headers=_signed(OTHER)).status_code == 404
    deleted = client.delete(path, headers=_signed(OWNER))
    assert (deleted.status_code, deleted.content) == (204, b"")
    assert client.get(path, headers=_signed(OWNER)).status_code == 404
    assert client.delete(path, headers=_signed(OWNER)).status_code == 404
    remaining = client.get("/api/conversations", headers=_signed(OWNER)).json()
    assert [row["id"] for row in remaining] == [untitled["id"]]


def test_messages_are_appended_and_read_back_oldest_first(client: TestClient) -> None:
    conversation = _create(client, "Revenue")
    posted = [
        _post(client, conversation["id"], body)
        for body in (
            {"role": "user", "content": "Revenue in June?"},
            {
                "role": "assistant",
                "content": "It was 12.",
                "sql_code": "SELECT sum(amount) FROM payment",
            },
            {"role": "assistant", "sql_response": '[{"sum": 12}]'},
        )
    ]
    assert [response.status_code for response in posted] == [201, 201, 201]
    bodies = [response.json() for response in posted]
    for body in bodies:
        assert list(body) == MESSAGE_FIELDS
        assert body["conversation_id"] == conversation["id"]
        assert INSTANT.match(body["created_at"])
        uuid.UUID(body["id"])
    assert [
        {key: body[key] for key in MESSAGE_FIELDS[2:6] + ["sources"]} for body in bodies
    ] == [
        {
            "role": "user",
            "content": "Revenue in June?",
            "sql_code": None,
            "sql_response": None,
            "sources": None,
        },
        {
            "role": "assistant",
            "content": "It was 12.",
            "sql_code": "SELECT sum(amount) FROM payment",
            "sql_response": None,
            "sources": None,
        },
        {
            "role": "assistant",
            "content": "",
            "sql_code": None,
            "sql_response": '[{"sum": 12}]',
            "sources": None,
        },
    ]

    read = client.get(
        f"/api/conversations/{conversation['id']}", headers=_signed(OWNER)
    )
    assert read.status_code == 200
    assert list(read.json()) == CONVERSATION_FIELDS + ["messages"]
    assert read.json()["messages"] == bodies
    # A message touches its conversation.
    assert datetime.fromisoformat(read.json()["updated_at"]) > datetime.fromisoformat(
        conversation["updated_at"]
    )
    assert (
        client.get(
            f"/api/conversations/{conversation['id']}", headers=_signed(OTHER)
        ).status_code
        == 404
    )


def test_a_message_for_a_conversation_the_caller_does_not_own_is_refused(
    client: TestClient,
) -> None:
    conversation = _create(client, "Theirs", user=OTHER)
    body = {"role": "user", "content": "mine now"}
    for conversation_id in (conversation["id"], str(uuid.uuid4()), "no-such-id"):
        assert _post(client, conversation_id, body).status_code == 404
    read = client.get(
        f"/api/conversations/{conversation['id']}", headers=_signed(OTHER)
    )
    assert read.json()["messages"] == []


def test_a_deleted_conversation_s_messages_are_gone(client: TestClient) -> None:
    """The id is the client's in a chat turn, so a later conversation can
    carry a deleted one's id: it starts empty."""
    from auto_ontology.server.chat import conversation_dal as dal

    conversation_id = uuid.uuid4()
    path = f"/api/conversations/{conversation_id}"
    dal.prepare_conversation(
        conversation_id=conversation_id,
        user_id=OWNER,
        question="Revenue in June?",
        source="app",
    )
    assert len(client.get(path, headers=_signed(OWNER)).json()["messages"]) == 1
    assert client.delete(path, headers=_signed(OWNER)).status_code == 204

    again = dal.prepare_conversation(
        conversation_id=conversation_id,
        user_id=OWNER,
        question="And in July?",
        source="app",
    )
    assert again.history == []
    messages = client.get(path, headers=_signed(OWNER)).json()["messages"]
    assert [message["content"] for message in messages] == ["And in July?"]
