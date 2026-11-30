# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""An answer's sources on the chat's final event and in the conversation's
history, through the app's identity check, against the session's store."""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import os
import time
import uuid
from typing import Any, Iterator

import pytest
from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient

from auto_ontology.hopsworks import identity
from auto_ontology.server import authz
from auto_ontology.server.chat import router as chat
from auto_ontology.server.chat import sources
from auto_ontology.server.conversations import router as conversations
from auto_ontology.server.models import AnswerSources, SourceModels

KEY = "app-secret"
SCIENTIST, OTHER = "scientist", "other_scientist"

ANSWER_SQL = (
    "WITH recent AS (SELECT * FROM public.rental) SELECT c.first_name, count(*) "
    "FROM recent JOIN customer c ON c.customer_id = recent.customer_id GROUP BY 1"
)


def _signed(username: str) -> dict[str, str]:
    """Headers signed now: the app refuses a signature a few minutes old, so a
    request never reuses headers made earlier in a long suite."""
    now = int(time.time())
    signature = hmac.new(
        KEY.encode(), f"{username}\n{now}".encode(), hashlib.sha256
    ).hexdigest()
    return {
        "X-Hopsworks-User": username,
        "X-Hopsworks-User-Time": str(now),
        "X-Hopsworks-User-Signature": signature,
    }


class Worker:
    """A chat worker whose run ran ``ANSWER_SQL`` and answered."""

    # In graph mode the record names the worker's generation.
    generation = "checkpoint-gen-1"

    def submit(self, *_args: Any, **_kwargs: Any) -> None:
        pass

    def events(self) -> Iterator[dict[str, Any]]:
        yield {"type": "step", "phase": "start", "node": "react_sql_agent"}
        yield {"type": "sql", "node": "react_sql_agent", "sql": ANSWER_SQL}
        yield {
            "type": "result",
            "answer": {
                "response": "Mary rented most.",
                "sql_code": ANSWER_SQL,
                "custom_analyses_used": [],
            },
            "sql_runs": [
                {
                    "sql": ANSWER_SQL,
                    "database": "pagila",
                    "engine": "postgres",
                    "kind": "chat SQL",
                    "started_at": "2026-11-29T10:00:05+00:00",
                    "finished_at": "2026-11-29T10:00:06+00:00",
                    "rows": 1,
                    "error": None,
                    "answer": True,
                }
            ],
        }


class Pool:
    service = None

    def acquire(self) -> Worker:
        return Worker()

    def return_alive(self, _worker: Worker) -> None:
        pass

    def replace(self, _worker: Worker) -> None:
        pass


@pytest.fixture(autouse=True)
def require_store() -> None:
    if not os.environ.get("MYSQL_USER"):
        pytest.skip("MYSQL_* not set")


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.setenv(identity.KEY_ENV, KEY)
    monkeypatch.delenv("ONTOLOGY_DEV_USER", raising=False)
    monkeypatch.setattr(identity.member_roles, "role", lambda _user: "editor")
    monkeypatch.setattr(chat, "semantic_layer_calculated", lambda: True)
    monkeypatch.setattr(chat, "get_pool", Pool)
    monkeypatch.setattr(sources, "current_generation", lambda: "checkpoint-gen-1")
    monkeypatch.setattr(
        sources, "data_sources_by_database", lambda: {"pagila": "pagila_pg"}
    )
    monkeypatch.setattr(
        sources,
        "mounts",
        lambda _source, schema, name: ("rental", 2) if name == "rental" else None,
    )
    monkeypatch.setattr(
        sources, "configured_models", lambda: SourceModels(reasoning_llm="r-model")
    )
    app = FastAPI(dependencies=[Depends(authz.authorize)])
    app.add_middleware(authz.IdentityMiddleware)
    app.include_router(chat.router, prefix="/api")
    app.include_router(conversations.router, prefix="/api")
    return TestClient(app)


def _events(body: str) -> list[dict[str, Any]]:
    return [
        json.loads(line.removeprefix("data: "))
        for line in body.splitlines()
        if line.startswith("data: ") and line != "data: [DONE]"
    ]


def test_the_final_event_and_the_history_carry_the_answers_sources(
    client: TestClient,
) -> None:
    conversation_id = str(uuid.uuid4())

    response = client.post(
        "/api/chat/completions",
        json={"question": "Who rented most?", "conversation_id": conversation_id},
        headers=_signed(SCIENTIST),
    )

    assert response.status_code == 200
    [result] = [event for event in _events(response.text) if event["type"] == "result"]
    assert "sql_runs" not in result
    record = AnswerSources.model_validate(result["sources"])
    assert record.question == "Who rented most?"
    assert record.ontology_generation == "checkpoint-gen-1"
    [statement] = record.statements
    assert (statement.role, statement.database, statement.connection) == (
        "answer",
        "pagila",
        "pagila_pg",
    )
    assert {
        (t.schema_name, t.name, t.mount, t.feature_group and t.feature_group.version)
        for t in statement.tables
    } == {("public", "rental", "mounted", 2), (None, "customer", "not_mounted", None)}

    history = client.get(
        f"/api/conversations/{conversation_id}", headers=_signed(SCIENTIST)
    )
    assert history.status_code == 200
    messages = history.json()["messages"]
    assert [(m["role"], m["sources"]) for m in messages] == [
        ("user", None),
        ("assistant", result["sources"]),
    ]

    # Another member's request for it answers as if it did not exist.
    assert (
        client.get(
            f"/api/conversations/{conversation_id}", headers=_signed(OTHER)
        ).status_code
        == 404
    )


def test_the_semantic_layer_is_checked_off_the_event_loop(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    where: list[str] = []

    def calculated() -> bool:
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            where.append("thread")
        else:
            where.append("event loop")
        return False

    monkeypatch.setattr(chat, "semantic_layer_calculated", calculated)

    response = client.post(
        "/api/chat/completions",
        json={"question": "Who rented most?"},
        headers=_signed(SCIENTIST),
    )

    assert response.status_code == 409
    assert where == ["thread"]


def test_a_stateless_question_gets_its_sources_on_the_event_only(
    client: TestClient,
) -> None:
    response = client.post(
        "/api/chat/completions",
        json={"question": "Who rented most?"},
        headers=_signed(SCIENTIST),
    )

    assert response.status_code == 200
    [result] = [event for event in _events(response.text) if event["type"] == "result"]
    assert result["sources"]["statements"][0]["sql"] == ANSWER_SQL


RESOLUTION = {
    "mention": "Mary",
    "term_id": "term-1",
    "term": "Customer",
    "entity_id": "e-1",
    "canonical_name": "Mary Smith",
    "method": "normalised",
    "score": 1.0,
    "spellings": [
        {
            "database": "pagila",
            "schema_name": "public",
            "table": "customer",
            "column": "first_name",
            "values": ["MARY", "Mary"],
        }
    ],
    "omitted": 0,
}


class ResolvingWorker(Worker):
    """A run whose first phase resolved a name, and records what it was asked."""

    asked: list[dict[str, Any]] = []

    def submit(self, *_args: Any, **kwargs: Any) -> None:
        ResolvingWorker.asked.append(kwargs)

    def events(self) -> Iterator[dict[str, Any]]:
        yield {
            "type": "entity_resolution",
            "entity_resolutions": [RESOLUTION],
            "entity_resolution_skipped": None,
        }
        yield from super().events()


def test_the_entities_resolved_before_the_agent_are_in_the_sources_only(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    class ResolvingPool(Pool):
        def acquire(self) -> Worker:
            return ResolvingWorker()

    monkeypatch.setattr(chat, "get_pool", ResolvingPool)
    ResolvingWorker.asked.clear()
    conversation_id = str(uuid.uuid4())

    response = client.post(
        "/api/chat/completions",
        json={
            "question": "How much did Mary rent?",
            "conversation_id": conversation_id,
        },
        headers=_signed(SCIENTIST),
    )

    events = _events(response.text)
    assert "entity_resolution" not in {event["type"] for event in events}
    [result] = [event for event in events if event["type"] == "result"]
    record = AnswerSources.model_validate(result["sources"])
    assert [r.model_dump(mode="json") for r in record.entity_resolutions] == [
        RESOLUTION
    ]
    assert record.entity_resolution_skipped is None
    # A Data scientist may not read the values of a column tagged PII.
    assert ResolvingWorker.asked[0]["read_personal"] is False
    history = client.get(
        f"/api/conversations/{conversation_id}", headers=_signed(SCIENTIST)
    ).json()["messages"]
    assert history[1]["sources"]["entity_resolutions"] == [RESOLUTION]
