# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The record of where an answer came from, built from a fake run's outcome,
and the pump that puts it on the run's last event and in the stored turn."""

from __future__ import annotations

import threading
import uuid
from datetime import UTC, datetime
from typing import Any, Iterator

import pytest

from auto_ontology.server.chat import router, sources
from auto_ontology.store.context import GraphNotBoundError
from auto_ontology.server.models import (
    AnswerSources,
    SourceModels,
    SourceSemanticQuery,
)

ASKED = datetime(2026, 11, 29, 10, 0, 0, tzinfo=UTC)
#: Before the pump's fixture replaces it.
ORIGINAL_DATA_SOURCES = sources.data_sources_by_database
ANSWERED = datetime(2026, 11, 29, 10, 0, 14, tzinfo=UTC)

ANSWER_SQL = (
    "WITH recent AS (SELECT * FROM public.rental WHERE rental_date > "
    "now() - interval '30 days') SELECT c.first_name, count(*) AS rentals "
    "FROM recent JOIN customer c ON c.customer_id = recent.customer_id "
    "GROUP BY c.first_name"
)

ANALYSIS = {
    "id": "a-1",
    "name": "Rentals per customer",
    "fingerprint": "f" * 64,
    "stage": "reference",
}


def _run(sql: str, *, answer: bool, **fields: Any) -> dict[str, Any]:
    """A statement as ``recording_runs`` records it."""
    return {
        "sql": sql,
        "database": "pagila",
        "engine": "postgres",
        "kind": "chat SQL",
        "started_at": "2026-11-29T10:00:05+00:00",
        "finished_at": "2026-11-29T10:00:06+00:00",
        "rows": 3,
        "error": None,
        "answer": answer,
        **fields,
    }


class Mounts:
    """A :data:`sources.MountFinder` over a fixed listing; records each ask."""

    def __init__(self, listing: dict[tuple[str | None, str], tuple[str, int]]) -> None:
        self.listing = listing
        self.asked: list[tuple[str, str | None, str]] = []

    def __call__(
        self, data_source: str, schema: str | None, name: str
    ) -> tuple[str, int] | None:
        self.asked.append((data_source, schema, name))
        if name == "broken":
            raise RuntimeError("Hopsworks is down")
        return self.listing.get((schema, name))


def test_an_answer_names_its_statements_tables_and_feature_groups() -> None:
    mounts = Mounts({("public", "rental"): ("rental", 2)})
    record = sources.build_sources(
        question="Who rented most this month?",
        started_at=ASKED,
        finished_at=ANSWERED,
        runs=[
            _run("SELECT DISTINCT rating FROM film", answer=False),
            _run(ANSWER_SQL, answer=True),
        ],
        analyses_used=[ANALYSIS],
        ontology_generation="checkpoint-20261129T094500Z-ab12",
        models=SourceModels(
            reasoning_llm="r-model", non_reasoning_llm="n-model", embedding="e-model"
        ),
        connections={"pagila": "pagila_pg"},
        find_mount=mounts,
    )

    exploration, answer = record.statements
    assert (exploration.role, answer.role) == ("exploration", "answer")
    assert (answer.database, answer.connection, answer.engine, answer.rows) == (
        "pagila",
        "pagila_pg",
        "postgres",
        3,
    )
    tables = {(t.schema_name, t.name): t for t in answer.tables}
    # The CTE is not a table; the table it reads is.
    assert set(tables) == {("public", "rental"), (None, "customer")}
    rental = tables[("public", "rental")]
    assert (rental.mount, rental.feature_group.name, rental.feature_group.version) == (
        "mounted",
        "rental",
        2,
    )
    customer = tables[(None, "customer")]
    assert (customer.mount, customer.feature_group) == ("not_mounted", None)
    for table in answer.tables:
        assert table.read == "live"
        assert table.database == "pagila"
        assert table.read_at == answer.started_at
    assert [t.name for t in exploration.tables] == ["film"]

    assert record.ontology_generation == "checkpoint-20261129T094500Z-ab12"
    assert [a.model_dump() for a in record.analyses_used] == [ANALYSIS]
    assert record.models.reasoning_llm == "r-model"
    assert record.entity_resolutions == []
    assert (record.started_at, record.finished_at) == (ASKED, ANSWERED)
    assert record.semantic_query is None


def test_a_table_whose_mount_cannot_be_told_is_unknown() -> None:
    mounts = Mounts({})
    record = sources.build_sources(
        question="q",
        started_at=ASKED,
        finished_at=ANSWERED,
        runs=[
            _run("SELECT * FROM broken JOIN film USING (id)", answer=True),
            _run("SELECT * FROM album", answer=False, database="chinook"),
            _run(
                "SELECT * FROM film",
                answer=False,
                rows=None,
                error="statement timeout",
            ),
        ],
        connections={"pagila": "pagila_pg"},
        find_mount=mounts,
    )

    first, other_database, failed = record.statements
    assert {(t.name, t.mount) for t in first.tables} == {
        ("broken", "unknown"),
        ("film", "not_mounted"),
    }
    # No data source reads chinook, so nothing can be mounted from it.
    assert (other_database.connection, other_database.tables[0].mount) == (
        None,
        "unknown",
    )
    assert all(data_source == "pagila_pg" for data_source, _, _ in mounts.asked)
    assert (failed.rows, failed.error) == (None, "statement timeout")


def test_an_answer_without_sql_has_no_statements() -> None:
    record = sources.build_sources(
        question="Hello there",
        started_at=ASKED,
        finished_at=ANSWERED,
        runs=[],
        analyses_used=[{**ANALYSIS, "stage": "retrieved"}],
        models=SourceModels(reasoning_llm="r-model"),
    )

    assert record.statements == []
    assert record.semantic_query is None
    assert record.analyses_used[0].stage == "retrieved"
    assert record.models.reasoning_llm == "r-model"


def test_a_saved_query_run_names_its_semantic_project_and_build() -> None:
    record = sources.build_sources(
        question="Revenue by country?",
        started_at=ASKED,
        finished_at=ANSWERED,
        semantic_query=SourceSemanticQuery(
            project="sales_retail", saved_query="by_country", build=7
        ),
        ontology_generation=None,
    )

    assert record.semantic_query.model_dump() == {
        "project": "sales_retail",
        "saved_query": "by_country",
        "build": 7,
    }
    assert record.statements == []
    assert record.ontology_generation is None
    assert record.models.model_dump() == {
        "reasoning_llm": None,
        "non_reasoning_llm": None,
        "embedding": None,
    }


def test_the_entity_resolutions_and_a_skip_are_part_of_the_record() -> None:
    resolution = {
        "mention": "I.B.M.",
        "term_id": "term-1",
        "term": "Customer",
        "entity_id": "e-1",
        "canonical_name": None,
        "method": "embedding",
        "score": 0.91,
        "spellings": [
            {
                "database": "crm",
                "schema_name": None,
                "table": "accounts",
                "column": "name",
                "values": ["IBM", "I.B.M."],
            }
        ],
        "omitted": 0,
    }

    record = sources.build_sources(
        question="Orders of I.B.M.?",
        started_at=ASKED,
        finished_at=ANSWERED,
        entity_resolutions=[resolution],
        entity_resolution_skipped="names were not looked up by embedding: timeout",
    )

    stored = record.model_dump(mode="json")
    assert stored["entity_resolutions"] == [resolution]
    assert stored["entity_resolution_skipped"].startswith("names were not looked up")
    assert AnswerSources.model_validate(stored) == record
    assert (
        sources.build_sources(
            question="q", started_at=ASKED, finished_at=ANSWERED
        ).model_dump()["entity_resolutions"]
        == []
    )


def test_the_record_survives_json_as_it_is_stored() -> None:
    record = sources.build_sources(
        question="q",
        started_at=ASKED,
        finished_at=ANSWERED,
        runs=[_run(ANSWER_SQL, answer=True)],
        connections={"pagila": "pagila_pg"},
        find_mount=Mounts({("public", "rental"): ("rental", 2)}),
    )
    stored = record.model_dump(mode="json")

    assert stored["started_at"] == "2026-11-29T10:00:00Z"
    assert AnswerSources.model_validate(stored) == record


def test_the_models_come_from_the_runtime_configuration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("REASONING_MODEL", "my-reasoner")
    monkeypatch.setenv("NON_REASONING_MODEL", "my-helper")
    monkeypatch.setenv("EMBED_MODEL", "my-embedder")

    assert sources.configured_models().model_dump() == {
        "reasoning_llm": "my-reasoner",
        "non_reasoning_llm": "my-helper",
        "embedding": "my-embedder",
    }


def test_the_generation_is_the_newest_published_checkpoint(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    from auto_ontology.hopsworks import config

    published = tmp_path / "relate.db"
    monkeypatch.setattr(config, "graph_path", lambda: published)
    assert sources.current_generation() is None

    (published / "checkpoint-20261128T100000Z-aa").mkdir(parents=True)
    (published / "checkpoint-20261129T100000Z-bb").mkdir()
    assert sources.current_generation() == "checkpoint-20261129T100000Z-bb"


class HopsworksFakes:
    """The client objects :class:`sources.HopsworksMounts` asks."""

    def __init__(self) -> None:
        self.listings = 0

    def get_feature_groups(self) -> list[Any]:
        from types import SimpleNamespace

        self.listings += 1
        return [
            SimpleNamespace(
                name="rental",
                version=2,
                data_source=SimpleNamespace(group="public", table="rental"),
            )
        ]


def test_hopsworks_mounts_reuse_a_listing_until_it_expires(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace

    from auto_ontology.hopsworks import client, config, mounting

    source = HopsworksFakes()
    monkeypatch.setattr(config, "load", lambda: SimpleNamespace(feature_store=None))
    monkeypatch.setattr(client, "feature_store", lambda name: "store")
    monkeypatch.setattr(mounting, "data_source", lambda store, name: source)
    monkeypatch.setattr(mounting, "feature_class", lambda: object)

    cached = sources.HopsworksMounts()
    assert cached("pagila_pg", None, "rental") == ("rental", 2)
    assert cached("pagila_pg", "public", "customer") is None
    assert source.listings == 1

    expiring = sources.HopsworksMounts(ttl_s=0.0)
    expiring("pagila_pg", None, "rental")
    expiring("pagila_pg", None, "rental")
    assert source.listings == 3


# --------------------------------------------------------------------------
# The pump
# --------------------------------------------------------------------------


@pytest.fixture(name="persisted")
def persisted_fixture(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """Assistant-turn writes, captured; the run's surroundings, fixed."""
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr(
        router, "persist_assistant_result", lambda **kwargs: calls.append(kwargs)
    )
    monkeypatch.setattr(router, "_build_charts_event", lambda *_args: None)
    monkeypatch.setattr(router, "_release", lambda _slot: None)
    monkeypatch.setattr(sources, "current_generation", lambda: "checkpoint-x")
    monkeypatch.setattr(
        sources, "data_sources_by_database", lambda: {"pagila": "pagila_pg"}
    )
    monkeypatch.setattr(
        sources, "mounts", Mounts({("public", "rental"): ("rental", 2)})
    )
    monkeypatch.setattr(
        sources, "configured_models", lambda: SourceModels(reasoning_llm="r")
    )
    return calls


def _pump(events: list[dict[str, Any]] | Exception) -> router._Slot:
    class Worker:
        # In graph mode the record names the worker's generation.
        generation = "checkpoint-x"

        def events(self) -> Iterator[dict[str, Any]]:
            if isinstance(events, Exception):
                raise events
            return iter(events)

    slot = router._Slot(
        key="alice:conv",
        worker=Worker(),  # type: ignore[arg-type]
        user_id="alice",
        conversation_id=uuid.uuid4(),
        analytics_id="analytics",
        question="Who rented most?",
        client_alive=threading.Event(),
        cancelled=threading.Event(),
        released=threading.Event(),
        started_at=ASKED,
    )
    router._pump(slot)
    return slot


def test_the_result_event_carries_the_record_and_the_turn_stores_it(
    persisted: list[dict[str, Any]],
) -> None:
    slot = _pump(
        [
            {
                "type": "result",
                "answer": {
                    "response": "Mary",
                    "sql_code": ANSWER_SQL,
                    "custom_analyses_used": [ANALYSIS],
                },
                "sql_runs": [_run(ANSWER_SQL, answer=True)],
            }
        ]
    )

    [result] = [event for event in slot.buffer if event["type"] == "result"]
    assert "sql_runs" not in result
    record = AnswerSources.model_validate(result["sources"])
    assert record.question == "Who rented most?"
    assert record.ontology_generation == "checkpoint-x"
    assert record.started_at == ASKED
    assert record.finished_at >= ASKED
    assert record.analyses_used[0].id == "a-1"
    assert record.models.reasoning_llm == "r"
    [statement] = record.statements
    assert statement.connection == "pagila_pg"
    assert {(t.name, t.mount) for t in statement.tables} == {
        ("rental", "mounted"),
        ("customer", "not_mounted"),
    }
    assert persisted[0]["sources"] == result["sources"]


def test_a_failed_run_is_recorded_too(persisted: list[dict[str, Any]]) -> None:
    slot = _pump(
        [
            {"type": "sql", "node": "react_sql_agent", "sql": "SELECT 1"},
            {
                "type": "error",
                "message": "Agent failed after format_and_respond: boom",
                "sql_runs": [_run("SELECT 1", answer=True)],
            },
        ]
    )

    [error] = [event for event in slot.buffer if event["type"] == "error"]
    assert [s["sql"] for s in error["sources"]["statements"]] == ["SELECT 1"]
    assert persisted[0]["sources"] == error["sources"]


def test_a_worker_that_fails_still_says_when_and_from_what(
    persisted: list[dict[str, Any]],
) -> None:
    slot = _pump(RuntimeError("worker died"))

    [error] = slot.buffer
    assert error["sources"]["statements"] == []
    assert error["sources"]["question"] == "Who rented most?"
    assert persisted[0]["sources"] == error["sources"]


def test_a_record_that_cannot_be_built_does_not_cost_the_answer(
    persisted: list[dict[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(**_: Any) -> AnswerSources:
        raise ValueError("bad run")

    monkeypatch.setattr(sources, "build_sources", broken)
    slot = _pump([{"type": "result", "answer": {"response": "Mary"}, "sql_runs": []}])

    [result] = slot.buffer
    assert result == {"type": "result", "answer": {"response": "Mary"}}
    assert persisted[0]["response"] == "Mary"
    assert persisted[0]["sources"] is None


def test_a_record_whose_read_meets_no_graph_ends_the_run_without_its_answer(
    persisted: list[dict[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    def unbound() -> list[dict[str, Any]]:
        raise GraphNotBoundError("no graph is bound here")

    monkeypatch.setattr(sources, "data_sources_by_database", ORIGINAL_DATA_SOURCES)
    monkeypatch.setattr("auto_ontology.dal.connections.list_connections", unbound)
    slot = _pump([{"type": "result", "answer": {"response": "Mary"}, "sql_runs": []}])

    [error] = slot.buffer
    assert error == {
        "type": "error",
        "message": "Agent stream failed: no graph is bound here",
    }
    assert persisted[0]["response"] == error["message"]
