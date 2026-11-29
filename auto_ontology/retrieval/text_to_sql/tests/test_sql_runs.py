# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What an answer reports about the SQL it ran: every statement that reached a
database, the one whose rows are the answer, and the tables each one read."""

from __future__ import annotations

import importlib
from datetime import datetime
from types import ModuleType, SimpleNamespace
from typing import Any, Iterator, cast

import pandas as pd
import pytest

from auto_ontology.retrieval.text_to_sql import chat_sql
from auto_ontology.retrieval.text_to_sql.chat_sql import (
    ReadOnlySQLError,
    execute_chat_sql,
    recording_runs,
)
from auto_ontology.retrieval.text_to_sql.react.provenance import tables_read
from auto_ontology.retrieval.text_to_sql.state import TextToSQLPayload
from auto_ontology.utils import llm_invoke


class Connector:
    """Answers every statement with ``rows`` rows, or raises ``failure``."""

    database_name = "pagila"
    dialect = "postgres"

    def __init__(self, rows: int = 2, failure: Exception | None = None) -> None:
        self.rows = rows
        self.failure = failure

    def execute(self, sql: str, **_: Any) -> pd.DataFrame:
        if self.failure is not None:
            raise self.failure
        return pd.DataFrame({"n": range(self.rows)})


@pytest.fixture(autouse=True)
def fixed_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(chat_sql, "get_sql_query_timeout_seconds", lambda: 30)


def test_every_statement_that_reaches_the_database_is_recorded() -> None:
    with recording_runs() as runs:
        execute_chat_sql(Connector(rows=3), "SELECT 1", kind="ReAct agent SQL")
        with pytest.raises(RuntimeError, match="relation"):
            execute_chat_sql(
                Connector(failure=RuntimeError("relation   does not exist")),
                "SELECT * FROM nope",
            )
        # Refused before it ran: nothing reached the database.
        with pytest.raises(ReadOnlySQLError):
            execute_chat_sql(Connector(), "DELETE FROM film")

    assert [
        (run["sql"], run["database"], run["engine"], run["kind"], run["rows"])
        for run in runs
    ] == [
        ("SELECT 1", "pagila", "postgres", "ReAct agent SQL", 3),
        ("SELECT * FROM nope", "pagila", "postgres", "chat SQL", None),
    ]
    assert runs[0]["error"] is None
    assert runs[1]["error"] == "relation does not exist"
    for run in runs:
        started = datetime.fromisoformat(run["started_at"])
        assert started.tzinfo is not None
        assert datetime.fromisoformat(run["finished_at"]) >= started


def test_nothing_is_recorded_outside_a_recording() -> None:
    with recording_runs() as runs:
        pass
    frame = execute_chat_sql(Connector(rows=1), "SELECT 1")

    assert len(frame) == 1
    assert runs == []


@pytest.fixture(name="main")
def main_fixture(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    """The agent entry point, imported without a configured LLM."""
    monkeypatch.setattr(llm_invoke, "get_llm_client", lambda **_kwargs: None)
    monkeypatch.setattr(
        llm_invoke, "get_non_reasoning_llm_client", lambda **_kwargs: None
    )
    return importlib.import_module("auto_ontology.retrieval.text_to_sql.main")


def _stream(
    main: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    statements: list[str],
    answer: str | None,
    fail: bool = False,
) -> list[dict[str, Any]]:
    """Run a pipeline whose agent step runs ``statements`` and submits
    ``answer``, then raises in the next step when ``fail``."""

    def steps(_state: Any, _steps: Any) -> Iterator[tuple[str, str, Any]]:
        yield ("start", "react_sql_agent", None)
        for sql in statements:
            execute_chat_sql(Connector(), sql)
        path_state = {"sql_code": answer or "", "answer_statement": answer}
        decision = "valid_sql" if answer else "unconstructable"
        yield (
            "end",
            "react_sql_agent",
            {"decision": decision, "path_state": path_state},
        )
        yield ("start", "format_and_respond", None)
        if fail:
            raise RuntimeError("formatting broke")
        yield (
            "end",
            "format_and_respond",
            {"path_state": {"final_response": {"response": "ok", "sql_code": answer}}},
        )

    monkeypatch.setattr(main, "_build_state", lambda payload: {"path_state": {}})
    monkeypatch.setattr(main, "run_steps", steps)
    payload = cast(TextToSQLPayload, {"question": "how many films?"})
    return list(main.stream_agent_response(payload))


def test_the_result_carries_the_runs_with_the_answer_marked(
    main: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    final = "SELECT COUNT(*) FROM film"
    events = _stream(
        main,
        monkeypatch,
        ["SELECT DISTINCT rating FROM film", final, "SELECT 2", final],
        final,
    )

    [result] = [event for event in events if event["type"] == "result"]
    # The same query ran twice (an empty result is checked, then resubmitted):
    # the last run is the one the answer's rows came from.
    assert [run["answer"] for run in result["sql_runs"]] == [False, False, False, True]
    assert "sql_runs" not in result["answer"]


def test_an_unanswered_question_marks_no_run(
    main: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    events = _stream(main, monkeypatch, ["SELECT 1"], None)

    [result] = [event for event in events if event["type"] == "result"]
    assert [run["answer"] for run in result["sql_runs"]] == [False]


def test_a_failed_run_still_reports_what_it_ran(
    main: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    final = "SELECT COUNT(*) FROM film"
    events = _stream(main, monkeypatch, [final], final, fail=True)

    [error] = [event for event in events if event["type"] == "error"]
    assert [(run["sql"], run["answer"]) for run in error["sql_runs"]] == [(final, True)]


def test_runs_are_not_recorded_after_the_stream_ends(
    main: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    _stream(main, monkeypatch, ["SELECT 1"], None)

    assert chat_sql._runs.get() is None


@pytest.mark.parametrize(
    ("sql", "dialect", "tables"),
    [
        pytest.param(
            "WITH recent AS (SELECT * FROM public.rental r WHERE r.rental_date > "
            "now() - interval '7 days') SELECT c.first_name, count(*) FROM recent "
            "JOIN customer c ON c.customer_id = recent.customer_id "
            "LEFT JOIN (SELECT * FROM store) s ON s.store_id = c.store_id GROUP BY 1",
            "postgres",
            {("public", "rental"), (None, "customer"), (None, "store")},
            id="cte-join-subquery",
        ),
        pytest.param(
            "WITH unused AS (SELECT * FROM payment) SELECT * FROM film",
            "postgres",
            {(None, "film")},
            id="unread-cte",
        ),
        pytest.param(
            "WITH orders AS (SELECT * FROM orders WHERE total > 0) "
            "SELECT count(*) FROM orders",
            "postgres",
            {(None, "orders")},
            id="cte-shadowing-its-table",
        ),
        pytest.param(
            'SELECT a."Title" FROM "Album" a JOIN Artist ar ON a.ArtistId = ar.ArtistId',
            "sqlite",
            {(None, "Album"), (None, "Artist")},
            id="spelling-kept",
        ),
        pytest.param(
            "SELECT * FROM hive.sales.orders",
            "trino",
            {("sales", "orders")},
            id="catalog-dropped",
        ),
        pytest.param("SELECT 1", "postgres", set(), id="no-table"),
        pytest.param("SELECT FROM WHERE (", "postgres", set(), id="unparseable"),
        pytest.param("SELECT * FROM film", "no-such-dialect", set(), id="dialect"),
        pytest.param(None, "postgres", set(), id="no-sql"),
    ],
)
def test_the_tables_a_statement_reads(
    sql: str | None, dialect: str, tables: set[tuple[str | None, str]]
) -> None:
    found = tables_read(sql, dialect)

    assert set(found) == tables
    assert len(found) == len(tables)


def test_a_connector_without_a_name_is_recorded_as_unknown() -> None:
    nameless = SimpleNamespace(execute=lambda sql, **_: pd.DataFrame({"n": [1]}))
    with recording_runs() as runs:
        execute_chat_sql(nameless, "SELECT 1")

    assert (runs[0]["database"], runs[0]["engine"], runs[0]["rows"]) == (
        None,
        None,
        1,
    )
