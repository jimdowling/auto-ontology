# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What the compile job publishes to the semantic layer, and when."""

from __future__ import annotations

import contextlib
import functools
from collections.abc import Callable

import pytest

from auto_ontology.ingestion_service import history
from auto_ontology.jobs import compile as compile_job
from auto_ontology.jobs.runtime import UNPUBLISHED


@pytest.fixture
def calls(monkeypatch: pytest.MonkeyPatch) -> list[object]:
    seen: list[object] = []

    def compiled(database_name: str, **_: object) -> int:
        seen.append(("compile", database_name))
        if database_name == "crm":
            raise RuntimeError("the LLM timed out")
        return 3

    monkeypatch.setattr(
        compile_job,
        "pipeline",
        lambda kind, wait_seconds=0: contextlib.nullcontext(UNPUBLISHED),
    )
    monkeypatch.setattr(compile_job, "is_semantic_compilation_enabled", lambda: True)
    monkeypatch.setattr(
        compile_job.embed, "database_names", lambda: ["crm", "retail", "sales"]
    )
    monkeypatch.setattr(compile_job, "record_run_start", lambda: "run")
    monkeypatch.setattr(compile_job, "record_progress", lambda *args: None)
    monkeypatch.setattr(compile_job, "record_run_finish", lambda *args: None)
    monkeypatch.setattr(compile_job, "run_semantic_compilation", compiled)
    monkeypatch.setattr(compile_job, "run_pii_propagation", lambda stage: None)
    monkeypatch.setattr(compile_job, "replay_rules", lambda stage: None)
    monkeypatch.setattr(
        compile_job,
        "propose_entity_columns",
        lambda names: (
            seen.append(("propose", list(names))) or compile_job.ProposalReport()
        ),
    )
    monkeypatch.setattr(compile_job, "resolve_entities", lambda: seen.append("resolve"))
    monkeypatch.setattr(
        compile_job,
        "publish_compiled",
        lambda names, suggester: seen.append(("publish", names, suggester.generate)),
    )
    return seen


def test_compiled_databases_are_published_then_resolved(
    calls: list[object],
) -> None:
    assert compile_job.main([]) == 1

    assert calls == [
        ("compile", "crm"),
        ("compile", "retail"),
        ("compile", "sales"),
        ("propose", ["retail", "sales"]),
        ("publish", ["retail", "sales"], True),
        "resolve",
    ]


def test_a_pass_that_is_switched_off_publishes_nothing(
    calls: list[object], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(compile_job, "is_semantic_compilation_enabled", lambda: False)

    assert compile_job.main([]) == 0
    assert calls == []


def test_a_pass_answers_whether_every_database_compiled(
    calls: list[object],
) -> None:
    result = compile_job.compile_pass()
    assert result.succeeded is False
    assert result.compiled == ["retail", "sales"]
    assert not [call for call in calls if call[0] == "publish"]
    assert "resolve" not in calls


def test_publishing_only_compiles_nothing_and_suggests_nothing(
    calls: list[object], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(compile_job, "is_semantic_compilation_enabled", lambda: False)
    monkeypatch.setattr(
        compile_job,
        "list_suggestions",
        lambda: [
            {"structured_query": {"database": "sales"}},
            {"structured_query": {"database": "retail"}},
            {"structured_query": {"database": "sales"}},
        ],
    )

    assert compile_job.main(["--publish-only"]) == 0

    assert calls == [("publish", ["retail", "sales"], False)]


def test_a_pass_records_each_databases_tables_at_most_every_few_seconds(
    calls: list[object], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The stage names the database and its place among the databases; the
    tables done of the total are written for the first and the last table,
    and in between no sooner than the interval after the last write."""
    tables = {"sales": 6, "crm": 2}
    now = [0.0]
    written: list[tuple[object, str, int | None, int | None]] = []

    def record(
        run_id: object, stage: str, done: int | None = None, total: int | None = None
    ) -> None:
        written.append((run_id, stage, done, total))

    def compiled(database_name: str, *, on_progress: Callable[[int, int], None]) -> int:
        total = tables[database_name]
        on_progress(0, total)
        for done in range(1, total + 1):
            now[0] += 2.0
            on_progress(done, total)
        return total

    monkeypatch.setattr(compile_job.embed, "database_names", lambda: list(tables))
    monkeypatch.setattr(compile_job, "run_semantic_compilation", compiled)
    monkeypatch.setattr(compile_job, "record_progress", record)
    monkeypatch.setattr(history, "record_progress", record)
    monkeypatch.setattr(
        compile_job,
        "TableProgress",
        functools.partial(history.TableProgress, interval=5.0, clock=lambda: now[0]),
    )

    assert compile_job.compile_pass().succeeded is True

    sales = "compiling sales (database 1 of 2)"
    crm = "compiling crm (database 2 of 2)"
    assert written == [
        ("run", sales, None, None),
        ("run", sales, 0, 6),
        ("run", sales, 3, 6),
        ("run", sales, 6, 6),
        ("run", crm, None, None),
        ("run", crm, 0, 2),
        ("run", crm, 2, 2),
        ("run", "reconciling vectors", None, None),
        ("run", "tagging", None, None),
        ("run", "proposing entity columns", None, None),
    ]


def test_a_compile_waits_for_the_lease_another_job_holds(
    calls: list[object], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A certification starts resolve, and ingest starts compile: a compile
    started while another job runs waits for it instead of failing."""
    waited: list[float] = []

    def pipeline(kind: str, wait_seconds: float = 0) -> contextlib.nullcontext:
        waited.append(wait_seconds)
        return contextlib.nullcontext(UNPUBLISHED)

    monkeypatch.setattr(compile_job, "pipeline", pipeline)

    compile_job.main([])

    assert waited == [compile_job.JOB_LEASE_WAIT_SECONDS]
    assert compile_job.JOB_LEASE_WAIT_SECONDS > 0
