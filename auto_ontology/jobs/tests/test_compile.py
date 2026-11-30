# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What the compile job publishes to the semantic layer, and when."""

from __future__ import annotations

import contextlib

import pytest

from auto_ontology.jobs import compile as compile_job
from auto_ontology.jobs.runtime import UNPUBLISHED


@pytest.fixture
def calls(monkeypatch: pytest.MonkeyPatch) -> list[object]:
    seen: list[object] = []

    def compiled(database_name: str) -> int:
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
    monkeypatch.setattr(compile_job.embed, "reconcile_all", lambda: 0)
    monkeypatch.setattr(compile_job, "run_pii_propagation", lambda stage: None)
    monkeypatch.setattr(compile_job, "replay_rules", lambda stage: None)
    monkeypatch.setattr(
        compile_job,
        "propose_entity_columns",
        lambda names: seen.append(("propose", list(names))),
    )
    monkeypatch.setattr(compile_job, "resolve_entities", lambda: seen.append("resolve"))
    monkeypatch.setattr(
        compile_job,
        "publish_compiled",
        lambda names, suggester: seen.append(("publish", names, suggester.generate)),
    )
    monkeypatch.setattr(compile_job, "start_graph_job", lambda: seen.append("graph"))
    return seen


def test_compiled_databases_are_published_and_resolved_before_the_graph_job(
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
        "graph",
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

    assert calls == [("publish", ["retail", "sales"], False), "graph"]
