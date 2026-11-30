# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Arguments for the pipeline job runs the app starts."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from auto_ontology.hopsworks import jobs
from auto_ontology.hopsworks.jobs import run_arguments

JOB = SimpleNamespace(config={"defaultArgs": "--config Resources/sales/ontology.yaml"})


def test_a_run_without_arguments_uses_the_job_defaults() -> None:
    assert run_arguments(JOB, None) is None


def test_extra_arguments_keep_the_config_default() -> None:
    assert (
        run_arguments(JOB, "--source sales_mysql")
        == "--config Resources/sales/ontology.yaml --source sales_mysql"
    )


def test_a_job_without_defaults_gets_the_arguments_alone() -> None:
    assert run_arguments(SimpleNamespace(config={}), "--semantic") == "--semantic"


@pytest.mark.parametrize(
    ("state", "argument", "expected"),
    [
        ("RUNNING", None, True),
        ("RUNNING", "--semantic", True),
        ("RUNNING", "--all", False),
        ("FINISHED", "--semantic", False),
    ],
)
def test_a_run_counts_by_its_state_and_an_argument_it_carries(
    monkeypatch: pytest.MonkeyPatch, state: str, argument: str | None, expected: bool
) -> None:
    older = SimpleNamespace(state="RUNNING", submission_time="1", args="--all")
    latest = SimpleNamespace(
        state=state, submission_time="2", args="--config c.yaml --semantic"
    )
    job = SimpleNamespace(get_executions=lambda: [latest, older])
    monkeypatch.setattr(jobs, "_job", lambda step: job)

    assert jobs.is_running("reset", argument=argument) is expected
