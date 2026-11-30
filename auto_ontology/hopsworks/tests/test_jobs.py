# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Arguments for the pipeline job runs the app starts."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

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


def test_the_graph_job_is_not_started_while_the_ontology_is_on_relate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from auto_ontology.hopsworks import jobs

    def start(step: str, args: str | None = None) -> bool:
        raise AssertionError(f"started the {step} job")

    monkeypatch.setenv("AUTO_ONTOLOGY_DAL", "graph")
    monkeypatch.setattr(jobs, "start_pipeline_job", start)
    assert jobs.start_graph_job() is False
