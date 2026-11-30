# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The launchers, when a spawned worker process re-runs them."""

from __future__ import annotations

import multiprocessing
import re

import pytest

from auto_ontology.hopsworks import launch
from auto_ontology.hopsworks.config import EmbeddingConfig, ModelConfig, OntologyConfig


def test_a_spawned_child_neither_starts_the_app_nor_runs_a_job(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The chat worker is spawned, and spawn re-runs the system's app.py, which
    # calls app() at import; a second server there fails on the port.
    def refuse(*args: object, **kwargs: object) -> None:
        raise AssertionError("bootstrap ran in a spawned child")

    monkeypatch.setattr(multiprocessing, "parent_process", lambda: object())
    monkeypatch.setattr(launch, "bootstrap", refuse)
    launch.app()
    launch.job("ingest")


def test_the_systems_own_tables_are_its_app_tables_and_vector_tables() -> None:
    config = OntologyConfig(
        name="sales-ontology",
        app="sales-ontology",
        feature_store=None,
        data_objects_fg="sales_ontology_data_objects",
        semantic_fg="sales_ontology_semantic",
        fg_version=1,
        embedding=EmbeddingConfig(mode="external", dimension=1024),
        llm=ModelConfig(mode="external"),
    )
    own = re.compile(launch.own_tables(config, "app_sales_ontology__"))

    for table in (
        "sales_ontology_data_objects_1",
        "sales_ontology_semantic_1",
        "sales_ontology_conversation_1",
        "sales_ontology_conversation_semantic_1",
        "sales_ontology_one_hop_paths_1",
        "app_sales_ontology__term",
        "customer_entity_alias_1",
        "customer_entity_vectors_1",
    ):
        assert own.search(table), table
    for table in (
        "sales_orders",
        "sales_ontology_semantic_2",
        "my_app_sales_ontology__x",
        "customer_entity_alias_2",
    ):
        assert not own.search(table), table


def test_the_graph_step_runs_only_while_the_ontology_is_in_rondb(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("AUTO_ONTOLOGY_DAL", "sql")
    assert launch.job_modules() == launch.JOB_MODULES

    monkeypatch.setenv("AUTO_ONTOLOGY_DAL", "graph")
    assert launch.job_modules() == {
        step: module for step, module in launch.JOB_MODULES.items() if step != "graph"
    }


def test_a_step_the_launcher_does_not_run_exits_before_logging_in(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def bootstrap(argv: list[str], *, job: bool) -> list[str]:
        raise AssertionError("logged in for a step that does not run")

    monkeypatch.setenv("AUTO_ONTOLOGY_DAL", "graph")
    monkeypatch.setattr(launch, "_in_spawned_child", lambda: False)
    monkeypatch.setattr(launch, "bootstrap", bootstrap)

    with pytest.raises(SystemExit, match="each step publishes the graph itself"):
        launch.job("graph")
