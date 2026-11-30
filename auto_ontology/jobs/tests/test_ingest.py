# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Which sources one ingest run reads, and how a failure is counted."""

from __future__ import annotations

import contextlib
from types import SimpleNamespace

import pytest

from auto_ontology.jobs import ingest
from auto_ontology.jobs.runtime import UNPUBLISHED, Run


def _unpublished(
    kind: str, wait_seconds: float = 0
) -> contextlib.AbstractContextManager[Run]:
    return contextlib.nullcontext(UNPUBLISHED)


SOURCES = [
    {"name": "sales_mysql", "database_name": "sales"},
    {"name": "crm_pg", "database_name": "crm"},
    {"name": "gone", "database_name": "gone"},
]


@pytest.fixture
def ingested(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    from auto_ontology.connectors import registry, sources
    from auto_ontology.ingestion_service import ingest as ingest_service

    seen: list[str] = []

    def run_ingest(connector: SimpleNamespace) -> None:
        seen.append(connector.database_name)
        if connector.database_name == "crm":
            raise RuntimeError("connection reset")

    monkeypatch.setattr(sources, "list_sources", lambda: SOURCES)
    monkeypatch.setattr(
        registry,
        "get_connectors",
        lambda: [SimpleNamespace(database_name=name) for name in ("crm", "sales")],
    )
    monkeypatch.setattr(ingest_service, "run_ingest", run_ingest)
    return seen


def test_a_failed_or_unreachable_source_does_not_stop_the_rest(
    ingested: list[str],
) -> None:
    assert ingest.ingest_sources() == (1, 2)
    assert ingested == ["crm", "sales"]


def test_one_source_can_be_ingested_alone(ingested: list[str]) -> None:
    assert ingest.ingest_sources("sales_mysql") == (1, 0)
    assert ingested == ["sales"]


def test_an_unknown_source_is_an_error(ingested: list[str]) -> None:
    with pytest.raises(ValueError, match="no source"):
        ingest.ingest_sources("nope")


def test_a_source_ontology_yaml_names_but_cannot_add_fails_the_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from auto_ontology.connectors import sources
    from auto_ontology.hopsworks import config
    from auto_ontology.infra import feature_flags

    monkeypatch.setattr(ingest, "pipeline", _unpublished)
    monkeypatch.setattr(
        config, "load", lambda: SimpleNamespace(sources=(), mount_tables=False)
    )
    monkeypatch.setattr(feature_flags, "seed_from_config", lambda config: None)
    monkeypatch.setattr(sources, "seed_sources", lambda config: ([], ["sales_mysql"]))
    monkeypatch.setattr(ingest, "ingest_sources", lambda only, run: (0, 0))
    assert ingest.main([]) == 1


@pytest.mark.parametrize("switch", [True, False])
def test_the_tables_are_mounted_after_the_rules_when_ontology_yaml_says_so(
    monkeypatch: pytest.MonkeyPatch, switch: bool
) -> None:
    from auto_ontology.connectors import sources
    from auto_ontology.hopsworks import config, jobs, mounting
    from auto_ontology.infra import feature_flags
    from auto_ontology.ingestion_service import config as ingestion_config
    from auto_ontology.ingestion_service import rules

    steps: list[tuple] = []
    monkeypatch.setattr(ingest, "pipeline", _unpublished)
    monkeypatch.setattr(
        config, "load", lambda: SimpleNamespace(sources=(), mount_tables=switch)
    )
    monkeypatch.setattr(feature_flags, "seed_from_config", lambda config: None)
    monkeypatch.setattr(sources, "seed_sources", lambda config: ([], []))
    monkeypatch.setattr(ingest, "ingest_sources", lambda only, run: (1, 0))
    monkeypatch.setattr(rules, "replay_rules", lambda stage: steps.append(("rules",)))
    monkeypatch.setattr(
        mounting, "mount_sources", lambda only: steps.append(("mount", only))
    )
    monkeypatch.setattr(
        ingestion_config, "is_semantic_compilation_enabled", lambda: False
    )
    monkeypatch.setattr(jobs, "start_graph_job", lambda: True)

    assert ingest.main(["--source", "sales_mysql"]) == 0
    expected = [("rules",), ("mount", "sales_mysql")] if switch else [("rules",)]
    assert steps == expected


def test_every_source_is_mounted_and_a_failure_stops_none(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    from auto_ontology.connectors import sources
    from auto_ontology.hopsworks import mounting

    mounted: list[tuple[str, str]] = []

    def mount_source(database_name: str, data_source_name: str) -> tuple[int, int]:
        mounted.append((database_name, data_source_name))
        if database_name == "sales":
            raise RuntimeError("the feature store is unreachable")
        return 2, 0

    monkeypatch.setattr(sources, "list_sources", lambda: SOURCES)
    monkeypatch.setattr(mounting, "mount_source", mount_source)

    mounting.mount_sources()
    assert mounted == [("sales", "sales_mysql"), ("crm", "crm_pg"), ("gone", "gone")]
    assert "Could not mount the tables of sales" in caplog.text

    mounted.clear()
    mounting.mount_sources("crm_pg")
    assert mounted == [("crm", "crm_pg")]
