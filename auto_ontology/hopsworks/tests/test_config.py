# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""ontology.yaml parsing against the contract."""

from __future__ import annotations

import copy

import pytest

from auto_ontology.hopsworks.config import ConfigError, parse

DOCUMENT = {
    "schema_version": 1,
    "name": "sales-ontology",
    "app": "sales-ontology",
    "feature_store": None,
    "feature_groups": {
        "data_objects": "sales_ontology_data_objects",
        "semantic": "sales_ontology_semantic",
        "version": 1,
    },
    "embedding": {
        "mode": "local",
        "deployment": "nemotronembed",
        "model": "nvidia/Nemotron-3.5-Embed-1B-BF16",
        "dimension": 2048,
        "request": "v1-prefix",
    },
    "llm": {"mode": "local", "deployment": "nemotronllm", "model": None},
    "sources": [{"name": "sales_mysql", "schemas": ["sales"], "table_regex": None}],
    "jobs": {"ingest": "sales-ontology-ingest", "compile": "sales-ontology-compile"},
    "pii_detection": False,
}


def test_the_contract_example_parses() -> None:
    config = parse(copy.deepcopy(DOCUMENT))
    assert config.feature_group_stem == "sales_ontology"
    assert config.embedding.dimension == 2048
    assert config.sources[0].schemas == ("sales",)
    assert config.jobs["compile"] == "sales-ontology-compile"
    assert config.distinct_value_probing is True
    # A system built before tables could be mounted mounts none.
    assert (config.mount_tables, config.describe_tables) == (False, False)
    assert config.entity_resolution_pii is False


def test_the_cheap_llm_role_is_optional() -> None:
    assert parse(copy.deepcopy(DOCUMENT)).llm_fast is None

    config = parse(
        {
            **copy.deepcopy(DOCUMENT),
            "llm": {"mode": "external", "deployment": None, "model": None},
            "llm_fast": {"mode": "local", "deployment": "nemotronllm", "model": None},
        }
    )
    assert config.llm.mode == "external"
    assert (config.llm_fast.mode, config.llm_fast.deployment) == (
        "local",
        "nemotronllm",
    )


def test_every_model_can_be_on_the_llm_gateway() -> None:
    config = parse(
        {
            **copy.deepcopy(DOCUMENT),
            "embedding": {
                "mode": "gateway",
                "model": "openai/text-embedding-3-small",
                "dimension": 1024,
            },
            "llm": {"mode": "gateway", "model": "openai/gpt-5.4"},
            "llm_fast": {"mode": "gateway", "model": "openai/gpt-5.4-mini"},
        }
    )

    assert (config.llm.mode, config.llm.model) == ("gateway", "openai/gpt-5.4")
    assert config.llm_fast.model == "openai/gpt-5.4-mini"
    assert (config.embedding.mode, config.embedding.dimension) == ("gateway", 1024)


def test_embeddings_can_come_from_a_cpu_deployment() -> None:
    config = parse(
        {
            **copy.deepcopy(DOCUMENT),
            "embedding": {
                "mode": "deployment",
                "deployment": "e5baseembed",
                "model": "intfloat/multilingual-e5-base",
                "dimension": 768,
            },
        }
    )

    assert (config.embedding.mode, config.embedding.deployment) == (
        "deployment",
        "e5baseembed",
    )
    assert config.embedding.dimension == 768


def test_without_feature_groups_the_stem_is_the_slug() -> None:
    document = copy.deepcopy(DOCUMENT)
    del document["feature_groups"]
    assert parse(document).feature_group_stem == "sales_ontology"


def test_entity_resolution_of_personal_data_is_switched_on_by_the_build() -> None:
    config = parse({**copy.deepcopy(DOCUMENT), "entity_resolution_pii": True})
    assert config.entity_resolution_pii is True


def test_tables_are_mounted_and_described_only_when_the_build_said_so() -> None:
    mounted = parse({**copy.deepcopy(DOCUMENT), "mount_tables": True})
    assert (mounted.mount_tables, mounted.describe_tables) == (True, False)

    described = parse(
        {**copy.deepcopy(DOCUMENT), "mount_tables": True, "describe_tables": True}
    )
    assert (described.mount_tables, described.describe_tables) == (True, True)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda d: d.update(schema_version=2), "schema_version"),
        (lambda d: d["llm"].update(mode="platform"), "llm.mode"),
        (lambda d: d.update(llm_fast={"mode": "platform"}), "llm_fast.mode"),
        (lambda d: d.update(llm_fast="gpt-5.4-mini"), "llm_fast must be a mapping"),
        (lambda d: d["llm"].update(mode="gateway"), "llm.model must name the model"),
        (
            lambda d: d["embedding"].update(mode="gateway", model=None),
            "embedding.model must name the model",
        ),
        (
            lambda d: d["llm"].update(mode="deployment"),
            "llm.mode must be gateway, external or local, not 'deployment'",
        ),
        (
            lambda d: d["embedding"].update(mode="deployment", deployment=None),
            "embedding.deployment must name the deployment",
        ),
        (
            lambda d: d["embedding"].update(mode="deployment", dimension=None),
            "embedding.dimension must be the size",
        ),
        (
            lambda d: d["embedding"].update(mode="vllm"),
            "embedding.mode must be gateway, external, local or deployment",
        ),
        (lambda d: d["embedding"].update(request="v3"), "embedding.request"),
        (lambda d: d.pop("embedding"), "embedding"),
        (lambda d: d.update(describe_tables=True), "describe_tables needs"),
    ],
)
def test_a_mismatch_is_a_config_error(change, message: str) -> None:
    document = copy.deepcopy(DOCUMENT)
    change(document)
    with pytest.raises(ConfigError, match=message):
        parse(document)


def test_the_app_and_a_job_find_the_same_graph(tmp_path, monkeypatch) -> None:
    from auto_ontology.hopsworks import config

    mount = tmp_path / "hopsfs"
    system = mount / "Resources" / "sales-ontology"
    system.mkdir(parents=True)
    (system / "ontology.yaml").write_text("schema_version: 1\n")
    monkeypatch.setattr(config, "_HOPSFS_MOUNT", mount)

    monkeypatch.chdir(system)
    monkeypatch.delenv("ONTOLOGY_CONFIG", raising=False)
    from_app = config.graph_path(), config.store_root()

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("ONTOLOGY_CONFIG", "Resources/sales-ontology/ontology.yaml")
    from_job = config.graph_path(), config.store_root()

    system = system.resolve()
    assert from_app == from_job == (system / "relate.db", system / "relate" / "graph")
