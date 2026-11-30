# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The model environment :func:`auto_ontology.hopsworks.models.configure` sets."""

from __future__ import annotations

import pytest

from auto_ontology.hopsworks import models
from auto_ontology.hopsworks.config import EmbeddingConfig, ModelConfig, OntologyConfig


def _config(mode: str, dimension: int, llm_mode: str = "external") -> OntologyConfig:
    return OntologyConfig(
        name="sales-ontology",
        app="sales-ontology",
        feature_store=None,
        embedding=EmbeddingConfig(
            mode=mode, deployment="nemotronembed", dimension=dimension
        ),
        llm=ModelConfig(mode=llm_mode, deployment="nemotronllm"),
    )


@pytest.fixture(autouse=True)
def _endpoints(monkeypatch: pytest.MonkeyPatch) -> None:
    # A process environment of its own: configure() sets the model variables
    # of every role, which the embedding tests would otherwise see.
    monkeypatch.setattr(
        models.os,
        "environ",
        {
            "LLM_URL": "https://llm.example/v1",
            "LLM_MODEL": "gpt-5.4-mini",
            "EMBEDDING_URL": "https://embed.example/v1",
            "EMBEDDING_MODEL": "text-embedding-3-small",
        },
    )
    monkeypatch.setattr(
        models,
        "_deployment_endpoint",
        lambda name: (f"https://serving.example/{name}/v1", "token"),
    )
    monkeypatch.setattr(models, "_ca_bundle", lambda: None)


@pytest.mark.parametrize("mode", ["external", "local"])
def test_every_embedding_model_is_asked_for_the_vectors_stores_size(mode: str) -> None:
    models.configure(_config(mode, 1024))
    assert models.os.environ["EMBED_DIMENSIONS"] == "1024"


def test_thinking_is_switched_off_only_for_the_local_deployment() -> None:
    models.configure(_config("local", 2048, llm_mode="local"))
    assert models.os.environ["NON_REASONING_THINKING"] == "false"

    models.configure(_config("external", 1024, llm_mode="external"))
    assert "NON_REASONING_THINKING" not in models.os.environ
