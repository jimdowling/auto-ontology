# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The model environment :func:`auto_ontology.hopsworks.models.configure` sets."""

from __future__ import annotations

import pytest

from auto_ontology.hopsworks import models
from auto_ontology.hopsworks.config import EmbeddingConfig, ModelConfig, OntologyConfig

OPENAI = "https://api.openai.example/v1"


def _config(
    mode: str,
    dimension: int,
    llm_mode: str = "external",
    llm_fast: ModelConfig | None = None,
) -> OntologyConfig:
    return OntologyConfig(
        name="sales-ontology",
        app="sales-ontology",
        feature_store=None,
        embedding=EmbeddingConfig(
            mode=mode, deployment="nemotronembed", dimension=dimension
        ),
        llm=ModelConfig(mode=llm_mode, deployment="nemotronllm"),
        llm_fast=llm_fast,
    )


def _role(role: str) -> tuple[str, str, str, str]:
    env = models.os.environ
    return (
        env[f"{role}_ENDPOINT"],
        env[f"{role}_API_KEY"],
        env[f"{role}_MODEL"],
        env[f"{role}_HEADERS"],
    )


@pytest.fixture(autouse=True)
def _endpoints(monkeypatch: pytest.MonkeyPatch) -> None:
    # A process environment of its own: configure() sets the model variables
    # of every role, which the embedding tests would otherwise see.
    monkeypatch.setattr(
        models.os,
        "environ",
        {
            "LLM_URL": OPENAI,
            "LLM_MODEL": "gpt-5.4",
            "LLM_API_KEY": "strong-key",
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


def test_both_roles_external_read_their_own_variables() -> None:
    models.os.environ["LLM_FAST_MODEL"] = "gpt-5.4-mini"

    chosen = models.configure(
        _config("external", 1024, llm_fast=ModelConfig(mode="external"))
    )

    assert _role("REASONING") == (OPENAI, "strong-key", "gpt-5.4", "{}")
    # The cheap role takes the strong role's endpoint and key where it has none.
    assert _role("NON_REASONING") == (OPENAI, "strong-key", "gpt-5.4-mini", "{}")
    assert "NON_REASONING_THINKING" not in models.os.environ
    assert chosen == {
        "llm": {"mode": "external", "endpoint": OPENAI, "model": "gpt-5.4"},
        "llm_fast": {"mode": "external", "endpoint": OPENAI, "model": "gpt-5.4-mini"},
        "embedding": {
            "mode": "external",
            "endpoint": "https://embed.example/v1",
            "model": "text-embedding-3-small",
        },
    }


def test_both_roles_local_name_their_own_deployments() -> None:
    chosen = models.configure(
        _config(
            "local",
            2048,
            llm_mode="local",
            llm_fast=ModelConfig(mode="local", deployment="nemotronfast"),
        )
    )

    headers = '{"Authorization": "ApiKey token"}'
    assert _role("REASONING") == (
        "https://serving.example/nemotronllm/v1",
        "token",
        "nemotronllm",
        headers,
    )
    assert _role("NON_REASONING") == (
        "https://serving.example/nemotronfast/v1",
        "token",
        "nemotronfast",
        headers,
    )
    assert models.os.environ["NON_REASONING_THINKING"] == "false"
    assert (chosen["llm"]["mode"], chosen["llm_fast"]["mode"]) == ("local", "local")


def test_a_local_cheap_role_beside_an_external_strong_one_thinks_less() -> None:
    models.configure(
        _config(
            "external",
            1024,
            llm_fast=ModelConfig(mode="local", deployment="nemotronllm"),
        )
    )

    assert _role("REASONING")[:3] == (OPENAI, "strong-key", "gpt-5.4")
    assert _role("NON_REASONING")[2] == "nemotronllm"
    assert models.os.environ["NON_REASONING_THINKING"] == "false"


def test_an_external_cheap_role_beside_a_local_strong_one_never_sends_thinking() -> (
    None
):
    models.os.environ.update(
        LLM_FAST_URL="https://fast.example/v1",
        LLM_FAST_MODEL="small",
        LLM_FAST_API_KEY="fast-key",
    )

    models.configure(
        _config("local", 2048, llm_mode="local", llm_fast=ModelConfig(mode="external"))
    )

    assert _role("REASONING")[2] == "nemotronllm"
    assert _role("NON_REASONING") == (
        "https://fast.example/v1",
        "fast-key",
        "small",
        "{}",
    )
    assert "NON_REASONING_THINKING" not in models.os.environ


def test_without_llm_fast_the_cheap_role_is_the_strong_one() -> None:
    chosen = models.configure(_config("external", 1024))
    assert _role("NON_REASONING") == _role("REASONING")
    assert chosen["llm_fast"] == chosen["llm"]

    models.configure(_config("local", 2048, llm_mode="local"))
    assert _role("NON_REASONING") == _role("REASONING")
    assert models.os.environ["NON_REASONING_THINKING"] == "false"


def test_without_llm_fast_the_cheap_role_still_takes_its_own_model() -> None:
    models.os.environ["LLM_FAST_MODEL"] = "gpt-5.4-mini"

    models.configure(_config("external", 1024))

    assert _role("REASONING")[2] == "gpt-5.4"
    assert _role("NON_REASONING")[2] == "gpt-5.4-mini"


def test_llm_fast_model_in_ontology_yaml_comes_before_the_strong_roles_variable() -> (
    None
):
    models.configure(
        _config(
            "external",
            1024,
            llm_fast=ModelConfig(mode="external", model="gpt-5.4-mini"),
        )
    )

    assert _role("NON_REASONING")[2] == "gpt-5.4-mini"


def test_the_strong_roles_key_goes_only_to_its_own_endpoint() -> None:
    models.os.environ["LLM_FAST_URL"] = "https://fast.example/v1"

    models.configure(_config("external", 1024, llm_fast=ModelConfig(mode="external")))

    assert _role("NON_REASONING")[:3] == ("https://fast.example/v1", "", "gpt-5.4")


def test_an_external_cheap_role_without_an_endpoint_is_refused() -> None:
    del models.os.environ["LLM_URL"]

    with pytest.raises(models.ModelConfigError, match="llm_fast mode is external"):
        models.configure(
            _config(
                "external",
                1024,
                llm_mode="local",
                llm_fast=ModelConfig(mode="external"),
            )
        )


def test_the_summary_carries_no_key() -> None:
    models.os.environ["LLM_FAST_API_KEY"] = "fast-key"

    chosen = models.configure(
        _config("external", 1024, llm_fast=ModelConfig(mode="external"))
    )

    assert "strong-key" not in repr(chosen) and "fast-key" not in repr(chosen)
