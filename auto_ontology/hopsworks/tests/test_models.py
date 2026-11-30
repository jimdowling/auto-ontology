# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The model environment :func:`auto_ontology.hopsworks.models.configure` sets."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import pytest

from auto_ontology.hopsworks import client as hopsworks_client
from auto_ontology.hopsworks import models
from auto_ontology.hopsworks.config import EmbeddingConfig, ModelConfig, OntologyConfig

OPENAI = "https://api.openai.example/v1"
GATEWAY = "http://istio.example:80/v1/sales/v1/"
GRANTED = {
    "enabled": True,
    "available": True,
    "externalModels": [
        {"name": "openai/gpt-5.4", "provider": "openai", "chat": True},
        {"name": "openai/gpt-5.4-mini", "provider": "openai", "chat": True},
        {"name": "openai/text-embedding-3-small", "provider": "openai"},
    ],
}


def _config(
    mode: str,
    dimension: int,
    llm_mode: str = "external",
    llm_fast: ModelConfig | None = None,
    llm_model: str | None = None,
    embedding_model: str | None = None,
) -> OntologyConfig:
    return OntologyConfig(
        name="sales-ontology",
        app="sales-ontology",
        feature_store=None,
        embedding=EmbeddingConfig(
            mode=mode,
            deployment="nemotronembed",
            model=embedding_model,
            dimension=dimension,
        ),
        llm=ModelConfig(mode=llm_mode, deployment="nemotronllm", model=llm_model),
        llm_fast=llm_fast,
    )


class _ServingApi:
    def __init__(self, state: dict[str, Any]) -> None:
        self.state = state

    def _get_llm_gateway(self) -> dict[str, Any]:
        return self.state


class _OpenAIClient:
    base_url = GATEWAY
    api_key = "serving-key"


class _ModelServing:
    """``hsml.model_serving.ModelServing`` as the gateway mode calls it."""

    def __init__(self, state: dict[str, Any], deployments: tuple[str, ...]) -> None:
        self._serving_api = _ServingApi(state)
        self.deployments = deployments
        self.looked_up: list[str] = []

    def get_deployment(self, name: str) -> object | None:
        self.looked_up.append(name)
        return object() if name in self.deployments else None

    def get_openai_client(self) -> _OpenAIClient:
        return _OpenAIClient()


class _Project:
    def __init__(self, serving: _ModelServing) -> None:
        self.serving = serving

    def get_model_serving(self) -> _ModelServing:
        return self.serving


def _serve(
    monkeypatch: pytest.MonkeyPatch,
    state: dict[str, Any] = GRANTED,
    deployments: tuple[str, ...] = (),
) -> _ModelServing:
    serving = _ModelServing(state, deployments)
    monkeypatch.setattr(hopsworks_client, "login", lambda: _Project(serving))
    return serving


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


def _on_gateway(model: str) -> tuple[str, str, str, str]:
    return (
        GATEWAY,
        "serving-key",
        model,
        json.dumps({"Authorization": "ApiKey serving-key"}),
    )


def test_both_llm_roles_on_the_gateway_read_no_account_variable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _serve(monkeypatch)
    monkeypatch.setattr(models, "_ca_bundle", lambda: "/tmp/ontology-ca-bundle.pem")
    models.os.environ.update(LLM_FAST_URL=OPENAI, LLM_FAST_MODEL="gpt-5.4-nano")

    chosen = models.configure(
        _config(
            "external",
            1024,
            llm_mode="gateway",
            llm_model="openai/gpt-5.4",
            llm_fast=ModelConfig(mode="gateway", model="openai/gpt-5.4-mini"),
        )
    )

    assert _role("REASONING") == _on_gateway("openai/gpt-5.4")
    assert _role("NON_REASONING") == _on_gateway("openai/gpt-5.4-mini")
    assert "NON_REASONING_THINKING" not in models.os.environ
    assert models.os.environ["SSL_CERT_FILE"] == "/tmp/ontology-ca-bundle.pem"
    assert chosen["llm"] == {
        "mode": "gateway",
        "endpoint": GATEWAY,
        "model": "openai/gpt-5.4",
    }
    assert chosen["llm_fast"]["model"] == "openai/gpt-5.4-mini"
    assert "serving-key" not in repr(chosen)


def test_without_llm_fast_the_cheap_role_takes_the_gateway_model_of_llm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _serve(monkeypatch)

    models.configure(_config("external", 1024, "gateway", llm_model="openai/gpt-5.4"))

    assert _role("NON_REASONING") == _role("REASONING")


def test_an_external_cheap_role_beside_a_gateway_llm_reads_only_its_own_variables(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _serve(monkeypatch)
    models.os.environ.update(
        LLM_FAST_URL="https://fast.example/v1",
        LLM_FAST_MODEL="small",
        LLM_FAST_API_KEY="fast-key",
    )
    config = _config(
        "external",
        1024,
        llm_mode="gateway",
        llm_model="openai/gpt-5.4",
        llm_fast=ModelConfig(mode="external"),
    )

    models.configure(config)

    assert _role("REASONING") == _on_gateway("openai/gpt-5.4")
    assert _role("NON_REASONING") == (
        "https://fast.example/v1",
        "fast-key",
        "small",
        "{}",
    )

    # Neither LLM_URL nor the gateway's model name stands in for the cheap role's.
    del models.os.environ["LLM_FAST_URL"]
    with pytest.raises(models.ModelConfigError, match="LLM_FAST_URL or LLM_FAST_MODEL"):
        models.configure(config)


def test_embeddings_on_the_gateway(monkeypatch: pytest.MonkeyPatch) -> None:
    _serve(monkeypatch)

    chosen = models.configure(
        _config("gateway", 1024, embedding_model="openai/text-embedding-3-small")
    )

    assert _role("EMBED") == _on_gateway("openai/text-embedding-3-small")
    assert models.os.environ["EMBED_DIMENSIONS"] == "1024"
    assert _role("REASONING")[:3] == (OPENAI, "strong-key", "gpt-5.4")
    assert chosen["embedding"]["mode"] == "gateway"


@pytest.mark.parametrize(
    ("state", "message"),
    [
        ({**GRANTED, "available": False}, "not available on this cluster"),
        ({**GRANTED, "enabled": False}, "switched off for this project"),
        ({**GRANTED, "reservedDeployment": "v1"}, "'v1' has the LLM gateway's name"),
    ],
)
def test_a_gateway_that_does_not_serve_the_project_is_refused(
    monkeypatch: pytest.MonkeyPatch, state: dict[str, Any], message: str
) -> None:
    _serve(monkeypatch, state)

    with pytest.raises(models.ModelConfigError, match=message):
        models.configure(
            _config("external", 1024, "gateway", llm_model="openai/gpt-5.4")
        )

    assert "REASONING_ENDPOINT" not in models.os.environ


def test_a_model_the_project_is_not_granted_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    serving = _serve(monkeypatch)

    with pytest.raises(models.ModelConfigError) as refused:
        models.configure(
            _config(
                "gateway",
                1024,
                llm_mode="gateway",
                llm_model="openai/gpt-5.5",
                embedding_model="nemotronembed",
            )
        )

    message = str(refused.value)
    assert "llm model 'openai/gpt-5.5'" in message
    assert "llm_fast model 'openai/gpt-5.5'" in message
    assert "embedding model 'nemotronembed'" in message
    assert "Cluster settings, LLM Providers" in message
    assert "granted now: openai/gpt-5.4, openai/gpt-5.4-mini" in message
    assert serving.looked_up == ["nemotronembed"]


class _Deployment:
    def __init__(self, model_server: str) -> None:
        self.model_server = model_server

    def get_inference_url(self) -> str:
        return (
            "https://istio.example/v1/sales/e5baseembed/v1/models/e5baseembed:predict"
        )


def _embedding_deployment(
    monkeypatch: pytest.MonkeyPatch, deployment: _Deployment | None
) -> None:
    serving = SimpleNamespace(
        get_deployment=lambda name: deployment if name == "e5baseembed" else None
    )
    project = SimpleNamespace(get_model_serving=lambda: serving)
    monkeypatch.setattr(hopsworks_client, "login", lambda: project)


def _on_cpu() -> OntologyConfig:
    return OntologyConfig(
        name="sales-ontology",
        app="sales-ontology",
        feature_store=None,
        embedding=EmbeddingConfig(
            mode="deployment",
            deployment="e5baseembed",
            model="intfloat/multilingual-e5-base",
            dimension=768,
        ),
        llm=ModelConfig(mode="external"),
    )


def test_embeddings_from_a_cpu_deployment(monkeypatch: pytest.MonkeyPatch) -> None:
    _embedding_deployment(monkeypatch, _Deployment("PYTHON"))

    chosen = models.configure(_on_cpu())

    env = models.os.environ
    assert env["EMBED_DEPLOYMENT"] == "e5baseembed"
    # The model names the vectors store's space; the predictor writes the
    # e5 prefix, so the text goes without one.
    assert env["EMBED_MODEL"] == "intfloat/multilingual-e5-base"
    assert env["EMBED_TEXT_PREFIX"] == "false"
    assert env["EMBED_DIMENSIONS"] == "768"
    assert env["EMBED_API_KEY"] == ""
    assert chosen["embedding"] == {
        "mode": "deployment",
        "endpoint": "https://istio.example/v1/sales/e5baseembed/v1/models/e5baseembed:predict",
        "model": "intfloat/multilingual-e5-base",
    }


def test_another_embedding_mode_names_no_deployment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _embedding_deployment(monkeypatch, _Deployment("PYTHON"))
    models.configure(_on_cpu())

    models.configure(_config("external", 1024))

    assert "EMBED_DEPLOYMENT" not in models.os.environ
    assert models.os.environ["EMBED_TEXT_PREFIX"] == "true"


@pytest.mark.parametrize(
    ("deployment", "message"),
    [
        (None, "'e5baseembed' does not exist in this project"),
        (_Deployment("VLLM"), "served by VLLM, not a Python predictor"),
    ],
)
def test_an_embedding_deployment_that_cannot_predict_is_refused(
    monkeypatch: pytest.MonkeyPatch, deployment: _Deployment | None, message: str
) -> None:
    _embedding_deployment(monkeypatch, deployment)

    with pytest.raises(models.ModelConfigError, match=message):
        models.configure(_on_cpu())


def test_a_deployment_of_the_project_is_served_by_the_gateway(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _serve(monkeypatch, {**GRANTED, "externalModels": []}, ("nemotronllm",))

    models.configure(_config("external", 1024, "gateway", llm_model="nemotronllm"))

    assert _role("REASONING") == _on_gateway("nemotronllm")
