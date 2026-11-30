# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Model endpoints for this process, from ``ontology.yaml``.

Auto Ontology reads its models from ``<ROLE>_ENDPOINT``/``_API_KEY``/``_MODEL``
environment triplets (:mod:`auto_ontology.utils.model_config`), at import time.
:func:`configure` sets them before anything imports the model clients, for two
LLM roles and the embedding model. ``llm`` is the strong role (``REASONING``),
``llm_fast`` the cheap one (``NON_REASONING``), which is ``llm`` when
``ontology.yaml`` has no ``llm_fast``. In each mode:

* gateway: the project's LLM gateway, one OpenAI-compatible endpoint, where
  the model is a ``<provider>/<model>`` name a cluster administrator granted
  the project, such as ``openai/gpt-5.4``, or one of the project's
  deployments; authenticated as for local, and no account variable is read;
* local: the project's vLLM deployment the role names, addressed by
  deployment name, authenticated with the process's Hopsworks serving token as
  both the bearer key and an ``ApiKey`` header, over TLS signed by the cluster
  CA;
* external: the endpoint in the member's account variables, ``LLM_URL``/
  ``LLM_MODEL``/``LLM_API_KEY`` for the strong role, ``LLM_FAST_URL``/
  ``LLM_FAST_MODEL``/``LLM_FAST_API_KEY`` for the cheap one, each falling back
  to the strong role's when that is external too, and ``EMBEDDING_URL``/...
  for the embedding model;
* deployment, for the embedding model only: a Python predictor deployment of
  the project on CPU, which answers KServe ``:predict`` rather than the
  OpenAI API, so ``EMBED_DEPLOYMENT`` names it and
  :func:`auto_ontology.utils.embedding.embed_texts` calls its ``predict``
  through the Hopsworks SDK, which authenticates.

The serving token is the execution's own API key (``SERVING_API_KEY``), which
Hopsworks mints without an expiry and deletes when the execution ends, so a
copy taken at start stays valid for the life of the app or job and of the
chat workers it spawns.

Thinking stays on for the strong role and is switched off for a local cheap
role.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from auto_ontology.hopsworks.config import ModelConfig, OntologyConfig

#: An endpoint, its key, the model name and the extra request headers.
Resolved = tuple[str, str, str, dict[str, str]]

#: The LLM gateway's base URL and the serving token; None when no role uses it.
Gateway = tuple[str, str] | None


class ModelConfigError(RuntimeError):
    """A model endpoint ``ontology.yaml`` asks for is not available."""


def _deployment_endpoint(name: str) -> tuple[str, str]:
    from auto_ontology.hopsworks.client import login

    deployment = login().get_model_serving().get_deployment(name)
    if deployment is None:
        raise ModelConfigError(f"deployment {name!r} does not exist in this project")
    client = deployment.get_openai_client()
    return str(client.base_url), client.api_key


def _gateway(models: dict[str, str]) -> tuple[str, str]:
    """The project's LLM gateway, once it serves every model of ``models``
    (role name to model name) to this project.

    Raises :class:`ModelConfigError` naming what a cluster administrator or a
    Data owner has to change.
    """
    from auto_ontology.hopsworks.client import login

    project = login()
    serving = project.get_model_serving()
    # ModelServing.get_llm_gateway() leaves out externalModels and
    # reservedDeployment.
    state = serving._serving_api._get_llm_gateway()
    if not state.get("available"):
        raise ModelConfigError(
            "the LLM gateway is not available on this cluster: ask a cluster "
            "administrator to turn it on, or set the models to external or local"
        )
    if not state.get("enabled"):
        raise ModelConfigError(
            "the LLM gateway is switched off for this project: a Data owner "
            "switches it on in the project's settings, under LLM gateway"
        )
    if state.get("reservedDeployment"):
        raise ModelConfigError(
            f"the deployment {state['reservedDeployment']!r} has the LLM "
            "gateway's name, which stops the gateway for this project: rename "
            "or delete it"
        )
    granted = sorted(model["name"] for model in state.get("externalModels") or ())
    missing = [
        f"{role} model {model!r}"
        for role, model in models.items()
        if model not in granted
        # A deployment's name has no slash; the gateway's own names do.
        and ("/" in model or serving.get_deployment(model) is None)
    ]
    if missing:
        raise ModelConfigError(
            f"{', '.join(missing)}: neither granted to this project on the LLM "
            "gateway nor a deployment of the project. Ask a cluster "
            "administrator to register the provider under Cluster settings, "
            "LLM Providers, and grant the model to this project; granted now: "
            f"{', '.join(granted) or 'none'}"
        )
    client = serving.get_openai_client()
    return str(client.base_url), client.api_key


def _on_gateway(gateway: Gateway, model: str) -> Resolved:
    endpoint, token = gateway
    return endpoint, token, model, {"Authorization": f"ApiKey {token}"}


def _ca_bundle() -> str | None:
    """A CA bundle of the public roots plus the cluster CA, for in-cluster TLS.

    ``SSL_CERT_FILE`` replaces the default trust store, so the cluster CA alone
    would break every external call the process makes.
    """
    from hopsworks_common import client

    verify = getattr(client._get_instance(), "_verify", True)
    if not isinstance(verify, str) or not Path(verify).is_file():
        return None
    import certifi

    bundle = Path(os.environ.get("TMPDIR", "/tmp")) / "ontology-ca-bundle.pem"
    bundle.write_text(
        Path(certifi.where()).read_text() + "\n" + Path(verify).read_text()
    )
    return str(bundle)


def _set(
    role: str, *, endpoint: str, api_key: str, model: str, headers: dict[str, str]
) -> None:
    os.environ[f"{role}_ENDPOINT"] = endpoint
    os.environ[f"{role}_API_KEY"] = api_key
    os.environ[f"{role}_MODEL"] = model
    os.environ[f"{role}_PROVIDER"] = "openai"
    os.environ[f"{role}_HEADERS"] = json.dumps(headers)


def _env(name: str) -> str:
    return os.environ.get(name) or ""


def _local(config: ModelConfig, name: str) -> Resolved:
    if not config.deployment:
        raise ModelConfigError(f"{name} mode is local but no deployment is named")
    endpoint, token = _deployment_endpoint(config.deployment)
    return endpoint, token, config.deployment, {"Authorization": f"ApiKey {token}"}


def _embedding_deployment(config: ModelConfig) -> Resolved:
    """The project's Python deployment ``config`` names: its inference URL,
    which is only logged, no key, and the model that ``ontology.yaml`` says it
    serves, which names the vectors store's space."""
    from auto_ontology.hopsworks.client import login

    deployment = login().get_model_serving().get_deployment(config.deployment)
    if deployment is None:
        raise ModelConfigError(
            f"embedding deployment {config.deployment!r} does not exist in this project"
        )
    if deployment.model_server != "PYTHON":
        raise ModelConfigError(
            f"embedding deployment {config.deployment!r} is served by "
            f"{deployment.model_server}, not a Python predictor; set "
            "embedding.mode to local for a vLLM deployment"
        )
    endpoint = deployment.get_inference_url() or config.deployment
    return endpoint, "", config.model or config.deployment, {}


def _resolve(config: ModelConfig, name: str, prefix: str, gateway: Gateway) -> Resolved:
    if config.mode == "local":
        return _local(config, name)
    if config.mode == "gateway":
        return _on_gateway(gateway, config.model)
    if config.mode == "deployment":
        return _embedding_deployment(config)
    endpoint = _env(f"{prefix}_URL")
    model = _env(f"{prefix}_MODEL") or config.model
    if not endpoint or not model:
        raise ModelConfigError(
            f"{name} mode is external but {prefix}_URL or {prefix}_MODEL is not set"
        )
    return endpoint, _env(f"{prefix}_API_KEY"), model, {}


def _resolve_fast(config: OntologyConfig, gateway: Gateway) -> Resolved:
    """The cheap role, from ``llm_fast``, else ``llm``.

    In external mode beside an external strong role, each ``LLM_FAST_*``
    variable falls back to the strong role's, except that ``LLM_API_KEY`` is
    sent only to ``LLM_URL``: a cheap endpoint of its own gets
    ``LLM_FAST_API_KEY`` or no key. Beside a strong role in another mode it
    reads ``LLM_FAST_*`` and ``llm_fast.model`` only.
    """
    block = config.llm_fast or config.llm
    if block.mode == "local":
        return _local(block, "llm_fast")
    if block.mode == "gateway":
        return _on_gateway(gateway, block.model)
    shared = config.llm.mode == "external"
    strong_endpoint = _env("LLM_URL") if shared else ""
    endpoint = _env("LLM_FAST_URL") or strong_endpoint
    api_key = _env("LLM_FAST_API_KEY") or (
        _env("LLM_API_KEY") if shared and endpoint == strong_endpoint else ""
    )
    model = _env("LLM_FAST_MODEL") or (
        config.llm_fast.model if config.llm_fast else None
    )
    if shared:
        model = model or _env("LLM_MODEL") or config.llm.model
    if not endpoint or not model:
        raise ModelConfigError(
            "llm_fast mode is external but neither LLM_FAST_URL nor LLM_URL, or "
            "neither LLM_FAST_MODEL nor LLM_MODEL, is set"
            if shared
            else "llm_fast mode is external but LLM_FAST_URL or LLM_FAST_MODEL "
            "is not set"
        )
    return endpoint, api_key, model, {}


def configure(config: OntologyConfig) -> dict[str, Any]:
    """Set the model environment for this process; returns the mode, endpoint and
    model of ``llm``, ``llm_fast`` and ``embedding``, never a key.

    Raises :class:`ModelConfigError` when a configured deployment is missing,
    an embedding deployment is not a Python predictor, an external endpoint is
    not set, or the project's LLM gateway does not serve a model set to
    gateway.
    """
    fast = config.llm_fast or config.llm
    on_gateway = {
        name: block.model
        for name, block in (
            ("llm", config.llm),
            ("llm_fast", fast),
            ("embedding", config.embedding),
        )
        if block.mode == "gateway"
    }
    gateway = _gateway(on_gateway) if on_gateway else None
    chosen: dict[str, Any] = {}
    for name, role, mode, (endpoint, api_key, model, headers) in (
        (
            "llm",
            "REASONING",
            config.llm.mode,
            _resolve(config.llm, "llm", "LLM", gateway),
        ),
        ("llm_fast", "NON_REASONING", fast.mode, _resolve_fast(config, gateway)),
        (
            "embedding",
            "EMBED",
            config.embedding.mode,
            _resolve(config.embedding, "embedding", "EMBEDDING", gateway),
        ),
    ):
        _set(role, endpoint=endpoint, api_key=api_key, model=model, headers=headers)
        chosen[name] = {"mode": mode, "endpoint": endpoint, "model": model}
    # Thinking is switched off through vLLM's chat template; an external API
    # such as OpenAI's refuses the field with a 400 on every call.
    if fast.mode == "local":
        os.environ["NON_REASONING_THINKING"] = "false"
    else:
        os.environ.pop("NON_REASONING_THINKING", None)
    on_deployment = config.embedding.mode == "deployment"
    if on_deployment:
        os.environ["EMBED_DEPLOYMENT"] = config.embedding.deployment
    else:
        os.environ.pop("EMBED_DEPLOYMENT", None)
    # The deployment's predictor writes the prefix from the input type itself.
    os.environ["EMBED_TEXT_PREFIX"] = (
        "true"
        if config.embedding.request == "v1-prefix" and not on_deployment
        else "false"
    )
    # Every request asks for the size the vectors store holds (plan D17).
    os.environ["EMBED_DIMENSIONS"] = str(config.embedding.dimension)

    if {"local", "gateway"} & {config.llm.mode, fast.mode, config.embedding.mode}:
        bundle = _ca_bundle()
        if bundle:
            os.environ["SSL_CERT_FILE"] = bundle
            os.environ["REQUESTS_CA_BUNDLE"] = bundle
    return chosen
