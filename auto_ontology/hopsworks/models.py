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

* local: the project's vLLM deployment the role names, addressed by
  deployment name, authenticated with the process's Hopsworks serving token as
  both the bearer key and an ``ApiKey`` header, over TLS signed by the cluster
  CA;
* external: the endpoint in the member's account variables, ``LLM_URL``/
  ``LLM_MODEL``/``LLM_API_KEY`` for the strong role, ``LLM_FAST_URL``/
  ``LLM_FAST_MODEL``/``LLM_FAST_API_KEY`` for the cheap one, each falling back
  to the strong role's, and ``EMBEDDING_URL``/... for the embedding model.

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


class ModelConfigError(RuntimeError):
    """A model endpoint ``ontology.yaml`` asks for is not available."""


def _deployment_endpoint(name: str) -> tuple[str, str]:
    from auto_ontology.hopsworks.client import login

    deployment = login().get_model_serving().get_deployment(name)
    if deployment is None:
        raise ModelConfigError(f"deployment {name!r} does not exist in this project")
    client = deployment.get_openai_client()
    return str(client.base_url), client.api_key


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


def _resolve(config: ModelConfig, name: str, prefix: str) -> Resolved:
    if config.mode == "local":
        return _local(config, name)
    endpoint = _env(f"{prefix}_URL")
    model = _env(f"{prefix}_MODEL") or config.model
    if not endpoint or not model:
        raise ModelConfigError(
            f"{name} mode is external but {prefix}_URL or {prefix}_MODEL is not set"
        )
    return endpoint, _env(f"{prefix}_API_KEY"), model, {}


def _resolve_fast(config: OntologyConfig) -> Resolved:
    """The cheap role, from ``llm_fast``, else ``llm``.

    In external mode each ``LLM_FAST_*`` variable falls back to the strong
    role's, except that ``LLM_API_KEY`` is sent only to ``LLM_URL``: a cheap
    endpoint of its own gets ``LLM_FAST_API_KEY`` or no key.
    """
    block = config.llm_fast or config.llm
    if block.mode == "local":
        return _local(block, "llm_fast")
    strong_endpoint = _env("LLM_URL")
    endpoint = _env("LLM_FAST_URL") or strong_endpoint
    api_key = _env("LLM_FAST_API_KEY") or (
        _env("LLM_API_KEY") if endpoint == strong_endpoint else ""
    )
    model = (
        _env("LLM_FAST_MODEL")
        or (config.llm_fast.model if config.llm_fast else None)
        or _env("LLM_MODEL")
        or config.llm.model
    )
    if not endpoint or not model:
        raise ModelConfigError(
            "llm_fast mode is external but neither LLM_FAST_URL nor LLM_URL, or "
            "neither LLM_FAST_MODEL nor LLM_MODEL, is set"
        )
    return endpoint, api_key, model, {}


def configure(config: OntologyConfig) -> dict[str, Any]:
    """Set the model environment for this process; returns the mode, endpoint and
    model of ``llm``, ``llm_fast`` and ``embedding``, never a key.

    Raises :class:`ModelConfigError` when a configured deployment is missing or
    an external endpoint is not set.
    """
    fast = config.llm_fast or config.llm
    chosen: dict[str, Any] = {}
    for name, role, mode, (endpoint, api_key, model, headers) in (
        ("llm", "REASONING", config.llm.mode, _resolve(config.llm, "llm", "LLM")),
        ("llm_fast", "NON_REASONING", fast.mode, _resolve_fast(config)),
        (
            "embedding",
            "EMBED",
            config.embedding.mode,
            _resolve(config.embedding, "embedding", "EMBEDDING"),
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
    os.environ["EMBED_TEXT_PREFIX"] = (
        "true" if config.embedding.request == "v1-prefix" else "false"
    )
    # Every request asks for the size the vectors store holds (plan D17).
    os.environ["EMBED_DIMENSIONS"] = str(config.embedding.dimension)

    if "local" in (config.llm.mode, fast.mode, config.embedding.mode):
        bundle = _ca_bundle()
        if bundle:
            os.environ["SSL_CERT_FILE"] = bundle
            os.environ["REQUESTS_CA_BUNDLE"] = bundle
    return chosen
