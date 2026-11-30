# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``ontology.yaml``: one ontology system's configuration.

The ontology factory writes the file next to the app's launcher; its shape is
the contract in HWORKS-3744_api.md section 3. :func:`load` finds it, validates
it and caches it for the process.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path
from typing import Any

import yaml

_HOPSFS_MOUNT = Path("/hopsfs")


@dataclass(frozen=True)
class Source:
    name: str
    schemas: tuple[str, ...] = ()
    table_regex: str | None = None


@dataclass(frozen=True)
class ModelConfig:
    mode: str
    deployment: str | None = None
    model: str | None = None


@dataclass(frozen=True)
class EmbeddingConfig(ModelConfig):
    dimension: int = 2048
    request: str = "v1-prefix"


@dataclass(frozen=True)
class OntologyConfig:
    name: str
    app: str
    feature_store: str | None
    embedding: EmbeddingConfig
    #: The strong role (``REASONING``): SQL generation and compilation.
    llm: ModelConfig
    #: The cheap role (``NON_REASONING``); ``None`` gives it ``llm``.
    llm_fast: ModelConfig | None = None
    sources: tuple[Source, ...] = ()
    jobs: dict[str, str] = field(default_factory=dict)
    pii_detection: bool = False
    distinct_value_probing: bool = True
    semantic_compilation: bool = True
    #: Source tables become external feature groups, which then own their
    #: descriptions.
    mount_tables: bool = False
    #: The cluster's Platform Intelligence model names and describes the
    #: features of a table when it is mounted. It is sent a preview of the
    #: table's rows.
    describe_tables: bool = False
    #: Entity resolution may resolve columns tagged as personal data.
    entity_resolution_pii: bool = False
    #: What every feature group of this system is named after: the slug with
    #: ``_`` for ``-`` unless given.
    feature_group_stem: str = ""

    def __post_init__(self) -> None:
        if not self.feature_group_stem:
            object.__setattr__(self, "feature_group_stem", self.name.replace("-", "_"))


class ConfigError(ValueError):
    """``ontology.yaml`` is missing, unreadable or does not match the contract."""


def _resolve(path: str) -> Path | None:
    candidate = Path(path)
    if candidate.is_file():
        return candidate
    if not candidate.is_absolute():
        mounted = _HOPSFS_MOUNT / candidate
        if mounted.is_file():
            return mounted
    return None


def _download(path: str) -> Path:
    from auto_ontology.hopsworks.client import login

    project = login()
    target = Path(os.environ.get("TMPDIR", "/tmp")) / "ontology-config"
    target.mkdir(parents=True, exist_ok=True)
    local = project.get_dataset_api().download(path, str(target), overwrite=True)
    return Path(local)


def config_path() -> str:
    """Where the config lives: ``--config`` (via ``ONTOLOGY_CONFIG``) or ``./ontology.yaml``."""
    return os.environ.get("ONTOLOGY_CONFIG", "ontology.yaml")


def system_directory() -> Path:
    """The absolute directory of ``ontology.yaml``. The app reads
    ``./ontology.yaml`` in the system directory and a job names it by its
    project-relative path, so both resolve to the same directory under
    ``/hopsfs``."""
    path = config_path()
    located = _resolve(path) or Path(path)
    return located.resolve().parent


def graph_path() -> Path:
    """Where the earlier layout's graph job published its projection of the
    ontology in RonDB: ``relate.db`` beside ``ontology.yaml``, absolute.

    Nothing writes it any more. A system directory that holds one was built
    with the earlier layout, which the app and the jobs refuse
    (:class:`~auto_ontology.store.errors.LegacyStoreError`).
    """
    return system_directory() / "relate.db"


def store_root() -> Path:
    """The root of the system's graph store, which holds its checkpoints:
    ``relate/graph`` beside ``ontology.yaml``, absolute (plan D11)."""
    return system_directory() / "relate" / "graph"


_LLM_MODES = ("gateway", "external", "local")
#: ``deployment`` is a Python predictor deployment of the project, which
#: answers KServe ``:predict`` rather than the OpenAI API.
_EMBEDDING_MODES = (*_LLM_MODES, "deployment")


def _mode(block: dict[str, Any], key: str, modes: tuple[str, ...] = _LLM_MODES) -> str:
    mode = block["mode"]
    if mode not in modes:
        raise ConfigError(
            f"{key}.mode must be {', '.join(modes[:-1])} or {modes[-1]}, not {mode!r}"
        )
    if mode == "gateway" and not block.get("model"):
        raise ConfigError(f"{key}.model must name the model in gateway mode")
    if mode == "deployment" and not block.get("deployment"):
        raise ConfigError(
            f"{key}.deployment must name the deployment in deployment mode"
        )
    if mode == "deployment" and not block.get("dimension"):
        raise ConfigError(
            f"{key}.dimension must be the size of the deployment's vectors in "
            "deployment mode"
        )
    return mode


def _model(document: dict[str, Any], key: str) -> ModelConfig:
    block = document[key]
    if not isinstance(block, dict):
        raise ConfigError(f"{key} must be a mapping")
    return ModelConfig(
        mode=_mode(block, key),
        deployment=block.get("deployment"),
        model=block.get("model"),
    )


def parse(document: dict[str, Any]) -> OntologyConfig:
    """Validate a loaded ``ontology.yaml``. Raises :class:`ConfigError` on any mismatch."""
    try:
        if document.get("schema_version") != 1:
            raise ConfigError(
                f"unsupported schema_version {document.get('schema_version')!r}"
            )
        # A system built while the vectors were feature groups names them
        # here; its stem is still what its entity feature groups are named
        # after.
        groups = document.get("feature_groups") or {}
        embedding = document["embedding"]
        embedding_mode = _mode(embedding, "embedding", _EMBEDDING_MODES)
        llm = _model(document, "llm")
        llm_fast = (
            _model(document, "llm_fast")
            if document.get("llm_fast") is not None
            else None
        )
        if embedding.get("request", "v1-prefix") not in ("v1-prefix", "v2-embed"):
            raise ConfigError(
                f"embedding.request {embedding['request']!r} is not v1-prefix or v2-embed"
            )
        mount_tables = bool(document.get("mount_tables", False))
        describe_tables = bool(document.get("describe_tables", False))
        if describe_tables and not mount_tables:
            raise ConfigError("describe_tables needs mount_tables")
        return OntologyConfig(
            name=document["name"],
            app=document["app"],
            feature_store=document.get("feature_store"),
            embedding=EmbeddingConfig(
                mode=embedding_mode,
                deployment=embedding.get("deployment"),
                model=embedding.get("model"),
                dimension=int(embedding.get("dimension", 2048)),
                request=embedding.get("request", "v1-prefix"),
            ),
            llm=llm,
            llm_fast=llm_fast,
            sources=tuple(
                Source(
                    name=source["name"],
                    schemas=tuple(source.get("schemas") or ()),
                    table_regex=source.get("table_regex"),
                )
                for source in document.get("sources") or ()
            ),
            jobs=dict(document.get("jobs") or {}),
            pii_detection=bool(document.get("pii_detection", False)),
            distinct_value_probing=bool(document.get("distinct_value_probing", True)),
            semantic_compilation=bool(document.get("semantic_compilation", True)),
            mount_tables=mount_tables,
            describe_tables=describe_tables,
            entity_resolution_pii=bool(document.get("entity_resolution_pii", False)),
            feature_group_stem=str(groups.get("data_objects") or "").removesuffix(
                "_data_objects"
            ),
        )
    except KeyError as missing:
        raise ConfigError(f"ontology.yaml is missing {missing}") from None


@cache
def load() -> OntologyConfig:
    """The process's config. Raises :class:`ConfigError` when it cannot be found or parsed."""
    path = config_path()
    local = _resolve(path)
    if local is None:
        try:
            local = _download(path)
        except Exception as exc:
            raise ConfigError(
                f"cannot find {path} locally, under /hopsfs, or through the dataset API: {exc}"
            ) from exc
    try:
        document = yaml.safe_load(local.read_text())
    except (OSError, yaml.YAMLError) as exc:
        raise ConfigError(f"cannot read {local}: {exc}") from exc
    if not isinstance(document, dict):
        raise ConfigError(f"{local} does not hold a mapping")
    return parse(document)
