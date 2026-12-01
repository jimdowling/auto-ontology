# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Requests from the API to the ontology's pipeline jobs.

Upstream these were HTTP calls to a separate ingestion service; on Hopsworks
each is a job run (:mod:`auto_ontology.hopsworks.jobs`). Every trigger is
best-effort, as before: a failure to start a run is logged and never fails the
request that asked for it, since the scheduled runs catch up anyway.
"""

from __future__ import annotations

import logging
import shlex
from typing import Any

from auto_ontology.hopsworks import jobs

logger = logging.getLogger(__name__)

#: The reset job's argument for a rebuild of the semantic layer.
_SEMANTIC = "--semantic"


def _start(step: str, args: str | None = None) -> None:
    try:
        jobs.start_pipeline_job(step, args)
    except Exception:
        logger.exception("Could not start the %s job", step)


def trigger_ingest(connection: dict[str, Any]) -> None:
    """Ingest the source that was just added or changed."""
    source = connection.get("data_source") or connection.get("database_name")
    _start("ingest", f"--source {shlex.quote(source)}" if source else None)


def trigger_semantic_compile() -> None:
    _start("compile")


def is_semantic_compilation_running() -> bool:
    """Whether the compile job, or the reset job run with ``--semantic``,
    which rebuilds a semantic layer with a compile pass, has an execution
    queued or running. A reset that removes a source compiles nothing. False
    when Hopsworks cannot be asked."""
    return jobs.is_running("compile") or jobs.is_running("reset", argument=_SEMANTIC)


def _reset_arguments(database_name: str | None) -> str:
    args = _SEMANTIC
    if database_name:
        args += f" --database {shlex.quote(database_name)}"
    return args


def start_semantic_reset(database_name: str | None = None) -> bool:
    """Rebuild the semantic layer of one database, or of all of them; returns
    whether a run started, False when a reset run is queued or running.
    Raises what starting a job raises."""
    return jobs.start_pipeline_job("reset", _reset_arguments(database_name))


def trigger_reset(database_name: str) -> None:
    """Remove a deleted source's catalog, semantic layer and vectors."""
    _start("reset", f"--all --database {shlex.quote(database_name)}")
