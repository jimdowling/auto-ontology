# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The app's graph service, from its first start to its stop (plan D14,
switch design 5).

At generation 0 the app publishes generation 1, the empty store with the
graph schema, unless the system was built with the earlier layout, whose
ontology is in RonDB tables: then it refuses to start
(:class:`~auto_ontology.store.errors.LegacyStoreError`), and the system is
deleted and built again. It never starts empty over an old ontology.

While it serves, the app keeps the project's copy of the graph
(:class:`~auto_ontology.store.project_copy.Follower`), and at its start it
makes up the reset of a source removal whose job start was lost.
"""

from __future__ import annotations

import logging
import socket
from pathlib import Path

from fastapi import FastAPI

from auto_ontology.store import context, graph_schema, history, project_copy
from auto_ontology.store.allowlist import ALLOWLIST
from auto_ontology.store.lease import PIPELINE_LEASE
from auto_ontology.store.lineage import Lineage
from auto_ontology.store.serving import GraphService
from auto_ontology.store.writer import first_start
from auto_ontology.server import graph_binding

logger = logging.getLogger(__name__)

#: Seconds the first start waits for a job's lease.
FIRST_START_WAIT_SECONDS = 30.0


def app_holder() -> str:
    """The name the app holds the pipeline lease by, which a job's 423 names."""
    return f"ontology-app@{socket.gethostname()}"


def open_service(
    lineage: Lineage,
    base: Path,
    *,
    holder: str,
    lease_name: str = PIPELINE_LEASE,
    legacy_store: Path,
    wait_seconds: float = FIRST_START_WAIT_SECONDS,
) -> GraphService:
    """Start serving ``lineage`` from ``base``, publishing generation 1 first
    when the history is at generation 0; returns the running service.

    Raises :class:`~auto_ontology.store.errors.LegacyStoreError` at
    generation 0 when ``legacy_store``, the earlier layout's ``relate.db``,
    exists or RonDB holds the earlier layout's ontology
    (:func:`auto_ontology.store.legacy.earlier_layout`), and what
    :func:`~auto_ontology.store.writer.first_start` and
    :meth:`GraphService.start <auto_ontology.store.serving.GraphService.start>`
    raise.
    """
    if not history.head(lineage.store).initialised:
        first_start(
            lineage,
            base / "first-start",
            graph_schema.initialise,
            holder=holder,
            lease_name=lease_name,
            legacy_store=legacy_store,
            wait_seconds=wait_seconds,
        )
    service = GraphService(lineage, base, holder=holder, lease_name=lease_name)
    head = service.start()
    logger.info("Serving generation %d of the %s store", head.generation, lineage.store)
    return service


def start(app: FastAPI) -> None:
    """Serve ``app`` from the system's graph store: ``app.state.graph``.

    Raises as :func:`open_service` does, and
    :class:`~auto_ontology.hopsworks.config.ConfigError` without
    ``ontology.yaml``.
    """
    from auto_ontology.hopsworks.config import graph_path, load
    from auto_ontology.hopsworks.ontology_store import (
        app_base,
        graph_lineage,
        project_copy_root,
    )

    holder = app_holder()
    config = load()
    lineage = graph_lineage(config)
    service = open_service(
        lineage,
        app_base(),
        holder=holder,
        legacy_store=graph_path(),
    )
    graph_binding.install(app, service, lease_name=PIPELINE_LEASE, holder=holder)
    follower = project_copy.Follower(
        service,
        project_copy_root(config),
        ALLOWLIST,
        system=lineage.system,
        model=lineage.model,
        accepted=project_copy.accepted_in(lineage.store),
        scratch=app_base() / "project-copy",
    )
    follower.start()
    app.state.project_copy = follower
    sweep_pending_removals(service)


def sweep_pending_removals(service: GraphService) -> None:
    """Start the reset job when the generation ``service`` serves has a
    database pending removal (:func:`auto_ontology.connectors.sources.pending_removals`):
    a removal whose job start was lost with the process that accepted it, or
    skipped because a reset was running. The job removes every pending one.
    Never raises: a failure is logged, and the next ingest does the removal.
    """
    from auto_ontology.connectors.sources import pending_removals
    from auto_ontology.server.ingestion import proxy

    try:
        with context.reading(service):
            pending = pending_removals()
    except Exception:
        logger.exception("Could not read the databases pending removal")
        return
    if pending:
        logger.info(
            "Databases pending removal: %s; starting the reset job",
            ", ".join(database["name"] for database in pending),
        )
        proxy.trigger_reset(pending[0]["name"])


def stop(app: FastAPI) -> None:
    """Stop ``app``'s graph service, if it has one, once the project's copy
    of what it serves is built."""
    follower = getattr(app.state, "project_copy", None)
    if follower is not None:
        follower.stop()
    service = getattr(app.state, "graph", None)
    if service is not None:
        service.stop()
