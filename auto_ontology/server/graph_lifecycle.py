# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The app's graph service, from its first start to its stop (plan D14,
switch design 5), with ``AUTO_ONTOLOGY_DAL=graph`` only.

At generation 0 the app publishes generation 1, the empty store with the
graph schema, unless the system was built with the earlier layout, whose
ontology is in RonDB tables: then it refuses to start
(:class:`~auto_ontology.store.errors.LegacyStoreError`), and the system is
deleted and built again. It never starts empty over an old ontology.
"""

from __future__ import annotations

import logging
import socket
from pathlib import Path

from fastapi import FastAPI
from sqlalchemy import text

from auto_ontology.dal import schema as s
from auto_ontology.store import graph_schema, history
from auto_ontology.store.errors import LegacyStoreError
from auto_ontology.store.lease import PIPELINE_LEASE
from auto_ontology.store.lineage import Lineage
from auto_ontology.store.serving import GraphService
from auto_ontology.store.writer import first_start
from auto_ontology.server import graph_binding

logger = logging.getLogger(__name__)

#: The schema step that created the RonDB ontology's first table.
LEGACY_STEP = "create:catalog_database"
#: Seconds the first start waits for a job's lease.
FIRST_START_WAIT_SECONDS = 30.0
_REBUILD = (
    "Delete the system and build it again: this version keeps the ontology in "
    "a relate store, and an optional model export taken before the upgrade "
    "can be imported into the new system."
)


def app_holder() -> str:
    """The name the app holds the pipeline lease by, which a job's 423 names."""
    return f"ontology-app@{socket.gethostname()}"


def legacy_rondb_ontology() -> str | None:
    """Why RonDB holds an ontology of the earlier layout, or ``None``.

    The ontology's tables were created (``schema_version`` records
    :data:`LEGACY_STEP`) and hold a database. Both, because a system built on
    the graph store before the move to it recorded the step and left the
    tables empty; this build declares none of them and creates none.
    """
    from auto_ontology.dal.migrations import applied_steps
    from auto_ontology.dal.session import store

    if LEGACY_STEP not in applied_steps():
        return None
    table = f"{s.TABLE_PREFIX}catalog_database"
    if not store().query_read(text(f"SELECT 1 AS found FROM `{table}` LIMIT 1")):
        return None
    return f"RonDB holds the ontology of the earlier layout in {table} and the tables after it"


def open_service(
    lineage: Lineage,
    base: Path,
    *,
    holder: str,
    lease_name: str = PIPELINE_LEASE,
    legacy_store: Path | None = None,
    wait_seconds: float = FIRST_START_WAIT_SECONDS,
) -> GraphService:
    """Start serving ``lineage`` from ``base``, publishing generation 1 first
    when the history is at generation 0; returns the running service.

    Raises :class:`~auto_ontology.store.errors.LegacyStoreError` at
    generation 0 when ``legacy_store``, the earlier layout's ``relate.db``,
    exists or RonDB holds the earlier layout's ontology
    (:func:`legacy_rondb_ontology`), and what
    :func:`~auto_ontology.store.writer.first_start` and
    :meth:`GraphService.start <auto_ontology.store.serving.GraphService.start>`
    raise.
    """
    if not history.head(lineage.store).initialised:
        reason = legacy_rondb_ontology()
        if reason is not None:
            raise LegacyStoreError(f"{reason}. {_REBUILD}")
        try:
            first_start(
                lineage,
                base / "first-start",
                graph_schema.initialise,
                holder=holder,
                lease_name=lease_name,
                legacy_store=legacy_store,
                wait_seconds=wait_seconds,
            )
        except LegacyStoreError as error:
            raise LegacyStoreError(f"{error}. {_REBUILD}") from error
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
    from auto_ontology.hopsworks.ontology_store import app_base, graph_lineage

    holder = app_holder()
    service = open_service(
        graph_lineage(load()),
        app_base(),
        holder=holder,
        legacy_store=graph_path(),
    )
    graph_binding.install(app, service, lease_name=PIPELINE_LEASE, holder=holder)


def stop(app: FastAPI) -> None:
    """Stop ``app``'s graph service, if it has one."""
    service = getattr(app.state, "graph", None)
    if service is not None:
        service.stop()
