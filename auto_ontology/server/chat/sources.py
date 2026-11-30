# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Where an answer came from and when: the :class:`AnswerSources` record.

:func:`build_sources` turns what a run reported (each statement it sent to a
database, the saved analyses it was shown) and what the app knew when the
question was asked (the published ontology, the configured models) into one
record. The tables a statement read come from parsing it with sqlglot, never
from the model; whether a table is mounted as a feature group comes from its
data source's listing in Hopsworks.

Every table is read live from its source, mounted or not: the SQL runs on the
source's own connection, so the rows are the source's at the time it ran and
no feature group commit names them.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime
from typing import Any

from auto_ontology.hopsworks.mount import Mounter
from auto_ontology.retrieval.text_to_sql.react.provenance import tables_read
from auto_ontology.server.models import (
    AnswerSources,
    SourceAnalysis,
    SourceEntityResolution,
    SourceFeatureGroup,
    SourceModels,
    SourceSemanticQuery,
    SourceStatement,
    SourceTable,
)
from auto_ontology.store.context import GraphContextError

logger = logging.getLogger(__name__)

#: ``(data source, schema, table)`` to the ``(name, version)`` of the feature
#: group the table is mounted as, or ``None`` when it is not mounted. Raises
#: when that cannot be told.
MountFinder = Callable[[str, str | None, str], tuple[str, int] | None]

#: How long a data source's listing of feature groups is reused, in seconds: a
#: table the ingest job mounts shows as mounted in answers after at most this.
LISTING_TTL_S = 300.0


def build_sources(
    *,
    question: str,
    started_at: datetime,
    finished_at: datetime,
    runs: Sequence[Mapping[str, Any]] = (),
    analyses_used: Sequence[Mapping[str, Any]] = (),
    semantic_query: SourceSemanticQuery | None = None,
    ontology_generation: str | None = None,
    models: SourceModels | None = None,
    connections: Mapping[str, str] | None = None,
    find_mount: MountFinder | None = None,
    entity_resolutions: Sequence[Mapping[str, Any]] = (),
    entity_resolution_skipped: str | None = None,
) -> AnswerSources:
    """The record of one answer.

    ``runs`` are the statements as
    :func:`~auto_ontology.retrieval.text_to_sql.chat_sql.recording_runs`
    records them, with ``answer`` marking the one whose rows are the answer.
    ``connections`` maps a database to the data source it is read through;
    a table is looked up with ``find_mount`` only on a database that has one,
    and a lookup that fails leaves the table's mount ``unknown`` instead of
    failing the record. ``entity_resolutions`` and
    ``entity_resolution_skipped`` are the chat's first phase
    (:mod:`auto_ontology.server.chat.entity_phase`).
    """
    return AnswerSources(
        question=question,
        ontology_generation=ontology_generation,
        statements=[
            _statement(run, connections or {}, find_mount) for run in runs or ()
        ],
        semantic_query=semantic_query,
        analyses_used=[SourceAnalysis.model_validate(a) for a in analyses_used or ()],
        models=models or SourceModels(),
        entity_resolutions=[
            SourceEntityResolution.model_validate(resolution)
            for resolution in entity_resolutions
        ],
        entity_resolution_skipped=entity_resolution_skipped,
        started_at=started_at,
        finished_at=finished_at,
    )


def _statement(
    run: Mapping[str, Any],
    connections: Mapping[str, str],
    find_mount: MountFinder | None,
) -> SourceStatement:
    database = run.get("database")
    connection = connections.get(database) if database else None
    return SourceStatement(
        sql=run["sql"],
        role="answer" if run.get("answer") else "exploration",
        database=database,
        connection=connection,
        engine=run.get("engine"),
        started_at=run["started_at"],
        finished_at=run.get("finished_at"),
        rows=run.get("rows"),
        error=run.get("error"),
        tables=[
            _table(database, connection, schema, name, run["started_at"], find_mount)
            for schema, name in tables_read(run["sql"], run.get("engine"))
        ],
    )


def _table(
    database: str | None,
    connection: str | None,
    schema: str | None,
    name: str,
    read_at: str | datetime,
    find_mount: MountFinder | None,
) -> SourceTable:
    mount, feature_group = "unknown", None
    if connection is not None and find_mount is not None:
        try:
            found = find_mount(connection, schema, name)
        except Exception:  # noqa: BLE001 — an unknown mount is still a record
            logger.warning(
                "Could not tell whether %s.%s of %s is mounted",
                schema,
                name,
                connection,
                exc_info=True,
            )
        else:
            mount = "mounted" if found else "not_mounted"
            if found:
                feature_group = SourceFeatureGroup(name=found[0], version=found[1])
    return SourceTable(
        database=database,
        schema_name=schema,
        name=name,
        read_at=read_at,
        mount=mount,
        feature_group=feature_group,
    )


def current_generation() -> str | None:
    """The published ontology checkpoint the app reads now, by name; ``None``
    when none is published or it cannot be read. Never raises."""
    try:
        from auto_ontology.graph.reader import latest_checkpoint
        from auto_ontology.hopsworks.config import graph_path

        checkpoint = latest_checkpoint(graph_path())
    except Exception:  # noqa: BLE001 — a question is not refused over its record
        logger.warning("Could not read the published ontology", exc_info=True)
        return None
    return checkpoint.name if checkpoint is not None else None


def configured_models() -> SourceModels:
    """The model names the runtime configuration resolves to."""
    from auto_ontology.utils.model_config import resolve

    return SourceModels(
        reasoning_llm=resolve("REASONING", "MODEL") or None,
        non_reasoning_llm=resolve("NON_REASONING", "MODEL") or None,
        embedding=resolve("EMBED", "MODEL") or None,
    )


def data_sources_by_database() -> dict[str, str]:
    """The Hopsworks data source each source database is read through; empty,
    with a warning, when the store cannot be read.

    Raises :class:`~auto_ontology.store.context.GraphContextError` when no
    graph is bound to the caller: a programming error, never an empty result.
    """
    from auto_ontology.dal.connections import list_connections

    try:
        return {
            source["database_name"]: source["data_source"]
            for source in list_connections()
            if source.get("data_source")
        }
    except GraphContextError:
        raise
    except Exception:  # noqa: BLE001 — the record says "unknown" instead
        logger.warning("Could not read the sources", exc_info=True)
        return {}


class HopsworksMounts:
    """A :data:`MountFinder` over the project's data sources, as the app's
    Hopsworks login.

    A data source's listing is read once per :data:`LISTING_TTL_S`. Safe to
    call from several threads; two may list the same data source at once.
    """

    def __init__(self, ttl_s: float = LISTING_TTL_S) -> None:
        self._ttl_s = ttl_s
        self._lock = threading.Lock()
        self._mounters: dict[str, tuple[float, Mounter]] = {}

    def __call__(
        self, data_source: str, schema: str | None, name: str
    ) -> tuple[str, int] | None:
        return self._mounter(data_source).listed_as(schema, name)

    def _mounter(self, data_source: str) -> Mounter:
        now = time.monotonic()
        with self._lock:
            cached = self._mounters.get(data_source)
        if cached is not None and now - cached[0] < self._ttl_s:
            return cached[1]

        from auto_ontology.hopsworks.client import feature_store
        from auto_ontology.hopsworks.config import load
        from auto_ontology.hopsworks.mounting import data_source as named_source
        from auto_ontology.hopsworks.mounting import feature_class

        store = feature_store(load().feature_store)
        mounter = Mounter(
            store, named_source(store, data_source), feature_class(), describe=False
        )
        with self._lock:
            self._mounters[data_source] = (now, mounter)
        return mounter


mounts = HopsworksMounts()


__all__ = [
    "LISTING_TTL_S",
    "HopsworksMounts",
    "MountFinder",
    "build_sources",
    "configured_models",
    "current_generation",
    "data_sources_by_database",
    "mounts",
]
