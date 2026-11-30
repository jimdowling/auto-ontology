# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import logging
import time
from contextlib import contextmanager
from typing import Any, Iterator

from auto_ontology.connectors.base import SQLDatabase

from auto_ontology.catalog import ingest_catalog
from auto_ontology.vectors import bound as bound_vectors
from auto_ontology.infra.feature_flags import is_pii_detection_enabled
from auto_ontology.ingestion_service.pii import run_pii_propagation
from auto_ontology.pii_detection.service import detect_and_tag_pii

logger = logging.getLogger("ingestion_service.ingest")


@contextmanager
def _shared_connection(connector: SQLDatabase) -> Iterator[None]:
    """Hold one connection open for the whole extraction, where supported.

    Introspection issues a statement per table, and on Databricks opening a connection
    is both the slowest step (~0.9s) and the flakiest — measured hanging for minutes,
    and sometimes never completing. Paying that once per run instead of once per
    statement removes the dominant cost and the dominant failure mode.

    Connectors without the hook are used unchanged.
    """
    reuse = getattr(connector, "reuse_connection", None)
    if reuse is None:
        yield
        return
    with reuse():
        yield


def _row_count(frame: Any) -> int:
    """Row count for a possibly-``None`` DataFrame.

    Kept defensive on purpose: this only feeds a log line, and a completion log
    that raises would turn a successful ingest into a failed one.
    """
    try:
        return 0 if frame is None else len(frame)
    except TypeError:
        return 0


def _run_pii_detection(columns_df: Any, database_name: str) -> None:
    """Enrich persisted columns without making catalog ingestion depend on it."""

    try:
        detect_and_tag_pii(columns_df)
    except Exception:
        logger.exception(
            "PII detection failed for database %s; catalog ingestion will "
            "continue. Unprocessed columns will be retried on the next ingest",
            database_name,
        )
    run_pii_propagation(database_name)


def run_ingest(connector: SQLDatabase) -> None:
    """Extract and persist a connector's tabular catalog, and bring the
    database's vectors up to date with it.

    The connector's lifecycle is owned by the caller — ``run_ingest`` does not
    close it, since the ingest job reuses cached connectors from
    :func:`auto_ontology.connectors.registry.get_connectors`.

    Two straight-line steps: the catalog write
    (:func:`auto_ontology.catalog.ingest_catalog`), then a refresh of every
    vector of the database (:func:`auto_ontology.vectors.bound.refresh_database`),
    which embeds only what the catalog changed and deletes the vectors of
    what it no longer holds. A refresh that leaves objects unembedded fails
    nothing: their vectors are stale, a search drops them, and the next
    reconciliation embeds them.
    """
    if connector is None:
        raise ValueError("Connector is not set")

    database_name = connector.database_name

    started = time.monotonic()
    logger.info("Data ingestion started for database %s", database_name)

    with _shared_connection(connector):
        tables_df, columns_df = ingest_catalog(connector)

    if is_pii_detection_enabled():
        _run_pii_detection(columns_df, database_name)
    else:
        logger.info(
            "PII detection skipped for database %s (disabled in settings)",
            database_name,
        )

    vectors = bound_vectors.refresh_database(database_name)
    logger.info("Vectors of database %s: %s", database_name, vectors)

    # Only reached when every step above succeeded: each one raises rather than
    # returning a failure, and nothing here catches. So this line means the run
    # is genuinely complete, not merely over.
    logger.info(
        "Data ingestion finished successfully for database %s — "
        "%d table(s), %d column(s), %d vector(s) embedded in %.1fs",
        database_name,
        _row_count(tables_df),
        _row_count(columns_df),
        vectors.embedded if vectors is not None else 0,
        time.monotonic() - started,
    )
