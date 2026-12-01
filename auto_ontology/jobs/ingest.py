# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read the sources into the catalog and embed what changed.

Removes the databases whose source was removed and that no reset job has
removed yet (:func:`auto_ontology.jobs.reset.remove_pending`), then stores
``ontology.yaml``'s switches and sources when the store has none
(:func:`auto_ontology.infra.feature_flags.seed_from_config`,
:func:`auto_ontology.connectors.sources.seed_sources`), then ingests every
source, or only ``--source <data source name>``. A failure in one source does
not stop the others. Afterwards the tagging rules are replayed and, with
``mount_tables`` on, the sources' tables are mounted as feature groups
(:func:`auto_ontology.hopsworks.mounting.mount_sources`); a table that cannot
be mounted is logged, fails nothing, and is tried again by the next run. Then,
when semantic compilation is switched on, the compile job is started, so a new
source reaches chat without waiting for the nightly compile. The exit code is
non-zero when any source failed.

The job publishes the graph (:mod:`.runtime`) after the removals when it
removed a database; after the seeding when it added a source, which records
the store as seeded in the same generation; after each source that was
ingested; and after the rules and the mounts. A source that fails is
discarded, and the compile job starts only once the last publication was
accepted.
"""

from __future__ import annotations

import argparse
import logging

from auto_ontology.jobs.runtime import (
    JOB_LEASE_WAIT_SECONDS,
    UNPUBLISHED,
    Run,
    pipeline,
)

logger = logging.getLogger(__name__)


def ingest_sources(only: str | None = None, run: Run = UNPUBLISHED) -> tuple[int, int]:
    """Ingest every source, or only data source ``only``; returns (succeeded, failed).

    ``run`` publishes each source that is ingested and discards each one that
    fails part-way. Raises ``ValueError`` when no source reads ``only``, and
    what :meth:`Run.publish` and :meth:`Run.discard` raise.
    """
    from auto_ontology.connectors.registry import get_connectors
    from auto_ontology.connectors.sources import list_sources
    from auto_ontology.ingestion_service.ingest import run_ingest

    databases = {
        source["database_name"]
        for source in list_sources()
        if only is None or source["name"] == only
    }
    if only is not None and not databases:
        raise ValueError(f"no source reads data source {only!r}")
    connectors = {
        connector.database_name: connector
        for connector in get_connectors()
        if connector.database_name in databases
    }
    succeeded = failed = 0
    for database_name in sorted(databases):
        connector = connectors.get(database_name)
        if connector is None:
            logger.error(
                "Source %s has no connector; see the error above", database_name
            )
            failed += 1
            continue
        try:
            run_ingest(connector)
        except Exception:
            logger.exception("Ingest of %s failed", database_name)
            failed += 1
            run.discard(f"the ingest of {database_name}")
            continue
        succeeded += 1
        run.publish(f"the catalog of {database_name}")
    return succeeded, failed


def _remove_pending(run: Run) -> None:
    """Do the removals of sources that no reset job has done yet
    (:func:`auto_ontology.jobs.reset.remove_pending`). A failure is logged
    and discarded: the ingest goes on, and the next run tries again."""
    from auto_ontology.jobs.reset import remove_pending

    try:
        removed = remove_pending(run)
    except Exception:
        logger.exception("Could not remove the databases pending removal")
        run.discard("the removal of the databases pending removal")
        return
    if removed:
        logger.info("Removed the databases pending removal: %s", ", ".join(removed))


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="ingest")
    parser.add_argument("--source", help="ingest only this data source")
    args = parser.parse_args(argv)

    from auto_ontology.connectors.sources import seed_sources
    from auto_ontology.hopsworks.config import load
    from auto_ontology.hopsworks.mounting import mount_sources
    from auto_ontology.infra.feature_flags import seed_from_config
    from auto_ontology.ingestion_service.config import is_semantic_compilation_enabled
    from auto_ontology.ingestion_service.rules import replay_rules
    from auto_ontology.store import provenance
    from auto_ontology.store.provenance import Source

    with pipeline("ingest", JOB_LEASE_WAIT_SECONDS) as run:
        _remove_pending(run)
        config = load()
        seed_from_config(config)
        with provenance.source(Source.IMPORT, "ontology.yaml"):
            seeded, rejected = seed_sources(config)
        if seeded:
            logger.info("Added the sources from ontology.yaml: %s", ", ".join(seeded))
            run.publish("the sources of ontology.yaml")
        succeeded, failed = ingest_sources(args.source, run)
        failed += len(rejected)
        if succeeded:
            replay_rules("ingest")
        # After the rules, which can tag a column as personal data.
        if config.mount_tables:
            mount_sources(args.source)
        if succeeded:
            run.publish("the tagging rules and the mounts")
    logger.info("Ingest finished: %d source(s) succeeded, %d failed", succeeded, failed)

    # After the lease is released, which the compile job takes in its own pod,
    # and after the last publication was accepted.
    from auto_ontology.hopsworks.jobs import start_pipeline_job

    if succeeded and is_semantic_compilation_enabled():
        try:
            start_pipeline_job("compile")
        except Exception:
            logger.exception("Could not start the compile job")
    return 1 if failed else 0
