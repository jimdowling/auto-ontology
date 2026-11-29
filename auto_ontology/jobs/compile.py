# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compile the semantic layer of every ingested database.

One pass compiles each database in turn (a failure in one does not stop the
others), reconciles the semantic vectors, propagates PII tags to the new
attributes, replays the tagging rules, and proposes the columns of the
compiled databases that name entities
(:func:`auto_ontology.semantic.entity_columns.propose_entity_columns`). The
pass is recorded in ``semantic_compilation_history`` with its stage as it goes. A pass is skipped
while semantic compilation is switched off in Settings, unless ``--force``.
After the pass, every database that compiled is published to the Hopsworks
semantic layer (:func:`auto_ontology.hopsworks.semantic_publish.publish_compiled`)
with the questions the ontology suggests for it as saved queries, which logs
what it did and never changes the job's outcome. Then the entities of the
certified entity columns are resolved
(:func:`auto_ontology.jobs.resolve.run_after_compile`), which never changes the
outcome either. A pass that ran starts the graph job. The exit code is
non-zero when any database failed.

``--publish-only`` compiles nothing and suggests nothing: it publishes every
database that has suggested questions again, with the ones members have not
rejected, which is how a certify or a reject in the app reaches the semantic
layer. It runs whether or not compilation is switched off.
"""

from __future__ import annotations

import argparse
import logging
import time

from auto_ontology.hopsworks.jobs import start_graph_job
from auto_ontology.dal.custom_analyses import list_suggestions
from auto_ontology.hopsworks.semantic_publish import publish_compiled
from auto_ontology.hopsworks.semantic_suggest import Suggester
from auto_ontology.ingestion_service.config import is_semantic_compilation_enabled
from auto_ontology.ingestion_service.history import (
    RUN_FAILED,
    RUN_SUCCEEDED,
    record_progress,
    record_run_finish,
    record_run_start,
)
from auto_ontology.ingestion_service.pii import run_pii_propagation
from auto_ontology.ingestion_service.rules import replay_rules
from auto_ontology.jobs import embed
from auto_ontology.jobs.resolve import run_after_compile as resolve_entities
from auto_ontology.jobs.runtime import pipeline_lease
from auto_ontology.semantic.compile import run_semantic_compilation
from auto_ontology.semantic.entity_columns import propose_entity_columns

logger = logging.getLogger(__name__)


def compile_all() -> bool:
    """Run one compilation pass; returns whether every database succeeded."""
    return compile_pass()[0]


def compile_pass() -> tuple[bool, list[str]]:
    """Run one compilation pass; returns whether every database succeeded,
    and the databases that compiled."""
    databases = embed.database_names()
    if not databases:
        logger.info("Nothing to compile: no source has been ingested yet")
        return True, []
    run_id = record_run_start()
    outcome = RUN_SUCCEEDED
    compiled: list[str] = []
    started = time.monotonic()
    try:
        for index, database_name in enumerate(databases):
            record_progress(run_id, f"compiling {database_name}", index, len(databases))
            try:
                tables = run_semantic_compilation(database_name)
                logger.info("Compiled %d table(s) of %s", tables, database_name)
                compiled.append(database_name)
            except Exception:
                outcome = RUN_FAILED
                logger.exception("Compilation failed for database %s", database_name)
        record_progress(run_id, "reconciling vectors", len(databases), len(databases))
        if embed.reconcile_all():
            outcome = RUN_FAILED
        record_progress(run_id, "tagging", len(databases), len(databases))
        run_pii_propagation("compile")
        replay_rules("compile")
        record_progress(
            run_id, "proposing entity columns", len(databases), len(databases)
        )
        propose_entity_columns(compiled)
    except Exception:
        outcome = RUN_FAILED
        raise
    finally:
        record_run_finish(run_id, outcome)
        logger.info(
            "Compilation pass %s over %d database(s) in %.1fs",
            outcome,
            len(databases),
            time.monotonic() - started,
        )
    return outcome == RUN_SUCCEEDED, compiled


def suggested_databases() -> list[str]:
    """The databases that have suggested questions, in any state."""
    return sorted(
        {
            str(row["structured_query"]["database"])
            for row in list_suggestions()
            if row["structured_query"].get("database")
        }
    )


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="compile")
    parser.add_argument(
        "--force", action="store_true", help="compile even when switched off"
    )
    parser.add_argument(
        "--publish-only",
        action="store_true",
        help="publish the suggested questions again, without compiling",
    )
    args = parser.parse_args(argv)
    with pipeline_lease():
        if args.publish_only:
            publish_compiled(suggested_databases(), suggester=Suggester(generate=False))
            succeeded = True
        elif not args.force and not is_semantic_compilation_enabled():
            logger.info("Semantic compilation is switched off in Settings; skipping")
            return 0
        else:
            succeeded, compiled = compile_pass()
            publish_compiled(compiled, suggester=Suggester())
            resolve_entities()
    start_graph_job()
    return 0 if succeeded else 1
