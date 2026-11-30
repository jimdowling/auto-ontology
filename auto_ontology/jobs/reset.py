# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Remove a layer of the ontology.

``--semantic`` deletes the semantic layer (of one database with ``--database``,
otherwise of all) with its vectors, then compiles it again. ``--all`` deletes
the catalog and semantic layer and their vectors of every database whose
source was removed and that no source reads again
(:func:`auto_ontology.connectors.sources.pending_removals`), which is what
removing a source asks for; it requires ``--database``, the database whose
removal started it, and deletes nothing of it when its source was attached
again in the meantime.

The job publishes the graph and its vectors once (:mod:`.runtime`).
``--all`` deletes the databases' nodes, reconciles the vectors, which
deletes theirs, and publishes. ``--semantic`` deletes the semantic nodes,
compiles, which brings the vectors up to date as it goes, and publishes only
when every database compiled and the vectors were reconciled; otherwise both
candidates are discarded, the previous layer and its vectors stay, and the
job fails.
"""

from __future__ import annotations

import argparse
import logging

from auto_ontology.dal import reset as dal_reset
from auto_ontology.jobs.compile import compile_pass, finish_pass
from auto_ontology.jobs.runtime import JOB_LEASE_WAIT_SECONDS, Run, pipeline
from auto_ontology.semantic.entity_columns import remember_answered

logger = logging.getLogger(__name__)


def remove_pending(run: Run) -> list[str]:
    """Delete every trace of each database pending removal, as the run's
    candidates hold them, their vectors included; returns their names.

    Publishes once when there is any. Raises what the deletes and
    :meth:`Run.publish` raise; an error before the publication leaves the
    graph and the vectors as they were.
    """
    from auto_ontology.connectors.sources import pending_removals

    pending = pending_removals()
    for database in pending:
        logger.info(
            "Removing database %s, whose source operation %s removed",
            database["name"],
            database["removal"],
        )
        dal_reset.delete_all_graph(database["name"])
    names = [database["name"] for database in pending]
    if not names:
        return names
    result = dal_reset.delete_all_vectors(None)
    logger.info("Removed databases %s: %s", ", ".join(names), result)
    run.publish(f"the removal of {', '.join(names)}")
    return names


def reset_semantic(run: Run, database_name: str | None) -> bool:
    """Delete the semantic layer of ``database_name``, or of every database,
    and compile it again; returns whether the compile succeeded.

    Nothing is published unless it did: see the module. Raises what the
    deletes, the compile and the run raise.
    """
    nodes = dal_reset.delete_semantic_graph(database_name)
    logger.info("Deleted %d semantic nodes; compiling again", nodes)
    result = compile_pass(run, publish_each=False)
    if result.succeeded:
        run.publish("the semantic layer compiled again")
        remember_answered(result.proposals)
    else:
        run.discard("the semantic reset")
    finish_pass(result, run)
    return result.succeeded


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="reset")
    scope = parser.add_mutually_exclusive_group(required=True)
    scope.add_argument("--semantic", action="store_true")
    scope.add_argument("--all", action="store_true")
    parser.add_argument("--database")
    args = parser.parse_args(argv)
    if args.all and not args.database:
        parser.error("--all requires --database")
    with pipeline("reset", JOB_LEASE_WAIT_SECONDS) as run:
        if args.all:
            if args.database not in remove_pending(run):
                logger.info(
                    "Database %s is not pending removal: a source reads it "
                    "again, or it is removed already",
                    args.database,
                )
            status = 0
        else:
            status = 0 if reset_semantic(run, args.database) else 1
    return status
