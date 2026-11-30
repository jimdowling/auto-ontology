# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Remove a layer of the ontology.

``--semantic`` deletes the semantic layer (of one database with ``--database``,
otherwise of all) with its vectors, then compiles it again. ``--all`` deletes a
database's catalog and semantic layer and their vectors, which is what removing
a source does; it requires ``--database``.

With the ontology on relate the job publishes the graph once (:mod:`.runtime`).
``--all`` deletes the database's nodes, publishes, and only then deletes its
vectors. ``--semantic`` deletes the semantic vectors first, since the compile
embeds the new layer into the same store, then the semantic nodes, compiles,
and publishes only when every database compiled and its vectors were brought
up to date; otherwise the previous layer stays, its vectors are rebuilt as far
as the embed reconciliation goes (terms and attributes), and the job fails.
With the ontology in RonDB the graph job is started afterwards.
"""

from __future__ import annotations

import argparse
import logging

from auto_ontology.dal.reset import delete_all_data, delete_semantic_layer
from auto_ontology.hopsworks.jobs import start_graph_job
from auto_ontology.jobs import embed
from auto_ontology.jobs.compile import compile_pass, finish_pass
from auto_ontology.jobs.runtime import Run, pipeline

logger = logging.getLogger(__name__)


def remove_database(run: Run, database_name: str) -> None:
    """Delete every trace of ``database_name``. Raises what the deletes and
    :meth:`Run.publish` raise; with the ontology on relate, an error before
    the publication leaves the graph as it was and the vectors untouched."""
    if run.publishes:
        from auto_ontology.dal_graph.reset import delete_all_graph, delete_all_vectors

        delete_all_graph(database_name)
        run.publish(f"the removal of {database_name}")
        result = delete_all_vectors(database_name)
    else:
        result = delete_all_data(database_name)
    logger.info("Removed database %s: %s", database_name, result)


def reset_semantic(run: Run, database_name: str | None) -> bool:
    """Delete the semantic layer of ``database_name``, or of every database,
    and compile it again; returns whether the compile succeeded.

    With the ontology on relate nothing is published unless it did: see the
    module. Raises what the deletes, the compile and the run raise.
    """
    if run.publishes:
        from auto_ontology.dal_graph.reset import (
            delete_semantic_graph,
            delete_semantic_vectors,
        )

        vectors = delete_semantic_vectors(database_name)
        nodes = delete_semantic_graph(database_name)
        logger.info(
            "Deleted %d semantic nodes and %d vectors; compiling again", nodes, vectors
        )
    else:
        deleted = delete_semantic_layer(database_name)
        logger.info("Deleted %d semantic rows; compiling again", deleted)
    result = compile_pass(run, publish_each=False)
    if result.succeeded:
        run.publish("the semantic layer compiled again")
    elif run.publishes:
        run.discard("the semantic reset")
        embed.reconcile_all()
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
    with pipeline("reset") as run:
        if args.all:
            remove_database(run, args.database)
            status = 0
        else:
            status = 0 if reset_semantic(run, args.database) else 1
    if not run.publishes:
        start_graph_job()
    return status
