# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Reconcile the vectors with the graph's head and publish them (plan D15).

Every object of the graph is rendered, what has no vector of its current
fingerprint is embedded, and the vectors of objects that are gone are
deleted (:func:`auto_ontology.vectors.reconcile.reconcile`); with
``--database`` only that database's objects and vectors. The job reads the
head through its graph candidate, which it never publishes, and publishes
the vectors built for it. Objects whose embedding failed keep their stale
vectors, which a search drops; the rest are published, and the job fails.
"""

from __future__ import annotations

import argparse
import logging

from auto_ontology.dal.datasources import fetch_databases
from auto_ontology.jobs.runtime import JOB_LEASE_WAIT_SECONDS, pipeline
from auto_ontology.vectors import bound as bound_vectors

logger = logging.getLogger(__name__)


def database_names() -> list[str]:
    """The catalog's databases that have a schema, by name."""
    return [row["name"] for row in fetch_databases(zone_ids=None)]


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="embed")
    parser.add_argument("--database", help="reconcile only this database")
    args = parser.parse_args(argv)
    with pipeline("embed", JOB_LEASE_WAIT_SECONDS) as run:
        if args.database:
            found = bound_vectors.refresh_database(args.database)
        else:
            found = bound_vectors.reconcile()
        logger.info("Vectors: %s", found)
        run.publish_vectors(args.database or "every database")
    return 1 if found is not None and found.failed else 0
