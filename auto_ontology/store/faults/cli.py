# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The command line of the fault scenarios, and the process's tables and database.

The schema reads its table prefix once, at import, and the session its
``MYSQL_*`` at its first connection. Both are settled here before anything of
the store is imported, which is why this module imports none of it at the top.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import sys
from pathlib import Path

from auto_ontology.store.faults.plan import SCENARIOS

PLAN = "plan"

# 30 characters: the history's check constraint is named after its table, and
# MySQL caps a constraint's name at 64.
_PREFIX = re.compile(r"[A-Za-z0-9_]{1,30}")


def parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m auto_ontology.store.faults",
        description="Run one role of a lineage fault scenario.",
    )
    parser.add_argument(
        "scenario",
        choices=[*SCENARIOS, PLAN],
        help=f"a scenario, or '{PLAN}' to print them all as JSON",
    )
    parser.add_argument("--role")
    parser.add_argument(
        "--store-root",
        type=Path,
        help="the store root as this process reads and writes it: a local "
        "directory, or its path under the HopsFS mount",
    )
    parser.add_argument(
        "--dataset-root",
        help="the same directory relative to the project, for the dataset API; "
        "giving it makes the store root a HopsFS one and takes the database "
        "from the member's online storage connector unless MYSQL_USER is set",
    )
    parser.add_argument(
        "--table-prefix",
        help="prefix of the scenario's own lease and history tables",
    )
    parser.add_argument(
        "--scratch",
        type=Path,
        help="local disk for candidates and copies, by default a new "
        "temporary directory; never under the mount",
    )
    parser.add_argument("--system", default="lineage-faults")
    parser.add_argument(
        "--lease-ttl",
        type=float,
        help="the lease's time to live in seconds, renewed every third of it; "
        "by default the library's",
    )
    parser.add_argument(
        "--poll-seconds",
        type=float,
        help="how often a lease or a barrier is asked for again; by default "
        "the library's lease poll",
    )
    parser.add_argument(
        "--wait-seconds",
        type=float,
        default=600.0,
        help="how long a role waits for a barrier or for the lease",
    )
    return parser


def database_env() -> None:
    """Set ``MYSQL_*`` to the logged-in member's user of the project's online
    database, the way the job launchers do."""
    from auto_ontology.hopsworks.client import feature_store
    from auto_ontology.hopsworks.launch import job_database_env

    job_database_env(feature_store())


def configure(table_prefix: str, *, hopsworks: bool) -> None:
    """Settle the table prefix and, on Hopsworks, the database of this process.

    Raises ``ValueError`` for a prefix that is not 1 to 30 letters, digits and
    underscores, and ``RuntimeError`` when the schema was already imported
    with another prefix, which cannot be undone.
    """
    if not _PREFIX.fullmatch(table_prefix):
        raise ValueError(
            f"table prefix {table_prefix!r} is not 1 to 30 letters, digits and "
            "underscores"
        )
    schema = sys.modules.get("auto_ontology.dal.schema")
    if schema is not None and schema.TABLE_PREFIX != table_prefix:
        raise RuntimeError(
            f"the schema was imported with the table prefix "
            f"{schema.TABLE_PREFIX!r} before {table_prefix!r} was asked for"
        )
    os.environ["ONTOLOGY_TABLE_PREFIX"] = table_prefix
    if hopsworks and not os.environ.get("MYSQL_USER"):
        database_env()


def main(argv: list[str] | None = None) -> int:
    """Run one role; returns the exit status, 0 when the role saw what it
    expected."""
    arguments = parser()
    args = arguments.parse_args(argv)
    if args.scenario == PLAN:
        plan = {name: scenario.to_json() for name, scenario in SCENARIOS.items()}
        print(json.dumps(plan, indent=1))
        return 0
    for required in ("role", "store_root", "table_prefix"):
        if getattr(args, required) is None:
            arguments.error(f"--{required.replace('_', '-')} is required")
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    configure(args.table_prefix, hopsworks=args.dataset_root is not None)

    from auto_ontology.store.faults import roles

    if (args.scenario, args.role) not in roles.ROLES:
        known = sorted(
            role for scenario, role in roles.ROLES if scenario == args.scenario
        )
        arguments.error(f"{args.scenario} has no role {args.role!r}: {known}")
    return roles.run(args)
