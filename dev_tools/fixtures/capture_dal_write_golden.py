# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Record the write golden: what every DAL write leaves in the store.

The scenario in ``dev_tools/fixtures/write_golden/scenario.py`` is run twice,
each time against a schema dropped and built again, and the two normalised
recordings have to be identical before anything is written. That is the check
that the oracle is a property of the code and not of one run's ids, clocks or
row order.

Two files come out. ``dal_writes.json`` is the oracle the replay test
(``auto_ontology/dal/tests/test_golden_writes.py``) compares against.
``dal_writes.raw.json.gz`` holds both runs un-normalised, with the store's real
ids and timestamps and the token each id was bound to; it is for diagnosing a
difference, is not compared by anything, and is not committed.

**Re-recording is a decision, not a fix.** Record on the implementation whose
behaviour is the reference, with the store and fixture sources of ``make
ndb-up``::

    uv run python -m dev_tools.fixtures.capture_dal_write_golden

``MYSQL_*`` and ``CONNECTION_STRINGS`` are read as the tests read them. Every
table of the database named by ``MYSQL_DB`` is dropped.
"""

from __future__ import annotations

import gzip
import json
import logging
import os
from pathlib import Path
from typing import Any

from auto_ontology._dal_switch import graph_mode
from dev_tools.fixtures.write_golden import runner

logger = logging.getLogger("dev_tools.fixtures.capture_dal_write_golden")

GOLDEN_DIR = (
    Path(__file__).resolve().parents[2] / "auto_ontology" / "dal" / "tests" / "golden"
)
ORACLE = GOLDEN_DIR / "dal_writes.json"
RAW = GOLDEN_DIR / "dal_writes.raw.json.gz"
#: Where the graph port differs from the oracle on purpose: by step name, the
#: parts of the step's record relate gives instead (``record``), the named
#: case in ``auto_ontology/dal_graph/tests`` that pins the difference
#: (``pinned_by``) and why (``why``).
GRAPH_ACCEPTED = GOLDEN_DIR / "dal_writes_graph_accepted.json"


def load_oracle() -> dict[str, Any]:
    """The recorded oracle, or an empty one when it has not been recorded."""
    if not ORACLE.is_file():
        return {"meta": {}, "initial": {}, "steps": []}
    return json.loads(ORACLE.read_text())


def load_graph_accepted() -> dict[str, dict[str, Any]]:
    """The accepted differences of the graph leg (:data:`GRAPH_ACCEPTED`)."""
    return json.loads(GRAPH_ACCEPTED.read_text())


def rebuild_schema() -> None:
    """Drop every table and run the migrations, as the test session does."""
    from sqlalchemy import create_engine, text

    from auto_ontology.dal import migrations
    from auto_ontology.dal import schema as s
    from auto_ontology.dal.session import dispose_engine, get_engine
    from auto_ontology.infra.mysql import mysql_url

    dispose_engine()
    server = create_engine(mysql_url().set(database=""))
    with server.begin() as connection:
        connection.execute(
            text(f"CREATE DATABASE IF NOT EXISTS `{os.environ['MYSQL_DB']}`")
        )
    server.dispose()
    s.METADATA.drop_all(get_engine())
    migrations.migrate(migrations.DirectDDL())


def _first_difference(first: dict[str, Any], second: dict[str, Any]) -> str:
    if first["initial"] != second["initial"]:
        return runner.difference(
            first["initial"], second["initial"], "the fixture differs between runs"
        )
    for one, other in zip(first["steps"], second["steps"]):
        if one != other:
            return runner.difference(
                one, other, f"step {one['step']} {one['name']} differs between runs"
            )
    return runner.difference(first["meta"], second["meta"], "the runs differ in size")


def record_twice() -> tuple[dict[str, Any], dict[str, Any]]:
    """Record from scratch twice; returns the oracle and both raw captures.

    Raises ``SystemExit`` with the first differing step when the two
    normalised recordings are not identical.
    """
    recordings = []
    for attempt in ("first", "second"):
        logger.info("%s run: rebuilding the schema", attempt)
        rebuild_schema()
        logger.info("%s run: recording", attempt)
        recordings.append(runner.record())
    (first, first_raw), (second, second_raw) = recordings
    if first != second:
        raise SystemExit(
            "the scenario is not deterministic, nothing was written\n"
            + _first_difference(first, second)
        )
    return first, {"first_run": first_raw, "second_run": second_raw}


def main() -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(name)s: %(message)s"
    )
    for name in ("MYSQL_USER", "MYSQL_DB", "CONNECTION_STRINGS"):
        if not os.environ.get(name):
            raise SystemExit(f"{name} is not set; see the module docstring")
    if graph_mode():
        raise SystemExit(
            "AUTO_ONTOLOGY_DAL=graph: the oracle is RonDB's recording, which the "
            "graph leg replays (test_golden_writes.py) with the differences in "
            f"{GRAPH_ACCEPTED.name}; record with the variable unset"
        )

    oracle, raw = record_twice()
    oracle["meta"]["recorded_on"] = "RonDB (MySQL NDB Cluster), SQLAlchemy Core DAL"

    GOLDEN_DIR.mkdir(parents=True, exist_ok=True)
    ORACLE.write_text(runner.dumps(oracle) + "\n")
    with gzip.open(RAW, "wt", encoding="utf-8") as out:
        json.dump(raw, out, default=str, ensure_ascii=False)

    meta = oracle["meta"]
    logger.info("two runs identical")
    logger.info("wrote %s (%s bytes)", ORACLE, f"{ORACLE.stat().st_size:,}")
    logger.info("wrote %s (diagnostic, not committed)", RAW)
    logger.info("  steps:            %d", meta["steps"])
    logger.info("  error cases:      %d", meta["error_cases"])
    logger.info("  functions called: %d", len(meta["functions_called"]))


if __name__ == "__main__":
    main()
