# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Rebuild the ontology graph from the store and publish it as one checkpoint.

The graph job is the graph's only writer. It writes a fresh relate store on the
container's own disk, so the write-ahead log never touches HopsFS; clones it
with ``relate clone``, which leaves a store whose log is empty; and puts that
clone in place of the published one. Readers open the published store
read-only (:mod:`auto_ontology.graph.reader`).
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import tempfile
import uuid
from collections.abc import Iterable, Mapping
from datetime import date, datetime
from pathlib import Path
from typing import Any

import relate

from auto_ontology.dal.session import store
from auto_ontology.dal.types import utcnow
from auto_ontology.graph import model

logger = logging.getLogger(__name__)

#: Rows per ``UNWIND``. Each statement is one WAL fsync, so fewer and larger
#: statements are what keeps a rebuild fast.
BATCH_ROWS = 5000


class GraphPublishError(RuntimeError):
    """The graph could not be built or published; the published one is unchanged."""


def _value(value: Any) -> Any:
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, Mapping) or (
        isinstance(value, list) and not all(isinstance(v, str) for v in value)
    ):
        return json.dumps(value, sort_keys=True, default=str)
    return value


def _properties(row: Mapping[str, Any]) -> dict[str, Any]:
    return {key: _value(value) for key, value in row.items() if value is not None}


def _batches(rows: list[dict[str, Any]]) -> Iterable[list[dict[str, Any]]]:
    for start in range(0, len(rows), BATCH_ROWS):
        yield rows[start : start + BATCH_ROWS]


def write_graph(db: relate.Connection, name: str) -> dict[str, int]:
    """Write the whole graph into ``db``, which must be empty.

    Returns the count written per label and relationship type. Relationships
    whose endpoint is missing are skipped, which happens only when the app
    deletes a row while the job reads.
    """
    counts: dict[str, int] = {}
    for nodes in model.NODES:
        db.execute(
            f"CREATE INDEX {nodes.label.lower()}_id IF NOT EXISTS "
            f"FOR (n:{nodes.label}) ON (n.id)"
        )
        rows = [_properties(row) for row in store().query_read(nodes.query)]
        for batch in _batches(rows):
            db.execute(
                f"UNWIND $rows AS row CREATE (n:{nodes.label}) SET n = row",
                {"rows": batch},
            )
        counts[nodes.label] = len(rows)
    for edges in model.EDGES:
        rows = [
            {
                "source": row.pop("source"),
                "target": row.pop("target"),
                "properties": _properties(row),
            }
            for row in store().query_read(edges.query)
        ]
        written = 0
        for batch in _batches(rows):
            result = db.execute(
                f"UNWIND $rows AS row "
                f"MATCH (a:{edges.source_label} {{id: row.source}}) "
                f"MATCH (b:{edges.target_label} {{id: row.target}}) "
                f"CREATE (a)-[r:{edges.type}]->(b) SET r = row.properties "
                f"RETURN count(r) AS n",
                {"rows": batch},
            )
            written += next(iter(result))["n"]
        counts[edges.type] = counts.get(edges.type, 0) + written
    db.execute(
        f"CREATE (:{model.ONTOLOGY} "
        "{name: $name, published_at: $published_at, graph_model: $graph_model})",
        {
            "name": name,
            "published_at": utcnow().isoformat(),
            "graph_model": model.GRAPH_MODEL,
        },
    )
    return counts


def relate_cli() -> str:
    """The ``relate`` CLI, checked against the ``relate-db`` package's version.

    ``relate clone`` writes the store the package reads back, and a store
    written by a newer relate fails to open in an older one.
    """
    cli = shutil.which("relate")
    if cli is None:
        raise GraphPublishError("the relate CLI is not on PATH")
    output = subprocess.run(
        [cli, "--version"], check=True, capture_output=True, text=True
    ).stdout
    version = output.split()[1].lstrip("v") if output.startswith("Relate ") else ""
    if version != relate.__version__:
        raise GraphPublishError(
            f"relate CLI {output.strip()!r} does not match relate-db {relate.__version__}"
        )
    return cli


def _work_dir(name: str) -> Path:
    home = Path.home()
    base = home if os.access(home, os.W_OK) else Path(tempfile.gettempdir())
    return base / ".relate" / name


def _copy_tree(source: Path, target: Path) -> None:
    # Plain file copies: copytree also copies permissions and times, which a
    # FUSE mount may refuse after the data is written.
    for directory, _, files in os.walk(source):
        relative = Path(directory).relative_to(source)
        (target / relative).mkdir(parents=True, exist_ok=True)
        for file in files:
            shutil.copyfile(Path(directory) / file, target / relative / file)


def _replace(stage: Path, target: Path) -> None:
    """Put ``stage`` at ``target``, leaving no window in which a half-copied
    store is readable there. A reader that opens during the two renames finds
    nothing and retries."""
    parent = target.parent
    if not parent.is_dir():
        raise GraphPublishError(f"{parent} does not exist")
    # Leftovers of a run killed mid-publish: only the graph job writes here.
    for leftover in parent.glob(f".{target.name}.*"):
        shutil.rmtree(leftover, ignore_errors=True)
    token = uuid.uuid4().hex[:12]
    incoming = parent / f".{target.name}.tmp-{token}"
    outgoing = parent / f".{target.name}.old-{token}"
    _copy_tree(stage, incoming)
    if target.exists():
        target.rename(outgoing)
    incoming.rename(target)
    shutil.rmtree(outgoing, ignore_errors=True)


def publish(name: str, target: Path) -> dict[str, int]:
    """Rebuild the graph from the store and publish it at ``target``.

    Returns the counts :func:`write_graph` wrote. Raises
    :class:`GraphPublishError` when the CLI is missing or mismatched, the clone
    fails, or the clone does not read back what was written; the published
    graph is then left as it was.
    """
    cli = relate_cli()
    work = _work_dir(name)
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    local, stage = work / "graph", work / "stage"
    try:
        db = relate.connect(str(local))
        try:
            counts = write_graph(db, name)
        finally:
            db.close()
        clone = subprocess.run(
            [cli, "clone", str(local), str(stage)],
            capture_output=True,
            text=True,
            env={**os.environ, "RELATE_TELEMETRY": "0"},
        )
        if clone.returncode != 0:
            raise GraphPublishError(f"relate clone failed: {clone.stderr.strip()}")
        check = relate.connect(str(stage), read_only=True)
        try:
            cloned = next(iter(check.execute("MATCH (n) RETURN count(n) AS n")))["n"]
        finally:
            check.close()
        written = sum(counts[nodes.label] for nodes in model.NODES) + 1
        if cloned != written:
            raise GraphPublishError(
                f"the clone holds {cloned} nodes, {written} were written"
            )
        _replace(stage, target)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    logger.info("Published the ontology graph at %s: %s", target, counts)
    return counts
