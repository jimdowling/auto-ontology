# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Rebuild the ontology graph from the store and publish it as one checkpoint.

The graph job is the graph's only writer. It writes a fresh relate store on the
container's own disk, so the write-ahead log never touches HopsFS; clones it
with ``relate clone``, which leaves a store whose log is empty; and adds that
clone to the published directory as a new ``checkpoint-<UTC time>-<id>``
directory, removing the one before. Readers open the newest checkpoint
read-only (:func:`auto_ontology.graph.reader.open_projection`). Only while the
ontology is in RonDB: on relate the jobs publish the graph store themselves.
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
from auto_ontology.graph.model import CHECKPOINT_PREFIX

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


def write_graph(
    db: relate.Connection, name: str, checkpoint: str, published_at: str
) -> dict[str, int]:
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
        "{name: $name, checkpoint: $checkpoint, published_at: $published_at, "
        "graph_model: $graph_model})",
        {
            "name": name,
            "checkpoint": checkpoint,
            "published_at": published_at,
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


def _install(stage: Path, target: Path, checkpoint: str) -> Path:
    """Add ``stage`` to ``target`` as ``checkpoint`` and remove everything else
    there; returns the checkpoint's path.

    A checkpoint never takes a name a reader has opened before: a HopsFS mount
    keeps the sizes of the files it has read under a path, so a store replaced
    under the same name reads back corrupt in a pod that read the old one.
    The rename is what makes a half-copied store invisible to readers.
    """
    if not target.parent.is_dir():
        raise GraphPublishError(f"{target.parent} does not exist")
    target.mkdir(exist_ok=True)
    incoming = target / f".tmp-{checkpoint}"
    published = target / checkpoint
    _copy_tree(stage, incoming)
    incoming.rename(published)
    # Only the graph job writes here: the previous checkpoint, and whatever a
    # run killed mid-publish left behind.
    for other in target.iterdir():
        if other == published:
            continue
        if other.is_dir():
            shutil.rmtree(other, ignore_errors=True)
        else:
            other.unlink(missing_ok=True)
    return published


def publish(name: str, target: Path) -> dict[str, int]:
    """Rebuild the graph from the store and publish it as a new checkpoint in
    the directory ``target``.

    Returns the counts :func:`write_graph` wrote. Raises
    :class:`GraphPublishError` when the CLI is missing or mismatched, the clone
    fails, or the clone does not read back what was written; the published
    graph is then left as it was.
    """
    cli = relate_cli()
    now = utcnow()
    checkpoint = f"{CHECKPOINT_PREFIX}{now:%Y%m%dT%H%M%S%fZ}-{uuid.uuid4().hex[:8]}"
    work = _work_dir(name)
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    local, stage = work / "graph", work / "stage"
    try:
        db = relate.connect(str(local))
        try:
            counts = write_graph(db, name, checkpoint, now.isoformat())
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
        published = _install(stage, target, checkpoint)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    logger.info("Published the ontology graph at %s: %s", published, counts)
    return counts
