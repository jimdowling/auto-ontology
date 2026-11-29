# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Reading the published ontology graph.

The published directory holds one checkpoint, ``checkpoint-<UTC time>-<id>``,
which the graph job replaces with a newly named one on every publish. A
read-only open loads the whole checkpoint into memory once and never writes, so
any number of processes can read the graph while the next one is published.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import relate

from auto_ontology.graph import model

OPEN_ATTEMPTS = 5
OPEN_RETRY_SECONDS = 1.0


class GraphNotPublishedError(LookupError):
    """No graph has been published at the path."""


def latest_checkpoint(path: Path) -> Path | None:
    """The newest checkpoint in the published directory ``path``, or ``None``."""
    if not path.is_dir():
        return None
    names = sorted(
        entry.name
        for entry in path.iterdir()
        if entry.name.startswith(model.CHECKPOINT_PREFIX)
    )
    return path / names[-1] if names else None


def open_graph(path: Path | None = None) -> relate.Connection:
    """A read-only connection to the newest checkpoint in the published
    directory ``path``, by default the one beside ``ontology.yaml``.

    The connection is bound to the calling thread. Raises
    :class:`GraphNotPublishedError` when no checkpoint is published, and
    retries while a publish removes the checkpoint it chose.
    """
    if path is None:
        from auto_ontology.hopsworks.config import graph_path

        path = graph_path()
    for _ in range(OPEN_ATTEMPTS):
        checkpoint = latest_checkpoint(path)
        if checkpoint is None:
            break
        try:
            return relate.connect(str(checkpoint), read_only=True)
        except relate.OperationalError:
            if latest_checkpoint(path) == checkpoint:
                raise
        time.sleep(OPEN_RETRY_SECONDS)
    raise GraphNotPublishedError(f"no ontology graph is published at {path}")


def describe(db: relate.Connection) -> dict[str, Any]:
    """What the graph holds: its ``Ontology`` node and counts per label and type."""
    ontology = next(
        iter(
            db.execute(
                f"MATCH (o:{model.ONTOLOGY}) RETURN o.name AS name, "
                "o.checkpoint AS checkpoint, o.published_at AS published_at, "
                "o.graph_model AS graph_model"
            )
        ),
        {},
    )
    nodes = {
        row["label"]: row["n"]
        for row in db.execute(
            "MATCH (n) UNWIND labels(n) AS label RETURN label, count(*) AS n"
        )
    }
    relationships = {
        row["type"]: row["n"]
        for row in db.execute("MATCH ()-[r]->() RETURN type(r) AS type, count(*) AS n")
    }
    return {**dict(ontology), "nodes": nodes, "relationships": relationships}
