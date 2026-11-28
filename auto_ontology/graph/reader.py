# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Reading the published ontology graph.

A read-only open loads the whole checkpoint into memory once and never writes,
so any number of processes can read the graph while the graph job publishes the
next one. A reader that opens in the instant the graph job swaps the
checkpoint finds no store and retries.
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


def open_graph(path: Path | None = None) -> relate.Connection:
    """A read-only connection to the graph published at ``path``, by default
    the one beside ``ontology.yaml``.

    The connection is bound to the calling thread. Raises
    :class:`GraphNotPublishedError` when there is no store and no publish under
    way, or still none after :data:`OPEN_ATTEMPTS` tries during one.
    """
    if path is None:
        from auto_ontology.hopsworks.config import graph_path

        path = graph_path()
    for attempt in range(OPEN_ATTEMPTS):
        try:
            return relate.connect(str(path), read_only=True)
        except relate.OperationalError as error:
            if "requires an existing database" not in str(error):
                raise
        # The graph job stages the next checkpoint as `.relate.db.tmp-*` and
        # moves the current one aside as `.relate.db.old-*`.
        publishing = any(path.parent.glob(f".{path.name}.*"))
        if not publishing or attempt + 1 == OPEN_ATTEMPTS:
            break
        time.sleep(OPEN_RETRY_SECONDS)
    raise GraphNotPublishedError(f"no ontology graph is published at {path}")


def describe(db: relate.Connection) -> dict[str, Any]:
    """What the graph holds: its ``Ontology`` node and counts per label and type."""
    ontology = next(
        iter(
            db.execute(
                f"MATCH (o:{model.ONTOLOGY}) RETURN o.name AS name, "
                "o.published_at AS published_at, o.graph_model AS graph_model"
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
