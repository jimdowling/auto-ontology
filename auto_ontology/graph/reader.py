# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Reading the ontology graph without the app: the checkpoint the history
accepted, or the project's copy of it.

The store root holds accepted checkpoints beside uploads that were never
accepted, so a reader never takes the newest directory of a listing: the
history in RonDB names the head (:mod:`auto_ontology.store.history`) and the
reader opens what it names. It reads the history with the process's
online-database user, which the app, the jobs and a Data owner's or Data
scientist's terminal have; without RonDB there is no accepted checkpoint to
name, and no fallback.

  the owner         the head's checkpoint in the store root, in the owner's
                    home (:func:`accepted`)
  any other member  the project's copy of the newest accepted generation
                    that has one (:func:`project_copy`), which holds only
                    what every member may read (plan D16)

A read-only open loads the whole checkpoint into memory once and never
writes, and no checkpoint is written again under its name, so a connection
keeps the generation it opened whatever is published after it.

The functions from :func:`latest_checkpoint` on read the projection the graph
job publishes while the ontology is in RonDB, ``relate.db`` beside
``ontology.yaml``. They go with it at the switch (S9).
"""

from __future__ import annotations

import os
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import relate

from auto_ontology.graph import model
from auto_ontology.hopsworks import config, ontology_store
from auto_ontology.store import history, manifest
from auto_ontology.store.errors import CheckpointCorruptError
from auto_ontology.store.files import CHECKPOINT_PREFIX
from auto_ontology.store.graph_schema import GRAPH_MODEL
from auto_ontology.store.history import ACCEPTED, RETIRED, Head
from auto_ontology.store.project_copy import copy_name

OPEN_ATTEMPTS = 5
OPEN_RETRY_SECONDS = 1.0


class GraphNotPublishedError(LookupError):
    """There is no accepted graph to read where the reader looked."""


@dataclass(frozen=True)
class Checkpoint:
    """An accepted generation of the graph, and the directory a reader opens
    it from, read-only."""

    path: Path
    head: Head
    #: The history's head when the checkpoint was found: newer than
    #: ``head`` while the project's copy of the head is not built yet.
    latest: Head


def store_root() -> Path:
    """The system's graph store root, where its writers publish: ``graph``
    under ``ONTOLOGY_STORE_ROOT`` when that is set, else ``relate/graph``
    beside ``ontology.yaml``."""
    local = os.environ.get(ontology_store.STORE_ROOT_VARIABLE)
    return Path(local) / ontology_store.GRAPH if local else config.store_root()


def project_copy_root() -> Path:
    """Where the project's copies of the system's graph are
    (:func:`auto_ontology.hopsworks.ontology_store.project_copy_root`).
    Raises :class:`~auto_ontology.hopsworks.config.ConfigError` without
    ``ontology.yaml``."""
    return ontology_store.project_copy_root(config.load())


def _head(store: str) -> Head:
    head = history.head(store)
    if not head.initialised:
        raise GraphNotPublishedError(
            f"the {store} store is at generation 0: nothing was published yet"
        )
    return head


def _named(root: Path, name: str) -> Path:
    return root / f"{CHECKPOINT_PREFIX}{name}"


def accepted(
    root: Path | None = None, *, store: str = ontology_store.GRAPH
) -> Checkpoint:
    """The history's head and its checkpoint in the store root ``root``, by
    default the system's (:func:`store_root`): what the owner reads.

    The checkpoint's publication manifest is checked against the digest the
    history accepted; its other files are not read. Raises
    :class:`GraphNotPublishedError` at generation 0,
    :class:`~auto_ontology.store.errors.HistoryMissingError` when the history
    names no head, a :class:`~auto_ontology.store.errors.CheckpointError`
    when the directory or its manifest is missing or the manifest is not the
    accepted one, and :class:`~auto_ontology.store.errors.UnknownCheckpointError`
    for a checkpoint this build cannot read.
    """
    head = _head(store)
    path = _named(store_root() if root is None else root, head.id)
    document, digest = manifest.read(path)
    if digest != head.manifest_digest:
        raise CheckpointCorruptError(
            f"{path} does not hold the manifest the history accepted for "
            f"generation {head.generation}"
        )
    manifest.check_known(document, GRAPH_MODEL)
    return Checkpoint(path, head, head)


def _newest_first(store: str, latest: Head) -> Iterator[Head]:
    """``latest``, then the other generations the history accepted, newest
    first. Reads every row of the history only when asked for the second."""
    yield latest
    older = [
        Head(row["id"], row["generation"], row["epoch"], row["manifest_digest"])
        for row in history.rows(store)
        if row["state"] in (ACCEPTED, RETIRED)
        and row["generation"]
        and row["id"] != latest.id
    ]
    yield from sorted(older, key=lambda head: head.position, reverse=True)


def project_copy(
    root: Path | None = None, *, store: str = ontology_store.GRAPH
) -> Checkpoint:
    """The project's copy of the newest accepted generation that has one, in
    ``root``, by default the system's (:func:`project_copy_root`): what every
    member other than the owner reads.

    A job builds the copy of the head when it ends, so the newest copy can be
    of a generation before the head. Raises :class:`GraphNotPublishedError`
    at generation 0 and when no accepted generation has a copy in ``root``,
    :class:`~auto_ontology.store.errors.HistoryMissingError` when the history
    names no head, a :class:`~auto_ontology.store.errors.CheckpointError`
    when the copy's manifest is missing or names another generation, and
    :class:`~auto_ontology.store.errors.UnknownCheckpointError` for a copy
    this build cannot read.
    """
    latest = _head(store)
    root = project_copy_root() if root is None else root
    for head in _newest_first(store, latest):
        path = _named(root, copy_name(head))
        if not path.is_dir():
            continue
        document, _ = manifest.read(path)
        if (document.parent_id, document.generation) != (head.id, head.generation):
            raise CheckpointCorruptError(
                f"{path} holds generation {document.generation} of "
                f"{document.parent_id}, not {head.generation} of {head.id}"
            )
        manifest.check_known(document, GRAPH_MODEL)
        return Checkpoint(path, head, latest)
    raise GraphNotPublishedError(
        f"{root} holds no project copy of a generation the history accepted: "
        "one is built when a job ends"
    )


def open_graph(*, member: bool = False) -> relate.Connection:
    """A read-only connection to the accepted graph: the head's checkpoint
    (:func:`accepted`), or with ``member`` the project's copy of the newest
    generation that has one (:func:`project_copy`).

    The connection is bound to the calling thread. Raises what those raise,
    and ``relate.OperationalError`` when the directory does not open; a copy
    that a newer one replaced while it was opened is found again instead.
    """
    if not member:
        return relate.connect(str(accepted().path), read_only=True)
    found = project_copy()
    for _ in range(OPEN_ATTEMPTS):
        try:
            return relate.connect(str(found.path), read_only=True)
        except relate.OperationalError:
            again = project_copy()
            if again.path == found.path:
                raise
            found = again
    raise GraphNotPublishedError(
        f"the project's copy was replaced {OPEN_ATTEMPTS} times while it was opened"
    )


# region The projection, while the ontology is in RonDB (until S9)


def latest_checkpoint(path: Path) -> Path | None:
    """The newest projection checkpoint in the published directory ``path``,
    or ``None``. Only the graph job writes there, so the newest is the one it
    published last."""
    if not path.is_dir():
        return None
    names = sorted(
        entry.name
        for entry in path.iterdir()
        if entry.name.startswith(model.CHECKPOINT_PREFIX)
    )
    return path / names[-1] if names else None


def open_projection(path: Path) -> relate.Connection:
    """A read-only connection to the newest projection checkpoint in the
    published directory ``path``.

    The connection is bound to the calling thread. Raises
    :class:`GraphNotPublishedError` when no checkpoint is published, and
    retries while a publish removes the checkpoint it chose.
    """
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
    """What a projection holds: its ``Ontology`` node and counts per label
    and type."""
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


# endregion
