# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Restoring a checkpoint: publishing it again as a new generation.

A restore never moves the head back. It publishes the checkpoint's store under
a new id, as the generation after the current head and the first of a new
epoch, so readers follow it like any other publication and can tell it from
the generations it replaced. A checkpoint directory with its manifest describes
itself, so a directory is as good an input as an id of the history, and
re-establishes a head when RonDB and HopsFS were restored to different times.
"""

from __future__ import annotations

import shutil
from pathlib import Path

from auto_ontology.store import history, manifest
from auto_ontology.store import lease as leases
from auto_ontology.store.checkout import fetch_verified
from auto_ontology.store.errors import (
    CheckpointMissingError,
    ForeignCheckpointError,
)
from auto_ontology.store.files import copy_tree
from auto_ontology.store.history import ABANDONED, UPLOADING, Head
from auto_ontology.store.lease import (
    LEASE_SECONDS,
    PIPELINE_LEASE,
    POLL_SECONDS,
    RENEW_SECONDS,
)
from auto_ontology.store.lineage import Lineage, new_checkpoint_id
from auto_ontology.store.publish import publish


def _stage_from_history(
    lineage: Lineage, checkpoint_id: str, stage: Path
) -> manifest.Manifest:
    row = history.row(checkpoint_id)
    if row is None or row["store"] != lineage.store:
        raise CheckpointMissingError(
            f"the history of the {lineage.store} store has no checkpoint "
            f"{checkpoint_id}"
        )
    if row["state"] in (UPLOADING, ABANDONED) or not row["generation"]:
        raise CheckpointMissingError(
            f"checkpoint {checkpoint_id} was never an accepted generation"
        )
    was = Head(row["id"], row["generation"], row["epoch"], row["manifest_digest"])
    return fetch_verified(lineage, was, stage)


def _stage_from_directory(
    lineage: Lineage, directory: Path, stage: Path
) -> manifest.Manifest:
    copy_tree(directory, stage)
    document = manifest.verify(stage)
    if (document.system, document.store) != (lineage.system, lineage.store):
        raise ForeignCheckpointError(
            f"{directory} is a checkpoint of the {document.store} store of "
            f"{document.system}, not of the {lineage.store} store of {lineage.system}"
        )
    return document


def restore(
    lineage: Lineage,
    source: str | Path,
    base: Path,
    *,
    operation_id: str | None = None,
    holder: str | None = None,
    wait_seconds: float = 0.0,
    ttl_seconds: float = LEASE_SECONDS,
    renew_seconds: float = RENEW_SECONDS,
    poll_seconds: float = POLL_SECONDS,
    lease_name: str = PIPELINE_LEASE,
) -> Head:
    """Publish the checkpoint ``source`` as a new generation whose parent is
    the current head, starting a new epoch; returns the new head.

    ``source`` is the id of a generation in the history, accepted or retired,
    whose directory is still in the store root, or the path of a checkpoint
    directory, which need not be known to the history. ``base`` is a local
    directory for the staged copy. Under the lease the input is copied there,
    verified and registered; nothing is collected, here or before, so a
    retired input is still there to copy. The new generation's manifest and
    row record where it came from.

    Raises :class:`~auto_ontology.store.errors.LeaseHeldError`,
    :class:`~auto_ontology.store.errors.CheckpointError` when the input is
    missing or does not verify against its manifest (and, for an id, the
    history's digest), :class:`ForeignCheckpointError` when a directory was
    published by another system or for another store,
    :class:`~auto_ontology.store.errors.HistoryMissingError` when the history
    has no row for the store, and what
    :func:`auto_ontology.store.publish.publish` raises. After any of them the
    head is unchanged.
    """
    stage = base / "restore" / new_checkpoint_id()
    with leases.held(
        lease_name,
        holder,
        wait_seconds=wait_seconds,
        ttl_seconds=ttl_seconds,
        renew_seconds=renew_seconds,
        poll_seconds=poll_seconds,
    ) as lease:
        stage.parent.mkdir(parents=True, exist_ok=True)
        try:
            if isinstance(source, Path):
                document = _stage_from_directory(lineage, source, stage)
                origin = f"directory {source} (checkpoint {document.checkpoint_id})"
            else:
                document = _stage_from_history(lineage, source, stage)
                origin = f"checkpoint {document.checkpoint_id}"
            return publish(
                lineage,
                lease,
                stage,
                history.head(lineage.store),
                operation_id=operation_id,
                counts=document.counts,
                new_epoch=True,
                origin=f"{origin}, generation {document.generation}",
                scratch=stage.parent,
            )
        finally:
            shutil.rmtree(stage, ignore_errors=True)
