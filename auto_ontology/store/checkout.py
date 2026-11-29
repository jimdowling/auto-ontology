# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Checking the head out: a private, verified local copy of the accepted checkpoint.

Nobody opens a checkpoint in the store root. A reader or writer copies it to
its own disk and verifies the copy against the manifest the history names
before opening it, so it can never be handed a store that retention is deleting
underneath it: a copy that fails makes it resolve the head again. A copy that
verifies and was written for another graph model, by a newer relate or in a
store format this build does not know is refused, never opened.
"""

from __future__ import annotations

import shutil
import time
from dataclasses import dataclass
from pathlib import Path

from auto_ontology.store import history, manifest
from auto_ontology.store.errors import (
    CheckpointCorruptError,
    CheckpointError,
    HeadCorruptError,
    NotInitialisedError,
    RetiredWhileCopyingError,
)
from auto_ontology.store.history import ACCEPTED, Head
from auto_ontology.store.lineage import Lineage

CHECKOUT_SECONDS = 60.0
RETRY_SECONDS = 1.0


@dataclass(frozen=True)
class Checkout:
    path: Path
    head: Head
    manifest: manifest.Manifest


def verify_copy(lineage: Lineage, head: Head, directory: Path) -> manifest.Manifest:
    """Check that ``directory`` holds exactly the checkpoint ``head`` names.

    Raises a :class:`~auto_ontology.store.errors.CheckpointError` saying
    whether the copy is missing, incomplete or corrupt. ``directory`` is left
    as it is.
    """
    document = manifest.verify(directory, head.manifest_digest)
    described = (document.system, document.store, document.checkpoint_id)
    if described != (lineage.system, lineage.store, head.id):
        raise CheckpointCorruptError(
            f"the manifest of checkpoint {head.id} describes {described}"
        )
    return document


def fetch_verified(lineage: Lineage, head: Head, target: Path) -> manifest.Manifest:
    """Copy the checkpoint ``head`` names into ``target`` and verify it.

    ``target`` must not exist. Raises as :func:`verify_copy` does, and leaves
    no ``target`` behind then.
    """
    try:
        lineage.files.fetch(head.id, target)
        return verify_copy(lineage, head, target)
    except BaseException:
        shutil.rmtree(target, ignore_errors=True)
        raise


def fetch_known(lineage: Lineage, head: Head, target: Path) -> manifest.Manifest:
    """:func:`fetch_verified`, for a copy that is going to be opened.

    Raises beyond it :class:`~auto_ontology.store.errors.UnknownCheckpointError`
    when this build does not know the checkpoint's graph model, relate version
    or store format, and leaves no ``target`` behind then either.
    """
    document = fetch_verified(lineage, head, target)
    try:
        manifest.check_known(document, lineage.model)
    except BaseException:
        shutil.rmtree(target, ignore_errors=True)
        raise
    return document


def checkout(
    lineage: Lineage,
    target: Path,
    *,
    deadline_seconds: float = CHECKOUT_SECONDS,
    retry_seconds: float = RETRY_SECONDS,
) -> Checkout:
    """Copy the head's checkpoint to ``target``, which must not exist, and
    verify it against the manifest the history names.

    The store in ``target`` is closed and nobody else's: the caller may open
    it read-only or writable. When files are missing or wrong the head is
    resolved again and the copy repeated, for up to ``deadline_seconds``; the
    head returned is the one the copy was made of, which a publish meanwhile
    can have left behind.

    Raises :class:`NotInitialisedError` at generation 0,
    :class:`~auto_ontology.store.errors.HistoryMissingError` when the history
    names no head, :class:`RetiredWhileCopyingError` when at the deadline the
    last checkpoint tried had been retired during its copy,
    :class:`HeadCorruptError` when it is still accepted and does not verify,
    and :class:`~auto_ontology.store.errors.UnknownCheckpointError`, at once,
    when the head verifies and this build does not know how to read it.
    """
    give_up = time.monotonic() + deadline_seconds
    while True:
        head = history.head(lineage.store)
        if not head.initialised:
            raise NotInitialisedError(
                f"the {lineage.store} store of {lineage.system} is at generation 0"
            )
        try:
            return Checkout(target, head, fetch_known(lineage, head, target))
        except CheckpointError as problem:
            retired = history.state(head.id) != ACCEPTED
            if time.monotonic() >= give_up:
                if retired:
                    raise RetiredWhileCopyingError(
                        f"checkpoint {head.id} (generation {head.generation}) "
                        f"was retired while copying: {problem}"
                    ) from problem
                raise HeadCorruptError(
                    f"the head {head.id} (generation {head.generation}) is "
                    f"corrupt: {problem}"
                ) from problem
            if not retired:
                # Same head next time: give whatever is wrong a moment to pass.
                time.sleep(retry_seconds)
