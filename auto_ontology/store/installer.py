# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Installing accepted generations on a reader's own disk.

``<base>/accepted/<id>/`` is a verified copy of the accepted checkpoint ``id``.
Nothing writes it once it is there, so any number of threads and processes of
the pod open it read-only. A generation gets there one way only, whoever asks:
copied and verified under ``<base>/staging``, then renamed into place, once
per id. Every staged copy has a name of its own, and an installer that starts
removes only what a killed process left there long ago, so several processes
of the pod can install side by side. The publisher of a generation holds its
copy already, the closed candidate, and has it verified and renamed into place
the same way, without the download (:meth:`Installer.install_local`).
"""

from __future__ import annotations

import logging
import os
import shutil
import threading
import time
from collections.abc import Collection
from dataclasses import dataclass
from pathlib import Path

from auto_ontology.store import history, manifest
from auto_ontology.store.checkout import fetch_known, verify_copy
from auto_ontology.store.errors import CheckpointError, NotInitialisedError
from auto_ontology.store.history import Head
from auto_ontology.store.lineage import Lineage, new_checkpoint_id

logger = logging.getLogger(__name__)

#: What a killed installer left in staging is removed once it is this old.
STALE_STAGING_SECONDS = 3600.0


@dataclass(frozen=True)
class Installed:
    path: Path
    checkpoint_id: str
    epoch: int
    generation: int

    @property
    def position(self) -> tuple[int, int]:
        return (self.epoch, self.generation)


class Installer:
    """The accepted generations under one local ``base``, for one process.

    Safe to call from several threads, and several installers may share one
    ``base``.
    """

    def __init__(self, lineage: Lineage, base: Path) -> None:
        self._lineage = lineage
        self._accepted = base / "accepted"
        self._lock = threading.Lock()
        self._accepted.mkdir(parents=True, exist_ok=True)
        self._staging = base / "staging"
        self._staging.mkdir(parents=True, exist_ok=True)
        _remove_stale(self._staging)

    def current(self) -> Installed | None:
        """The installed generation with the highest (epoch, generation)."""
        return max(self._installed(), key=lambda found: found.position, default=None)

    def install(self, head: Head | None = None) -> Installed:
        """Install ``head``, by default the history's head, and return the
        generation to serve.

        That is ``head`` unless a generation with a higher
        (epoch, generation) is installed already: an older one is never
        installed over a newer, so a slow copy cannot take a reader back.
        Concurrent calls for one id copy it once.

        Raises :class:`NotInitialisedError` at generation 0, a
        :class:`~auto_ontology.store.errors.CheckpointError` when the copy does
        not verify, and
        :class:`~auto_ontology.store.errors.UnknownCheckpointError` when this
        build does not know how to read it. Each leaves what is installed as
        it was.
        """
        if head is None:
            head = history.head(self._lineage.store)
        if not head.initialised:
            raise NotInitialisedError(
                f"the {self._lineage.store} store of {self._lineage.system} "
                "is at generation 0"
            )
        with self._lock:
            newest = self.current()
            if newest is not None and newest.position >= head.position:
                return newest
            target = self._accepted / head.id
            stage = self._staging / f"{head.id}-{new_checkpoint_id()}"
            fetch_known(self._lineage, head, stage)
            try:
                os.rename(stage, target)
            except OSError:
                # Another process of the pod renamed the same id into place first.
                shutil.rmtree(stage, ignore_errors=True)
                if not target.is_dir():
                    raise
            return Installed(target, head.id, head.epoch, head.generation)

    def install_local(self, head: Head, source: Path) -> Installed:
        """Install the closed store in ``source``, which was just accepted as
        ``head``, by renaming it into place; returns the generation to serve.

        For the publisher of ``head``: ``source`` is its candidate, with the
        manifest the publish wrote, and has to be on the file system of
        ``base``. It is verified against the digest the history accepted, as a
        download is, and nothing is fetched. ``source`` is left where it is
        when a generation at least as new is installed already, which is then
        returned, and when this raises.

        Raises a :class:`~auto_ontology.store.errors.CheckpointError` when
        ``source`` is not what was accepted,
        :class:`~auto_ontology.store.errors.UnknownCheckpointError` as
        :meth:`install` does, and ``OSError`` when the rename fails.
        """
        with self._lock:
            newest = self.current()
            if newest is not None and newest.position >= head.position:
                return newest
            document = verify_copy(self._lineage, head, source)
            manifest.check_known(document, self._lineage.model)
            target = self._accepted / head.id
            try:
                os.rename(source, target)
            except OSError:
                # Another process of the pod installed the same id first.
                if not target.is_dir():
                    raise
            return Installed(target, head.id, head.epoch, head.generation)

    def prune(self, referenced: Collection[str]) -> list[str]:
        """Delete every installed generation but the current one and those in
        ``referenced``; returns the ids deleted.

        ``referenced`` has to name every id something still has open or is
        about to open: only the caller knows its handles.
        """
        with self._lock:
            installed = self._installed()
            newest = max(installed, key=lambda found: found.position, default=None)
            removed = []
            for found in installed:
                if found is newest or found.checkpoint_id in referenced:
                    continue
                # Renamed away first, so no opener meets a half-deleted store.
                gone = self._staging / f"gone-{new_checkpoint_id()}"
                os.rename(found.path, gone)
                shutil.rmtree(gone, ignore_errors=True)
                removed.append(found.checkpoint_id)
            return removed

    def _installed(self) -> list[Installed]:
        found = []
        for entry in self._accepted.iterdir():
            try:
                document, _ = manifest.read(entry)
            except CheckpointError:
                logger.warning("Ignoring %s: it has no readable manifest", entry)
                continue
            found.append(
                Installed(entry, entry.name, document.epoch, document.generation)
            )
        return found


def _remove_stale(staging: Path) -> None:
    oldest = time.time() - STALE_STAGING_SECONDS
    for entry in staging.iterdir():
        try:
            if entry.stat().st_mtime < oldest:
                shutil.rmtree(entry, ignore_errors=True)
        except FileNotFoundError:
            continue
