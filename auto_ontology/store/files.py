# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Where a store's checkpoint directories live: the store root.

A checkpoint is ``<root>/checkpoint-<id>/``, written once under a name never
used before: a HopsFS mount keeps the sizes of the files it has read under a
path, so a store replaced under the same name reads back corrupt in a pod that
read the old one. An upload is ``<root>/.tmp-<id>/`` until it is renamed, which
is what keeps a half-copied store from ever carrying a checkpoint's name.

A file store reads a checkpoint two ways. :meth:`FileStore.fetch` is the
ordinary one. :meth:`FileStore.fetch_independent` shares nothing with the path
:meth:`FileStore.upload` wrote through, and is what a publisher verifies its
own upload with: reading back through the mount it wrote on could return its
own cached bytes.
"""

from __future__ import annotations

import os
import shutil
from collections.abc import Collection, Iterator
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from pathlib import Path, PurePosixPath
from typing import Any, Protocol

from auto_ontology.store.errors import CheckpointMissingError

CHECKPOINT_PREFIX = "checkpoint-"
UPLOAD_PREFIX = ".tmp-"

_LIST_PAGE = 1000
#: Requests to the dataset API made at a time for one checkpoint. A file
#: costs two or three and a directory one, which one after the other are most
#: of a publish's time.
_DOWNLOADS = 8


class FileStore(Protocol):
    def upload(self, source: Path, checkpoint_id: str) -> None:
        """Publish the closed store directory ``source`` as ``checkpoint_id``,
        which must be new to the root."""
        ...

    def fetch(self, checkpoint_id: str, target: Path) -> None:
        """Copy the checkpoint into ``target``, a local path that does not exist.

        Raises :class:`CheckpointMissingError` when the root has no such
        checkpoint. A file that vanishes during the copy is skipped, so the
        caller has to verify what arrived.
        """
        ...

    def fetch_independent(
        self, checkpoint_id: str, target: Path, expected: Collection[str] = ()
    ) -> None:
        """As :meth:`fetch`, through a path that shares nothing with
        :meth:`upload`'s.

        ``expected`` names the files the caller believes the checkpoint
        holds, relative to it and with ``/``. It only saves a store asking
        what each of them is: everything the checkpoint holds is copied,
        expected or not, and an expected file that is not there is not.
        """
        ...

    def remove(self, checkpoint_id: str) -> None:
        """Delete the checkpoint and its upload directory, whichever exist."""
        ...

    def checkpoint_ids(self) -> list[str]:
        """The ids that have a checkpoint or an upload directory in the root."""
        ...


def copy_tree(source: Path, target: Path, *, skip_vanished: bool = False) -> None:
    """Copy the files under ``source`` into ``target``, contents only.

    With ``skip_vanished``, a file deleted while the tree is read is left out
    instead of raising ``FileNotFoundError``.
    """
    # Plain file copies: copytree also copies permissions and times, which a
    # FUSE mount may refuse after the data is written.
    for directory, _, names in os.walk(source):
        relative = Path(directory).relative_to(source)
        (target / relative).mkdir(parents=True, exist_ok=True)
        for name in names:
            try:
                shutil.copyfile(Path(directory) / name, target / relative / name)
            except FileNotFoundError:
                if not skip_vanished:
                    raise


class LocalFileStore:
    """A store root that is a directory of this machine, or of a mount.

    A checkpoint id names an entry of the root and nothing else: one whose
    path, symbolic links resolved, is not an entry of the resolved root is
    not there (:class:`CheckpointMissingError`), and :meth:`remove` leaves it
    alone.
    """

    def __init__(self, root: Path) -> None:
        self.root = root

    def _entry(self, name: str) -> Path:
        path = self.root / name
        if path.resolve().parent != self.root.resolve():
            raise CheckpointMissingError(f"{name!r} is not an entry of {self.root}")
        return path

    def _checkpoint(self, checkpoint_id: str) -> Path:
        return self._entry(f"{CHECKPOINT_PREFIX}{checkpoint_id}")

    def _incoming(self, checkpoint_id: str) -> Path:
        return self._entry(f"{UPLOAD_PREFIX}{checkpoint_id}")

    def upload(self, source: Path, checkpoint_id: str) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        incoming = self._incoming(checkpoint_id)
        copy_tree(source, incoming)
        incoming.rename(self._checkpoint(checkpoint_id))

    def fetch(self, checkpoint_id: str, target: Path) -> None:
        source = self._checkpoint(checkpoint_id)
        if not source.is_dir():
            raise CheckpointMissingError(f"{source} does not exist")
        target.mkdir(parents=True)
        copy_tree(source, target, skip_vanished=True)

    def fetch_independent(
        self, checkpoint_id: str, target: Path, expected: Collection[str] = ()
    ) -> None:
        self.fetch(checkpoint_id, target)

    def remove(self, checkpoint_id: str) -> None:
        for entry in (self._incoming, self._checkpoint):
            try:
                shutil.rmtree(entry(checkpoint_id), ignore_errors=True)
            except CheckpointMissingError:
                continue

    def checkpoint_ids(self) -> list[str]:
        if not self.root.is_dir():
            return []
        found = set()
        for entry in self.root.iterdir():
            for prefix in (CHECKPOINT_PREFIX, UPLOAD_PREFIX):
                if entry.name.startswith(prefix):
                    found.add(entry.name.removeprefix(prefix))
        return sorted(found)


class HopsworksFileStore:
    """A store root on HopsFS.

    Uploads, ordinary reads and deletes go through the FUSE mount, where the
    root is ``mount_root``. The independent read downloads through the dataset
    API of the ``hopsworks`` client, which names the same directory
    ``dataset_root``, relative to the project. ``dataset_api`` defaults to the
    process's login (:func:`auto_ontology.hopsworks.client.login`).
    """

    def __init__(
        self, mount_root: Path, dataset_root: str, dataset_api: Any | None = None
    ) -> None:
        self._mount = LocalFileStore(mount_root)
        self._dataset_root = dataset_root.strip("/")
        self._api = dataset_api

    def _dataset_api(self) -> Any:
        if self._api is None:
            from auto_ontology.hopsworks.client import login

            self._api = login().get_dataset_api()
        return self._api

    def upload(self, source: Path, checkpoint_id: str) -> None:
        self._mount.upload(source, checkpoint_id)

    def fetch(self, checkpoint_id: str, target: Path) -> None:
        self._mount.fetch(checkpoint_id, target)

    def fetch_independent(
        self, checkpoint_id: str, target: Path, expected: Collection[str] = ()
    ) -> None:
        api = self._dataset_api()
        remote = f"{self._dataset_root}/{self._mount._checkpoint(checkpoint_id).name}"
        if not api.exists(remote):
            raise CheckpointMissingError(f"the dataset API finds no {remote}")
        target.mkdir(parents=True)
        with ThreadPoolExecutor(_DOWNLOADS, "checkpoint-download") as pool:
            _download(api, remote, target, pool, set(expected))

    def remove(self, checkpoint_id: str) -> None:
        self._mount.remove(checkpoint_id)

    def checkpoint_ids(self) -> list[str]:
        return self._mount.checkpoint_ids()


def _download(
    api: Any, remote: str, target: Path, pool: ThreadPoolExecutor, files: set[str]
) -> None:
    """Copy everything under the directory ``remote`` into ``target``.

    Every listing and every download is a task of its own in ``pool``, and
    what a listing finds is handed out from the calling thread: no task waits
    for another, so the pool cannot wait on itself. ``files`` are names,
    relative to ``remote``, known to be files; what else a listing shows is
    asked for, and a directory among it is listed in turn.
    """
    directories = {
        parent.as_posix()
        for name in files
        for parent in PurePosixPath(name).parents
        if parent.as_posix() != "."
    }

    def listed(directory: str, relative: str) -> tuple[str, list[str]]:
        return relative, list(_entries(api, directory))

    def downloaded(entry: str, relative: str) -> None:
        api.download(entry, str(target / relative), overwrite=True)

    def asked(entry: str, relative: str) -> tuple[str, list[str]] | None:
        if api.get(entry)["attributes"].get("dir"):
            return listed(entry, relative)
        return downloaded(entry, relative)

    pending: set[Future[tuple[str, list[str]] | None]] = {
        pool.submit(listed, remote, "")
    }
    while pending:
        done, pending = wait(pending, return_when=FIRST_COMPLETED)
        for finished in done:
            found = finished.result()
            if found is None:
                continue
            relative, entries = found
            (target / relative).mkdir(parents=True, exist_ok=True)
            for entry in entries:
                name = (PurePosixPath(relative) / PurePosixPath(entry).name).as_posix()
                if name in files:
                    pending.add(pool.submit(downloaded, entry, name))
                elif name in directories:
                    pending.add(pool.submit(listed, entry, name))
                else:
                    pending.add(pool.submit(asked, entry, name))


def _entries(api: Any, remote: str) -> Iterator[str]:
    offset = 0
    while True:
        page = api.list(remote, offset=offset, limit=_LIST_PAGE)
        yield from page
        if len(page) < _LIST_PAGE:
            return
        offset += len(page)
