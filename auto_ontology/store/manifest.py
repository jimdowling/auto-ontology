# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The publication manifest of a checkpoint, and the check against it.

A checkpoint directory holds a closed relate store and ``publication.json``,
written by the publisher after the store is closed. The manifest names every
other file with its length and sha256, so a copy can be verified without relate
and without the publisher. It is not relate's own ``manifest.json``, which
describes the store to the engine. The sha256 of the manifest file itself is
what the history row records, so a row names exactly one set of bytes.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path, PurePosixPath
from typing import Any

import relate
from packaging.version import InvalidVersion, Version

from auto_ontology.store.errors import (
    CheckpointCorruptError,
    CheckpointIncompleteError,
    CheckpointMissingError,
    UnknownCheckpointError,
)
from auto_ontology.store.lineage import Counts

MANIFEST_NAME = "publication.json"
MANIFEST_VERSION = 1

#: The store formats the pinned relate is known to open, from opening real
#: checkpoints: relate's version and its store format move separately.
KNOWN_STORE_FORMATS = frozenset({5})

_RELATE_MANIFEST = "manifest.json"
_READ_BYTES = 1 << 20


@dataclass(frozen=True)
class FileEntry:
    #: Relative to the checkpoint directory, with ``/`` separators.
    name: str
    length: int
    sha256: str


@dataclass(frozen=True)
class Manifest:
    system: str
    store: str
    checkpoint_id: str
    generation: int
    epoch: int
    parent_id: str
    operation_id: str | None
    #: The database's clock at registration, UTC.
    published_at: datetime
    publisher: str | None
    model: int
    relate_version: str
    #: ``format_version`` of relate's own manifest.
    store_format: int | None
    counts: Counts
    files: tuple[FileEntry, ...]
    #: For a restored generation, the checkpoint it was restored from.
    origin: str | None = None
    #: For a project copy, the version of the allowlist it was built under
    #: (:attr:`auto_ontology.store.project_copy.Allowlist.version`).
    policy_version: int | None = None

    def to_json(self) -> dict[str, Any]:
        return {
            "manifest_version": MANIFEST_VERSION,
            "system": self.system,
            "store": self.store,
            "checkpoint_id": self.checkpoint_id,
            "generation": self.generation,
            "epoch": self.epoch,
            "parent_id": self.parent_id,
            "operation_id": self.operation_id,
            "published_at": self.published_at.isoformat(),
            "publisher": self.publisher,
            "model": self.model,
            "relate_version": self.relate_version,
            "store_format": self.store_format,
            "counts": self.counts.to_json(),
            "origin": self.origin,
            "policy_version": self.policy_version,
            "files": [
                {"name": entry.name, "length": entry.length, "sha256": entry.sha256}
                for entry in self.files
            ],
        }

    @classmethod
    def from_json(cls, document: dict[str, Any]) -> Manifest:
        """Raises ``ValueError``, ``KeyError`` or ``TypeError`` on a document
        that is not a manifest of this version, or that names a file outside
        the directory."""
        if document.get("manifest_version") != MANIFEST_VERSION:
            raise ValueError(
                f"unsupported manifest_version {document.get('manifest_version')!r}"
            )
        files = tuple(
            FileEntry(
                name=_inside(entry["name"]),
                length=int(entry["length"]),
                sha256=str(entry["sha256"]),
            )
            for entry in document["files"]
        )
        return cls(
            system=document["system"],
            store=document["store"],
            checkpoint_id=document["checkpoint_id"],
            generation=int(document["generation"]),
            epoch=int(document["epoch"]),
            parent_id=document["parent_id"],
            operation_id=document.get("operation_id"),
            published_at=datetime.fromisoformat(document["published_at"]),
            publisher=document.get("publisher"),
            model=document["model"],
            relate_version=document["relate_version"],
            store_format=document.get("store_format"),
            counts=Counts.from_json(document["counts"]),
            files=files,
            origin=document.get("origin"),
            policy_version=document.get("policy_version"),
        )


def _inside(name: str) -> str:
    path = PurePosixPath(name)
    if path.is_absolute() or ".." in path.parts or name in ("", MANIFEST_NAME):
        raise ValueError(f"file name {name!r} does not stay inside the checkpoint")
    return name


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        while block := file.read(_READ_BYTES):
            digest.update(block)
    return digest.hexdigest()


def _file_names(directory: Path) -> list[str]:
    names = []
    for folder, _, files in os.walk(directory):
        relative = Path(folder).relative_to(directory)
        names.extend((relative / file).as_posix() for file in files)
    return sorted(name for name in names if name != MANIFEST_NAME)


def scan(directory: Path) -> tuple[FileEntry, ...]:
    """Every file under ``directory`` except the publication manifest, by name."""
    return tuple(
        FileEntry(
            name=name,
            length=(directory / name).stat().st_size,
            sha256=_sha256(directory / name),
        )
        for name in _file_names(directory)
    )


def store_format(directory: Path) -> int | None:
    """``format_version`` of the relate store in ``directory``, if it states one."""
    try:
        document = json.loads((directory / _RELATE_MANIFEST).read_text())
    except (OSError, ValueError):
        return None
    version = document.get("format_version") if isinstance(document, dict) else None
    return version if isinstance(version, int) else None


def write(directory: Path, document: Manifest) -> str:
    """Write ``document`` into ``directory``; returns the sha256 of the file.

    The store in ``directory`` must be closed, and ``document.files`` a scan
    made after the close.
    """
    encoded = json.dumps(document.to_json(), indent=1, sort_keys=True).encode()
    (directory / MANIFEST_NAME).write_bytes(encoded)
    return hashlib.sha256(encoded).hexdigest()


def read(directory: Path) -> tuple[Manifest, str]:
    """The manifest in ``directory`` and the sha256 of its file.

    Raises :class:`CheckpointMissingError` when the directory is absent or
    holds no file, :class:`CheckpointIncompleteError` when it holds files and
    no manifest, and :class:`CheckpointCorruptError` when the manifest cannot
    be parsed.
    """
    try:
        encoded = (directory / MANIFEST_NAME).read_bytes()
    except FileNotFoundError:
        if not directory.is_dir() or not _file_names(directory):
            raise CheckpointMissingError(f"{directory} holds no checkpoint") from None
        raise CheckpointIncompleteError(f"{directory} has no {MANIFEST_NAME}") from None
    try:
        document = Manifest.from_json(json.loads(encoded))
    except (ValueError, KeyError, TypeError, AttributeError) as exc:
        raise CheckpointCorruptError(
            f"{directory / MANIFEST_NAME} is not a publication manifest: {exc}"
        ) from exc
    return document, hashlib.sha256(encoded).hexdigest()


def verify(directory: Path, digest: str | None = None) -> Manifest:
    """Check ``directory`` against its manifest, and the manifest against
    ``digest``, the one the history row records.

    The file set has to be exactly the manifest's, with every length and
    sha256. Raises as :func:`read` does, and beyond that
    :class:`CheckpointIncompleteError` when a listed file is absent or shorter
    than recorded, which is what a copy cut short or a directory being deleted
    looks like, and :class:`CheckpointCorruptError` for every other
    difference: another manifest than the accepted one, a file the manifest
    does not list, a longer file, or the right length with other content.
    """
    document, found = read(directory)
    if digest is not None and found != digest:
        raise CheckpointCorruptError(
            f"{directory / MANIFEST_NAME} has sha256 {found}, the history has {digest}"
        )
    present = set(_file_names(directory))
    listed = {entry.name for entry in document.files}
    if absent := sorted(listed - present):
        raise CheckpointIncompleteError(f"{directory} lacks {', '.join(absent)}")
    if extra := sorted(present - listed):
        raise CheckpointCorruptError(
            f"{directory} holds {', '.join(extra)}, which its manifest does not list"
        )
    sizes = {
        entry.name: (directory / entry.name).stat().st_size for entry in document.files
    }
    for entry in document.files:
        if sizes[entry.name] < entry.length:
            raise CheckpointIncompleteError(
                f"{directory / entry.name} has {sizes[entry.name]} of "
                f"{entry.length} bytes"
            )
    for entry in document.files:
        if sizes[entry.name] > entry.length:
            raise CheckpointCorruptError(
                f"{directory / entry.name} has {sizes[entry.name]} bytes, "
                f"the manifest {entry.length}"
            )
        if _sha256(directory / entry.name) != entry.sha256:
            raise CheckpointCorruptError(
                f"{directory / entry.name} does not have the manifest's sha256"
            )
    return document


def check_known(document: Manifest, model: int) -> None:
    """Refuse a checkpoint that this process does not know how to read.

    ``model`` is the graph model the caller reads and writes. Raises
    :class:`UnknownCheckpointError` when the checkpoint was written for another
    graph model, by a newer relate than the one installed, or in a store
    format outside :data:`KNOWN_STORE_FORMATS`. A checkpoint of an older relate
    in a known format passes: an upgrade has to open it.
    """
    name = f"checkpoint {document.checkpoint_id} (generation {document.generation})"
    if document.model != model:
        raise UnknownCheckpointError(
            f"{name} has graph model {document.model}, this build reads and "
            f"writes {model}"
        )
    try:
        newer = Version(document.relate_version) > Version(relate.__version__)
    except InvalidVersion as exc:
        raise UnknownCheckpointError(
            f"{name} was written by relate {document.relate_version!r}, which "
            f"cannot be compared with the installed {relate.__version__}"
        ) from exc
    if newer:
        raise UnknownCheckpointError(
            f"{name} was written by relate {document.relate_version}, newer "
            f"than the installed {relate.__version__}"
        )
    if document.store_format not in KNOWN_STORE_FORMATS:
        raise UnknownCheckpointError(
            f"{name} is in store format {document.store_format}, and relate "
            f"{relate.__version__} is known to open "
            f"{', '.join(map(str, sorted(KNOWN_STORE_FORMATS)))}"
        )


def count_open(db: relate.Connection) -> Counts:
    """What the store behind ``db`` holds. Runs on the connection's own thread."""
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
    node_count = next(iter(db.execute("MATCH (n) RETURN count(n) AS n")))["n"]
    relationship_count = next(
        iter(db.execute("MATCH ()-[r]->() RETURN count(r) AS n"))
    )["n"]
    return Counts(nodes, relationships, node_count, relationship_count)


def count(directory: Path) -> Counts:
    """What the closed store in ``directory`` holds, read through a read-only
    open, which changes no file. Raises ``relate.Error`` when it does not open."""
    db = relate.connect(str(directory), read_only=True)
    try:
        return count_open(db)
    finally:
        db.close()
