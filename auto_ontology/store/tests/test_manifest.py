# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The verifier tells a missing checkpoint from an incomplete and a corrupt one."""

from __future__ import annotations

import dataclasses
import json
import shutil
from datetime import UTC, datetime
from pathlib import Path

import pytest
import relate

from auto_ontology.store import manifest
from auto_ontology.store.errors import (
    CheckpointCorruptError,
    CheckpointIncompleteError,
    CheckpointMissingError,
    UnknownCheckpointError,
)
from auto_ontology.store.tests import support


@pytest.fixture
def checkpoint(tmp_path: Path) -> tuple[Path, str]:
    """A closed store of three tables with its manifest, and the manifest's digest."""
    directory = tmp_path / "checkpoint"
    db = relate.connect(str(directory))
    support.schema(db)
    for name in ("orders", "customers", "items"):
        db.execute("CREATE (:Table {id: $name, name: $name})", {"name": name})
    db.execute(
        "MATCH (a:Table {id: 'orders'}), (b:Table {id: 'items'}) CREATE (a)-[:JOIN]->(b)"
    )
    db.close()
    document = manifest.Manifest(
        system=support.SYSTEM,
        store="graph",
        checkpoint_id="c1",
        generation=3,
        epoch=0,
        parent_id="c0",
        operation_id="op",
        published_at=datetime(2026, 11, 29, 12, 0, tzinfo=UTC),
        publisher="test",
        model=support.MODEL,
        relate_version=relate.__version__,
        store_format=manifest.store_format(directory),
        counts=manifest.count(directory),
        files=manifest.scan(directory),
    )
    return directory, manifest.write(directory, document)


def _shard(directory: Path) -> Path:
    [shard] = (directory / "nodes").iterdir()
    return shard


def test_a_written_manifest_reads_back_and_verifies(
    checkpoint: tuple[Path, str],
) -> None:
    directory, digest = checkpoint
    document = manifest.verify(directory, digest)

    assert manifest.read(directory) == (document, digest)
    assert document.counts.to_json() == {
        "nodes": {"Table": 3},
        "relationships": {"JOIN": 1},
        "node_count": 3,
        "relationship_count": 1,
    }
    names = [entry.name for entry in document.files]
    assert names == sorted(names)
    assert {".cypherlite.lock", "manifest.json", "wal/.cypherlite.writer"} < set(names)
    # Counting opened the store read-only, which changed nothing in it.
    assert manifest.scan(directory) == document.files


def test_no_directory_and_an_empty_one_are_missing(tmp_path: Path) -> None:
    with pytest.raises(CheckpointMissingError):
        manifest.verify(tmp_path / "nowhere")
    (tmp_path / "empty" / "wal").mkdir(parents=True)
    with pytest.raises(CheckpointMissingError):
        manifest.verify(tmp_path / "empty")


def test_files_without_a_manifest_are_incomplete(checkpoint: tuple[Path, str]) -> None:
    directory, digest = checkpoint
    (directory / manifest.MANIFEST_NAME).unlink()
    with pytest.raises(CheckpointIncompleteError, match=manifest.MANIFEST_NAME):
        manifest.verify(directory, digest)


def test_an_absent_file_is_incomplete(checkpoint: tuple[Path, str]) -> None:
    directory, digest = checkpoint
    shutil.rmtree(directory / "wal")
    with pytest.raises(CheckpointIncompleteError, match="wal/"):
        manifest.verify(directory, digest)


def test_a_short_file_is_incomplete(checkpoint: tuple[Path, str]) -> None:
    directory, digest = checkpoint
    shard = _shard(directory)
    shard.write_bytes(shard.read_bytes()[:-10])
    with pytest.raises(CheckpointIncompleteError, match="bytes"):
        manifest.verify(directory, digest)


def test_other_content_at_the_same_length_is_corrupt(
    checkpoint: tuple[Path, str],
) -> None:
    directory, digest = checkpoint
    shard = _shard(directory)
    content = bytearray(shard.read_bytes())
    content[100] ^= 0x01
    shard.write_bytes(content)
    with pytest.raises(CheckpointCorruptError, match="sha256"):
        manifest.verify(directory, digest)


def test_a_longer_file_and_an_unlisted_file_are_corrupt(
    checkpoint: tuple[Path, str],
) -> None:
    directory, digest = checkpoint
    shard = _shard(directory)
    original = shard.read_bytes()
    shard.write_bytes(original + b"x")
    with pytest.raises(CheckpointCorruptError, match="bytes"):
        manifest.verify(directory, digest)

    shard.write_bytes(original)
    (directory / "wal" / "00000099.log").write_bytes(b"late")
    with pytest.raises(CheckpointCorruptError, match="00000099.log"):
        manifest.verify(directory, digest)


def test_another_manifest_than_the_accepted_one_is_corrupt(
    checkpoint: tuple[Path, str],
) -> None:
    directory, digest = checkpoint
    path = directory / manifest.MANIFEST_NAME
    document = json.loads(path.read_text())
    document["generation"] = 4
    path.write_text(json.dumps(document))

    # Consistent in itself, so it passes when no history row is there to ask.
    assert manifest.verify(directory).generation == 4
    with pytest.raises(CheckpointCorruptError, match="history"):
        manifest.verify(directory, digest)


@pytest.mark.parametrize("name", ["../outside", "/etc/passwd", "a/../../b", ""])
def test_a_manifest_cannot_name_a_file_outside_its_directory(
    checkpoint: tuple[Path, str], name: str
) -> None:
    directory, _ = checkpoint
    path = directory / manifest.MANIFEST_NAME
    document = json.loads(path.read_text())
    document["files"].append({"name": name, "length": 1, "sha256": "0" * 64})
    path.write_text(json.dumps(document))
    with pytest.raises(CheckpointCorruptError, match="inside"):
        manifest.verify(directory)


def test_a_file_that_is_not_a_manifest_is_corrupt(checkpoint: tuple[Path, str]) -> None:
    directory, _ = checkpoint
    (directory / manifest.MANIFEST_NAME).write_text("[1, 2")
    with pytest.raises(CheckpointCorruptError):
        manifest.verify(directory)
    (directory / manifest.MANIFEST_NAME).write_text('{"manifest_version": 99}')
    with pytest.raises(CheckpointCorruptError, match="manifest_version"):
        manifest.verify(directory)


def test_a_checkpoint_of_this_build_is_known(checkpoint: tuple[Path, str]) -> None:
    directory, digest = checkpoint
    document = manifest.verify(directory, digest)

    # What the installed relate really writes: a bump that changes it has to
    # come with an open test and a new entry.
    assert document.store_format in manifest.KNOWN_STORE_FORMATS
    manifest.check_known(document, support.MODEL)
    manifest.check_known(
        dataclasses.replace(document, relate_version="1.0.0"), support.MODEL
    )


@pytest.mark.parametrize(
    ("change", "says"),
    [
        ({"model": support.MODEL + 1}, "graph model"),
        ({"model": support.MODEL - 1}, "graph model"),
        ({"relate_version": "999.0.0"}, "newer than the installed"),
        ({"relate_version": "nightly build"}, "cannot be compared"),
        ({"store_format": 999}, "store format 999"),
        ({"store_format": None}, "store format None"),
    ],
)
def test_a_checkpoint_this_build_does_not_know_is_refused(
    checkpoint: tuple[Path, str], change: dict[str, object], says: str
) -> None:
    directory, digest = checkpoint
    document = dataclasses.replace(manifest.verify(directory, digest), **change)

    with pytest.raises(UnknownCheckpointError, match=says):
        manifest.check_known(document, support.MODEL)
