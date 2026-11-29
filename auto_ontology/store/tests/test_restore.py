# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Restore: an old checkpoint published again, as a new generation and epoch."""

from __future__ import annotations

import json
import shutil
from datetime import timedelta
from pathlib import Path

import pytest

from auto_ontology.dal import schema as s
from auto_ontology.dal.session import store
from auto_ontology.store import garbage, history, manifest
from auto_ontology.store.checkout import checkout
from auto_ontology.store.errors import (
    CheckpointCorruptError,
    CheckpointMissingError,
    ForeignCheckpointError,
    LeaseHeldError,
)
from auto_ontology.store.files import CHECKPOINT_PREFIX, LocalFileStore
from auto_ontology.store.history import Head
from auto_ontology.store.lineage import Lineage
from auto_ontology.store.restore import restore
from auto_ontology.store.tests import support
from auto_ontology.store.writer import writer

pytestmark = pytest.mark.database


def _root(lineage: Lineage) -> Path:
    return lineage.files.root


def _publish(lineage: Lineage, base: Path, table: str) -> Head:
    with writer(lineage, base, wait_seconds=30, **support.QUICK) as context:
        support.add_table(context, table)
        return context.publish()


def _directory(lineage: Lineage, head: Head) -> Path:
    return _root(lineage) / f"{CHECKPOINT_PREFIX}{head.id}"


def test_restoring_a_history_id_publishes_it_as_a_new_generation_and_epoch(
    started: Lineage, tmp_path: Path
) -> None:
    good = _publish(started, tmp_path / "w", "good")
    bad = _publish(started, tmp_path / "w", "bad-import")

    restored = restore(
        started, good.id, tmp_path / "restore", operation_id="undo", **support.QUICK
    )

    assert history.head("graph") == restored
    assert restored.id not in (good.id, bad.id)
    assert restored.position == (good.epoch + 1, bad.generation + 1)
    row = history.row(restored.id)
    assert row["parent_id"] == bad.id
    assert row["operation_id"] == "undo"
    assert row["origin"] == f"checkpoint {good.id}, generation {good.generation}"
    document = manifest.verify(_directory(started, restored), restored.manifest_digest)
    assert (document.epoch, document.generation) == restored.position
    assert document.origin == row["origin"]
    assert support.tables(checkout(started, tmp_path / "copy").path) == ["good"]
    # The input and the generation it replaced are untouched.
    assert history.state(good.id) == history.state(bad.id) == history.ACCEPTED
    manifest.verify(_directory(started, good), good.manifest_digest)
    assert list((tmp_path / "restore" / "restore").iterdir()) == []

    after = _publish(started, tmp_path / "w", "later")
    assert after.position == (restored.epoch, restored.generation + 1)


def test_a_retired_generation_restores_while_its_directory_is_there(
    started: Lineage, tmp_path: Path
) -> None:
    old = _publish(started, tmp_path / "w", "old")
    only_the_head = garbage.Retention(generations=1, younger_than=timedelta(0), daily=0)
    with writer(started, tmp_path / "w", **support.QUICK) as context:
        support.add_table(context, "new")
        context.publish()
        garbage.mark(started, context.lease, only_the_head)
    assert history.state(old.id) == history.RETIRED

    restored = restore(started, old.id, tmp_path / "restore", **support.QUICK)
    assert support.tables(checkout(started, tmp_path / "copy").path) == ["old"]

    garbage.sweep(started)
    assert not _directory(started, old).exists()
    with pytest.raises(CheckpointMissingError):
        restore(started, old.id, tmp_path / "restore", **support.QUICK)
    assert history.head("graph") == restored


def test_restoring_a_directory_the_history_does_not_know(
    started: Lineage, tmp_path: Path
) -> None:
    kept = _publish(started, tmp_path / "w", "kept")
    backup = tmp_path / "backup" / "some-name"
    shutil.copytree(_directory(started, kept), backup)
    # RonDB went back to before the generation was accepted; HopsFS did not.
    store().query_write(
        s.ontology_checkpoint.delete().where(s.ontology_checkpoint.c.id == kept.id)
    )
    before = history.head("graph")
    assert before.generation == 1

    restored = restore(started, backup, tmp_path / "restore", **support.QUICK)

    assert restored.position == (before.epoch + 1, before.generation + 1)
    assert history.row(restored.id)["origin"] == (
        f"directory {backup} (checkpoint {kept.id}), generation {kept.generation}"
    )
    assert support.tables(checkout(started, tmp_path / "copy").path) == ["kept"]
    # The orphan in the store root is reported and left alone.
    assert garbage.sweep(started) == garbage.Swept((), (kept.id,))


def test_restoring_into_a_fresh_system_re_establishes_a_head(
    started: Lineage, tmp_path: Path
) -> None:
    backup = tmp_path / "backup"
    [checkpoint] = _root(started).iterdir()
    shutil.copytree(checkpoint, backup)
    # The tables were created again: only generation 0 is left of the history.
    store().query_write(s.ontology_checkpoint.delete())
    assert history.ensure_generation_zero("graph")

    restored = restore(started, backup, tmp_path / "restore", **support.QUICK)

    assert restored.position == (1, 1)
    assert support.tables(checkout(started, tmp_path / "copy").path) == []


@pytest.mark.parametrize(
    ("field", "value"), [("system", "hr-ontology"), ("store", "vectors")]
)
def test_a_checkpoint_of_another_system_or_store_is_refused(
    started: Lineage, tmp_path: Path, field: str, value: str
) -> None:
    head = _publish(started, tmp_path / "w", "ours")
    # Whole and consistent with its own manifest, which says whose it is.
    foreign = tmp_path / "foreign"
    shutil.copytree(_directory(started, head), foreign)
    document = json.loads((foreign / manifest.MANIFEST_NAME).read_text())
    document[field] = value
    (foreign / manifest.MANIFEST_NAME).write_text(json.dumps(document))
    assert manifest.verify(foreign).checkpoint_id == head.id
    rows = history.rows("graph")
    directories = sorted(_root(started).iterdir())

    with pytest.raises(ForeignCheckpointError, match=value):
        restore(started, foreign, tmp_path / "restore", **support.QUICK)

    assert history.head("graph") == head
    assert history.rows("graph") == rows
    assert sorted(_root(started).iterdir()) == directories


def test_a_directory_that_does_not_verify_is_refused(
    started: Lineage, tmp_path: Path
) -> None:
    head = _publish(started, tmp_path / "w", "orders")
    damaged = tmp_path / "damaged"
    shutil.copytree(_directory(started, head), damaged)
    [shard] = (damaged / "nodes").iterdir()
    shard.write_bytes(shard.read_bytes()[::-1])

    with pytest.raises(CheckpointCorruptError):
        restore(started, damaged, tmp_path / "restore", **support.QUICK)
    with pytest.raises(CheckpointMissingError):
        restore(started, tmp_path / "nowhere", tmp_path / "restore", **support.QUICK)
    with pytest.raises(CheckpointMissingError, match="never an accepted generation"):
        restore(
            started,
            history.generation_zero_id("graph"),
            tmp_path / "restore",
            **support.QUICK,
        )

    assert history.head("graph") == head
    assert len(history.rows("graph")) == 3


def test_a_restore_needs_the_lease_and_registers_before_anything_is_collected(
    started: Lineage, tmp_path: Path
) -> None:
    good = _publish(started, tmp_path / "w", "good")
    seen: list[tuple[str, str]] = []

    def at_upload(checkpoint_id: str) -> None:
        # The new generation is registered, and the input is still in the root.
        seen.append((history.state(checkpoint_id), history.state(good.id)))
        assert _directory(started, good).is_dir()

    files = support.Hooked(LocalFileStore(_root(started)), "upload", before=at_upload)
    with writer(started, tmp_path / "w", **support.QUICK):
        with pytest.raises(LeaseHeldError):
            restore(started, good.id, tmp_path / "restore", **support.QUICK)

    restore(
        support.lineage_at(_root(started), files),
        good.id,
        tmp_path / "restore",
        **support.QUICK,
    )
    assert seen == [(history.UPLOADING, history.ACCEPTED)]


def test_an_interrupted_restore_leaves_the_head_and_can_be_repeated(
    started: Lineage, tmp_path: Path
) -> None:
    good = _publish(started, tmp_path / "w", "good")
    bad = _publish(started, tmp_path / "w", "bad")

    def interrupt(checkpoint_id: str) -> None:
        raise KeyboardInterrupt

    files = support.Hooked(LocalFileStore(_root(started)), "upload", after=interrupt)
    with pytest.raises(KeyboardInterrupt):
        restore(
            support.lineage_at(_root(started), files),
            good.id,
            tmp_path / "restore",
            **support.QUICK,
        )

    assert history.head("graph") == bad
    [interrupted] = files.calls
    assert history.state(interrupted) == history.ABANDONED
    assert not (_root(started) / f"{CHECKPOINT_PREFIX}{interrupted}").exists()

    restored = restore(started, good.id, tmp_path / "restore", **support.QUICK)
    assert restored.position == (1, bad.generation + 1)
