# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Readers copying while writers publish and retention deletes."""

from __future__ import annotations

import dataclasses
import shutil
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from pathlib import Path

import pytest

from auto_ontology.store import garbage, history
from auto_ontology.store.checkout import checkout
from auto_ontology.store.errors import (
    CheckpointCorruptError,
    CheckpointMissingError,
    HeadCorruptError,
    NotInitialisedError,
    RetiredWhileCopyingError,
    UnknownCheckpointError,
)
from auto_ontology.store.files import CHECKPOINT_PREFIX, LocalFileStore
from auto_ontology.store.history import Head
from auto_ontology.store.lineage import Lineage
from auto_ontology.store.tests import support
from auto_ontology.store.writer import writer

pytestmark = pytest.mark.database

#: Keeps the head alone, so one publish is enough to retire a generation.
ONLY_THE_HEAD = garbage.Retention(generations=1, younger_than=timedelta(0), daily=0)


def _root(lineage: Lineage) -> Path:
    return lineage.files.root


def _publish(lineage: Lineage, base: Path, table: str, collect: bool = False) -> Head:
    with writer(lineage, base, wait_seconds=30, **support.QUICK) as context:
        support.add_table(context, table)
        head = context.publish()
        if collect:
            garbage.collect(lineage, context.lease, ONLY_THE_HEAD)
        return head


def test_generation_zero_cannot_be_checked_out(
    lineage: Lineage, tmp_path: Path
) -> None:
    with pytest.raises(NotInitialisedError):
        checkout(lineage, tmp_path / "copy")
    assert not (tmp_path / "copy").exists()


def test_a_reader_whose_generation_is_retired_underneath_resolves_again(
    started: Lineage, tmp_path: Path
) -> None:
    first = _publish(started, tmp_path / "w0", "first")
    retired_under = []

    def retire_what_is_being_copied(checkpoint_id: str) -> None:
        if not retired_under:
            retired_under.append(checkpoint_id)
            _publish(started, tmp_path / "w1", "second", collect=True)

    reading = support.Hooked(
        LocalFileStore(_root(started)), "fetch", before=retire_what_is_being_copied
    )
    copy = checkout(support.lineage_at(_root(started), reading), tmp_path / "copy")

    assert retired_under == [first.id]
    assert history.state(first.id) == history.RETIRED
    assert not (_root(started) / f"{CHECKPOINT_PREFIX}{first.id}").exists()
    assert reading.calls == [first.id, copy.head.id]
    assert copy.head == history.head("graph")
    assert support.tables(copy.path) == ["first", "second"]


def test_a_copy_cut_short_by_retention_is_never_returned(
    started: Lineage, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = _publish(started, tmp_path / "w0", "first")
    copyfile = shutil.copyfile
    copied = []

    def retire_after_three_files(source: str, target: str) -> None:
        copyfile(source, target)
        copied.append(source)
        if len(copied) == 3:
            monkeypatch.setattr(shutil, "copyfile", copyfile)
            _publish(started, tmp_path / "w1", "second", collect=True)

    monkeypatch.setattr(shutil, "copyfile", retire_after_three_files)
    copy = checkout(started, tmp_path / "copy")

    assert history.state(first.id) == history.RETIRED
    assert copy.head.generation == first.generation + 1
    assert support.tables(copy.path) == ["first", "second"]


def test_a_reader_at_its_deadline_says_retired_while_copying(
    started: Lineage, tmp_path: Path
) -> None:
    first = _publish(started, tmp_path / "w0", "first")
    reading = support.Hooked(
        LocalFileStore(_root(started)),
        "fetch",
        before=lambda _: _publish(started, tmp_path / "w1", "next", collect=True),
    )
    with pytest.raises(
        RetiredWhileCopyingError, match="retired while copying"
    ) as error:
        checkout(
            support.lineage_at(_root(started), reading),
            tmp_path / "copy",
            deadline_seconds=0,
        )

    assert first.id in str(error.value)
    assert isinstance(error.value.__cause__, CheckpointMissingError)
    assert not (tmp_path / "copy").exists()


def test_a_head_that_does_not_verify_is_reported_as_corrupt(
    started: Lineage, tmp_path: Path
) -> None:
    head = _publish(started, tmp_path / "w0", "first")
    [shard] = (_root(started) / f"{CHECKPOINT_PREFIX}{head.id}" / "nodes").iterdir()
    content = bytearray(shard.read_bytes())
    content[-1] ^= 0xFF
    shard.write_bytes(content)

    with pytest.raises(HeadCorruptError, match="is corrupt") as error:
        checkout(started, tmp_path / "copy", deadline_seconds=0.3, retry_seconds=0.1)

    assert isinstance(error.value.__cause__, CheckpointCorruptError)
    assert history.state(head.id) == history.ACCEPTED
    assert not (tmp_path / "copy").exists()


def test_a_manifest_swapped_for_another_is_refused(
    started: Lineage, tmp_path: Path
) -> None:
    first = _publish(started, tmp_path / "w0", "first")
    second = _publish(started, tmp_path / "w1", "second")
    # The older generation's files under the head's name: consistent with
    # their own manifest, and not what the history accepted.
    head_directory = _root(started) / f"{CHECKPOINT_PREFIX}{second.id}"
    shutil.rmtree(head_directory)
    shutil.copytree(_root(started) / f"{CHECKPOINT_PREFIX}{first.id}", head_directory)

    with pytest.raises(HeadCorruptError, match="history"):
        checkout(started, tmp_path / "copy", deadline_seconds=0)


def test_two_publishes_while_a_reader_is_copying(
    started: Lineage, tmp_path: Path
) -> None:
    first = _publish(started, tmp_path / "w0", "first")
    copying = threading.Event()
    resume = threading.Event()

    def stall(checkpoint_id: str) -> None:
        copying.set()
        assert resume.wait(60)

    reading = support.Hooked(LocalFileStore(_root(started)), "fetch", after=stall)
    with ThreadPoolExecutor(1) as pool:
        reader = pool.submit(
            checkout, support.lineage_at(_root(started), reading), tmp_path / "copy"
        )
        assert copying.wait(60)
        _publish(started, tmp_path / "w1", "second")
        with writer(started, tmp_path / "w2", **support.QUICK) as context:
            support.add_table(context, "third")
            third = context.publish()
            # Default retention: the reader's generation is one of the last five.
            marked, swept = garbage.collect(started, context.lease)
        resume.set()
        copy = reader.result(60)

    assert (marked.retired, swept.deleted) == ((), ())
    # The reader has the accepted generation it resolved, whole.
    assert copy.head == first
    assert support.tables(copy.path) == ["first"]
    assert history.head("graph") == third
    latest = checkout(started, tmp_path / "latest")
    assert latest.head == third
    assert support.tables(latest.path) == ["first", "second", "third"]


def test_a_head_of_another_graph_model_is_refused_at_once(
    started: Lineage, tmp_path: Path
) -> None:
    head = _publish(started, tmp_path / "w0", "first")
    reading = support.Hooked(LocalFileStore(_root(started)), "fetch")
    newer_build = dataclasses.replace(started, files=reading, model=started.model + 1)

    with pytest.raises(UnknownCheckpointError, match="graph model"):
        checkout(newer_build, tmp_path / "copy")

    # Verified, refused, and not tried again: waiting does not change a model.
    assert reading.calls == [head.id]
    assert not (tmp_path / "copy").exists()
    assert support.tables(checkout(started, tmp_path / "copy").path) == ["first"]
