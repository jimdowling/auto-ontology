# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Accepted generations on a reader's disk: once per id, and never backwards."""

from __future__ import annotations

import dataclasses
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from auto_ontology.store import history, manifest
from auto_ontology.store.checkout import checkout
from auto_ontology.store.errors import (
    CheckpointCorruptError,
    NotInitialisedError,
    UnknownCheckpointError,
)
from auto_ontology.store.files import CHECKPOINT_PREFIX, LocalFileStore
from auto_ontology.store.history import Head
from auto_ontology.store.installer import STALE_STAGING_SECONDS, Installer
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


def _accepted(base: Path) -> list[str]:
    return sorted(entry.name for entry in (base / "accepted").iterdir())


def test_the_head_is_installed_verified_under_its_id(
    started: Lineage, tmp_path: Path
) -> None:
    head = _publish(started, tmp_path / "w", "orders")
    installer = Installer(started, tmp_path / "app")
    assert installer.current() is None

    installed = installer.install()

    assert installed.path == tmp_path / "app" / "accepted" / head.id
    assert installed.position == head.position
    assert installer.current() == installed
    manifest.verify(installed.path, head.manifest_digest)
    assert support.tables(installed.path) == ["orders"]
    assert list((tmp_path / "app" / "staging").iterdir()) == []


def test_generation_zero_is_not_installed(lineage: Lineage, tmp_path: Path) -> None:
    with pytest.raises(NotInitialisedError):
        Installer(lineage, tmp_path / "app").install()


def test_the_same_id_asked_for_twice_at_once_is_copied_once(
    started: Lineage, tmp_path: Path
) -> None:
    head = _publish(started, tmp_path / "w", "orders")
    copying = threading.Event()
    resume = threading.Event()

    def stall(checkpoint_id: str) -> None:
        copying.set()
        assert resume.wait(60)

    files = support.Hooked(LocalFileStore(_root(started)), "fetch", after=stall)
    installer = Installer(support.lineage_at(_root(started), files), tmp_path / "app")
    with ThreadPoolExecutor(2) as pool:
        # One caller is the publisher, the other the head check.
        first = pool.submit(installer.install, head)
        assert copying.wait(60)
        second = pool.submit(installer.install)
        assert not second.done()
        resume.set()
        assert first.result(60) == second.result(60)

    assert files.calls == [head.id]
    assert _accepted(tmp_path / "app") == [head.id]
    assert list((tmp_path / "app" / "staging").iterdir()) == []


def test_an_older_generation_is_not_installed_after_a_newer_one(
    started: Lineage, tmp_path: Path
) -> None:
    older = _publish(started, tmp_path / "w", "first")
    newer = _publish(started, tmp_path / "w", "second")
    installer = Installer(started, tmp_path / "app")

    assert installer.install(newer).checkpoint_id == newer.id
    served = installer.install(older)

    assert served.checkpoint_id == newer.id
    assert _accepted(tmp_path / "app") == [newer.id]
    assert installer.current().position == newer.position


def test_a_restored_epoch_is_installed_over_a_higher_generation_number(
    started: Lineage, tmp_path: Path
) -> None:
    first = _publish(started, tmp_path / "w", "first")
    second = _publish(started, tmp_path / "w", "second")
    installer = Installer(started, tmp_path / "app")
    installer.install(second)

    restored = restore(started, first.id, tmp_path / "restore", **support.QUICK)
    assert restored.position == (1, second.generation + 1)
    assert installer.install().checkpoint_id == restored.id

    # Compared as (epoch, generation), not by generation alone.
    stale = Head("stale", restored.generation + 5, 0, "0" * 64)
    assert installer.install(stale).checkpoint_id == restored.id
    assert support.tables(installer.current().path) == ["first"]


def test_a_copy_that_does_not_verify_installs_nothing(
    started: Lineage, tmp_path: Path
) -> None:
    first = _publish(started, tmp_path / "w", "first")
    installer = Installer(started, tmp_path / "app")
    installer.install(first)
    second = _publish(started, tmp_path / "w", "second")
    [shard] = (_root(started) / f"{CHECKPOINT_PREFIX}{second.id}" / "nodes").iterdir()
    shard.write_bytes(shard.read_bytes()[::-1])

    with pytest.raises(CheckpointCorruptError):
        installer.install(second)

    assert installer.current().checkpoint_id == first.id
    assert _accepted(tmp_path / "app") == [first.id]
    assert list((tmp_path / "app" / "staging").iterdir()) == []


def test_old_directories_go_only_when_nothing_refers_to_them(
    started: Lineage, tmp_path: Path
) -> None:
    installer = Installer(started, tmp_path / "app")
    heads = []
    for table in ("first", "second", "third"):
        heads.append(_publish(started, tmp_path / "w", table))
        installer.install(heads[-1])
    first, second, third = (head.id for head in heads)
    assert _accepted(tmp_path / "app") == sorted([first, second, third])

    # A chat that started on the second generation still has it open.
    assert installer.prune(referenced=[second]) == [first]
    assert _accepted(tmp_path / "app") == sorted([second, third])

    assert installer.prune(referenced=[]) == [second]
    assert installer.prune(referenced=[]) == []
    assert _accepted(tmp_path / "app") == [third]


def test_a_new_process_finds_what_is_installed_and_clears_stale_staging(
    started: Lineage, tmp_path: Path
) -> None:
    head = _publish(started, tmp_path / "w", "orders")
    Installer(started, tmp_path / "app").install(head)
    staging = tmp_path / "app" / "staging"
    left_by_a_killed_process = staging / "half-a-copy"
    left_by_a_killed_process.mkdir()
    long_ago = time.time() - 2 * STALE_STAGING_SECONDS
    os.utime(left_by_a_killed_process, (long_ago, long_ago))
    being_staged_now = staging / "another-installer"
    being_staged_now.mkdir()
    counting = support.Hooked(LocalFileStore(_root(started)), "fetch")

    restarted = Installer(
        support.lineage_at(_root(started), counting), tmp_path / "app"
    )

    assert not left_by_a_killed_process.exists()
    assert being_staged_now.is_dir()
    assert restarted.current().checkpoint_id == head.id
    assert restarted.install().checkpoint_id == head.id
    assert counting.calls == []
    assert history.head("graph") == head


def test_a_generation_of_another_graph_model_is_not_installed(
    started: Lineage, tmp_path: Path
) -> None:
    _publish(started, tmp_path / "w", "orders")
    older_build = dataclasses.replace(started, model=started.model - 1)
    installer = Installer(older_build, tmp_path / "app")

    with pytest.raises(UnknownCheckpointError):
        installer.install()

    assert installer.current() is None
    assert _accepted(tmp_path / "app") == []
    assert list((tmp_path / "app" / "staging").iterdir()) == []


def _candidate(lineage: Lineage, target: Path) -> Head:
    """What a publisher holds right after its acceptance: the closed store of
    the head with its publication manifest, on local disk."""
    return checkout(lineage, target).head


def test_the_publisher_installs_its_candidate_by_rename_without_a_download(
    started: Lineage, tmp_path: Path
) -> None:
    _publish(started, tmp_path / "w", "orders")
    head = _candidate(started, tmp_path / "candidate")
    counting = support.Hooked(LocalFileStore(_root(started)), "fetch")
    installer = Installer(
        support.lineage_at(_root(started), counting), tmp_path / "app"
    )

    installed = installer.install_local(head, tmp_path / "candidate")

    assert installed.path == tmp_path / "app" / "accepted" / head.id
    assert installed.position == head.position
    assert not (tmp_path / "candidate").exists()
    assert counting.calls == []
    manifest.verify(installed.path, head.manifest_digest)
    assert support.tables(installed.path) == ["orders"]
    # The head check finds it installed, and downloads nothing either.
    assert installer.install() == installed
    assert counting.calls == []


def test_a_candidate_that_is_not_what_was_accepted_is_not_installed(
    started: Lineage, tmp_path: Path
) -> None:
    first = _publish(started, tmp_path / "w", "first")
    installer = Installer(started, tmp_path / "app")
    installer.install(first)
    _publish(started, tmp_path / "w", "second")
    candidate = tmp_path / "candidate"
    head = _candidate(started, candidate)

    another_digest = dataclasses.replace(head, manifest_digest="0" * 64)
    with pytest.raises(CheckpointCorruptError):
        installer.install_local(another_digest, candidate)
    [shard] = (candidate / "nodes").iterdir()
    shard.write_bytes(shard.read_bytes()[::-1])
    with pytest.raises(CheckpointCorruptError):
        installer.install_local(head, candidate)
    older_build = Installer(
        dataclasses.replace(started, model=started.model - 1), tmp_path / "app"
    )
    shard.write_bytes(shard.read_bytes()[::-1])
    with pytest.raises(UnknownCheckpointError):
        older_build.install_local(head, candidate)

    assert candidate.is_dir()
    assert installer.current().checkpoint_id == first.id
    assert _accepted(tmp_path / "app") == [first.id]


def test_a_candidate_older_than_what_is_installed_is_left_where_it_is(
    started: Lineage, tmp_path: Path
) -> None:
    _publish(started, tmp_path / "w", "first")
    older = _candidate(started, tmp_path / "candidate")
    newer = _publish(started, tmp_path / "w", "second")
    installer = Installer(started, tmp_path / "app")
    installer.install(newer)

    served = installer.install_local(older, tmp_path / "candidate")

    assert served.checkpoint_id == newer.id
    assert (tmp_path / "candidate").is_dir()
    assert _accepted(tmp_path / "app") == [newer.id]
