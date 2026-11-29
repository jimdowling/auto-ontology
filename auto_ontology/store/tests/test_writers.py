# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Writers against each other, and writers that die.

Two writers in one test are two threads, each with a database connection of its
own, or two processes. A writer "stalls" by waiting on an event the test holds
while its lease, which nothing renews, runs out. A writer is "killed" with
``kill -9``.
"""

from __future__ import annotations

import json
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from auto_ontology.store import garbage, history, manifest
from auto_ontology.store import lease as leases
from auto_ontology.store.checkout import checkout
from auto_ontology.store.errors import (
    LeaseHeldError,
    LeaseLostError,
    LegacyStoreError,
    NotInitialisedError,
)
from auto_ontology.store.files import CHECKPOINT_PREFIX, LocalFileStore
from auto_ontology.store.lineage import Counts, Lineage
from auto_ontology.store.tests import procs, support
from auto_ontology.store.writer import first_start, writer

pytestmark = pytest.mark.database


def _root(lineage: Lineage) -> Path:
    return lineage.files.root


def _checkpoints(lineage: Lineage) -> list[str]:
    return sorted(entry.name for entry in _root(lineage).iterdir())


def _head_opens(lineage: Lineage, target: Path) -> list[str]:
    """Resolve the head, verify it and open it; returns its tables."""
    copy = checkout(lineage, target, deadline_seconds=0)
    assert copy.manifest.checkpoint_id == history.head("graph").id
    return support.tables(copy.path)


def test_a_job_finds_generation_zero_not_initialised(
    lineage: Lineage, tmp_path: Path
) -> None:
    with pytest.raises(NotInitialisedError):
        with writer(lineage, tmp_path / "base", **support.QUICK):
            pass
    # The refused writer gave the lease back.
    assert first_start(lineage, tmp_path / "base", support.schema).generation == 1


def test_a_system_of_the_earlier_layout_is_not_started_as_an_empty_store(
    lineage: Lineage, tmp_path: Path
) -> None:
    legacy = tmp_path / "system" / "relate.db"
    legacy.mkdir(parents=True)

    with pytest.raises(LegacyStoreError, match="relate.db"):
        first_start(lineage, tmp_path / "base", support.schema, legacy_store=legacy)

    assert history.head("graph").generation == 0
    assert not _root(lineage).exists()
    # The refusal took no lease, and a system without the directory starts.
    legacy.rmdir()
    started = first_start(
        lineage, tmp_path / "base", support.schema, legacy_store=legacy
    )
    assert started.generation == 1
    # Once the store has a generation, what is in the system directory beside
    # it no longer matters.
    legacy.mkdir()
    again = first_start(lineage, tmp_path / "base", support.schema, legacy_store=legacy)
    assert again == started


def test_the_second_writer_cannot_accept_while_the_first_holds_the_lease(
    started: Lineage, tmp_path: Path
) -> None:
    base = history.head("graph")
    # The second writer got as far as registering before the first took over.
    second = leases.acquire(holder="second", **support.QUICK)
    history.register(second, "graph", "second-upload", parent=base)
    second.release()

    with writer(started, tmp_path / "first", holder="first", **support.QUICK) as first:
        support.add_table(first, "orders")

        with pytest.raises(LeaseHeldError) as refused:
            with writer(started, tmp_path / "second", holder="second", **support.QUICK):
                pass
        assert refused.value.holder == "first"

        with pytest.raises(LeaseLostError):
            history.accept(
                second,
                "graph",
                "second-upload",
                expected=base,
                manifest_digest="0" * 64,
                counts=Counts({}, {}, 0, 0),
            )
        assert history.head("graph") == base

        head = first.publish()
    assert history.head("graph") == head
    assert _head_opens(started, tmp_path / "copy") == ["orders"]


def test_a_writer_that_stalled_past_its_lease_cannot_accept(
    started: Lineage, tmp_path: Path
) -> None:
    uploading = threading.Event()
    resume = threading.Event()

    def stall(checkpoint_id: str) -> None:
        uploading.set()
        assert resume.wait(60)

    stalled_files = support.Hooked(
        LocalFileStore(_root(started)), "upload", after=stall
    )

    def stalled_writer() -> None:
        with writer(
            support.lineage_at(_root(started), stalled_files),
            tmp_path / "stalled",
            holder="stalled",
            **support.STALLED,
        ) as context:
            support.add_table(context, "from-the-stalled-writer")
            context.publish()

    with ThreadPoolExecutor(1) as pool:
        outcome = pool.submit(stalled_writer)
        assert uploading.wait(60)
        [stalled_upload] = stalled_files.calls
        assert f"{CHECKPOINT_PREFIX}{stalled_upload}" in _checkpoints(started)

        with writer(
            started,
            tmp_path / "winner",
            holder="winner",
            wait_seconds=30,
            **support.QUICK,
        ) as winner:
            support.add_table(winner, "from-the-winner")
            won = winner.publish()

        resume.set()
        with pytest.raises(LeaseLostError):
            outcome.result(60)

    assert history.head("graph") == won
    assert history.state(stalled_upload) == history.ABANDONED
    assert _checkpoints(started) == sorted(
        f"{CHECKPOINT_PREFIX}{row['id']}"
        for row in history.rows("graph")
        if row["state"] == history.ACCEPTED and row["generation"]
    )
    manifest.verify(
        _root(started) / f"{CHECKPOINT_PREFIX}{won.id}", won.manifest_digest
    )
    assert _head_opens(started, tmp_path / "copy") == ["from-the-winner"]


def test_two_first_starts_from_generation_zero_make_one_generation_one(
    lineage: Lineage, tmp_path: Path
) -> None:
    barrier = tmp_path / "go"
    results = [tmp_path / "result-0", tmp_path / "result-1"]
    racers = [
        procs.start(
            "first-start",
            root=str(_root(lineage)),
            base=str(tmp_path / f"base-{index}"),
            barrier=str(barrier),
            result=str(result),
        )
        for index, result in enumerate(results)
    ]
    barrier.touch()
    assert [racer.wait(timeout=120) for racer in racers] == [0, 0]

    head = history.head("graph")
    assert head.generation == 1
    assert [json.loads(result.read_text()) for result in results] == [[head.id, 1]] * 2
    # Generation 0 and one generation 1: the loser registered nothing.
    assert [(row["generation"], row["state"]) for row in history.rows("graph")] == [
        (0, history.ACCEPTED),
        (1, history.ACCEPTED),
    ]
    assert _checkpoints(lineage) == [f"{CHECKPOINT_PREFIX}{head.id}"]
    assert _head_opens(lineage, tmp_path / "copy") == []


@pytest.mark.parametrize("stall", ["registered", "uploaded"])
def test_a_writer_killed_before_acceptance_leaves_the_head(
    started: Lineage, tmp_path: Path, stall: str
) -> None:
    before = history.head("graph")
    process = procs.run_until(
        tmp_path / "marker",
        "write-and-stall",
        root=str(_root(started)),
        base=str(tmp_path / "killed"),
        table="from-the-killed-writer",
        stall=stall,
    )
    procs.kill(process)

    [upload] = [
        row for row in history.rows("graph") if row["state"] == history.UPLOADING
    ]
    left_behind = {
        "registered": [f"{CHECKPOINT_PREFIX}{before.id}"],
        "uploaded": sorted(
            [f"{CHECKPOINT_PREFIX}{before.id}", f"{CHECKPOINT_PREFIX}{upload['id']}"]
        ),
    }[stall]
    assert _checkpoints(started) == left_behind
    assert history.head("graph") == before
    # A complete, unaccepted directory is in the root: check-out does not see it.
    assert _head_opens(started, tmp_path / "copy-1") == []

    with writer(
        started, tmp_path / "next", wait_seconds=30, **support.QUICK
    ) as context:
        assert context.head == before
        assert context.execute("MATCH (t:Table) RETURN count(t) AS n") == [{"n": 0}]
        support.add_table(context, "from-the-next-writer")
        after = context.publish()
        marked, swept = garbage.collect(started, context.lease)

    assert marked.abandoned == (upload["id"],)
    assert swept.deleted == ((upload["id"],) if stall == "uploaded" else ())
    assert after.generation == before.generation + 1
    assert _head_opens(started, tmp_path / "copy-2") == ["from-the-next-writer"]


def test_a_writer_killed_right_after_acceptance_has_published(
    started: Lineage, tmp_path: Path
) -> None:
    before = history.head("graph")
    process = procs.run_until(
        tmp_path / "marker",
        "write-and-stall",
        root=str(_root(started)),
        base=str(tmp_path / "killed"),
        table="from-the-killed-writer",
        stall="accepted",
    )
    procs.kill(process)

    head = history.head("graph")
    assert head.generation == before.generation + 1
    assert _head_opens(started, tmp_path / "copy") == ["from-the-killed-writer"]
    with writer(
        started, tmp_path / "next", wait_seconds=30, **support.QUICK
    ) as context:
        assert context.head == head
        marked, swept = garbage.collect(started, context.lease)
    assert (marked.abandoned, swept.deleted) == ((), ())


def test_a_committed_unpublished_change_is_gone_in_the_next_context(
    started: Lineage, tmp_path: Path
) -> None:
    base = tmp_path / "base"
    with writer(started, base, **support.QUICK) as context:
        support.add_table(context, "never-published")
        assert context.execute("MATCH (t:Table) RETURN count(t) AS n") == [{"n": 1}]
    assert list((base / "candidate").iterdir()) == []

    with writer(started, base, **support.QUICK) as context:
        assert context.execute("MATCH (t:Table) RETURN count(t) AS n") == [{"n": 0}]
        context.publish()
    assert _head_opens(started, tmp_path / "copy") == []


def test_a_killed_writers_candidate_is_not_reused_by_a_new_process(
    started: Lineage, tmp_path: Path
) -> None:
    base = tmp_path / "base"
    process = procs.run_until(
        tmp_path / "marker",
        "write-and-stall",
        root=str(_root(started)),
        base=str(base),
        table="committed-then-killed",
        stall="committed",
    )
    procs.kill(process)

    [leftover] = (base / "candidate").iterdir()
    # The commit is durable in the dead writer's copy, on the same base
    # generation as the head: exactly what must not be published.
    assert support.tables(leftover) == ["committed-then-killed"]

    with writer(started, base, wait_seconds=30, **support.QUICK) as context:
        assert not leftover.exists()
        assert context.execute("MATCH (t:Table) RETURN count(t) AS n") == [{"n": 0}]
        support.add_table(context, "from-the-new-process")
        context.publish()
    assert _head_opens(started, tmp_path / "copy") == ["from-the-new-process"]
