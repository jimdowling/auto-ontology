# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The thread rule: one owner thread, and a transaction that holds the store."""

from __future__ import annotations

import threading
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
import relate

from auto_ontology.store import history
from auto_ontology.store.checkout import checkout
from auto_ontology.store.errors import CandidateDiscardedError
from auto_ontology.store.lineage import Lineage
from auto_ontology.store.tests import support
from auto_ontology.store.writer import OwnerThread, Writer, writer


@pytest.fixture
def owner() -> Iterator[OwnerThread]:
    thread = OwnerThread("test-owner")
    yield thread
    thread.stop()


def test_work_runs_on_the_owner_thread_in_arrival_order(owner: OwnerThread) -> None:
    ran: list[tuple[int, str]] = []
    futures = [
        owner.submit(lambda n=n: ran.append((n, threading.current_thread().name)))
        for n in range(50)
    ]
    for future in futures:
        future.result(10)
    assert ran == [(n, "test-owner") for n in range(50)]
    assert not owner.is_current()
    assert owner.submit(owner.is_current).result(10)


def test_what_work_raises_reaches_the_caller_and_the_thread_goes_on(
    owner: OwnerThread,
) -> None:
    with pytest.raises(ZeroDivisionError):
        owner.submit(lambda: 1 / 0).result(10)
    assert owner.submit(lambda: "still here").result(10) == "still here"


def test_work_submitted_from_the_owner_thread_runs_inside_the_running_item(
    owner: OwnerThread,
) -> None:
    def outer() -> str:
        # Waiting for a queued item from here would never return.
        return (
            owner.submit(lambda: "inner").result(1)
            + owner.take_hold().__class__.__name__
        )

    assert owner.submit(outer).result(10) == "innerNoneType"


def test_a_hold_makes_other_work_wait_and_keeps_its_order(owner: OwnerThread) -> None:
    ran: list[str] = []
    hold = owner.take_hold()
    waiting = [owner.submit(lambda n=n: ran.append(f"other-{n}")) for n in range(3)]
    owner.submit(lambda: ran.append("holder-0"), hold).result(10)
    owner.submit(lambda: ran.append("holder-1"), hold).result(10)
    time.sleep(0.1)
    assert ran == ["holder-0", "holder-1"]
    assert not any(future.done() for future in waiting)

    owner.drop_hold(hold)
    for future in waiting:
        future.result(10)
    assert ran == ["holder-0", "holder-1", "other-0", "other-1", "other-2"]


def test_work_cancelled_while_it_waits_is_skipped(owner: OwnerThread) -> None:
    ran: list[str] = []
    hold = owner.take_hold()
    cancelled = owner.submit(lambda: ran.append("cancelled"))
    kept = owner.submit(lambda: ran.append("kept"))
    assert cancelled.cancel()
    owner.drop_hold(hold)
    kept.result(10)
    assert ran == ["kept"]


def test_a_second_hold_waits_for_the_first(owner: OwnerThread) -> None:
    first = owner.take_hold()
    with ThreadPoolExecutor(1) as pool:
        second = pool.submit(owner.take_hold)
        time.sleep(0.1)
        assert not second.done()
        owner.drop_hold(first)
        owner.drop_hold(second.result(10))
    assert owner.submit(lambda: "free").result(10) == "free"


def test_stopping_fails_what_is_still_waiting() -> None:
    owner = OwnerThread("test-owner")
    hold = owner.take_hold()
    parked = owner.submit(lambda: "never")
    owner.stop()
    with pytest.raises(CandidateDiscardedError):
        parked.result(10)
    with pytest.raises(CandidateDiscardedError):
        owner.submit(lambda: "late").result(10)
    owner.drop_hold(hold)
    owner.stop()


def _count(context: Writer) -> int:
    return context.execute("MATCH (t:Table) RETURN count(t) AS n")[0]["n"]


@pytest.mark.database
def test_any_thread_can_write_and_the_connection_never_leaves_its_thread(
    started: Lineage, tmp_path: Path
) -> None:
    with writer(started, tmp_path / "base", **support.QUICK) as context:
        owners = set()

        def add(n: int) -> None:
            support.add_table(context, f"t{n:02d}")
            owners.add(context.call(lambda db: threading.current_thread().name))

        with ThreadPoolExecutor(8) as pool:
            list(pool.map(add, range(40)))
        assert owners == {"graph-writer"}
        assert (
            context.submit(
                lambda db: db.execute("RETURN 1 AS one").single()["one"]
            ).result(10)
            == 1
        )

        # relate's own rule, which the owner thread is there for.
        connection = context.call(lambda db: db)
        with pytest.raises(relate.ProgrammingError, match="thread"):
            connection.execute("RETURN 1")
        context.publish()

    copy = checkout(started, tmp_path / "copy")
    assert support.tables(copy.path) == [f"t{n:02d}" for n in range(40)]


@pytest.mark.database
def test_a_transaction_holds_the_store_until_it_ends(
    started: Lineage, tmp_path: Path
) -> None:
    with writer(started, tmp_path / "base", **support.QUICK) as context:
        with ThreadPoolExecutor(1) as pool:
            with context.transaction():
                support.add_table(context, "orders")
                # Its own uncommitted write is there for the transaction.
                assert _count(context) == 1
                other = pool.submit(_count, context)
                time.sleep(0.2)
                assert not other.done()
                support.add_table(context, "customers")
            # The other thread ran after the commit, not inside the transaction.
            assert other.result(10) == 2

            with pytest.raises(RuntimeError, match="boom"):
                with context.transaction():
                    support.add_table(context, "rolled-back")
                    other = pool.submit(_count, context)
                    time.sleep(0.2)
                    assert not other.done()
                    raise RuntimeError("boom")
            assert other.result(10) == 2
        assert _count(context) == 2


@pytest.mark.database
def test_nested_transactions_are_one_and_a_failed_statement_rolls_all_back(
    started: Lineage, tmp_path: Path
) -> None:
    with writer(started, tmp_path / "base", **support.QUICK) as context:
        with context.transaction():
            support.add_table(context, "outer")
            with context.transaction():
                support.add_table(context, "inner")
        assert _count(context) == 2

        with pytest.raises(relate.Error):
            with context.transaction():
                support.add_table(context, "before-the-failure")
                with context.transaction():
                    context.execute("RETURN 1 / 0")
        assert _count(context) == 2
        # The connection is back to committing each statement.
        support.add_table(context, "after")
        assert _count(context) == 3

        # A whole function on the owner thread can open a transaction too.
        def on_the_owner_thread(db: relate.Connection) -> int:
            with context.transaction():
                support.add_table(context, "from-the-owner")
                return _count(context)

        assert context.call(on_the_owner_thread) == 4


@pytest.mark.database
def test_publish_inside_a_transaction_is_refused_and_keeps_the_candidate(
    started: Lineage, tmp_path: Path
) -> None:
    before = history.head("graph")
    with writer(started, tmp_path / "base", **support.QUICK) as context:
        with context.transaction():
            support.add_table(context, "orders")
            with pytest.raises(RuntimeError, match="transaction"):
                context.publish()
        assert history.head("graph") == before
        assert _count(context) == 1
        assert context.publish().generation == before.generation + 1


@pytest.mark.database
def test_other_threads_wait_through_a_publish_and_then_see_the_reopened_candidate(
    started: Lineage, tmp_path: Path
) -> None:
    with writer(started, tmp_path / "base", **support.QUICK) as context:
        support.add_table(context, "orders")
        stop = threading.Event()
        counts: list[int] = []

        def keep_reading() -> None:
            while not stop.is_set():
                counts.append(_count(context))

        with ThreadPoolExecutor(1) as pool:
            reader = pool.submit(keep_reading)
            for _ in range(3):
                context.publish()
            stop.set()
            reader.result(10)
        assert counts and set(counts) == {1}

    with pytest.raises(CandidateDiscardedError):
        _count(context)
