# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Retention, marking under the lease, and deletion of marked directories only."""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from sqlalchemy import select

from auto_ontology.dal import schema as s
from auto_ontology.dal.session import store
from auto_ontology.store import _db, garbage, history
from auto_ontology.store import lease as leases
from auto_ontology.store.checkout import checkout
from auto_ontology.store.errors import LeaseLostError
from auto_ontology.store.files import CHECKPOINT_PREFIX, UPLOAD_PREFIX
from auto_ontology.store.history import Head
from auto_ontology.store.lineage import Lineage
from auto_ontology.store.tests import support
from auto_ontology.store.writer import writer

NOW = datetime(2026, 11, 29, 15, 30, tzinfo=UTC)


def _row(generation: int, age: timedelta, epoch: int = 0) -> dict:
    return {
        "id": f"g{generation}",
        "generation": generation,
        "epoch": epoch,
        "accepted_at": NOW - age,
    }


def test_retention_keeps_the_last_five_the_last_hour_and_seven_daily_ones() -> None:
    rows = [
        # The last five, whatever their age.
        _row(40, timedelta(minutes=1)),
        _row(39, timedelta(hours=2)),
        _row(38, timedelta(hours=3)),
        _row(37, timedelta(hours=4)),
        _row(36, timedelta(hours=5)),
        # Older than an hour, earlier today, not among the last five.
        _row(35, timedelta(hours=6)),
        # Yesterday: only its last one.
        _row(34, timedelta(days=1)),
        _row(33, timedelta(days=1, hours=2)),
        # Seven days back: the oldest day that still counts.
        _row(32, timedelta(days=7)),
        _row(31, timedelta(days=7, hours=1)),
        # Eight days back.
        _row(30, timedelta(days=8)),
    ]
    assert garbage.retained(rows, NOW, garbage.GRAPH_RETENTION) == {
        "g40",
        "g39",
        "g38",
        "g37",
        "g36",
        "g34",
        "g32",
    }


def test_retention_keeps_everything_younger_than_an_hour() -> None:
    rows = [_row(generation, timedelta(minutes=59)) for generation in range(1, 21)]
    rows.append(_row(0, timedelta(minutes=61)))
    kept = garbage.retained(rows, NOW, garbage.GRAPH_RETENTION)
    assert kept == {f"g{generation}" for generation in range(1, 21)}


def test_a_restored_epoch_is_newer_than_the_generations_before_it() -> None:
    rows = [_row(20, timedelta(hours=3)), _row(13, timedelta(hours=2), epoch=1)]
    only_one = garbage.Retention(generations=1, younger_than=timedelta(0), daily=0)
    assert garbage.retained(rows, NOW, only_one) == {"g13"}


def test_the_vectors_keep_the_current_and_the_previous_checkpoint() -> None:
    rows = [_row(generation, timedelta(seconds=generation)) for generation in (7, 8, 9)]
    assert garbage.retained(rows, NOW, garbage.VECTORS_RETENTION) == {"g9", "g8"}


def _root(lineage: Lineage) -> Path:
    return lineage.files.root


def _publish(lineage: Lineage, base: Path, table: str) -> Head:
    with writer(lineage, base, wait_seconds=30, **support.QUICK) as context:
        support.add_table(context, table)
        return context.publish()


def _accepted(checkpoint_id: str, days_back: int, hour: int) -> None:
    """Date the acceptance ``days_back`` UTC days before the database's today."""
    today = store().query_read(select(_db.NOW.label("now")))[0]["now"].date()
    day = today - timedelta(days=days_back)
    checkpoint = s.ontology_checkpoint
    store().query_write(
        checkpoint.update()
        .where(checkpoint.c.id == checkpoint_id)
        .values(accepted_at=datetime(day.year, day.month, day.day, hour, tzinfo=UTC))
    )


@pytest.mark.database
def test_marking_retires_exactly_what_retention_drops_and_sweeping_deletes_it(
    started: Lineage, tmp_path: Path
) -> None:
    heads = [history.head("graph")]
    heads += [_publish(started, tmp_path / "w", f"t{n}") for n in range(2, 10)]
    by_generation = {head.generation: head.id for head in heads}
    assert sorted(by_generation) == list(range(1, 10))
    # Generations 5 to 9 are the last five. Of the older ones, 4 is the last
    # of yesterday and 3 an earlier one, 2 is the last of the seventh day
    # back, and 1 is from the eighth.
    _accepted(by_generation[4], days_back=1, hour=12)
    _accepted(by_generation[3], days_back=1, hour=11)
    _accepted(by_generation[2], days_back=7, hour=12)
    _accepted(by_generation[1], days_back=8, hour=12)

    with leases.held(**support.QUICK) as lease:
        history.register(lease, "graph", "killed-upload", parent=heads[-1])
        (_root(started) / f"{UPLOAD_PREFIX}killed-upload").mkdir()
    (_root(started) / f"{CHECKPOINT_PREFIX}unregistered").mkdir()

    with leases.held(**support.QUICK) as lease:
        history.register(lease, "graph", "own-upload", parent=heads[-1])
        marked = garbage.mark(started, lease)

        assert marked.abandoned == ("killed-upload",)
        assert set(marked.retired) == {by_generation[3], by_generation[1]}
        states = {row["id"]: row["state"] for row in history.rows("graph")}
        assert states["own-upload"] == history.UPLOADING
        assert states[history.generation_zero_id("graph")] == history.ACCEPTED
        assert history.head("graph") == heads[-1]
        # Marking deleted nothing.
        assert len(list(_root(started).iterdir())) == 9 + 2

        assert garbage.mark(started, lease) == history.Marked((), ())

    swept = garbage.sweep(started)
    assert set(swept.deleted) == set(marked.retired) | {"killed-upload"}
    assert swept.unregistered == ("unregistered",)
    assert sorted(entry.name for entry in _root(started).iterdir()) == sorted(
        [f"{CHECKPOINT_PREFIX}{by_generation[g]}" for g in (2, 4, 5, 6, 7, 8, 9)]
        + [f"{CHECKPOINT_PREFIX}unregistered"]
    )
    assert garbage.sweep(started) == garbage.Swept((), ("unregistered",))
    for generation in (2, 4, 5, 6, 7, 8, 9):
        assert history.state(by_generation[generation]) == history.ACCEPTED


@pytest.mark.database
def test_a_collector_that_stalled_past_its_lease_deletes_nothing_new(
    started: Lineage, tmp_path: Path
) -> None:
    first = _publish(started, tmp_path / "w0", "first")
    reading = threading.Event()
    resume = threading.Event()
    only_the_head = garbage.Retention(generations=1, younger_than=timedelta(0), daily=0)

    def stalled_collector() -> list[str]:
        with leases.held(holder="collector", **support.STALLED) as lease:
            named = [row["id"] for row in history.rows("graph")]
            reading.set()
            assert resume.wait(60)
            try:
                garbage.mark(started, lease, only_the_head)
            finally:
                garbage.sweep(started)
            return named

    with ThreadPoolExecutor(1) as pool:
        collector = pool.submit(stalled_collector)
        assert reading.wait(60)
        second = _publish(started, tmp_path / "w1", "second")
        resume.set()
        with pytest.raises(LeaseLostError):
            collector.result(60)

    # The head was accepted after the collector read the history, so the
    # collector never saw its id; its directory is there all the same.
    assert history.head("graph") == second
    assert history.state(first.id) == history.ACCEPTED
    assert (_root(started) / f"{CHECKPOINT_PREFIX}{second.id}").is_dir()
    assert support.tables(checkout(started, tmp_path / "copy").path) == [
        "first",
        "second",
    ]


@pytest.mark.database
def test_sweeping_leaves_another_stores_directories_alone(
    started: Lineage, tmp_path: Path
) -> None:
    head = history.head("graph")
    store().query_write(
        s.ontology_checkpoint.update()
        .where(s.ontology_checkpoint.c.id == head.id)
        .values(store="vectors", state=history.RETIRED)
    )
    assert garbage.sweep(started) == garbage.Swept((), ())
    assert (_root(started) / f"{CHECKPOINT_PREFIX}{head.id}").is_dir()
