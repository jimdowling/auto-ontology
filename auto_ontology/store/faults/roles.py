# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The roles of the fault scenarios, each with what it expects.

A role is a function of its :class:`~auto_ontology.store.faults.runtime.Run`.
It returns when the scenario went the expected way and raises otherwise,
:class:`~auto_ontology.store.faults.runtime.Unexpected` for an outcome that is
not the expected one. The first role of a scenario's first phase creates the
scenario's tables; the others of that phase wait for one of its barriers
before they touch the database.

Roles named ``reader`` are fresh processes that take nothing from the others
but the history: they resolve the head, verify and open it
(:func:`~auto_ontology.store.faults.runtime.audit`).
"""

from __future__ import annotations

import argparse
import socket
import sys
import threading
import time
import traceback
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from functools import partial
from pathlib import Path
from typing import Any

from auto_ontology.store import garbage, history, manifest
from auto_ontology.store import lease as leases
from auto_ontology.store.errors import (
    CandidateDiscardedError,
    CheckpointCorruptError,
    LeaseHeldError,
    LeaseLostError,
)
from auto_ontology.store.faults.control import write_result
from auto_ontology.store.faults.plan import KILL_POINTS, SCENARIOS
from auto_ontology.store.faults.runtime import (
    STORE,
    Run,
    Unexpected,
    audit,
    check,
    flip_a_byte,
    tables,
    tables_in,
)
from auto_ontology.store.files import CHECKPOINT_PREFIX, UPLOAD_PREFIX
from auto_ontology.store.history import ABANDONED, ACCEPTED, LOST, RETIRED, UPLOADING
from auto_ontology.store.installer import Installer
from auto_ontology.store.lineage import new_checkpoint_id
from auto_ontology.store.restore import restore
from auto_ontology.store.writer import Writer

Action = Callable[[Run], None]

ROLES: dict[tuple[str, str], Action] = {}

#: Keeps the head alone, so that every earlier generation is past retention.
ONLY_THE_HEAD = garbage.Retention(generations=1, younger_than=timedelta(0), daily=0)

#: Where the copying reader stalls: after resolving the head and before its
#: copy, and after the copy and before verifying it.
COPY_MOMENTS = ("resolved", "fetched")


def role(scenario: str, name: str) -> Callable[[Action], Action]:
    def register(action: Action) -> Action:
        ROLES[(scenario, name)] = action
        return action

    return register


def _unaccepted(run: Run) -> dict[str, str]:
    """The state of every upload that never became a generation, by operation."""
    return {
        row["operation_id"]: row["state"]
        for row in history.rows(STORE)
        if row["generation"] is None
    }


def _names(numbers: range) -> list[str]:
    return [f"writer-{number}" for number in numbers]


# a. A writer stalls through its lease's expiry.


@role("stalled-writer", "writer")
def _stalled_writer(run: Run) -> None:
    """Expected: the publish that resumes after the lease ran out is refused
    as a lost lease, its upload is abandoned and deleted, and the head is the
    second writer's generation 2."""
    run.setup()
    with run.writer() as context:
        run.add(context, 1)

        def stall(checkpoint_id: str) -> None:
            run.freeze(context.lease)
            run.signal("uploaded", checkpoint=checkpoint_id)
            run.wait_for("second-writer.accepted")

        run.once("uploaded", stall)
        run.refused(LeaseLostError, lambda: run.publish(context, 1))
        run.fired("uploaded")
    winner = run.wait_for("second-writer.accepted")["checkpoint"]
    head = history.head(STORE)
    check(
        head.id == winner and head.generation == 2,
        f"the head is {head}, the second writer published {winner}",
    )
    upload = run.upload_of(run.operation(1))
    check(upload["state"] == ABANDONED, f"the stalled upload is {upload['state']}")
    check(
        upload["id"] not in run.files.checkpoint_ids(),
        "the stalled upload's directory is still in the store root",
    )
    run.outcome.update(refused="LeaseLostError", upload=upload["id"])


@role("stalled-writer", "second-writer")
def _second_writer(run: Run) -> None:
    """Expected: the lease is taken once the stalled writer's ran out, with
    that writer's complete upload still in the root, and generation 2 is
    accepted."""
    stalled = run.wait_for("writer.uploaded")["checkpoint"]
    with run.writer() as context:
        check(
            history.state(stalled) == UPLOADING
            and stalled in run.files.checkpoint_ids(),
            "the stalled writer's upload is not waiting in the store root",
        )
        head = run.write(context, 1)
        check(head.generation == 2, f"the second writer published {head}")
        run.signal("accepted", checkpoint=head.id)
    run.outcome.update(accepted=head.id)


@role("stalled-writer", "reader")
def _after_stalled_writer(run: Run) -> None:
    audit(run, operations=["second-writer-1"], generation=2)
    check(
        _unaccepted(run) == {"writer-1": ABANDONED},
        f"the unaccepted uploads are {_unaccepted(run)}",
    )


# b. A collector stalls through its lease's expiry.


@role("stalled-collector", "collector")
def _stalled_collector(run: Run) -> None:
    """Expected: the mark after the stall is refused as a lost lease, the
    sweep that follows deletes nothing, and the head accepted during the stall
    keeps its directory."""
    run.setup()
    with run.writer() as context:
        run.write(context, 1)
    with leases.held(holder=run.holder, wait_seconds=run.wait, **run.lease) as lease:
        named = [row["id"] for row in history.rows(STORE)]
        run.freeze(lease)
        run.signal("read")
        accepted = run.wait_for("writer.accepted")["checkpoint"]
        check(accepted not in named, "the collector read the history too late")
        run.refused(
            LeaseLostError, lambda: garbage.mark(run.lineage, lease, ONLY_THE_HEAD)
        )
        swept = garbage.sweep(run.lineage)
    check(swept == garbage.Swept((), ()), f"the stalled collector swept {swept}")
    check(history.head(STORE).id == accepted, "the head is not the writer's")
    check(
        accepted in run.files.checkpoint_ids(),
        "the head accepted during the stall lost its directory",
    )
    states = [row["state"] for row in history.rows(STORE)]
    check(states == [ACCEPTED] * 4, f"the history's states are {states}")
    run.outcome.update(refused="LeaseLostError", read=named)


@role("stalled-collector", "writer")
def _writer_past_the_collector(run: Run) -> None:
    """Expected: generation 3 is accepted once the collector's lease ran out."""
    run.wait_for("collector.read")
    with run.writer() as context:
        head = run.write(context, 1)
        check(head.generation == 3, f"the writer published {head}")
        run.signal("accepted", checkpoint=head.id)
    run.outcome.update(accepted=head.id)


@role("stalled-collector", "reader")
def _after_stalled_collector(run: Run) -> None:
    found = audit(run, operations=["collector-1", "writer-1"], generation=3)
    check(found["retained_opened"] == [1, 2], "an earlier generation was retired")


# c. Two first starts race from generation 0.


def _starter(run: Run, other: str) -> None:
    """Expected: generation 1, whoever published it."""
    if run.role == "starter-a":
        run.setup(first=False)
    else:
        run.wait_for("starter-a.ready")
    ready = run.database_time()
    run.signal("ready", at=ready.isoformat())
    theirs = datetime.fromisoformat(run.wait_for(f"{other}.ready")["at"])
    # Late enough for both to have seen the other's barrier.
    delay = max(1.0, 4 * run.lease["poll_seconds"])
    run.sleep_until(max(ready, theirs) + timedelta(seconds=delay))
    started = run.database_time()
    saw = history.head(STORE).generation
    head = run.first_start()
    check(head.generation == 1, f"first start returned {head}")
    run.outcome.update(
        head=head.id,
        published=history.row(head.id)["publisher"] == run.holder,
        started_at=started.isoformat(),
        saw_generation=saw,
    )


ROLES[("first-start-race", "starter-a")] = partial(_starter, other="starter-b")
ROLES[("first-start-race", "starter-b")] = partial(_starter, other="starter-a")


@role("first-start-race", "reader")
def _after_the_race(run: Run) -> None:
    """Expected: both starters set out from generation 0, and there is exactly
    one generation 1, which both returned and one of them published; the loser
    registered nothing."""
    found = audit(run, operations=[], generation=1)
    head = found["head"]["id"]
    check(len(found["history"]) == 2, f"the history is {found['history']}")
    check(
        list(found["directories"]) == [head],
        f"the store root holds {list(found['directories'])}",
    )
    starters = [run.result_of(name)["outcome"] for name in ("starter-a", "starter-b")]
    check(
        [starter["saw_generation"] for starter in starters] == [0, 0],
        f"one starter came after the other was done, which is no race: {starters}",
    )
    check(
        [starter["head"] for starter in starters] == [head, head],
        f"the starters returned {starters}",
    )
    check(
        sorted(starter["published"] for starter in starters) == [False, True],
        f"not exactly one starter published: {starters}",
    )
    first, second = sorted(
        datetime.fromisoformat(starter["started_at"]) for starter in starters
    )
    run.outcome.update(start_skew_seconds=(second - first).total_seconds())


# d. A writer is killed at a point of its publish.


def _killed_writer(run: Run, point: str) -> None:
    """Blocks at ``point`` until it is killed from outside. Expected: never
    to return."""
    run.setup()
    with run.writer() as context:
        run.add(context, 1)
        run.once(
            point,
            lambda checkpoint_id: run.block(f"at-{point}", checkpoint=checkpoint_id),
        )
        run.publish(context, 1)
    raise Unexpected(f"the writer was never blocked at {point}")


def _after_the_kill(run: Run, point: str) -> None:
    """Expected: killed before the acceptance, the head is generation 1 and
    holds nothing of the killed writer; killed after it, generation 2 with the
    writer's table."""
    accepted = point == "accepted"
    audit(
        run,
        operations=["writer-1"] if accepted else [],
        generation=2 if accepted else 1,
    )
    upload = run.upload_of("writer-1")
    present = upload["id"] in run.files.checkpoint_ids()
    if accepted:
        check(upload["state"] == ACCEPTED, f"the upload is {upload['state']}")
    else:
        # Abandoned, and its directory gone, only when what stopped the writer
        # let it unwind; a kill leaves the row uploading.
        check(
            upload["state"] in (UPLOADING, ABANDONED),
            f"the upload is {upload['state']}",
        )
        check(
            present == (point == "uploaded" and upload["state"] == UPLOADING),
            f"the {upload['state']} upload's directory is "
            f"{'there' if present else 'missing'}",
        )
    run.outcome.update(
        upload=upload["id"], upload_state=upload["state"], upload_directory=present
    )


def _successor(run: Run, point: str) -> None:
    """Expected: once the killed writer's lease ran out, the next writer's
    candidate is the head and nothing else, its publication is accepted, and
    its collection abandons the killed upload and deletes its directory."""
    accepted = point == "accepted"
    before = history.head(STORE)
    upload = run.upload_of("writer-1")
    with run.writer() as context:
        check(context.head == before, f"the candidate is on {context.head}")
        held = tables_in(context)
        check(
            held == (["writer-1"] if accepted else []),
            f"the candidate holds {held}",
        )
        head = run.write(context, 1)
        marked, swept = garbage.collect(run.lineage, context.lease)
    check(head.generation == before.generation + 1, f"published {head}")
    left = (upload["id"],) if upload["state"] == UPLOADING else ()
    check(marked == history.Marked(left, ()), f"the collection marked {marked}")
    state = history.state(upload["id"])
    check(state == (ACCEPTED if accepted else ABANDONED), f"the upload is {state}")
    if not accepted:
        check(
            upload["id"] not in run.files.checkpoint_ids(),
            "the killed upload's directory survived the collection",
        )
    run.outcome.update(
        abandoned=list(marked.abandoned),
        deleted=list(swept.deleted),
        unregistered=list(swept.unregistered),
    )


def _after_the_successor(run: Run, point: str) -> None:
    accepted = point == "accepted"
    audit(
        run,
        operations=["writer-1", "successor-1"] if accepted else ["successor-1"],
        generation=3 if accepted else 2,
    )
    expected = {} if accepted else {"writer-1": ABANDONED}
    check(
        _unaccepted(run) == expected,
        f"the unaccepted uploads are {_unaccepted(run)}",
    )


for _point in KILL_POINTS:
    ROLES[(f"kill-{_point}", "writer")] = partial(_killed_writer, point=_point)
    ROLES[(f"kill-{_point}", "reader")] = partial(_after_the_kill, point=_point)
    ROLES[(f"kill-{_point}", "successor")] = partial(_successor, point=_point)
    ROLES[(f"kill-{_point}", "final-reader")] = partial(
        _after_the_successor, point=_point
    )


# e. The reply to the acceptance is lost.


@role("lost-reply", "writer")
def _writer_without_a_reply(run: Run) -> None:
    """Expected: the publish whose acceptance raised after its commit returns
    the accepted head, read back from the history, and the next publication
    builds on it."""
    run.setup()
    with run.writer() as context:
        run.add(context, 1)

        def lose_the_reply(checkpoint_id: str) -> None:
            raise ConnectionError("the reply to the acceptance was lost")

        run.once("accepted", lose_the_reply)
        head = run.publish(context, 1)
        run.fired("accepted")
        check(
            head == history.head(STORE) and head.generation == 2,
            f"the publish returned {head}, the head is {history.head(STORE)}",
        )
        check(
            history.row(head.id)["operation_id"] == "writer-1",
            "the head is not the publication whose reply was lost",
        )
        after = run.write(context, 2)
        check(after.generation == 3, f"the next publish returned {after}")
    run.outcome.update(settled=head.id)


@role("lost-reply", "reader")
def _after_the_lost_reply(run: Run) -> None:
    audit(run, operations=["writer-1", "writer-2"], generation=3)
    check(not _unaccepted(run), f"the unaccepted uploads are {_unaccepted(run)}")


# f. A restart with a dirty candidate.


@role("dirty-candidate", "crasher")
def _crasher(run: Run) -> None:
    """Commits to its candidate, publishes nothing, and waits to be killed."""
    with run.writer("base") as context:
        run.add(context, "dirty")
        run.block("committed")


@role("dirty-candidate", "writer")
def _writer_after_a_crash(run: Run) -> None:
    """Expected: the killed process's candidate holds its committed change,
    on the same base generation as the head; the next writer context on that
    disk deletes it, starts from the head, and publishes without the change."""
    run.setup()
    crasher = run.child("crasher")
    try:
        run.wait_for("crasher.committed")
    finally:
        crasher.kill()
    crasher.wait()
    left = list((run.scratch / "base" / "candidate").iterdir())
    check(len(left) == 1, f"the killed writer left {left}")
    check(
        tables(left[0]) == ["crasher-dirty"],
        "the killed writer's commit is not in its candidate",
    )
    before = history.head(STORE)
    with run.writer("base") as context:
        check(not left[0].exists(), "the dirty candidate was kept")
        check(context.head == before, f"the candidate is on {context.head}")
        check(tables_in(context) == [], f"the candidate holds {tables_in(context)}")
        head = run.write(context, 1)
    check(head.generation == 2, f"published {head}")
    run.outcome.update(dirty_candidate=left[0].name)


@role("dirty-candidate", "reader")
def _after_the_dirty_candidate(run: Run) -> None:
    audit(run, operations=["writer-1"], generation=2)
    check(not _unaccepted(run), f"the unaccepted uploads are {_unaccepted(run)}")


# g. Two publications while a reader is copying.


@role("reader-copying", "writer")
def _publisher(run: Run) -> None:
    """Expected: two publications and a collection go through at each moment
    the reader is stalled at, and the collection retires nothing the reader
    is on."""
    run.setup()
    with run.writer() as context:
        run.write(context, 1)
        run.signal("ready")
        number = 1
        for moment in COPY_MOMENTS:
            run.wait_for(f"copier.{moment}")
            for _ in range(2):
                number += 1
                head = run.write(context, number)
            marked, swept = garbage.collect(run.lineage, context.lease)
            check(
                (marked.retired, swept.deleted) == ((), ()),
                f"the collection marked {marked} and swept {swept}",
            )
            run.signal(f"published-after-{moment}", generation=head.generation)
    check(head.generation == 6, f"the last publication is {head}")


@role("reader-copying", "copier")
def _copier(run: Run) -> None:
    """Expected: each copy is the generation that was the head when it was
    resolved, whole, although two generations were accepted before it was
    done; a new check-out then gets the latest."""
    run.wait_for("writer.ready")
    for moment, generation in zip(COPY_MOMENTS, (2, 4)):

        def stall(checkpoint_id: str, moment: str = moment) -> None:
            run.signal(moment, checkpoint=checkpoint_id)
            run.wait_for(f"writer.published-after-{moment}")

        run.once(moment, stall)
        copy = run.checkout(f"copy-{moment}")
        run.fired(moment)
        check(
            copy.head.generation == generation,
            f"stalled at {moment}, the copy is generation {copy.head.generation}",
        )
        check(
            tables(copy.path) == _names(range(1, generation)),
            f"the copy of generation {generation} holds {tables(copy.path)}",
        )
        check(
            history.head(STORE).generation == generation + 2,
            f"the head is {history.head(STORE)} after the copy of {generation}",
        )
    latest = run.checkout("latest")
    check(
        latest.head.generation == 6 and tables(latest.path) == _names(range(1, 6)),
        f"the latest check-out is {latest.head}",
    )


@role("reader-copying", "reader")
def _after_the_copies(run: Run) -> None:
    audit(run, operations=_names(range(1, 6)), generation=6)


# h. One id installed at once, and an older generation after a newer one.


def _entries(directory: Path) -> list[str]:
    return sorted(entry.name for entry in directory.iterdir())


@role("installers", "installer")
def _installer(run: Run) -> None:
    """Expected: two threads asking one installer for the same id copy it
    once; an older generation asked for after a newer one is not installed;
    and of two processes installing the same id on one disk, the one whose
    rename comes second serves the directory the first put in place."""
    run.setup()
    with run.writer() as context:
        older = run.write(context, 1)
        newer = run.write(context, 2)

    app = run.scratch / "app"
    installer = Installer(run.lineage, app)
    copying = threading.Event()
    resume = threading.Event()

    def stall(checkpoint_id: str) -> None:
        copying.set()
        check(resume.wait(run.wait), "the stalled install was never resumed")

    run.once("fetched", stall)
    with ThreadPoolExecutor(2) as pool:
        # One caller is the publisher, the other the head check.
        first = pool.submit(installer.install, newer)
        check(copying.wait(run.wait), "the first install never copied")
        second = pool.submit(installer.install)
        time.sleep(4 * run.lease["poll_seconds"])
        check(not second.done(), "the second install did not wait for the first")
        resume.set()
        check(
            first.result(run.wait) == second.result(run.wait),
            "the two installs returned different generations",
        )
    fetches = run.files.calls.count(("fetch", newer.id))
    check(fetches == 1, f"generation {newer.generation} was copied {fetches} times")

    served = installer.install(older)
    check(
        served.checkpoint_id == newer.id and installer.current() == served,
        f"asked for the older generation, the installer serves {served}",
    )
    check(_entries(app / "accepted") == [newer.id], f"{_entries(app / 'accepted')}")
    check(_entries(app / "staging") == [], "a staged copy was left behind")

    shared = run.scratch / "shared"
    mine = Installer(run.lineage, shared)
    child = run.child("second-installer")
    try:
        run.wait_for("second-installer.ready")

        def staged(checkpoint_id: str) -> None:
            run.signal("staged")
            run.wait_for("second-installer.installed")

        run.once("fetched", staged)
        installed = mine.install(newer)
        run.fired("fetched")
        status = child.wait(run.wait)
    finally:
        child.kill()
    check(status == 0, f"the second installer exited with {status}")
    check(
        installed.path == shared / "accepted" / newer.id,
        f"the first installer serves {installed.path}",
    )
    manifest.verify(installed.path, newer.manifest_digest)
    check(_entries(shared / "accepted") == [newer.id], "more than one copy")
    check(_entries(shared / "staging") == [], "a staged copy was left behind")
    run.outcome.update(installed=newer.id, refused_older=older.id)


@role("installers", "second-installer")
def _second_installer(run: Run) -> None:
    """Expected: installs the head while the first installer holds a staged
    copy of the same id."""
    installer = Installer(run.lineage, run.scratch / "shared")
    run.signal("ready")
    run.wait_for("installer.staged")
    installed = installer.install()
    check(
        installed.checkpoint_id == history.head(STORE).id,
        f"installed {installed}",
    )
    run.signal("installed", checkpoint=installed.checkpoint_id)
    run.outcome.update(installed=installed.checkpoint_id)


@role("installers", "reader")
def _after_the_installs(run: Run) -> None:
    audit(run, operations=["installer-1", "installer-2"], generation=3)


# i. An upload corrupted without changing any file's length.


@role("corrupt-upload", "writer")
def _writer_of_a_corrupted_upload(run: Run) -> None:
    """Expected: the publish is refused as corrupt, by the digest; the head
    is unchanged, the upload abandoned and deleted, the candidate discarded;
    after a reset the writer publishes generation 3 without the refused
    change."""
    run.setup()
    with run.writer() as context:
        clean = run.write(context, 1)
        run.add(context, 2)
        corrupted: list[str] = []
        run.once(
            "uploaded",
            lambda checkpoint_id: corrupted.append(
                flip_a_byte(run.root / f"{CHECKPOINT_PREFIX}{checkpoint_id}")
            ),
        )
        problem = run.refused(CheckpointCorruptError, lambda: run.publish(context, 2))
        run.fired("uploaded")
        check("sha256" in str(problem), f"refused for another reason: {problem}")
        check(history.head(STORE) == clean, f"the head moved to {history.head(STORE)}")
        upload = run.upload_of("writer-2")
        check(upload["state"] == ABANDONED, f"the upload is {upload['state']}")
        check(
            upload["id"] not in run.files.checkpoint_ids(),
            "the corrupted upload's directory is still in the store root",
        )
        run.refused(CandidateDiscardedError, lambda: tables_in(context))
        context.reset()
        check(tables_in(context) == ["writer-1"], f"reset to {tables_in(context)}")
        after = run.write(context, 3)
        check(after.generation == 3, f"published {after}")
    run.outcome.update(refused="CheckpointCorruptError", corrupted=corrupted[0])


@role("corrupt-upload", "reader")
def _after_the_corrupted_upload(run: Run) -> None:
    audit(run, operations=["writer-1", "writer-3"], generation=3)
    check(
        _unaccepted(run) == {"writer-2": ABANDONED},
        f"the unaccepted uploads are {_unaccepted(run)}",
    )


# j. Garbage collection.


@role("garbage", "writer")
def _writer_in_flight(run: Run) -> None:
    """Expected: the upload that a collector meets in flight, complete in the
    root and not yet accepted, is accepted as generation 4."""
    run.setup()
    with run.writer() as context:
        run.write(context, 1)
        run.write(context, 2)
        run.add(context, 3)

        def in_flight(checkpoint_id: str) -> None:
            run.signal("uploading", checkpoint=checkpoint_id)
            run.wait_for("collector.swept")

        run.once("uploaded", in_flight)
        head = run.publish(context, 3)
        run.fired("uploaded")
        check(head.generation == 4, f"published {head}")
    # Raised outside the context: the lease is free for the collector.
    run.signal("accepted", checkpoint=head.id)


@role("garbage", "collector")
def _collector(run: Run) -> None:
    """Expected: while a live writer's upload is in flight the collector gets
    no lease, so it marks nothing, and a sweep leaves the upload alone. Once
    the lease is free, a mark retires the generations past retention and
    abandons a dead writer's upload, and deletes nothing."""
    upload = run.wait_for("writer.uploading")["checkpoint"]
    held = run.refused(LeaseHeldError, lambda: leases.acquire(holder=run.holder))
    check("garbage/writer" in str(held.holder), f"the lease is held by {held.holder}")
    swept = garbage.sweep(run.lineage)
    check(swept == garbage.Swept((), ()), f"swept {swept} under an upload in flight")
    check(
        history.state(upload) == UPLOADING and upload in run.files.checkpoint_ids(),
        "the upload in flight was touched",
    )
    run.signal("swept")

    run.wait_for("writer.accepted")
    dead_upload = new_checkpoint_id()
    with leases.held(
        holder=f"{run.holder}/dead", wait_seconds=run.wait, **run.lease
    ) as dead:
        history.register(
            dead,
            STORE,
            dead_upload,
            parent=history.head(STORE),
            operation_id=run.operation("dead"),
        )
        (run.root / f"{UPLOAD_PREFIX}{dead_upload}").mkdir()
    unknown = new_checkpoint_id()
    (run.root / f"{CHECKPOINT_PREFIX}{unknown}").mkdir()
    (run.root / f"{CHECKPOINT_PREFIX}{unknown}" / "note.txt").write_text("not ours")

    past = [row["id"] for row in history.rows(STORE) if row["generation"] in (1, 2, 3)]
    before = run.files.checkpoint_ids()
    with leases.held(holder=run.holder, wait_seconds=run.wait, **run.lease) as lease:
        marked = garbage.mark(run.lineage, lease, ONLY_THE_HEAD)
        check(
            marked.abandoned == (dead_upload,) and set(marked.retired) == set(past),
            f"marked {marked}",
        )
        check(run.files.checkpoint_ids() == before, "marking deleted a directory")
        again = garbage.mark(run.lineage, lease, ONLY_THE_HEAD)
        check(again == history.Marked((), ()), f"a second mark found {again}")
    run.outcome.update(
        abandoned=list(marked.abandoned), retired=list(marked.retired), unknown=unknown
    )


@role("garbage", "sweeper")
def _sweeper(run: Run) -> None:
    """Expected: a process with no lease deletes exactly the directories the
    collector marked, reports the directory the history does not know and
    leaves it, and finds nothing more the second time."""
    marked = run.result_of("collector")["outcome"]
    unknown = marked["unknown"]
    swept = garbage.sweep(run.lineage)
    check(
        set(swept.deleted) == {*marked["abandoned"], *marked["retired"]},
        f"swept {swept.deleted}, marked {marked}",
    )
    check(swept.unregistered == (unknown,), f"unregistered: {swept.unregistered}")
    check(
        (run.root / f"{CHECKPOINT_PREFIX}{unknown}" / "note.txt").is_file(),
        "the directory the history does not know was touched",
    )
    again = garbage.sweep(run.lineage)
    check(again == garbage.Swept((), (unknown,)), f"a second sweep found {again}")
    left = run.files.checkpoint_ids()
    check(
        left == sorted([history.head(STORE).id, unknown]),
        f"the store root holds {left}",
    )
    run.outcome.update(deleted=list(swept.deleted), unregistered=[unknown])


@role("garbage", "reader")
def _after_the_collection(run: Run) -> None:
    found = audit(run, operations=_names(range(1, 4)), generation=4)
    check(
        _unaccepted(run) == {"collector-dead": ABANDONED},
        f"the unaccepted uploads are {_unaccepted(run)}",
    )
    retired = sorted(
        row["generation"] for row in found["history"] if row["state"] == RETIRED
    )
    check(retired == [1, 2, 3], f"generations {retired} are retired")
    unknown = run.result_of("collector")["outcome"]["unknown"]
    check(
        found["directories"] == {found["head"]["id"]: ACCEPTED, unknown: None},
        f"the store root holds {found['directories']}",
    )


# k. Restore.


@role("restore", "restorer")
def _restorer(run: Run) -> None:
    """Expected: a restore from a history id is the next generation, first of
    a new epoch, with the restored generation's state; a publication after it
    stays in that epoch; a restore from a copy of a checkpoint directory
    starts the epoch after."""
    run.setup()
    with run.writer() as context:
        good = run.write(context, 1)
        bad = run.write(context, 2)
    backup = run.root.parent / "backup" / f"copy-of-{bad.id}"
    with run.steps.time("backup.copy"):
        run.files.inner.fetch(bad.id, backup)

    def restored(source: str | Path, number: int) -> history.Head:
        with run.steps.during(run.operation(f"restore-{number}")):
            with run.steps.time("restore.total"):
                return restore(
                    run.lineage,
                    source,
                    run.scratch / "restore",
                    operation_id=run.operation(f"restore-{number}"),
                    holder=run.holder,
                    wait_seconds=run.wait,
                    **run.lease,
                )

    first = restored(good.id, 1)
    check(first.position == (1, 4), f"the first restore is at {first.position}")
    origin = history.row(first.id)["origin"]
    check(
        origin == f"checkpoint {good.id}, generation {good.generation}",
        f"the first restore records {origin!r}",
    )
    check(tables(run.checkout("restored-1").path) == ["restorer-1"], "wrong state")

    with run.writer() as context:
        later = run.write(context, 3)
    check(later.position == (1, 5), f"the publication after is at {later.position}")

    second = restored(backup, 2)
    check(second.position == (2, 6), f"the second restore is at {second.position}")
    origin = history.row(second.id)["origin"]
    check(
        origin
        == f"directory {backup} (checkpoint {bad.id}), generation {bad.generation}",
        f"the second restore records {origin!r}",
    )
    states = {row["state"] for row in history.rows(STORE)}
    check(states == {ACCEPTED}, f"a restore left the states {states}")
    run.outcome.update(restored=[first.id, second.id], backup=str(backup))


@role("restore", "reader")
def _after_the_restores(run: Run) -> None:
    found = audit(run, operations=["restorer-1", "restorer-2"], generation=6, epoch=2)
    check(
        found["retained_opened"] == [1, 2, 3, 4, 5],
        f"opened the generations {found['retained_opened']}",
    )


# A restore after the head's directory was lost.


@role("restore-lost", "restorer")
def _restorer_after_a_loss(run: Run) -> None:
    """Expected: with the head's directory gone from the store root, as when
    HopsFS was restored to an earlier time than RonDB, a restore from a copy of
    an earlier checkpoint directory makes a head again, in a new epoch, and
    the history calls the generation whose directory is gone lost, and no
    other."""
    run.setup()
    with run.writer() as context:
        kept = run.write(context, 1)
        lost = run.write(context, 2)
    backup = run.root.parent / "backup" / f"copy-of-{kept.id}"
    run.files.inner.fetch(kept.id, backup)
    run.files.inner.remove(lost.id)

    with run.steps.during(run.operation("restore-1")):
        with run.steps.time("restore.total"):
            head = restore(
                run.lineage,
                backup,
                run.scratch / "restore",
                operation_id=run.operation("restore-1"),
                holder=run.holder,
                wait_seconds=run.wait,
                **run.lease,
            )
    check(head.position == (1, 4), f"the restore is at {head.position}")
    check(tables(run.checkout("restored").path) == ["restorer-1"], "wrong state")
    run.outcome.update(restored=head.id, lost=lost.id)
    state = history.state(lost.id)
    check(
        state == LOST,
        f"the directory of generation {lost.generation} is gone and the history "
        f"still calls it {state}",
    )
    states = {row["id"]: row["state"] for row in history.rows(STORE)}
    check(
        {state for found, state in states.items() if found != lost.id} == {ACCEPTED},
        f"the restore left the states {sorted(states.values())}",
    )


@role("restore-lost", "reader")
def _after_the_loss(run: Run) -> None:
    audit(run, operations=["restorer-1"], generation=4, epoch=1)


# l. The reference size. No fault: it is here for its timings.

#: The reference store: entities with their attributes, and references
#: between attributes. 36,000 nodes and 87,500 relationships.
REFERENCE_ENTITIES = 1_500
REFERENCE_ATTRIBUTES = 23
REFERENCE_REFERENCES = 53_000
REFERENCE_EDITS = 10

_LOAD_BATCH = 1_000


def _batches(rows: list[dict[str, Any]]) -> Iterator[list[dict[str, Any]]]:
    for start in range(0, len(rows), _LOAD_BATCH):
        yield rows[start : start + _LOAD_BATCH]


def _load_reference(context: Writer) -> None:
    """Fill the candidate to the reference size, under labels of its own so
    that the tables an audit counts stay the operations'."""
    for label in ("Entity", "Attribute"):
        context.execute(
            f"CREATE CONSTRAINT {label.lower()}_id IF NOT EXISTS "
            f"FOR (n:{label}) REQUIRE n.id IS UNIQUE"
        )
    entities = [{"id": f"e{number}"} for number in range(REFERENCE_ENTITIES)]
    attributes = [
        {"id": f"e{entity}.a{number}", "entity": f"e{entity}"}
        for entity in range(REFERENCE_ENTITIES)
        for number in range(REFERENCE_ATTRIBUTES)
    ]
    references = [
        {
            "source": attributes[number % len(attributes)]["id"],
            "target": attributes[(number * 7 + 13) % len(attributes)]["id"],
        }
        for number in range(REFERENCE_REFERENCES)
    ]
    for batch in _batches(entities):
        context.execute(
            "UNWIND $rows AS row CREATE (:Entity {id: row.id, name: row.id})",
            {"rows": batch},
        )
    for batch in _batches(attributes):
        context.execute(
            "UNWIND $rows AS row MATCH (e:Entity {id: row.entity}) "
            "CREATE (e)-[:HAS]->(:Attribute {id: row.id, name: row.id})",
            {"rows": batch},
        )
    for batch in _batches(references):
        context.execute(
            "UNWIND $rows AS row MATCH (a:Attribute {id: row.source}) "
            "MATCH (b:Attribute {id: row.target}) CREATE (a)-[:REFERS_TO]->(b)",
            {"rows": batch},
        )


@role("reference-size", "writer")
def _reference_writer(run: Run) -> None:
    """Expected: the store is published at the reference size, and each of
    the edits after it, a node added and published, is a generation: first
    on the candidate the writer keeps open, then each as a writer of its own,
    which takes the lease, checks the head out and opens it."""
    run.setup()
    with run.writer() as context:
        with run.steps.time("reference.load"):
            _load_reference(context)
        head = run.write(context, 1)
        counts = history.row(head.id)
        nodes = REFERENCE_ENTITIES * (1 + REFERENCE_ATTRIBUTES) + 1
        relationships = REFERENCE_ENTITIES * REFERENCE_ATTRIBUTES + REFERENCE_REFERENCES
        check(
            (counts["node_count"], counts["relationship_count"])
            == (nodes, relationships),
            f"the reference store holds {counts['node_count']} nodes and "
            f"{counts['relationship_count']} relationships",
        )
        for number in range(2, REFERENCE_EDITS + 2):
            with run.steps.time("edit.open"):
                head = run.write(context, number)
    for number in range(REFERENCE_EDITS + 2, 2 * REFERENCE_EDITS + 2):
        with run.steps.time("edit.whole"), run.writer() as context:
            head = run.write(context, number)
    check(head.generation == 2 * REFERENCE_EDITS + 2, f"the last edit is {head}")
    run.outcome.update(nodes=nodes, relationships=relationships)


@role("reference-size", "reader")
def _after_the_reference_edits(run: Run) -> None:
    audit(
        run,
        operations=_names(range(1, 2 * REFERENCE_EDITS + 2)),
        generation=2 * REFERENCE_EDITS + 2,
    )


def run(args: argparse.Namespace) -> int:
    """Run the role ``args`` names and write its result; returns the exit
    status, 1 when the role raised."""
    scenario = SCENARIOS[args.scenario]
    current = Run.start(scenario, args)
    started = time.monotonic()
    error = trace = None
    try:
        with current.instrumented():
            ROLES[(scenario.name, args.role)](current)
    except BaseException as problem:
        error = f"{type(problem).__name__}: {problem}"
        trace = "".join(traceback.format_exception(problem))
    write_result(
        current.results,
        args.role,
        {
            "scenario": scenario.name,
            "role": args.role,
            "ok": error is None,
            "error": error,
            "traceback": trace,
            "outcome": current.outcome,
            "timings": current.steps.recorded,
            "seconds": round(time.monotonic() - started, 3),
            "host": socket.gethostname(),
            "store": "local" if args.dataset_root is None else "hopsfs",
            "plan": scenario.to_json(),
        },
    )
    if error is not None:
        # After the result, so that who sees the failure can read why.
        current.control.fail(error)
        print(trace, file=sys.stderr, flush=True)
        return 1
    return 0
