# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The app's graph service: a request reads one generation, a write is one
transaction that nobody sees before it is accepted, and what is served only
moves forward.

A "job" is a :func:`~auto_ontology.store.writer.writer` context on a thread of
its own, or just the lease taken by another holder. The head check is off
unless a test is about it.
"""

from __future__ import annotations

import dataclasses
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest
import relate

from auto_ontology.store import history, manifest
from auto_ontology.store import lease as leases
from auto_ontology.store.errors import (
    CandidateDiscardedError,
    CheckpointCorruptError,
    HeadMovedError,
    HistoryMissingError,
    LeaseHeldError,
    NotInitialisedError,
    ServiceStoppedError,
    UnknownCheckpointError,
)
from auto_ontology.store.files import CHECKPOINT_PREFIX, LocalFileStore
from auto_ontology.store.history import Head
from auto_ontology.store.installer import Installer
from auto_ontology.store.lineage import Lineage
from auto_ontology.store.serving import GraphService, Reading, Write
from auto_ontology.store.tests import serving_timing, support
from auto_ontology.store.writer import first_start, writer

pytestmark = pytest.mark.database

Opened = support.Opened
_service = support.service_at


def _root(lineage: Lineage) -> Path:
    return lineage.files.root


def _add(tx: Write, name: str) -> None:
    tx.write("CREATE (:Table {id: $name, name: $name})", {"name": name})


def _tables(view: Reading | Write) -> list[str]:
    rows = view.read("MATCH (t:Table) RETURN t.name AS name")
    return sorted(row["name"] for row in rows)


def _served(service: GraphService) -> list[str]:
    with service.reading() as view:
        return _tables(view)


def _entries(directory: Path) -> list[str]:
    if not directory.is_dir():
        return []
    return sorted(entry.name for entry in directory.iterdir())


def _threads(prefix: str = "graph-serving") -> list[str]:
    return sorted(
        thread.name
        for thread in threading.enumerate()
        if thread.name.startswith(prefix)
    )


def _job_publishes(lineage: Lineage, base: Path, table: str) -> Head:
    with writer(lineage, base, holder="job", wait_seconds=30, **support.QUICK) as job:
        support.add_table(job, table)
        return job.publish()


def _state(lineage: Lineage, app: Path) -> tuple[object, ...]:
    """What a refused or failed write has to leave as it was."""
    return (
        history.head("graph"),
        [(row["id"], row["state"]) for row in history.rows("graph")],
        _entries(_root(lineage)),
        _entries(app / "accepted"),
        _entries(app / "candidate"),
    )


def test_a_request_keeps_its_generation_across_a_swap_and_the_old_one_goes_after_it(
    service: GraphService, tmp_path: Path, opened: Opened
) -> None:
    accepted = tmp_path / "app" / "accepted"
    first = service.head
    with service.reading() as view:
        assert _tables(view) == []
        with service.writing("add-orders") as tx:
            _add(tx, "orders")
        assert service.head == tx.head != first

        assert view.head == first
        assert _tables(view) == []
        assert view.path == accepted / first.id
        assert _entries(accepted) == sorted([first.id, tx.head.id])
        assert len(_threads("graph-serving-reader")) == 2
        on_the_first = [db for name, _, db in opened if name == first.id]
        assert len(on_the_first) == 1 and not any(db.closed for db in on_the_first)

        with service.reading() as later:
            assert later.head == tx.head
            assert _tables(later) == ["orders"]

    assert all(db.closed for db in on_the_first)
    assert _entries(accepted) == [tx.head.id]
    assert len(_threads("graph-serving-reader")) == 1
    with pytest.raises(ServiceStoppedError):
        view.read("RETURN 1")
    assert _served(service) == ["orders"]


def test_a_generation_nobody_reads_goes_at_the_swap(
    service: GraphService, tmp_path: Path, opened: Opened
) -> None:
    first = service.head
    with service.writing("add-orders") as tx:
        _add(tx, "orders")

    assert _entries(tmp_path / "app" / "accepted") == [tx.head.id]
    assert all(db.closed for name, _, db in opened if name == first.id)
    assert len(_threads("graph-serving-reader")) == 1


def test_a_write_opens_its_candidate_twice_and_serves_the_second_handle(
    service: GraphService, opened: Opened
) -> None:
    before = len(opened)
    with service.writing("add-orders") as tx:
        _add(tx, "orders")
    assert _served(service) == ["orders"]

    # To write, and read-only once closed. The upload's download is compared
    # with the manifest and not opened.
    (candidate, _, writing), (closed, read_only, reading) = opened[before:]
    assert closed == candidate and read_only
    assert writing.closed and not reading.closed
    assert history.row(tx.head.id)["counts"]["nodes"] == {"Table": 1}


def test_a_generation_opens_its_second_reader_when_two_requests_overlap(
    service: GraphService, opened: Opened
) -> None:
    head = service.head
    busy = threading.Semaphore(0)
    release = threading.Event()

    def handles() -> int:
        return len([db for name, read_only, db in opened if name == head.id])

    def slow(db: relate.Connection) -> None:
        busy.release()
        assert release.wait(30)

    with service.reading() as view, ThreadPoolExecutor(3) as pool:
        assert _tables(view) == [] and handles() == 1
        first = pool.submit(view.call, slow)
        assert busy.acquire(timeout=30)
        assert _tables(view) == [] and handles() == 2
        # Never more than the service's readers: a third request waits.
        second = pool.submit(view.call, slow)
        assert busy.acquire(timeout=30)
        third = pool.submit(_tables, view)
        release.set()
        first.result()
        second.result()
        assert third.result() == []
    assert handles() == 2


def test_a_corrupted_upload_refuses_the_write_and_leaves_nothing_open(
    started: Lineage, tmp_path: Path, opened: Opened
) -> None:
    def flip_a_byte(checkpoint_id: str) -> None:
        directory = _root(started) / f"{CHECKPOINT_PREFIX}{checkpoint_id}"
        [shard] = (directory / "nodes").iterdir()
        content = bytearray(shard.read_bytes())
        content[len(content) // 2] ^= 0xFF
        shard.write_bytes(content)

    files = support.Hooked(LocalFileStore(_root(started)), "upload", after=flip_a_byte)
    corrupting = support.lineage_at(_root(started), files)
    with _service(corrupting, tmp_path / "app") as service:
        first = service.head
        with pytest.raises(CheckpointCorruptError, match="sha256"):
            with service.writing("add-orders") as tx:
                _add(tx, "orders")

        [refused] = files.calls
        assert history.state(refused) == history.ABANDONED
        assert history.head("graph") == service.head == first
        assert _served(service) == []
        assert _entries(tmp_path / "app" / "accepted") == [first.id]
        assert _entries(tmp_path / "app" / "candidate") == []
        assert all(db.closed for name, _, db in opened if name != first.id)
        assert len(_threads("graph-serving-reader")) == 1


def test_a_read_does_not_wait_behind_a_long_write(service: GraphService) -> None:
    # On a store of a few nodes: no read waits for the write's locks or behind
    # its transaction. What the opens and closes of a write cost a read at
    # the reference size is measured by serving_timing.
    sleep = 2.0
    in_the_body = threading.Event()

    def long_write() -> None:
        with service.writing("slow") as tx:
            _add(tx, "slow")
            in_the_body.set()
            time.sleep(sleep)

    waits = []
    with ThreadPoolExecutor(1) as pool:
        write = pool.submit(long_write)
        assert in_the_body.wait(60)
        started = time.monotonic()
        assert _served(service) == []
        waits.append(time.monotonic() - started)
        assert not write.done()
        # Through the commit, the publish, the install and the swap as well.
        while not write.done():
            started = time.monotonic()
            _served(service)
            waits.append(time.monotonic() - started)
        write.result()

    assert max(waits) < sleep / 4
    assert _served(service) == ["slow"]


def test_a_write_is_visible_to_readers_only_after_acceptance(
    started: Lineage, tmp_path: Path
) -> None:
    before = history.head("graph")
    during_the_upload: list[tuple[list[str], Head, Head]] = []

    def uploaded(checkpoint_id: str) -> None:
        during_the_upload.append(
            (_served(service), history.head("graph"), service.head)
        )

    files = support.Hooked(LocalFileStore(_root(started)), "upload", after=uploaded)
    lineage = support.lineage_at(_root(started), files)
    with _service(lineage, tmp_path / "app") as service:
        with service.writing("add-orders") as tx:
            _add(tx, "orders")
            # Its own uncommitted change is there for the write, and for
            # nobody else.
            assert _tables(tx) == ["orders"]
            assert _served(service) == []
            assert history.head("graph") == before
            assert (tx.base, tx.head, tx.published) == (before, before, False)

        assert during_the_upload == [([], before, before)]
        assert tx.published and tx.base == before
        assert tx.head == history.head("graph") == service.head
        assert tx.head.position == (before.epoch, before.generation + 1)
        row = history.row(tx.head.id)
        assert (row["operation_id"], row["publisher"]) == ("add-orders", "app")
        # Every request from now on, not only the writer's next one.
        with ThreadPoolExecutor(4) as pool:
            assert (
                list(pool.map(lambda _: _served(service), range(8))) == [["orders"]] * 8
            )
        with pytest.raises(CandidateDiscardedError):
            tx.read("RETURN 1")
        manifest.verify(
            tmp_path / "app" / "accepted" / tx.head.id, tx.head.manifest_digest
        )


def test_a_body_that_raises_leaves_head_accepted_and_candidate_as_they_were(
    service: GraphService, started: Lineage, tmp_path: Path
) -> None:
    before = _state(started, tmp_path / "app")

    with pytest.raises(RuntimeError, match="boom"):
        with service.writing("fails") as tx:
            _add(tx, "never")
            assert _tables(tx) == ["never"]
            raise RuntimeError("boom")

    assert _state(started, tmp_path / "app") == before
    assert before[-1] == []
    assert not tx.published
    assert service.head == before[0]
    assert _served(service) == []
    # The lease was given back, and the next write starts from the head.
    with service.writing("next") as tx:
        assert _tables(tx) == []
        _add(tx, "kept")
    assert _served(service) == ["kept"]


def test_a_failed_statement_fails_the_write_even_when_the_body_goes_on(
    service: GraphService, started: Lineage, tmp_path: Path
) -> None:
    before = _state(started, tmp_path / "app")

    with pytest.raises(relate.Error, match="rollback required"):
        with service.writing("doomed") as tx:
            _add(tx, "before-the-failure")
            with pytest.raises(relate.Error):
                tx.write("RETURN 1 / 0")

    assert _state(started, tmp_path / "app") == before
    assert _served(service) == []


def test_a_write_that_changes_nothing_publishes_nothing(
    service: GraphService, started: Lineage, tmp_path: Path
) -> None:
    before = _state(started, tmp_path / "app")

    with service.writing("only-reads") as tx:
        assert _tables(tx) == []
        tx.write("MATCH (t:Table {id: 'absent'}) SET t.name = 'renamed'")
    assert (tx.published, tx.head) == (False, before[0])
    assert "publish" not in tx.steps

    with service.writing("empty") as tx:
        pass
    assert not tx.published
    assert _state(started, tmp_path / "app") == before

    with service.writing("a-change") as tx:
        _add(tx, "orders")
    assert tx.published


def test_a_write_while_a_job_holds_the_lease_is_refused_within_the_deadline(
    service: GraphService, started: Lineage, tmp_path: Path
) -> None:
    before = _state(started, tmp_path / "app")
    job = leases.acquire(holder="compile#7")
    try:
        started_at = time.monotonic()
        with pytest.raises(LeaseHeldError) as refused:
            with service.writing("refused", deadline_seconds=0.5):
                pytest.fail("the body ran without the lease")
        waited = time.monotonic() - started_at
    finally:
        job.release()

    assert 0.5 <= waited < 5
    assert refused.value.holder == "compile#7"
    assert 0 < refused.value.retry_after <= leases.LEASE_SECONDS
    assert _state(started, tmp_path / "app") == before
    assert service.head == before[0]

    with service.writing("after-the-job") as tx:
        _add(tx, "orders")
    assert _served(service) == ["orders"]


def test_writes_take_turns_and_one_that_waits_past_its_deadline_is_refused(
    service: GraphService,
) -> None:
    in_the_body = threading.Event()
    resume = threading.Event()

    def first() -> Write:
        with service.writing("first") as tx:
            _add(tx, "first")
            in_the_body.set()
            assert resume.wait(60)
        return tx

    def second() -> Write:
        with service.writing("second") as tx:
            assert _tables(tx) == ["first"]
            _add(tx, "second")
        return tx

    with ThreadPoolExecutor(2) as pool:
        one = pool.submit(first)
        assert in_the_body.wait(60)
        with pytest.raises(LeaseHeldError) as refused:
            with service.writing("impatient", deadline_seconds=0.2):
                pytest.fail("two writes at once")
        assert (refused.value.holder, refused.value.retry_after) == ("app", None)

        two = pool.submit(second)
        time.sleep(0.3)
        assert not two.done()
        resume.set()
        assert two.result(60).base == one.result(60).head

    assert _served(service) == ["first", "second"]


def test_a_write_starts_from_what_a_job_published_meanwhile(
    service: GraphService, started: Lineage, tmp_path: Path
) -> None:
    published = _job_publishes(started, tmp_path / "job", "from-the-job")
    assert service.head != published

    with service.writing("on-top") as tx:
        assert tx.base == published
        assert service.head == published
        assert _tables(tx) == ["from-the-job"]
        _add(tx, "from-the-app")

    assert tx.head.generation == published.generation + 1
    assert _served(service) == ["from-the-app", "from-the-job"]


def test_the_head_check_serves_what_a_job_publishes_and_never_an_older_generation(
    started: Lineage, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    accepted = tmp_path / "app" / "accepted"
    with _service(started, tmp_path / "app", follow_seconds=0.05) as service:
        first = service.head
        with ThreadPoolExecutor(1) as pool:
            job = pool.submit(_job_publishes, started, tmp_path / "job", "from-a-job")
            published = job.result(60)
        support.wait_for(lambda: service.head == published)
        assert _served(service) == ["from-a-job"]
        # The swap serves the new head first and then retires the old
        # generation, deleting its directory (GraphService._serve).
        support.wait_for(lambda: _entries(accepted) == [published.id])

        # A head check that is answered with an older head.
        monkeypatch.setattr(history, "head", lambda store: first)
        assert service.catch_up() == published
        time.sleep(0.3)
        assert service.head == published
        assert _entries(accepted) == [published.id]
        assert _served(service) == ["from-a-job"]
        with pytest.raises(HeadMovedError):
            with service.writing("on-a-history-taken-back"):
                pytest.fail("the body ran on a head the history no longer has")


@pytest.mark.parametrize("failing", ["install", "swap"])
def test_an_edit_accepted_and_then_not_installed_stands_and_the_head_check_serves_it(
    started: Lineage, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failing: str
) -> None:
    owner, name = {
        "install": (Installer, "install_local"),
        "swap": (GraphService, "_serve"),
    }[failing]
    real = getattr(owner, name)
    failed = []

    def fails_once(*args: Any) -> Any:
        if not failed:
            failed.append(name)
            raise OSError("injected")
        return real(*args)

    monkeypatch.setattr(owner, name, fails_once)
    files = support.Hooked(LocalFileStore(_root(started)), "fetch")
    lineage = support.lineage_at(_root(started), files)

    with _service(lineage, tmp_path / "app", follow_seconds=0.05) as service:
        assert len(files.calls) == 1
        with service.writing("stands") as tx:
            _add(tx, "stands")

        assert failed == [name]
        assert tx.published
        assert history.head("graph") == tx.head
        support.wait_for(lambda: service.head == tx.head)
        assert _served(service) == ["stands"]
        assert _entries(tmp_path / "app" / "candidate") == []
        assert _entries(tmp_path / "app" / "accepted") == [tx.head.id]
        # A generation whose install failed is downloaded by the head check;
        # one that was installed and not served is only opened.
        downloads = files.calls[1:]
        assert downloads == ([tx.head.id] if failing == "install" else [])

        with service.writing("next") as tx:
            assert _tables(tx) == ["stands"]


def test_stop_leaves_no_thread_and_no_open_handle(
    started: Lineage, tmp_path: Path, opened: Opened
) -> None:
    app = tmp_path / "app"
    service = _service(started, app, follow_seconds=0.05)
    service.start()
    with pytest.raises(RuntimeError, match="running already"):
        service.start()

    with service.reading() as pinned:
        with service.writing("kept") as tx:
            _add(tx, "kept")
        service.stop()
        with pytest.raises(ServiceStoppedError):
            pinned.read("RETURN 1")

    assert _threads() == [] and _threads("pipeline-lease") == []
    assert opened and all(db.closed for _, _, db in opened)
    for refused in (service.reading, service.writing, service.catch_up):
        with pytest.raises(ServiceStoppedError):
            with refused():
                pass
    with pytest.raises(ServiceStoppedError):
        service.head
    service.stop()

    with _service(started, app) as second:
        assert second.head == tx.head
        assert _served(second) == ["kept"]
        with second.writing("more") as more:
            _add(more, "more")
    assert _threads() == []
    assert all(db.closed for _, _, db in opened)

    # The one that was stopped starts again, on what the other published.
    assert service.start() == more.head
    assert _served(service) == ["kept", "more"]
    # A request that outlives a stop and a start releases nothing of the
    # service that runs now, which serves the same generation.
    with service.reading() as outliving:
        service.stop()
        service.start()
    with pytest.raises(ServiceStoppedError):
        outliving.read("RETURN 1")
    with service.writing("after-the-restart") as tx:
        _add(tx, "last")
    assert _served(service) == ["kept", "last", "more"]
    service.stop()
    assert _threads() == []
    assert all(db.closed for _, _, db in opened)


def test_listeners_hear_each_new_generation_once_and_in_order(
    started: Lineage, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    heard: list[tuple[str, Head]] = []
    with _service(started, tmp_path / "app") as service:
        first = service.head

        def failing(head: Head) -> None:
            raise RuntimeError("a listener failed")

        service.on_served(failing)
        stop = service.on_served(lambda head: heard.append(("first", head)))
        service.on_served(lambda head: heard.append(("second", head)))

        with service.writing("one") as tx:
            _add(tx, "one")
        # Heard before the write returned, after the generation was served.
        assert heard == [("first", tx.head), ("second", tx.head)]
        assert any("listener" in record.msg for record in caplog.records)

        heard.clear()
        with service.writing("nothing"):
            pass
        with service.reading():
            pass
        assert heard == []

        published = _job_publishes(started, tmp_path / "job", "from-a-job")
        assert service.catch_up() == published
        assert service.catch_up() == published
        assert heard == [("first", published), ("second", published)]

        heard.clear()
        stop()
        stop()
        with service.writing("two") as tx:
            _add(tx, "two")
        assert heard == [("second", tx.head)]

    # Not for the generation a start serves.
    heard.clear()
    with _service(started, tmp_path / "app") as again:
        again.on_served(lambda head: heard.append(("again", head)))
        assert again.head == tx.head != first
    assert heard == []


def test_a_listener_hears_what_a_write_served_before_it_failed(
    service: GraphService, started: Lineage, tmp_path: Path
) -> None:
    heard: list[Head] = []
    service.on_served(heard.append)
    published = _job_publishes(started, tmp_path / "job", "from-a-job")

    with pytest.raises(RuntimeError, match="boom"):
        with service.writing("fails"):
            raise RuntimeError("boom")

    assert heard == [published] == [service.head]


def test_a_loan_keeps_the_directory_and_not_the_handles(
    service: GraphService, tmp_path: Path, opened: Opened
) -> None:
    accepted = tmp_path / "app" / "accepted"
    first = service.head

    with service.lend() as loan, service.lend() as again:
        assert loan == again
        assert (loan.head, loan.path) == (first, accepted / first.id)
        with service.writing("next") as tx:
            _add(tx, "next")
        on_the_first = [db for name, _, db in opened if name == first.id]
        assert on_the_first and all(db.closed for db in on_the_first)
        assert _entries(accepted) == sorted([first.id, tx.head.id])
        # What another process does with the directory.
        assert support.tables(loan.path) == []
        assert _served(service) == ["next"]

    assert _entries(accepted) == [tx.head.id]
    with service.lend() as current:
        assert current.head == tx.head
    assert _entries(accepted) == [tx.head.id]

    service.stop()
    with pytest.raises(ServiceStoppedError):
        with service.lend():
            pytest.fail("lent a generation of a service that is not running")


def test_reads_and_a_write_from_many_threads_at_once(service: GraphService) -> None:
    with service.writing("seed") as seed:
        for number in range(5):
            _add(seed, f"seed-{number}")

    def thread_name(db: relate.Connection) -> str:
        return threading.current_thread().name

    def read(_: int) -> tuple[set[str], int]:
        with service.reading() as view:
            names = {view.call(thread_name) for _ in range(10)}
            return names, len(_tables(view))

    def add(number: int) -> str:
        _add(tx, f"t{number:02d}")
        return tx.call(thread_name)

    with service.reading() as shared, ThreadPoolExecutor(24) as pool:
        with service.writing("many-threads") as tx:
            reads = [pool.submit(read, number) for number in range(64)]
            on_one_view = [pool.submit(_tables, shared) for _ in range(64)]
            writers = set(pool.map(add, range(40)))
            assert len(_tables(tx)) == 45
            # relate's own rule, which the owner threads are there for.
            connection = tx.call(lambda db: db)
            with pytest.raises(relate.ProgrammingError, match="thread"):
                connection.execute("RETURN 1")
        results = [done.result(60) for done in reads]
        assert {len(done.result(60)) for done in on_one_view} == {5}

    assert writers == {"graph-serving-writer"}
    assert {count for _, count in results} <= {5, 45}
    readers = set().union(*(names for names, _ in results))
    assert readers == {"graph-serving-reader-0", "graph-serving-reader-1"}
    assert len(_served(service)) == 45


def _nothing(lineage: Lineage) -> Lineage:
    return lineage


def _lose_the_history(lineage: Lineage) -> Lineage:
    from auto_ontology.dal import schema as s
    from auto_ontology.dal.session import store

    store().query_write(s.ontology_checkpoint.delete())
    return lineage


def _corrupt_the_head(lineage: Lineage) -> Lineage:
    head = history.head("graph")
    checkpoint = _root(lineage) / f"{CHECKPOINT_PREFIX}{head.id}"
    document, _ = manifest.read(checkpoint)
    largest = checkpoint / max(document.files, key=lambda entry: entry.length).name
    largest.write_bytes(bytes(byte ^ 0xFF for byte in largest.read_bytes()))
    return lineage


def _another_graph_model(lineage: Lineage) -> Lineage:
    return dataclasses.replace(lineage, model=lineage.model - 1)


@pytest.mark.parametrize(
    ("fixture", "damage", "error"),
    [
        ("lineage", _nothing, NotInitialisedError),
        ("started", _lose_the_history, HistoryMissingError),
        ("started", _corrupt_the_head, CheckpointCorruptError),
        ("started", _another_graph_model, UnknownCheckpointError),
    ],
)
def test_a_start_that_is_refused_raises_the_librarys_error_and_leaves_nothing(
    request: pytest.FixtureRequest,
    tmp_path: Path,
    opened: Opened,
    fixture: str,
    damage: Callable[[Lineage], Lineage],
    error: type[Exception],
) -> None:
    lineage = damage(request.getfixturevalue(fixture))
    service = _service(lineage, tmp_path / "app")

    with pytest.raises(error) as refused:
        service.start()

    assert type(refused.value) is error
    assert _threads() == []
    assert all(db.closed for _, _, db in opened)
    assert _entries(tmp_path / "app" / "accepted") == []
    with pytest.raises(ServiceStoppedError):
        with service.reading():
            pass
    service.stop()


def test_a_service_refused_at_generation_zero_starts_after_the_first_start(
    lineage: Lineage, tmp_path: Path
) -> None:
    service = _service(lineage, tmp_path / "app")
    with pytest.raises(NotInitialisedError):
        service.start()

    head = first_start(lineage, tmp_path / "first", support.schema, **support.QUICK)
    try:
        assert service.start() == head
        assert _served(service) == []
    finally:
        service.stop()


def test_start_sets_the_load_threads_unless_they_are_set(
    started: Lineage, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os

    monkeypatch.delenv("RELATE_LOAD_THREADS", raising=False)
    with _service(started, tmp_path / "app"):
        assert os.environ["RELATE_LOAD_THREADS"] == "1"

    monkeypatch.setenv("RELATE_LOAD_THREADS", "4")
    with _service(started, tmp_path / "other"):
        assert os.environ["RELATE_LOAD_THREADS"] == "4"


def test_what_an_earlier_process_left_under_the_base_is_cleared_at_the_start(
    started: Lineage, tmp_path: Path
) -> None:
    app = tmp_path / "app"
    with _service(started, app) as service:
        first = service.head
    # Killed between two writes: an older generation installed, a candidate.
    published = _job_publishes(started, tmp_path / "job", "orders")
    leftover = app / "candidate" / "left-by-a-killed-process"
    leftover.mkdir(parents=True)
    assert _entries(app / "accepted") == [first.id]

    with _service(started, app) as service:
        assert service.head == published
        assert _entries(app / "accepted") == [published.id]
        assert _entries(app / "candidate") == []


def test_the_timing_report_has_every_step_of_a_write(service: GraphService) -> None:
    with serving_timing.reads_meanwhile(service) as waits:
        samples = serving_timing.measure(service, edits=2)

    assert set(samples) == set(serving_timing.STEPS)
    assert {len(values) for values in samples.values()} == {2}
    report = serving_timing.report(samples)
    assert all(label in report for label in serving_timing.STEPS.values())
    assert waits and "during" in serving_timing.report_reads("during", waits)
