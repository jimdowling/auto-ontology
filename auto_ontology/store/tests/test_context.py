# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The graph data-access code reaches: bound as a reading request, as a
writing request or as a job, and not at all.

The two helpers below are what a data-access function looks like: they know
:func:`graph` and :func:`graph_transaction`, and nothing of who bound them.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest
import relate

from auto_ontology.store import context, history
from auto_ontology.store.checkout import checkout
from auto_ontology.store.context import (
    GraphNotBoundError,
    GraphReadOnlyError,
    graph,
    graph_transaction,
)
from auto_ontology.store.errors import CandidateDiscardedError, ServiceStoppedError
from auto_ontology.store.lineage import Lineage
from auto_ontology.store.serving import GraphService
from auto_ontology.store.tests import support
from auto_ontology.store.writer import writer


def _add(name: str) -> None:
    graph().write("CREATE (:Table {id: $name, name: $name})", {"name": name})


def _names() -> list[str]:
    rows = graph().read("MATCH (t:Table) RETURN t.name AS name")
    return sorted(row["name"] for row in rows)


def _add_two(first: str, second: str) -> None:
    with graph_transaction():
        _add(first)
        _add(second)


def test_without_a_binding_the_error_names_the_three() -> None:
    with pytest.raises(GraphNotBoundError) as refused:
        graph()
    for binding in (
        "reading(service)",
        "writing(service)",
        "job(writer, kind)",
        "carry()",
    ):
        assert binding in str(refused.value)

    with pytest.raises(GraphNotBoundError):
        with graph_transaction():
            pytest.fail("a transaction on no graph")


@pytest.mark.database
def test_a_reading_request_reads_one_generation_and_cannot_write(
    service: GraphService,
) -> None:
    with context.reading(service) as view:
        assert _names() == []
        with service.writing("meanwhile") as meanwhile:
            meanwhile.write("CREATE (:Table {id: 'orders', name: 'orders'})")
        assert service.head == meanwhile.head != view.head
        assert _names() == []

        with pytest.raises(GraphReadOnlyError, match=r"opened with writing\(\)"):
            _add("refused")
        with pytest.raises(GraphReadOnlyError, match=r"opened with writing\(\)"):
            with graph_transaction():
                pytest.fail("a transaction in a request that reads")
        # relate refuses what gets past the binding's own check.
        with pytest.raises(relate.OperationalError, match="read-only"):
            graph().read("CREATE (:Table {id: 'smuggled', name: 'smuggled'})")

    with pytest.raises(GraphNotBoundError):
        graph()
    with context.reading(service):
        assert _names() == ["orders"]


@pytest.mark.database
def test_a_writing_request_is_one_transaction_that_blocks_join(
    service: GraphService,
) -> None:
    before = service.head
    with context.writing(service, "request-1") as tx:
        _add("by-itself")
        _add_two("first", "second")
        with graph_transaction():
            _add_two("third", "fourth")
            # Reads are the transaction's too.
            assert len(_names()) == 5
        # A block that ended has committed nothing: the request is the unit.
        assert history.head("graph") == before
        with service.reading() as accepted:
            assert accepted.read("MATCH (t:Table) RETURN count(t) AS n") == [{"n": 0}]

        # An error that leaves a block and not the request undoes nothing.
        with pytest.raises(RuntimeError, match="caught"):
            with graph_transaction():
                _add("kept")
                raise RuntimeError("caught")
        assert len(_names()) == 6

        # A request that reads, opened inside, is bound for its own length.
        with context.reading(service):
            assert _names() == []
            with pytest.raises(GraphReadOnlyError):
                _add("refused")
        assert len(_names()) == 6

    with pytest.raises(GraphNotBoundError):
        graph()
    assert tx.published and tx.head == service.head
    assert history.row(tx.head.id)["operation_id"] == "request-1"
    with context.reading(service):
        assert _names() == ["by-itself", "first", "fourth", "kept", "second", "third"]


@pytest.mark.database
def test_a_writing_request_that_raises_publishes_nothing_and_is_unbound(
    service: GraphService,
) -> None:
    before = history.head("graph")

    with pytest.raises(RuntimeError, match="boom"):
        with context.writing(service, "fails") as tx:
            _add_two("never", "seen")
            raise RuntimeError("boom")

    with pytest.raises(GraphNotBoundError):
        graph()
    assert not tx.published
    assert history.head("graph") == service.head == before
    with context.reading(service):
        assert _names() == []


@pytest.mark.database
def test_a_job_commits_each_statement_by_itself_and_each_transaction_as_one(
    started: Lineage, tmp_path: Path
) -> None:
    with writer(started, tmp_path / "job", **support.QUICK) as job:
        with context.job(job, "ingest") as bound:
            assert bound is job
            _add("by-itself")
            with pytest.raises(RuntimeError, match="boom"):
                with graph_transaction():
                    _add("rolled-back")
                    assert _names() == ["by-itself", "rolled-back"]
                    raise RuntimeError("boom")
            # The statement before the block had committed by itself.
            assert _names() == ["by-itself"]

            with graph_transaction():
                _add("outer")
                _add_two("first", "second")
            assert _names() == ["by-itself", "first", "outer", "second"]

            # The outermost block is the unit: an error that leaves it takes
            # the blocks that joined it along, whether they had ended or not.
            with pytest.raises(relate.Error):
                with graph_transaction():
                    _add_two("third", "fourth")
                    with graph_transaction():
                        _add("fifth")
                        graph().write("RETURN 1 / 0")
            assert _names() == ["by-itself", "first", "outer", "second"]

            # The binding follows the writer through a publish.
            head = job.publish("job-1")
            _add("after-the-publish")
            assert len(_names()) == 5

        with pytest.raises(GraphNotBoundError):
            graph()
        assert job.execute("MATCH (t:Table) RETURN count(t) AS n") == [{"n": 5}]

    assert history.head("graph") == head
    copy = checkout(started, tmp_path / "copy")
    assert support.tables(copy.path) == ["by-itself", "first", "outer", "second"]


@pytest.mark.database
def test_a_thread_the_caller_starts_is_given_the_binding_by_carry(
    service: GraphService,
) -> None:
    with ThreadPoolExecutor(4) as pool:
        with context.writing(service, "threads"):
            list(pool.map(context.carry(_add), [f"t{n}" for n in range(8)]))
            _add("from-the-request")
            # Their statements are the request's transaction.
            assert len(pool.submit(context.carry(_names)).result(60)) == 9
            carried_past_the_request = context.carry(_names)

        with context.reading(service):
            reads = [pool.submit(context.carry(_names)) for _ in range(8)]
            assert {len(read.result(60)) for read in reads} == {9}
            with pytest.raises(GraphReadOnlyError):
                pool.submit(context.carry(_add), "refused").result(60)
            carried_past_the_reading = context.carry(_names)

        # Carried from where nothing is bound, it binds nothing.
        with pytest.raises(GraphNotBoundError):
            pool.submit(context.carry(_names)).result(60)
        # A binding does not outlive the block it was carried from.
        with pytest.raises(CandidateDiscardedError):
            pool.submit(carried_past_the_request).result(60)
        with pytest.raises(ServiceStoppedError):
            pool.submit(carried_past_the_reading).result(60)


@pytest.mark.database
def test_carried_work_of_a_job_waits_for_the_transaction_that_holds_the_candidate(
    started: Lineage, tmp_path: Path
) -> None:
    with (
        writer(started, tmp_path / "job", **support.QUICK) as job,
        context.job(job, "ingest"),
    ):
        with ThreadPoolExecutor(1) as pool:
            with graph_transaction():
                _add("orders")
                other = pool.submit(context.carry(_names))
                time.sleep(0.2)
                assert not other.done()
                _add("customers")
            assert other.result(10) == ["customers", "orders"]
            assert pool.submit(context.carry(_add_two), "a", "b").result(10) is None
        assert len(_names()) == 4


class _View:
    """A pinned generation, as a request's dependency holds one, that has the
    tables ``names``."""

    def __init__(self, *names: str, head: history.Head | None = None) -> None:
        self.names = names
        self.head = head

    def read(
        self, query: str, parameters: dict[str, Any] | None = None
    ) -> list[dict[str, Any]]:
        return [{"name": name} for name in self.names]


def _closed_store(path: Path, *names: str) -> Path:
    db = relate.connect(str(path))
    for name in names:
        db.execute("CREATE (:Table {id: $name, name: $name})", {"name": name})
    db.close()
    return path


def test_the_refusals_are_counted_by_cause() -> None:
    before = context.refusals()

    with pytest.raises(GraphNotBoundError):
        graph()
    with pytest.raises(GraphNotBoundError):
        context.after_commit(lambda: None)
    with context.bound_reading(_View("orders")):
        assert _names() == ["orders"]
        for refused in (
            lambda: _add("refused"),
            lambda: context.after_commit(lambda: None),
            context.origin,
        ):
            with pytest.raises(GraphReadOnlyError):
                refused()

    after = context.refusals()
    assert (after.unbound - before.unbound, after.read_only - before.read_only) == (
        2,
        3,
    )
    assert after.total - before.total == 5


def test_a_reading_bound_from_outside_is_bound_for_the_block_only() -> None:
    view = _View("orders", "customers")
    with context.bound_reading(view) as bound:
        assert bound is view
        assert _names() == ["customers", "orders"]
        with ThreadPoolExecutor(1) as pool:
            assert pool.submit(context.carry(_names)).result(10) == [
                "customers",
                "orders",
            ]
    with pytest.raises(GraphNotBoundError):
        graph()


def test_a_reading_names_the_generation_it_reads() -> None:
    head = history.Head("checkpoint-1", 3, 1, "digest")
    assert context.bound_head() is None

    with context.bound_reading(_View("orders", head=head)):
        assert context.bound_head() == head
        with ThreadPoolExecutor(1) as pool:
            assert pool.submit(context.carry(context.bound_head)).result(10) == head

    assert context.bound_head() is None


def test_a_snapshot_this_process_opens_is_bound_read_only_until_the_block_ends(
    tmp_path: Path, opened: support.Opened
) -> None:
    path = _closed_store(tmp_path / "generation", "orders")
    before = len(opened)

    with context.reading_snapshot(path) as snapshot:
        assert _names() == ["orders"]
        assert snapshot.path == path
        with pytest.raises(GraphReadOnlyError):
            _add("refused")
        with pytest.raises(relate.OperationalError, match="read-only"):
            graph().read("CREATE (:Table {id: 'smuggled', name: 'smuggled'})")
        with ThreadPoolExecutor(2) as pool:
            reads = [pool.submit(context.carry(_names)) for _ in range(4)]
            assert {tuple(read.result(10)) for read in reads} == {("orders",)}

    with pytest.raises(GraphNotBoundError):
        graph()
    assert [(name, read_only) for name, read_only, _ in opened[before:]] == [
        ("generation", True)
    ]
    assert all(db.closed for _, _, db in opened)
    with pytest.raises(ServiceStoppedError):
        snapshot.read("RETURN 1")

    with pytest.raises(relate.OperationalError, match="existing database"):
        with context.reading_snapshot(tmp_path / "missing"):
            pytest.fail("bound a store that did not open")
    assert not [
        thread for thread in threading.enumerate() if thread.name.startswith("snapshot")
    ]


@pytest.mark.database
def test_a_job_runs_an_effect_at_once(started: Lineage, tmp_path: Path) -> None:
    seen: list[list[str]] = []
    with (
        writer(started, tmp_path / "job", **support.QUICK) as job,
        context.job(job, "ingest"),
    ):
        _add("orders")
        context.after_commit(lambda: seen.append(_names()))
        assert seen == [["orders"]]
        with pytest.raises(RuntimeError, match="raised"):
            context.after_commit(_raise)


def _raise() -> None:
    raise RuntimeError("raised")


@pytest.mark.database
def test_a_writing_request_runs_its_effects_after_acceptance_on_what_was_accepted(
    service: GraphService, caplog: pytest.LogCaptureFixture
) -> None:
    seen: list[tuple[str, object]] = []

    def effect(label: str) -> Callable[[], None]:
        return lambda: seen.append((label, (service.head, _names())))

    with context.writing(service, "with-effects") as tx:
        _add("orders")
        context.after_commit(effect("first"))
        with ThreadPoolExecutor(1) as pool:
            pool.submit(context.carry(context.after_commit), _raise).result(10)
        context.after_commit(effect("second"))
        # A writing effect is refused, and the refusal does not stop the rest.
        context.after_commit(lambda: _add("written-by-an-effect"))
        context.after_commit(effect("third"))
        assert seen == []

    assert tx.published
    accepted = (tx.head, ["orders"])
    assert seen == [("first", accepted), ("second", accepted), ("third", accepted)]
    failures = [r for r in caplog.records if "effect of an accepted write" in r.msg]
    assert [r.exc_info[0] for r in failures] == [RuntimeError, GraphReadOnlyError]

    seen.clear()
    with pytest.raises(RuntimeError, match="raised"):
        with context.writing(service, "fails"):
            _add("never")
            context.after_commit(effect("dropped"))
            _raise()
    assert seen == []


@pytest.mark.database
def test_a_write_bound_from_outside_leaves_its_effects_to_the_caller(
    service: GraphService,
) -> None:
    seen: list[list[str]] = []
    with service.writing("from-outside") as tx:
        with context.bound_write(tx, by="alice") as effects:
            _add("orders")
            assert context.origin().by == "alice"
            assert context.origin().gen == "from-outside"
            context.after_commit(lambda: seen.append(_names()))
        with pytest.raises(GraphNotBoundError):
            graph()
    assert tx.published and seen == []

    effects.run(service)
    effects.run(service)
    assert seen == [["orders"]]
