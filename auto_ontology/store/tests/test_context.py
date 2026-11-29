# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The graph data-access code reaches: bound as a reading request, as a
writing request or as a job, and not at all.

The two helpers below are what a data-access function looks like: they know
:func:`graph` and :func:`graph_transaction`, and nothing of who bound them.
"""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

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
