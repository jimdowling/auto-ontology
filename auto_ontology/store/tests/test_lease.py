# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The lease fences: by token, and by the database's clock."""

from __future__ import annotations

import threading
import time
from datetime import datetime

import pytest

from auto_ontology.dal import schema as s
from auto_ontology.dal.session import store, write_transaction
from auto_ontology.store import _db, history
from auto_ontology.store import lease as leases
from auto_ontology.store.errors import LeaseHeldError, LeaseLostError
from auto_ontology.store.lineage import Counts
from auto_ontology.store.tests import support

pytestmark = [pytest.mark.database, pytest.mark.usefixtures("clean_history")]

EMPTY = Counts({}, {}, 0, 0)


def _expire() -> None:
    """Let the database's clock pass the lease's expiry, without waiting."""
    store().query_write(s.job_lease.update().values(expires_at=_db.after(-5)))


def _locked_check(lease: leases.Lease) -> None:
    with write_transaction():
        lease.lock()


def test_a_live_lease_refuses_a_second_acquisition_under_the_same_holder() -> None:
    first = leases.acquire(holder="ingest#1@pod")
    assert leases.try_acquire(leases.PIPELINE_LEASE, "ingest#1@pod") is None
    _locked_check(first)


def test_two_acquisitions_have_two_tokens_and_the_first_cannot_accept() -> None:
    base = history.head("graph")
    first = leases.acquire(holder="ingest#1@pod")
    history.register(first, "graph", "upload-1", parent=base)
    _expire()

    second = leases.acquire(holder="ingest#1@pod")
    assert second.token != first.token

    with pytest.raises(LeaseLostError):
        history.accept(
            first,
            "graph",
            "upload-1",
            expected=base,
            manifest_digest="0" * 64,
            counts=EMPTY,
        )
    assert first.lost
    assert history.head("graph") == base
    assert history.state("upload-1") == history.UPLOADING
    _locked_check(second)


def test_renewing_an_expired_token_fails_and_marks_the_lease_lost() -> None:
    lease = leases.acquire(holder="compile#2@pod", ttl_seconds=30)
    assert lease.renew()
    _expire()

    assert not lease.renew()
    assert lease.lost
    with pytest.raises(LeaseLostError):
        lease.check()
    # Nobody took it over: the row is still this token's, and still dead.
    with pytest.raises(LeaseLostError):
        _locked_check(lease)


def test_a_failed_renewal_refuses_later_accepts_and_marks() -> None:
    base = history.head("graph")
    lease = leases.acquire(holder="reset#3@pod")
    history.register(lease, "graph", "upload-1", parent=base)
    _expire()
    assert not lease.renew()
    # The holder knows it lost, even if the row came to look live again.
    store().query_write(s.job_lease.update().values(expires_at=_db.after(60)))

    with pytest.raises(LeaseLostError):
        history.accept(
            lease,
            "graph",
            "upload-1",
            expected=base,
            manifest_digest="0" * 64,
            counts=EMPTY,
        )
    with pytest.raises(LeaseLostError):
        history.mark(lease, "graph", lambda accepted, now: [])
    with pytest.raises(LeaseLostError):
        history.register(lease, "graph", "upload-2", parent=base)
    assert history.head("graph") == base


def test_a_renewal_the_database_did_not_answer_is_tried_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    renew = leases.Lease.renew
    attempts: list[bool] = []

    def unanswered_once(lease: leases.Lease) -> bool:
        attempts.append(True)
        if len(attempts) == 1:
            raise ConnectionError("no answer")
        return renew(lease)

    monkeypatch.setattr(leases.Lease, "renew", unanswered_once)
    with leases.held(ttl_seconds=30, renew_seconds=0.2, poll_seconds=0.05) as lease:
        support.wait_for(lambda: len(attempts) >= 3, seconds=10)
        assert not lease.lost
        _locked_check(lease)


def test_renewal_and_release_are_by_token_only() -> None:
    stale = leases.acquire(holder="ingest#1@pod")
    _expire()
    current = leases.acquire(holder="ingest#1@pod")

    assert not stale.renew()
    stale.release()
    _locked_check(current)
    assert current.renew()

    current.release()
    assert current.lost
    with pytest.raises(LeaseLostError):
        _locked_check(current)


def test_no_lease_statement_carries_a_time_from_the_process() -> None:
    from sqlalchemy import event

    from auto_ontology.dal.session import get_engine

    seen: list[tuple[str, object]] = []

    def record(conn, cursor, statement, parameters, context, executemany) -> None:
        seen.append((statement, parameters))

    event.listen(get_engine(), "before_cursor_execute", record)
    try:
        lease = leases.acquire(holder="compile#2@pod")
        assert lease.renew()
        _locked_check(lease)
        with pytest.raises(LeaseHeldError):
            leases.acquire(holder="other#9@pod")
        lease.release()
        leases.acquire(holder="other#9@pod").release()
    finally:
        event.remove(get_engine(), "before_cursor_execute", record)

    on_the_lease = [entry for entry in seen if "job_lease" in entry[0]]
    assert len(on_the_lease) >= 6
    for statement, parameters in on_the_lease:
        values = parameters.values() if isinstance(parameters, dict) else parameters
        assert not any(isinstance(value, datetime) for value in values or ())
        if "expires_at" in statement:
            assert "UTC_TIMESTAMP(6)" in statement


def test_the_wait_error_names_the_holder_and_its_expiry() -> None:
    leases.acquire(holder="compile#2@pod-a", ttl_seconds=60)
    started = time.monotonic()
    with pytest.raises(LeaseHeldError) as refused:
        leases.acquire(holder="ingest#3@pod-b", wait_seconds=0.3, poll_seconds=0.05)

    assert time.monotonic() - started >= 0.3
    assert refused.value.holder == "compile#2@pod-a"
    assert "compile#2@pod-a" in str(refused.value)
    assert 50 < refused.value.retry_after <= 60
    row = store().query_read(s.job_lease.select())[0]
    assert refused.value.expires_at == row["expires_at"]


def test_a_waiter_gets_the_lease_when_it_is_released() -> None:
    first = leases.acquire(holder="compile#2@pod")
    threading.Timer(0.3, first.release).start()
    second = leases.acquire(holder="ingest#3@pod", wait_seconds=10, poll_seconds=0.05)
    assert second.token != first.token
    _locked_check(second)


def test_held_renews_in_the_background_and_releases() -> None:
    with leases.held(ttl_seconds=1.0, renew_seconds=0.2, **support.QUICK) as lease:
        time.sleep(1.6)
        _locked_check(lease)
        assert not lease.lost
    assert leases.try_acquire(leases.PIPELINE_LEASE, "next#1@pod") is not None


def test_a_holder_that_stops_renewing_is_fenced_after_its_time_to_live() -> None:
    with leases.held(**support.STALLED) as lease:
        time.sleep(support.STALLED["ttl_seconds"] + 0.2)
        taken = leases.try_acquire(leases.PIPELINE_LEASE, "next#1@pod")
        assert taken is not None
        with pytest.raises(LeaseLostError):
            _locked_check(lease)
    # The stalled holder's release left the new holder's row alone.
    _locked_check(taken)


def test_confirm_is_a_locked_check_of_its_own_and_fails_after_a_takeover() -> None:
    first = leases.acquire(holder="app")
    first.confirm()
    _expire()
    second = leases.acquire(holder="resolve#3@job")

    with pytest.raises(LeaseLostError):
        first.confirm()
    assert first.lost
    second.confirm()
