# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The lease that makes one process at a time the writer of the ontology's stores.

One row of ``job_lease`` per lease name. An acquisition writes a token of its
own and an expiry; the holder renews the expiry from a background thread and
gives the lease up when done. A holder killed with its pod stops renewing, and
the next acquisition takes the row over once it has expired.

The lease fences: an acquisition is known by its token, never by who made it,
and every time is the database's. A holder that stalled past its expiry finds
its token dead when it resumes, whatever its own clock says, and everything
that changes the history locks the row and checks the token first
(:meth:`Lease.lock`). The row is kept when the lease is given up, so there is
always a row to lock. The lease is not an NDB transaction held open: those time
out long before a compile finishes.
"""

from __future__ import annotations

import logging
import os
import socket
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from sqlalchemy import func, literal_column, select
from sqlalchemy.exc import DBAPIError

from auto_ontology.dal import schema as s
from auto_ontology.dal.ops import DUPLICATE_KEY, mysql_errno
from auto_ontology.dal.session import store, write_transaction
from auto_ontology.dal.types import new_id
from auto_ontology.store import _db
from auto_ontology.store.errors import LeaseHeldError, LeaseLostError

logger = logging.getLogger(__name__)

PIPELINE_LEASE = "pipeline"
#: A holder killed with its pod blocks every other writer, the app's edits
#: included, for this long.
LEASE_SECONDS = 90.0
RENEW_SECONDS = 30.0
POLL_SECONDS = 1.0


def default_holder() -> str:
    """Who this process is, for the people who read "held by"."""
    execution = os.environ.get("HOPSWORKS_JOB_EXECUTION_ID", "local")
    job = os.environ.get("HOPSWORKS_JOB_NAME", "job")
    return f"{job}#{execution}@{socket.gethostname()}"


def lock_row(name: str) -> dict[str, Any] | None:
    """Lock the lease's row until the open transaction ends, and return it
    with ``live``, whether its expiry is still ahead by the database's clock.

    ``None`` when the lease was never taken, in which case nothing is locked.
    Must run inside ``write_transaction()``.
    """
    lease = s.job_lease
    rows = store().query_read(
        select(
            lease.c.holder,
            lease.c.token,
            lease.c.expires_at,
            (lease.c.expires_at > _db.NOW).label("live"),
        )
        .where(lease.c.name == name)
        .with_for_update()
    )
    return rows[0] if rows else None


class Lease:
    """One acquisition of a lease.

    ``lost`` turns true when a renewal or a locked check found the token
    expired or replaced, and when the lease is released; nothing turns it
    back. Safe to use from several threads.
    """

    def __init__(self, name: str, token: str, holder: str, ttl_seconds: float) -> None:
        self.name = name
        self.token = token
        self.holder = holder
        self.ttl_seconds = ttl_seconds
        self._lost = threading.Event()

    @property
    def lost(self) -> bool:
        return self._lost.is_set()

    def check(self) -> None:
        """Raise :class:`LeaseLostError` if this acquisition is known to be over.

        Asks nothing of the database, so passing proves nothing:
        :meth:`lock` is the check that counts.
        """
        if self.lost:
            raise LeaseLostError(f"the {self.name} lease of {self.holder} was lost")

    def lock(self) -> None:
        """Lock the lease's row for the open transaction and require this token
        to be its live one by the database's clock.

        Raises :class:`LeaseLostError` otherwise. Must run inside
        ``write_transaction()``, before the transaction reads what it will
        decide on.
        """
        self.check()
        row = lock_row(self.name)
        if row is None or row["token"] != self.token or not row["live"]:
            self._lost.set()
            self.check()

    def confirm(self) -> None:
        """:meth:`lock` in a transaction of its own: whether this token is
        the lease's live one now, before an effect outside the database that
        only the holder may have. Proves nothing about the moment after.

        Raises :class:`LeaseLostError` when it is not. A database error is
        raised and decides nothing.
        """

        def locked() -> None:
            with write_transaction():
                self.lock()

        _db.retrying(locked)

    def renew(self) -> bool:
        """Move the expiry a time to live ahead of the database's clock.

        Returns false, and the lease is lost from then on, when the token has
        expired or is no longer the row's. A database error is raised and
        decides nothing.
        """
        if self.lost:
            return False
        lease = s.job_lease
        statement = (
            lease.update()
            .where(
                lease.c.name == self.name,
                lease.c.token == self.token,
                lease.c.expires_at > _db.NOW,
            )
            .values(expires_at=_db.after(self.ttl_seconds))
        )
        extended = _db.retrying(lambda: _db.changed(statement))
        if not extended:
            self._lost.set()
        return bool(extended)

    def release(self) -> None:
        """Give the lease up. Changes nothing for a token that is no longer
        the row's."""
        self._lost.set()
        lease = s.job_lease
        statement = (
            lease.update()
            .where(lease.c.name == self.name, lease.c.token == self.token)
            .values(expires_at=_db.NOW)
        )
        _db.retrying(lambda: store().query_write(statement))


def try_acquire(
    name: str, holder: str, ttl_seconds: float = LEASE_SECONDS
) -> Lease | None:
    """Take the lease if it is free or expired by the database's clock.

    Returns ``None`` while another acquisition is live, whoever made it: a
    second one under the same ``holder`` is refused like any other.
    """
    lease = s.job_lease
    token = new_id()
    values = {"holder": holder, "token": token, "expires_at": _db.after(ttl_seconds)}
    try:
        with write_transaction():
            row = lock_row(name)
            if row is None:
                store().query_write(lease.insert().values(name=name, **values))
            elif row["live"]:
                return None
            else:
                store().query_write(
                    lease.update().where(lease.c.name == name).values(**values)
                )
    except DBAPIError as exc:
        # Two first acquisitions insert the same row, and a waiter can lose the
        # wait for the row lock: both mean somebody else is at the lease.
        if mysql_errno(exc) in (DUPLICATE_KEY, *_db.LOCK_ERRORS):
            return None
        raise
    return Lease(name, token, holder, ttl_seconds)


def _held_error(name: str) -> LeaseHeldError:
    lease = s.job_lease
    remaining = func.timestampdiff(
        literal_column("MICROSECOND"), _db.NOW, lease.c.expires_at
    )
    rows = store().query_read(
        select(lease.c.holder, lease.c.expires_at, remaining.label("remaining")).where(
            lease.c.name == name
        )
    )
    if not rows:
        return LeaseHeldError(name)
    return LeaseHeldError(
        name,
        holder=rows[0]["holder"],
        expires_at=rows[0]["expires_at"],
        retry_after=max(0.0, int(rows[0]["remaining"]) / 1_000_000),
    )


def acquire(
    name: str = PIPELINE_LEASE,
    holder: str | None = None,
    *,
    wait_seconds: float = 0.0,
    ttl_seconds: float = LEASE_SECONDS,
    poll_seconds: float = POLL_SECONDS,
) -> Lease:
    """Take the lease, trying every ``poll_seconds`` for up to ``wait_seconds``.

    Raises :class:`LeaseHeldError`, which names the live holder and its
    expiry, when the lease is still held at the deadline. The caller renews
    and releases; :func:`held` does both.
    """
    holder = holder or default_holder()
    deadline = time.monotonic() + wait_seconds
    while True:
        lease = try_acquire(name, holder, ttl_seconds)
        if lease is not None:
            return lease
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise _held_error(name)
        time.sleep(min(poll_seconds, remaining))


def _keep_alive(
    lease: Lease, stop: threading.Event, renew_seconds: float, retry_seconds: float
) -> None:
    wait = renew_seconds
    while not stop.wait(wait):
        try:
            if not lease.renew():
                logger.error("Lost the %s lease held as %s", lease.name, lease.holder)
                return
            wait = renew_seconds
        except Exception:
            # The database did not answer, which says nothing about the row:
            # ask again soon, and let the answer decide.
            logger.exception("Could not renew the %s lease", lease.name)
            wait = min(renew_seconds, retry_seconds)


@contextmanager
def held(
    name: str = PIPELINE_LEASE,
    holder: str | None = None,
    *,
    wait_seconds: float = 0.0,
    ttl_seconds: float = LEASE_SECONDS,
    renew_seconds: float = RENEW_SECONDS,
    poll_seconds: float = POLL_SECONDS,
) -> Iterator[Lease]:
    """Hold the lease for the block, renewing it every ``renew_seconds`` from
    a background thread.

    Raises :class:`LeaseHeldError` as :func:`acquire` does. The block is not
    interrupted when a renewal fails: the lease is marked lost, and what the
    block then tries under it is refused.
    """
    lease = acquire(
        name,
        holder,
        wait_seconds=wait_seconds,
        ttl_seconds=ttl_seconds,
        poll_seconds=poll_seconds,
    )
    stop = threading.Event()
    renewer = threading.Thread(
        target=_keep_alive,
        args=(lease, stop, renew_seconds, poll_seconds),
        name=f"{name}-lease",
        daemon=True,
    )
    renewer.start()
    try:
        yield lease
    finally:
        stop.set()
        renewer.join(timeout=5)
        try:
            lease.release()
        except Exception:
            # The expiry frees it anyway, and raising here would hide what
            # ended the block.
            logger.exception("Could not release the %s lease", name)
