# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The writer context: the lease, and a disposable candidate checked out from the head.

A writer copies the accepted checkpoint to its own disk, opens the copy
writable, writes, and publishes it; the write-ahead log never touches the store
root. The copy is disposable. A candidate whose base generation equals the head
is not thereby clean: a commit made just before a crash is in its log, and
would ride along with the next successful publish. So a candidate is never
taken over, neither from an earlier process nor from a publish that failed:
every context starts by deleting what is under ``<base>/candidate`` and
checking the head out again.

**Thread rule.** A relate connection works only on the thread that opened it,
so the candidate's connection is opened, used and closed on the context's owner
thread, and every method of :class:`Writer` hands its work to that thread. Any
thread may call them. A single call is one unit; :meth:`Writer.transaction`
makes a block one, by holding the store for its whole length: other threads'
work waits until the block ends instead of joining its transaction. A thread
that holds the store must not wait for another thread that needs it.
"""

from __future__ import annotations

import logging
import queue
import shutil
import threading
from collections import deque
from collections.abc import Callable, Iterator
from concurrent.futures import Future
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeVar

import relate

from auto_ontology.dal.types import new_id
from auto_ontology.store import history, legacy, manifest
from auto_ontology.store import lease as leases
from auto_ontology.store.checkout import CHECKOUT_SECONDS, checkout
from auto_ontology.store.errors import CandidateDiscardedError, LegacyStoreError
from auto_ontology.store.history import Head
from auto_ontology.store.lease import (
    LEASE_SECONDS,
    PIPELINE_LEASE,
    POLL_SECONDS,
    RENEW_SECONDS,
    Lease,
)
from auto_ontology.store.lineage import Counts, Lineage, new_checkpoint_id
from auto_ontology.store.publish import publish

logger = logging.getLogger(__name__)

T = TypeVar("T")

_CANDIDATES = "candidate"


@dataclass(frozen=True)
class _Item:
    work: Callable[[], Any]
    future: Future[Any]
    hold: object | None


def _settle(future: Future[Any], work: Callable[[], Any]) -> None:
    # False for a future its caller cancelled while it waited.
    if not future.set_running_or_notify_cancel():
        return
    try:
        future.set_result(work())
    except BaseException as exc:
        future.set_exception(exc)


def _writer_closed() -> BaseException:
    return CandidateDiscardedError("the writer is closed")


class OwnerThread:
    """A thread that runs queued work one item at a time, in arrival order.

    A hold reserves the thread: from :meth:`take_hold` to :meth:`drop_hold`
    only work submitted with that hold runs, and the rest waits its turn. Work
    submitted from the owner thread itself runs at once, as part of the item
    that submitted it. ``stopped`` makes the error that work submitted to a
    stopped thread fails with.
    """

    def __init__(
        self, name: str, stopped: Callable[[], BaseException] = _writer_closed
    ) -> None:
        self._refused = stopped
        self._items: queue.SimpleQueue[_Item | None] = queue.SimpleQueue()
        self._parked: deque[_Item] = deque()
        self._hold: object | None = None
        self._stopping = threading.Lock()
        self._stopped = False
        self._thread = threading.Thread(target=self._run, name=name, daemon=True)
        self._thread.start()

    def is_current(self) -> bool:
        return threading.current_thread() is self._thread

    def submit(self, work: Callable[[], T], hold: object | None = None) -> Future[T]:
        """Queue ``work``; the future carries its result or what it raised,
        by default :class:`CandidateDiscardedError` when the thread was
        stopped first."""
        future: Future[T] = Future()
        if self.is_current():
            _settle(future, work)
            return future
        with self._stopping:
            if not self._stopped:
                self._items.put(_Item(work, future, hold))
                return future
        _settle(future, self._refuse)
        return future

    def take_hold(self) -> object | None:
        """Reserve the thread for the caller, once the work queued before is
        done. ``None`` on the owner thread, whose running item has it already."""
        if self.is_current():
            return None
        hold = object()
        self.submit(lambda: self._set_hold(hold)).result()
        return hold

    def drop_hold(self, hold: object | None) -> None:
        if hold is not None:
            # exception(), not result(): a thread stopped meanwhile has no
            # hold left to drop.
            self.submit(lambda: self._set_hold(None), hold).exception()

    def stop(self) -> None:
        """Finish the item that is running and fail everything still waiting."""
        with self._stopping:
            if self._stopped:
                return
            self._stopped = True
            self._items.put(None)
        if not self.is_current():
            self._thread.join()

    def _refuse(self) -> None:
        raise self._refused()

    def _set_hold(self, hold: object | None) -> None:
        self._hold = hold

    def _next(self) -> _Item | None:
        while True:
            if self._hold is None and self._parked:
                return self._parked.popleft()
            item = self._items.get()
            if item is None or self._hold is None or item.hold is self._hold:
                return item
            self._parked.append(item)

    def _run(self) -> None:
        while (item := self._next()) is not None:
            _settle(item.future, item.work)
        for item in self._parked:
            _settle(item.future, self._refuse)


class Writer:
    """The lease and a candidate, for the length of a :func:`writer` block.

    ``head`` is the generation the candidate was checked out from or last
    published as. ``operation_id`` is the operation the candidate's writes
    since then belong to: the ``gen`` they are stamped with, and what
    :meth:`publish` records in the history. Each checkout and each publish
    starts a new one, so an operation maps to one checkpoint; the lease's
    holder names the job run across them. See the module's thread rule for
    who may call what.
    """

    def __init__(
        self,
        lineage: Lineage,
        lease: Lease,
        base: Path,
        *,
        checkout_seconds: float = CHECKOUT_SECONDS,
    ) -> None:
        self.lineage = lineage
        self.lease = lease
        self.head: Head | None = None
        self.operation_id = new_id()
        self._candidates = base / _CANDIDATES
        self._checkout_seconds = checkout_seconds
        self._candidate: Path | None = None
        self._owner = OwnerThread(f"{lineage.store}-writer")
        self._local = threading.local()
        # The two below are read and written on the owner thread only.
        self._connection: relate.Connection | None = None
        self._depth = 0

    def submit(self, work: Callable[[relate.Connection], T]) -> Future[T]:
        """Queue ``work`` for the owner thread, which calls it with the
        candidate's connection.

        The future carries :class:`CandidateDiscardedError` when there is no
        candidate. Outside a transaction each statement ``work`` runs commits
        by itself. ``work`` must not wait for another thread that uses this
        writer.
        """
        return self._owner.submit(lambda: work(self._open_connection()), self._hold())

    def call(self, work: Callable[[relate.Connection], T]) -> T:
        """:meth:`submit` and wait."""
        return self.submit(work).result()

    def execute(
        self, query: str, parameters: dict[str, Any] | None = None
    ) -> list[dict[str, Any]]:
        """Run one Cypher statement on the candidate and return its rows."""
        return self.call(
            lambda db: [dict(row) for row in db.execute(query, parameters)]
        )

    @contextmanager
    def transaction(self) -> Iterator[None]:
        """Make the block one relate transaction: committed when it ends,
        rolled back when it raises.

        The calling thread holds the store until the block ends, so what it
        reads in the block includes its own uncommitted writes and no other
        thread's work runs in between. A block inside another joins it. After
        a statement fails, relate lets the transaction do nothing but roll
        back, so let the error leave the block.
        """
        with self._holding():
            self.call(self._begin)
            try:
                yield
            except BaseException:
                self.call(self._roll_back)
                raise
            else:
                self.call(self._commit)

    def publish(self, operation_id: str | None = None) -> Head:
        """Publish what the candidate holds as the next generation: close it,
        publish it, open it again, and start the next operation.

        The history records ``operation_id``, by default :attr:`operation_id`.
        Name another only when nothing stamped was written since the last
        publish, or the facts' ``gen`` names an operation the history does
        not have.

        Must not be called inside :meth:`transaction`. Raises what
        :func:`auto_ontology.store.publish.publish` raises; the candidate is
        then discarded with everything since the last publication, and
        :meth:`reset` is the way on. Returns the new head, which stands
        whatever fails after it.
        """
        with self._holding():
            self.call(self._require_idle)
            try:
                counts = self._on_owner(self._close_counted)
                self.head = publish(
                    self.lineage,
                    self.lease,
                    self._candidate,
                    self.head,
                    operation_id=(
                        self.operation_id if operation_id is None else operation_id
                    ),
                    counts=counts,
                    scratch=self._candidates,
                )
            except BaseException:
                self._discard()
                raise
            self.operation_id = new_id()
            try:
                self._on_owner(self._open)
            except Exception:
                logger.exception(
                    "Published generation %s, then could not reopen the candidate",
                    self.head.generation,
                )
                self._discard()
            return self.head

    def reset(self) -> None:
        """Discard the candidate with everything not published, and check the
        head out again.

        Raises :class:`~auto_ontology.store.errors.LeaseLostError` when the
        lease is known to be lost, and what
        :func:`auto_ontology.store.checkout.checkout` raises.
        """
        with self._holding():
            self._discard()
            self.lease.check()
            # Everything there: also what a killed process left behind.
            shutil.rmtree(self._candidates, ignore_errors=True)
            target = self._candidates / new_checkpoint_id()
            self.head = checkout(
                self.lineage, target, deadline_seconds=self._checkout_seconds
            ).head
            self._candidate = target
            self.operation_id = new_id()
            self._on_owner(self._open)

    def close(self) -> None:
        """Close and delete the candidate, with everything not published."""
        try:
            self._discard()
        except CandidateDiscardedError:
            pass
        finally:
            self._owner.stop()

    def _hold(self) -> object | None:
        return getattr(self._local, "hold", None)

    @contextmanager
    def _holding(self) -> Iterator[None]:
        if self._hold() is not None or self._owner.is_current():
            yield
            return
        self._local.hold = self._owner.take_hold()
        try:
            yield
        finally:
            hold, self._local.hold = self._local.hold, None
            self._owner.drop_hold(hold)

    def _on_owner(self, work: Callable[[], T]) -> T:
        return self._owner.submit(work, self._hold()).result()

    def _discard(self) -> None:
        self._on_owner(self._close)
        if self._candidate is not None:
            shutil.rmtree(self._candidate, ignore_errors=True)
            self._candidate = None

    def _open_connection(self) -> relate.Connection:
        if self._connection is None:
            raise CandidateDiscardedError(
                "the writer has no candidate: reset() checks the head out again"
            )
        return self._connection

    def _open(self) -> None:
        self._connection = relate.connect(str(self._candidate))

    def _close(self) -> None:
        db, self._connection, self._depth = self._connection, None, 0
        if db is not None:
            try:
                db.close()
            except relate.Error:
                logger.warning("Closing a discarded candidate failed", exc_info=True)

    def _close_counted(self) -> Counts:
        db = self._open_connection()
        counts = manifest.count_open(db)
        self._connection = None
        db.close()
        return counts

    def _require_idle(self, db: relate.Connection) -> None:
        if self._depth:
            raise RuntimeError("publish() inside transaction()")

    def _begin(self, db: relate.Connection) -> None:
        if self._depth == 0:
            db.autocommit = False
        self._depth += 1

    def _commit(self, db: relate.Connection) -> None:
        self._depth -= 1
        if self._depth:
            return
        try:
            db.commit()
        except BaseException:
            db.rollback()
            raise
        finally:
            db.autocommit = True

    def _roll_back(self, db: relate.Connection) -> None:
        self._depth -= 1
        if self._depth:
            return
        try:
            db.rollback()
        finally:
            db.autocommit = True


@contextmanager
def writer(
    lineage: Lineage,
    base: Path,
    *,
    holder: str | None = None,
    wait_seconds: float = 0.0,
    ttl_seconds: float = LEASE_SECONDS,
    renew_seconds: float = RENEW_SECONDS,
    poll_seconds: float = POLL_SECONDS,
    checkout_seconds: float = CHECKOUT_SECONDS,
    lease_name: str = PIPELINE_LEASE,
) -> Iterator[Writer]:
    """Hold the lease, and a fresh candidate checked out from the head, for
    the block.

    ``base`` is a local directory of this writer alone; the candidate lives
    under ``<base>/candidate``, which is emptied first. When the block ends,
    however it ends, the candidate is deleted with everything not published
    and the lease is given up.

    Raises :class:`~auto_ontology.store.errors.LeaseHeldError` when the lease
    is still held after ``wait_seconds``,
    :class:`~auto_ontology.store.errors.NotInitialisedError` at generation 0
    (:func:`first_start` publishes generation 1), and what
    :func:`auto_ontology.store.checkout.checkout` raises.
    """
    with leases.held(
        lease_name,
        holder,
        wait_seconds=wait_seconds,
        ttl_seconds=ttl_seconds,
        renew_seconds=renew_seconds,
        poll_seconds=poll_seconds,
    ) as lease:
        context = Writer(lineage, lease, base, checkout_seconds=checkout_seconds)
        try:
            context.reset()
            yield context
        finally:
            context.close()


def first_start(
    lineage: Lineage,
    base: Path,
    schema: Callable[[relate.Connection], None],
    *,
    holder: str | None = None,
    wait_seconds: float = 0.0,
    ttl_seconds: float = LEASE_SECONDS,
    renew_seconds: float = RENEW_SECONDS,
    poll_seconds: float = POLL_SECONDS,
    lease_name: str = PIPELINE_LEASE,
    legacy_store: Path | None = None,
) -> Head:
    """Publish generation 1, an empty store with ``schema`` applied, unless
    the lineage already has a generation; returns the head either way.

    ``schema`` is called on the calling thread with the new store's
    connection. The head is read again under the lease, so of two callers that
    both saw generation 0 the second publishes nothing. ``legacy_store`` is
    where the earlier layout published its graph, ``relate.db`` in the system
    directory: a caller that names it is starting a system's graph, which the
    earlier layout's ontology refuses (:mod:`auto_ontology.store.legacy`).

    Raises :class:`~auto_ontology.store.errors.HistoryMissingError` when the
    history has no row for the store, and
    :class:`~auto_ontology.store.errors.LegacyStoreError` at generation 0 when
    ``legacy_store`` exists or RonDB holds the earlier layout's ontology:
    neither is treated as an empty ontology. Also
    :class:`~auto_ontology.store.errors.LeaseHeldError`, and what
    :func:`auto_ontology.store.publish.publish` raises.
    """
    head = history.head(lineage.store)
    if head.initialised:
        return head
    if legacy_store is not None:
        reason = legacy.earlier_layout(legacy_store)
        if reason is not None:
            raise LegacyStoreError(f"{reason}. {legacy.REBUILD}")
    with leases.held(
        lease_name,
        holder,
        wait_seconds=wait_seconds,
        ttl_seconds=ttl_seconds,
        renew_seconds=renew_seconds,
        poll_seconds=poll_seconds,
    ) as lease:
        head = history.head(lineage.store)
        if head.initialised:
            return head
        candidates = base / _CANDIDATES
        shutil.rmtree(candidates, ignore_errors=True)
        candidate = candidates / new_checkpoint_id()
        candidates.mkdir(parents=True)
        try:
            db = relate.connect(str(candidate))
            try:
                schema(db)
            finally:
                db.close()
            return publish(
                lineage,
                lease,
                candidate,
                head,
                operation_id="first-start",
                scratch=candidates,
            )
        finally:
            shutil.rmtree(candidates, ignore_errors=True)
