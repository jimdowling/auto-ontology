# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The app's graph service: reads from the accepted snapshot, and each write a
candidate that is published and installed.

One :class:`GraphService` per app process and store. Under its local ``base``:

  accepted/<id>/   verified copies of accepted generations
                   (:mod:`~auto_ontology.store.installer`), opened read-only
                   by the reader threads
  candidate/<id>/  the disposable copy one write works on, opened by the
                   writer thread only

**Reads** come from an accepted generation, so nothing a request reads can be
an edit that is later refused, and no read waits for a write's lock or behind
its transaction. A request pins one generation for all its calls
(:meth:`GraphService.reading`). While a pin on an older generation is alive,
that generation's handles and directory stay; they go when its last pin is
released.

What a read does wait for, with relate 1.4.0, is every open and close of a
handle anywhere in the process: ``relate.connect`` and ``Connection.close``
keep the interpreter lock for their whole length, which grows with the store,
where ``execute`` gives it up. So a write makes as few of them as it can: it
opens its candidate, closes it, and opens the closed candidate once
read-only. That one handle is the count for the manifest, the proof that the
checkpoint opens, and, once the history has accepted the write and the
directory is renamed into ``accepted/``, the first reader of the new
generation. A generation's other readers are opened when two requests first
read it at once.

**A write** (:meth:`GraphService.writing`) holds the service's write mutex and
the lease, works on a fresh copy of the accepted generation in one relate
transaction, and is published when its block ends. Before the history accepts
it nothing of it is visible, and a failure deletes the candidate. After the
acceptance the edit stands whatever fails next.

**One way to be served.** A generation is installed under ``accepted/`` and
the reader handles are swapped to it the same way whether this process
published it or the head check found it, one generation at a time, and never
to an older (epoch, generation) than the one served.

**Other processes** (the chat workers) open an accepted generation's
directory themselves, as a :class:`Snapshot`. The app keeps the directory for
them with :meth:`GraphService.reading` or :meth:`GraphService.lend`, and
:meth:`GraphService.on_served` tells it when a newer one is served.

**Thread rule.** A relate connection works only on the thread that opened it.
Every handle here is opened, used and closed on a thread of its own
(:class:`~auto_ontology.store.writer.OwnerThread`): ``readers`` threads per
generation that is served or pinned, and one writer thread. Any thread may
call the service, a :class:`Reading` and a :class:`Write`.
"""

from __future__ import annotations

import ctypes
import logging
import os
import shutil
import sys
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeVar

import relate

from auto_ontology.dal.types import new_id
from auto_ontology.store import history, manifest
from auto_ontology.store import lease as leases
from auto_ontology.store import restore as restoring
from auto_ontology.store.checkout import verify_copy
from auto_ontology.store.errors import (
    CandidateDiscardedError,
    HeadMovedError,
    LeaseHeldError,
    ServiceStoppedError,
)
from auto_ontology.store.files import copy_tree
from auto_ontology.store.history import Head
from auto_ontology.store.installer import Installed, Installer
from auto_ontology.store.lease import (
    LEASE_SECONDS,
    PIPELINE_LEASE,
    POLL_SECONDS,
    RENEW_SECONDS,
    Lease,
)
from auto_ontology.store.lineage import Lineage, new_checkpoint_id
from auto_ontology.store.publish import publish
from auto_ontology.store.writer import OwnerThread

logger = logging.getLogger(__name__)

T = TypeVar("T")

READERS = 2
#: How often the history's head is read for a generation another writer
#: published.
FOLLOW_SECONDS = 2.0
#: How long a write waits for the write mutex and the lease together.
WRITE_DEADLINE_SECONDS = 10.0

_CANDIDATES = "candidate"


def _malloc_trim() -> Callable[[int], int] | None:
    if not sys.platform.startswith("linux"):
        return None
    try:
        return ctypes.CDLL("libc.so.6").malloc_trim
    except (OSError, AttributeError):
        # Not glibc.
        return None


_MALLOC_TRIM = _malloc_trim()


def _trim() -> None:
    # glibc keeps what a closed handle freed, a whole graph, for later
    # allocations unless it is asked to give it back.
    if _MALLOC_TRIM is not None:
        _MALLOC_TRIM(0)


def _stopped() -> ServiceStoppedError:
    return ServiceStoppedError(
        "the graph service is not running, or the request that pinned this "
        "generation has ended"
    )


def _rows(
    db: relate.Connection, query: str, parameters: dict[str, Any] | None
) -> list[dict[str, Any]]:
    return [dict(row) for row in db.execute(query, parameters)]


def _head_of(installed: Installed) -> Head:
    _, digest = manifest.read(installed.path)
    return Head(installed.checkpoint_id, installed.generation, installed.epoch, digest)


class _Steps(dict[str, float]):
    """Seconds per step of one write, by name."""

    @contextmanager
    def time(self, step: str) -> Iterator[None]:
        started = time.monotonic()
        try:
            yield
        finally:
            self[step] = time.monotonic() - started


class _Reader:
    """A reader thread and its read-only handle on the store at ``path``.

    The open is the thread's first item of work, so work submitted to
    ``owner`` afterwards finds the handle there, or raises what the open
    raised from :meth:`connection`.
    """

    def __init__(self, name: str, path: Path) -> None:
        self.owner = OwnerThread(name, _stopped)
        #: Calls given to this reader and not finished. Guarded by the
        #: snapshot's lock.
        self.pending = 0
        # Read and written on the owner thread only.
        self._connection: relate.Connection | None = None
        self.opening = self.owner.submit(lambda: self._open(path))

    def _open(self, path: Path) -> None:
        self._connection = relate.connect(str(path), read_only=True)

    def failed(self) -> bool:
        return self.opening.done() and self.opening.exception() is not None

    def connection(self) -> relate.Connection:
        if self._connection is None:
            raise self.opening.exception() or _stopped()
        return self._connection

    def close(self) -> None:
        db, self._connection = self._connection, None
        if db is not None:
            db.close()


class Snapshot:
    """A closed store, open read-only on reader threads of its own: an
    installed generation, a write's closed candidate until it is one, or an
    accepted generation another process opens (a chat worker).

    One reader is opened with the snapshot, on its own thread; the
    constructor raises what that open raises and leaves no thread behind. The
    others, up to ``readers`` in all, are opened when a call finds every open
    one busy. Any thread may call :meth:`read` and :meth:`call`. Leaving the
    ``with`` block closes it; a call after that raises
    :class:`~auto_ontology.store.errors.ServiceStoppedError`. The service's
    own snapshots are closed by the service.
    """

    def __init__(self, path: Path, readers: int = 1, name: str = "snapshot") -> None:
        self.path = path
        #: ``None`` until the store is an installed generation.
        self.head: Head | None = None
        #: The requests reading it. Guarded by the service's lock.
        self.pins = 0
        self._lock = threading.Lock()
        self._limit = readers
        self._name = name
        self._opened = 0
        self._readers: list[_Reader] = []
        first = self._grow()
        try:
            first.opening.result()
        except BaseException:
            first.owner.stop()
            raise

    def __enter__(self) -> Snapshot:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def installed_as(self, installed: Installed) -> None:
        """The store is the generation ``installed`` from now on, at the path
        its directory was renamed to under the open handles."""
        head = _head_of(installed)
        self.path = installed.path
        self.head = head

    def read(
        self, query: str, parameters: dict[str, Any] | None = None
    ) -> list[dict[str, Any]]:
        """Run one Cypher statement and return its rows. relate refuses a
        statement that writes with ``relate.OperationalError``."""
        return self.call(lambda db: _rows(db, query, parameters))

    def call(self, work: Callable[[relate.Connection], T]) -> T:
        """Run ``work`` on a reader thread with that thread's read-only
        connection, which must not leave ``work``, and return its result."""
        reader = self._take()
        try:
            return reader.owner.submit(lambda: work(reader.connection())).result()
        finally:
            with self._lock:
                reader.pending -= 1

    def close(self) -> None:
        """Close every handle on its own thread and stop the threads. To be
        called once."""
        closing = [reader.owner.submit(reader.close) for reader in self._readers]
        for reader, closed in zip(self._readers, closing):
            if (problem := closed.exception()) is not None:
                logger.warning("Closing a reader of %s failed: %s", self.path, problem)
            reader.owner.stop()

    def _grow(self) -> _Reader:
        """Add a reader. The caller holds the lock, or is the constructor."""
        reader = _Reader(f"{self._name}-reader-{self._opened}", self.path)
        self._opened += 1
        self._readers.append(reader)
        return reader

    def _take(self) -> _Reader:
        with self._lock:
            # A later reader whose open failed: its calls raised what the
            # open raised, and the next busy moment opens another.
            for reader in [found for found in self._readers[1:] if found.failed()]:
                self._readers.remove(reader)
                reader.owner.stop()
            # Work that reads again from a reader thread stays on that thread:
            # given to another reader, two such calls could wait on each other.
            reader = next(
                (found for found in self._readers if found.owner.is_current()), None
            )
            if reader is None:
                reader = min(self._readers, key=lambda found: found.pending)
                if reader.pending and len(self._readers) < self._limit:
                    reader = self._grow()
            reader.pending += 1
            return reader


class Reading:
    """One accepted generation, pinned for a request
    (:meth:`GraphService.reading`).

    Every call reads the generation ``head``, whatever is published meanwhile.
    Each call runs by itself on one of the generation's reader threads. After
    the request's block has ended, and after the service has stopped, a call
    raises :class:`~auto_ontology.store.errors.ServiceStoppedError`.

    ``path`` is the generation's directory, which stays until the request's
    block ends: another process may open it read-only for that long.
    """

    def __init__(self, snapshot: Snapshot) -> None:
        self.head = snapshot.head
        self.path = snapshot.path
        #: ``None`` once the request's block has ended.
        self._snapshot: Snapshot | None = snapshot

    def read(
        self, query: str, parameters: dict[str, Any] | None = None
    ) -> list[dict[str, Any]]:
        """Run one Cypher statement and return its rows. relate refuses a
        statement that writes with ``relate.OperationalError``."""
        return self.call(lambda db: _rows(db, query, parameters))

    def call(self, work: Callable[[relate.Connection], T]) -> T:
        """Run ``work`` on a reader thread with that thread's read-only
        connection, which must not leave ``work``, and return its result."""
        snapshot = self._snapshot
        if snapshot is None:
            raise _stopped()
        return snapshot.call(work)


@dataclass(frozen=True)
class Loan:
    """An accepted generation's directory, kept for another process
    (:meth:`GraphService.lend`). ``path`` stays until the loan ends."""

    head: Head
    path: Path


class Write:
    """One write of the app: a candidate, and one relate transaction on it
    (:meth:`GraphService.writing`).

    Every call runs on the writer thread inside the write's one transaction,
    so a read sees what the write has changed so far, and calls from several
    threads are statements of the same transaction. After a statement fails,
    relate lets the transaction do nothing but roll back: let the error leave
    the block. After the block a call raises
    :class:`~auto_ontology.store.errors.CandidateDiscardedError`.

    ``base`` is the generation the candidate was copied from. ``head`` is
    ``base`` during the block, and after it the generation that holds the
    write: a new one, or ``base`` again when the body changed nothing.
    ``steps`` are the seconds each step of the write took, complete once the
    block has ended: ``mutex``, ``lease``, ``bring_up``, ``copy``, ``open``,
    ``transaction``, ``commit_close``, ``open_closed``, ``publish``,
    ``install``, ``swap``, ``release`` and ``total``, without those a write
    did not reach.
    """

    def __init__(
        self,
        owner: OwnerThread,
        base: Head,
        candidate: Path,
        lease: Lease,
        operation_id: str,
        steps: dict[str, float],
    ) -> None:
        self.base = base
        self.head = base
        self.operation_id = operation_id
        self.steps = steps
        self._owner = owner
        self._candidate = candidate
        self._lease = lease
        # Read and written on the writer thread only.
        self._connection: relate.Connection | None = None

    @property
    def published(self) -> bool:
        """Whether the write became a generation. False until the block ends."""
        return self.head != self.base

    @property
    def lease(self) -> Lease:
        """The lease the write holds, renewed until the block ends."""
        return self._lease

    def read(
        self, query: str, parameters: dict[str, Any] | None = None
    ) -> list[dict[str, Any]]:
        """Run one Cypher statement on the candidate and return its rows."""
        return self.call(lambda db: _rows(db, query, parameters))

    write = read

    def call(self, work: Callable[[relate.Connection], T]) -> T:
        """Run ``work`` on the writer thread with the candidate's connection,
        and return its result. ``work`` must neither commit nor roll back, and
        the connection must not leave it."""
        return self._owner.submit(lambda: work(self._open_connection())).result()

    def _open_connection(self) -> relate.Connection:
        if self._connection is None:
            raise CandidateDiscardedError("the write has ended: its candidate is gone")
        return self._connection

    # What follows runs on the writer thread.

    def _open(self) -> None:
        self._connection = relate.connect(str(self._candidate))
        self._connection.autocommit = False

    def _commit_and_close(self) -> bool:
        """Commit, and close the candidate if the transaction wrote anything;
        returns whether it did. A candidate nothing was written to is left
        open for :meth:`_close`."""
        db = self._open_connection()
        # No bookmark: nothing was committed. That covers a body of reads and
        # one whose writing statements matched nothing.
        if db.commit() is None:
            return False
        self._connection = None
        db.close()
        return True

    def _close(self) -> None:
        db, self._connection = self._connection, None
        if db is not None:
            try:
                db.close()
            except relate.Error:
                logger.warning("Closing a discarded candidate failed", exc_info=True)


class GraphService:
    """The graph of one system, served and written by one app process.

    ``base`` is a local directory of this process alone. ``readers`` is the
    number of reader threads, and so of read-only handles, per generation.
    ``holder`` names this process in the lease; the lease timings are those of
    :func:`auto_ontology.store.lease.held`.

    Nothing is opened before :meth:`start`. The first start also sets
    ``RELATE_LOAD_THREADS=1`` in the process's environment unless it is set:
    relate 1.4.0 otherwise loads a store on a pool of threads, 20 on a
    machine of 20 cores, that stays after the open.
    """

    def __init__(
        self,
        lineage: Lineage,
        base: Path,
        *,
        readers: int = READERS,
        follow_seconds: float = FOLLOW_SECONDS,
        holder: str | None = None,
        lease_name: str = PIPELINE_LEASE,
        ttl_seconds: float = LEASE_SECONDS,
        renew_seconds: float = RENEW_SECONDS,
        poll_seconds: float = POLL_SECONDS,
    ) -> None:
        if readers < 1:
            raise ValueError("a graph service needs at least one reader")
        self._lineage = lineage
        self._base = base
        self._candidates = base / _CANDIDATES
        self._reader_count = readers
        self._follow_seconds = follow_seconds
        self._holder = holder or leases.default_holder()
        self._lease_name = lease_name
        self._lease_timings = {
            "ttl_seconds": ttl_seconds,
            "renew_seconds": renew_seconds,
            "poll_seconds": poll_seconds,
        }
        self._name = f"{lineage.store}-serving"
        #: One write at a time.
        self._write_mutex = threading.Lock()
        #: Held to change which generation is served, and by a write from its
        #: publish to its install, so the head check never downloads what the
        #: writer is about to rename into place. Taken after the write mutex.
        self._advancing = threading.Lock()
        #: Guards ``_current``, ``_snapshots`` and every snapshot's pins.
        #: Never held across a call that waits.
        self._lock = threading.Lock()
        self._current: Snapshot | None = None
        #: The snapshots that are open, by checkpoint id: the current one and
        #: older ones still pinned.
        self._snapshots: dict[str, Snapshot] = {}
        #: Loans per checkpoint id: directories kept without their handles.
        #: Guarded by ``_lock``.
        self._lent: dict[str, int] = {}
        self._installer: Installer | None = None
        self._writer: OwnerThread | None = None
        self._follower: threading.Thread | None = None
        self._stopping = threading.Event()
        #: Held while the listeners are called, so they are called one
        #: generation at a time and in order.
        self._announcing = threading.Lock()
        #: The newest generation the listeners were called with, or that
        #: :meth:`start` served.
        self._announced: Head | None = None
        self._listeners: list[Callable[[Head], None]] = []

    def __enter__(self) -> GraphService:
        self.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self.stop()

    @property
    def head(self) -> Head:
        """The generation new requests read. Raises
        :class:`~auto_ontology.store.errors.ServiceStoppedError` unless the
        service is running."""
        return self._serving().head

    @property
    def lineage(self) -> Lineage:
        return self._lineage

    def start(self) -> Head:
        """Install the history's head, open the readers on it and start the
        head check; returns the generation served.

        Deletes what an earlier process left under ``base``: its candidate,
        and every installed generation but the one served.

        Raises :class:`~auto_ontology.store.errors.NotInitialisedError` at
        generation 0 (:func:`auto_ontology.store.writer.first_start` publishes
        generation 1, and calling it is the caller's business),
        :class:`~auto_ontology.store.errors.HistoryMissingError`, a
        :class:`~auto_ontology.store.errors.CheckpointError` when the head's
        copy does not verify, and
        :class:`~auto_ontology.store.errors.UnknownCheckpointError`. None of
        them leaves a thread or a handle behind. ``RuntimeError`` when the
        service is running already.
        """
        with self._write_mutex, self._advancing:
            if self._current is not None:
                raise RuntimeError("the graph service is running already")
            os.environ.setdefault("RELATE_LOAD_THREADS", "1")
            shutil.rmtree(self._candidates, ignore_errors=True)
            self._installer = Installer(self._lineage, self._base)
            installed = self._installer.install()
            self._installer.prune(list(self._lent))
            snapshot = self._open_installed(installed)
            self._writer = OwnerThread(f"{self._name}-writer", _stopped)
            with self._lock:
                self._current = snapshot
                self._snapshots = {snapshot.head.id: snapshot}
            with self._announcing:
                self._announced = snapshot.head
            self._stopping.clear()
            self._follower = threading.Thread(
                target=self._follow, name=f"{self._name}-follower", daemon=True
            )
            self._follower.start()
            return snapshot.head

    def stop(self) -> None:
        """Stop the head check, wait for a write in flight to end, close every
        handle on its own thread and stop the threads.

        Requests still reading fail from then on with
        :class:`~auto_ontology.store.errors.ServiceStoppedError`. Does nothing
        to a service that is not running.
        """
        self._stopping.set()
        if (follower := self._follower) is not None:
            follower.join()
        with self._write_mutex, self._advancing:
            with self._lock:
                snapshots, self._snapshots = list(self._snapshots.values()), {}
                self._current = None
            if self._writer is not None:
                self._writer.stop()
                self._writer = None
            for snapshot in snapshots:
                snapshot.close()
            if snapshots:
                _trim()
            self._follower = None

    @contextmanager
    def reading(self) -> Iterator[Reading]:
        """Pin the generation served now for the block, for a request that
        reads.

        Never waits for a write or for an install. Raises
        :class:`~auto_ontology.store.errors.ServiceStoppedError` unless the
        service is running.
        """
        with self._lock:
            snapshot = self._serving()
            snapshot.pins += 1
        view = Reading(snapshot)
        try:
            yield view
        finally:
            view._snapshot = None
            self._unpin(snapshot)

    @contextmanager
    def lend(self) -> Iterator[Loan]:
        """Keep the directory of the generation served now for the block, for
        another process to open read-only: a chat worker.

        Unlike :meth:`reading`, which keeps the generation's reader handles
        in this process for as long as it is pinned, a loan keeps only the
        directory: once a newer generation is served the handles close, and
        the directory goes when the last loan of it ends. Never waits for a
        write or for an install. Raises
        :class:`~auto_ontology.store.errors.ServiceStoppedError` unless the
        service is running.
        """
        with self._lock:
            snapshot = self._serving()
            loan = Loan(snapshot.head, snapshot.path)
            self._lent[loan.head.id] = self._lent.get(loan.head.id, 0) + 1
        try:
            yield loan
        finally:
            with self._lock:
                self._lent[loan.head.id] -= 1
                if not self._lent[loan.head.id]:
                    del self._lent[loan.head.id]
            self._prune()

    def on_served(self, listener: Callable[[Head], None]) -> Callable[[], None]:
        """Call ``listener`` with each generation served from now on; returns
        what stops it.

        Called once the generation is served, on the thread that served it:
        the head check's, or that of the write that published it, which
        returns after its listeners. Listeners are called one generation at a
        time, in the order they were registered, and never with a generation
        older than one they had: a generation that was superseded before its
        turn is skipped. Not called with the generation :meth:`start` serves.
        What a listener raises is logged. A listener must not write through
        this service, and holds up the head check and that write while it
        runs: hand anything slow to a thread of its own.
        """
        with self._lock:
            self._listeners.append(listener)

        def stop() -> None:
            with self._lock:
                if listener in self._listeners:
                    self._listeners.remove(listener)

        return stop

    @contextmanager
    def writing(
        self,
        operation_id: str | None = None,
        *,
        deadline_seconds: float = WRITE_DEADLINE_SECONDS,
    ) -> Iterator[Write]:
        """Make the block one write: one relate transaction on a fresh copy of
        the head, published as the next generation when the block ends.

        Takes the write mutex and the lease, waiting ``deadline_seconds`` for
        both together, then serves the head if another writer published
        meanwhile, so the write starts from it. ``operation_id`` goes into the
        history row and the manifest, and is :attr:`Write.operation_id`; a
        write given none gets a fresh one. Not reentrant: a write inside a write
        waits for itself.

        When the block ends cleanly the transaction is committed, and if it
        wrote anything the candidate is published, installed as the new
        accepted generation and served, before this returns;
        :attr:`Write.head` is then the new head. Whether it wrote anything is
        relate's answer at the commit, which gives no bookmark to a
        transaction that changed nothing: such a write publishes nothing and
        leaves the head as it was.

        When the block raises, or the commit or the publish fails, the
        candidate is deleted, nothing of the write was ever visible and the
        head is unchanged. Once the history has accepted the write it stands:
        a failure to install or serve it is logged, this returns normally, and
        the head check serves the generation within its interval.

        Raises :class:`~auto_ontology.store.errors.LeaseHeldError` when the
        lease is still held at the deadline, naming its holder and
        ``retry_after``, and also when another write of this process held the
        mutex that long, naming this process and no expiry.
        :class:`~auto_ontology.store.errors.HeadMovedError` when the history's
        head is behind the generation served. What installing the head
        raises, what relate raises at the commit, and what
        :func:`auto_ontology.store.publish.publish` raises, in particular
        :class:`~auto_ontology.store.errors.LeaseLostError`.
        """
        self._serving()
        steps = _Steps()
        started = time.monotonic()
        if not self._write_mutex.acquire(timeout=max(deadline_seconds, 0.0)):
            raise LeaseHeldError(self._lease_name, holder=self._holder)
        try:
            steps["mutex"] = time.monotonic() - started
            self._serving()
            with ExitStack() as lease_held:
                with steps.time("lease"):
                    remaining = started + deadline_seconds - time.monotonic()
                    lease = lease_held.enter_context(
                        leases.held(
                            self._lease_name,
                            self._holder,
                            wait_seconds=max(remaining, 0.0),
                            **self._lease_timings,
                        )
                    )
                write = self._begin(
                    lease, new_id() if operation_id is None else operation_id, steps
                )
                try:
                    with steps.time("transaction"):
                        yield write
                except BaseException:
                    self._discard(write)
                    raise
                self._finish(write, steps)
                with steps.time("release"):
                    lease_held.close()
        finally:
            self._write_mutex.release()
            steps["total"] = time.monotonic() - started
            # Also after a failed write: it may have served what a job
            # published before it began.
            self._announce()

    def restore(
        self,
        checkpoint_id: str,
        operation_id: str | None = None,
        *,
        deadline_seconds: float = WRITE_DEADLINE_SECONDS,
    ) -> Head:
        """Publish the generation ``checkpoint_id`` of the history again, as
        the next generation and the first of a new epoch
        (:func:`auto_ontology.store.restore.restore`), and serve it; returns
        the restored head.

        A write of its own: it takes the write mutex and the lease as
        :meth:`writing` does, waiting ``deadline_seconds`` for both together,
        and raises :class:`~auto_ontology.store.errors.LeaseHeldError` as it
        does. Raises what ``restore`` raises; after any of it the head is
        unchanged. Once the restore is accepted it stands: a failure to serve
        it is logged, and the head check serves it within its interval.
        """
        self._serving()
        started = time.monotonic()
        if not self._write_mutex.acquire(timeout=max(deadline_seconds, 0.0)):
            raise LeaseHeldError(self._lease_name, holder=self._holder)
        try:
            restored = restoring.restore(
                self._lineage,
                checkpoint_id,
                # Under the write mutex no candidate exists, and the next
                # write deletes what a killed restore left there.
                self._candidates,
                operation_id=new_id() if operation_id is None else operation_id,
                holder=self._holder,
                wait_seconds=max(started + deadline_seconds - time.monotonic(), 0.0),
                lease_name=self._lease_name,
                **self._lease_timings,
            )
        finally:
            self._write_mutex.release()
        try:
            self.catch_up()
        except Exception:
            logger.exception(
                "Restored generation %s of the %s store is not served yet; the "
                "head check installs it",
                restored.generation,
                self._lineage.store,
            )
        return restored

    def catch_up(self) -> Head:
        """Serve the history's head if it is newer than the generation
        served; returns the generation served afterwards.

        What the head check does every ``follow_seconds``. Raises what
        :meth:`Installer.install
        <auto_ontology.store.installer.Installer.install>` raises, and leaves
        what is served as it was then.
        """
        served = self._advance(history.head(self._lineage.store)).head
        self._announce()
        return served

    def _serving(self) -> Snapshot:
        current = self._current
        if current is None:
            raise _stopped()
        return current

    def _follow(self) -> None:
        failing = False
        while not self._stopping.wait(self._follow_seconds):
            try:
                self.catch_up()
            except Exception:
                # The first of a run of failures: a database that is away
                # fails every check until it is back.
                if not failing:
                    logger.exception(
                        "The head check of the %s store failed; it goes on every %s s",
                        self._lineage.store,
                        self._follow_seconds,
                    )
                failing = True
            else:
                if failing:
                    logger.info(
                        "The head check of the %s store works again",
                        self._lineage.store,
                    )
                failing = False

    def _advance(self, head: Head) -> Snapshot:
        """Serve ``head`` unless what is served is at least as new; returns
        the snapshot served."""
        with self._advancing:
            current = self._serving()
            if head.position <= current.head.position:
                return current
            return self._serve(self._installer.install(head))

    def _open_installed(self, installed: Installed) -> Snapshot:
        snapshot = Snapshot(installed.path, self._reader_count, self._name)
        try:
            snapshot.installed_as(installed)
        except BaseException:
            snapshot.close()
            raise
        return snapshot

    def _serve(self, installed: Installed, opened: Snapshot | None = None) -> Snapshot:
        """Make ``installed``, which is newer than what is served, the
        generation new requests read. ``opened`` is a snapshot open on its
        directory already, under the name it had before the install; without
        one the generation is opened here. The caller holds ``_advancing``."""
        if opened is None:
            snapshot = self._open_installed(installed)
        else:
            snapshot = opened
            snapshot.installed_as(installed)
        with self._lock:
            previous, self._current = self._current, snapshot
            self._snapshots[snapshot.head.id] = snapshot
            idle = previous.pins == 0
            if idle:
                del self._snapshots[previous.head.id]
        if idle:
            self._retire(previous)
        return snapshot

    def _unpin(self, snapshot: Snapshot) -> None:
        with self._lock:
            snapshot.pins -= 1
            # Not in _snapshots any more: stop() closed it. A service started
            # again has another snapshot there, of the same id if the head
            # did not move.
            idle = (
                snapshot.pins == 0
                and snapshot is not self._current
                and self._snapshots.get(snapshot.head.id) is snapshot
            )
            if idle:
                del self._snapshots[snapshot.head.id]
        if idle:
            self._retire(snapshot)

    def _retire(self, snapshot: Snapshot) -> None:
        """Close a generation nothing reads any more, and delete the installed
        generations that are neither open, lent nor the newest."""
        snapshot.close()
        _trim()
        self._prune()

    def _prune(self) -> None:
        """Delete the installed generations that are neither open, lent nor
        the newest."""
        with self._lock:
            referenced = [*self._snapshots, *self._lent]
        try:
            self._installer.prune(referenced)
        except OSError:
            logger.warning(
                "Could not delete installed generations that are no longer read",
                exc_info=True,
            )

    def _announce(self) -> None:
        """Call the listeners with the generation served now, unless they had
        it or a newer one already. Called with none of the other locks held."""
        with self._announcing:
            with self._lock:
                current = self._current
                listeners = list(self._listeners)
            if current is None:
                return
            head = current.head
            if (
                self._announced is not None
                and head.position <= self._announced.position
            ):
                return
            self._announced = head
            for listener in listeners:
                try:
                    listener(head)
                except Exception:
                    logger.exception(
                        "A listener of generation %s of the %s store failed",
                        head.generation,
                        self._lineage.store,
                    )

    def _begin(self, lease: Lease, operation_id: str, steps: _Steps) -> Write:
        store = self._lineage.store
        with steps.time("bring_up"):
            head = history.head(store)
            served = self._advance(head)
            if served.head.id != head.id:
                raise HeadMovedError(
                    f"the head of the {store} store is generation "
                    f"{head.generation} ({head.id}), behind generation "
                    f"{served.head.generation} ({served.head.id}) that this "
                    "process serves: the history was taken back"
                )
        # Everything there: also what a killed process left behind.
        shutil.rmtree(self._candidates, ignore_errors=True)
        candidate = self._candidates / new_checkpoint_id()
        write = Write(self._writer, head, candidate, lease, operation_id, steps)
        try:
            with steps.time("copy"):
                copy_tree(served.path, candidate)
                verify_copy(self._lineage, head, candidate)
            with steps.time("open"):
                self._writer.submit(write._open).result()
        except BaseException:
            self._discard(write)
            raise
        return write

    def _finish(self, write: Write, steps: _Steps) -> None:
        closed: Snapshot | None = None
        try:
            with steps.time("commit_close"):
                wrote = self._writer.submit(write._commit_and_close).result()
            if not wrote:
                return
            # The writing handle's memory, before the reading one is opened.
            _trim()
            with steps.time("open_closed"):
                closed = Snapshot(write._candidate, self._reader_count, self._name)
                counts = closed.call(manifest.count_open)
            with self._advancing:
                with steps.time("publish"):
                    write.head = publish(
                        self._lineage,
                        write._lease,
                        write._candidate,
                        write.base,
                        operation_id=write.operation_id,
                        counts=counts,
                        scratch=self._candidates,
                        opened=True,
                    )
                if self._serve_published(write, closed, steps):
                    closed = None
        finally:
            if closed is not None:
                closed.close()
            self._discard(write)

    def _serve_published(self, write: Write, closed: Snapshot, steps: _Steps) -> bool:
        """Install the accepted candidate and serve it through ``closed``, the
        snapshot open on it; returns whether ``closed`` is served now."""
        try:
            with steps.time("install"):
                installed = self._installer.install_local(write.head, write._candidate)
            with steps.time("swap"):
                self._serve(installed, closed)
        except Exception:
            logger.exception(
                "Generation %s of the %s store is accepted and not served "
                "yet; the head check installs it",
                write.head.generation,
                self._lineage.store,
            )
            return False
        return True

    def _discard(self, write: Write) -> None:
        """Close the write's candidate if it is open, and delete it if it is
        still there."""
        self._writer.submit(write._close).exception()
        shutil.rmtree(write._candidate, ignore_errors=True)
        _trim()
