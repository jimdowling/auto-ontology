# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The app's vectors: one candidate of the vectors lineage, searched and kept
current in the app's process (plan D17).

The app holds the only copy of the vectors in its pod: its own searches go
to it, and so do its chat workers', over a local socket
(:mod:`auto_ontology.vectors.remote`). An accepted edit refreshes the objects
it changed inside its :func:`~auto_ontology.store.context.after_commit`,
which runs on the accepted generation, so a search in the next request
finds the edit's vectors. The candidate is published under the pipeline
lease once no refresh came for :data:`DEBOUNCE_SECONDS`, and when the app
stops.

A job publishes vectors of its own: the service follows the history's head
as the graph service does, every :data:`FOLLOW_SECONDS`, and checks a newer
one out in place of its candidate with what that held unpublished. Those
refreshes were of edits accepted before the job took the lease, so the
job's vectors cover them, or name an older graph generation than the one
served, and then the service reconciles them in the background. It does
the same once the graph serves a generation of a new epoch, which only a
restore publishes.

**Threads.** The candidate is a :class:`~auto_ontology.store.writer.Writer`
of the vectors lineage, whose connection lives on its owner thread. Writes
(refresh, reconcile, publish, follow) run one at a time, so a reconciliation
of an older generation never overwrites what a refresh of a newer one
wrote; a search runs beside them and beside other searches, and waits only
while the candidate is closed and opened again by a publish or replaced by a
follow. A background thread follows, publishes and reconciles; it is the
only one that holds the lease. An edit's refresh waits
:data:`REFRESH_WAIT_SECONDS` for a reconciliation in progress and is then
left to the next one, which the service starts at once.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Collection, Mapping, Sequence
from pathlib import Path
from typing import Any

from auto_ontology.dal.types import new_id
from auto_ontology.store import context, history
from auto_ontology.store import lease as leases
from auto_ontology.store.errors import LeaseHeldError
from auto_ontology.store.history import Head
from auto_ontology.store.lease import (
    LEASE_SECONDS,
    PIPELINE_LEASE,
    POLL_SECONDS,
    RENEW_SECONDS,
    Lease,
)
from auto_ontology.store.lineage import Lineage
from auto_ontology.store.serving import GraphService
from auto_ontology.store.writer import Writer
from auto_ontology.vectors import render
from auto_ontology.vectors import reconcile as reconciling
from auto_ontology.vectors.documents import EmbeddingSpace
from auto_ontology.vectors.reconcile import Embedder, Reconciled
from auto_ontology.vectors.store import (
    Hit,
    StaleGraphError,
    Stored,
    VectorsStore,
    SharedLock,
)

logger = logging.getLogger(__name__)

#: Seconds without a refresh after which what the app refreshed is published.
DEBOUNCE_SECONDS = 30.0
#: How often the history's head is read for vectors a job published.
FOLLOW_SECONDS = 2.0
#: How long a failed background reconciliation waits before the next.
RETRY_SECONDS = 300.0
#: How long an edit's refresh waits for another write of the vectors.
REFRESH_WAIT_SECONDS = 10.0


class VectorsService:
    """The vectors of one system, kept by one app process beside its
    ``graph`` service, which serves the generations they are rendered from.

    ``base`` is a local directory of this process alone. ``holder`` names
    this process in the lease, as the graph service does. Nothing is opened
    before :meth:`start`. Any thread may call it.
    """

    def __init__(
        self,
        lineage: Lineage,
        base: Path,
        graph: GraphService,
        *,
        space: EmbeddingSpace,
        embed: Embedder,
        holder: str | None = None,
        lease_name: str = PIPELINE_LEASE,
        debounce_seconds: float = DEBOUNCE_SECONDS,
        follow_seconds: float = FOLLOW_SECONDS,
        ttl_seconds: float = LEASE_SECONDS,
        renew_seconds: float = RENEW_SECONDS,
        poll_seconds: float = POLL_SECONDS,
    ) -> None:
        self.space = space
        self.lineage = lineage
        self._graph = graph
        self._embed = embed
        self._holder = holder or leases.default_holder()
        self._lease_name = lease_name
        self._lease_timings = {
            "ttl_seconds": ttl_seconds,
            "renew_seconds": renew_seconds,
            "poll_seconds": poll_seconds,
        }
        self._debounce = debounce_seconds
        self._follow = follow_seconds
        # Never held: the candidate publishes under a lease taken for it.
        self._unheld = Lease(lease_name, new_id(), self._holder, ttl_seconds)
        self._writer = Writer(lineage, self._unheld, base / "vectors")
        self._store = VectorsStore.on(self._writer)
        #: One write of the candidate at a time.
        self._writing = threading.RLock()
        #: Shared by searches; exclusive while the candidate is closed.
        self._open = SharedLock()
        #: Guarded by ``_writing``.
        self._dirty_since: float | None = None
        self._changed_at = 0.0
        #: The graph generation the candidate is current for, ``None`` when
        #: unknown: what a publication records.
        self._through: Head | None = None
        #: The epoch of the graph served when the candidate was last checked
        #: out or followed a restore.
        self._epoch: int | None = None
        self._reconcile_due = False
        self._retry_at = 0.0
        self._stopping = threading.Event()
        self._worker: threading.Thread | None = None

    # -- life ---------------------------------------------------------------

    def start(self) -> None:
        """Check the vectors head out in :attr:`space` and start the
        background thread, which reconciles the vectors in the background
        when they were built for another graph generation than the one
        served. Raises what the check-out raises, leaving nothing open."""
        with self._writing:
            try:
                self._check_out()
            except BaseException:
                self._writer.close()
                raise
        self._stopping.clear()
        self._worker = threading.Thread(
            target=self._run, name="vectors-service", daemon=True
        )
        self._worker.start()

    def stop(self) -> None:
        """Stop the background thread, publish what is unpublished if the
        lease is free, and close the candidate. Never raises."""
        self._stopping.set()
        if self._worker is not None:
            self._worker.join()
            self._worker = None
        with self._writing:
            if self._dirty_since is not None:
                try:
                    self._publish()
                except Exception:
                    logger.exception(
                        "Could not publish the vectors at shutdown; the next "
                        "writer reconciles them"
                    )
            with self._open.exclusive():
                self._writer.close()

    def ready(self) -> bool:
        """Whether the vectors are of :attr:`space` and were built for a
        generation of the graph: chat answers that it cannot answer yet
        otherwise."""
        with self._open.shared():
            state = self._store.state()
        return state.space == self.space and state.graph is not None

    # -- the bound vectors' interface (auto_ontology.vectors.bound) ---------

    def search_documents(
        self,
        space: EmbeddingSpace,
        collection: str,
        vector: Sequence[float],
        top_k: int,
        where: Mapping[str, Any] | None = None,
        *,
        exclude: Collection[str] = (),
    ) -> list[tuple[Hit, Stored]]:
        with self._open.shared():
            return self._store.search_documents(
                space, collection, vector, top_k, where, exclude=exclude
            )

    def refresh(
        self, ids: Mapping[str, Collection[str]], *, drop_failed: bool = False
    ) -> Reconciled:
        """Refresh ``ids`` against the bound graph, an accepted generation:
        what an edit's :func:`~auto_ontology.store.context.after_commit`
        calls. Behind a write that outlasts :data:`REFRESH_WAIT_SECONDS` the
        refresh is left to a reconciliation, which starts at once, and
        nothing is reported done."""
        head = context.bound_head()
        if not self._writing.acquire(timeout=REFRESH_WAIT_SECONDS):
            logger.warning("The vectors are busy: %s is left to a reconciliation", ids)
            self.reconcile_soon()
            return Reconciled(0, 0, 0, 0, 0)
        try:
            with self._open.shared():
                found = reconciling.refresh(
                    self._store, self._embed, self.space, ids, drop_failed=drop_failed
                )
            self._changed(found)
            if found.failed:
                self._through = None
                self._reconcile_due = True
            elif self._through is not None and head is not None:
                self._through = head
        finally:
            self._writing.release()
        return found

    def reconcile(self, kinds: Sequence[str] = render.KINDS) -> Reconciled:
        """Reconcile ``kinds`` against the bound graph, recording the
        generation it is when every kind is current."""
        head = context.bound_head()
        every = set(kinds) >= set(render.KINDS)
        with self._writing, self._open.shared():
            built = self._store.state().graph
            found = reconciling.reconcile(
                self._store,
                self._embed,
                self.space,
                graph=head if every else None,
                kinds=kinds,
            )
            self._changed(found, self._store.state().graph != built)
            if every and not found.failed and head is not None:
                self._through = head
                self._reconcile_due = False
            elif found.failed:
                self._reconcile_due = True
        return found

    def reconcile_soon(self) -> None:
        """Have the background thread reconcile the vectors with the
        generation served, at its next turn. Never waits."""
        # Unlocked: a refresh that gave up waiting for the lock calls it.
        self._retry_at = 0.0
        self._reconcile_due = True

    def stored_ids(self, database_name: str) -> dict[str, set[str]]:
        with self._open.shared():
            return {
                kind: set(
                    self._store.ids(
                        renderer.collection, database_name=database_name, labels=[kind]
                    )
                )
                for kind, renderer in render.RENDERERS.items()
            }

    # -- the background thread ----------------------------------------------

    def _run(self) -> None:
        failing = False
        while not self._stopping.wait(self._follow):
            try:
                self._turn()
            except Exception:
                if not failing:
                    logger.exception(
                        "The vectors service's turn failed; it goes on every %s s",
                        self._follow,
                    )
                failing = True
            else:
                failing = False

    def _turn(self) -> None:
        with self._writing:
            head = history.head(self.lineage.store)
            if self._writer.head is None or head.position > self._writer.head.position:
                logger.info(
                    "Following vectors generation %d of the %s store",
                    head.generation,
                    self.lineage.store,
                )
                self._check_out()
            self._follow_restore()
            due = self._reconcile_due and time.monotonic() >= self._retry_at
            quiet = (
                self._dirty_since is not None
                and time.monotonic() - self._changed_at >= self._debounce
            )
        if due:
            self._reconcile_served()
        if quiet:
            with self._writing:
                try:
                    self._publish()
                except LeaseHeldError:
                    logger.info("The lease is held: the vectors are published later")

    def _reconcile_served(self) -> None:
        with context.reading(self._graph, vectors=self) as view:
            try:
                found = self.reconcile()
            except StaleGraphError:
                logger.exception("The vectors are of a newer graph than the one served")
                found = None
            logger.info(
                "Reconciled the vectors with graph generation %d: %s",
                view.head.generation,
                found,
            )
        if found is None or found.failed:
            with self._writing:
                self._retry_at = time.monotonic() + RETRY_SECONDS

    # -- under _writing -------------------------------------------------------

    def _changed(self, found: Reconciled, recorded: bool = False) -> None:
        """Note a write of the candidate, if ``found`` changed it or the
        graph generation it records was ``recorded`` anew."""
        if found.embedded or found.deleted or found.emptied or recorded:
            now = time.monotonic()
            self._changed_at = now
            if self._dirty_since is None:
                self._dirty_since = now

    def _check_out(self, *, closed: bool = False) -> None:
        """Replace the candidate by the head, which drops what it held
        unpublished. ``closed`` says the caller holds the candidate closed
        to searches already."""
        if closed:
            self._reopen()
        else:
            with self._open.exclusive():
                self._reopen()
        self._dirty_since = None
        built = self._store.state().graph
        served = self._graph.head
        self._epoch = served.epoch
        if built is not None and built.checkpoint == served.id:
            self._through = served
            self._reconcile_due = False
        else:
            self._through = None
            self._reconcile_due = True
            self._retry_at = 0.0

    def _follow_restore(self) -> None:
        """Make the vectors due for a reconciliation when the graph served
        is of another epoch than the one they were last made current in: a
        restore published an earlier generation, which the refreshes since
        were not about."""
        served = self._graph.head
        if served.epoch == self._epoch:
            return
        logger.info(
            "Graph generation %d starts epoch %d: the vectors are reconciled with it",
            served.generation,
            served.epoch,
        )
        self._epoch = served.epoch
        self._through = None
        self._reconcile_due = True
        self._retry_at = 0.0

    def _reopen(self) -> None:
        self._writer.reset()
        self._store.forget()
        if self._store.prepare(self.space):
            logger.info("The vectors store was of another space: emptied")

    def _publish(self) -> None:
        """Publish the candidate under the lease, recorded as built for the
        graph generation it is current for when that is known. Raises
        :class:`LeaseHeldError` when a job holds the lease; on any other
        failure the head is checked out again and the error raised."""
        self._follow_restore()
        with leases.held(
            self._lease_name, self._holder, wait_seconds=0, **self._lease_timings
        ) as lease:
            with self._open.exclusive():
                self._writer.lease = lease
                try:
                    if self._through is not None:
                        self._store.built_for(self._through)
                    head = self._writer.publish()
                except BaseException:
                    self._writer.lease = self._unheld
                    self._check_out(closed=True)
                    raise
                self._writer.lease = self._unheld
        self._dirty_since = None
        logger.info(
            "Published the app's vectors as generation %d, built for graph "
            "generation %s",
            head.generation,
            None if self._through is None else self._through.generation,
        )
