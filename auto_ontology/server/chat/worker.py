# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Long-lived prewarmed agent subprocess + a single-slot warm pool.

The agent pipeline is sync Python that spends most of its time inside
C-level calls (psycopg, httpx, embedding clients). We can't interrupt
those from another Python thread, so cancellation has to go through the
OS via process kill — same constraint as before.

What's new vs. spawn-per-request: we keep **one** subprocess alive
between requests. It imports the agent and builds the
retriever/connector singletons once, then loops on an input queue:
``("ask", question)`` → stream agent events on the output queue → idle
again. The cold-start cost is paid at server boot and at each cancel
(when we kill+respawn), not per request.

The router (see ``router.py``) now allows one in-flight stream *per
conversation* rather than one globally, so any number of conversations may
run concurrently. This pool still only keeps a single warm standby: the
first conversation to ask finds it prewarmed, and any additional concurrent
conversations simply pay a cold start (``acquire()`` spawns a fresh
subprocess on demand) — there is no cap on how many can run at once, just
no more than one pre-warmed spare at a time.

A worker reads one accepted generation of the graph store for its whole
life. The subprocess opens that
generation's directory read-only itself, so its open, and every read of
every question, cost the app nothing; the app keeps the directory, and only
the directory, while the worker lives (:meth:`GraphService.lend
<auto_ontology.store.serving.GraphService.lend>`). The pool tags each worker
with its generation and hands out, takes back and keeps as the standby only a
worker of the generation the service serves; a new generation replaces the
standby (:meth:`GraphService.on_served
<auto_ontology.store.serving.GraphService.on_served>`), and a chat in flight
finishes on the generation it started on.

A worker holds no vectors: its searches go to the app's over a local socket
(:mod:`auto_ontology.vectors.remote`), and their hits are checked against the
generation the worker reads.
"""

from __future__ import annotations

import logging
import multiprocessing as mp
import os
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path
from queue import Empty
from typing import TYPE_CHECKING, Any, Generator

from auto_ontology.store.errors import ServiceStoppedError

if TYPE_CHECKING:
    from auto_ontology.store.history import Head
    from auto_ontology.store.serving import GraphService
    from auto_ontology.vectors.remote import Address

logger = logging.getLogger(__name__)

# Wire-format tags. ``ready`` is sent once after imports + retriever/connector
# init complete, so the pool can tell a warming worker from a fully usable
# one (the parent doesn't strictly *need* to wait — submit() will just block
# on the worker's in_queue.get() until the loop runs — but knowing readiness
# helps with logging/health checks).
_TAG_READY = "ready"
_TAG_EVENT = "event"
_TAG_DONE = "done"
_TAG_ERROR = "error"

# Inbound message tags (parent → worker).
_MSG_ASK = "ask"

#: The event carrying what the worker knows of the answer's sources, read in
#: its own generation: the first phase's fields of the record and
#: ``connections``, the data source each database is read through. The
#: router keeps it for the sources record and streams it to nobody.
SOURCES_EVENT = "worker_sources"

# How often events() polls the outbound queue. Doubles as the heartbeat
# cadence the router uses to write SSE comments.
_QUEUE_POLL_S = 0.25

# Grace window between SIGTERM and SIGKILL.
_TERMINATE_GRACE_S = 1.0


@dataclass(frozen=True)
class Pinned:
    """The accepted generation a worker reads: the directory it opens
    read-only, which the app keeps while the worker lives, and the
    generation's checkpoint id; and where it searches the app's vectors,
    ``None`` in an app that keeps none."""

    path: str
    generation: str
    vectors: Address | None = None


def _refusals_since() -> Callable[[], None]:
    """A check that raises :class:`~auto_ontology.store.context.GraphContextError`
    when the graph refused a call since this was called, in any thread of the
    process, so that a refusal the code which met it turned into an empty
    result (no acronyms, no connectors) never becomes an answer."""
    from auto_ontology.store import context

    before = context.refusals()

    def check() -> None:
        now = context.refusals()
        if now.total > before.total:
            raise context.GraphContextError(
                f"the chat worker's graph refused {now.unbound - before.unbound} "
                f"call(s) with no graph bound and {now.read_only - before.read_only} "
                "write(s), and the code that met the refusal went on without "
                "the graph: a thread started without carry(), or an except that "
                "swallowed a GraphContextError"
            )

    return check


@contextmanager
def _graph_of(pinned: Pinned | None) -> Iterator[None]:
    """Bind the generation ``pinned`` names for the block, opened read-only by
    this process on a reader thread of its own, with the app's vectors.
    Without ``pinned`` nothing is bound, and the worker's first read of the
    graph is refused. Raises what opening the directory raises."""
    if pinned is None:
        yield
        return
    from auto_ontology.store import context
    from auto_ontology.vectors.remote import RemoteVectors

    # As the app's graph service does: relate 1.4.0 otherwise loads on a pool
    # of threads, one per core, that stays after the open.
    os.environ.setdefault("RELATE_LOAD_THREADS", "1")
    vectors = None if pinned.vectors is None else RemoteVectors(pinned.vectors)
    try:
        with context.reading_snapshot(Path(pinned.path), vectors=vectors):
            yield
    finally:
        if vectors is not None:
            vectors.close()


def _worker_loop(
    in_q: "mp.Queue[tuple[str, Any]]",
    out_q: "mp.Queue[tuple[str, Any]]",
    pinned: Pinned | None = None,
) -> None:
    """Subprocess entry: import once, then process ``ask`` messages forever.

    Every graph read of the process, at init and for every question, reads
    ``pinned``; a call the graph refused fails the init or
    the question it happened in, even where the code that met it carried on.
    """

    # `multiprocessing` with the `spawn` start method does NOT inherit the
    # parent's logging configuration — the child runs straight into this
    # function, never executing the parent's `logging.basicConfig` call in
    # `auto_ontology.server.__main__`. Without re-applying it here, INFO-level logs
    # from the agent ("Final answer (Xs):", per-step traces, etc.) are
    # silently dropped because Python's default root level is WARNING.
    # Subprocess stdout/stderr are inherited from the parent, so once
    # configured, log lines flow into the same terminal as everything else.
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    with ExitStack() as process:
        _serve(in_q, out_q, lambda: process.enter_context(_graph_of(pinned)))


def _serve(
    in_q: "mp.Queue[tuple[str, Any]]",
    out_q: "mp.Queue[tuple[str, Any]]",
    open_graph: Callable[[], object],
) -> None:
    """Import once, then process ``ask`` messages forever. ``open_graph``
    binds the process's graph, first thing in the init."""
    try:
        open_graph()
        refused = _refusals_since()
        from auto_ontology.retrieval.text_to_sql.main import (
            stream_agent_response,
        )
        from auto_ontology.retrieval.text_to_sql.follow_up import resolve_follow_up

        from auto_ontology.connectors import get_connectors
        from auto_ontology.utils.llm_invoke import (
            get_llm_client,
            get_non_reasoning_llm_client,
        )
        from auto_ontology.utils import (
            get_data_objects_retriever,
            get_semantic_objects_retriever,
        )
        from auto_ontology.server.chat.settings_dal import (
            fetch_acronyms,
            fetch_custom_prompts,
        )
        from auto_ontology.server.chat.entity_phase import (
            configured as configured_entity_phase,
        )
        from auto_ontology.server.chat.sources import data_sources_by_database

        # Eagerly build the heavyweights so they're hot before the first ask.
        data_retriever = get_data_objects_retriever()
        semantic_retriever = get_semantic_objects_retriever()
        connectors = get_connectors()
        entity_phase = configured_entity_phase()
        try:
            follow_up_llm = get_non_reasoning_llm_client(max_tokens=1024)
        except Exception:
            try:
                follow_up_llm = get_llm_client(max_tokens=1024)
            except Exception:
                logger.exception(
                    "No LLM available for follow-up resolution; using raw questions"
                )
                follow_up_llm = None
        refused()
    except BaseException as exc:  # noqa: BLE001 — surface init failure to parent
        logger.exception("Worker init failed")
        try:
            out_q.put((_TAG_ERROR, f"Worker init failed: {exc}"))
            out_q.put((_TAG_DONE, None))
        except Exception:  # noqa: BLE001
            pass
        return

    try:
        out_q.put((_TAG_READY, None))
    except Exception:  # noqa: BLE001
        return

    while True:
        try:
            message = in_q.get()
        except (EOFError, OSError):
            return
        if not isinstance(message, tuple) or len(message) != 2:
            continue
        tag, payload = message
        if tag != _MSG_ASK:
            continue

        (
            question,
            prediction,
            target_db,
            conversation_history,
            evidence,
            read_personal,
        ) = payload
        try:
            refused = _refusals_since()
            # Connections are resolved once at worker init. If that
            # lookup came back empty — the store not yet reachable when this
            # subprocess booted, or the first connection created afterwards —
            # the snapshot would stay empty for the life of the process and
            # every question would fail with "missing required 'connectors'"
            # until the pod restarted. Re-resolve lazily so the worker heals
            # itself; get_connectors() caches a non-empty result and only
            # retries while there is nothing to cache, so this costs nothing
            # on the normal path.
            #
            if not connectors:
                connectors = get_connectors()

            is_follow_up, processing_question = resolve_follow_up(
                question=question,
                history=conversation_history,
                llm=follow_up_llm,
            )
            logger.info(
                "Conversation context resolution: follow_up=%s processing_question=%s",
                is_follow_up,
                processing_question,
            )
            custom_prompts = fetch_custom_prompts()
            resolved = entity_phase.run(
                processing_question,
                read_personal=read_personal,
                database=target_db
                or (
                    getattr(connectors[0], "database_name", None)
                    if len(connectors) == 1
                    else None
                ),
            )
            connections = data_sources_by_database()
            refused()
            out_q.put(
                (
                    _TAG_EVENT,
                    {
                        "type": SOURCES_EVENT,
                        **resolved.record(),
                        "connections": connections,
                    },
                )
            )

            agent_payload = {
                "question": question,
                "evidence": evidence or "",
                "processing_question": processing_question,
                "prediction": prediction,
                "data_retriever": data_retriever,
                "semantic_retriever": semantic_retriever,
                "connectors": connectors,
                "acronyms": fetch_acronyms(),
                "custom_prompts": custom_prompts,
            }
            if target_db:
                agent_payload["target_db"] = target_db
            if resolved.anchors:
                agent_payload["value_anchors"] = resolved.anchors
            refused()
            for event in stream_agent_response(agent_payload):
                refused()
                out_q.put((_TAG_EVENT, event))
        except BaseException as exc:  # noqa: BLE001 — surface to parent
            logger.exception("Agent run failed")
            try:
                out_q.put((_TAG_ERROR, str(exc)))
            except Exception:  # noqa: BLE001
                pass
        finally:
            try:
                out_q.put((_TAG_DONE, None))
            except Exception:  # noqa: BLE001
                pass


class PrewarmedWorker:
    """A subprocess running ``_worker_loop`` — imports done, ready to ask.

    Lifecycle:

        worker = PrewarmedWorker(service)  # spawns subprocess; returns immediately
        worker.submit(question)     # enqueue question
        for event in worker.events():  # iterate until DONE / proc death
            ...
        # Optionally reuse: worker is now idle, can take another submit().
        worker.kill()               # SIGTERM → SIGKILL, then the loan ends; idempotent
    """

    def __init__(
        self, service: GraphService | None = None, vectors: Address | None = None
    ) -> None:
        """Spawn the subprocess and return at once.

        With ``service``, the app's graph service, the subprocess opens the
        generation the service serves now and reads it for its whole life;
        the service keeps its directory until :meth:`kill`. ``vectors`` is
        where it searches the app's vectors. Raises
        :class:`~auto_ontology.store.errors.ServiceStoppedError` unless the
        service is running.
        """
        #: The generation the subprocess reads; ``None`` without a service.
        self.pinned: Pinned | None = None
        self._pin = ExitStack()
        if service is not None:
            loan = self._pin.enter_context(service.lend())
            self.pinned = Pinned(str(loan.path), loan.head.id, vectors)
        # Set by ``drain_until_ready`` when the subprocess reports an init
        # error or exits before sending READY; ``events()`` raises it.
        self._startup_error: str | None = None
        try:
            self._spawn(self.pinned)
        except BaseException:
            self._pin.close()
            raise

    @property
    def generation(self) -> str | None:
        """The checkpoint id of the generation the worker reads; ``None``
        without a service."""
        return self.pinned.generation if self.pinned is not None else None

    def _spawn(self, pinned: Pinned | None) -> None:
        self._ctx = mp.get_context("spawn")
        self._in_q: "mp.Queue[tuple[str, Any]]" = self._ctx.Queue()
        self._out_q: "mp.Queue[tuple[str, Any]]" = self._ctx.Queue()
        self._proc = self._ctx.Process(
            target=_worker_loop,
            args=(self._in_q, self._out_q, pinned),
            daemon=True,
        )
        self._proc.start()

    def is_alive(self) -> bool:
        return self._proc.is_alive()

    @property
    def startup_error(self) -> str | None:
        """Why the subprocess failed to start, or None if it hasn't failed."""
        return self._startup_error

    def submit(
        self,
        question: str,
        prediction: bool | None = None,
        target_db: str | None = None,
        conversation_history: list[dict[str, str | None]] | None = None,
        evidence: str | None = None,
        read_personal: bool = False,
    ) -> None:
        """Ask *question*, optionally forcing the prediction/SQL branch.

        *prediction* mirrors the API parameter: True or False skips the
        classification step, None classifies as usual.
        *target_db* scopes the run to one connected database when set.
        *evidence* is optional authoritative evidence kept separate from
        the question. *read_personal* is whether the asking member may read
        the values of columns tagged ``PII``, which the names in the
        question are then also resolved against.

        A worker whose startup failed has no child reading the input pipe, so
        nothing is queued. ``events()`` then reports the startup error.
        """
        if self._startup_error is not None:
            return
        self._in_q.put(
            (
                _MSG_ASK,
                (
                    question,
                    prediction,
                    target_db,
                    conversation_history or [],
                    evidence,
                    read_personal,
                ),
            )
        )

    def events(self) -> Generator[dict[str, Any] | None, None, None]:
        """Yield agent events for the current question.

        ``None`` is yielded when the queue is empty so the router can write
        an SSE heartbeat comment to keep proxies/load balancers happy.
        Returns when the worker emits ``done`` or the subprocess dies.
        Raises ``RuntimeError`` on worker-reported errors, and right away if
        the worker failed to start.
        """

        if self._startup_error is not None:
            raise RuntimeError(f"chat worker failed to start: {self._startup_error}")
        while True:
            try:
                tag, value = self._out_q.get(timeout=_QUEUE_POLL_S)
            except Empty:
                if not self._proc.is_alive():
                    return
                yield None
                continue
            if tag == _TAG_DONE:
                return
            if tag == _TAG_ERROR:
                raise RuntimeError(value)
            if tag == _TAG_READY:
                # Drained from a previous-readiness or warm-replay; ignore.
                continue
            yield value  # _TAG_EVENT

    def drain_until_ready(self, timeout: float | None = None) -> bool:
        """Block until the subprocess has finished its imports.

        Returns True once the worker reports READY. Returns False when the
        worker reports an init error or exits before READY — both record
        ``startup_error`` — or when *timeout* elapses while it is still
        warming. The queue is polled so a child that dies during startup
        (import error, bad environment, OOM) ends the wait instead of
        blocking it forever.
        """

        deadline = None if timeout is None else time.monotonic() + timeout
        while True:
            wait = _QUEUE_POLL_S
            if deadline is not None:
                wait = min(wait, max(deadline - time.monotonic(), 0.0))
            try:
                tag, value = self._out_q.get(timeout=wait)
            except Empty:
                if not self._proc.is_alive():
                    # The child may have queued its error just before exiting.
                    try:
                        tag, value = self._out_q.get_nowait()
                    except Empty:
                        self._startup_error = (
                            "worker exited during startup "
                            f"(exit code {self._proc.exitcode})"
                        )
                        return False
                elif deadline is not None and time.monotonic() >= deadline:
                    return False
                else:
                    continue
            if tag == _TAG_READY:
                return True
            if tag == _TAG_ERROR:
                self._startup_error = str(value)
                return False
            # Nothing else is sent before READY; ignore anything stray.

    def kill(self) -> None:
        """Stop the subprocess, then end the loan of its generation's
        directory, which may go from then on. Idempotent; the worker's one
        holder calls it."""
        proc = self._proc
        if proc.is_alive():
            proc.terminate()
            proc.join(timeout=_TERMINATE_GRACE_S)
            if proc.is_alive():
                proc.kill()
                proc.join(timeout=_TERMINATE_GRACE_S)
        self._pin.close()


class WarmPool:
    """Maintains exactly one prewarmed standby worker.

    * ``acquire()`` — take the standby (or cold-start synchronously if it
      isn't there yet); does NOT immediately spawn a replacement, since the
      caller decides whether the acquired worker will be returned (natural
      end) or killed (cancel).
    * ``return_alive(w)`` — request finished naturally; if ``w`` is still
      alive, put it back as the standby (no fresh spawn needed). Otherwise
      spawn a new standby.
    * ``replace(w)`` — request was cancelled; kill ``w`` and spawn a new
      standby in the background.

    All spawn work happens off the request thread so we never block a POST
    on subprocess startup unless the standby genuinely isn't there yet.

    With ``service``, the app's graph service, each worker reads
    the generation the service served when it was spawned, and the pool deals
    only in workers of the generation it serves now: ``acquire()`` kills a
    standby of an older one and cold-starts, ``return_alive`` kills a worker
    whose generation was superseded while it answered, and every generation
    the service serves from now on replaces the standby, on a thread of the
    pool's. One replacement warms at a time: the generations served while
    it warms are covered by one more, for the newest, rather than by a
    worker each, which a burst of edits would otherwise start at once.
    """

    def __init__(
        self, service: GraphService | None = None, vectors: Address | None = None
    ) -> None:
        self._lock = threading.Lock()
        #: The app's graph service the workers read; ``None`` only in the
        #: pool's own tests, whose workers read no graph.
        self.service = service
        #: Where the workers search the app's vectors.
        self.vectors = vectors
        self._standby: PrewarmedWorker | None = None
        #: Whether a replacement of the standby is warming; guarded by ``_lock``.
        self._renewing = False
        self._stop_listening: Callable[[], None] | None = None
        if service is not None:
            self._stop_listening = service.on_served(self._served)
        self._spawn_async()

    def _current(self, worker: PrewarmedWorker) -> bool:
        """Whether ``worker`` reads the generation served now; never, once
        the service has stopped."""
        if self.service is None:
            return True
        try:
            return worker.generation == self.service.head.id
        except ServiceStoppedError:
            return False

    def _spawn_async(self) -> None:
        threading.Thread(target=self._spawn_sync, daemon=True).start()

    def _spawn_sync(self) -> None:
        worker = PrewarmedWorker(self.service, self.vectors)
        # Block here (off the request path) until imports complete, so
        # ``acquire()`` is more likely to hand back a fully warm worker.
        # We don't enforce a timeout — initial imports can be slow on
        # cold caches and we'd rather wait than serve a half-warm one.
        if not worker.drain_until_ready():
            # Don't keep a worker that failed to start as the standby;
            # ``acquire()`` cold-starts one and reports the failure.
            logger.error(
                "Standby chat worker failed to start: %s", worker.startup_error
            )
            worker.kill()
            return
        with self._lock:
            if self._standby is None and self._current(worker):
                self._standby = worker
                return
        # A concurrent return_alive filled the slot first, or a newer
        # generation was served meanwhile and its listener spawns the
        # standby: drop the spare.
        worker.kill()

    def _served(self, head: Head) -> None:
        with self._lock:
            stale = self._standby
            if stale is not None and stale.generation == head.id:
                return
            self._standby = None
            renewing, self._renewing = self._renewing, True
        if renewing:
            if stale is not None:
                threading.Thread(target=stale.kill, daemon=True).start()
            return
        threading.Thread(target=self._renew, args=(stale,), daemon=True).start()

    def _renew(self, stale: PrewarmedWorker | None) -> None:
        # The old one goes first: the pod has the least room for two
        # workers' graphs at once.
        if stale is not None:
            stale.kill()
        while True:
            try:
                worker = PrewarmedWorker(self.service, self.vectors)
            except ServiceStoppedError:
                with self._lock:
                    self._renewing = False
                return
            ready = worker.drain_until_ready()
            with self._lock:
                kept = ready and self._standby is None and self._current(worker)
                if kept:
                    self._standby = worker
                again = ready and self._standby is None and self._superseded(worker)
                if not again:
                    self._renewing = False
            if kept:
                return
            if not ready:
                logger.error(
                    "Standby chat worker failed to start: %s", worker.startup_error
                )
            worker.kill()
            if not again:
                return

    def _superseded(self, worker: PrewarmedWorker) -> bool:
        """Whether the service serves another generation than ``worker``
        reads; never once the service has stopped."""
        if self.service is None:
            return False
        try:
            return worker.generation != self.service.head.id
        except ServiceStoppedError:
            return False

    def acquire(self) -> PrewarmedWorker:
        with self._lock:
            w = self._standby
            self._standby = None
        if w is not None and w.is_alive() and self._current(w):
            return w
        if w is not None:
            w.kill()
        # Standby missing/dead/stale — pay cold start synchronously this once.
        w = PrewarmedWorker(self.service, self.vectors)
        if not w.drain_until_ready():
            # Hand the failed worker back anyway: its ``events()`` raises the
            # startup error, which the router streams as an error event, and
            # releasing it spawns a replacement standby.
            logger.error("Chat worker failed to start: %s", w.startup_error)
            w.kill()
        return w

    def return_alive(self, worker: PrewarmedWorker) -> None:
        if not worker.is_alive():
            worker.kill()
            self._spawn_async()
            return
        if not self._current(worker):
            # Its generation was superseded while it answered; the listener
            # of the new one spawned the standby.
            worker.kill()
            return
        with self._lock:
            if self._standby is None:
                self._standby = worker
                return
        worker.kill()

    def replace(self, worker: PrewarmedWorker) -> None:
        worker.kill()
        with self._lock:
            if self._standby is not None and self._standby.is_alive():
                return
        self._spawn_async()

    def shutdown(self) -> None:
        """Tear down on server shutdown so we don't leak orphaned subprocs."""

        if self._stop_listening is not None:
            self._stop_listening()
        with self._lock:
            standby = self._standby
            self._standby = None
        if standby is not None:
            standby.kill()


_pool: WarmPool | None = None
_pool_lock = threading.Lock()


def start_pool(service: GraphService, vectors: Address | None = None) -> WarmPool:
    """Start the app's pool, for the app's lifespan, and its first standby.

    ``service`` is the app's running graph service, whose generations the
    workers read (:class:`WarmPool`), and ``vectors`` where they search the
    app's vectors; the lifespan calls :func:`shutdown_pool` before it stops
    the service. Raises ``RuntimeError`` when the pool is running already.
    """
    global _pool
    with _pool_lock:
        if _pool is not None:
            raise RuntimeError("the chat worker pool is running already")
        _pool = WarmPool(service, vectors)
        return _pool


def get_pool() -> WarmPool:
    """The app's pool, which :func:`start_pool` starts. Raises
    ``RuntimeError`` until then."""
    with _pool_lock:
        if _pool is None:
            raise RuntimeError(
                "the chat worker pool is not running: the app's lifespan starts "
                "it with start_pool(app.state.graph)"
            )
        return _pool


def shutdown_pool() -> None:
    global _pool
    with _pool_lock:
        pool = _pool
        _pool = None
    if pool is not None:
        pool.shutdown()
