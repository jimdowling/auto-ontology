# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""How data-access code reaches the graph.

A data-access function calls :func:`graph` for its reads and writes, and wraps
what has to be one unit in :func:`graph_transaction`, the way it calls
``store()`` and ``write_transaction()`` of :mod:`auto_ontology.dal.session`
for RonDB. Which graph that is depends on who runs the function, and is bound
for a block:

  reading(service)  an app request that reads: one accepted generation for
                    all its calls. A write and a transaction block are
                    programming errors there.
  writing(service)  an app request that writes: reads and writes go to the
                    write's candidate, in the request's one transaction,
                    which a transaction block joins.
  job(writer, kind) a job, or a test: reads and writes go to the writer's
                    candidate. Outside a transaction block each statement
                    commits by itself.
  reading_snapshot(path)
                    a process that reads one accepted generation by itself,
                    a chat worker: as reading(service), on a directory the
                    process opens.

A binding that writes also says who writes (:func:`origin`): the provenance
every write stamps (:mod:`auto_ontology.store.provenance`). What has to wait
until a write is accepted, an embedding or a job start, is handed to
:func:`after_commit`. A binding may carry the vectors that go with its graph
(:func:`vectors`, :mod:`auto_ontology.vectors.bound`), which travel with it.

``reading`` and ``writing`` enter the service's block and bind it.
:func:`bound_reading` and :func:`bound_write` only bind, for a caller that
enters the block itself: the app's request dependency, which enters a write on
a worker thread and binds it in the request's task.

The binding is a context variable. A thread the caller starts does not get it
by itself: :func:`carry` gives it to the work handed to that thread, with the
caller's :func:`~auto_ontology.store.provenance.source` block.
"""

from __future__ import annotations

import copy
import logging
import threading
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NoReturn, ParamSpec, Protocol, TypeVar

from auto_ontology.store import provenance
from auto_ontology.store.provenance import Origin, Source
from auto_ontology.store.history import Head
from auto_ontology.store.serving import (
    WRITE_DEADLINE_SECONDS,
    GraphService,
    Reading,
    Snapshot,
    Write,
)
from auto_ontology.store.writer import Writer

logger = logging.getLogger(__name__)

P = ParamSpec("P")
T = TypeVar("T")

Effect = Callable[[], object]


class GraphContextError(RuntimeError):
    """The calling code asked for a graph its context does not give it: a
    programming error, not a state of the store."""


class GraphNotBoundError(GraphContextError):
    """No graph is bound to the calling context."""


class GraphReadOnlyError(GraphContextError):
    """A write, a transaction block or an effect after a commit in a request
    that was opened to read."""


class Graph(Protocol):
    """The graph of the calling context."""

    def read(
        self, query: str, parameters: dict[str, Any] | None = None
    ) -> list[dict[str, Any]]:
        """Run one Cypher statement that reads and return its rows."""
        ...

    def write(
        self, query: str, parameters: dict[str, Any] | None = None
    ) -> list[dict[str, Any]]:
        """Run one Cypher statement that writes and return its rows."""
        ...


@dataclass(frozen=True)
class Refusals:
    """How many calls the bindings of this process refused since it
    started, by the error they raised."""

    #: :class:`GraphNotBoundError`
    unbound: int
    #: :class:`GraphReadOnlyError`
    read_only: int

    @property
    def total(self) -> int:
        return self.unbound + self.read_only


_refused_lock = threading.Lock()
_refused = {"unbound": 0, "read_only": 0}


def _refuse(cause: str, error: GraphContextError) -> GraphContextError:
    with _refused_lock:
        _refused[cause] += 1
    return error


def refusals() -> Refusals:
    """The calls refused since the process started, from any thread.

    For tests: a refusal the code caught, as where a thread without the
    binding turns one into an empty result, shows only as a difference
    between two readings.
    """
    with _refused_lock:
        return Refusals(**_refused)


class Effects:
    """What a writing request deferred with :func:`after_commit`, to run
    once its write has been accepted (:func:`bound_write`), with the
    request's vectors bound.

    Safe to add to from several threads: work carried from the request
    defers into the request's effects.
    """

    def __init__(self, vectors: Any = None) -> None:
        self._lock = threading.Lock()
        self._pending: list[Effect] = []
        self._vectors = vectors

    def add(self, effect: Effect) -> None:
        with self._lock:
            self._pending.append(effect)

    def run(self, service: GraphService) -> None:
        """Run the effects deferred so far, each once and in the order they
        were deferred, under one :func:`reading` binding of ``service``.

        For the caller that entered the write, after its block ended without
        raising: never for a write that failed, whose effects are dropped. An
        effect that raises is logged and the next one runs, since the write
        it follows stands. An effect must not write through ``service``,
        whose writes are not reentrant.
        """
        with self._lock:
            pending, self._pending = self._pending, []
        if not pending:
            return
        with reading(service, vectors=self._vectors):
            for effect in pending:
                try:
                    effect()
                except Exception:
                    logger.exception("An effect of an accepted write failed")


class _Binding(Graph, Protocol):
    vectors: Any

    def transaction(self) -> AbstractContextManager[None]: ...

    def origin(self) -> Origin: ...

    def after_commit(self, effect: Effect) -> None: ...

    def confirm_writer(self) -> None: ...


class _ReadingRequest:
    def __init__(self, view: Reading | Snapshot, vectors: Any) -> None:
        self.read = view.read
        self.head = view.head
        self.vectors = vectors

    def write(self, query: str, parameters: dict[str, Any] | None = None) -> NoReturn:
        raise self._read_only()

    def transaction(self) -> NoReturn:
        raise self._read_only()

    def origin(self) -> NoReturn:
        raise self._read_only()

    def after_commit(self, effect: Effect) -> NoReturn:
        raise self._read_only()

    def confirm_writer(self) -> NoReturn:
        raise self._read_only()

    def _read_only(self) -> GraphContextError:
        return _refuse(
            "read_only",
            GraphReadOnlyError(
                "this request was opened with reading(), which serves an accepted "
                "generation: a route that writes has to be opened with writing()"
            ),
        )


class _WritingRequest:
    def __init__(
        self, write: Write, by: str | None, effects: Effects, vectors: Any
    ) -> None:
        self.read = write.read
        self.write = write.write
        self.after_commit = effects.add
        self.confirm_writer = write.lease.confirm
        self.vectors = vectors
        self._origin = Origin(
            Source.PERSON, by or write.operation_id, write.operation_id
        )

    def transaction(self) -> AbstractContextManager[None]:
        # The request is one transaction already.
        return nullcontext()

    def origin(self) -> Origin:
        return self._origin


class _Job:
    def __init__(self, writer: Writer, kind: str, vectors: Any) -> None:
        self.read = writer.execute
        self.write = writer.execute
        self.transaction = writer.transaction
        self.vectors = vectors
        self._writer = writer
        self._src = provenance.job_source(kind)

    def origin(self) -> Origin:
        # Read at each stamp: a publish starts the writer's next operation.
        return Origin(self._src, self._writer.lease.holder, self._writer.operation_id)

    def after_commit(self, effect: Effect) -> None:
        effect()

    def confirm_writer(self) -> None:
        self._writer.lease.confirm()


_bound: ContextVar[_Binding | None] = ContextVar("auto_ontology_graph", default=None)


@contextmanager
def _bind(binding: _Binding | None) -> Iterator[None]:
    token = _bound.set(binding)
    try:
        yield
    finally:
        _bound.reset(token)


def _require() -> _Binding:
    binding = _bound.get()
    if binding is None:
        raise _refuse(
            "unbound",
            GraphNotBoundError(
                "no graph is bound here: an app request binds one with "
                "reading(service) or writing(service), a job with "
                "job(writer, kind), and a thread started inside one of them "
                "gets it through carry()"
            ),
        )
    return binding


def bound_head() -> Head | None:
    """The accepted generation a reading binding reads, by its history row;
    ``None`` for a write or a job, which read a candidate, and with no
    binding. Never raises."""
    binding = _bound.get()
    return binding.head if isinstance(binding, _ReadingRequest) else None


def vectors() -> Any:
    """The vectors bound with the graph of the calling context
    (:mod:`auto_ontology.vectors.bound`), or ``None`` when its binding has
    none: a test, or a process that keeps no vectors.

    Raises :class:`GraphNotBoundError` when no graph is bound.
    """
    return _require().vectors


def graph() -> Graph:
    """The graph bound to the calling context.

    Raises :class:`GraphNotBoundError` when there is none. In a reading
    request its ``write`` raises :class:`GraphReadOnlyError`.
    """
    return _require()


@contextmanager
def graph_transaction() -> Iterator[None]:
    """Make the block one transaction on the bound graph. A block inside
    another joins the outermost one.

    In a job the outermost block commits when it ends and rolls back when it
    raises, and the calling thread holds the candidate for its length
    (:meth:`Writer.transaction <auto_ontology.store.writer.Writer.transaction>`).
    In a writing request the block joins the request's transaction: nothing is
    committed before the request's ``writing`` block ends, and nothing is
    rolled back unless the error leaves that block too. In both, after a
    statement fails relate lets the transaction do nothing but roll back, so
    an error from the graph has to leave the outermost block.

    Raises :class:`GraphReadOnlyError` in a reading request and
    :class:`GraphNotBoundError` without a binding.
    """
    with _require().transaction():
        yield


def origin() -> Origin:
    """Who writes in the calling context: the defaults of every provenance
    stamp (:func:`auto_ontology.store.cypher.stamp`).

    Raises :class:`GraphReadOnlyError` in a reading request and
    :class:`GraphNotBoundError` without a binding.
    """
    return _require().origin()


def after_commit(effect: Effect) -> None:
    """Run ``effect`` once what the calling context writes is accepted: an
    embedding, a job start, a cache to drop.

    In a writing request it is deferred: it runs after the request's write
    is accepted, in the order deferred, under a reading binding of the
    accepted generation, and never if the write fails
    (:meth:`Effects.run`). In a job it runs at once, on the calling thread,
    raising what it raises: a job's writes are the candidate's from the
    moment they are made. In a job's transaction block it runs inside the
    block, which holds the candidate while it runs.

    Raises :class:`GraphReadOnlyError` in a reading request and
    :class:`GraphNotBoundError` without a binding.
    """
    _require().after_commit(effect)


def confirm_writer() -> None:
    """Require the calling context's writer to hold its lease now, by the
    database's clock (:meth:`Lease.confirm
    <auto_ontology.store.lease.Lease.confirm>`): right before an effect
    outside the graph that only the lease's holder may have, such as a write
    of the alias feature groups, which no publication fences.

    Raises :class:`~auto_ontology.store.errors.LeaseLostError` when it does
    not, :class:`GraphReadOnlyError` in a reading request and
    :class:`GraphNotBoundError` without a binding.
    """
    _require().confirm_writer()


def carry(work: Callable[P, T]) -> Callable[P, T]:
    """``work`` with the caller's binding, for a thread the caller starts:
    ``pool.submit(carry(work), ...)``.

    The binding, and the caller's
    :func:`~auto_ontology.store.provenance.source` block, are taken when
    ``carry`` is called, and are in place during each call of what it
    returns. In a job, what the threads then do comes
    under the thread rule of :mod:`auto_ontology.store.writer`: a thread
    inside :func:`graph_transaction` holds the candidate, and must not wait
    for carried work that uses the graph.
    """
    binding = _bound.get()
    override = provenance.current()

    def carried(*args: P.args, **kwargs: P.kwargs) -> T:
        with _bind(binding), provenance.restored(override):
            return work(*args, **kwargs)

    return carried


@contextmanager
def with_vectors(vectors: Any) -> Iterator[None]:
    """Bind the calling context's graph again for the block, carrying
    ``vectors``: a test that gives its graph a vectors store. Raises
    :class:`GraphNotBoundError` without a graph binding."""
    binding = copy.copy(_require())
    binding.vectors = vectors
    with _bind(binding):
        yield


@contextmanager
def reading(service: GraphService, *, vectors: Any = None) -> Iterator[Reading]:
    """Bind one accepted generation of ``service``, and ``vectors``, for the
    block: an app request that reads (:meth:`GraphService.reading
    <auto_ontology.store.serving.GraphService.reading>`)."""
    with service.reading() as view, bound_reading(view, vectors=vectors):
        yield view


@contextmanager
def bound_reading(
    view: Reading | Snapshot, *, vectors: Any = None
) -> Iterator[Reading | Snapshot]:
    """Bind ``view`` for the block, as :func:`reading` does, without pinning
    anything: the caller pinned it and unpins it after the block."""
    with _bind(_ReadingRequest(view, vectors)):
        yield view


@contextmanager
def reading_snapshot(
    path: Path, *, readers: int = 1, vectors: Any = None
) -> Iterator[Snapshot]:
    """Open the closed store at ``path`` read-only and bind it for the block,
    as :func:`reading` does: a process that reads one accepted generation by
    itself, a chat worker, for its whole life.

    The directory has to stay until the block ends: the app keeps it with
    :meth:`GraphService.lend <auto_ontology.store.serving.GraphService.lend>`
    or :meth:`~auto_ontology.store.serving.GraphService.reading`. The block
    opens the store with one reader thread, and up to ``readers`` when calls
    overlap; it closes them when it ends. Raises what ``relate.connect``
    raises, leaving nothing open.
    """
    with (
        Snapshot(path, readers, "snapshot") as snapshot,
        bound_reading(snapshot, vectors=vectors),
    ):
        yield snapshot


@contextmanager
def writing(
    service: GraphService,
    operation_id: str | None = None,
    *,
    by: str | None = None,
    deadline_seconds: float = WRITE_DEADLINE_SECONDS,
    vectors: Any = None,
) -> Iterator[Write]:
    """Bind a write of ``service``, and ``vectors``, for the block: an app
    request that writes.

    What the block writes is stamped as a person's, by ``by``, the member's
    user name, or by the operation when no user is given, and with the
    write's operation id as ``gen``, which the history row records too.

    The binding ends with the block, before the write is committed and
    published. Raises, and leaves the new head in :attr:`Write.head
    <auto_ontology.store.serving.Write.head>`, as :meth:`GraphService.writing
    <auto_ontology.store.serving.GraphService.writing>` does. Once the write
    is accepted, the effects the block deferred with :func:`after_commit` run
    before this returns (:meth:`Effects.run`).
    """
    with service.writing(operation_id, deadline_seconds=deadline_seconds) as write:
        with bound_write(write, by=by, vectors=vectors) as effects:
            yield write
    effects.run(service)


@contextmanager
def bound_write(
    write: Write, *, by: str | None = None, vectors: Any = None
) -> Iterator[Effects]:
    """Bind ``write`` for the block, as :func:`writing` does, without
    entering or ending it: the caller entered it with
    :meth:`GraphService.writing
    <auto_ontology.store.serving.GraphService.writing>` and ends it after the
    block.

    Yields what the bound code defers with :func:`after_commit`; the caller
    runs it with :meth:`Effects.run` once the write is accepted, and drops it
    when the write fails.
    """
    effects = Effects(vectors)
    with _bind(_WritingRequest(write, by, effects, vectors)):
        yield effects


@contextmanager
def job(writer: Writer, kind: str, *, vectors: Any = None) -> Iterator[Writer]:
    """Bind the candidate of ``writer``, and ``vectors``, for the block: a
    job of ``kind``, or a test.

    What the block writes is stamped with the kind's source
    (:data:`~auto_ontology.store.provenance.JOB_SOURCES`), by the lease's
    holder, the job run, and with the writer's
    :attr:`~auto_ontology.store.writer.Writer.operation_id` as ``gen``.

    The binding follows the writer through :meth:`Writer.publish
    <auto_ontology.store.writer.Writer.publish>` and :meth:`Writer.reset
    <auto_ontology.store.writer.Writer.reset>`, which stay the job's own
    calls, outside any transaction block. Raises ``ValueError`` for a kind
    that has no source.
    """
    with _bind(_Job(writer, kind, vectors)):
        yield writer
