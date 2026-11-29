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

A binding that writes also says who writes (:func:`origin`): the provenance
every write stamps (:mod:`auto_ontology.store.provenance`).

The binding is a context variable. A thread the caller starts does not get it
by itself: :func:`carry` gives it to the work handed to that thread, with the
caller's :func:`~auto_ontology.store.provenance.source` block.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager, nullcontext
from contextvars import ContextVar
from typing import Any, NoReturn, ParamSpec, Protocol, TypeVar

from auto_ontology.store import provenance
from auto_ontology.store.provenance import Origin, Source
from auto_ontology.store.serving import (
    WRITE_DEADLINE_SECONDS,
    GraphService,
    Reading,
    Write,
)
from auto_ontology.store.writer import Writer

P = ParamSpec("P")
T = TypeVar("T")


class GraphContextError(RuntimeError):
    """The calling code asked for a graph its context does not give it: a
    programming error, not a state of the store."""


class GraphNotBoundError(GraphContextError):
    """No graph is bound to the calling context."""


class GraphReadOnlyError(GraphContextError):
    """A write, or a transaction block, in a request that was opened to read."""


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


class _Binding(Graph, Protocol):
    def transaction(self) -> AbstractContextManager[None]: ...

    def origin(self) -> Origin: ...


class _ReadingRequest:
    def __init__(self, view: Reading) -> None:
        self.read = view.read

    def write(self, query: str, parameters: dict[str, Any] | None = None) -> NoReturn:
        raise self._read_only()

    def transaction(self) -> NoReturn:
        raise self._read_only()

    def origin(self) -> NoReturn:
        raise self._read_only()

    def _read_only(self) -> GraphReadOnlyError:
        return GraphReadOnlyError(
            "this request was opened with reading(), which serves an accepted "
            "generation: a route that writes has to be opened with writing()"
        )


class _WritingRequest:
    def __init__(self, write: Write, by: str | None) -> None:
        self.read = write.read
        self.write = write.write
        self._origin = Origin(
            Source.PERSON, by or write.operation_id, write.operation_id
        )

    def transaction(self) -> AbstractContextManager[None]:
        # The request is one transaction already.
        return nullcontext()

    def origin(self) -> Origin:
        return self._origin


class _Job:
    def __init__(self, writer: Writer, kind: str) -> None:
        self.read = writer.execute
        self.write = writer.execute
        self.transaction = writer.transaction
        self._writer = writer
        self._src = provenance.job_source(kind)

    def origin(self) -> Origin:
        # Read at each stamp: a publish starts the writer's next operation.
        return Origin(self._src, self._writer.lease.holder, self._writer.operation_id)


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
        raise GraphNotBoundError(
            "no graph is bound here: an app request binds one with "
            "reading(service) or writing(service), a job with "
            "job(writer, kind), and a thread started inside one of them gets "
            "it through carry()"
        )
    return binding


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
def reading(service: GraphService) -> Iterator[Reading]:
    """Bind one accepted generation of ``service`` for the block: an app
    request that reads (:meth:`GraphService.reading
    <auto_ontology.store.serving.GraphService.reading>`)."""
    with service.reading() as view, _bind(_ReadingRequest(view)):
        yield view


@contextmanager
def writing(
    service: GraphService,
    operation_id: str | None = None,
    *,
    by: str | None = None,
    deadline_seconds: float = WRITE_DEADLINE_SECONDS,
) -> Iterator[Write]:
    """Bind a write of ``service`` for the block: an app request that writes.

    What the block writes is stamped as a person's, by ``by``, the member's
    user name, or by the operation when no user is given, and with the
    write's operation id as ``gen``, which the history row records too.

    The binding ends with the block, before the write is committed and
    published. Raises, and leaves the new head in :attr:`Write.head
    <auto_ontology.store.serving.Write.head>`, as :meth:`GraphService.writing
    <auto_ontology.store.serving.GraphService.writing>` does.
    """
    with service.writing(operation_id, deadline_seconds=deadline_seconds) as write:
        with _bind(_WritingRequest(write, by)):
            yield write


@contextmanager
def job(writer: Writer, kind: str) -> Iterator[Writer]:
    """Bind the candidate of ``writer`` for the block: a job of ``kind``, or
    a test.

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
    with _bind(_Job(writer, kind)):
        yield writer
