# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""How an app request reaches the ontology graph (switch design 3.1).

``route_graph.json`` lists every ``/api`` route, keyed as
``route_permissions.json`` is (:func:`~auto_ontology.server.authz.route_key`),
with what :func:`bind_graph` gives it:

  read    one accepted generation, pinned for the request
          (:func:`auto_ontology.store.context.reading`)
  write   one write of the graph service: the request's graph calls are one
          transaction on a candidate, published when the route returns and
          discarded when it raises, ``HTTPException`` included; what the
          route defers with :func:`after_commit` runs once the write is
          accepted, before the response is sent
  manual  nothing: the route binds itself with :func:`writing` and
          :func:`reading`, around the part of its work that needs the graph
  none    nothing: the route touches RonDB or the chat files only, or no
          store

Each binding carries the app's vectors (``app.state.vectors``), searched by
the request and refreshed by its writes' effects.

All of it only in an app that has a graph service (:func:`install`).
Otherwise :func:`bind_graph`, :func:`writing` and :func:`reading` bind
nothing, so a test that binds its own graph keeps its binding.

A write waits for the service's other writes under an async lock, so writers
waiting their turn hold no threadpool thread, and is refused at once when a
job holds the lease (:class:`~auto_ontology.store.errors.LeaseHeldError`,
answered 423 by :func:`register_handlers`).
"""

from __future__ import annotations

import json
import logging
import math
import time
from collections.abc import AsyncIterator, Callable, Iterator
from contextlib import AbstractContextManager, ExitStack, contextmanager, nullcontext
from dataclasses import dataclass, field
from functools import cache
from importlib import resources
from typing import Any

import anyio
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from sqlalchemy import func, literal_column, select

from auto_ontology.dal.types import new_id
from auto_ontology.server.authz import route_key
from auto_ontology.server.owners import enforce_edit_of
from auto_ontology.store import context
from auto_ontology.store.errors import (
    CheckpointError,
    HeadMovedError,
    LeaseHeldError,
    LeaseLostError,
    ServiceStoppedError,
)
from auto_ontology.store.serving import WRITE_DEADLINE_SECONDS, GraphService

logger = logging.getLogger(__name__)

READ = "read"
WRITE = "write"
MANUAL = "manual"
NONE = "none"
KINDS = frozenset({READ, WRITE, MANUAL, NONE})

#: ``Retry-After`` when the lease's holder is this app's own earlier write,
#: whose end no row records.
BUSY_RETRY_SECONDS = 5


@cache
def route_graph() -> dict[str, str]:
    """``route_graph.json``: route key to :data:`KINDS`."""
    return json.loads(
        resources.files("auto_ontology.server").joinpath("route_graph.json").read_text()
    )


@dataclass
class _Writes:
    """The app's writes to one graph service."""

    service: GraphService
    #: The lease the service writes under and the name it holds it by; a
    #: write is refused at once when the lease is live under another name.
    lease_name: str | None
    holder: str | None
    lock: anyio.Lock = field(default_factory=anyio.Lock)
    #: The vectors bound with each of its bindings.
    vectors: Any = None


def install(
    app: FastAPI,
    service: GraphService,
    *,
    lease_name: str | None = None,
    holder: str | None = None,
    vectors: Any = None,
) -> None:
    """Serve ``app``'s requests from ``service``: ``app.state.graph``, with
    ``vectors`` bound beside it.

    ``lease_name`` and ``holder`` are the lease the service writes under and
    its holder name; without them a write waits for a job's lease until the
    write deadline instead of being refused at once.
    """
    app.state.graph = service
    app.state.graph_writes = _Writes(service, lease_name, holder, vectors=vectors)


def _service(request: Request) -> GraphService | None:
    return getattr(request.app.state, "graph", None)


def _writes(request: Request, service: GraphService) -> _Writes:
    writes = getattr(request.app.state, "graph_writes", None)
    if writes is None or writes.service is not service:
        writes = _Writes(service, None, None)
        request.app.state.graph_writes = writes
    return writes


def _vectors(request: Request) -> Any:
    writes = getattr(request.app.state, "graph_writes", None)
    return None if writes is None else writes.vectors


def _username(request: Request) -> str | None:
    caller = getattr(request.state, "caller", None)
    return None if caller is None else caller.username


def _kind(request: Request) -> str | None:
    key = route_key(request)
    if key is None:
        return None
    kind = route_graph().get(key)
    if kind is None:
        raise HTTPException(
            status_code=500, detail=f"{key} is not listed in route_graph.json"
        )
    return kind


def _refuse_if_held(writes: _Writes) -> None:
    """Raise :class:`LeaseHeldError` when the lease is live under a holder
    other than the service's: a job runs, and waiting the write deadline out
    would end in the same refusal."""
    if writes.lease_name is None:
        return
    from auto_ontology.dal import schema as s
    from auto_ontology.dal.session import store

    lease = s.job_lease
    now = literal_column("UTC_TIMESTAMP(6)")
    rows = store().query_read(
        select(
            lease.c.holder,
            lease.c.expires_at,
            func.timestampdiff(
                literal_column("MICROSECOND"), now, lease.c.expires_at
            ).label("remaining"),
        ).where(lease.c.name == writes.lease_name)
    )
    if not rows:
        return
    row = rows[0]
    remaining = int(row["remaining"]) / 1_000_000
    if remaining <= 0 or row["holder"] == writes.holder:
        return
    raise LeaseHeldError(
        writes.lease_name,
        holder=row["holder"],
        expires_at=row["expires_at"],
        retry_after=remaining,
    )


# ---------------------------------------------------------------------------
# Edit gates
# ---------------------------------------------------------------------------

#: What a writing route edits, from its path parameters and its JSON body:
#: ``(id, the 404's detail)``, or ``None`` when the request names nothing.
Subject = Callable[[dict[str, Any], Any], tuple[str, str] | None]


def _path(parameter: str, missing: str) -> Subject:
    def subject(path: dict[str, Any], body: Any) -> tuple[str, str] | None:
        found = path.get(parameter)
        return (found, missing.format(found)) if isinstance(found, str) else None

    return subject


def _tag_target(path: dict[str, Any], body: Any) -> tuple[str, str] | None:
    if not isinstance(body, dict) or not isinstance(body.get("id"), str):
        return None
    return body["id"], f"{body.get('type')} {body['id']!r} not found"


def _tagged(path: dict[str, Any], body: Any) -> tuple[str, str] | None:
    item = path.get("item_id")
    if not isinstance(item, str):
        return None
    return item, f"{path.get('target_type')} {item!r} not found"


#: The writing routes a reader passes the route permissions of. Their edit
#: check reads the object (an owner may edit what the role does not let them),
#: so it runs first on the accepted generation, and a member who may not edit
#: is refused before the write takes the lease and opens a candidate. The
#: route checks again inside the write, which is the check that counts.
EDIT_GATES: dict[str, Subject] = {
    "PATCH /api/nodes/{}": _path("node_id", "Node {!r} not found"),
    "PATCH /api/terms/{}": _path("term_id", "Term not found"),
    "POST /api/tags/{}/targets": _tag_target,
    "DELETE /api/tags/{}/targets/{}/{}": _tagged,
    "POST /api/terms/{}/entity-columns": _path("term_id", "Term not found"),
    "POST /api/terms/{}/entity-columns/{}/certify": _path("term_id", "Term not found"),
    "POST /api/terms/{}/entity-columns/{}/reject": _path("term_id", "Term not found"),
}


async def _gate(request: Request, service: GraphService) -> None:
    """Run the route's edit gate, if it has one, on the accepted generation.

    Raises what :func:`~auto_ontology.server.owners.enforce_edit_of` raises,
    and ``HTTPException`` 422 when the request names no object, before the
    route's own validation would: a write is not entered for it either way.
    """
    subject_of = EDIT_GATES.get(route_key(request) or "")
    if subject_of is None:
        return
    try:
        body = await request.json()
    except Exception:
        body = None
    subject = subject_of(request.path_params, body)
    if subject is None:
        raise HTTPException(status_code=422, detail="The request names no object")
    async with _reading(service, _vectors(request)):
        await anyio.to_thread.run_sync(enforce_edit_of, request, *subject)


# ---------------------------------------------------------------------------
# The dependency
# ---------------------------------------------------------------------------


async def bind_graph(request: Request) -> AsyncIterator[None]:
    """The app-wide dependency, after ``authorize``, with ``scope="function"``
    so that its end runs after the route and before the response is sent.

    Raises ``HTTPException`` 500 for an ``/api`` route ``route_graph.json``
    does not list. For a read,
    :class:`~auto_ontology.store.errors.ServiceStoppedError`. For a write,
    :class:`~auto_ontology.store.errors.LeaseHeldError` when a job holds the
    lease, or this app's writes kept it past the write deadline, and what
    :meth:`GraphService.writing
    <auto_ontology.store.serving.GraphService.writing>` raises, at its start
    or once the route has returned: a write whose commit or publish fails
    answers with that error, and its effects never run.
    """
    service = _service(request)
    kind = None if service is None else _kind(request)
    if kind == READ:
        async with _reading(service, _vectors(request)):
            yield
    elif kind == WRITE:
        async with _writing(request, service):
            yield
    else:
        yield


class _AsyncBlock:
    """An async context manager over a pair of coroutines."""

    def __init__(
        self, enter: Callable[[], Any], leave: Callable[[BaseException | None], Any]
    ) -> None:
        self._enter = enter
        self._leave = leave

    async def __aenter__(self) -> None:
        await self._enter()

    async def __aexit__(self, kind: Any, error: BaseException | None, tb: Any) -> None:
        await self._leave(error)


def _reading(service: GraphService, vectors: Any) -> _AsyncBlock:
    pin = ExitStack()
    bound = ExitStack()

    async def enter() -> None:
        view = pin.enter_context(service.reading())
        bound.enter_context(context.bound_reading(view, vectors=vectors))

    async def leave(error: BaseException | None) -> None:
        bound.close()
        # The last pin of a generation no longer served closes its handles,
        # which holds the interpreter lock for a third of a second: not on the
        # event loop.
        with anyio.CancelScope(shield=True):
            await anyio.to_thread.run_sync(pin.close)

    return _AsyncBlock(enter, leave)


def _discard(write: ExitStack, error: BaseException) -> None:
    try:
        write.__exit__(type(error), error, error.__traceback__)
    except BaseException as raised:
        if raised is not error:
            logger.exception("Discarding the write of a failed request failed")


def _writing(request: Request, service: GraphService) -> _AsyncBlock:
    writes = _writes(request, service)
    write = ExitStack()
    bound = ExitStack()
    effects: list[context.Effects] = []
    locked = False

    async def enter() -> None:
        nonlocal locked
        await anyio.to_thread.run_sync(_refuse_if_held, writes)
        await _gate(request, service)
        started = time.monotonic()
        with anyio.move_on_after(WRITE_DEADLINE_SECONDS):
            await writes.lock.acquire()
            locked = True
        if not locked:
            raise LeaseHeldError(writes.lease_name or "graph", holder=writes.holder)
        remaining = max(started + WRITE_DEADLINE_SECONDS - time.monotonic(), 0.0)
        operation_id = new_id()
        try:
            # Shielded: a write entered on the worker thread has to be ended
            # even when the request is cancelled meanwhile.
            with anyio.CancelScope(shield=True):
                entered = await anyio.to_thread.run_sync(
                    write.enter_context,
                    service.writing(operation_id, deadline_seconds=remaining),
                )
        except BaseException:
            writes.lock.release()
            locked = False
            raise
        effects.append(
            bound.enter_context(
                context.bound_write(
                    entered, by=_username(request), vectors=writes.vectors
                )
            )
        )

    async def leave(error: BaseException | None) -> None:
        nonlocal locked
        bound.close()
        try:
            with anyio.CancelScope(shield=True):
                if error is not None:
                    await anyio.to_thread.run_sync(_discard, write, error)
                    return
                await anyio.to_thread.run_sync(write.close)
        finally:
            if locked:
                writes.lock.release()
                locked = False
        if effects:
            with anyio.CancelScope(shield=True):
                await anyio.to_thread.run_sync(effects[0].run, service)

    return _AsyncBlock(enter, leave)


# ---------------------------------------------------------------------------
# For the routes
# ---------------------------------------------------------------------------


@contextmanager
def writing(request: Request) -> Iterator[None]:
    """Make the block one write of the app's graph service, for a ``manual``
    route: published when the block ends, nothing when it raises; what the
    block defers with :func:`after_commit` runs before this returns.

    For a sync route or a worker thread, never the event loop: it waits up to
    the write deadline. Raises as :func:`bind_graph` does for a write. In SQL
    mode, and in an app without a graph service, binds nothing.
    """
    service = _service(request)
    if service is None:
        yield
        return
    writes = _writes(request, service)
    _refuse_if_held(writes)
    with context.writing(
        service, new_id(), by=_username(request), vectors=writes.vectors
    ):
        yield


def refuse_if_held(request: Request) -> None:
    """Raise :class:`LeaseHeldError`, answered 423 and naming the holder,
    when a job holds the lease the app's graph service writes under: for a
    route that takes the lease itself, so it does not wait the write
    deadline out for the same refusal. Blocking. In an app without a graph
    service, checks nothing."""
    service = _service(request)
    if service is not None:
        _refuse_if_held(_writes(request, service))


def confirm_writer(request: Request) -> None:
    """Require the write a ``manual`` route entered with :func:`writing` to
    hold the lease still, by the database's clock, right before the route
    changes what the lease guards outside the graph.

    Raises :class:`LeaseHeldError`, answered 423 and naming who holds the
    lease now when anyone does, when the write lost it. Blocking. In an app
    without a graph service, checks nothing.
    """
    service = _service(request)
    if service is None:
        return
    try:
        context.confirm_writer()
    except LeaseLostError as error:
        writes = _writes(request, service)
        _refuse_if_held(writes)
        raise LeaseHeldError(writes.lease_name or "graph") from error


def reading(request: Request) -> AbstractContextManager[Any]:
    """Pin the accepted generation for the block, for a ``manual`` route.
    In an app without a graph service, binds nothing."""
    service = _service(request)
    if service is None:
        return nullcontext()
    return context.reading(service, vectors=_vectors(request))


def after_commit(effect: Callable[[], object]) -> None:
    """Run ``effect`` once what the calling context writes is accepted
    (:func:`auto_ontology.store.context.after_commit`): an embedding, a job
    start, a cache to drop."""
    context.after_commit(effect)


def transaction() -> AbstractContextManager[None]:
    """The block as one transaction of the ontology store: the graph's
    ``graph_transaction()``, which a writing request's transaction absorbs."""
    return context.graph_transaction()


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


def lease_held(request: Request, error: LeaseHeldError) -> JSONResponse:
    """423, with ``Retry-After`` and who holds the lease."""
    retry = (
        BUSY_RETRY_SECONDS
        if error.retry_after is None
        else max(math.ceil(error.retry_after), 1)
    )
    holder = error.holder or "another writer"
    return JSONResponse(
        status_code=423,
        content={
            "detail": f"The ontology is being updated by {holder}: try again in "
            f"{retry} s",
            "holder": error.holder,
            "retry_after": retry,
        },
        headers={"Retry-After": str(retry)},
    )


def store_unavailable(request: Request, error: Exception) -> JSONResponse:
    """503: the store refused this write or read, and a later one may pass."""
    logger.warning("%s %s: %s", request.method, request.url.path, error)
    return JSONResponse(
        status_code=503,
        content={"detail": f"The ontology store is unavailable: {error}"},
    )


def checkpoint_broken(request: Request, error: CheckpointError) -> JSONResponse:
    """500: a checkpoint does not match its manifest."""
    logger.error("%s %s: %s", request.method, request.url.path, error)
    return JSONResponse(
        status_code=500,
        content={"detail": f"The ontology store is damaged: {error}"},
    )


def register_handlers(app: FastAPI) -> None:
    """Answer the store's refusals: :class:`LeaseHeldError` 423,
    :class:`HeadMovedError`, :class:`ServiceStoppedError` and
    :class:`LeaseLostError` 503, :class:`CheckpointError` 500."""
    app.add_exception_handler(LeaseHeldError, lease_held)  # type: ignore[arg-type]
    for unavailable in (HeadMovedError, ServiceStoppedError, LeaseLostError):
        app.add_exception_handler(unavailable, store_unavailable)  # type: ignore[arg-type]
    app.add_exception_handler(CheckpointError, checkpoint_broken)  # type: ignore[arg-type]
