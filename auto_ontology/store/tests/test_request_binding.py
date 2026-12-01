# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""How an app request gets its binding: from an async generator dependency
with ``scope="function"``, never from a sync one.

The app's binding dependency (switch design 3.1) rests on what FastAPI and
anyio do with a context variable, which no type checks: an upgrade that
changes it fails here, not by serving requests that see no graph.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Iterator
from typing import Any

import pytest
from fastapi import Depends, FastAPI, HTTPException
from fastapi.testclient import TestClient

from auto_ontology.store import context
from auto_ontology.store.context import GraphNotBoundError


class _View:
    head = None

    def read(
        self, query: str, parameters: dict[str, Any] | None = None
    ) -> list[dict[str, Any]]:
        return [{"bound": True}]


def _bound() -> bool:
    try:
        return context.graph().read("RETURN true AS bound") == [{"bound": True}]
    except GraphNotBoundError:
        return False


def _app(dependency: Any, events: list[str]) -> FastAPI:
    app = FastAPI(dependencies=[dependency])

    @app.get("/sync")
    def sync_route() -> dict[str, bool]:
        return {"bound": _bound()}

    @app.get("/async")
    async def async_route() -> dict[str, bool]:
        return {"bound": _bound()}

    @app.get("/thread")
    async def thread_route() -> dict[str, bool]:
        return {"bound": await asyncio.to_thread(_bound)}

    @app.get("/refused")
    def refused_route() -> None:
        raise HTTPException(status_code=409, detail="refused")

    @app.middleware("http")
    async def record_the_response(request: Any, call_next: Any) -> Any:
        response = await call_next(request)
        events.append("response")
        return response

    return app


def test_an_async_dependency_scoped_to_the_function_binds_every_kind_of_route() -> None:
    events: list[str] = []

    async def bind() -> AsyncIterator[None]:
        with context.bound_reading(_View()):
            try:
                yield
            except HTTPException as raised:
                events.append(f"raised {raised.status_code}")
                raise
            finally:
                events.append("unbound")

    with TestClient(_app(Depends(bind, scope="function"), events)) as client:
        for route in ("/sync", "/async", "/thread"):
            events.clear()
            assert client.get(route).json() == {"bound": True}, route
            # The binding ends before the response is sent: a write would be
            # published by then.
            assert events == ["unbound", "response"], route

        events.clear()
        assert client.get("/refused").status_code == 409
        assert events == ["raised 409", "unbound", "response"]
    assert not _bound()


def test_a_sync_dependency_binds_a_context_the_route_never_sees() -> None:
    entered: list[bool] = []

    def bind() -> Iterator[None]:
        with context.bound_reading(_View()):
            entered.append(_bound())
            yield

    with TestClient(_app(Depends(bind), []), raise_server_exceptions=False) as client:
        for route in ("/sync", "/async", "/thread"):
            assert client.get(route).json() == {"bound": False}, route
    assert entered == [True, True, True]


def test_a_sync_dependency_cannot_even_unbind() -> None:
    def bind() -> Iterator[None]:
        with context.bound_reading(_View()):
            yield

    with TestClient(_app(Depends(bind, scope="function"), [])) as client:
        with pytest.raises(ValueError, match="different Context"):
            client.get("/sync")
