# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Test session setup for everything that touches the store.

When ``MYSQL_USER`` and ``MYSQL_DB`` are set (see dev_tools/ndb/docker-compose.yml
for a local RonDB-compatible cluster), the database is created if missing and
its tables are dropped and rebuilt through the migration runner once per test
session, so every run starts from the schema the code declares. Without them,
store tests skip.

With ``AUTO_ONTOLOGY_DAL=graph`` (:mod:`auto_ontology._dal_switch`) the
data-access layer runs on relate, and each test outside ``store/`` and
``dal_graph/``, which bind their own graphs, runs bound as an ingest job to a
candidate of an empty store with the graph schema
(:mod:`auto_ontology.store.testing`), checked out at its first statement and
discarded unpublished. A test whose code met a missing or read-only binding
and did not let the error reach it fails: a thread started without
``carry()``, or an ``except`` that took the error for an empty result. The
port's differential and surface tests, which need the RonDB modules under
their own names, run on the SQL leg only, and a test module that does not
import in graph mode is reported without ending the run. Without the variable
none of this applies.

``app_graph`` gives a test a running graph service of its own in either mode.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from auto_ontology._dal_switch import graph_mode

if TYPE_CHECKING:
    from auto_ontology.store.context import Refusals
    from auto_ontology.store.testing import AppGraph, SessionLineage

_GRAPH = graph_mode()
_HERE = Path(__file__).parent
#: Tests that bind graphs of their own, and meet refusals on purpose.
_OWN_BINDINGS = (_HERE / "store", _HERE / "dal_graph")
_SQL_LEG_ONLY = "compares the port with the RonDB modules, which graph mode replaces"


@pytest.fixture(scope="session", autouse=True)
def _store_schema() -> None:
    from auto_ontology.infra.mysql import store_configured

    if not store_configured():
        yield
        return
    from sqlalchemy import create_engine, text

    from auto_ontology.dal import migrations
    from auto_ontology.dal import schema as s
    from auto_ontology.dal.session import dispose_engine, get_engine
    from auto_ontology.infra.mysql import mysql_url

    server = create_engine(mysql_url().set(database=""))
    with server.begin() as connection:
        connection.execute(
            text(f"CREATE DATABASE IF NOT EXISTS `{os.environ['MYSQL_DB']}`")
        )
    server.dispose()
    s.METADATA.drop_all(get_engine())
    migrations.migrate(migrations.DirectDDL())
    yield
    dispose_engine()


def pytest_configure(config: pytest.Config) -> None:
    if _GRAPH:
        # A test module that imports what the graph modules do not have
        # (a SQL-typed function, a private helper) is an error of its own,
        # not the end of the run.
        config.option.continue_on_collection_errors = True


def _binds_itself(item: pytest.Item) -> bool:
    return any(directory in item.path.parents for directory in _OWN_BINDINGS)


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    if not _GRAPH:
        return
    for item in items:
        name = item.path.name
        in_port = _HERE / "dal_graph" / "tests" == item.path.parent
        if in_port and (
            name.endswith("_differential.py") or name == "test_dal_graph_surface.py"
        ):
            item.add_marker(pytest.mark.skip(reason=_SQL_LEG_ONLY))


@pytest.fixture(scope="session")
def _graph_session(tmp_path_factory: pytest.TempPathFactory) -> SessionLineage:
    from auto_ontology.store.testing import SessionLineage

    return SessionLineage(tmp_path_factory.mktemp("graph-session"))


@pytest.fixture(autouse=True)
def _graph_binding(request: pytest.FixtureRequest) -> Iterator[None]:
    if not _GRAPH or _binds_itself(request.node):
        yield
        return
    from auto_ontology.store.testing import bound_candidate

    session = request.getfixturevalue("_graph_session")
    with bound_candidate(session, "pytest"):
        yield


def _refused(before: Refusals, after: Refusals) -> str:
    return (
        f"the graph refused {after.unbound - before.unbound} call(s) without a "
        f"binding and {after.read_only - before.read_only} write(s) in a reading "
        "binding, and the error never reached the test: a thread started "
        "without carry(), or an except that swallowed a GraphContextError"
    )


def _refused_quietly(item: pytest.Item, when: str) -> Iterator[None]:
    """The body of the hook wrappers below: fail the phase when a binding
    refused a call and the phase did not raise the error."""
    if _binds_itself(item):
        return (yield)
    from auto_ontology.store.context import GraphContextError, refusals

    before = refusals()
    try:
        result = yield
    except GraphContextError:
        raise
    except BaseException:
        if refusals().total > before.total:
            item.add_report_section(when, "graph", _refused(before, refusals()))
        raise
    if refusals().total > before.total:
        pytest.fail(_refused(before, refusals()), pytrace=False)
    return result


if _GRAPH:

    @pytest.hookimpl(wrapper=True)
    def pytest_runtest_setup(item: pytest.Item) -> Iterator[None]:
        return (yield from _refused_quietly(item, "setup"))

    @pytest.hookimpl(wrapper=True)
    def pytest_runtest_call(item: pytest.Item) -> Iterator[None]:
        return (yield from _refused_quietly(item, "call"))


@pytest.fixture
def app_graph(tmp_path: Path) -> Iterator[AppGraph]:
    """A running graph service of the test's own, at generation 1, for the
    app's routes (:func:`auto_ontology.store.testing.app_graph`). Skips
    without the migrated RonDB store, which holds the history."""
    from auto_ontology.infra.mysql import store_configured
    from auto_ontology.store.testing import app_graph

    if not store_configured():
        pytest.skip("MYSQL_* not set: the history of the app's graph is in RonDB")
    with app_graph(tmp_path / "app-graph") as running:
        yield running
