# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Test session setup for everything that touches the store.

When ``MYSQL_USER`` and ``MYSQL_DB`` are set (see dev_tools/ndb/docker-compose.yml
for a local RonDB-compatible cluster), the database is created if missing and
every table in it is dropped, those of an earlier build included, and rebuilt
through the migration runner once per test session, so every run starts from
the schema the code declares. Without them, store tests skip.

The ontology is in the relate store (:mod:`auto_ontology.store`), and each
test outside ``store/`` and the named cases and timing scripts of
``dal/tests``, which bind graphs of their own, runs bound as an ingest job to a candidate of an empty
store with the graph schema (:mod:`auto_ontology.store.testing`), checked out
at its first statement and discarded unpublished. A test whose code met a
missing or read-only binding and did not let the error reach it fails: a
thread started without ``carry()``, or an ``except`` that took the error for
an empty result.

``app_graph`` gives a test a running graph service of its own, and
``chat_directory`` a directory for the chat files.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from auto_ontology.store.context import Refusals
    from auto_ontology.store.testing import AppGraph, SessionLineage

_HERE = Path(__file__).parent
_DAL_TESTS = _HERE / "dal" / "tests"


@pytest.fixture(scope="session", autouse=True)
def _store_schema() -> None:
    from auto_ontology.infra.mysql import store_configured

    if not store_configured():
        yield
        return
    from sqlalchemy import MetaData, create_engine, text

    from auto_ontology.dal import migrations
    from auto_ontology.dal.session import dispose_engine, get_engine
    from auto_ontology.infra.mysql import mysql_url

    server = create_engine(mysql_url().set(database=""))
    with server.begin() as connection:
        connection.execute(
            text(f"CREATE DATABASE IF NOT EXISTS `{os.environ['MYSQL_DB']}`")
        )
    server.dispose()
    # Every table, not only the schema's: a database an earlier build tested
    # on keeps the tables this one no longer declares, the ontology's among
    # them, whose foreign keys would hold rows of a test that expects none.
    found = MetaData()
    found.reflect(get_engine())
    found.drop_all(get_engine())
    migrations.migrate(migrations.DirectDDL())
    yield
    dispose_engine()


def _binds_itself(item: pytest.Item) -> bool:
    """The store's tests, and the named cases and timing scripts of the
    data-access layer, which bind graphs of their own and meet refusals on
    purpose."""
    path = item.path
    return (_HERE / "store") in path.parents or (
        path.parent == _DAL_TESTS
        and path.name.endswith(("_named_cases.py", "_provenance.py", "_timing.py"))
    )


@pytest.fixture(scope="session")
def _graph_session(tmp_path_factory: pytest.TempPathFactory) -> SessionLineage:
    from auto_ontology.store.testing import SessionLineage

    return SessionLineage(tmp_path_factory.mktemp("graph-session"))


@pytest.fixture(autouse=True)
def _graph_binding(request: pytest.FixtureRequest) -> Iterator[None]:
    if _binds_itself(request.node):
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


@pytest.hookimpl(wrapper=True)
def pytest_runtest_setup(item: pytest.Item) -> Iterator[None]:
    return (yield from _refused_quietly(item, "setup"))


@pytest.hookimpl(wrapper=True)
def pytest_runtest_call(item: pytest.Item) -> Iterator[None]:
    return (yield from _refused_quietly(item, "call"))


@pytest.fixture
def chat_directory(tmp_path: Path) -> Iterator[Path]:
    """The chat transcripts and the questions' analytics in a directory of
    the test's own (:mod:`auto_ontology.infra.chat_files`), which this
    returns. A test that reaches them without it fails: nothing is installed.
    """
    from auto_ontology.infra import chat_files

    root = tmp_path / "chat-files"
    chat_files.install(chat_files.DirectoryChatFiles(root))
    yield root
    chat_files.install(None)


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
