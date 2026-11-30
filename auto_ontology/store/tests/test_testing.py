# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The graph the suite binds in graph mode: a candidate per test that starts
empty and is never published, a graph service for the app's routes, and the
guard against a refusal nobody saw."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from auto_ontology import conftest as root_conftest
from auto_ontology.dal import schema as s
from auto_ontology.dal.session import store
from auto_ontology.store import context, graph_schema, history
from auto_ontology.store import lease as leases
from auto_ontology.store.context import GraphNotBoundError, graph
from auto_ontology.store.errors import LeaseLostError
from auto_ontology.store.testing import (
    APP_STORE,
    SESSION_STORE,
    SessionLineage,
    app_graph,
    bound_candidate,
)


def _tables() -> list[str]:
    # A label of no group's: the schema's node keys refuse a bare Table.
    rows = graph().read("MATCH (t:Probe) RETURN t.name AS name")
    return sorted(row["name"] for row in rows)


@pytest.mark.database
def test_each_candidate_starts_from_the_empty_schema_and_never_publishes(
    clean_history: None, tmp_path: Path
) -> None:
    session = SessionLineage(tmp_path)

    with bound_candidate(session, "pytest") as candidate:
        assert not candidate.checked_out
        graph().write("CREATE (:Probe {name: 'orders'})")
        assert candidate.checked_out
        assert context.origin().by == "pytest"
        assert graph().read("MATCH (o:Ontology) RETURN o.graph_model AS m") == [
            {"m": graph_schema.GRAPH_MODEL}
        ]
        with pytest.raises(LeaseLostError):
            candidate.writer().publish()

    with pytest.raises(GraphNotBoundError):
        graph()
    with bound_candidate(session, "pytest"):
        assert _tables() == []
    assert history.head(SESSION_STORE).generation == 1

    # A test that empties the history, as the lineage tests do.
    store().query_write(s.ontology_checkpoint.delete())
    with bound_candidate(session, "pytest"):
        assert _tables() == []
    assert history.head(SESSION_STORE).generation == 1


@pytest.mark.database
def test_a_candidate_never_checked_out_touches_nothing(tmp_path: Path) -> None:
    session = SessionLineage(tmp_path)
    with bound_candidate(session, "pytest") as candidate:
        pass
    assert not candidate.checked_out
    assert not (tmp_path / "store").exists()


@pytest.mark.database
def test_the_app_graph_serves_what_a_test_seeds_whoever_holds_the_pipeline_lease(
    clean_history: None, tmp_path: Path
) -> None:
    with (
        leases.held(leases.PIPELINE_LEASE, "a-job", poll_seconds=0.05),
        app_graph(tmp_path) as app,
    ):
        first = app.service.head
        with app.seed() as write:
            graph().write("CREATE (:Probe {name: 'orders'})")
        assert write.published and app.service.head == write.head != first
        assert history.head(APP_STORE) == write.head
        with context.reading(app.service):
            assert _tables() == ["orders"]

    # The next test's starts from nothing.
    with app_graph(tmp_path / "next") as app:
        assert app.service.head.generation == 1
        with context.reading(app.service):
            assert _tables() == []


class _Item:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.sections: list[tuple[str, str, str]] = []

    def add_report_section(self, when: str, key: str, content: str) -> None:
        self.sections.append((when, key, content))


def _phase(item: Any, body: Any) -> Any:
    """Run ``body`` as a test phase inside the conftest's guard; returns what
    the guard raised, or ``None``."""
    guard = root_conftest._refused_quietly(item, "call")
    next(guard)
    try:
        body()
    except BaseException as raised:
        try:
            guard.throw(raised)
        except BaseException as out:
            return out
        pytest.fail("the guard swallowed the phase's error")
    try:
        guard.send(None)
    except StopIteration:
        return None
    except BaseException as out:
        return out
    pytest.fail("the guard yielded twice")


def _swallowed() -> None:
    try:
        graph()
    except GraphNotBoundError:
        pass


def test_the_guard_fails_a_phase_that_swallowed_a_refusal() -> None:
    item = _Item(Path(root_conftest.__file__).parent / "server" / "tests" / "x.py")

    failed = _phase(item, _swallowed)
    assert isinstance(failed, pytest.fail.Exception)
    assert "1 call(s) without a binding" in str(failed)

    assert _phase(item, lambda: None) is None

    raised = _phase(item, graph)
    assert isinstance(raised, GraphNotBoundError)

    def swallowed_then_failed() -> None:
        _swallowed()
        raise AssertionError("no connectors")

    failed = _phase(item, swallowed_then_failed)
    assert isinstance(failed, AssertionError)
    assert [(when, key) for when, key, _ in item.sections] == [("call", "graph")]

    own = _Item(Path(root_conftest.__file__).parent / "store" / "tests" / "x.py")
    assert _phase(own, _swallowed) is None
