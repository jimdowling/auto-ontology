# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Replay the write scenario and require the recorded store after every step.

The read golden (``test_golden.py``) pins what the reads answer on a fixed
fixture. This pins what the writes do: a scripted sequence of creates, edits,
deletes, cascades, rule replays, imports and resets, plus deliberate failures,
with the whole store observed after each one and compared with the oracle in
``golden/dal_writes.json``. Ids are compared as the objects they name,
promised orders in order, timestamps by rule, errors by type and message; see
``dev_tools/fixtures/write_golden`` for each rule.

The first step that differs is reported with a diff of its record. A record
is a delta, so the diff shows what the step did differently, not the whole
store.

**Re-recording is a last resort**, for the reason given on the read golden: a
record that changes because the code changed is the test working. When a
change to what a write does is intended, re-record with
``uv run python -m dev_tools.fixtures.capture_dal_write_golden`` and read the
diff of the oracle before committing it.

**On relate** (``AUTO_ONTOLOGY_DAL=graph``) the oracle recorded on RonDB is
replayed as it is, except for the steps in
``golden/dal_writes_graph_accepted.json``: each is a difference the port makes
on purpose, with the named case in ``auto_ontology/dal_graph/tests`` that pins
it. Any other difference is a bug of the port. Do not add an entry to make a
step pass without a named case that shows the store behaves that way by
design.
"""

from __future__ import annotations

import ast
import os
from pathlib import Path

import pytest

from auto_ontology._dal_switch import graph_mode
from dev_tools.fixtures import binding, capture_dal_write_golden
from dev_tools.fixtures.write_golden import runner, scenario

ORACLE = capture_dal_write_golden.load_oracle()
GRAPH_ACCEPTED = capture_dal_write_golden.load_graph_accepted()
_ROOT = Path(__file__).resolve().parents[3]


@pytest.fixture(scope="module")
def replayed(request: pytest.FixtureRequest) -> runner.Replay:
    """The scenario, run against the store under test.

    Skips only when no store is configured at all, and outside CI. With a
    store, a missing fixture source is a failure: a write golden that quietly
    did not run is the one outcome this suite exists to rule out.

    With ``AUTO_ONTOLOGY_DAL=graph`` the scenario runs on a candidate of the
    session's graph, bound as a job for this fixture only
    (:mod:`dev_tools.fixtures.binding`) and discarded with what it holds.
    """
    if not os.environ.get("MYSQL_USER"):
        if os.environ.get("CI"):
            pytest.fail("MYSQL_* not set in CI: the write golden would not run")
        pytest.skip("MYSQL_* not set; there is no store to replay against")
    assert os.environ.get("CONNECTION_STRINGS"), (
        "CONNECTION_STRINGS is not set, so the fixture sources cannot be read "
        "and the write golden cannot run; see the Makefile's TEST_ENV"
    )
    session = request.getfixturevalue("_graph_session") if graph_mode() else None
    accepted = (
        {name: entry["record"] for name, entry in GRAPH_ACCEPTED.items()}
        if graph_mode()
        else None
    )
    with binding.bound(session, "golden-writes"):
        return runner.replay(ORACLE, accepted)


def test_oracle_is_recorded() -> None:
    """A missing oracle must fail loudly, not compare nothing with nothing."""
    assert ORACLE["steps"] and ORACLE["initial"], (
        "no recorded write golden. Record it with: "
        "uv run python -m dev_tools.fixtures.capture_dal_write_golden"
    )


def test_oracle_was_recorded_from_this_scenario() -> None:
    """The oracle's steps are the scenario's, name for name and in order.

    Needs no store, so a scenario edited without a re-record fails everywhere.
    """
    assert [step["name"] for step in ORACLE["steps"]] == [
        step.name for step in scenario.STEPS
    ]
    assert ORACLE["meta"]["steps"] == len(scenario.STEPS)
    assert ORACLE["meta"]["error_cases"] == sum(step.fails for step in scenario.STEPS)


def test_every_step_matches_the_oracle(replayed: runner.Replay) -> None:
    assert replayed.first_difference is None, replayed.first_difference


def test_every_step_and_error_case_ran(replayed: runner.Replay) -> None:
    """The counts are the oracle's, so a replay cut short cannot pass: 194
    steps, of which 35 deliberate failures, on both legs."""
    assert (ORACLE["meta"]["steps"], ORACLE["meta"]["error_cases"]) == (194, 35)
    assert (replayed.steps_run, replayed.errors_run) == (
        ORACLE["meta"]["steps"],
        ORACLE["meta"]["error_cases"],
    )


@pytest.mark.skipif(not graph_mode(), reason="RonDB is the oracle, with no exception")
def test_every_accepted_difference_was_met(replayed: runner.Replay) -> None:
    """An entry whose step no longer differs is stale, and goes."""
    assert replayed.accepted_used == [
        step.name for step in scenario.STEPS if step.name in GRAPH_ACCEPTED
    ]


def _defines(path: Path, name: str) -> bool:
    tree = ast.parse(path.read_text())
    return any(
        isinstance(node, ast.FunctionDef) and node.name == name for node in tree.body
    )


@pytest.mark.parametrize("step", sorted(GRAPH_ACCEPTED))
def test_an_accepted_difference_is_a_pinned_change_of_a_step(step: str) -> None:
    """Each entry names a step of the scenario, replaces only parts of its
    record with something else, and is pinned by a named case that exists."""
    entry = GRAPH_ACCEPTED[step]
    assert set(entry) == {"record", "pinned_by", "why"}
    recorded = {found["name"]: found for found in ORACLE["steps"]}
    assert step in recorded, f"{step} is not a step of the scenario"
    parts = entry["record"]
    assert parts and set(parts) <= set(runner.ACCEPTED_PARTS)
    unchanged = [part for part in parts if parts[part] == recorded[step][part]]
    assert not unchanged, f"{step} accepts the oracle's own {unchanged}"
    path, _, case = entry["pinned_by"].partition("::")
    assert _defines(_ROOT / path, case), f"{entry['pinned_by']} does not exist"


@pytest.mark.skipif(not graph_mode(), reason="RonDB keeps the suggestion on the row")
def test_the_observer_shows_the_suggestion_the_app_serves_from_the_cache() -> None:
    """On relate the suggestion cache is RonDB's ``sql_attribute_suggestion``,
    and the observer merges into the attribute what the app would serve from
    it, so the oracle's ``description_suggestion`` keeps its meaning."""
    from types import SimpleNamespace
    from unittest import mock

    from auto_ontology.catalog.model import CatalogNode
    from auto_ontology.catalog.store import queries
    from auto_ontology.dal import sql_attributes
    from auto_ontology.server.sql_attributes import description_suggester
    from auto_ontology.store import cypher, graph_schema
    from dev_tools.fixtures.write_golden.observer import read_graph

    term_id = cypher.merge_node(
        graph_schema.node("Term"), {"name": "Revenue", "source": "semantic"}
    )
    text = "SELECT sum(amount) FROM orders"
    owner = CatalogNode(
        name="total",
        label="SqlAttribute",
        props={"name": "total", "expression": text, "source": "manual"},
        match_props={"name": "total"},
    )
    statement = CatalogNode(
        name="sql",
        label="Sql",
        props={"sql_full_query": text},
        match_props={"sql_full_query": text},
    )
    queries.add_query([(owner, statement, {"analysis_id": owner.get_id()})])
    attribute_id = owner.get_id()
    sql_attributes.link_to_term(attribute_id, term_id)

    def shown() -> str | None:
        attributes = read_graph().nodes["SqlAttribute"]
        return attributes[attribute_id]["description_suggestion"]

    assert shown() is None
    with (
        mock.patch.object(description_suggester, "get_llm_client"),
        mock.patch.object(
            description_suggester,
            "invoke_with_structured_output",
            return_value=SimpleNamespace(description="What the orders brought in."),
        ),
    ):
        description_suggester.suggest_sql_attribute_description(attribute_id)
    assert shown() == "What the orders brought in."
    # A suggestion for an earlier name is never served, as RonDB cleared it.
    sql_attributes.update_sql_attribute(attribute_id, name="total revenue")
    assert shown() is None
    sql_attributes.set_sql_attribute_description_suggestion(attribute_id, "Own.")
    assert shown() == "Own."
