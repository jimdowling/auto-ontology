# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The search group on relate answers as it does on RonDB, step by step.

The scenario of :mod:`.search_scenario` runs on both, and after every step the
test compares what the step returned or raised, the whole graph and every read
of the search group, at the service and at the store. On relate each step is
an operation of its own, after which the provenance gate checks every node and
relationship: the rule replay's labels are the writes this group adds.
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest import mock

import pytest
import relate
from sqlalchemy.exc import IntegrityError

from auto_ontology.dal_graph.tests import search_scenario as scenario
from auto_ontology.dal_graph.tests import support
from auto_ontology.dal_graph.tests.search_scenario import SearchImplementation
from auto_ontology.store import cypher
from dev_tools.fixtures.write_golden.normalise import (
    Binder,
    Clock,
    OracleError,
    make_normaliser,
)
from dev_tools.fixtures.write_golden.observer import normalise_graph
from dev_tools.fixtures.write_golden.runner import difference

_MISSING = (IntegrityError, relate.IntegrityError, cypher.MissingNodeError)


def _raised(exc: BaseException, binder: Binder) -> dict[str, Any]:
    if isinstance(exc, _MISSING):
        return {"raised": "integrity"}
    return {"raised": type(exc).__name__, "message": binder.text(str(exc))}


class Run:
    """One implementation's pass over the scenario."""

    def __init__(self, impl: SearchImplementation, clock: Clock) -> None:
        self.impl = impl
        self.binder = Binder()
        self.binder.reserve(scenario.MISSING, "<missing>")
        self.normaliser = make_normaliser(self.binder, clock)
        self.steps_run = 0
        self.failures = 0
        self._graph: dict[str, Any] | None = None
        self._public: dict[str, Any] = {}

    def step(self, step: scenario.Step, operation: str) -> dict[str, Any]:
        started = datetime.now(UTC)
        try:
            returned = step.run(self.impl)
            failure = None
        except Exception as exc:  # noqa: BLE001 - a raising step is a recorded fact
            failure = exc
        self.steps_run += 1
        self.failures += failure is not None
        graph = self.impl.read_graph()
        gate = self.impl.gate.check(operation, started) if self.impl.gate else []
        self.binder.bind_new(graph.identities)
        try:
            normalised = normalise_graph(graph, self.normaliser)
        except OracleError as exc:
            normalised = {"oracle": str(exc)}
        if normalised != self._graph:
            try:
                self._public = {
                    self.binder.text(key): self.normaliser.value(
                        value, f"public|{self.binder.text(key)}"
                    )
                    for key, value in scenario.read_public(self.impl).items()
                }
            except OracleError as exc:
                self._public = {"oracle": str(exc)}
        self._graph = normalised
        if failure is not None:
            outcome = _raised(failure, self.binder)
        else:
            try:
                outcome = {"returned": self.normaliser.returned(returned)}
            except OracleError as exc:
                outcome = {"oracle": str(exc)}
        return {
            "outcome": outcome,
            "fails_as_declared": (failure is not None) == step.fails,
            "graph": normalised,
            "public": self._public,
            "provenance": gate,
        }


@pytest.fixture
def store_configured() -> None:
    from auto_ontology.infra.mysql import store_configured

    if not store_configured():
        pytest.skip("MYSQL_* not set: the RonDB side and the history need the store")


def test_the_search_group_answers_alike_on_rondb_and_relate(
    store_configured: None, tmp_path: Path
) -> None:
    from auto_ontology.dal import types as dal_types

    clock = Clock()
    runs = [Run(scenario.rondb(), clock), Run(scenario.relate(), clock)]
    scenario.clean_rondb()
    differences: list[str] = []
    reads = 0
    try:
        with (
            support.graph_job(tmp_path) as job,
            mock.patch.object(dal_types, "datetime", SimpleNamespace(now=clock.now)),
        ):
            support.index_foreign_lookups()
            for index, step in enumerate(scenario.STEPS, start=1):
                clock.advance()
                job.operation_id = f"step-{index}"
                expected, actual = (run.step(step, job.operation_id) for run in runs)
                reads = max(reads, len(actual["public"]))
                if actual["provenance"]:
                    differences.append(
                        f"step {index} {step.name}: provenance on relate\n"
                        + "\n".join(actual["provenance"][:40])
                    )
                for run, record in zip(runs, (expected, actual), strict=True):
                    if not record["fails_as_declared"]:
                        differences.append(
                            f"step {index} {step.name} on {run.impl.name}: "
                            f"declared fails={step.fails}, got {record['outcome']}"
                        )
                for section in ("outcome", "graph", "public"):
                    if expected[section] != actual[section]:
                        differences.append(
                            difference(
                                expected[section],
                                actual[section],
                                f"step {index} {step.name}: {section} differs "
                                "(- RonDB, + relate)",
                                lines=120,
                            )
                        )
    finally:
        scenario.clean_rondb()

    assert not differences, f"{len(differences)} differences\n\n" + "\n\n".join(
        differences
    )
    assert [run.steps_run for run in runs] == [len(scenario.STEPS)] * 2
    assert [run.failures for run in runs] == [
        sum(step.fails for step in scenario.STEPS)
    ] * 2
    # Three reads per service request, and the direct calls.
    assert reads == 3 * len(scenario.REQUESTS) + len(scenario.DIRECT) + 4


def test_every_step_of_the_search_scenario_stamps_what_it_writes(
    store_configured: None, tmp_path: Path
) -> None:
    """The scenario on relate alone, under the provenance gate, so a change to
    the replay's writes is checked in seconds."""
    impl = scenario.relate()
    problems: list[str] = []
    with support.graph_job(tmp_path) as job:
        support.index_foreign_lookups()
        for index, step in enumerate(scenario.STEPS, start=1):
            job.operation_id = f"step-{index}"
            started = datetime.now(UTC)
            try:
                step.run(impl)
            except Exception:  # noqa: BLE001 - the comparison checks outcomes
                assert step.fails, step.name
            assert impl.gate is not None
            problems += [
                f"step {index} {step.name}: {line}"
                for line in impl.gate.check(job.operation_id, started)
            ]
    assert not problems, "\n".join(problems[:60])
