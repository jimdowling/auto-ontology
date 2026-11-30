# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exploration on relate answers as on RonDB, step by step.

The scenario of :mod:`.exploration_scenario` runs on both, and after every
step that changed the graph the test compares every Exploration read, for an
admin and through each set of zones, with the step's outcome and the whole
graph. A difference is reported with the step's name and the lines that
differ; the test goes on, so one run shows every difference. A read the
oracle could not normalise is a difference too, so a run cannot pass by both
stores failing alike.

On relate each step is an operation of its own, and after it the provenance
gate (:class:`~.differential.ProvenanceGate`) checks every node and
relationship: Exploration writes nothing, so what it checks is the scenario's
writes through the other groups and the overlay.
"""

from __future__ import annotations

import os
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest import mock

import pytest
import relate
from sqlalchemy.exc import IntegrityError

from auto_ontology.dal_graph.tests import catalog_scenario, support
from auto_ontology.dal_graph.tests import exploration_scenario as scenario
from auto_ontology.dal_graph.tests.exploration_scenario import (
    ExplorationImplementation,
)
from dev_tools.fixtures.write_golden.normalise import (
    Binder,
    Clock,
    OracleError,
    make_normaliser,
)
from dev_tools.fixtures.write_golden.observer import normalise_graph
from dev_tools.fixtures.write_golden.runner import difference


@pytest.fixture(scope="module")
def catalogs() -> dict[str, dict[str, Any]]:
    from auto_ontology.infra.mysql import store_configured

    if not store_configured():
        pytest.skip("MYSQL_* not set: the RonDB side and the history need the store")
    assert os.environ.get("CONNECTION_STRINGS"), (
        "CONNECTION_STRINGS is not set, so the fixture catalogs cannot be read"
    )
    return catalog_scenario.extract()


def _raised(exc: BaseException, binder: Binder) -> dict[str, Any]:
    if isinstance(exc, IntegrityError | relate.IntegrityError):
        return {"raised": "integrity"}
    return {"raised": type(exc).__name__, "message": binder.text(str(exc))}


class Run:
    """One implementation's pass over the scenario."""

    def __init__(self, impl: ExplorationImplementation, clock: Clock) -> None:
        self.impl = impl
        self.binder = Binder()
        self.binder.reserve(scenario.MISSING, "<missing>")
        self.normaliser = make_normaliser(
            self.binder, clock, catalog_scenario.LITERAL_TIMESTAMPS
        )
        self.names = catalog_scenario.Names(impl.base)
        self.steps_run = 0
        self.failures = 0
        self._graph: dict[str, Any] | None = None
        self._public: dict[str, Any] = {}

    def step(
        self, step: scenario.Step, data: dict[str, Any], operation: str
    ) -> dict[str, Any]:
        base = self.impl.base
        started = datetime.now(UTC)
        with base.routed():
            try:
                returned = step.run(self.impl, self.names, data)
                failure = None
            except Exception as exc:  # noqa: BLE001 - a raising step is a recorded fact
                failure = exc
            self.steps_run += 1
            self.failures += failure is not None
            graph = self.impl.read_graph(base.statements)
            gate = base.gate.check(operation, started) if base.gate else []
            self.binder.bind_new(graph.identities)
            try:
                normalised = normalise_graph(graph, self.normaliser)
            except OracleError as exc:
                normalised = {"oracle": str(exc)}
            if normalised != self._graph:
                try:
                    public = scenario.read_public(self.impl, graph)
                    self._public = {
                        key: self.normaliser.value(value, f"public|{key}")
                        for key, value in public.items()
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


def test_exploration_answers_alike_on_rondb_and_relate(
    catalogs: dict[str, dict[str, Any]], tmp_path: Path
) -> None:
    from auto_ontology.dal import types as dal_types

    clock = Clock()
    rondb, graph = scenario.rondb(), scenario.relate()
    scenario.clean_rondb(catalog_scenario.STATEMENTS, [])
    runs = [Run(rondb, clock), Run(graph, clock)]
    differences: list[str] = []
    try:
        with (
            support.graph_job(tmp_path) as job,
            mock.patch.object(dal_types, "datetime", SimpleNamespace(now=clock.now)),
        ):
            support.index_foreign_lookups()
            for index, step in enumerate(scenario.STEPS, start=1):
                clock.advance()
                job.operation_id = f"step-{index}"
                expected, actual = (
                    run.step(step, catalogs, job.operation_id) for run in runs
                )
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
                for run, record in zip(runs, (expected, actual), strict=True):
                    for section in ("outcome", "graph", "public"):
                        if "oracle" in record[section]:
                            differences.append(
                                f"step {index} {step.name} on {run.impl.name}: "
                                f"{section}: {record[section]['oracle']}"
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
        scenario.clean_rondb(
            catalog_scenario.STATEMENTS, rondb.base.overlay.created_tags
        )

    assert [run.steps_run for run in runs] == [len(scenario.STEPS)] * 2
    assert [run.failures for run in runs] == [
        sum(step.fails for step in scenario.STEPS)
    ] * 2
    assert len(scenario.STEPS) >= 17
    assert not differences, f"{len(differences)} differences\n\n" + "\n\n".join(
        differences
    )


def test_every_step_of_the_exploration_scenario_stamps_what_it_writes(
    catalogs: dict[str, dict[str, Any]], tmp_path: Path
) -> None:
    """The scenario on relate alone, under the provenance gate: what the
    comparison above checks of provenance, without RonDB or the public reads,
    so a change to a write path is checked in seconds."""
    impl = scenario.relate()
    names = catalog_scenario.Names(impl.base)
    problems: list[str] = []
    with support.graph_job(tmp_path) as job:
        support.index_foreign_lookups()
        for index, step in enumerate(scenario.STEPS, start=1):
            job.operation_id = f"step-{index}"
            started = datetime.now(UTC)
            with impl.base.routed():
                try:
                    step.run(impl, names, catalogs)
                except Exception:  # noqa: BLE001 - the comparison checks outcomes
                    assert step.fails, step.name
            problems += [
                f"step {index} {step.name}: {line}"
                for line in impl.base.gate.check(job.operation_id, started)
            ]
    assert not problems, "\n".join(problems[:60])
