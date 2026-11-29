# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The governance group on relate answers as it does on RonDB, step by step.

The scenario of :mod:`.governance_scenario` runs on both, and after every
step the test compares what the step returned or raised, the whole graph and
every public read, as the catalog group's differential test does. On relate
each step is an operation of its own, after which the provenance gate checks
every node and relationship.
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

from auto_ontology.dal_graph.tests import governance_scenario as scenario
from auto_ontology.dal_graph.tests import support
from auto_ontology.dal_graph.tests.governance_scenario import Governance
from auto_ontology.store import cypher
from dev_tools.fixtures.write_golden.normalise import (
    Binder,
    Clock,
    OracleError,
    make_normaliser,
)
from dev_tools.fixtures.write_golden.observer import normalise_graph
from dev_tools.fixtures.write_golden.runner import difference

#: What refuses a label or a rule for a tag or an object that is not there:
#: a foreign key on RonDB, the lookup before the write on relate.
_MISSING = (IntegrityError, relate.IntegrityError, cypher.MissingNodeError)


def _raised(exc: BaseException, binder: Binder) -> dict[str, Any]:
    if isinstance(exc, _MISSING):
        return {"raised": "integrity"}
    return {"raised": type(exc).__name__, "message": binder.text(str(exc))}


class Run:
    """One implementation's pass over the scenario."""

    def __init__(self, impl: Governance, clock: Clock) -> None:
        self.impl = impl
        self.binder = Binder()
        self.binder.reserve(scenario.DEAD, "<missing>")
        self.normaliser = make_normaliser(self.binder, clock)
        self.steps_run = 0
        self.failures = 0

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
            public = {
                self.binder.text(key): self.normaliser.value(
                    value, f"public|{self.binder.text(key)}"
                )
                for key, value in scenario.read_public(self.impl, graph).items()
            }
        except OracleError as exc:
            normalised, public = {"oracle": str(exc)}, {}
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
            "public": public,
            "provenance": gate,
        }


@pytest.fixture
def store_configured() -> None:
    from auto_ontology.infra.mysql import store_configured

    if not store_configured():
        pytest.skip("MYSQL_* not set: the RonDB side and the history need the store")


def test_the_governance_group_answers_alike_on_rondb_and_relate(
    store_configured: None, tmp_path: Path
) -> None:
    from auto_ontology.dal import types as dal_types

    clock = Clock()
    runs = [Run(scenario.rondb(), clock), Run(scenario.relate(), clock)]
    scenario.clean_rondb()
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
                expected, actual = (run.step(step, job.operation_id) for run in runs)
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
