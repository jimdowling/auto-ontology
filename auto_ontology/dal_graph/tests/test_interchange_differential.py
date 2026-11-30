# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The model interchange on relate exports and imports what it does on RonDB,
step by step.

The scenario of :mod:`.interchange_scenario` runs on both, and after every
step the test compares what the step returned or raised (an export as YAML,
an import's summary with the rows it buffered for embedding), the whole graph
of both layers, and the model interchange's export of every database. A difference is reported with the step's name and
the lines that differ; the test goes on, so one run shows every difference.
On relate each step is an operation of its own, and after it the provenance
gate checks every node and relationship.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pytest

from auto_ontology.dal_graph.tests import catalog_scenario, layers
from auto_ontology.dal_graph.tests import interchange_scenario as scenario


@pytest.fixture(scope="module")
def catalogs() -> dict[str, dict[str, Any]]:
    from auto_ontology.infra.mysql import store_configured

    if not store_configured():
        pytest.skip("MYSQL_* not set: the RonDB side and the history need the store")
    assert os.environ.get("CONNECTION_STRINGS"), (
        "CONNECTION_STRINGS is not set, so the fixture catalogs cannot be read"
    )
    return catalog_scenario.extract()


def test_the_model_interchange_answers_alike_on_rondb_and_relate(
    catalogs: dict[str, dict[str, Any]], tmp_path: Path
) -> None:
    runs, differences = layers.compare(scenario.STEPS, catalogs, tmp_path)

    assert [run.steps_run for run in runs] == [len(scenario.STEPS)] * 2
    assert [run.failures for run in runs] == [
        sum(step.fails for step in scenario.STEPS)
    ] * 2
    assert not differences, f"{len(differences)} differences\n\n" + "\n\n".join(
        differences
    )


def test_every_step_of_the_interchange_scenario_stamps_what_it_writes(
    catalogs: dict[str, dict[str, Any]], tmp_path: Path
) -> None:
    problems = layers.provenance(scenario.STEPS, catalogs, tmp_path)
    assert not problems, "\n".join(problems[:60])
