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
"""

from __future__ import annotations

import os

import pytest

from dev_tools.fixtures import capture_dal_write_golden
from dev_tools.fixtures.write_golden import runner, scenario

ORACLE = capture_dal_write_golden.load_oracle()


@pytest.fixture(scope="module")
def replayed() -> runner.Replay:
    """The scenario, run against the store under test.

    Skips only when no store is configured at all. With a store, a missing
    fixture source is a failure: a write golden that quietly did not run is
    the one outcome this suite exists to rule out.
    """
    if not os.environ.get("MYSQL_USER"):
        pytest.skip("MYSQL_* not set; there is no store to replay against")
    assert os.environ.get("CONNECTION_STRINGS"), (
        "CONNECTION_STRINGS is not set, so the fixture sources cannot be read "
        "and the write golden cannot run; see the Makefile's TEST_ENV"
    )
    return runner.replay(ORACLE)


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
    """The counts are the oracle's, so a replay cut short cannot pass."""
    assert (replayed.steps_run, replayed.errors_run) == (
        ORACLE["meta"]["steps"],
        ORACLE["meta"]["error_cases"],
    )
