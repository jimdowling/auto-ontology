# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The golden fixture's recorded catalog against the connectors it was
recorded through.

The goldens build their fixture from ``dev_tools/fixtures/recorded/``
(:mod:`dev_tools.fixtures.recorded_catalog`). While the connectors exist,
this holds the recording to them: it is what they return for pagila and
chinook now, and the fixture built from it is the fixture built through them,
object for object. It needs the sources named in ``CONNECTION_STRINGS`` and
goes with the connectors; the recording and its own tests
(``dev_tools/fixtures/tests/test_recorded_catalog.py``) stay.
"""

from __future__ import annotations

import difflib
import os
from typing import Any

import pytest

from dev_tools.fixtures import binding, record_catalog, recorded_catalog
from dev_tools.fixtures.write_golden import runner


@pytest.fixture(scope="module")
def sources() -> None:
    """Skips without the fixture databases, except in CI, where a comparison
    that did not run would pass for one that agreed."""
    if os.environ.get("CONNECTION_STRINGS"):
        return
    if os.environ.get("CI"):
        pytest.fail("CONNECTION_STRINGS not set in CI: the recording is unchecked")
    pytest.skip("CONNECTION_STRINGS not set; there are no connectors to compare with")


@pytest.fixture(scope="module")
def built(sources: None, request: pytest.FixtureRequest) -> dict[str, dict[str, Any]]:
    """The fixture's whole state, built from the recording and through the
    connectors, each on a candidate of the session's graph that is discarded:
    every object and relationship and the public reads, under the write
    golden's own observer and normaliser."""
    if not os.environ.get("MYSQL_USER"):
        if os.environ.get("CI"):
            pytest.fail("MYSQL_* not set in CI: the fixtures would not be built")
        pytest.skip("MYSQL_* not set; there is no store to build the fixture on")
    session = request.getfixturevalue("_graph_session")
    states: dict[str, dict[str, Any]] = {}
    for source in ("recording", "connectors"):
        with binding.bound(session, f"golden-fixture-{source}"):
            with runner.scenario_run() as run:
                states[source] = run.seed(source)
    return states


def test_the_recording_is_what_the_connectors_return(sources: None) -> None:
    """Recording again changes no file. A difference is a fixture database
    that changed, or a connector that reads it differently: record again
    (``python -m dev_tools.fixtures.record_catalog``) and review the diff."""
    recorded = record_catalog.record_all()
    assert tuple(recorded) == recorded_catalog.DATABASES
    for database, text in recorded.items():
        on_disk = recorded_catalog.path(database).read_text(encoding="utf-8")
        changed = difflib.unified_diff(
            on_disk.splitlines(),
            text.splitlines(),
            f"recorded/{database}.json",
            "the connector now",
            lineterm="",
            n=1,
        )
        assert text == on_disk, "\n".join(changed)


def test_the_recording_builds_the_fixture_the_connectors_build(
    built: dict[str, dict[str, Any]],
) -> None:
    assert built["recording"]["graph"]["nodes"]["Table"], "an empty fixture"
    assert built["recording"] == built["connectors"], runner.difference(
        built["connectors"],
        built["recording"],
        "the fixture built from the recording is not the connectors'",
    )
