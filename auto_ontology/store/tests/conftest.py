# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fixtures of the lineage tests, and the guard against a silent skip.

Tests marked ``database`` need the session's migrated store and skip without
``MYSQL_USER``. With it set, a run that selected such tests and ran none of
them fails: a suite that skipped is not a suite that passed.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from auto_ontology.store.tests import support

_HERE = Path(__file__).parent
_DATABASE = bool(os.environ.get("MYSQL_USER"))
_selected = 0
_ran = 0


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line("markers", "database: needs the migrated test store")


@pytest.hookimpl(trylast=True)
def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    global _selected
    for item in items:
        if _HERE not in item.path.parents or not item.get_closest_marker("database"):
            continue
        if _DATABASE:
            _selected += 1
        else:
            item.add_marker(pytest.mark.skip(reason="MYSQL_* not set"))


def pytest_runtest_logreport(report: pytest.TestReport) -> None:
    global _ran
    if report.when == "call" and not report.skipped and "database" in report.keywords:
        _ran += 1


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    if not _selected or _ran or session.config.option.collectonly:
        return
    if exitstatus not in (pytest.ExitCode.OK, pytest.ExitCode.NO_TESTS_COLLECTED):
        return
    session.exitstatus = pytest.ExitCode.TESTS_FAILED
    session.config.pluginmanager.get_plugin("terminalreporter").write_line(
        f"MYSQL_USER is set and none of the {_selected} selected lineage database "
        "tests ran",
        red=True,
    )


@pytest.fixture
def clean_history() -> None:
    """An empty history at generation 0, and a lease nobody holds."""
    from auto_ontology.dal import schema as s
    from auto_ontology.dal.session import store
    from auto_ontology.store import history

    store().query_write(s.ontology_checkpoint.delete())
    store().query_write(s.job_lease.delete())
    assert history.ensure_generation_zero("graph")


@pytest.fixture
def lineage(clean_history: None, tmp_path: Path) -> support.Lineage:
    return support.lineage_at(tmp_path / "root")


@pytest.fixture
def started(lineage: support.Lineage, tmp_path: Path) -> support.Lineage:
    """A lineage at generation 1: the empty store with the test schema."""
    from auto_ontology.store.writer import first_start

    head = first_start(lineage, tmp_path / "first", support.schema, **support.QUICK)
    assert head.generation == 1
    return lineage
