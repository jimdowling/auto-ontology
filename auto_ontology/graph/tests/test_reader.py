# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Opening the published graph, and the writer's check of the relate CLI."""

from __future__ import annotations

import stat
from pathlib import Path

import pytest
import relate

from auto_ontology.graph import publish, reader


def _published(path: Path) -> Path:
    db = relate.connect(str(path))
    db.execute(
        "CREATE (:Ontology {name: 'sales', published_at: '2026-11-28T00:00:00', "
        "graph_model: 1})-[:ABOUT]->(:Term {name: 'Customer'})"
    )
    db.close()
    return path


def test_a_published_graph_opens_read_only(tmp_path: Path) -> None:
    db = reader.open_graph(_published(tmp_path / "relate.db"))
    try:
        assert reader.describe(db) == {
            "name": "sales",
            "published_at": "2026-11-28T00:00:00",
            "graph_model": 1,
            "nodes": {"Ontology": 1, "Term": 1},
            "relationships": {"ABOUT": 1},
        }
        with pytest.raises(relate.OperationalError, match="WriteOnReadOnly"):
            db.execute("CREATE (:Term {name: 'Order'})")
    finally:
        db.close()


def test_nothing_published_is_reported_without_waiting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(reader.time, "sleep", pytest.fail)
    with pytest.raises(reader.GraphNotPublishedError):
        reader.open_graph(tmp_path / "relate.db")


def test_a_reader_retries_while_a_publish_swaps_the_graph(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "relate.db"
    (tmp_path / ".relate.db.old-1").mkdir()
    sleeps: list[float] = []

    def publish_finishes(seconds: float) -> None:
        sleeps.append(seconds)
        if len(sleeps) == 2:
            _published(target)

    monkeypatch.setattr(reader.time, "sleep", publish_finishes)
    reader.open_graph(target).close()
    assert len(sleeps) == 2


def _fake_cli(directory: Path, version: str) -> None:
    cli = directory / "relate"
    cli.write_text(f"#!/bin/sh\necho 'Relate v{version}'\n")
    cli.chmod(cli.stat().st_mode | stat.S_IEXEC)


def test_the_writer_refuses_a_cli_of_another_version(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fake_cli(tmp_path, "0.9.0")
    monkeypatch.setenv("PATH", str(tmp_path))
    with pytest.raises(publish.GraphPublishError, match="does not match"):
        publish.relate_cli()


def test_the_writer_takes_a_cli_of_the_package_version(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fake_cli(tmp_path, relate.__version__)
    monkeypatch.setenv("PATH", str(tmp_path))
    assert publish.relate_cli() == str(tmp_path / "relate")


def test_without_a_cli_the_writer_says_so(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PATH", str(tmp_path))
    with pytest.raises(publish.GraphPublishError, match="not on PATH"):
        publish.relate_cli()
