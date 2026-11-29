# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Opening the published graph, and the writer's check of the relate CLI."""

from __future__ import annotations

import shutil
import stat
from pathlib import Path

import pytest
import relate

from auto_ontology.graph import publish, reader


def _published(
    directory: Path, checkpoint: str = "checkpoint-20261128T000000000000Z-a"
) -> Path:
    db = relate.connect(str(directory / checkpoint))
    db.execute(
        "CREATE (:Ontology {name: 'sales', published_at: '2026-11-28T00:00:00', "
        "graph_model: 1})-[:ABOUT]->(:Term {name: 'Customer'})"
    )
    db.close()
    return directory


def test_the_newest_checkpoint_opens_read_only(tmp_path: Path) -> None:
    directory = tmp_path / "relate.db"
    (directory / "checkpoint-20261127T000000000000Z-z").mkdir(parents=True)
    _published(directory)
    assert reader.latest_checkpoint(directory).name.endswith("Z-a")
    db = reader.open_graph(directory)
    try:
        assert reader.describe(db) == {
            "name": "sales",
            "checkpoint": None,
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
    (tmp_path / "relate.db").mkdir()
    with pytest.raises(reader.GraphNotPublishedError):
        reader.open_graph(tmp_path / "relate.db")


def test_a_reader_retries_when_a_publish_replaces_its_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    directory = tmp_path / "relate.db"
    old = "checkpoint-20261128T000000000000Z-a"
    _published(directory, old)
    connect = relate.connect
    opened: list[str] = []

    def publish_during_open(path: str, **kwargs):
        if not kwargs.get("read_only"):
            return connect(path, **kwargs)
        opened.append(Path(path).name)
        if Path(path).name == old:
            _published(directory, "checkpoint-20261128T000001000000Z-b")
            shutil.rmtree(directory / old)
            raise relate.OperationalError(
                "read-only open requires an existing database"
            )
        return connect(path, **kwargs)

    monkeypatch.setattr(reader.relate, "connect", publish_during_open)
    monkeypatch.setattr(reader.time, "sleep", lambda seconds: None)
    reader.open_graph(directory).close()
    assert opened == [old, "checkpoint-20261128T000001000000Z-b"]


def test_a_broken_checkpoint_is_not_retried(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    directory = tmp_path / "relate.db"
    (directory / "checkpoint-20261128T000000000000Z-a").mkdir(parents=True)
    monkeypatch.setattr(reader.time, "sleep", pytest.fail)
    with pytest.raises(relate.OperationalError):
        reader.open_graph(directory)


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
