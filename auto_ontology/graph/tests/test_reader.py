# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Opening the accepted graph and the project's copy, and the projection
while the ontology is in RonDB, with the projection writer's check of the
relate CLI."""

from __future__ import annotations

import functools
import json
import shutil
import stat
from collections.abc import Iterator
from pathlib import Path

import pytest
import relate

from auto_ontology.graph import publish, reader
from auto_ontology.store import context, history, project_copy
from auto_ontology.store.allowlist import ALLOWLIST
from auto_ontology.store.errors import CheckpointCorruptError
from auto_ontology.store.graph_schema import GRAPH_MODEL
from auto_ontology.store.history import Head
from auto_ontology.store.manifest import MANIFEST_NAME
from auto_ontology.store.testing import AppGraph

# region The accepted graph


def _terms(path: Path) -> list[str]:
    db = relate.connect(str(path), read_only=True)
    try:
        rows = db.execute("MATCH (t:Term) RETURN t.name AS name")
        return sorted(row["name"] for row in rows)
    finally:
        db.close()


def _seed(graph: AppGraph, term: str) -> Head:
    with graph.seed():
        context.graph().write(
            "CREATE (:Term {id: $name, name: $name, source: 'manual'})",
            {"name": term},
        )
    return graph.service.head


@pytest.fixture
def lineage(app_graph: AppGraph) -> Iterator[tuple[AppGraph, Path]]:
    """``app_graph`` with its store root, at generation 2: one Term."""
    _seed(app_graph, "Customer")
    yield app_graph, app_graph.lineage.files.root


def test_the_owner_reads_the_checkpoint_the_history_names(
    lineage: tuple[AppGraph, Path],
) -> None:
    app_graph, root = lineage
    # An upload never accepted, whose name sorts after the head's.
    (root / "checkpoint-ffffffffffffffffffffffffffffffff").mkdir()

    found = reader.accepted(root, store=app_graph.lineage.store)

    assert found.head == found.latest == history.head(app_graph.lineage.store)
    assert found.path == root / f"checkpoint-{found.head.id}"
    assert _terms(found.path) == ["Customer"]


def test_a_checkpoint_whose_manifest_is_not_the_accepted_one_is_refused(
    lineage: tuple[AppGraph, Path],
) -> None:
    app_graph, root = lineage
    head = history.head(app_graph.lineage.store)
    written = root / f"checkpoint-{head.id}" / MANIFEST_NAME
    written.write_text(json.dumps(json.loads(written.read_text())))

    with pytest.raises(CheckpointCorruptError, match="accepted"):
        reader.accepted(root, store=app_graph.lineage.store)


def test_nothing_is_read_at_generation_zero(tmp_path: Path) -> None:
    from auto_ontology.dal import schema as s
    from auto_ontology.dal.session import store
    from auto_ontology.infra.mysql import store_configured

    if not store_configured():
        pytest.skip("MYSQL_* not set: the history is in RonDB")
    name = "graph-reader-test"
    history.ensure_generation_zero(name)
    try:
        with pytest.raises(reader.GraphNotPublishedError, match="generation 0"):
            reader.accepted(tmp_path, store=name)
        with pytest.raises(reader.GraphNotPublishedError, match="generation 0"):
            reader.project_copy(tmp_path, store=name)
    finally:
        checkpoint = s.ontology_checkpoint
        store().query_write(checkpoint.delete().where(checkpoint.c.store == name))


def _copy(graph: AppGraph, root: Path, copies: Path, scratch: Path) -> Path:
    head = history.head(graph.lineage.store)
    built = project_copy.publish(
        root / f"checkpoint-{head.id}",
        head,
        copies,
        ALLOWLIST,
        system=graph.lineage.system,
        model=GRAPH_MODEL,
        scratch=scratch,
    )
    assert built is not None
    return built


def test_a_member_reads_the_newest_project_copy_of_an_accepted_generation(
    lineage: tuple[AppGraph, Path], tmp_path: Path
) -> None:
    app_graph, root = lineage
    store = app_graph.lineage.store
    copies = tmp_path / "copies"
    with pytest.raises(reader.GraphNotPublishedError, match="no project copy"):
        reader.project_copy(copies, store=store)

    built = _copy(app_graph, root, copies, tmp_path / "scratch")
    found = reader.project_copy(copies, store=store)
    assert found.path == built
    assert found.head == found.latest == history.head(store)
    assert _terms(found.path) == ["Customer"]

    # An edit in the app: the head has no copy until a job ends.
    later = _seed(app_graph, "Order")
    found = reader.project_copy(copies, store=store)
    assert found.path == built
    assert found.latest == later
    assert found.head.generation == later.generation - 1

    assert _terms(reader.accepted(root, store=store).path) == ["Customer", "Order"]


def test_a_member_opens_the_copy_that_replaced_the_one_it_found(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def generation(number: int) -> reader.Checkpoint:
        head = Head(f"id-{number}", number, 0, None)
        return reader.Checkpoint(tmp_path / f"copy-{number}", head, head)

    found = iter([generation(2), generation(3)])
    monkeypatch.setattr(reader, "project_copy", lambda: next(found))
    relate.connect(str(tmp_path / "copy-3")).close()
    connect = relate.connect

    def replaced(path: str, **options: object) -> relate.Connection:
        if Path(path).name == "copy-2":
            raise relate.OperationalError(
                "read-only open requires an existing database"
            )
        return connect(path, **options)

    monkeypatch.setattr(reader.relate, "connect", replaced)
    reader.open_graph(member=True).close()


def test_open_graph_opens_the_owners_checkpoint_read_only(
    lineage: tuple[AppGraph, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    app_graph, root = lineage
    monkeypatch.setattr(
        reader,
        "accepted",
        functools.partial(reader.accepted, root, store=app_graph.lineage.store),
    )
    db = reader.open_graph()
    try:
        assert [
            dict(row) for row in db.execute("MATCH (t:Term) RETURN t.name AS n")
        ] == [{"n": "Customer"}]
        with pytest.raises(relate.OperationalError, match="WriteOnReadOnly"):
            db.execute("CREATE (:Probe {name: 'Order'})")
    finally:
        db.close()


# endregion

# region The projection, while the ontology is in RonDB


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


def test_the_newest_projection_opens_read_only(tmp_path: Path) -> None:
    directory = tmp_path / "relate.db"
    (directory / "checkpoint-20261127T000000000000Z-z").mkdir(parents=True)
    _published(directory)
    assert reader.latest_checkpoint(directory).name.endswith("Z-a")
    db = reader.open_projection(directory)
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


def test_no_projection_is_reported_without_waiting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(reader.time, "sleep", pytest.fail)
    with pytest.raises(reader.GraphNotPublishedError):
        reader.open_projection(tmp_path / "relate.db")
    (tmp_path / "relate.db").mkdir()
    with pytest.raises(reader.GraphNotPublishedError):
        reader.open_projection(tmp_path / "relate.db")


def test_a_reader_retries_when_a_publish_replaces_its_projection(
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
    reader.open_projection(directory).close()
    assert opened == [old, "checkpoint-20261128T000001000000Z-b"]


def test_a_broken_projection_is_not_retried(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    directory = tmp_path / "relate.db"
    (directory / "checkpoint-20261128T000000000000Z-a").mkdir(parents=True)
    monkeypatch.setattr(reader.time, "sleep", pytest.fail)
    with pytest.raises(relate.OperationalError):
        reader.open_projection(directory)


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


# endregion
