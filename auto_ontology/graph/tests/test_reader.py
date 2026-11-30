# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Opening the accepted graph and the project's copy."""

from __future__ import annotations

import functools
import json
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path

import pytest
import relate

from auto_ontology.graph import reader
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


def _copy(
    graph: AppGraph,
    root: Path,
    copies: Path,
    scratch: Path,
    allowlist: project_copy.Allowlist = ALLOWLIST,
) -> Path:
    head = history.head(graph.lineage.store)
    built = project_copy.publish(
        root / f"checkpoint-{head.id}",
        head,
        copies,
        allowlist,
        system=graph.lineage.system,
        model=GRAPH_MODEL,
        accepted=project_copy.accepted_in(graph.lineage.store),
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


def test_a_copy_built_under_another_allowlist_is_not_read(
    lineage: tuple[AppGraph, Path], tmp_path: Path
) -> None:
    app_graph, root = lineage
    copies = tmp_path / "copies"
    earlier = replace(ALLOWLIST, version=ALLOWLIST.version - 1)
    _copy(app_graph, root, copies, tmp_path / "scratch", earlier)

    with pytest.raises(reader.GraphNotPublishedError, match="no project copy"):
        reader.project_copy(copies, store=app_graph.lineage.store)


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
