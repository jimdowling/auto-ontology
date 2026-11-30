# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The project's copy holds what the allowlist names and nothing else."""

from __future__ import annotations

import os
import time
from collections.abc import Callable, Iterator
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
import relate

from auto_ontology.store import context, manifest, project_copy
from auto_ontology.store.allowlist import ALLOWLIST
from auto_ontology.store.history import Head
from auto_ontology.store.project_copy import Allowlist, Follower
from auto_ontology.store.testing import AppGraph, app_graph
from auto_ontology.store.tests import support

READER = Allowlist(
    nodes={
        "Table": frozenset({"id", "name", "description"}),
        "Column": frozenset({"id", "name"}),
        "Tagged": frozenset({"tag"}),
    },
    relationships=frozenset({"HAS", "REFERS_TO"}),
    version=1,
)
# What a reader must never find, in any spelling a file could hold it in.
SECRETS = ("4111-1111-1111-1111", "ssn-like-rule", "alice@example.com")


def _rows(path: Path, query: str) -> list[dict[str, Any]]:
    db = relate.connect(str(path), read_only=True)
    try:
        return [dict(row) for row in db.execute(query)]
    finally:
        db.close()


def _checkpoint(directory: Path, checkpoint_id: str, generation: int) -> Head:
    """Close the store in ``directory`` as a published checkpoint."""
    document = manifest.Manifest(
        system=support.SYSTEM,
        store="graph",
        checkpoint_id=checkpoint_id,
        generation=generation,
        epoch=0,
        parent_id="parent",
        operation_id="op",
        published_at=datetime(2026, 11, 29, 12, 0, tzinfo=UTC),
        publisher="test",
        model=support.MODEL,
        relate_version=relate.__version__,
        store_format=manifest.store_format(directory),
        counts=manifest.count(directory),
        files=manifest.scan(directory),
    )
    return Head(checkpoint_id, generation, 0, manifest.write(directory, document))


@pytest.fixture
def store(tmp_path: Path) -> Path:
    directory = tmp_path / "store"
    db = relate.connect(str(directory))
    for label in ("Table", "Column"):
        db.execute(
            f"CREATE CONSTRAINT {label.lower()}_id IF NOT EXISTS "
            f"FOR (n:{label}) REQUIRE n.id IS UNIQUE"
        )
    db.execute(
        "CREATE (t:Table {id: 't1', name: 'customers', owner: $owner}) "
        "CREATE (c:Column:Tagged {id: 'c1', name: 'card', tag: 'pii', "
        "sample_values: [$card]}) "
        "CREATE (d:Column {id: 'c2', name: 'customer_id'}) "
        "CREATE (o:Table {id: 't2', name: 'orders', description: 'One per order.'}) "
        "CREATE (r:Rule {id: 'r1', name: $rule, terms: ['card']}) "
        "CREATE (t)-[:HAS {added_by: $owner}]->(c) "
        "CREATE (o)-[:HAS]->(d) "
        "CREATE (d)-[:REFERS_TO]->(t) "
        "CREATE (r)-[:APPLIED]->(c) "
        "CREATE (c)-[:PROFILED_BY]->(t)",
        {"owner": SECRETS[2], "card": SECRETS[0], "rule": SECRETS[1]},
    )
    db.close()
    return directory


def test_the_copy_holds_the_allowed_labels_properties_and_relationships(
    store: Path, tmp_path: Path
) -> None:
    target = tmp_path / "copy"
    before = manifest.scan(store)

    counts = project_copy.filtered(store, target, READER)

    assert manifest.scan(store) == before
    assert counts.nodes == {"Table": 2, "Column": 2, "Tagged": 1}
    assert counts.relationships == {"HAS": 2, "REFERS_TO": 1}
    nodes = _rows(
        target, "MATCH (n) RETURN labels(n) AS labels, properties(n) AS properties"
    )
    assert sorted(nodes, key=lambda node: node["properties"]["id"]) == [
        {
            "labels": ["Column", "Tagged"],
            "properties": {"id": "c1", "name": "card", "tag": "pii"},
        },
        {"labels": ["Column"], "properties": {"id": "c2", "name": "customer_id"}},
        {"labels": ["Table"], "properties": {"id": "t1", "name": "customers"}},
        {
            "labels": ["Table"],
            "properties": {
                "id": "t2",
                "name": "orders",
                "description": "One per order.",
            },
        },
    ]
    relationships = _rows(
        target,
        "MATCH (a)-[r]->(b) RETURN a.id AS source, type(r) AS type, b.id AS target, "
        "properties(r) AS properties",
    )
    assert sorted(relationships, key=lambda found: found["source"]) == [
        {"source": "c2", "type": "REFERS_TO", "target": "t1", "properties": {}},
        {"source": "t1", "type": "HAS", "target": "c1", "properties": {}},
        {"source": "t2", "type": "HAS", "target": "c2", "properties": {}},
    ]


def test_nothing_the_allowlist_does_not_name_is_in_the_copy(
    store: Path, tmp_path: Path
) -> None:
    held = str(_rows(store, "MATCH (n) RETURN properties(n) AS properties"))
    held += str(_rows(store, "MATCH ()-[r]->() RETURN properties(r) AS properties"))
    assert all(secret in held for secret in SECRETS)

    target = tmp_path / "copy"
    project_copy.filtered(store, target, READER)

    # relate compresses what it stores, so the files say nothing by their
    # bytes: the copy is asked for everything it holds.
    labels = _rows(target, "MATCH (n) UNWIND labels(n) AS label RETURN DISTINCT label")
    keys = _rows(target, "MATCH (n) UNWIND keys(n) AS key RETURN DISTINCT key")
    types = _rows(target, "MATCH ()-[r]->() RETURN DISTINCT type(r) AS type")
    assert {row["label"] for row in labels} == {"Table", "Column", "Tagged"}
    assert {row["key"] for row in keys} == {"id", "name", "description", "tag"}
    assert {row["type"] for row in types} == {"HAS", "REFERS_TO"}
    everything = str(_rows(target, "MATCH (n) RETURN properties(n) AS properties"))
    everything += str(
        _rows(target, "MATCH ()-[r]->() RETURN properties(r) AS properties")
    )
    assert not any(secret in everything for secret in SECRETS)
    assert "customers" in everything


def test_the_copy_is_looked_up_by_id(store: Path, tmp_path: Path) -> None:
    target = tmp_path / "copy"
    project_copy.filtered(store, target, READER)

    db = relate.connect(str(target))
    try:
        with pytest.raises(relate.Error):
            db.execute("CREATE (:Table {id: 't1'})")
        db.execute("CREATE (:Tagged {tag: 'pii'})")
    finally:
        db.close()


@pytest.mark.parametrize(
    "allowlist",
    [
        {"nodes": {"Table`) DETACH DELETE (n": frozenset()}},
        {"nodes": {"Table": frozenset({"name}) SET n.x = 1 //"})}},
        {"nodes": {"Table": frozenset({"_copied_from"})}},
        {"relationships": frozenset({"HAS|APPLIED"})},
    ],
)
def test_an_allowlist_takes_plain_names_only(allowlist: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match="cannot be a name"):
        Allowlist(
            **{"nodes": {}, "relationships": frozenset(), "version": 1, **allowlist}
        )


def test_a_condition_selects_the_rows_of_its_label(store: Path, tmp_path: Path) -> None:
    allowlist = replace(READER, where={"Table": lambda n: f"{n}.description IS NULL"})

    project_copy.filtered(store, tmp_path / "copy", allowlist)

    tables = _rows(tmp_path / "copy", "MATCH (t:Table) RETURN t.id AS id")
    assert tables == [{"id": "t1"}]


def test_a_store_that_does_not_open_leaves_no_copy(tmp_path: Path) -> None:
    broken = tmp_path / "broken"
    broken.mkdir()
    (broken / "manifest.json").write_text("{")

    with pytest.raises(relate.Error):
        project_copy.filtered(broken, tmp_path / "copy", READER)
    assert not (tmp_path / "copy").exists()


#: The history the copies of these tests are of: checkpoint id to the
#: generation it was accepted as.
ACCEPTED = {"a" * 32: 7, "9" * 32: 6, "b" * 32: 8}


def _age(upload: Path) -> None:
    """Make ``upload`` look untouched for longer than a live builder takes."""
    then = time.time() - project_copy.STALE_UPLOAD_SECONDS - 60
    os.utime(upload, (then, then))


def _publisher(
    store: Path, tmp_path: Path, allowlist: Allowlist = READER
) -> tuple[Path, Callable[[Head], Path | None]]:
    root = tmp_path / "Resources" / "ontology" / "sales" / "graph"

    def publish(head: Head) -> Path | None:
        return project_copy.publish(
            store,
            head,
            root,
            allowlist,
            system=support.SYSTEM,
            model=2,
            accepted=ACCEPTED.get,
            scratch=tmp_path / "scratch",
        )

    return root, publish


def test_each_generation_replaces_the_copy_before_it(
    store: Path, tmp_path: Path
) -> None:
    root, publish = _publisher(store, tmp_path)
    scratch = tmp_path / "scratch"
    assert project_copy.latest(root) is None
    first = _checkpoint(store, "a" * 32, 7)

    copy = publish(first)

    assert copy == root / f"checkpoint-000000000007-v1-{'a' * 32}"
    assert project_copy.latest(root) == copy
    document = manifest.verify(copy)
    assert (
        document.store,
        document.generation,
        document.model,
        document.policy_version,
    ) == ("project-copy", 7, 2, 1)
    assert document.origin == f"checkpoint {'a' * 32}, generation 7"
    assert document.counts.node_count == 4
    assert _rows(copy, "MATCH (t:Table) RETURN count(t) AS tables") == [{"tables": 2}]
    assert list(scratch.iterdir()) == []

    # Asked again, late, or for an older generation: nothing changes.
    assert publish(first) is None
    assert publish(Head("9" * 32, 6, 0, None)) is None
    assert [entry.name for entry in root.iterdir()] == [copy.name]

    # Uploads do not count as copies. One nobody wrote to for an hour is a
    # killed builder's; a younger one, of whatever generation, may be
    # another builder's, still under way.
    under_way = root / f".tmp-000000000007-v1-{'a' * 32}-{'d' * 32}"
    under_way.mkdir()
    (under_way / "half").write_text("x")
    killed = root / f".tmp-000000000008-v1-{'b' * 32}-{'e' * 32}"
    killed.mkdir()
    _age(killed)
    later = publish(Head("b" * 32, 8, 0, None))

    assert later == root / f"checkpoint-000000000008-v1-{'b' * 32}"
    assert project_copy.latest(root) == later
    assert sorted(entry.name for entry in root.iterdir()) == [
        under_way.name,
        later.name,
    ]
    manifest.verify(later)


def test_a_builder_never_removes_a_complete_copy_of_its_generation(
    store: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from auto_ontology.store import files

    root, publish = _publisher(store, tmp_path)
    head = _checkpoint(store, "a" * 32, 7)
    filtered = project_copy.filtered
    won: list[Path | None] = []

    def dies(source: Path, target: Path, **options: object) -> None:
        raise OSError("the builder's pod was killed")

    def overtaken(source: Path, target: Path, allowlist: Allowlist) -> Any:
        # Builder B found no copy and builds; builder A, which started
        # earlier, completes its copy meanwhile, and then B is killed during
        # its upload.
        monkeypatch.setattr(project_copy, "filtered", filtered)
        won.append(publish(head))
        monkeypatch.setattr(files, "copy_tree", dies)
        monkeypatch.setattr(project_copy, "copy_tree", dies, raising=False)
        return filtered(source, target, allowlist)

    monkeypatch.setattr(project_copy, "filtered", overtaken)

    with pytest.raises(OSError, match="killed"):
        publish(head)

    assert won == [root / f"checkpoint-000000000007-v1-{'a' * 32}"]
    assert [entry.name for entry in root.iterdir()] == [won[0].name]
    manifest.verify(won[0])


def test_a_builder_that_finishes_second_leaves_the_first_ones_copy(
    store: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, publish = _publisher(store, tmp_path)
    head = _checkpoint(store, "a" * 32, 7)
    filtered = project_copy.filtered
    won: list[Path | None] = []

    def overtaken(source: Path, target: Path, allowlist: Allowlist) -> Any:
        monkeypatch.setattr(project_copy, "filtered", filtered)
        won.append(publish(head))
        (won[0] / "first").write_text("the copy readers may have opened")
        return filtered(source, target, allowlist)

    monkeypatch.setattr(project_copy, "filtered", overtaken)

    assert publish(head) is None

    assert [entry.name for entry in root.iterdir()] == [won[0].name]
    assert (won[0] / "first").exists()


def test_a_copy_another_system_of_the_slug_left_is_replaced(
    store: Path, tmp_path: Path
) -> None:
    root, publish = _publisher(store, tmp_path)
    head = _checkpoint(store, "a" * 32, 7)
    # A later generation of an earlier system, which this history never
    # accepted, and an upload of it its killed builder left.
    foreign = root / f"checkpoint-000000000042-v1-{'f' * 32}"
    foreign.mkdir(parents=True)
    upload = root / f".tmp-000000000043-v1-{'f' * 32}-{'d' * 32}"
    upload.mkdir()
    _age(upload)

    copy = publish(head)

    assert copy == root / f"checkpoint-000000000007-v1-{'a' * 32}"
    assert [entry.name for entry in root.iterdir()] == [copy.name]
    assert project_copy.latest(root) == copy
    assert project_copy.holds(root, head, ACCEPTED.get, READER.version)


def test_a_build_that_finds_its_copy_still_removes_the_leftovers(
    store: Path, tmp_path: Path
) -> None:
    root, publish = _publisher(store, tmp_path)
    head = _checkpoint(store, "a" * 32, 7)
    copy = publish(head)
    assert copy is not None
    # What an earlier system of the slug left after this one's copy was
    # built, and an older copy of this lineage a build killed before its
    # removal left.
    foreign = root / f"checkpoint-000000000042-v1-{'f' * 32}"
    foreign.mkdir()
    older = root / f"checkpoint-000000000006-v1-{'9' * 32}"
    older.mkdir()

    assert publish(head) is None

    assert [entry.name for entry in root.iterdir()] == [copy.name]


def test_a_late_builder_of_an_earlier_generation_leaves_the_later_copy(
    store: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, publish = _publisher(store, tmp_path)
    head = _checkpoint(store, "a" * 32, 7)
    filtered = project_copy.filtered
    later: list[Path | None] = []

    def overtaken(source: Path, target: Path, allowlist: Allowlist) -> Any:
        # The builder of generation 7 found no copy and builds; generation 8
        # is copied meanwhile.
        monkeypatch.setattr(project_copy, "filtered", filtered)
        later.append(publish(Head("b" * 32, 8, 0, None)))
        return filtered(source, target, allowlist)

    monkeypatch.setattr(project_copy, "filtered", overtaken)

    assert publish(head) is None

    assert later == [root / f"checkpoint-000000000008-v1-{'b' * 32}"]
    assert [entry.name for entry in root.iterdir()] == [later[0].name]


def test_a_copy_built_under_another_allowlist_version_is_replaced(
    store: Path, tmp_path: Path
) -> None:
    head = _checkpoint(store, "a" * 32, 7)
    root, publish = _publisher(store, tmp_path)
    before = publish(head)
    assert before is not None
    # A copy of the same generation named before copies had a version.
    unversioned = root / f"checkpoint-000000000007-{'a' * 32}"
    unversioned.mkdir()
    narrower = replace(READER, version=2, relationships=frozenset({"HAS"}))
    assert not project_copy.holds(root, head, ACCEPTED.get, narrower.version)

    _, rebuild = _publisher(store, tmp_path, narrower)
    copy = rebuild(head)

    assert copy == root / f"checkpoint-000000000007-v2-{'a' * 32}"
    assert [entry.name for entry in root.iterdir()] == [copy.name]
    assert manifest.verify(copy).policy_version == 2
    assert _rows(copy, "MATCH ()-[r]->() RETURN DISTINCT type(r) AS type") == [
        {"type": "HAS"}
    ]


@pytest.fixture
def served(tmp_path: Path) -> Iterator[AppGraph]:
    """A running graph service of a lineage at generation 1, as the app's."""
    from auto_ontology.infra.mysql import store_configured

    if not store_configured():
        pytest.skip("MYSQL_* not set: the history is in RonDB")
    with app_graph(tmp_path / "app") as app:
        yield app


def _follower(
    app: AppGraph, root: Path, delay_seconds: float, retry_seconds: float = 3600.0
) -> Follower:
    return Follower(
        app.service,
        root,
        ALLOWLIST,
        system=support.SYSTEM,
        model=2,
        accepted=project_copy.accepted_in(app.lineage.store),
        scratch=root.parent / "scratch",
        delay_seconds=delay_seconds,
        retry_seconds=retry_seconds,
    )


def _name(head: Head) -> str:
    return f"checkpoint-{project_copy.copy_name(head, ALLOWLIST.version)}"


def _copied(root: Path, head: Head, seconds: float = 20.0) -> Path:
    """The copy of ``head`` in ``root``, once it is there."""
    deadline = time.monotonic() + seconds
    name = _name(head)
    while time.monotonic() < deadline:
        newest = project_copy.latest(root)
        if newest is not None and newest.name >= name:
            return newest
        time.sleep(0.05)
    raise AssertionError(f"no copy of generation {head.generation} in {root}")


def _tags(copy: Path) -> list[str]:
    return [row["name"] for row in _rows(copy, "MATCH (t:Tag) RETURN t.name AS name")]


def test_an_app_edit_reaches_the_project_copy_without_a_job(
    served: AppGraph, tmp_path: Path
) -> None:
    root = tmp_path / "copies"
    follower = _follower(served, root, delay_seconds=0.1)
    follower.start()
    try:
        # What an earlier process left uncopied is built at the start.
        assert _tags(_copied(root, served.service.head)) == []

        with served.seed() as write:
            context.graph().write(
                "CREATE (:Tag {id: 'g1', name: 'Finance', name_key: 'finance'})"
            )
        assert write.published

        assert _tags(_copied(root, write.head)) == ["Finance"]
    finally:
        follower.stop()
    assert [entry.name for entry in root.iterdir()] == [_name(write.head)]


def test_the_stop_builds_the_copy_still_pending(
    served: AppGraph, tmp_path: Path
) -> None:
    root = tmp_path / "copies"
    follower = _follower(served, root, delay_seconds=3600.0)
    follower.start()
    _copied(root, served.service.head)

    with served.seed() as write:
        context.graph().write(
            "CREATE (:Tag {id: 'g1', name: 'Finance', name_key: 'finance'})"
        )
    time.sleep(0.2)
    assert project_copy.latest(root) != root / _name(write.head)

    follower.stop()

    assert _tags(_copied(root, write.head, seconds=0.1)) == ["Finance"]


@pytest.fixture
def failing_once(monkeypatch: pytest.MonkeyPatch) -> list[Exception]:
    """The next build of the project's copy fails; returns what is left to
    raise."""
    publish = project_copy.publish
    failures: list[Exception] = [OSError("the mount is gone")]

    def flaky(*args: Any, **options: Any) -> Path | None:
        if failures:
            raise failures.pop()
        return publish(*args, **options)

    monkeypatch.setattr(project_copy, "publish", flaky)
    return failures


def test_a_failed_build_is_tried_again_with_nothing_else_served(
    served: AppGraph, tmp_path: Path, failing_once: list[Exception]
) -> None:
    root = tmp_path / "copies"
    follower = _follower(served, root, delay_seconds=0.05, retry_seconds=0.05)
    follower.start()
    try:
        _copied(root, served.service.head, seconds=5.0)
    finally:
        follower.stop()
    assert failing_once == []


def test_the_stop_builds_a_generation_whose_build_failed(
    served: AppGraph, tmp_path: Path, failing_once: list[Exception]
) -> None:
    root = tmp_path / "copies"
    follower = _follower(served, root, delay_seconds=0.05)
    follower.start()
    deadline = time.monotonic() + 5.0
    while failing_once and time.monotonic() < deadline:
        time.sleep(0.01)
    assert failing_once == []
    assert project_copy.latest(root) is None

    follower.stop()

    _copied(root, served.service.head, seconds=0.1)
