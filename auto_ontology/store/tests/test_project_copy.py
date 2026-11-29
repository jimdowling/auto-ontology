# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The project's copy holds what the allowlist names and nothing else."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
import relate

from auto_ontology.store import manifest, project_copy
from auto_ontology.store.history import Head
from auto_ontology.store.project_copy import Allowlist
from auto_ontology.store.tests import support

READER = Allowlist(
    nodes={
        "Table": frozenset({"id", "name", "description"}),
        "Column": frozenset({"id", "name"}),
        "Tagged": frozenset({"tag"}),
    },
    relationships=frozenset({"HAS", "REFERS_TO"}),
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
        Allowlist(**{"nodes": {}, "relationships": frozenset(), **allowlist})


def test_a_store_that_does_not_open_leaves_no_copy(tmp_path: Path) -> None:
    broken = tmp_path / "broken"
    broken.mkdir()
    (broken / "manifest.json").write_text("{")

    with pytest.raises(relate.Error):
        project_copy.filtered(broken, tmp_path / "copy", READER)
    assert not (tmp_path / "copy").exists()


def test_each_generation_replaces_the_copy_before_it(
    store: Path, tmp_path: Path
) -> None:
    root = tmp_path / "Resources" / "ontology" / "sales" / "graph"
    scratch = tmp_path / "scratch"
    assert project_copy.latest(root) is None
    first = _checkpoint(store, "a" * 32, 7)

    def publish(head: Head) -> Path | None:
        return project_copy.publish(
            store, head, root, READER, system=support.SYSTEM, model=2, scratch=scratch
        )

    copy = publish(first)

    assert copy == root / f"checkpoint-000000000007-{'a' * 32}"
    assert project_copy.latest(root) == copy
    document = manifest.verify(copy)
    assert (document.store, document.generation, document.model) == (
        "project-copy",
        7,
        2,
    )
    assert document.origin == f"checkpoint {'a' * 32}, generation 7"
    assert document.counts.node_count == 4
    assert _rows(copy, "MATCH (t:Table) RETURN count(t) AS tables") == [{"tables": 2}]
    assert list(scratch.iterdir()) == []

    # Asked again, late, or for an older generation: nothing changes.
    assert publish(first) is None
    assert publish(Head("9" * 32, 6, 0, None)) is None
    assert [entry.name for entry in root.iterdir()] == [copy.name]

    # An upload a killed builder left under way does not count as a copy.
    (root / f".tmp-000000000008-{'b' * 32}").mkdir()
    (root / f".tmp-000000000008-{'b' * 32}" / "half-a-file").write_text("stale")
    (root / f".tmp-000000000003-{'c' * 32}").mkdir()
    later = publish(Head("b" * 32, 8, 0, None))

    assert later == root / f"checkpoint-000000000008-{'b' * 32}"
    assert project_copy.latest(root) == later
    assert [entry.name for entry in root.iterdir()] == [later.name]
    manifest.verify(later)
