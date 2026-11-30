# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Every label, property and relationship type of the graph schema is either
in the project's copy or withheld from it, by a decision with a reason."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import relate

from auto_ontology.catalog.constants import Edges
from auto_ontology.store import graph_schema, project_copy, provenance
from auto_ontology.store.allowlist import (
    ALLOWLIST,
    WITHHELD_LABELS,
    WITHHELD_PROPERTIES,
    WITHHELD_RELATIONSHIPS,
)

#: The node the store writes for itself, which no group's model declares.
_ONTOLOGY = "Ontology"


def _stored(model: graph_schema.NodeModel) -> set[str]:
    return {
        *(p.name for p in model.properties),
        *(p.name for p in model.extra),
        *model.derived,
    }


def _relationship_types() -> set[str]:
    """The types the schema and the catalog's vocabulary name: the schema's
    constants spelled as their value, ``TAGGED = "TAGGED"``."""
    declared = {
        value
        for name, value in vars(graph_schema).items()
        if isinstance(value, str) and value == name
    }
    catalog = {
        value
        for name, value in vars(Edges).items()
        if not name.startswith("_") and isinstance(value, str)
    }
    return declared | catalog


def test_every_label_is_copied_or_withheld() -> None:
    labels = set(graph_schema.MODELS) | {_ONTOLOGY}
    copied, withheld = set(ALLOWLIST.nodes), set(WITHHELD_LABELS)

    assert not copied & withheld
    assert sorted(labels - copied - withheld) == [], "new labels: decide"
    assert sorted((copied | withheld) - labels) == [], "labels no model has"


def test_every_property_of_a_copied_label_is_copied_or_withheld() -> None:
    undecided: dict[str, list[str]] = {}
    unknown: dict[str, list[str]] = {}
    for label, copied in ALLOWLIST.nodes.items():
        withheld = set(WITHHELD_PROPERTIES[label])
        stored = _stored(graph_schema.node(label))
        assert not copied & withheld, label
        if missing := sorted(stored - copied - withheld):
            undecided[label] = missing
        if extra := sorted((copied | withheld) - stored):
            unknown[label] = extra

    assert undecided == {}, "new properties: decide"
    assert unknown == {}, "properties the model does not store"
    assert set(WITHHELD_PROPERTIES) == set(ALLOWLIST.nodes)


def test_every_relationship_type_is_copied_or_withheld() -> None:
    types = _relationship_types()
    copied, withheld = set(ALLOWLIST.relationships), set(WITHHELD_RELATIONSHIPS)

    assert not copied & withheld
    assert sorted(types - copied - withheld) == [], "new relationship types: decide"
    assert sorted((copied | withheld) - types) == [], "types nothing declares"


def test_the_copy_holds_what_section_4_counted_and_no_provenance() -> None:
    properties = [name for names in ALLOWLIST.nodes.values() for name in names]

    assert (len(ALLOWLIST.nodes), len(properties), len(ALLOWLIST.relationships)) == (
        12,
        79,
        9,
    )
    assert not set(properties) & set(provenance.PROPERTIES)
    assert all(
        reason
        for reasons in WITHHELD_PROPERTIES.values()
        for reason in reasons.values()
    )
    assert all(WITHHELD_LABELS.values()) and all(WITHHELD_RELATIONSHIPS.values())


def _store(path: Path) -> None:
    """A store with the schema applied and one of each thing a reader must
    not find."""
    db = relate.connect(str(path))
    try:
        graph_schema.initialise(db)
        stamp = {"src": "person", "at": "now", "by": "alice", "gen": "op-1"}
        db.execute(
            "CREATE (d:Database {id: 'd', name: 'sales', dialect: 'mysql'}) SET d += $p "
            "CREATE (s:Schema {id: 's', database_id: 'd', name: 'main'}) "
            "CREATE (t:Table {id: 't', schema_id: 's', name: 'card', pk: '[\"n\"]'}) "
            "CREATE (c:Column {id: 'c', table_id: 't', name: 'number', "
            "  sample_values: '[\"4111-1111-1111-1111\"]', "
            "  distinct_values: '[\"4111-1111-1111-1111\"]'}) "
            "CREATE (g:Tag {id: 'g', name: 'PII', name_key: 'pii'}) "
            "CREATE (r:Rule {id: 'r', name: 'cards', name_key: 'cards', "
            "  search_term: 'ssn-like-rule'}) "
            "CREATE (d)-[:CONTAINS]->(s)-[:CONTAINS]->(t)-[:CONTAINS]->(c) "
            "CREATE (c)-[:TAGGED {rule_id: 'r', tagged_by: 'alice'}]->(g) "
            "CREATE (r)-[:APPLIES {position: 0}]->(g)",
            {"p": stamp},
        )
    finally:
        db.close()


def _everything(path: Path) -> list[Any]:
    db = relate.connect(str(path), read_only=True)
    try:
        nodes = db.execute("MATCH (n) RETURN labels(n) AS labels, properties(n) AS p")
        found: list[Any] = [dict(row) for row in nodes]
        links = db.execute(
            "MATCH (a)-[r]->(b) RETURN a.id AS a, type(r) AS type, "
            "properties(r) AS p, b.id AS b"
        )
        return found + [dict(row) for row in links]
    finally:
        db.close()


def test_a_project_copy_of_a_real_store_holds_nothing_withheld(tmp_path: Path) -> None:
    _store(tmp_path / "store")

    project_copy.filtered(tmp_path / "store", tmp_path / "copy", ALLOWLIST)

    found = _everything(tmp_path / "copy")
    text = json.dumps(found, default=str)
    for secret in ("4111-1111-1111-1111", "ssn-like-rule", "alice", "mysql"):
        assert secret not in text
    links = [row for row in found if "type" in row]
    assert sorted((row["a"], row["type"], row["b"]) for row in links) == [
        ("c", "TAGGED", "g"),
        ("d", "CONTAINS", "s"),
        ("s", "CONTAINS", "t"),
        ("t", "CONTAINS", "c"),
    ]
    assert all(row["p"] == {} for row in links)
    assert sorted(
        label for row in found if "labels" in row for label in row["labels"]
    ) == [
        "Column",
        "Database",
        "Schema",
        "Table",
        "Tag",
    ]


def test_a_project_copy_holds_the_analyses_a_reader_is_listed(tmp_path: Path) -> None:
    db = relate.connect(str(tmp_path / "store"))
    try:
        graph_schema.initialise(db)
        for state, origin in (
            ("certified", "person"),
            ("certified", "suggested"),
            ("suggested", "suggested"),
            ("rejected", "suggested"),
        ):
            db.execute(
                "CREATE (:CustomAnalysis {id: $id, name: $id, origin: $origin, "
                "state: $state, structured_query: '{}'})",
                {"id": f"{origin}-{state}", "origin": origin, "state": state},
            )
        db.execute(
            "CREATE (:CustomAnalysis {id: 'with-sql', name: 'with-sql', "
            "origin: 'person', state: 'certified'})"
            "-[:HAS_SQL]->(:Sql {id: 'q', sql_full_query: 'SELECT 1', "
            "sql_hash: 'h'})"
        )
        # Neither a statement nor a structured query: no list shows it.
        db.execute(
            "CREATE (:CustomAnalysis {id: 'empty', name: 'empty', "
            "origin: 'person', state: 'certified'})"
        )
    finally:
        db.close()

    project_copy.filtered(tmp_path / "store", tmp_path / "copy", ALLOWLIST)

    copied = _everything(tmp_path / "copy")
    assert sorted(row["p"]["id"] for row in copied if "labels" in row) == [
        "person-certified",
        "q",
        "suggested-certified",
        "suggested-suggested",
        "with-sql",
    ]
