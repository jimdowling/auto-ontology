# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tags: the part the catalog group calls.

A label is a ``TAGGED`` relationship from the labelled node to its ``Tag``.
Only the three functions the catalog reads and deletes need are here; the rest
of ``auto_ontology.dal.tags`` is ported with the tags group, which also owns
the ``Tag`` node model and its constraints.
"""

from __future__ import annotations

from typing import Any

from auto_ontology.store import cypher

#: ``type`` on a tagged item: which of the five things the label points at.
TARGET_TERM = "term"
TARGET_TABLE = "table"
TARGET_COLUMN = "column"
TARGET_COLUMN_ATTRIBUTE = "column_attribute"
TARGET_SQL_ATTRIBUTE = "sql_attribute"

#: The label of the node each kind names.
_TARGET_LABELS: dict[str, str] = {
    TARGET_TERM: "Term",
    TARGET_TABLE: "Table",
    TARGET_COLUMN: "Column",
    TARGET_COLUMN_ATTRIBUTE: "ColumnAttribute",
    TARGET_SQL_ATTRIBUTE: "SqlAttribute",
}


def _target_label(kind: str) -> str:
    """The label *kind* names. Raises ``ValueError`` for a kind that is none
    of the five: a caller's mistake, not a missing object."""
    try:
        return _TARGET_LABELS[kind]
    except KeyError:
        known = ", ".join(sorted(_TARGET_LABELS))
        raise ValueError(
            f"Unknown tag target {kind!r}; expected one of {known}"
        ) from None


def get_tag_by_name(name: str) -> dict[str, Any] | None:
    """One tag by its case-insensitive, trimmed name, or ``None``."""
    rows = cypher.read(
        "MATCH (g:Tag {name_key: $key})\n"
        "RETURN g.id AS id, g.name AS name, g.created AS created,\n"
        "  g.modified AS modified, g.created_by AS created_by,\n"
        "  g.modified_by AS modified_by",
        key=name.strip().lower(),
    )
    return rows[0] if rows else None


def fetch_tags_map(kind: str, item_ids: list[str]) -> dict[str, list[dict[str, Any]]]:
    """``{item_id: [{id, name}, ...]}`` for objects of one *kind*.

    Each list is ordered by lowered tag name, then tag id. An object with no
    tag is absent from the map. Raises ``ValueError`` for an unknown *kind*.
    """
    label = _target_label(kind)
    if not item_ids:
        return {}

    tags: dict[str, list[dict[str, Any]]] = {}
    for batch in cypher.batches(item_ids):
        rows = cypher.read(
            "UNWIND $rows AS item_id\n"
            f"MATCH (n:{label} {{id: item_id}})\n"
            "MATCH (n)-[:TAGGED]->(g:Tag)\n"
            "RETURN item_id, g.id AS id, g.name AS name\n"
            "ORDER BY toLower(g.name), g.id",
            rows=batch,
        )
        for row in rows:
            tags.setdefault(row["item_id"], []).append(
                {"id": row["id"], "name": row["name"]}
            )
    return tags


def detach_tag(*, tag_id: str, kind: str, item_id: str) -> list[dict[str, Any]] | None:
    """Take *tag_id* off the *kind* object *item_id*.

    Returns the object's remaining tags, or ``None`` when there was no such
    label to remove: an unknown tag, an unknown object and a pair that was
    never linked are one case. Raises ``ValueError`` for an unknown *kind*.
    """
    label = _target_label(kind)
    rows = cypher.write(
        f"MATCH (n:{label} {{id: $item_id}})\n"
        "MATCH (g:Tag {id: $tag_id})\n"
        "MATCH (n)-[r:TAGGED]->(g)\n"
        "DELETE r\n"
        "RETURN count(r) AS removed",
        item_id=item_id,
        tag_id=tag_id,
    )
    if not rows or not rows[0]["removed"]:
        return None
    return fetch_tags_map(kind, [item_id]).get(item_id, [])
