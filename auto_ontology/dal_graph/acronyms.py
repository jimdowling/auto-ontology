# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Acronyms on the relate store: the acronym half of
:mod:`auto_ontology.dal.settings`.

An acronym is a name, unique and exact, and its expansion. Configurations,
prompts and analytics stay in RonDB: any member writes them at any moment.
"""

from __future__ import annotations

from typing import Any

from auto_ontology.dal.types import utcnow
from auto_ontology.store import cypher, graph_schema

_MODEL = graph_schema.node(graph_schema.ACRONYM)
#: What :func:`update_acronym` changes.
_EDITABLE = frozenset({"name", "description"})

_FIELDS = (
    "a.id AS id, a.name AS name, a.description AS description,\n"
    "  a.created_at AS created_at, a.updated_at AS updated_at"
)


def list_acronyms(*, newest_first: bool = False) -> list[dict[str, Any]]:
    """Every acronym, oldest first unless ``newest_first``; of two created at
    the same time, the lower id first, or last when newest first."""
    direction = " DESC" if newest_first else ""
    return cypher.read(
        f"MATCH (a:Acronym)\nRETURN {_FIELDS}\n"
        f"ORDER BY created_at{direction}, id{direction}"
    )


def find_acronym(name: str) -> dict[str, Any] | None:
    """The acronym named exactly *name*, or ``None``."""
    rows = cypher.read(
        f"MATCH (a:Acronym {{name: $name}})\nRETURN {_FIELDS}", name=name
    )
    return rows[0] if rows else None


def create_acronym(name: str, description: str = "") -> dict[str, Any]:
    """Create an acronym and return it, created and updated at one instant.
    Raises ``relate.IntegrityError`` when the name already exists."""
    rows = cypher.write(
        f"CREATE (a:Acronym) SET a = $props SET a += $prov\nRETURN {_FIELDS}",
        props=_MODEL.created({"name": name, "description": description}),
    )
    return rows[0]


def update_acronym(acronym_id: str, **values: Any) -> dict[str, Any] | None:
    """Update ``name`` and/or ``description`` and set ``updated_at``, and
    return the acronym; ``None`` when the id is unknown. Raises
    ``relate.IntegrityError`` when the new name is another acronym's, and
    ``ValueError`` for another field, when the acronym exists."""
    unknown = sorted(set(values) - _EDITABLE)
    if unknown and _acronym_exists(acronym_id):
        raise ValueError(f"an acronym has no editable {', '.join(unknown)}")
    rows = cypher.write(
        "MATCH (a:Acronym {id: $id})\n"
        + cypher.changing("a", "SET a += $values")
        + f"\nRETURN {_FIELDS}",
        id=acronym_id,
        values=_MODEL.stored({**values, "updated_at": utcnow()}),
    )
    return rows[0] if rows else None


def _acronym_exists(acronym_id: str) -> bool:
    return bool(
        cypher.read("MATCH (a:Acronym {id: $id}) RETURN a.id AS id", id=acronym_id)
    )


def delete_acronym(acronym_id: str) -> bool:
    """Delete the acronym; whether there was one."""
    return bool(cypher.delete_nodes(graph_schema.ACRONYM, [acronym_id]))
