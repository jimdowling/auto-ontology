# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Instance settings: configuration flags, acronyms and custom prompts.

Configurations, prompts and the questions' analytics are RonDB tables, which
any member writes at any moment: upstream the frontend owned them through
Prisma, on Hopsworks they are app tables and the API serves them.
Configuration values are strings: flags are ``"true"``/``"false"``, numbers
are decimal integer strings.

Acronyms are part of the ontology, on the relate store: an acronym is a name,
unique and exact, and its expansion.
"""

from __future__ import annotations

from typing import Any

from sqlalchemy import func, select

from auto_ontology.dal import ops
from auto_ontology.dal import schema as s
from auto_ontology.dal.session import store, write_transaction
from auto_ontology.dal.types import new_id, utcnow
from auto_ontology.store import cypher, graph_schema

_ACRONYM = graph_schema.node(graph_schema.ACRONYM)
#: What :func:`update_acronym` changes.
_EDITABLE = frozenset({"name", "description"})

_ACRONYM_FIELDS = (
    "a.id AS id, a.name AS name, a.description AS description,\n"
    "  a.created_at AS created_at, a.updated_at AS updated_at"
)


def get_configuration(key: str) -> str | None:
    """The stored value of ``key``, or ``None`` when it has never been set."""
    rows = store().query_read(
        select(s.configurations.c.value).where(s.configurations.c.key == key)
    )
    return rows[0]["value"] if rows else None


def set_configuration(key: str, value: str) -> None:
    ops.upsert(
        s.configurations,
        {"key": key, "value": value},
        key=["key"],
        set_=lambda new: {"value": new.value, "updated_at": utcnow()},
    )


def seed_configuration(key: str, value: str) -> bool:
    """Store ``value`` under ``key`` unless the key is already set; returns whether it was stored."""
    if get_configuration(key) is not None:
        return False
    ops.upsert(s.configurations, {"key": key, "value": value}, key=["key"])
    return True


def list_acronyms(*, newest_first: bool = False) -> list[dict[str, Any]]:
    """Every acronym, oldest first unless ``newest_first``; of two created at
    the same time, the lower id first, or last when newest first."""
    direction = " DESC" if newest_first else ""
    return cypher.read(
        f"MATCH (a:Acronym)\nRETURN {_ACRONYM_FIELDS}\n"
        f"ORDER BY created_at{direction}, id{direction}"
    )


def find_acronym(name: str) -> dict[str, Any] | None:
    """The acronym named exactly *name*, or ``None``."""
    rows = cypher.read(
        f"MATCH (a:Acronym {{name: $name}})\nRETURN {_ACRONYM_FIELDS}", name=name
    )
    return rows[0] if rows else None


def create_acronym(name: str, description: str = "") -> dict[str, Any]:
    """Create an acronym and return it, created and updated at one instant.
    Raises ``relate.IntegrityError`` when the name already exists."""
    rows = cypher.write(
        f"CREATE (a:Acronym) SET a = $props SET a += $prov\nRETURN {_ACRONYM_FIELDS}",
        props=_ACRONYM.created({"name": name, "description": description}),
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
        + f"\nRETURN {_ACRONYM_FIELDS}",
        id=acronym_id,
        values=_ACRONYM.stored({**values, "updated_at": utcnow()}),
    )
    return rows[0] if rows else None


def _acronym_exists(acronym_id: str) -> bool:
    return bool(
        cypher.read("MATCH (a:Acronym {id: $id}) RETURN a.id AS id", id=acronym_id)
    )


def delete_acronym(acronym_id: str) -> bool:
    """Delete the acronym; whether there was one."""
    return bool(cypher.delete_nodes(graph_schema.ACRONYM, [acronym_id]))


def list_prompts() -> list[dict[str, Any]]:
    return store().query_read(select(s.prompts.c.id, s.prompts.c.content))


def get_prompt(prompt_id: str) -> dict[str, Any] | None:
    rows = store().query_read(
        select(s.prompts.c.id, s.prompts.c.content).where(s.prompts.c.id == prompt_id)
    )
    return rows[0] if rows else None


def list_analytics(
    since: Any, skip: int, limit: int | None
) -> tuple[list[dict[str, Any]], int]:
    """Questions asked since ``since``, newest first, paged; and their total."""
    table = s.conversation_analytics
    where = table.c.question_timestamp >= since
    total = store().query_read(
        select(func.count().label("n")).select_from(table).where(where)
    )[0]["n"]
    query = (
        select(*table.c)
        .where(where)
        .order_by(table.c.question_timestamp.desc())
        .offset(skip)
    )
    if limit is not None:
        query = query.limit(limit)
    return store().query_read(query), int(total)


def create_prompt(content: str) -> dict[str, Any]:
    prompt_id = new_id()
    with write_transaction():
        store().query_write(s.prompts.insert().values(id=prompt_id, content=content))
    return {"id": prompt_id, "content": content}


def update_prompt(prompt_id: str, content: str) -> dict[str, Any] | None:
    rows = ops.update_returning(
        s.prompts,
        s.prompts.c.id == prompt_id,
        {"content": content},
        [s.prompts.c.id, s.prompts.c.content],
    )
    return rows[0] if rows else None


def delete_prompt(prompt_id: str) -> bool:
    return bool(
        ops.delete_returning(s.prompts, s.prompts.c.id == prompt_id, [s.prompts.c.id])
    )
