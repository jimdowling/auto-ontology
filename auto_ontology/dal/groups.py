# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""User groups and their members.

A group is a ``Group`` node; each member is a ``HAS_MEMBER`` relationship to
an ``Account``, which holds a Hopsworks username as its id and exists while
some group has it as a member. Accounts are Hopsworks project members, which
this module does not read: a member is stored as given, unchecked, and shown
by that id. Whether an id names a project member, and which project role it
holds, is the caller's to ask Hopsworks.
"""

from __future__ import annotations

from collections import Counter
from typing import Any, NoReturn

import relate

from auto_ontology.dal.schema import GROUP_ROLE_ADMIN, GROUP_ROLE_VIEWER
from auto_ontology.store import cypher, graph_schema
from auto_ontology.store.context import graph_transaction

#: What :func:`update_group` may change.
_EDITABLE = frozenset({"name", "description", "color", "role"})

_GROUP_COLUMNS = (
    "g.id AS id, g.name AS name, g.description AS description, "
    "g.color AS color, g.role AS role, g.created AS created"
)


class GroupNameTaken(ValueError):
    """Another group already holds this name, case-insensitively."""

    def __init__(self, name: str) -> None:
        self.name = name
        super().__init__(f"Group with name {name!r} already exists")


def _require_role(role: str) -> None:
    if role not in (GROUP_ROLE_ADMIN, GROUP_ROLE_VIEWER):
        raise ValueError(f"Role must be admin or viewer, got {role!r}")


def _require_distinct(user_ids: list[str]) -> None:
    """A member twice is refused, as the membership's primary key refused it."""
    repeated = sorted(u for u, times in Counter(user_ids).items() if times > 1)
    if repeated:
        raise ValueError(f"Members given more than once: {repeated}")


def _name_taken(name: str, *, exclude_id: str | None = None) -> bool:
    return any(
        row["id"] != exclude_id
        for row in cypher.read(
            "MATCH (g:Group {name_key: $key}) RETURN g.id AS id",
            key=name.strip().lower(),
        )
    )


def _user_view(user_id: str) -> dict[str, Any]:
    return {"id": user_id, "name": user_id}


def _members(group_ids: list[str]) -> dict[str, list[str]]:
    members: dict[str, list[str]] = {}
    for row in cypher.read_rows(
        "UNWIND $rows AS group_id\n"
        "MATCH (g:Group {id: group_id})\n"
        "MATCH (g)-[:HAS_MEMBER]->(a:Account)\n"
        "RETURN group_id, a.id AS user_id",
        group_ids,
    ):
        members.setdefault(row["group_id"], []).append(row["user_id"])
    return members


def _attach_users(groups: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not groups:
        return []
    members = _members([group["id"] for group in groups])
    attached: list[dict[str, Any]] = []
    for group in groups:
        users = [_user_view(user_id) for user_id in members.get(group["id"], [])]
        users.sort(key=lambda user: (user["name"].lower(), user["id"]))
        attached.append(
            {
                **group,
                "description": group["description"] or "",
                "users": users,
            }
        )
    return attached


def _group_rows(
    *, group_id: str | None = None, user_id: str | None = None
) -> list[dict[str, Any]]:
    if user_id is not None:
        match = "MATCH (a:Account {id: $user_id})\nMATCH (g:Group)-[:HAS_MEMBER]->(a)"
        if group_id is not None:
            match += "\nWHERE g.id = $group_id"
    elif group_id is not None:
        match = "MATCH (g:Group {id: $group_id})"
    else:
        match = "MATCH (g:Group)"
    rows = cypher.read(
        f"{match}\nRETURN {_GROUP_COLUMNS}\nORDER BY toLower(g.name), g.id",
        group_id=group_id,
        user_id=user_id,
    )
    return _attach_users(rows)


def _insert_members(group_id: str, user_ids: list[str]) -> None:
    cypher.write_rows(
        "MATCH (g:Group {id: $group_id})\n"
        "UNWIND $rows AS user_id\n"
        "MERGE (a:Account {id: user_id}) ON CREATE SET a += $prov\n"
        f"CREATE (g)-[r:{graph_schema.HAS_MEMBER}]->(a) SET r += $prov",
        user_ids,
        group_id=group_id,
    )


def _drop_unheld_accounts(user_ids: list[str]) -> None:
    """Delete the accounts among *user_ids* that no group has as a member."""
    cypher.write_rows(
        "UNWIND $rows AS user_id\n"
        "MATCH (a:Account {id: user_id})\n"
        "WHERE NOT EXISTS { (:Group)-[:HAS_MEMBER]->(a) }\n"
        "DELETE a",
        user_ids,
    )


def _replace_members(group_id: str, user_ids: list[str]) -> None:
    """Make *user_ids* the group's members. A member who stays keeps the
    relationship, stamp included."""
    current = _members([group_id]).get(group_id, [])
    removed = [user_id for user_id in current if user_id not in user_ids]
    if removed:
        cypher.write(
            "MATCH (g:Group {id: $group_id})\n"
            "MATCH (g)-[r:HAS_MEMBER]->(a:Account)\n"
            "WHERE a.id IN $removed\n"
            "DELETE r",
            group_id=group_id,
            removed=removed,
        )
        _drop_unheld_accounts(removed)
    _insert_members(
        group_id, [user_id for user_id in user_ids if user_id not in current]
    )


def _raise_name_taken(exc: relate.IntegrityError, name: str) -> NoReturn:
    if "`user_group_key`" not in str(exc):
        raise exc
    raise GroupNameTaken(name) from exc


def list_groups() -> list[dict[str, Any]]:
    """Every group, ordered by lowered name, then id, each with its members
    ordered by lowered id, then id."""
    return _group_rows()


def get_group(group_id: str) -> dict[str, Any] | None:
    """One group with its members, or ``None`` when the id is unknown."""
    rows = _group_rows(group_id=group_id)
    return rows[0] if rows else None


def groups_for_user(user_id: str) -> list[dict[str, Any]]:
    """The groups *user_id* belongs to, ordered as :func:`list_groups`."""
    return _group_rows(user_id=user_id)


def list_users_and_groups() -> dict[str, Any]:
    """Every group, and every id that is a member of one.

    ``users`` holds only ids found in a membership, ordered by lowered id,
    then id, each with the ids of its groups in group-name order. A project
    member in no group is absent; the caller lists project members from
    Hopsworks.
    """
    groups = list_groups()
    group_ids: dict[str, list[str]] = {}
    for group in groups:
        for user in group["users"]:
            group_ids.setdefault(user["id"], []).append(group["id"])
    users = [
        {**_user_view(user_id), "groups": group_ids[user_id]}
        for user_id in sorted(group_ids, key=lambda user_id: (user_id.lower(), user_id))
    ]
    return {"users": users, "groups": groups}


def create_group(
    *,
    name: str,
    description: str | None,
    color: str,
    role: str,
    user_ids: list[str],
) -> dict[str, Any]:
    """Create a group and its membership, one unit, and return the group.

    *name* is stored as given; the caller trims it. *user_ids* are stored
    unchecked. Raises ``ValueError`` for a role other than admin or viewer or
    a member given twice, :class:`GroupNameTaken` when the name is already
    held, and ``relate.IntegrityError`` for a missing color.
    """
    _require_role(role)
    model = graph_schema.node(graph_schema.GROUP)
    with graph_transaction():
        if _name_taken(name):
            raise GroupNameTaken(name)
        _require_distinct(user_ids)
        props = model.created(
            {"name": name, "description": description, "color": color, "role": role}
        )
        try:
            cypher.write("CREATE (g:Group) SET g = $props SET g += $prov", props=props)
        except relate.IntegrityError as exc:
            _raise_name_taken(exc, name)
        _insert_members(props["id"], user_ids)

    group = get_group(props["id"])
    if group is None:  # pragma: no cover - the create just wrote this id
        raise RuntimeError(f"Group {props['id']!r} missing after insert")
    return group


def update_group(
    *,
    group_id: str,
    updates: dict[str, Any],
    user_ids: list[str] | None,
) -> dict[str, Any] | None:
    """Update a group's fields and, when given, replace its members. One unit.

    ``None`` when no group has that id, having written nothing. *updates* may
    hold ``name``, ``description``, ``color`` and ``role``. *user_ids*
    ``None`` leaves membership alone; a list replaces it, including the empty
    list.

    Raises ``ValueError`` for another key in *updates*, a role other than
    admin or viewer or a member given twice, and :class:`GroupNameTaken` as
    :func:`create_group` does. A group's own name is not a collision.
    """
    if "role" in updates:
        _require_role(updates["role"])
    model = graph_schema.node(graph_schema.GROUP)

    try:
        with graph_transaction():
            if not cypher.read(
                "MATCH (g:Group {id: $id}) RETURN g.id AS id", id=group_id
            ):
                return None
            if "name" in updates and _name_taken(updates["name"], exclude_id=group_id):
                raise GroupNameTaken(updates["name"])
            unknown = sorted(set(updates) - _EDITABLE)
            if unknown:
                raise ValueError(f"Cannot update {unknown} of a group")
            if user_ids is not None:
                _require_distinct(user_ids)
            if updates:
                cypher.write(
                    "MATCH (g:Group {id: $id})\n"
                    + cypher.changing("g", "SET g += $values"),
                    id=group_id,
                    values=model.stored(updates),
                )
            if user_ids is not None:
                _replace_members(group_id, user_ids)
    except relate.IntegrityError as exc:
        if "name" in updates:
            _raise_name_taken(exc, updates["name"])
        raise

    return get_group(group_id)


def delete_group(group_id: str) -> bool:
    """Delete one group with its memberships, and every account no other group
    has. One unit. ``False`` when it is absent.

    What the group owned keeps the group's id as its owner.
    """
    with graph_transaction():
        members = _members([group_id]).get(group_id, [])
        deleted = cypher.delete_nodes(graph_schema.GROUP, [group_id])
        _drop_unheld_accounts(members)
    return bool(deleted)
