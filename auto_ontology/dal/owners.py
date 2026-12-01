# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Which node an edit is about, and the owner id stored on it.

An owner id names either an account or a group. It is the ``owner_id``
property of a database, a schema, a table, a term and a SQL attribute, not a
relationship: an account has no node to point at until it is in a group, and
a removed group or member leaves the id behind, as the column did. The writes
are ``datasources.patch_catalog_node`` and the term update. Deciding whether
the caller may edit, and whether a chosen id may own the node, lives in
``auto_ontology.server.owners``.

The RonDB module's ``current_owner`` and ``assign_owner`` took a SQL table and
had no caller; they went with it (plan D18).
"""

from __future__ import annotations

from dataclasses import dataclass

from auto_ontology.store import cypher

#: ``resource:action`` an owner of one of these nodes must hold, and the edit must too.
CATALOG_EDIT = "catalog:edit"

#: ``(label, permission, whether the edit check reads its owner)``, in the
#: order an id is looked up: the first label that has it wins. A column, a
#: column attribute and a SQL attribute are editable, and the page shows the
#: parent's owner; this check does not read one, so a viewer in that owner's
#: group is not admitted. A SQL attribute's own ``owner_id`` is not read.
_SUBJECTS = (
    ("Database", CATALOG_EDIT, True),
    ("Schema", CATALOG_EDIT, True),
    ("Table", CATALOG_EDIT, True),
    ("Term", CATALOG_EDIT, True),
    ("Column", CATALOG_EDIT, False),
    ("ColumnAttribute", CATALOG_EDIT, False),
    ("SqlAttribute", CATALOG_EDIT, False),
)

_LOOKUP = (
    "\n".join(
        f"OPTIONAL MATCH (n{i}:{label} {{id: $id}})"
        for i, (label, _, _) in enumerate(_SUBJECTS)
    )
    + "\nRETURN "
    + ", ".join(
        f"n{i}.id AS id{i}, n{i}.owner_id AS owner{i}" for i in range(len(_SUBJECTS))
    )
    + "\nLIMIT 1"
)


@dataclass(frozen=True)
class EditSubject:
    """The permission an edit needs, and the owner already stored."""

    permission: str
    owner_id: str | None


def edit_subject(entity_id: str) -> EditSubject | None:
    """The node *entity_id* names, or ``None`` when it names none of these.

    A zone, a group, a tag and either kind of analysis are not among them. A
    column, a column attribute and a SQL attribute are, with no owner
    consulted here: the page shows the table's or the term's.
    """
    row = cypher.read(_LOOKUP, id=entity_id)[0]
    for i, (_, permission, reads_owner) in enumerate(_SUBJECTS):
        if row[f"id{i}"] is not None:
            owner_id = row[f"owner{i}"] if reads_owner else None
            return EditSubject(permission=permission, owner_id=owner_id)
    return None
