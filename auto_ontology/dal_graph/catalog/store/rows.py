# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Node upserts: the one write primitive the catalog pipeline uses.

Every writer needs the same thing: *find a node by its identity, create it
with these values if absent, update it if present*. The upsert is keyed on the
**natural** key, not on ``id``: two runs of the parser against the same source
must converge on one node. ``Schema``, ``Table`` and ``Column`` are unique
*within their parent*, which is why :func:`upsert_row` takes ``parent_id``.

**The stored id is never overwritten.** Other nodes' properties and the
vectors refer to it. The parser resolves ids out of the store before writing
(``get_table_ids`` / ``get_column_ids``), so for ``Table`` and ``Column`` the
incoming id already is the stored one; a ``Sql`` matched by its statement text
arrives with a fresh id and keeps the stored one.
"""

from __future__ import annotations

import logging
from typing import Any

from auto_ontology.dal_graph.catalog.store import registry
from auto_ontology.store import cypher

logger = logging.getLogger(__name__)


def _find(
    spec: registry.EntitySpec, match_props: dict[str, Any], parent_id: str | None
) -> dict[str, Any] | None:
    """``{id, parent}`` of the node *match_props* identify, or ``None``."""
    label = spec.label
    parent = f"n.{spec.parent_column}" if spec.parent_column else "null"
    returned = f"RETURN n.id AS id, {parent} AS parent"

    if match_props.get("id"):
        rows = cypher.read(
            f"MATCH (n:{label} {{id: $id}}) {returned}", id=match_props["id"]
        )
        if rows:
            return rows[0]
        # A parser-generated id that is not in the store yet is the normal
        # case for a new node, so identity falls back to the natural key.

    if "database_name" in match_props and spec.parent_label == registry.Labels.DB:
        parent_id = resolve_id(
            registry.Labels.DB, {"name": match_props["database_name"]}
        )
        if parent_id is None:
            return None

    key: dict[str, Any] = {}
    for part in spec.natural_key:
        if part == "parent":
            if spec.parent_column is None:
                raise ValueError(f"{spec.label} has no parent column to match on")
            key[spec.parent_column] = parent_id
            continue
        value = match_props.get(part)
        hashed = spec.hashed_keys.get(part)
        if hashed is not None and value is not None:
            key[hashed] = registry.md5_hex(value)
        else:
            key[part] = value
    # A key part the caller did not supply matches nothing: SQL compared the
    # column with NULL.
    if not key or any(value is None for value in key.values()):
        return None
    pattern = ", ".join(f"{name}: $key.{name}" for name in key)
    rows = cypher.read(f"MATCH (n:{label} {{{pattern}}}) {returned}", key=key)
    return rows[0] if rows else None


def resolve_id(
    label: str,
    match_props: dict[str, Any],
    *,
    parent_id: str | None = None,
) -> str | None:
    """The id of the node *match_props* identify, or ``None``.

    An ``id`` in *match_props* is tried first; one that names nothing falls
    back to the label's natural key, with ``database_name`` naming the parent
    of a ``Schema``. A natural-key part that *match_props* does not carry
    matches nothing.
    """
    found = _find(registry.entity_spec(label), match_props, parent_id)
    return None if found is None else found["id"]


def upsert_row(
    label: str,
    match_props: dict[str, Any],
    properties: dict[str, Any],
    *,
    parent_id: str | None = None,
    on_match: dict[str, Any] | None = None,
) -> str:
    """Create or update one node, returning its id.

    A node that :func:`resolve_id` finds takes *on_match*, and moves under
    *parent_id* when that is another parent than it has. Otherwise
    *properties* are written: as a new node, or onto the node that already
    holds their natural key, which keeps its id. ``id`` is never overwritten.

    Raises :class:`~auto_ontology.store.cypher.MissingNodeError` when
    *parent_id* names no node, and relate's error when a new node lacks a
    part of its key.
    """
    spec = registry.entity_spec(label)
    values = registry.projected(label, properties)
    if spec.parent_column and parent_id is not None:
        values[spec.parent_column] = parent_id

    existing = _find(spec, match_props, parent_id)
    if existing is None:
        merged = {k: v for k, v in values.items() if k != "id"}
        return cypher.merge_node(spec.model, values, merged)

    existing_id = existing["id"]
    incoming_id = properties.get("id")
    if incoming_id and incoming_id != existing_id:
        logger.debug(
            "keeping stored id %s for %s rather than the incoming %s",
            existing_id,
            label,
            incoming_id,
        )

    update = registry.projected(label, dict(on_match or {}))
    update.pop("id", None)
    if spec.parent_column:
        update.pop(spec.parent_column, None)
        if parent_id is not None and parent_id != existing["parent"]:
            cypher.move_node(spec.model, existing_id, parent_id)
    if update:
        cypher.write(
            f"MATCH (n:{spec.label} {{id: $id}})\n"
            + cypher.changing("n", "SET n += $update"),
            id=existing_id,
            update=spec.model.stored(update),
        )
    return existing_id
