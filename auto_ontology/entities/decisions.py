# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A person's merge or split of entities, recorded as person rows.

A person row pins its spelling to an entity: the job never writes over it,
and :func:`~auto_ontology.entities.engine.resolve_type` keeps the spelling in
that entity on every later run. A merge pins every spelling of the entities
it joins; a split pins the one spelling it moves.
"""

from __future__ import annotations

import uuid
from collections.abc import Collection
from dataclasses import replace
from datetime import UTC, datetime

from auto_ontology.entities.aliases import (
    PROVENANCE,
    AliasKey,
    AliasRow,
    AliasStore,
    EntityType,
)
from auto_ontology.entities.pairs import METHOD_PERSON


def _pin(
    row: AliasRow, canonical_id: str, name: str, by: str, at: datetime
) -> AliasRow:
    return replace(
        row,
        canonical_id=canonical_id,
        canonical_name=name,
        method=METHOD_PERSON,
        score=1.0,
        src=PROVENANCE[METHOD_PERSON],
        decided_at=at,
        decided_by=by,
    )


def merge(
    store: AliasStore,
    entity_type: EntityType,
    into: str,
    others: Collection[str],
    *,
    by: str,
    name: str | None = None,
    at: datetime | None = None,
) -> list[AliasRow]:
    """Join the entities ``others`` to entity ``into``, as person ``by``;
    returns the rows written.

    Every spelling of ``into`` and of ``others`` becomes a person row of
    ``into``, named ``name`` or what ``into`` is called now. Raises
    ``LookupError``, writing nothing, when ``into`` or one of ``others`` has
    no spelling.
    """
    at = at or datetime.now(UTC)
    rows = store.by_canonical(entity_type, [into, *others])
    missing = {into, *others} - {row.canonical_id for row in rows}
    if missing:
        raise LookupError(
            f"{entity_type.name} entities {sorted(missing)} have no alias"
        )
    kept = [row for row in rows if row.canonical_id == into]
    name = name or max(kept, key=lambda row: row.decided_at).canonical_name
    pinned = [_pin(row, into, name, by, at) for row in rows]
    store.write(entity_type, pinned)
    return pinned


def split(
    store: AliasStore,
    entity_type: EntityType,
    canonical_id: str,
    key: AliasKey,
    *,
    by: str,
    into: str | None = None,
    name: str | None = None,
    at: datetime | None = None,
) -> AliasRow:
    """Move the spelling ``key`` out of entity ``canonical_id``, as person
    ``by``: into entity ``into``, or into a new entity of its own named
    ``name`` or the spelling. Returns the row written. Raises ``LookupError``
    when the entity has no such spelling, or ``into`` no spelling at all.
    """
    at = at or datetime.now(UTC)
    row = next(
        (
            found
            for found in store.by_canonical(entity_type, [canonical_id])
            if found.key == key
        ),
        None,
    )
    if row is None:
        raise LookupError(f"{entity_type.name} entity {canonical_id} has no {key}")
    if into is None:
        target, target_name = str(uuid.uuid4()), name or row.raw_value
    else:
        members = store.by_canonical(entity_type, [into])
        if not members:
            raise LookupError(f"{entity_type.name} entity {into} has no alias")
        target = into
        target_name = name or max(members, key=lambda m: m.decided_at).canonical_name
    pinned = _pin(row, target, target_name, by, at)
    store.write(entity_type, [pinned])
    return pinned
