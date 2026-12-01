# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A person's merge or split of entities, recorded as person rows.

A person row pins its spelling to an entity: the job never writes over it,
and :func:`~auto_ontology.entities.engine.resolve_type` keeps the spelling in
that entity on every later run. A merge pins every spelling of the entities
it joins; a split pins the one spelling it moves.

The rows are written :data:`~auto_ontology.entities.aliases.BATCH` at a time.
Right before each write the caller's ``fence`` runs, which raises to stop it
(the app's routes check there that they still hold the writer lease), and
the rows about to be written are read again: one decided since it was read
stops the decision with :class:`~auto_ontology.entities.errors.DecidedMeanwhile`.
A write already under way when another writer takes over still lands.
"""

from __future__ import annotations

import uuid
from collections.abc import Callable, Collection, Sequence
from dataclasses import replace
from datetime import UTC, datetime

from auto_ontology.entities.aliases import (
    BATCH,
    PROVENANCE,
    AliasKey,
    AliasRow,
    AliasStore,
    EntityType,
)
from auto_ontology.entities.errors import DecidedMeanwhile
from auto_ontology.entities.pairs import METHOD_PERSON


def _unfenced() -> None:
    pass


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


def _write(
    store: AliasStore,
    entity_type: EntityType,
    read: Sequence[AliasRow],
    pinned: Sequence[AliasRow],
    fence: Callable[[], None],
    joins: str | None = None,
) -> None:
    """Write ``pinned``, the decided form of the rows ``read``, as the module
    says; ``joins`` is an entity they move into, which has to have a
    spelling still."""
    entities = {row.canonical_id for row in read} | ({joins} if joins else set())
    for start in range(0, len(pinned), BATCH):
        now = {row.key: row for row in store.by_canonical(entity_type, entities)}
        if joins and joins not in {row.canonical_id for row in now.values()}:
            raise DecidedMeanwhile(
                f"{entity_type.name} entity {joins} has no spelling any more"
            )
        for row in read[start : start + BATCH]:
            again = now.get(row.key)
            if (
                again is None
                or again.canonical_id != row.canonical_id
                or again.decided_at != row.decided_at
            ):
                raise DecidedMeanwhile(
                    f"{entity_type.name} spelling {row.key} was decided again "
                    "after it was read"
                )
        fence()
        store.write(entity_type, pinned[start : start + BATCH])


def merge(
    store: AliasStore,
    entity_type: EntityType,
    into: str,
    others: Collection[str],
    *,
    by: str,
    name: str | None = None,
    at: datetime | None = None,
    fence: Callable[[], None] = _unfenced,
) -> list[AliasRow]:
    """Join the entities ``others`` to entity ``into``, as person ``by``;
    returns the rows written.

    Every spelling of ``into`` and of ``others`` becomes a person row of
    ``into``, named ``name`` or what ``into`` is called now. Raises
    ``LookupError``, writing nothing, when ``into`` or one of ``others`` has
    no spelling; :class:`~auto_ontology.entities.errors.DecidedMeanwhile`,
    and what ``fence`` raises, as the module says.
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
    _write(store, entity_type, rows, pinned, fence)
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
    fence: Callable[[], None] = _unfenced,
) -> AliasRow:
    """Move the spelling ``key`` out of entity ``canonical_id``, as person
    ``by``: into entity ``into``, or into a new entity of its own named
    ``name`` or the spelling. Returns the row written. Raises ``LookupError``
    when the entity has no such spelling, or ``into`` no spelling at all;
    :class:`~auto_ontology.entities.errors.DecidedMeanwhile`, also when
    ``into`` has no spelling left by then, and what ``fence`` raises, as the
    module says.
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
    _write(store, entity_type, [row], [pinned], fence, joins=into)
    return pinned
