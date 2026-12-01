# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Which entities a mention in a question names, with every spelling of each.

:func:`resolve` looks the mention's normalised form up among a type's aliases
and, when no spelling matches, the alias embedding nearest the mention's. Each
entity comes back with all its aliases and the column each is stored in, which
is what the SQL agent's value anchors need: "this entity is spelled so in this
column".
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass

from auto_ontology.entities.aliases import AliasLookup, AliasRow, EntityType
from auto_ontology.entities.normalize import normalise

#: Least cosine similarity of an alias found by embedding.
MIN_SIMILARITY = 0.85

#: ``normalised text -> its vector, or None``, embedded as the resolve job
#: embeds the stored names: as a passage.
EmbedQuery = Callable[[str], Sequence[float] | None]


@dataclass(frozen=True)
class EntityAlias:
    """A spelling of an entity and the column it is stored in."""

    raw_value: str
    database_name: str
    schema_name: str | None
    table_name: str
    column_name: str
    source: str
    source_version: int
    method: str
    pii: bool


@dataclass(frozen=True)
class Entity:
    canonical_id: str
    canonical_name: str
    entity_type: str
    aliases: tuple[EntityAlias, ...]
    #: ``normalised`` when a spelling matched, ``embedding`` when the
    #: nearest alias did.
    matched_by: str
    score: float


def _alias(row: AliasRow) -> EntityAlias:
    return EntityAlias(
        raw_value=row.raw_value,
        database_name=row.database_name,
        schema_name=row.schema_name,
        table_name=row.table_name,
        column_name=row.column_name,
        source=row.source,
        source_version=row.source_version,
        method=row.method,
        pii=row.pii,
    )


def by_entity(rows: Iterable[AliasRow]) -> dict[str, list[AliasRow]]:
    """``rows`` by entity id, each entity's as :func:`spellings` gives them."""
    grouped: dict[str, list[AliasRow]] = defaultdict(list)
    for row in rows:
        grouped[row.canonical_id].append(row)
    return {
        canonical_id: spellings(members) for canonical_id, members in grouped.items()
    }


def spellings(rows: Iterable[AliasRow]) -> list[AliasRow]:
    """One row per spelling of an entity, ordered by database, schema, table,
    column and spelling."""
    # A person's row stays under a table's name after the table is mounted,
    # beside its copy under the feature group: one spelling.
    unique: dict[tuple[str, str | None, str, str, str], AliasRow] = {}
    for row in sorted(rows, key=lambda row: -row.source_version):
        unique.setdefault(row.location, row)
    return sorted(
        unique.values(),
        key=lambda row: (
            row.database_name,
            row.schema_name or "",
            row.table_name,
            row.column_name,
            row.raw_value,
        ),
    )


def entity_name(rows: Sequence[AliasRow]) -> str:
    """An entity's name: that of its row decided last. ``rows`` is not empty."""
    return max(rows, key=lambda row: row.decided_at).canonical_name


def _entities(
    store: AliasLookup,
    entity_type: EntityType,
    scores: dict[str, float],
    matched_by: str,
) -> list[Entity]:
    entities = [
        Entity(
            canonical_id=canonical_id,
            canonical_name=entity_name(members),
            entity_type=entity_type.name,
            aliases=tuple(_alias(row) for row in members),
            matched_by=matched_by,
            score=scores[canonical_id],
        )
        for canonical_id, members in by_entity(
            store.by_canonical(entity_type, list(scores))
        ).items()
    ]
    entities.sort(key=lambda entity: (-entity.score, entity.canonical_name))
    return entities


def resolve(
    store: AliasLookup,
    entity_type: EntityType,
    mention: str,
    *,
    embed: EmbedQuery | None = None,
    k: int = 5,
    min_similarity: float = MIN_SIMILARITY,
) -> list[Entity]:
    """The entities of ``entity_type`` that ``mention`` names, best first.

    Empty when none does; two or more when the mention is ambiguous, which the
    caller asks the member about. ``embed`` is called with the mention's
    normalised form, the text the stored names were embedded from, and only
    when no spelling has that form; without it, such a mention resolves to
    nothing. Raises what the store or ``embed`` raises.
    """
    value = normalise(mention)
    if not value:
        return []
    matched = store.by_normalised(entity_type, value)
    if matched:
        return _entities(
            store,
            entity_type,
            {row.canonical_id: 1.0 for row in matched},
            "normalised",
        )
    if embed is None:
        return []
    vector = embed(value)
    if not vector:
        return []
    scores: dict[str, float] = {}
    for row, similarity in store.nearest(entity_type, vector, k):
        if similarity >= min_similarity:
            scores[row.canonical_id] = max(
                scores.get(row.canonical_id, 0.0), similarity
            )
    return _entities(store, entity_type, scores, "embedding") if scores else []
