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
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from auto_ontology.entities.aliases import AliasRow, AliasStore, EntityType
from auto_ontology.entities.normalize import normalise

#: Least cosine similarity of an alias found by embedding.
MIN_SIMILARITY = 0.85

#: ``text -> its vector, or None``.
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


def _entities(
    store: AliasStore,
    entity_type: EntityType,
    scores: dict[str, float],
    matched_by: str,
) -> list[Entity]:
    rows = store.by_canonical(entity_type, list(scores))
    by_entity: dict[str, list[AliasRow]] = defaultdict(list)
    for row in rows:
        by_entity[row.canonical_id].append(row)
    entities = []
    for canonical_id, members in by_entity.items():
        latest = max(members, key=lambda row: row.decided_at)
        # A person's row stays under a table's name after the table is
        # mounted, beside its copy under the feature group: one alias.
        unique: dict[tuple[str, str | None, str, str, str], AliasRow] = {}
        for row in sorted(members, key=lambda row: -row.source_version):
            unique.setdefault(row.location, row)
        aliases = [_alias(row) for row in unique.values()]
        entities.append(
            Entity(
                canonical_id=canonical_id,
                canonical_name=latest.canonical_name,
                entity_type=entity_type.name,
                aliases=tuple(
                    sorted(
                        aliases,
                        key=lambda a: (
                            a.database_name,
                            a.schema_name or "",
                            a.table_name,
                            a.column_name,
                            a.raw_value,
                        ),
                    )
                ),
                matched_by=matched_by,
                score=scores[canonical_id],
            )
        )
    entities.sort(key=lambda entity: (-entity.score, entity.canonical_name))
    return entities


def resolve(
    store: AliasStore,
    entity_type: EntityType,
    mention: str,
    *,
    embed: EmbedQuery | None = None,
    k: int = 5,
    min_similarity: float = MIN_SIMILARITY,
) -> list[Entity]:
    """The entities of ``entity_type`` that ``mention`` names, best first.

    Empty when none does; two or more when the mention is ambiguous, which the
    caller asks the member about. ``embed`` is only called when no spelling
    has the mention's normalised form; without it, such a mention resolves to
    nothing.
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
    vector = embed(mention)
    if not vector:
        return []
    scores: dict[str, float] = {}
    for row, similarity in store.nearest(entity_type, vector, k):
        if similarity >= min_similarity:
            scores[row.canonical_id] = max(
                scores.get(row.canonical_id, 0.0), similarity
            )
    return _entities(store, entity_type, scores, "embedding") if scores else []
