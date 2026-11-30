# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The alias rows of entity resolution and the store that keeps them.

One store per entity type (a Term): on Hopsworks a feature group named
:func:`alias_feature_group` (:mod:`auto_ontology.hopsworks.entity_aliases`),
here in memory for tests and local runs (:class:`MemoryAliasStore`). A row is
one spelling in one column, keyed by where it is stored and the spelling
(:data:`AliasKey`), and says which entity it names.

Rows a person decided (``method`` ``person``) record the decision; the job
never writes over them (:mod:`auto_ontology.entities.decisions` writes them).
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Collection, Sequence
from dataclasses import dataclass, replace
from datetime import datetime
from typing import Protocol

from auto_ontology.hopsworks.mount import NAME_LIMIT, valid_name
from auto_ontology.entities.pairs import (
    METHOD_EMBEDDING,
    METHOD_MODEL,
    METHOD_NORMALISED,
    METHOD_PERSON,
    METHOD_RULE,
)

#: ``(source, source_version, column_name, raw_value)``.
AliasKey = tuple[str, int, str, str]

#: The alias feature group's version.
VERSION = 1
_SUFFIX = "_entity_alias"
_VECTORS_SUFFIX = "_entity_vectors"
#: Longest ``source`` and ``raw_value``: they are the online table's key.
SOURCE_LIMIT = 255
RAW_VALUE_LIMIT = 255

#: Where a written fact came from, as the graph's ``src`` property names it
#: (plan D29), by the method that matched the alias.
PROVENANCE = {
    METHOD_NORMALISED: "entity_resolution",
    METHOD_EMBEDDING: "entity_resolution",
    METHOD_RULE: "rule",
    METHOD_MODEL: "model",
    METHOD_PERSON: "person",
}


def _cut(text: str, limit: int, qualified: str) -> str:
    if len(text) <= limit:
        return text
    digest = hashlib.sha256(qualified.encode()).hexdigest()[:8]
    return f"{text[: limit - 9].rstrip('_')}_{digest}"


def _group_name(term_name: str, prefix: str, suffix: str) -> str:
    head = f"{prefix}_" if prefix else ""
    stem = _cut(valid_name(term_name), NAME_LIMIT - len(suffix) - len(head), term_name)
    return f"{head}{stem}{suffix}"


def alias_feature_group(term_name: str, prefix: str = "") -> str:
    """The alias feature group of entity type ``term_name``:
    ``<prefix>_<term slug>_entity_alias``, the slug cut with a hash of the
    name when the whole would pass Hopsworks' name limit. ``prefix`` is the
    system's feature-group stem, so two systems in one project resolving the
    same Term keep apart."""
    return _group_name(term_name, prefix, _SUFFIX)


def vector_feature_group(term_name: str, prefix: str = "") -> str:
    """The feature group of the embeddings of entity type ``term_name``'s
    normalised spellings, ``<prefix>_<term slug>_entity_vectors``, cut as
    :func:`alias_feature_group` is."""
    return _group_name(term_name, prefix, _VECTORS_SUFFIX)


def source_name(database: str, schema: str | None, table: str) -> str:
    """The ``source`` of an unmounted table: ``database.schema.table``, cut
    with a hash at :data:`SOURCE_LIMIT` characters."""
    qualified = ".".join(part for part in (database, schema, table) if part)
    return _cut(qualified, SOURCE_LIMIT, qualified)


@dataclass(frozen=True)
class EntityType:
    """A Term whose entities are resolved."""

    term_id: str
    name: str

    @property
    def feature_group(self) -> str:
        return alias_feature_group(self.name)


@dataclass(frozen=True)
class ColumnRef:
    """Where an entity column's values are stored: the catalog's table and
    column, and the ``source`` its rows are keyed by, the feature group the
    table is mounted as (with its version) or :func:`source_name` (version 0)."""

    database: str
    schema: str | None
    table: str
    column: str
    source: str
    source_version: int = 0

    @property
    def key(self) -> tuple[str, int, str]:
        return (self.source, self.source_version, self.column)


@dataclass(frozen=True)
class AliasRow:
    """One spelling of an entity in one column."""

    source: str
    source_version: int
    column_name: str
    raw_value: str
    database_name: str
    schema_name: str | None
    table_name: str
    entity_type: str
    canonical_id: str
    canonical_name: str
    normalized_value: str
    method: str
    score: float
    #: The column is tagged as personal data: the row has no embedding.
    pii: bool
    #: Plan D29's ``src``: :data:`PROVENANCE` of ``method``.
    src: str
    decided_at: datetime
    decided_by: str
    embedding: tuple[float, ...] | None = None

    @property
    def key(self) -> AliasKey:
        return (self.source, self.source_version, self.column_name, self.raw_value)

    @property
    def location(self) -> tuple[str, str | None, str, str, str]:
        """The catalog's address of the spelling, which outlives a change of
        ``source`` when the table is mounted."""
        return (
            self.database_name,
            self.schema_name,
            self.table_name,
            self.column_name,
            self.raw_value,
        )

    def same_content(self, other: AliasRow) -> bool:
        """Whether ``other`` says the same about the spelling, whenever and by
        whomever it was decided."""
        return replace(
            self,
            score=round(self.score, 4),
            decided_at=other.decided_at,
            decided_by=other.decided_by,
            embedding=None,
        ) == replace(other, score=round(other.score, 4), embedding=None)


class AliasLookup(Protocol):
    """The reads that find entities by a spelling or by id."""

    def by_normalised(self, entity_type: EntityType, value: str) -> list[AliasRow]:
        """The rows whose normalised value is ``value``."""
        ...

    def by_normalised_in(
        self, entity_type: EntityType, values: Collection[str]
    ) -> list[AliasRow]:
        """The rows whose normalised value is one of ``values``, in one read."""
        ...

    def by_canonical(
        self, entity_type: EntityType, canonical_ids: Collection[str]
    ) -> list[AliasRow]:
        """Every row of the entities ``canonical_ids``."""
        ...

    def nearest(
        self, entity_type: EntityType, vector: Sequence[float], k: int
    ) -> list[tuple[AliasRow, float]]:
        """The ``k`` rows whose embedding is nearest ``vector``, with the
        cosine similarity, nearest first."""
        ...


class AliasStore(AliasLookup, Protocol):
    """The alias rows of each entity type."""

    def read(self, entity_type: EntityType) -> list[AliasRow]:
        """Every row of the type; empty when it has none. Rows may come back
        without their embedding."""
        ...

    def write(self, entity_type: EntityType, rows: Sequence[AliasRow]) -> int:
        """Insert or replace ``rows`` by key; returns how many were written."""
        ...

    def delete(self, entity_type: EntityType, keys: Collection[AliasKey]) -> int:
        """Delete the rows of ``keys``; returns how many were asked for."""
        ...

    def entity_page(
        self, entity_type: EntityType, *, skip: int, limit: int
    ) -> tuple[list[str], int]:
        """The ids of one page of the type's entities, ordered by canonical
        name without regard to case and then by id, and how many entities
        the type has. An entity whose rows disagree on its name is ordered
        by the greatest."""
        ...

    def mark_pii(self, entity_type: EntityType, personal: bool) -> None:
        """Keep the store's ``pii`` keyword in step with whether a column of
        the type is tagged as personal data."""
        ...


def cosine(left: Sequence[float], right: Sequence[float]) -> float:
    dot = sum(a * b for a, b in zip(left, right, strict=False))
    norms = math.sqrt(sum(a * a for a in left)) * math.sqrt(sum(b * b for b in right))
    return dot / norms if norms else 0.0


class MemoryAliasStore:
    """An :class:`AliasStore` in process memory."""

    def __init__(self) -> None:
        self.rows: dict[str, dict[AliasKey, AliasRow]] = {}
        self.pii: dict[str, bool] = {}

    def _type(self, entity_type: EntityType) -> dict[AliasKey, AliasRow]:
        return self.rows.setdefault(entity_type.feature_group, {})

    def read(self, entity_type: EntityType) -> list[AliasRow]:
        return list(self._type(entity_type).values())

    def write(self, entity_type: EntityType, rows: Sequence[AliasRow]) -> int:
        stored = self._type(entity_type)
        for row in rows:
            stored[row.key] = row
        return len(rows)

    def delete(self, entity_type: EntityType, keys: Collection[AliasKey]) -> int:
        stored = self._type(entity_type)
        for key in keys:
            stored.pop(key, None)
        return len(keys)

    def by_normalised(self, entity_type: EntityType, value: str) -> list[AliasRow]:
        return self.by_normalised_in(entity_type, [value])

    def by_normalised_in(
        self, entity_type: EntityType, values: Collection[str]
    ) -> list[AliasRow]:
        wanted = set(values)
        return [
            row
            for row in self._type(entity_type).values()
            if row.normalized_value in wanted
        ]

    def entity_page(
        self, entity_type: EntityType, *, skip: int, limit: int
    ) -> tuple[list[str], int]:
        names: dict[str, str] = {}
        for row in self._type(entity_type).values():
            names[row.canonical_id] = max(
                names.get(row.canonical_id, ""), row.canonical_name
            )
        ordered = sorted(names, key=lambda cid: (names[cid].casefold(), cid))
        return ordered[skip : skip + limit], len(ordered)

    def by_canonical(
        self, entity_type: EntityType, canonical_ids: Collection[str]
    ) -> list[AliasRow]:
        wanted = set(canonical_ids)
        return [
            row
            for row in self._type(entity_type).values()
            if row.canonical_id in wanted
        ]

    def nearest(
        self, entity_type: EntityType, vector: Sequence[float], k: int
    ) -> list[tuple[AliasRow, float]]:
        scored = [
            (row, cosine(vector, row.embedding))
            for row in self._type(entity_type).values()
            if row.embedding
        ]
        scored.sort(key=lambda hit: -hit[1])
        return scored[:k]

    def mark_pii(self, entity_type: EntityType, personal: bool) -> None:
        self.pii[entity_type.feature_group] = personal


class WithoutPersonalData:
    """An :class:`AliasLookup` over ``store`` in which the rows of personal
    data (``pii``) do not exist.

    A row carries its entity's name, which may be one of those spellings, so
    only :meth:`by_canonical` returns names: blank for an entity with a row of
    personal data, and blank on every row the other reads return.
    """

    def __init__(self, store: AliasLookup) -> None:
        self._store = store

    @staticmethod
    def _public(rows: Sequence[AliasRow]) -> list[AliasRow]:
        return [replace(row, canonical_name="") for row in rows if not row.pii]

    def by_normalised(self, entity_type: EntityType, value: str) -> list[AliasRow]:
        return self._public(self._store.by_normalised(entity_type, value))

    def by_normalised_in(
        self, entity_type: EntityType, values: Collection[str]
    ) -> list[AliasRow]:
        return self._public(self._store.by_normalised_in(entity_type, values))

    def by_canonical(
        self, entity_type: EntityType, canonical_ids: Collection[str]
    ) -> list[AliasRow]:
        rows = self._store.by_canonical(entity_type, canonical_ids)
        personal = {row.canonical_id for row in rows if row.pii}
        return [
            replace(row, canonical_name="") if row.canonical_id in personal else row
            for row in rows
            if not row.pii
        ]

    def nearest(
        self, entity_type: EntityType, vector: Sequence[float], k: int
    ) -> list[tuple[AliasRow, float]]:
        return [
            (replace(row, canonical_name=""), similarity)
            for row, similarity in self._store.nearest(entity_type, vector, k)
            if not row.pii
        ]


def readable(store: AliasLookup, *, personal: bool) -> AliasLookup:
    """``store`` as a reader sees it who may read personal data or not."""
    return store if personal else WithoutPersonalData(store)
