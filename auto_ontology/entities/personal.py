# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Which spellings are personal data now.

An alias row records ``pii`` when it is resolved, and a column tagged ``PII``
later leaves the flag stale until the next resolve run rewrites it. A reader
of the rows (the review routes, the chat's first phase) therefore decides
from the current tags of the columns the rows are stored in
(:func:`personal_columns`, read from the graph), through
:class:`CurrentPersonalData`. A row is personal data when its column is
tagged now or the row says it is: a column untagged since then stays
withheld until the resolve job rewrites its rows. A row whose column the
graph read no longer links to the Term (the column or its link was removed,
or a newer generation added it) has no tag to read, and is taken for
personal data too.
"""

from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

from auto_ontology.entities.aliases import (
    AliasKey,
    AliasLookup,
    AliasRow,
    AliasStore,
    EntityType,
)

#: ``(database, schema or None, table, column)``: where a spelling is stored,
#: as an alias row's :attr:`~auto_ontology.entities.aliases.AliasRow.location`
#: begins.
Location = tuple[str, str | None, str, str]


def location(link: Mapping[str, Any]) -> Location:
    """The :data:`Location` of a ``NAMES`` link's column, as
    :mod:`auto_ontology.dal.entity_columns` returns links."""
    return (
        link["database_name"],
        link["schema_name"] or None,
        link["table_name"],
        link["column_name"],
    )


@dataclass(frozen=True)
class PersonalColumns:
    """The columns linked to some Terms, in any state, and those of them
    tagged ``PII`` now."""

    linked: frozenset[Location] = frozenset()
    tagged: frozenset[Location] = frozenset()

    def tagged_now(self, row: AliasRow) -> bool | None:
        """Whether ``row``'s column is tagged ``PII`` now; ``None`` when the
        column is not linked to the Terms, so its tags were not read."""
        where = row.location[:4]
        return where in self.tagged if where in self.linked else None

    def __call__(self, row: AliasRow) -> bool:
        """Whether ``row`` is personal data: its column is tagged now, the
        row recorded that it was, or the column is not linked, so whether it
        is cannot be told."""
        where = row.location[:4]
        return row.pii or where in self.tagged or where not in self.linked


def personal_columns(term_ids: Iterable[str]) -> PersonalColumns:
    """The :class:`PersonalColumns` of the Terms ``term_ids``, from the
    graph bound to the caller: their ``NAMES`` links in any state, since a
    row outlives the certification of its column, and which of those columns
    carry the ``PII`` tag. Raises what the reads raise."""
    from auto_ontology.dal.entity_columns import list_by_term
    from auto_ontology.dal.pii import pii_tagged_column_ids

    links = [
        link for term_id in dict.fromkeys(term_ids) for link in list_by_term(term_id)
    ]
    tagged = pii_tagged_column_ids([link["column_id"] for link in links])
    return PersonalColumns(
        linked=frozenset(location(link) for link in links),
        tagged=frozenset(
            location(link) for link in links if link["column_id"] in tagged
        ),
    )


class CurrentPersonalData:
    """``store`` with every row it returns flagged ``pii`` as ``personal``
    decides, so that what a reader may see, and what a person's decision
    writes back, follows the columns' tags now. Writes go to ``store`` as
    they are given; a reader that never writes may hand in an
    :class:`~auto_ontology.entities.aliases.AliasLookup`."""

    def __init__(
        self, store: AliasStore | AliasLookup, personal: PersonalColumns
    ) -> None:
        self._store = store
        self._personal = personal

    def _current(self, rows: Sequence[AliasRow]) -> list[AliasRow]:
        return [
            row if row.pii or not self._personal(row) else replace(row, pii=True)
            for row in rows
        ]

    def read(self, entity_type: EntityType) -> list[AliasRow]:
        return self._current(self._store.read(entity_type))

    def by_normalised(self, entity_type: EntityType, value: str) -> list[AliasRow]:
        return self._current(self._store.by_normalised(entity_type, value))

    def by_normalised_in(
        self, entity_type: EntityType, values: Collection[str]
    ) -> list[AliasRow]:
        return self._current(self._store.by_normalised_in(entity_type, values))

    def by_canonical(
        self, entity_type: EntityType, canonical_ids: Collection[str]
    ) -> list[AliasRow]:
        return self._current(self._store.by_canonical(entity_type, canonical_ids))

    def nearest(
        self, entity_type: EntityType, vector: Sequence[float], k: int
    ) -> list[tuple[AliasRow, float]]:
        hits = self._store.nearest(entity_type, vector, k)
        rows = self._current([row for row, _ in hits])
        return [
            (row, similarity) for row, (_, similarity) in zip(rows, hits, strict=True)
        ]

    def write(self, entity_type: EntityType, rows: Sequence[AliasRow]) -> int:
        return self._store.write(entity_type, rows)

    def delete(self, entity_type: EntityType, keys: Collection[AliasKey]) -> int:
        return self._store.delete(entity_type, keys)

    def entity_page(
        self, entity_type: EntityType, *, skip: int, limit: int
    ) -> tuple[list[str], int]:
        return self._store.entity_page(entity_type, skip=skip, limit=limit)

    def mark_pii(self, entity_type: EntityType, personal: bool) -> None:
        self._store.mark_pii(entity_type, personal)

    def drop_vectors(self, entity_type: EntityType, values: Collection[str]) -> int:
        return self._store.drop_vectors(entity_type, values)

    def vector_keys(self, entity_type: EntityType) -> set[str]:
        return self._store.vector_keys(entity_type)

    def stored(self) -> dict[str, str]:
        return self._store.stored()

    def clear(self, key: str) -> int:
        return self._store.clear(key)
