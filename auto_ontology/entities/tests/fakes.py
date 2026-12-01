# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A model and an embedder that record what they are given, and a small
store of resolved aliases."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime

from auto_ontology.entities.adjudicate import Candidate
from auto_ontology.entities.aliases import AliasRow, EntityType, MemoryAliasStore
from auto_ontology.entities.normalize import normalise
from auto_ontology.entities.personal import PersonalColumns

DIMENSION = 64

CUSTOMER = EntityType("term-1", "Customer")
CONTACT = EntityType("term-2", "Contact")


def trigram_vector(text: str) -> list[float]:
    """Character trigrams hashed into :data:`DIMENSION` buckets: close
    spellings get close vectors."""
    padded = f"  {text.casefold()} "
    vector = [0.0] * DIMENSION
    for start in range(len(padded) - 2):
        digest = hashlib.sha256(padded[start : start + 3].encode()).digest()
        vector[digest[0] % DIMENSION] += 1.0
    norm = math.sqrt(sum(x * x for x in vector)) or 1.0
    return [x / norm for x in vector]


class RecordingEmbedder:
    """Embeds with :func:`trigram_vector`, or with ``fixed`` for the texts
    it names, and records every text."""

    def __init__(self, fixed: Mapping[str, Sequence[float]] | None = None) -> None:
        self.fixed = dict(fixed or {})
        self.texts: list[str] = []

    def __call__(self, texts: Sequence[str]) -> list[list[float] | None]:
        self.texts.extend(texts)
        return [list(self.fixed.get(text) or trigram_vector(text)) for text in texts]


class RecordingModel:
    """Answers each pair from ``truth`` (spelling to entity label), or
    ``answer`` for every pair, and records the pairs."""

    def __init__(
        self, truth: Mapping[str, object] | None = None, answer: str | None = None
    ) -> None:
        self.truth = dict(truth or {})
        self.answer = answer
        self.calls: list[tuple[str, list[Candidate]]] = []

    @property
    def candidates(self) -> list[Candidate]:
        return [candidate for _, batch in self.calls for candidate in batch]

    def __call__(self, entity_type: str, candidates: Sequence[Candidate]) -> list[str]:
        self.calls.append((entity_type, list(candidates)))
        if self.answer is not None:
            return [self.answer] * len(candidates)
        return [
            "same" if self.truth.get(c.left) == self.truth.get(c.right) else "different"
            for c in candidates
        ]


def alias_row(
    raw: str,
    entity: str,
    name: str,
    *,
    database: str = "crm",
    schema: str = "public",
    table: str = "accounts",
    column: str = "name",
    kind: str = "Customer",
    pii: bool = False,
) -> AliasRow:
    """A resolved spelling in ``database.schema.table``, embedded with
    :func:`trigram_vector` unless it is personal data."""
    form = normalise(raw)
    return AliasRow(
        source=f"{database}.{schema}.{table}",
        source_version=0,
        column_name=column,
        raw_value=raw,
        database_name=database,
        schema_name=schema,
        table_name=table,
        entity_type=kind,
        canonical_id=entity,
        canonical_name=name,
        normalized_value=form,
        method="normalised",
        score=1.0,
        pii=pii,
        src="entity_resolution",
        decided_at=datetime(2026, 11, 30, tzinfo=UTC),
        decided_by="test",
        embedding=None if pii else tuple(trigram_vector(form)),
    )


def sample_aliases() -> MemoryAliasStore:
    """:data:`CUSTOMER`: IBM spelled two ways in two databases, Tailspin Toys
    and Apple Inc. :data:`CONTACT`: Jo Smith, spelled so in a column of
    personal data and as ``J. Smith`` in one that is not."""
    store = MemoryAliasStore()
    store.write(
        CUSTOMER,
        [
            alias_row("IBM", "ibm", "IBM"),
            alias_row(
                "International Business Machines Corp.",
                "ibm",
                "IBM",
                database="billing",
                table="customers",
                column="company",
            ),
            alias_row("Tailspin Toys", "tailspin", "Tailspin Toys"),
            alias_row("Apple Inc", "apple", "Apple Inc"),
        ],
    )
    store.write(
        CONTACT,
        [
            alias_row(
                "Jo Smith",
                "jo",
                "Jo Smith",
                table="contacts",
                column="full_name",
                kind="Contact",
                pii=True,
            ),
            alias_row(
                "J. Smith",
                "jo",
                "Jo Smith",
                table="orders",
                column="contact",
                kind="Contact",
            ),
        ],
    )
    return store


def linked(store: MemoryAliasStore) -> PersonalColumns:
    """Every column ``store`` has a row of, linked to its Term and tagged as
    the rows say."""
    rows = [row for kind in store.rows.values() for row in kind.values()]
    return PersonalColumns(
        linked=frozenset(row.location[:4] for row in rows),
        tagged=frozenset(row.location[:4] for row in rows if row.pii),
    )
