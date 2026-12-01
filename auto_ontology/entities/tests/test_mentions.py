# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The entities a question mentions, against an alias store in memory."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import pytest

from auto_ontology.entities.aliases import (
    AliasRow,
    EntityType,
    MemoryAliasStore,
    readable,
)
from auto_ontology.entities.mentions import find_mentions, name_spans, spans
from auto_ontology.entities.tests.fakes import (
    CONTACT,
    CUSTOMER,
    RecordingEmbedder,
    alias_row,
    sample_aliases,
)


@pytest.fixture
def store() -> MemoryAliasStore:
    return sample_aliases()


class Counting(MemoryAliasStore):
    def __init__(self, inner: MemoryAliasStore) -> None:
        super().__init__()
        self.rows = inner.rows
        self.calls: list[str] = []

    def by_normalised_in(self, entity_type: EntityType, values: Any) -> list[AliasRow]:
        self.calls.append("by_normalised_in")
        return super().by_normalised_in(entity_type, values)

    def by_normalised(self, entity_type: EntityType, value: str) -> list[AliasRow]:
        self.calls.append("by_normalised")
        return [row for row in self.read(entity_type) if row.normalized_value == value]

    def nearest(
        self, entity_type: EntityType, vector: Sequence[float], k: int
    ) -> list[tuple[AliasRow, float]]:
        self.calls.append("nearest")
        return super().nearest(entity_type, vector, k)


def test_spans_stop_at_commas_and_quotes_and_drop_question_words() -> None:
    texts = [span.text for span in spans('Orders of "Tailspin Toys", IBM\'s too?')]

    assert "Tailspin Toys" in texts
    assert "IBM" in texts
    assert not any("Toys IBM" in text or "of Tailspin" in text for text in texts)
    assert "of" not in texts and "Orders of" in texts


def test_name_spans_are_quoted_or_capitalised_runs() -> None:
    found = name_spans(
        "How much did I.B.M. and Bank of America spend at 'acme stores' in 2024?"
    )

    assert [span.text for span in found] == ["I.B.M.", "Bank of America", "acme stores"]


def test_a_spelling_in_the_question_resolves_by_its_normalised_form(store) -> None:
    embedder = RecordingEmbedder()
    counting = Counting(store)

    found = find_mentions(
        "How many orders did I.B.M. place in 2024?",
        [CUSTOMER, CONTACT],
        counting,
        embed=embedder,
    )

    (mention,) = found.mentions
    assert (mention.text, mention.entity_type) == ("I.B.M.", CUSTOMER)
    (entity,) = mention.entities
    assert (entity.canonical_id, entity.matched_by) == ("ibm", "normalised")
    assert {alias.raw_value for alias in entity.aliases} == {
        "IBM",
        "International Business Machines Corp.",
    }
    # One read per type finds the spans, one more resolves the mention;
    # nothing was left to embed.
    assert counting.calls == ["by_normalised_in", "by_normalised_in", "by_normalised"]
    assert embedder.texts == []


def test_the_longest_spelling_in_the_question_is_the_mention(store) -> None:
    found = find_mentions(
        "revenue of international business machines corp last year",
        [CUSTOMER],
        store,
    )

    assert [mention.text for mention in found.mentions] == [
        "international business machines corp"
    ]


def test_a_store_named_with_its_branch_in_brackets_is_one_mention() -> None:
    stores = MemoryAliasStore()
    stores.write(
        CUSTOMER,
        [
            alias_row(
                "Tailspin Toys (Seattle 1)", "seattle-1", "Tailspin Toys (Seattle 1)"
            ),
            alias_row(
                "TAILSPIN TOYS (SEATTLE 1)", "seattle-1", "Tailspin Toys (Seattle 1)"
            ),
            alias_row(
                "Tailspin Toys (Austin 6)", "austin-6", "Tailspin Toys (Austin 6)"
            ),
        ],
    )

    found = find_mentions(
        "How many orders did TAILSPIN TOYS (SEATTLE 1) place in 2025?",
        [CUSTOMER],
        stores,
        embed=RecordingEmbedder(),
    )

    (mention,) = found.mentions
    assert mention.text == "TAILSPIN TOYS (SEATTLE 1)"
    (entity,) = mention.entities
    assert (entity.canonical_id, entity.matched_by) == ("seattle-1", "normalised")
    assert [span.text for span in name_spans("Orders of IBM (in 2025)?")] == ["IBM"]


def test_a_name_no_spelling_matches_resolves_by_embedding(store) -> None:
    embedder = RecordingEmbedder()

    found = find_mentions(
        "Revenue of Tailspin Toy this year", [CUSTOMER], store, embed=embedder
    )

    (mention,) = found.mentions
    assert mention.text == "Tailspin Toy"
    (entity,) = mention.entities
    assert (entity.canonical_name, entity.matched_by) == ("Tailspin Toys", "embedding")
    assert entity.score >= 0.85
    # Normalised, as the stored names were embedded; the capital of the
    # question's first word does not make it a name.
    assert embedder.texts == ["tailspin toy"]


def test_a_question_naming_no_entity_finds_none(store) -> None:
    found = find_mentions(
        "Which customers in Litware bought the most?",
        [CUSTOMER, CONTACT],
        store,
        embed=RecordingEmbedder(),
    )

    assert found.mentions == []
    assert found.embedding_skipped is None


def test_an_embedder_that_fails_skips_only_the_embedding_lookup(store) -> None:
    def down(_texts: Sequence[str]) -> list[list[float]]:
        raise ConnectionError("embedder unreachable")

    found = find_mentions(
        "Orders of IBM and Tailspin Toy", [CUSTOMER], store, embed=down
    )

    assert [mention.text for mention in found.mentions] == ["IBM"]
    assert found.embedding_skipped == "ConnectionError: embedder unreachable"


def test_personal_data_is_not_looked_at_for_a_member_who_may_not_read_it(
    store,
) -> None:
    public = readable(store, personal=False)

    assert (
        find_mentions(
            "Orders of Jo Smith", [CONTACT], public, embed=RecordingEmbedder()
        ).mentions
        == []
    )

    (mention,) = find_mentions("Orders of J. Smith", [CONTACT], public).mentions
    (entity,) = mention.entities
    assert [alias.raw_value for alias in entity.aliases] == ["J. Smith"]
    assert entity.canonical_name == "", "the name may be the personal spelling"
    assert "Jo Smith" not in repr(mention)


def test_a_member_who_may_read_personal_data_finds_it(store) -> None:
    (mention,) = find_mentions(
        "Orders of Jo Smith", [CONTACT], readable(store, personal=True)
    ).mentions

    (entity,) = mention.entities
    assert entity.canonical_name == "Jo Smith"
    assert {alias.raw_value for alias in entity.aliases} == {"Jo Smith", "J. Smith"}
