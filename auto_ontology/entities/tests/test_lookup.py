# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The entities a mention names, and a person's merge and split."""

from __future__ import annotations

import hashlib
from datetime import UTC, datetime

import pytest

from auto_ontology.entities import decisions
from auto_ontology.entities.aliases import (
    ColumnRef,
    EntityType,
    MemoryAliasStore,
    alias_feature_group,
    group_stem,
    is_alias_group_of,
    term_key,
    vector_feature_group,
    vectors_of,
)
from auto_ontology.entities.engine import Alias, resolve_type
from auto_ontology.entities.lookup import resolve
from auto_ontology.entities.tests.fakes import RecordingEmbedder, trigram_vector

CRM = ColumnRef("crm", "public", "accounts", "name", "accounts", 1)
BILLING = ColumnRef("billing", "main", "customers", "company", "billing.main.customers")
CUSTOMER = EntityType("term-1", "Customer")
NOW = datetime(2026, 11, 29, tzinfo=UTC)


@pytest.fixture
def store() -> MemoryAliasStore:
    aliases = [
        Alias(CRM, "IBM", 10),
        Alias(CRM, "Tailspin Toys"),
        Alias(BILLING, "International Business Machines Corp."),
        Alias(BILLING, "Apple Inc"),
        Alias(BILLING, "Apple Hospitality"),
    ]
    resolution = resolve_type(
        "Customer",
        aliases,
        embed=RecordingEmbedder(),
        decided_at=NOW,
        decided_by="test",
    )
    store = MemoryAliasStore()
    store.write(CUSTOMER, resolution.rows)
    return store


def test_a_spelling_resolves_to_its_entity_with_every_alias(store) -> None:
    (entity,) = resolve(store, CUSTOMER, "i.b.m.")

    assert (entity.canonical_name, entity.matched_by) == ("IBM", "normalised")
    assert [
        (a.raw_value, a.database_name, a.table_name, a.column_name)
        for a in entity.aliases
    ] == [
        ("International Business Machines Corp.", "billing", "customers", "company"),
        ("IBM", "crm", "accounts", "name"),
    ]


def test_a_mention_no_spelling_matches_resolves_by_embedding(store) -> None:
    found = resolve(
        store,
        CUSTOMER,
        "Tailspin Toy Company",
        embed=trigram_vector,
        min_similarity=0.7,
    )

    assert [entity.canonical_name for entity in found] == ["Tailspin Toys"]
    assert found[0].matched_by == "embedding"
    assert resolve(store, CUSTOMER, "Tailspin Toy Company") == []


def test_a_mention_is_embedded_in_its_normalised_form(store) -> None:
    seen: list[str] = []

    def embed(text: str) -> list[float]:
        seen.append(text)
        return trigram_vector(text)

    (entity,) = resolve(store, CUSTOMER, "The Tailspin Toy Company", embed=embed)

    assert seen == ["tailspin toy"], "the stored names were embedded normalised"
    assert entity.canonical_name == "Tailspin Toys"


def test_a_merge_naming_an_entity_with_no_spelling_writes_nothing(store) -> None:
    apple = resolve(store, CUSTOMER, "Apple Inc")[0].canonical_id
    before = sorted(row.key for row in store.read(CUSTOMER))

    with pytest.raises(LookupError):
        decisions.merge(store, CUSTOMER, apple, ["nobody"], by="ada", at=NOW)

    assert sorted(row.key for row in store.read(CUSTOMER)) == before
    assert all(row.method != "person" for row in store.read(CUSTOMER))


def test_a_mention_of_nothing_resolves_to_nothing(store) -> None:
    assert resolve(store, CUSTOMER, "Litware", embed=trigram_vector) == []
    assert resolve(store, CUSTOMER, "...") == []


def test_merge_joins_entities_and_split_moves_one_spelling(store) -> None:
    apple = resolve(store, CUSTOMER, "Apple Inc")[0].canonical_id
    hospitality = resolve(store, CUSTOMER, "Apple Hospitality")[0].canonical_id

    merged = decisions.merge(store, CUSTOMER, apple, [hospitality], by="ada", at=NOW)

    assert {row.raw_value for row in merged} == {"Apple Inc", "Apple Hospitality"}
    assert {(row.method, row.src, row.decided_by) for row in merged} == {
        ("person", "person", "ada")
    }
    (entity,) = resolve(store, CUSTOMER, "Apple Hospitality")
    assert entity.canonical_id == apple
    assert len(entity.aliases) == 2

    ibm = resolve(store, CUSTOMER, "IBM")[0]
    long = next(a for a in ibm.aliases if a.raw_value.startswith("International"))
    key = (long.source, long.source_version, long.column_name, long.raw_value)
    moved = decisions.split(store, CUSTOMER, ibm.canonical_id, key, by="ada", at=NOW)

    assert moved.canonical_id != ibm.canonical_id
    assert moved.canonical_name == "International Business Machines Corp."
    assert len(resolve(store, CUSTOMER, "IBM")[0].aliases) == 1


def test_split_into_another_entity_and_errors(store) -> None:
    ibm = resolve(store, CUSTOMER, "IBM")[0]
    apple = resolve(store, CUSTOMER, "Apple Inc")[0]
    alias = ibm.aliases[0]
    key = (alias.source, alias.source_version, alias.column_name, alias.raw_value)

    moved = decisions.split(
        store, CUSTOMER, ibm.canonical_id, key, by="ada", into=apple.canonical_id
    )

    assert (moved.canonical_id, moved.canonical_name) == (
        apple.canonical_id,
        "Apple Inc",
    )
    with pytest.raises(LookupError):
        decisions.split(store, CUSTOMER, "nobody", key, by="ada")
    with pytest.raises(LookupError):
        decisions.merge(store, CUSTOMER, "nobody", [apple.canonical_id], by="ada")


def test_alias_feature_group_names() -> None:
    key = term_key("term-1")
    assert len(key) == 8
    assert alias_feature_group(CUSTOMER) == f"customer_{key}_entity_alias"
    assert vector_feature_group(CUSTOMER, "sales") == (
        f"sales_customer_{key}_entity_vectors"
    )
    assert alias_feature_group(EntityType("term-1", "3D Model")) == (
        f"t_3d_model_{key}_entity_alias"
    )
    long = EntityType("term-1", "Customer " * 20)
    for prefix in ("", "sales_ontology"):
        aliases = alias_feature_group(long, prefix)
        vectors = vector_feature_group(long, prefix)
        assert len(vectors) == 63 and vectors.endswith(f"_{key}_entity_vectors")
        assert aliases.removesuffix("_entity_alias") == vectors.removesuffix(
            "_entity_vectors"
        )
        assert aliases.startswith(prefix)


def test_a_stem_too_long_for_a_name_is_cut_with_a_hash_of_the_whole() -> None:
    key = term_key("term-1")
    whole = "s" * 39
    assert alias_feature_group(CUSTOMER, whole) == f"{whole}_{key}_entity_alias"
    # Stems of slugs the factory accepts, longer than the term key leaves
    # room for, the first two alike up to the cut.
    region = "sales_ontology_of_the_northern_region"
    names = set()
    for stem in (f"{region}_west", f"{region}_east", "x" * 50):
        aliases = alias_feature_group(CUSTOMER, stem)
        vectors = vector_feature_group(CUSTOMER, stem)
        assert len(vectors) <= 63 and len(aliases) <= 63
        cut = group_stem(stem)
        assert (
            len(cut) <= 30 and cut[-8:] == hashlib.sha256(stem.encode()).hexdigest()[:8]
        )
        assert aliases == f"{cut}_customer_{key}_entity_alias"
        assert is_alias_group_of(aliases, CUSTOMER, stem)
        names.add(aliases)
    assert len(names) == 3


def test_terms_whose_names_normalise_alike_get_groups_of_their_own() -> None:
    spaced = EntityType("term-a", "Cost Center")
    hyphenated = EntityType("term-b", "Cost-Center")

    assert alias_feature_group(spaced, "sales") != alias_feature_group(
        hyphenated, "sales"
    )
    assert vector_feature_group(spaced, "sales") != vector_feature_group(
        hyphenated, "sales"
    )
    assert is_alias_group_of(alias_feature_group(spaced, "sales"), spaced, "sales")
    assert not is_alias_group_of(
        alias_feature_group(spaced, "sales"), hyphenated, "sales"
    )


def test_two_systems_whose_stem_and_term_join_alike_keep_apart() -> None:
    eu_customer = EntityType("term-a", "eu customer")
    customer = EntityType("term-b", "customer")

    sales = alias_feature_group(eu_customer, "sales")
    sales_eu = alias_feature_group(customer, "sales_eu")

    assert sales != sales_eu
    assert sales.startswith("sales_eu_customer_")
    assert not is_alias_group_of(sales, customer, "sales_eu")
    assert not is_alias_group_of(sales_eu, eu_customer, "sales")


def test_a_renamed_term_still_owns_the_group_named_after_its_old_name() -> None:
    before = EntityType("term-1", "Client")
    after = EntityType("term-1", "Customer")

    old_name = alias_feature_group(before, "sales")

    assert old_name != alias_feature_group(after, "sales")
    assert is_alias_group_of(old_name, after, "sales")
    assert vectors_of(old_name) == vector_feature_group(before, "sales")
