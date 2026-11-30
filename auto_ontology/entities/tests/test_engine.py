# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Entity resolution of one type, on labelled spellings.

Measured on the labelled sets below (pairs of spellings, a pair predicted the
same when both get one entity id):

============================  =========  ======  ==============
Set                           Precision  Recall  Pairs (TP/all)
============================  =========  ======  ==============
Companies, rules only         1.000      0.926   25 / 27
Companies, with a model       1.000      1.000   27 / 27
Products with codes           1.000      1.000   10 / 10
============================  =========  ======  ==============

"With a model" answers every uncertain pair from the labels; three pairs
reach it: ``Fabrikam`` / ``Fabricam`` (a typo, 0.875), which it joins, and
``Apple`` / ``Apple Hospitality`` (one name inside the other) and ``Fourth
Coffee`` / ``First Coffee`` (0.80), which it keeps apart. Without a model all
three stay apart, which costs the typo's two pairs of recall and no precision.
Products are the same with or without one.
"""

from __future__ import annotations

from collections import defaultdict
from datetime import UTC, datetime, timedelta
from itertools import combinations

import pytest

from auto_ontology.entities import decisions, engine
from auto_ontology.entities.aliases import (
    AliasRow,
    ColumnRef,
    EntityType,
    MemoryAliasStore,
)
from auto_ontology.entities.engine import Alias, Resolution, resolve_type
from auto_ontology.entities.pairs import thresholds_for
from auto_ontology.entities.tests.fakes import RecordingEmbedder, RecordingModel

COMPANIES = [
    [
        "IBM",
        "I.B.M.",
        "International Business Machines Corp.",
        "IBM Corporation",
        "Intl Business Machines",
    ],
    ["Tailspin Toys", "Tailspin Toys (Head Office)", "TAILSPIN TOYS INC"],
    ["Apple Inc", "Apple Inc.", "APPLE INC"],
    ["Apple Hospitality"],
    ["Contoso Ltd", "Contoso, Ltd.", "contoso limited"],
    ["Fabrikam, Inc.", "Fabrikam Inc", "Fabricam Inc"],
    ["Northwind Traders", "Northwind Trader"],
    ["Fourth Coffee"],
    ["First Coffee"],
    ["Wide World Importers", "Wide World Importers Ltd", "WIDE WORLD IMPORTERS"],
    ["Société Générale", "Societe Generale S.A."],
    ["Coho Winery"],
    ["Coho Vineyard"],
]
PRODUCTS = [
    ["Widget X100", "Widget X-100", "WIDGET X 100"],
    ["Widget X200", "widget x-200"],
    ["Widget X100 Pro"],
    ["Chai Tea 500g", "Chai Tea 500 g", "CHAI TEA 500G"],
    ["Chai Tea 1kg"],
    ["SKU-4411-B", "SKU 4411 B", "sku4411b"],
    ["SKU-4412-B"],
]

CRM = ColumnRef("crm", "public", "accounts", "name", "accounts", 1)
BILLING = ColumnRef("billing", "main", "customers", "company", "billing.main.customers")
NOW = datetime(2026, 11, 29, 12, 0, tzinfo=UTC)


def _truth(groups: list[list[str]]) -> dict[str, int]:
    return {raw: index for index, group in enumerate(groups) for raw in group}


def _resolve(aliases: list[Alias], **kwargs: object) -> Resolution:
    kwargs.setdefault("decided_at", NOW)
    kwargs.setdefault("decided_by", "test")
    return resolve_type("Customer", aliases, **kwargs)  # type: ignore[arg-type]


def _precision_recall(
    groups: list[list[str]], rows: list[AliasRow]
) -> tuple[float, float, int, int]:
    truth = _truth(groups)
    entity = {row.raw_value: row.canonical_id for row in rows}
    true_positive = false_positive = false_negative = 0
    for left, right in combinations(truth, 2):
        same = truth[left] == truth[right]
        predicted = entity[left] == entity[right]
        true_positive += same and predicted
        false_positive += predicted and not same
        false_negative += same and not predicted
    precision = true_positive / ((true_positive + false_positive) or 1)
    recall = true_positive / (true_positive + false_negative)
    return precision, recall, true_positive, true_positive + false_negative


def _entities(rows: list[AliasRow]) -> list[set[str]]:
    grouped: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        grouped[row.canonical_id].add(row.raw_value)
    return sorted(grouped.values(), key=sorted)


def _aliases(groups: list[list[str]], ref: ColumnRef = CRM) -> list[Alias]:
    return [Alias(ref, raw) for group in groups for raw in group]


def test_companies_by_rules_alone_merge_nothing_wrongly() -> None:
    result = _resolve(_aliases(COMPANIES))

    precision, recall, found, wanted = _precision_recall(COMPANIES, result.rows)
    assert (precision, found, wanted) == (1.0, 23, 27)
    assert recall == pytest.approx(0.852, abs=0.001)
    entities = _entities(result.rows)
    assert {
        "IBM",
        "I.B.M.",
        "International Business Machines Corp.",
        "IBM Corporation",
        "Intl Business Machines",
    } in entities
    assert {"Tailspin Toys", "TAILSPIN TOYS INC"} in entities
    assert {"Tailspin Toys (Head Office)"} in entities
    assert {"Apple Hospitality"} in entities
    assert {"Fourth Coffee"} in entities and {"First Coffee"} in entities
    assert result.report.pairs_to_model == 0


def test_companies_with_a_model_for_the_uncertain_band() -> None:
    model = RecordingModel(_truth(COMPANIES))

    result = _resolve(_aliases(COMPANIES), adjudicate=model)

    precision, recall, found, wanted = _precision_recall(COMPANIES, result.rows)
    assert (precision, recall, found, wanted) == (1.0, 1.0, 27, 27)
    asked = {frozenset((c.left, c.right)) for c in model.candidates}
    assert asked == {
        frozenset(("Fabrikam Inc", "Fabricam Inc")),
        frozenset(("APPLE INC", "Apple Hospitality")),
        frozenset(("Fourth Coffee", "First Coffee")),
        frozenset(("Tailspin Toys", "Tailspin Toys (Head Office)")),
    }
    assert result.report.pairs_to_model == 4
    assert result.report.merges["model"] == 2


def test_stores_named_by_their_branch_in_brackets_stay_apart() -> None:
    stores = ColumnRef("sales", "main", "customers", "name", "customers", 1)
    aliases = [
        Alias(stores, "Tailspin Toys (Seattle 1)"),
        Alias(stores, "Tailspin Toys (Austin 6)"),
        Alias(stores, "Tailspin Toys (Austin 11)"),
        Alias(CRM, "TAILSPIN TOYS (SEATTLE 1)"),
        Alias(CRM, "Tailspin Toys Inc. (Austin 11)"),
        Alias(CRM, "Tailspin Toys - Austin 6"),
        Alias(CRM, "Tailspin Toys (Seattle 2)"),
    ]

    result = _resolve(aliases, adjudicate=RecordingModel(answer="same"))

    assert _entities(result.rows) == [
        {"TAILSPIN TOYS (SEATTLE 1)", "Tailspin Toys (Seattle 1)"},
        {"Tailspin Toys (Austin 11)", "Tailspin Toys Inc. (Austin 11)"},
        {"Tailspin Toys (Austin 6)", "Tailspin Toys - Austin 6"},
        {"Tailspin Toys (Seattle 2)"},
    ]
    assert result.report.pairs_to_model == 0


def test_products_whose_codes_differ_stay_apart() -> None:
    result = _resolve(_aliases(PRODUCTS), adjudicate=RecordingModel(_truth(PRODUCTS)))

    assert _precision_recall(PRODUCTS, result.rows) == (1.0, 1.0, 10, 10)
    entities = _entities(result.rows)
    assert {"Widget X200", "widget x-200"} in entities
    assert {"Widget X100 Pro"} in entities
    assert {"SKU-4412-B"} in entities


def test_unsure_keeps_a_pair_apart() -> None:
    model = RecordingModel(answer="unsure")

    result = _resolve(_aliases([["Fabrikam Inc", "Fabricam Inc"]]), adjudicate=model)

    assert len(model.candidates) == 1
    assert len(_entities(result.rows)) == 2
    assert result.report.pairs_kept_apart == 1


def test_the_model_sees_both_values_with_their_rows() -> None:
    model = RecordingModel(answer="same")
    seen: list[list[str]] = []

    def context(aliases):
        seen.append([alias.raw for alias in aliases])
        return {alias.key: {"country": "US"} for alias in aliases}

    result = _resolve(
        _aliases([["Fabrikam Inc", "Fabricam Inc"]]), adjudicate=model, context=context
    )

    (candidate,) = model.candidates
    assert {candidate.left, candidate.right} == {"Fabrikam Inc", "Fabricam Inc"}
    assert candidate.left_context == candidate.right_context == {"country": "US"}
    assert sorted(seen[0]) == ["Fabricam Inc", "Fabrikam Inc"]
    by_raw = {row.raw_value: row for row in result.rows}
    assert by_raw["Fabricam Inc"].canonical_name == "Fabricam Inc"
    assert (by_raw["Fabricam Inc"].method, by_raw["Fabricam Inc"].src) == (
        "normalised",
        "entity_resolution",
    )
    assert (by_raw["Fabrikam Inc"].method, by_raw["Fabrikam Inc"].src) == (
        "model",
        "model",
    )


def test_the_embedding_decides_within_the_band_before_the_model() -> None:
    model = RecordingModel(answer="different")
    vector = [1.0, 0.0, 0.0]
    embedder = RecordingEmbedder({"fabrikam": vector, "fabricam": vector})

    result = _resolve(
        _aliases([["Fabrikam Inc", "Fabricam Inc"]]), embed=embedder, adjudicate=model
    )

    assert model.candidates == []
    by_raw = {row.raw_value: row for row in result.rows}
    assert (by_raw["Fabrikam Inc"].method, by_raw["Fabrikam Inc"].src) == (
        "embedding",
        "entity_resolution",
    )
    assert by_raw["Fabrikam Inc"].score == pytest.approx(1.0)
    assert all(row.embedding == tuple(vector) for row in result.rows)


def test_an_embedding_model_without_a_measured_threshold_leaves_the_pair_to_the_model() -> (
    None
):
    model = RecordingModel(answer="different")
    vector = [1.0, 0.0, 0.0]
    embedder = RecordingEmbedder({"fabrikam": vector, "fabricam": vector})

    result = _resolve(
        _aliases([["Fabrikam Inc", "Fabricam Inc"]]),
        embed=embedder,
        adjudicate=model,
        thresholds=thresholds_for("intfloat/multilingual-e5-base"),
    )

    (candidate,) = model.candidates
    assert {candidate.left, candidate.right} == {"Fabrikam Inc", "Fabricam Inc"}
    assert len(_entities(result.rows)) == 2


@pytest.mark.parametrize(
    ("embedding_model", "embedding_same"),
    [
        ("text-embedding-3-small", 0.95),
        ("openai/text-embedding-3-small", 0.95),
        ("intfloat/multilingual-e5-base", None),
        ("nvidia/Nemotron-3.5-Embed-1B-BF16", None),
        (None, None),
    ],
)
def test_only_a_measured_embedding_model_merges_on_its_cosine(
    embedding_model: str | None, embedding_same: float | None
) -> None:
    assert thresholds_for(embedding_model).embedding_same == embedding_same


def test_two_sources_resolve_into_the_same_entities() -> None:
    aliases = [Alias(CRM, "IBM", 40), Alias(CRM, "Tailspin Toys", 3)]
    aliases += [
        Alias(BILLING, "International Business Machines Corp.", 2),
        Alias(BILLING, "I.B.M.", 1),
        Alias(BILLING, "TAILSPIN TOYS INC", 5),
    ]

    result = _resolve(aliases)

    by_raw = {row.raw_value: row for row in result.rows}
    assert by_raw["IBM"].canonical_id == by_raw["I.B.M."].canonical_id
    assert (
        by_raw["IBM"].canonical_id
        == by_raw["International Business Machines Corp."].canonical_id
    )
    assert (
        by_raw["Tailspin Toys"].canonical_id == by_raw["TAILSPIN TOYS INC"].canonical_id
    )
    assert by_raw["IBM"].canonical_name == "IBM"
    assert by_raw["Tailspin Toys"].canonical_name == "TAILSPIN TOYS INC"
    assert {row.source for row in result.rows} == {"accounts", "billing.main.customers"}
    assert result.report.clusters == 2


def test_personal_data_never_reaches_the_model_or_the_embedder() -> None:
    model = RecordingModel(answer="same")
    embedder = RecordingEmbedder()
    personal = ColumnRef("crm", "public", "contacts", "full_name", "contacts", 1)
    aliases = [
        Alias(personal, "Jonathan Smithers", personal=True),
        Alias(personal, "Jonathon Smithers", personal=True),
        Alias(personal, "J. Smithers", personal=True),
        Alias(CRM, "Fabrikam Inc"),
        Alias(CRM, "Fabricam Inc"),
    ]

    result = _resolve(aliases, embed=embedder, adjudicate=model)

    sent = " ".join(embedder.texts) + " ".join(
        f"{c.left} {c.right} {c.left_context} {c.right_context}"
        for c in model.candidates
    )
    assert "smither" not in sent.casefold()
    assert model.candidates, "the public pair still reaches the model"
    rows = {row.raw_value: row for row in result.rows}
    for raw in ("Jonathan Smithers", "Jonathon Smithers", "J. Smithers"):
        assert rows[raw].pii and rows[raw].embedding is None
    assert not rows["Fabrikam Inc"].pii and rows["Fabrikam Inc"].embedding


def test_a_public_spelling_of_a_personal_form_is_not_embedded_either() -> None:
    embedder = RecordingEmbedder()
    personal = ColumnRef("crm", "public", "contacts", "full_name", "contacts", 1)

    result = _resolve(
        [Alias(personal, "Ada Lovelace", personal=True), Alias(CRM, "ADA LOVELACE")],
        embed=embedder,
    )

    assert not embedder.texts
    assert all(row.pii for row in result.rows)


def test_an_acronym_of_two_different_names_joins_neither() -> None:
    result = _resolve(
        _aliases([["ABH"], ["Acme Bank Holdings"], ["Alpha Beta Holdings"]])
    )

    assert len(_entities(result.rows)) == 3


def test_an_acronym_not_in_capitals_is_for_the_model() -> None:
    model = RecordingModel(answer="same")

    result = _resolve(
        _aliases([["ibm", "International Business Machines"]]), adjudicate=model
    )

    assert len(model.candidates) == 1
    assert len(_entities(result.rows)) == 1


def test_a_second_run_keeps_the_ids_and_rewrites_nothing() -> None:
    first = _resolve(_aliases(COMPANIES))
    second = _resolve(
        _aliases(COMPANIES),
        previous=first.rows,
        decided_at=NOW + timedelta(days=1),
    )

    assert second.changed == []
    assert {row.key: row.canonical_id for row in second.rows} == {
        row.key: row.canonical_id for row in first.rows
    }


def test_a_new_spelling_joins_the_entity_it_matches() -> None:
    first = _resolve(_aliases(COMPANIES))
    ibm = next(row.canonical_id for row in first.rows if row.raw_value == "IBM")

    second = _resolve(
        _aliases(COMPANIES) + [Alias(BILLING, "IBM Corp")], previous=first.rows
    )

    (added,) = second.changed
    assert (added.raw_value, added.canonical_id, added.method) == (
        "IBM Corp",
        ibm,
        "normalised",
    )


def test_a_persons_merge_and_split_survive_a_rerun() -> None:
    store = MemoryAliasStore()
    customer = EntityType("term-1", "Customer")
    first = _resolve(_aliases(COMPANIES))
    store.write(customer, first.rows)
    by_raw = {row.raw_value: row for row in first.rows}
    apple = by_raw["Apple Inc"].canonical_id
    ibm = by_raw["IBM"].canonical_id

    decisions.merge(
        store,
        customer,
        apple,
        [by_raw["Apple Hospitality"].canonical_id],
        by="ada",
        at=NOW,
    )
    split = decisions.split(
        store, customer, ibm, by_raw["I.B.M."].key, by="ada", at=NOW
    )

    aliases = _aliases(COMPANIES) + [Alias(BILLING, "APPLE HOSPITALITY")]
    second = _resolve(
        aliases, previous=store.read(customer), decided_at=NOW + timedelta(days=1)
    )
    store.write(customer, second.changed)

    rows = {row.raw_value: row for row in store.read(customer)}
    assert rows["Apple Hospitality"].canonical_id == apple
    assert rows["Apple Hospitality"].method == "person"
    assert rows["Apple Hospitality"].decided_by == "ada"
    assert rows["I.B.M."].canonical_id == split.canonical_id != ibm
    assert rows["IBM"].canonical_id == ibm
    assert rows["International Business Machines Corp."].canonical_id == ibm
    assert not any(row.method == "person" for row in second.changed)
    # A new spelling of a merged name joins the merged entity.
    assert rows["APPLE HOSPITALITY"].canonical_id == apple
    assert rows["APPLE HOSPITALITY"].method == "normalised"
    assert rows["APPLE HOSPITALITY"].canonical_name == "APPLE INC"


def test_a_persons_decision_takes_the_personal_data_tag_of_its_column() -> None:
    contacts = ColumnRef("crm", "public", "contacts", "full_name", "contacts", 1)
    first = _resolve([Alias(contacts, "Ada Lovelace"), Alias(CRM, "ADA LOVELACE")])
    store = MemoryAliasStore()
    customer = EntityType("term-1", "Customer")
    store.write(customer, first.rows)
    row = next(row for row in first.rows if row.raw_value == "Ada Lovelace")
    split = decisions.split(
        store, customer, row.canonical_id, row.key, by="ada", at=NOW
    )
    embedder = RecordingEmbedder()

    second = _resolve(
        [Alias(contacts, "Ada Lovelace", personal=True), Alias(CRM, "ADA LOVELACE")],
        previous=store.read(customer),
        embed=embedder,
    )

    by_raw = {row.raw_value: row for row in second.changed}
    assert (by_raw["Ada Lovelace"].method, by_raw["Ada Lovelace"].pii) == (
        "person",
        True,
    )
    assert by_raw["Ada Lovelace"].canonical_id == split.canonical_id
    assert by_raw["Ada Lovelace"].embedding is None
    assert by_raw["ADA LOVELACE"].pii
    assert not embedder.texts


def test_a_persons_decision_follows_its_table_when_it_is_mounted() -> None:
    unmounted = ColumnRef("crm", "public", "accounts", "name", "crm.public.accounts")
    first = _resolve([Alias(unmounted, "IBM"), Alias(unmounted, "I.B.M.")])
    store = MemoryAliasStore()
    customer = EntityType("term-1", "Customer")
    store.write(customer, first.rows)
    row = next(row for row in first.rows if row.raw_value == "I.B.M.")
    split = decisions.split(
        store, customer, row.canonical_id, row.key, by="ada", at=NOW
    )

    second = _resolve(
        [Alias(CRM, "IBM"), Alias(CRM, "I.B.M.")], previous=store.read(customer)
    )

    moved = next(row for row in second.changed if row.raw_value == "I.B.M.")
    assert (moved.source, moved.method, moved.canonical_id) == (
        "accounts",
        "person",
        split.canonical_id,
    )


def test_a_block_too_big_is_not_compared(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(engine, "MAX_BLOCK", 2)

    result = _resolve(
        _aliases([["Northwind Traders"], ["Northwind Trader"], ["Northwind Tradings"]])
    )

    assert result.report.blocks_skipped >= 1


def test_the_report_counts_what_it_did() -> None:
    model = RecordingModel(_truth(COMPANIES))

    report = _resolve(_aliases(COMPANIES), adjudicate=model).report

    assert (report.values, report.clusters) == (29, 13)
    assert report.merges == {"normalised": 10, "rule": 4, "model": 2}
    line = report.line()
    assert (
        "29 values" in line
        and "13 entities" in line
        and "4 pairs sent to the model" in line
    )
