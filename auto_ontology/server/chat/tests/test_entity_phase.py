# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The chat's first phase against an alias store in memory: the value anchors
the agent gets and the record the answer's sources get."""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

import pytest

from auto_ontology.entities.aliases import AliasLookup
from auto_ontology.entities.personal import PersonalColumns
from auto_ontology.entities.tests.fakes import (
    RecordingEmbedder,
    linked,
    sample_aliases,
)
from auto_ontology.server.chat.entity_phase import MAX_SPELLINGS, EntityPhase
from auto_ontology.server.models import SourceEntityResolution
from auto_ontology.store.context import GraphNotBoundError

LINKS = [
    {"term_id": "term-1", "term_name": "Customer", "column_id": "c-1"},
    {"term_id": "term-1", "term_name": "Customer", "column_id": "c-2"},
    {"term_id": "term-2", "term_name": "Contact", "column_id": "c-3"},
]


def _phase(
    links: Sequence[dict[str, Any]] = LINKS,
    store: AliasLookup | None = None,
    embed: Any = None,
) -> tuple[EntityPhase, list[int]]:
    opened: list[int] = []
    aliases = store or sample_aliases()

    def open_store() -> AliasLookup:
        opened.append(1)
        return aliases

    return EntityPhase(
        open_store=open_store,
        certified=lambda: links,
        embed=embed,
        personal=lambda term_ids: linked(aliases),
    ), opened


def test_a_name_in_the_question_becomes_every_spelling_of_its_entity() -> None:
    phase, _ = _phase()

    outcome = phase.run(
        "How many orders did I.B.M. place?", read_personal=False, database=None
    )

    assert outcome.anchors == [
        {
            "phrase": "I.B.M.",
            "kind": "entity",
            "tbl": "public.customers",
            "col": "company",
            "stored_value": "International Business Machines Corp.",
            "entity": 'Customer "IBM"',
        },
        {
            "phrase": "I.B.M.",
            "kind": "entity",
            "tbl": "public.accounts",
            "col": "name",
            "stored_value": "IBM",
            "entity": 'Customer "IBM"',
        },
    ]
    (record,) = [SourceEntityResolution.model_validate(r) for r in outcome.resolutions]
    assert (record.mention, record.term, record.entity_id, record.canonical_name) == (
        "I.B.M.",
        "Customer",
        "ibm",
        "IBM",
    )
    assert (record.method, record.score, record.omitted) == ("normalised", 1.0, 0)
    assert [(s.database, s.table, s.column, s.values) for s in record.spellings] == [
        ("billing", "customers", "company", ["International Business Machines Corp."]),
        ("crm", "accounts", "name", ["IBM"]),
    ]
    assert outcome.skipped is None


def test_only_the_spellings_of_the_database_asked_are_given() -> None:
    phase, _ = _phase()

    outcome = phase.run("Orders of IBM", read_personal=False, database="CRM")

    assert [anchor["stored_value"] for anchor in outcome.anchors] == ["IBM"]
    (record,) = outcome.resolutions
    assert [spelling["database"] for spelling in record["spellings"]] == ["crm"]


def test_a_name_found_by_embedding_says_so() -> None:
    phase, _ = _phase(embed=RecordingEmbedder())

    outcome = phase.run(
        "Revenue of Tailspin Toy this year", read_personal=False, database=None
    )

    (record,) = outcome.resolutions
    assert (record["mention"], record["canonical_name"], record["method"]) == (
        "Tailspin Toy",
        "Tailspin Toys",
        "embedding",
    )
    assert 0.85 <= record["score"] < 1
    assert outcome.anchors[0]["stored_value"] == "Tailspin Toys"


def test_a_question_naming_nothing_gets_no_anchors_and_no_record() -> None:
    phase, _ = _phase(embed=RecordingEmbedder())

    outcome = phase.run(
        "How many customers are there?", read_personal=False, database=None
    )

    assert outcome.record() == {
        "entity_resolutions": [],
        "entity_resolution_skipped": None,
    }
    assert outcome.anchors == []


def test_personal_data_never_reaches_a_member_who_may_not_read_it() -> None:
    phase, _ = _phase(embed=RecordingEmbedder())

    hidden = phase.run("Orders of Jo Smith", read_personal=False, database=None)
    assert hidden.anchors == [] and hidden.resolutions == []

    outcome = phase.run("Orders of J. Smith", read_personal=False, database=None)
    assert [anchor["stored_value"] for anchor in outcome.anchors] == ["J. Smith"]
    assert outcome.anchors[0]["entity"] == "Contact entity"
    (record,) = outcome.resolutions
    assert record["canonical_name"] is None
    text = json.dumps([outcome.anchors, outcome.record()])
    assert "Jo Smith" not in text and "full_name" not in text


def test_a_member_who_may_read_personal_data_gets_it() -> None:
    phase, _ = _phase()

    outcome = phase.run("Orders of Jo Smith", read_personal=True, database=None)

    assert {anchor["stored_value"] for anchor in outcome.anchors} == {
        "Jo Smith",
        "J. Smith",
    }
    assert outcome.resolutions[0]["canonical_name"] == "Jo Smith"


def test_no_certified_column_opens_nothing() -> None:
    phase, opened = _phase(links=[])

    assert phase.run("Orders of IBM", read_personal=False, database=None).record() == {
        "entity_resolutions": [],
        "entity_resolution_skipped": None,
    }
    assert opened == []


def test_a_failure_answers_without_anchors_and_says_why() -> None:
    def down() -> list[dict[str, Any]]:
        raise ConnectionError("RonDB unreachable")

    phase = EntityPhase(open_store=sample_aliases, certified=down)
    outcome = phase.run("Orders of IBM", read_personal=False, database=None)
    assert outcome.anchors == []
    assert outcome.skipped == (
        "the certified entity columns could not be read: "
        "ConnectionError: RonDB unreachable"
    )

    attempts: list[int] = []

    def unopenable() -> AliasLookup:
        attempts.append(1)
        raise RuntimeError("no Hopsworks login")

    phase = EntityPhase(open_store=unopenable, certified=lambda: LINKS)
    for _ in range(2):
        outcome = phase.run("Orders of IBM", read_personal=False, database=None)
        assert outcome.anchors == []
        assert outcome.skipped == (
            "the entity aliases could not be read: RuntimeError: no Hopsworks login"
        )
    assert len(attempts) == 2, "a store that failed to open is opened again"


def test_a_missing_graph_fails_the_question_instead_of_skipping_the_phase() -> None:
    def unbound() -> list[dict[str, Any]]:
        raise GraphNotBoundError("no graph is bound here")

    phase = EntityPhase(open_store=sample_aliases, certified=unbound)

    with pytest.raises(GraphNotBoundError):
        phase.run("Orders of IBM", read_personal=False, database=None)


def test_an_embedder_that_fails_keeps_the_names_found_by_spelling() -> None:
    def down(_texts: Sequence[str]) -> list[list[float]]:
        raise TimeoutError("embedder timed out")

    phase, _ = _phase(embed=down)

    outcome = phase.run(
        "Orders of IBM and Tailspin Toy", read_personal=False, database=None
    )

    assert {anchor["stored_value"] for anchor in outcome.anchors} == {
        "IBM",
        "International Business Machines Corp.",
    }
    assert outcome.skipped == (
        "names were not looked up by embedding: TimeoutError: embedder timed out"
    )


def test_an_entity_with_many_spellings_gives_at_most_the_limit() -> None:
    from auto_ontology.entities.tests.fakes import CUSTOMER, alias_row

    store = sample_aliases()
    store.write(
        CUSTOMER,
        [alias_row(f"IBM {n}", "ibm", "IBM") for n in range(MAX_SPELLINGS + 5)],
    )
    phase, _ = _phase(store=store)

    outcome = phase.run("Orders of IBM", read_personal=False, database=None)

    assert len(outcome.anchors) == MAX_SPELLINGS
    assert outcome.resolutions[0]["omitted"] == 7


def test_a_column_tagged_since_its_rows_were_resolved_is_withheld() -> None:
    accounts_name = ("crm", "public", "accounts", "name")
    asked: list[list[str]] = []
    store = sample_aliases()

    def tagged_now(term_ids: Sequence[str]) -> PersonalColumns:
        asked.append(list(term_ids))
        return PersonalColumns(
            linked=linked(store).linked, tagged=frozenset({accounts_name})
        )

    phase = EntityPhase(
        open_store=lambda: store, certified=lambda: LINKS, personal=tagged_now
    )

    outcome = phase.run("Orders of IBM", read_personal=False, database=None)

    # The row still says it is not personal data; its column's tag decides.
    assert "IBM" not in {anchor["stored_value"] for anchor in outcome.anchors}
    assert '"IBM"' not in json.dumps([outcome.anchors, outcome.record()])
    # The Terms of the certified columns, read with them.
    assert asked == [["term-2", "term-1"]]


def test_a_row_whose_column_the_generation_read_does_not_link_is_withheld() -> None:
    store = sample_aliases()
    accounts_name = ("crm", "public", "accounts", "name")

    def older(term_ids: Sequence[str]) -> PersonalColumns:
        # The worker's generation predates the link of the column.
        return PersonalColumns(linked=linked(store).linked - {accounts_name})

    phase = EntityPhase(
        open_store=lambda: store, certified=lambda: LINKS, personal=older
    )

    outcome = phase.run(
        "How many orders did I.B.M. place?", read_personal=False, database=None
    )

    assert outcome.anchors == [] and outcome.resolutions == []
    assert '"IBM"' not in json.dumps([outcome.anchors, outcome.record()])


def test_a_feature_store_that_fails_is_a_skipped_lookup_not_no_entity() -> None:
    from auto_ontology.hopsworks.entity_aliases import HopsworksAliasStore
    from auto_ontology.hopsworks.tests.alias_fakes import (
        ClientError,
        Feature,
        FeatureStore,
        Marks,
    )

    fs = FeatureStore()
    fs.failure = fs.listing_failure = ClientError(503)
    store = HopsworksAliasStore(
        fs,
        system="sales",
        prefix="sales",
        dimension=64,
        feature=Feature,
        embedding_index=lambda name, dimension: (name, dimension),
        marks=Marks(),
    )
    phase = EntityPhase(open_store=lambda: store, certified=lambda: LINKS)

    outcome = phase.run("Orders of IBM", read_personal=False, database=None)

    assert outcome.anchors == []
    assert outcome.skipped is not None
    assert outcome.skipped.startswith(
        "the entity aliases could not be read: AliasesUnavailable:"
    )
