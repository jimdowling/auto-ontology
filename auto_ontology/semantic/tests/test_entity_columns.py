# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compilation's proposal of the columns that name entities, with a fake
model, against the store the session migrated."""

from __future__ import annotations

import os
from collections.abc import Iterator

import pytest

from auto_ontology.semantic.entity_columns import (
    EntityColumnChoice,
    EntityColumnChoices,
    Proposer,
    propose_entity_columns,
    remember_answered,
)


@pytest.fixture(scope="module", autouse=True)
def require_schema() -> None:
    if not os.environ.get("MYSQL_USER"):
        pytest.skip("MYSQL_* not set")


@pytest.fixture
def catalog() -> Iterator[object]:
    from auto_ontology.entities.tests import catalog as seeded

    found = seeded.seed()
    yield found
    seeded.drop(found)


class FakeModel:
    """Picks ``picks`` (column to entity type) and records the prompts."""

    def __init__(self, picks: dict[str, str] | None = None, fail: bool = False) -> None:
        self.picks = picks or {}
        self.fail = fail
        self.prompts: list[str] = []

    def __call__(self, messages, schema):
        self.prompts.append(messages[1].content)
        if self.fail:
            return None
        return EntityColumnChoices(
            columns=[
                EntityColumnChoice(column=column, entity_type=term, reason="names it")
                for column, term in self.picks.items()
            ]
        )


def _links(catalog, table: str) -> list[tuple[str, str, str]]:
    from auto_ontology.dal.entity_columns import list_for_table

    return [
        (row["column_name"], row["term_name"], row["state"])
        for row in list_for_table(catalog.tables[table])
    ]


def test_the_model_proposes_text_columns_of_the_tables_term(catalog) -> None:
    model = FakeModel(
        {
            "name": catalog.term_name("Customer"),
            "employees": catalog.term_name("Customer"),
            "contact_name": catalog.term_name("Customer"),
            "nonsense": catalog.term_name("Customer"),
        }
    )
    proposer = Proposer(ask=model, model=lambda: "llm-x", allow_pii=lambda: False)

    report = proposer.run([catalog.database("crm")])

    assert (report.tables_asked, report.proposed) == (1, 1)
    assert _links(catalog, "accounts") == [
        ("name", catalog.term_name("Customer"), "proposed")
    ]
    (prompt,) = model.prompts
    assert "Table: " + catalog.database("crm") + ".public.accounts" in prompt
    assert "- name (varchar(200)) e.g. 'Contoso Ltd', 'IBM'" in prompt
    # Not text, and personal data while the switch is off: no candidates.
    assert "employees" not in prompt and "contact_name" not in prompt


def test_a_pii_column_is_a_candidate_without_its_values_when_switched_on(
    catalog,
) -> None:
    model = FakeModel({"contact_name": "anything"})
    proposer = Proposer(ask=model, model=lambda: "llm-x", allow_pii=lambda: True)

    proposer.run([catalog.database("crm")])

    (prompt,) = model.prompts
    assert "- contact_name (varchar(200)) [personal data; values withheld]" in prompt
    assert _links(catalog, "accounts") == [
        ("contact_name", catalog.term_name("Customer"), "proposed")
    ]


def test_an_unchanged_table_is_not_asked_again(catalog) -> None:
    model = FakeModel({"company": catalog.term_name("Client")})
    proposer = Proposer(ask=model, model=lambda: "llm-x", allow_pii=lambda: False)

    remember_answered(proposer.run([catalog.database("billing")]))
    again = proposer.run([catalog.database("billing")])
    switched = Proposer(ask=model, model=lambda: "llm-x", allow_pii=lambda: True)
    switched.run([catalog.database("billing")])

    assert (again.tables_asked, again.tables_unchanged) == (0, 1)
    assert len(model.prompts) == 2


def test_a_table_whose_answer_was_not_kept_is_asked_again(catalog) -> None:
    """An answer is kept only once its proposals are published: a run
    whose publication was discarded asks the table again."""
    model = FakeModel({"company": catalog.term_name("Client")})
    proposer = Proposer(ask=model, model=lambda: "llm-x", allow_pii=lambda: False)

    proposer.run([catalog.database("billing")])
    again = proposer.run([catalog.database("billing")])

    assert (again.tables_asked, again.tables_unchanged) == (1, 0)
    assert len(model.prompts) == 2


def test_a_failed_call_is_asked_again(catalog) -> None:
    failing = Proposer(
        ask=FakeModel(fail=True), model=lambda: "m", allow_pii=lambda: False
    )
    report = failing.run([catalog.database("crm")])
    assert (report.tables_failed, report.tables_asked) == (1, 0)

    model = FakeModel({"name": catalog.term_name("Customer")})
    Proposer(ask=model, model=lambda: "m", allow_pii=lambda: False).run(
        [catalog.database("crm")]
    )
    assert len(model.prompts) == 1


def test_a_column_no_longer_picked_is_withdrawn_and_a_decision_stays(catalog) -> None:
    from auto_ontology.dal import entity_columns as ec
    from auto_ontology.dal import schema as s
    from auto_ontology.dal.session import store

    customer = catalog.terms["Customer"]
    ec.propose(catalog.columns["accounts.country"], customer)
    ec.reject(catalog.columns["accounts.status"], customer, by="ada")
    model = FakeModel({"name": catalog.term_name("Customer")})

    remember_answered(
        Proposer(ask=model, model=lambda: "m", allow_pii=lambda: False).run(
            [catalog.database("crm")]
        )
    )

    assert _links(catalog, "accounts") == [
        ("name", catalog.term_name("Customer"), "proposed"),
        ("status", catalog.term_name("Customer"), "rejected"),
    ]
    assert store().query_read(
        s.configurations.select().where(
            s.configurations.c.key
            == f"entity_columns_asked:{catalog.tables['accounts']}"
        )
    )


def test_propose_entity_columns_never_raises() -> None:
    class Broken(Proposer):
        def run(self, database_names):
            raise RuntimeError("store down")

    assert propose_entity_columns(["x"], Broken()).tables_asked == 0
