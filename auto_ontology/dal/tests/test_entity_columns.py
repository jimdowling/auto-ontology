# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The NAMES links, column to Term, against the store the session migrated."""

from __future__ import annotations

import os
from collections.abc import Iterator

import pytest

pytest.importorskip("sqlalchemy")

from sqlalchemy.exc import IntegrityError  # noqa: E402

from auto_ontology.dal import entity_columns as ec  # noqa: E402
from auto_ontology.dal import migrations  # noqa: E402
from auto_ontology.dal import schema as s  # noqa: E402
from auto_ontology.dal.session import store  # noqa: E402
from auto_ontology.entities.tests import catalog as seeded  # noqa: E402


@pytest.fixture(scope="module", autouse=True)
def require_schema() -> None:
    if not os.environ.get("MYSQL_USER"):
        pytest.skip("MYSQL_* not set")


@pytest.fixture
def catalog() -> Iterator[seeded.Catalog]:
    found = seeded.seed()
    yield found
    seeded.drop(found)


def test_the_table_is_created_by_its_own_step() -> None:
    by_id = {step.id: step for step in migrations.steps()}
    create = by_id["create:column__names"]
    assert create.table == s.column__names.name
    assert "PRIMARY KEY (column_id, term_id)" in create.sql
    assert "ON DELETE CASCADE" in create.sql
    assert "INDEX `ix_column__names_term_id` (`term_id`)" in create.sql


def test_a_proposal_waits_for_a_person(catalog) -> None:
    name = catalog.columns["accounts.name"]
    customer = catalog.terms["Customer"]

    assert ec.propose(name, customer, proposer="llm-x", reason="company names")

    link = ec.get_link(name, customer)
    assert (link["state"], link["proposed_by"], link["proposer"]) == (
        "proposed",
        "model",
        "llm-x",
    )
    assert (link["database_name"], link["table_name"], link["column_name"]) == (
        catalog.database("crm"),
        "accounts",
        "name",
    )
    assert link["term_name"] == catalog.term_name("Customer")
    assert link["decided_by"] is None
    assert all(row["column_id"] != name for row in ec.list_certified())


def test_a_later_proposal_refreshes_a_proposed_link(catalog) -> None:
    name = catalog.columns["accounts.name"]
    customer = catalog.terms["Customer"]
    ec.propose(name, customer, proposer="llm-x", reason="first")

    assert ec.propose(name, customer, proposer="llm-y", reason="second")

    link = ec.get_link(name, customer)
    assert (link["proposer"], link["reason"]) == ("llm-y", "second")


def test_a_persons_decision_is_never_overwritten_by_a_proposal(catalog) -> None:
    name = catalog.columns["accounts.name"]
    status = catalog.columns["accounts.status"]
    customer = catalog.terms["Customer"]
    client = catalog.terms["Client"]
    ec.propose(name, customer)
    ec.propose(status, customer)

    certified = ec.certify(name, customer, by="ada")
    rejected = ec.reject(status, customer, by="ada")

    assert (certified["state"], certified["decided_by"]) == ("certified", "ada")
    assert certified["proposed_by"] == "model"
    assert (rejected["state"], rejected["decided_by"]) == ("rejected", "ada")
    assert not ec.propose(name, customer, proposer="llm-z")
    assert not ec.propose(status, customer, proposer="llm-z")
    # A column a person certified is not proposed for another Term.
    assert not ec.propose(name, client)
    assert ec.get_link(name, customer)["state"] == "certified"
    assert ec.get_link(status, customer)["state"] == "rejected"
    assert ec.get_link(name, client) is None


def test_a_person_certifies_a_link_nobody_proposed(catalog) -> None:
    company = catalog.columns["customers.company"]
    customer = catalog.terms["Customer"]

    link = ec.certify(company, customer, by="ada")

    assert (link["state"], link["proposed_by"], link["proposer"]) == (
        "certified",
        "person",
        "ada",
    )


def test_lists_by_term_and_certified(catalog) -> None:
    name = catalog.columns["accounts.name"]
    company = catalog.columns["customers.company"]
    country = catalog.columns["accounts.country"]
    customer = catalog.terms["Customer"]
    ec.certify(name, customer, by="ada")
    ec.certify(company, customer, by="ada")
    ec.propose(country, customer)

    by_term = ec.list_by_term(customer)
    certified = [row for row in ec.list_certified() if row["term_id"] == customer]

    assert [(row["table_name"], row["column_name"]) for row in by_term] == [
        ("customers", "company"),
        ("accounts", "country"),
        ("accounts", "name"),
    ]
    assert [
        row["column_name"] for row in ec.list_by_term(customer, states=["proposed"])
    ] == ["country"]
    assert [(row["database_name"], row["column_name"]) for row in certified] == [
        (catalog.database("billing"), "company"),
        (catalog.database("crm"), "name"),
    ]
    assert [
        row["column_name"] for row in ec.list_for_table(catalog.tables["accounts"])
    ] == [
        "country",
        "name",
    ]


def test_withdraw_keeps_what_a_person_decided_and_what_is_kept(catalog) -> None:
    accounts = catalog.tables["accounts"]
    customer = catalog.terms["Customer"]
    name, country, status = (
        catalog.columns[f"accounts.{column}"]
        for column in ("name", "country", "status")
    )
    ec.propose(name, customer)
    ec.propose(country, customer)
    ec.propose(status, customer)
    ec.reject(status, customer, by="ada")

    assert ec.withdraw_proposals(accounts, [(name, customer)]) == 1

    assert [row["column_name"] for row in ec.list_for_table(accounts)] == [
        "name",
        "status",
    ]
    assert ec.withdraw_proposals(accounts) == 1
    assert [row["column_name"] for row in ec.list_for_table(accounts)] == ["status"]


def test_tables_with_terms(catalog) -> None:
    (table,) = ec.tables_with_terms(catalog.database("crm"))

    assert (table["table_id"], table["schema_name"], table["table_name"]) == (
        catalog.tables["accounts"],
        "public",
        "accounts",
    )
    assert [term["name"] for term in table["terms"]] == [catalog.term_name("Customer")]


def test_a_link_goes_with_its_column_or_its_term(catalog) -> None:
    name = catalog.columns["accounts.name"]
    company = catalog.columns["customers.company"]
    customer = catalog.terms["Customer"]
    client = catalog.terms["Client"]
    ec.certify(name, customer, by="ada")
    ec.certify(company, client, by="ada")

    store().query_write(s.catalog_column.delete().where(s.catalog_column.c.id == name))
    store().query_write(s.term.delete().where(s.term.c.id == client))

    assert ec.get_link(name, customer) is None
    assert ec.get_link(company, client) is None


def test_a_link_to_nothing_is_refused(catalog) -> None:
    with pytest.raises(IntegrityError):
        ec.propose("no-such-column", catalog.terms["Customer"])
