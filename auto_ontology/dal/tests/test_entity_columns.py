# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The NAMES links, column to Term, against the store the session migrated."""

from __future__ import annotations

from dataclasses import dataclass, field

import pytest
import relate
from sqlalchemy.exc import IntegrityError

from auto_ontology.catalog.store.db import delete_columns_batch
from auto_ontology.dal import datasources as d
from auto_ontology.dal import entity_columns as ec
from auto_ontology.dal.reset import delete_semantic_layer
from auto_ontology.dal.tags import PII_TAG_NAME, TARGET_COLUMN, get_or_create_tag
from auto_ontology.dal.tests.builders import Ontology
from auto_ontology.infra.mysql import store_configured

pytestmark = pytest.mark.skipif(not store_configured(), reason="MYSQL_* not set")

COLUMNS = {
    "accounts": [
        ("account_id", "varchar(32)"),
        ("name", "varchar(200)"),
        ("country", "varchar(64)"),
        ("status", "varchar(16)"),
        ("contact_name", "varchar(200)"),
        ("employees", "integer"),
    ],
    "customers": [
        ("customer_id", "integer"),
        ("company", "varchar(200)"),
        ("city", "varchar(64)"),
    ],
}


@dataclass
class Catalog:
    """A two-source catalog: ``crm`` with an ``accounts`` table that
    represents a Customer Term, ``billing`` with a ``customers`` table that
    represents a Client Term, a contact name tagged ``PII``. Names carry a
    suffix of their own."""

    suffix: str
    tables: dict[str, str] = field(default_factory=dict)
    #: ``"<table>.<column>"`` to column id.
    columns: dict[str, str] = field(default_factory=dict)
    terms: dict[str, str] = field(default_factory=dict)

    def database(self, name: str) -> str:
        return f"{name}_{self.suffix}"

    def term_name(self, name: str) -> str:
        return f"{name} {self.suffix}"


@pytest.fixture
def catalog(ontology: Ontology) -> Catalog:
    found = Catalog(ontology.prefix)
    layout = {
        "crm": ("public", "accounts", "Customer", "Companies that buy from us."),
        "billing": ("main", "customers", "Client", "Who invoices are sent to."),
    }
    for source, (schema, table, term, description) in layout.items():
        database_id = ontology.database(found.database(source), dialect="sqlite")
        table_id = ontology.table(ontology.schema(database_id, schema), table)
        found.tables[table] = table_id
        for position, (column, data_type) in enumerate(COLUMNS[table], start=1):
            found.columns[f"{table}.{column}"] = ontology.column(
                table_id, column, data_type=data_type, ordinal_position=position
            )
        d.store_column_sample_values(
            table_id,
            {
                column: ["Contoso Ltd", "IBM"]
                for column, _ in COLUMNS[table]
                if column in ("name", "company")
            },
        )
        found.terms[term] = ontology.term(
            found.term_name(term), represents=[table_id], description=description
        )
    pii = get_or_create_tag(name=PII_TAG_NAME)
    ontology.label(pii["id"], TARGET_COLUMN, found.columns["accounts.contact_name"])
    return found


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

    delete_columns_batch([name])
    # Only billing's table represents Client, so its semantic reset takes it.
    delete_semantic_layer(catalog.database("billing"))

    assert ec.get_link(name, customer) is None
    assert ec.get_link(company, client) is None


def test_a_link_to_nothing_is_refused(catalog) -> None:
    # Each store's own IntegrityError: test_a_link_to_nothing_is_refused_and_writes_nothing.
    with pytest.raises((IntegrityError, relate.IntegrityError)):
        ec.propose("no-such-column", catalog.terms["Customer"])
