# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What SQL gave the NAMES links without being asked, held on relate.

The link table ``column__names`` had a primary key on (column, Term), two
foreign keys that refused a link to nothing and cascaded a delete, two CHECK
vocabularies and two bounded text columns. Each has a test here, beside the
rules of the module (a person's decision is final, a rejection is kept) and
the provenance of each kind of write. They run in a job's binding on a new
store of their own.
"""

from __future__ import annotations

import uuid
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
import relate

from auto_ontology.dal_graph import entity_columns as ec
from auto_ontology.dal_graph.catalog.store import db as catalog_db
from auto_ontology.dal_graph.tests import support
from auto_ontology.entities.errors import CertifiedForAnotherTerm
from auto_ontology.store import cypher, graph_schema, provenance
from auto_ontology.store.context import graph
from auto_ontology.store.writer import Writer

MISSING = "00000000-0000-4000-8000-00000000dead"


@pytest.fixture
def job(tmp_path: Path) -> Iterator[Writer]:
    from auto_ontology.infra.mysql import store_configured

    if not store_configured():
        pytest.skip("MYSQL_* not set: the history and the lease are in RonDB")
    with support.graph_job(tmp_path) as writer:
        support.index_foreign_lookups()
        yield writer


def _node(label: str, **values: object) -> str:
    return cypher.merge_node(graph_schema.node(label), values)


def _term(name: str) -> str:
    term_id = str(uuid.uuid4())
    with provenance.source(provenance.Source.MODEL, "entities-test"):
        cypher.write(
            "CREATE (t:Term) SET t = $props SET t += $prov",
            props={"id": term_id, "name": name, "source": "semantic"},
        )
    return term_id


@pytest.fixture
def catalog(job: Writer) -> dict[str, str]:
    """``crm.public.accounts(name, country, status)`` and
    ``billing.public.customers(company)``; Terms Customer and Client;
    ``accounts`` represents Customer."""
    ids: dict[str, str] = {}
    for database, table, columns in (
        ("crm", "accounts", ("name", "country", "status")),
        ("billing", "customers", ("company",)),
    ):
        ids[database] = _node("Database", name=database)
        schema = _node("Schema", database_id=ids[database], name="public")
        ids[table] = _node("Table", schema_id=schema, name=table)
        for position, column in enumerate(columns, start=1):
            ids[f"{table}.{column}"] = _node(
                "Column", table_id=ids[table], name=column, ordinal_position=position
            )
    ids["Customer"] = _term("Customer")
    ids["Client"] = _term("Client")
    with provenance.source(provenance.Source.MODEL, "entities-test"):
        cypher.write(
            "MATCH (x:Table {id: $table}) MATCH (t:Term {id: $term})\n"
            "CREATE (x)-[r:REPRESENTS]->(t) SET r += $prov",
            table=ids["accounts"],
            term=ids["Customer"],
        )
    return ids


def _relationship(column_id: str, term_id: str) -> dict[str, Any]:
    rows = graph().read(
        "MATCH (c:Column {id: $c})-[r:NAMES]->(t:Term {id: $t}) "
        "RETURN properties(r) AS p",
        {"c": column_id, "t": term_id},
    )
    assert len(rows) == 1, rows
    return rows[0]["p"]


def _count() -> int:
    return graph().read("MATCH ()-[r:NAMES]->() RETURN count(r) AS n")[0]["n"]


# ---------------------------------------------------------------------------
# The rules of the module
# ---------------------------------------------------------------------------


def test_a_proposal_waits_for_a_person_and_is_the_models(
    job: Writer, catalog: dict[str, str]
) -> None:
    name, customer = catalog["accounts.name"], catalog["Customer"]
    job.operation_id = "propose"
    assert ec.propose(name, customer, proposer="llm-x", reason="company names")

    link = ec.get_link(name, customer)
    assert (link["state"], link["proposed_by"], link["proposer"]) == (
        "proposed",
        "model",
        "llm-x",
    )
    assert (link["database_name"], link["schema_name"], link["table_name"]) == (
        "crm",
        "public",
        "accounts",
    )
    assert (link["column_name"], link["term_name"]) == ("name", "Customer")
    assert link["decided_by"] is None and link["decided_at"] is None
    assert ec.list_certified() == []
    stamp = _relationship(name, customer)
    assert (stamp["src"], stamp["src_ref"], stamp["gen"]) == (
        "model",
        "llm-x",
        "propose",
    )


def test_a_later_proposal_refreshes_a_proposed_link_and_keeps_its_gen(
    job: Writer, catalog: dict[str, str]
) -> None:
    name, customer = catalog["accounts.name"], catalog["Customer"]
    job.operation_id = "first"
    ec.propose(name, customer, proposer="llm-x", reason="first")
    job.operation_id = "second"
    assert ec.propose(name, customer, proposer="llm-y")

    link = ec.get_link(name, customer)
    assert (link["proposer"], link["reason"]) == ("llm-y", None)
    stamp = _relationship(name, customer)
    assert (stamp["src_ref"], stamp["gen"]) == ("llm-y", "first")
    assert _count() == 1


def test_a_persons_decision_is_final_for_the_model(
    job: Writer, catalog: dict[str, str]
) -> None:
    name, status = catalog["accounts.name"], catalog["accounts.status"]
    customer, client = catalog["Customer"], catalog["Client"]
    ec.propose(name, customer)
    ec.propose(status, customer)
    job.operation_id = "decide"
    certified = ec.certify(name, customer, by="ada")
    rejected = ec.reject(status, customer, by="ada")

    assert (certified["state"], certified["decided_by"]) == ("certified", "ada")
    assert certified["proposed_by"] == "model"
    assert (rejected["state"], rejected["decided_by"]) == ("rejected", "ada")
    stamp = _relationship(name, customer)
    assert (stamp["src"], stamp["src_ref"]) == ("person", "ada")
    assert stamp["gen"] != "decide"
    assert not ec.propose(name, customer, proposer="llm-z")
    assert not ec.propose(status, customer, proposer="llm-z")
    assert not ec.propose(name, client)
    assert ec.get_link(name, customer)["state"] == "certified"
    assert ec.get_link(status, customer)["state"] == "rejected"
    assert ec.get_link(name, client) is None
    # A column rejected for one Term can still be proposed for another.
    assert ec.propose(status, client)


def test_a_column_certified_for_one_term_is_not_certified_for_another(
    catalog: dict[str, str],
) -> None:
    name = catalog["accounts.name"]
    customer, client = catalog["Customer"], catalog["Client"]
    ec.certify(name, customer, by="ada")
    assert not ec.propose(name, client)
    before = _relationship(name, customer)

    with pytest.raises(CertifiedForAnotherTerm, match="certified for Term"):
        ec.certify(name, client, by="bob")
    assert issubclass(CertifiedForAnotherTerm, ValueError)
    assert ec.get_link(name, client) is None
    assert _relationship(name, customer) == before
    # The refusal comes before a missing Term, as on RonDB.
    with pytest.raises(CertifiedForAnotherTerm):
        ec.certify(name, MISSING, by="bob")

    assert ec.certify(name, customer, by="bob")["decided_by"] == "bob"
    assert ec.reject(name, client, by="bob")["state"] == "rejected"
    with pytest.raises(CertifiedForAnotherTerm):
        ec.certify(name, client, by="bob")
    assert ec.get_link(name, client)["state"] == "rejected"
    ec.reject(name, customer, by="ada")
    assert ec.certify(name, client, by="ada")["state"] == "certified"
    assert _count() == 2


def test_a_person_certifies_a_link_nobody_proposed(
    job: Writer, catalog: dict[str, str]
) -> None:
    company, customer = catalog["customers.company"], catalog["Customer"]
    job.operation_id = "certify"
    link = ec.certify(company, customer, by="ada")

    assert (link["state"], link["proposed_by"], link["proposer"]) == (
        "certified",
        "person",
        "ada",
    )
    assert link["proposed_at"] == link["decided_at"]
    stamp = _relationship(company, customer)
    assert (stamp["src"], stamp["src_ref"], stamp["gen"]) == (
        "person",
        "ada",
        "certify",
    )


def test_a_decision_without_a_person_is_stamped_without_one(
    job: Writer, catalog: dict[str, str]
) -> None:
    link = ec.reject(catalog["customers.company"], catalog["Client"], by=None)
    assert (link["proposer"], link["decided_by"]) == (None, None)
    stamp = _relationship(catalog["customers.company"], catalog["Client"])
    assert (stamp["src"], stamp.get("src_ref")) == ("person", None)


def test_withdraw_keeps_what_a_person_decided_and_what_is_kept(
    catalog: dict[str, str],
) -> None:
    accounts, customer = catalog["accounts"], catalog["Customer"]
    name, country, status = (
        catalog[f"accounts.{column}"] for column in ("name", "country", "status")
    )
    for column in (name, country, status):
        ec.propose(column, customer)
    ec.propose(country, customer, proposed_by="person", proposer="ada")
    ec.reject(status, customer, by="ada")

    assert ec.withdraw_proposals(accounts, [(name, customer)]) == 0
    assert [row["column_name"] for row in ec.list_for_table(accounts)] == [
        "country",
        "name",
        "status",
    ]
    ec.propose(country, catalog["Client"])
    assert ec.withdraw_proposals(accounts, [[name, customer]]) == 1
    assert ec.withdraw_proposals(accounts) == 1
    assert [row["column_name"] for row in ec.list_for_table(accounts)] == [
        "country",
        "status",
    ]
    assert ec.withdraw_proposals(MISSING) == 0


def test_lists_by_term_by_state_and_certified(catalog: dict[str, str]) -> None:
    name, country = catalog["accounts.name"], catalog["accounts.country"]
    company, customer = catalog["customers.company"], catalog["Customer"]
    ec.certify(name, customer, by="ada")
    ec.certify(company, customer, by="ada")
    ec.propose(country, customer)

    assert [
        (row["database_name"], row["column_name"]) for row in ec.list_by_term(customer)
    ] == [("billing", "company"), ("crm", "country"), ("crm", "name")]
    assert [
        row["column_name"] for row in ec.list_by_term(customer, states=["proposed"])
    ] == ["country"]
    assert ec.list_by_term(customer, states=[]) == []
    assert [
        (row["database_name"], row["column_name"]) for row in ec.list_certified()
    ] == [("billing", "company"), ("crm", "name")]
    assert ec.list_by_term(MISSING) == []


def test_tables_with_terms_reads_represents(catalog: dict[str, str]) -> None:
    (table,) = ec.tables_with_terms("crm")
    assert table == {
        "table_id": catalog["accounts"],
        "table_name": "accounts",
        "schema_name": "public",
        "database_name": "crm",
        "description": None,
        "terms": [{"id": catalog["Customer"], "name": "Customer", "description": None}],
    }
    assert ec.tables_with_terms("billing") == []
    assert ec.tables_with_terms("nowhere") == []


# ---------------------------------------------------------------------------
# What the link table's keys, checks and columns did
# ---------------------------------------------------------------------------


def test_one_link_per_column_and_term(catalog: dict[str, str]) -> None:
    name, customer = catalog["accounts.name"], catalog["Customer"]
    ec.propose(name, customer)
    ec.propose(name, customer, proposer="again")
    ec.certify(name, customer, by="ada")
    ec.certify(name, customer, by="bob")
    assert _count() == 1
    assert ec.get_link(name, customer)["decided_by"] == "bob"


def test_a_link_to_nothing_is_refused_and_writes_nothing(
    catalog: dict[str, str],
) -> None:
    for call in (
        lambda: ec.propose(MISSING, catalog["Customer"]),
        lambda: ec.propose(catalog["accounts.name"], MISSING),
        lambda: ec.certify(MISSING, catalog["Customer"], by="ada"),
        lambda: ec.reject(catalog["accounts.name"], MISSING, by="ada"),
    ):
        with pytest.raises(relate.IntegrityError):
            call()
    assert _count() == 0


def test_a_value_outside_a_check_vocabulary_is_refused_before_the_write(
    catalog: dict[str, str],
) -> None:
    with pytest.raises(ValueError, match="model, person"):
        ec.propose(catalog["accounts.name"], catalog["Customer"], proposed_by="rule")
    assert _count() == 0


def test_proposer_and_reason_are_cut_as_their_columns_cut_them(
    catalog: dict[str, str],
) -> None:
    ec.propose(
        catalog["accounts.name"],
        catalog["Customer"],
        proposer="m" * 300,
        reason="r" * 600,
    )
    link = ec.get_link(catalog["accounts.name"], catalog["Customer"])
    assert (len(link["proposer"]), len(link["reason"])) == (255, 500)


def test_a_link_goes_with_its_column_or_its_term(catalog: dict[str, str]) -> None:
    name, company = catalog["accounts.name"], catalog["customers.company"]
    customer, client = catalog["Customer"], catalog["Client"]
    ec.certify(name, customer, by="ada")
    ec.certify(company, client, by="ada")
    ec.reject(company, customer, by="ada")

    catalog_db.delete_columns_batch([name])
    cypher.delete_nodes(graph_schema.TERM, [client])

    assert ec.get_link(name, customer) is None
    assert ec.get_link(company, client) is None
    assert ec.get_link(company, customer)["state"] == "rejected"
    assert _count() == 1


def test_timestamps_are_utc_datetimes(catalog: dict[str, str]) -> None:
    ec.propose(catalog["accounts.name"], catalog["Customer"])
    link = ec.certify(catalog["accounts.name"], catalog["Customer"], by="ada")
    for name in ("proposed_at", "decided_at"):
        assert isinstance(link[name], datetime)
        assert link[name].utcoffset() == UTC.utcoffset(None)
    assert link["decided_at"] >= link["proposed_at"]


def test_every_write_stamps_and_a_repeat_restamps_only_what_changed(
    job: Writer, catalog: dict[str, str]
) -> None:
    from datetime import timedelta
    from unittest import mock

    from auto_ontology.dal import types as dal_types
    from auto_ontology.dal_graph.tests.differential import ProvenanceGate

    gate = ProvenanceGate()
    fixed = datetime(2100, 1, 1, tzinfo=UTC)
    name, customer = catalog["accounts.name"], catalog["Customer"]
    steps = [
        lambda: ec.propose(name, customer, proposer="m1"),
        lambda: ec.propose(name, customer, proposer="m1"),
        lambda: ec.certify(name, customer, by="ada"),
        lambda: ec.certify(name, customer, by="ada"),
        lambda: ec.withdraw_proposals(catalog["accounts"]),
    ]
    gate.check("setup", datetime.now(UTC) - timedelta(days=1))
    for index, step in enumerate(steps):
        job.operation_id = f"step-{index}"
        started = datetime.now(UTC)
        with mock.patch.object(dal_types, "datetime", mock.Mock(now=lambda tz: fixed)):
            step()
        assert gate.check(job.operation_id, started) == [], index


def test_a_read_or_write_from_one_node_scans_no_label(
    job: Writer, catalog: dict[str, str]
) -> None:
    """The point reads and writes seek; ``list_certified`` reads every link
    by design."""
    name, customer = catalog["accounts.name"], catalog["Customer"]
    ec.propose(name, customer)
    point: dict[str, Any] = {
        "get_link": lambda: ec.get_link(name, customer),
        "propose": lambda: ec.propose(catalog["accounts.status"], customer),
        "propose again": lambda: ec.propose(name, customer, proposer="x"),
        "certify": lambda: ec.certify(name, customer, by="ada"),
        "reject": lambda: ec.reject(catalog["customers.company"], customer, by="ada"),
        "withdraw_proposals": lambda: ec.withdraw_proposals(
            catalog["accounts"], [(name, customer)]
        ),
        "list_by_term": lambda: ec.list_by_term(customer, states=["certified"]),
        "list_for_table": lambda: ec.list_for_table(catalog["accounts"]),
        "tables_with_terms": lambda: ec.tables_with_terms("crm"),
    }
    found = {label: support.scans(job, call) for label, call in point.items()}
    assert {label: scans for label, scans in found.items() if scans} == {}
