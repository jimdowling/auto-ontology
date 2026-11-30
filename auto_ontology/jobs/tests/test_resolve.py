# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The resolve job end to end: certified links in the test store, two sources
behind fake connectors on SQLite, a fake model and embedder, and the alias
store in memory."""

from __future__ import annotations

import os
import sqlite3
from collections.abc import Iterator
from datetime import UTC, datetime
from typing import Any

import pandas as pd
import pytest

from auto_ontology.entities.aliases import EntityType, MemoryAliasStore
from auto_ontology.entities.tests.fakes import RecordingEmbedder, RecordingModel
from auto_ontology.jobs import resolve
from auto_ontology.jobs.resolve import Resolver, context_columns, raw_text


@pytest.fixture(scope="module", autouse=True)
def require_schema() -> None:
    if not os.environ.get("MYSQL_USER"):
        pytest.skip("MYSQL_* not set")


class SqliteConnector:
    """A connector over an in-memory SQLite database, recording each query."""

    dialect = "sqlite"

    def __init__(
        self, database_name: str, tables: dict[str, tuple[list[str], list[tuple]]]
    ) -> None:
        self.database_name = database_name
        self.connection = sqlite3.connect(":memory:")
        self.queries: list[str] = []
        for table, (columns, rows) in tables.items():
            self.connection.execute(f'CREATE TABLE "{table}" ({", ".join(columns)})')
            self.connection.executemany(
                f'INSERT INTO "{table}" VALUES ({", ".join("?" for _ in columns)})',
                rows,
            )

    def qualify(self, schema: str | None, table: str) -> str:
        return f'"{table}"'

    def execute(self, sql: str, parameters: Any = None) -> pd.DataFrame:
        self.queries.append(sql)
        return pd.read_sql_query(sql, self.connection)


ACCOUNTS = (
    ["account_id", "name", "country", "status", "contact_name", "employees"],
    [
        ("a1", "IBM", "US", "active", "Jonathan Smithers", 100),
        ("a2", "IBM", "US", "active", "Jonathon Smithers", 100),
        ("a3", "I.B.M.", "US", "active", "J. Smithers", 100),
        ("a4", "Fabrikam Inc", "US", "active", "Ada Lovelace", 20),
        ("a5", "Tailspin Toys", "UK", "lapsed", "Grace Hopper", 5),
        ("a6", "Apple Inc", "US", "active", "Alan Turing", 9000),
        ("a7", None, "SE", "active", None, 1),
        ("a8", "  ", "SE", "active", None, 1),
    ],
)
CUSTOMERS = (
    ["customer_id", "company", "city"],
    [
        (1, "International Business Machines Corp.", "Armonk"),
        (2, "Fabricam Inc", "Redmond"),
        (3, "TAILSPIN TOYS INC", "London"),
        (4, "Apple Hospitality", "Richmond"),
    ],
)


@pytest.fixture
def world() -> Iterator[dict[str, Any]]:
    from auto_ontology.dal import entity_columns as ec
    from auto_ontology.entities.tests import catalog as seeded

    catalog = seeded.seed()
    customer = catalog.terms["Customer"]
    ec.certify(catalog.columns["accounts.name"], customer, by="ada")
    ec.certify(catalog.columns["customers.company"], customer, by="ada")
    ec.certify(
        catalog.columns["accounts.contact_name"], catalog.terms["Client"], by="ada"
    )
    connectors = {
        catalog.database("crm"): SqliteConnector(
            catalog.database("crm"), {"accounts": ACCOUNTS}
        ),
        catalog.database("billing"): SqliteConnector(
            catalog.database("billing"), {"customers": CUSTOMERS}
        ),
    }
    yield {
        "catalog": catalog,
        "connectors": connectors,
        "customer": EntityType(customer, catalog.term_name("Customer")),
        "client": EntityType(catalog.terms["Client"], catalog.term_name("Client")),
    }
    seeded.drop(catalog)


def _resolver(world: dict[str, Any], **kwargs: Any) -> Resolver:
    catalog = world["catalog"]

    def mounted(
        database: str, schema: str | None, table: str
    ) -> tuple[str, int] | None:
        return ("accounts", 1) if database == catalog.database("crm") else None

    defaults: dict[str, Any] = {
        "store": MemoryAliasStore(),
        "connector_for": world["connectors"].get,
        "mounted": mounted,
        "embed": RecordingEmbedder(),
        "adjudicate": RecordingModel(
            {
                "Fabrikam Inc": "fabrikam",
                "Fabricam Inc": "fabrikam",
                "Apple Inc": "apple",
                "Apple Hospitality": "apple hospitality",
            }
        ),
        "decided_by": "resolve#1",
        "now": lambda: datetime(2026, 11, 29, tzinfo=UTC),
    }
    defaults.update(kwargs)
    return Resolver(**defaults)


def _by_raw(store: MemoryAliasStore, entity_type: EntityType) -> dict[str, Any]:
    return {row.raw_value: row for row in store.read(entity_type)}


def test_two_sources_resolve_into_one_set_of_entities(world) -> None:
    resolver = _resolver(world)

    reports, failed = resolver.run(world["customer"].name)

    assert failed == 0
    (report,) = reports
    rows = _by_raw(resolver.store, world["customer"])
    assert set(rows) == {
        "IBM",
        "I.B.M.",
        "Fabrikam Inc",
        "Tailspin Toys",
        "Apple Inc",
        "International Business Machines Corp.",
        "Fabricam Inc",
        "TAILSPIN TOYS INC",
        "Apple Hospitality",
    }
    ibm = rows["IBM"].canonical_id
    assert rows["I.B.M."].canonical_id == ibm
    assert rows["International Business Machines Corp."].canonical_id == ibm
    assert rows["IBM"].canonical_name == "IBM"
    assert rows["Fabricam Inc"].canonical_id == rows["Fabrikam Inc"].canonical_id
    assert rows["TAILSPIN TOYS INC"].canonical_id == rows["Tailspin Toys"].canonical_id
    assert rows["Apple Hospitality"].canonical_id != rows["Apple Inc"].canonical_id
    catalog = world["catalog"]
    assert (rows["IBM"].source, rows["IBM"].source_version) == ("accounts", 1)
    assert (rows["Fabricam Inc"].source, rows["Fabricam Inc"].source_version) == (
        f"{catalog.database('billing')}.main.customers",
        0,
    )
    assert (
        rows["IBM"].database_name,
        rows["IBM"].table_name,
        rows["IBM"].column_name,
    ) == (
        catalog.database("crm"),
        "accounts",
        "name",
    )
    assert all(row.embedding for row in rows.values())
    assert (report.values, report.clusters, report.pairs_to_model) == (9, 5, 2)
    assert report.merges == {"normalised": 2, "rule": 1, "model": 1}


def test_the_model_sees_other_columns_of_a_row_never_personal_data(world) -> None:
    resolver = _resolver(world, allow_pii=True)

    resolver.run()

    model = resolver.adjudicate
    pair = next(c for c in model.candidates if "Fabricam Inc" in (c.left, c.right))
    contexts = {pair.left: pair.left_context, pair.right: pair.right_context}
    assert contexts == {
        "Fabrikam Inc": {"country": "US", "status": "active"},
        "Fabricam Inc": {"city": "Redmond"},
    }
    seen = " ".join(resolver.embed.texts) + " ".join(
        f"{c.left} {c.right} {c.left_context} {c.right_context}"
        for c in model.candidates
    )
    for personal in ("smithers", "lovelace", "hopper", "turing"):
        assert personal not in seen.casefold()
    clients = _by_raw(resolver.store, world["client"])
    assert (
        clients["Jonathan Smithers"].pii
        and clients["Jonathan Smithers"].embedding is None
    )
    assert resolver.store.pii[world["client"].term_id] is True


def test_personal_data_is_left_alone_while_switched_off(world) -> None:
    resolver = _resolver(world)

    reports, failed = resolver.run()

    assert failed == 0
    assert [report.entity_type for report in reports] == [
        world["client"].name,
        world["customer"].name,
    ]
    assert resolver.store.read(world["client"]) == []
    assert world["client"].term_id not in resolver.store.pii


def test_a_rerun_rewrites_nothing_and_removes_what_is_gone(world) -> None:
    store = MemoryAliasStore()
    _resolver(world, store=store).run(world["customer"].name)
    before = _by_raw(store, world["customer"])
    crm = world["connectors"][world["catalog"].database("crm")]
    crm.connection.execute("DELETE FROM accounts WHERE name = 'Tailspin Toys'")

    writes: list[int] = []
    original = store.write

    def counting(entity_type, rows):
        writes.append(len(rows))
        return original(entity_type, rows)

    store.write = counting
    _resolver(world, store=store).run(world["customer"].name)

    after = _by_raw(store, world["customer"])
    assert "Tailspin Toys" not in after
    assert after["IBM"].canonical_id == before["IBM"].canonical_id
    assert after["IBM"].decided_at == before["IBM"].decided_at
    # Only the Tailspin entity changed: it is named by its remaining spelling.
    assert writes == [1]
    assert after["TAILSPIN TOYS INC"].canonical_name == "TAILSPIN TOYS INC"
    assert before["TAILSPIN TOYS INC"].canonical_name == "Tailspin Toys"


def test_a_persons_decision_is_kept_however_the_values_change(world) -> None:
    from auto_ontology.entities import decisions

    store = MemoryAliasStore()
    customer = world["customer"]
    _resolver(world, store=store).run(customer.name)
    rows = _by_raw(store, customer)
    decisions.merge(
        store,
        customer,
        rows["Apple Inc"].canonical_id,
        [rows["Apple Hospitality"].canonical_id],
        by="ada",
    )
    billing = world["connectors"][world["catalog"].database("billing")]
    billing.connection.execute(
        "DELETE FROM customers WHERE company = 'Apple Hospitality'"
    )

    _resolver(world, store=store).run(customer.name)

    rows = _by_raw(store, customer)
    assert rows["Apple Hospitality"].method == "person"
    assert rows["Apple Hospitality"].canonical_id == rows["Apple Inc"].canonical_id


def test_a_column_cut_short_keeps_its_other_rows(world, caplog) -> None:
    store = MemoryAliasStore()
    _resolver(world, store=store).run(world["customer"].name)

    _resolver(world, store=store, max_values=2).run(world["customer"].name)

    assert "more than 2 distinct values" in caplog.text
    assert "Tailspin Toys" in _by_raw(store, world["customer"])


def test_a_column_whose_values_cannot_be_read_keeps_its_rows(world) -> None:
    store = MemoryAliasStore()
    _resolver(world, store=store).run(world["customer"].name)
    connectors = dict(world["connectors"])
    del connectors[world["catalog"].database("billing")]

    _, failed = _resolver(world, store=store, connector_for=connectors.get).run(
        world["customer"].name
    )

    assert failed == 0
    assert "Fabricam Inc" in _by_raw(store, world["customer"])


def test_an_uncertified_column_loses_its_computed_rows(world) -> None:
    from auto_ontology.dal import entity_columns as ec

    store = MemoryAliasStore()
    catalog = world["catalog"]
    _resolver(world, store=store).run(world["customer"].name)
    ec.reject(catalog.columns["customers.company"], catalog.terms["Customer"], by="ada")

    _resolver(world, store=store).run(world["customer"].name)

    assert "Fabricam Inc" not in _by_raw(store, world["customer"])
    assert "Fabrikam Inc" in _by_raw(store, world["customer"])


def _tag_pii(column_id: str) -> None:
    from auto_ontology.dal.tags import (
        PII_TAG_NAME,
        TARGET_COLUMN,
        attach_tag,
        get_or_create_tag,
    )

    tag = get_or_create_tag(name=PII_TAG_NAME)
    attach_tag(tag_id=tag["id"], kind=TARGET_COLUMN, item_id=column_id)


def _hopsworks_store() -> tuple[Any, Any]:
    """An alias store on a fake feature store, and the fake."""
    from auto_ontology.hopsworks.entity_aliases import HopsworksAliasStore
    from auto_ontology.hopsworks.tests.alias_fakes import Feature, FeatureStore, Marks

    fs = FeatureStore()
    store = HopsworksAliasStore(
        fs,
        system="sales",
        prefix="sales",
        dimension=64,
        feature=Feature,
        embedding_index=lambda name, dimension: (name, dimension),
        marks=Marks(),
    )
    return store, fs


def _vector_forms(fs: Any, entity_type: EntityType) -> set[str]:
    from auto_ontology.entities.aliases import vector_feature_group

    vectors = fs.groups[(vector_feature_group(entity_type, "sales"), 1)]
    return set(vectors.frame["normalized_value"])


def test_a_column_tagged_after_resolution_loses_its_vectors_pinned_rows_included(
    world,
) -> None:
    from auto_ontology.entities import decisions
    from auto_ontology.entities.aliases import vector_feature_group

    store, fs = _hopsworks_store()
    customer = world["customer"]
    _resolver(world, store=store).run(customer.name)
    rows = _by_raw(store, customer)
    forms = {
        row.normalized_value for row in rows.values() if row.table_name == "accounts"
    }
    vectors = fs.groups[(vector_feature_group(customer, "sales"), 1)]
    assert forms <= set(vectors.frame["normalized_value"])
    apple = rows["Apple Inc"]
    decisions.split(store, customer, apple.canonical_id, apple.key, by="ada")

    _tag_pii(world["catalog"].columns["accounts.name"])
    _resolver(world, store=store).run(customer.name)

    after = _by_raw(store, customer)
    # TAILSPIN TOYS INC, in a column that is not personal data, has the form
    # of Tailspin Toys, whose row went.
    assert forms & set(vectors.frame["normalized_value"]) == {"tailspin toys"}
    # The person's row stays, as personal data now; the computed ones go.
    assert (after["Apple Inc"].method, after["Apple Inc"].pii) == ("person", True)
    assert {"IBM", "I.B.M.", "Fabrikam Inc", "Tailspin Toys"}.isdisjoint(after)
    assert not any(row.pii for raw, row in after.items() if raw != "Apple Inc")


def test_a_vector_no_row_has_goes_with_the_next_run(world) -> None:
    from auto_ontology.entities.aliases import vector_feature_group
    from auto_ontology.hopsworks.entity_aliases import VECTOR_COLUMNS, frame_of

    store, fs = _hopsworks_store()
    customer = world["customer"]
    _resolver(world, store=store).run(customer.name)
    # Left by a run cut short after its spelling's row was removed.
    vectors = fs.groups[(vector_feature_group(customer, "sales"), 1)]
    vectors.insert(
        frame_of(
            [{"normalized_value": "contoso", "embedding": [0.5] * 64}], VECTOR_COLUMNS
        ),
        storage="online",
        write_options={},
    )

    _resolver(world, store=store).run(customer.name)

    assert "contoso" not in _vector_forms(fs, customer)
    assert "fabrikam" in _vector_forms(fs, customer)


def test_a_retag_cut_short_before_its_vectors_went_loses_them_on_the_next_run(
    world,
) -> None:
    from auto_ontology.entities.aliases import alias_feature_group

    store, fs = _hopsworks_store()
    customer = world["customer"]
    _resolver(world, store=store).run(customer.name)
    forms = {
        row.normalized_value
        for row in store.read(customer)
        if row.table_name == "accounts"
    }
    _tag_pii(world["catalog"].columns["accounts.name"])
    # The earlier run wrote the rows as personal data and stopped there.
    aliases = fs.groups[(alias_feature_group(customer, "sales"), 1)]
    aliases.frame.loc[aliases.frame["table_name"] == "accounts", "pii"] = True

    _resolver(world, store=store).run(customer.name)

    assert forms & _vector_forms(fs, customer) == {"tailspin toys"}


def test_a_changed_public_spelling_never_embeds_the_form_of_a_personal_one(
    world,
) -> None:
    from auto_ontology.entities import decisions

    store, fs = _hopsworks_store()
    customer = world["customer"]
    _resolver(world, store=store).run(customer.name)
    apple = _by_raw(store, customer)["Apple Inc"]
    decisions.split(store, customer, apple.canonical_id, apple.key, by="ada")
    _tag_pii(world["catalog"].columns["accounts.name"])
    _resolver(world, store=store).run(customer.name)
    assert _by_raw(store, customer)["Apple Inc"].pii
    assert "apple" not in _vector_forms(fs, customer)

    billing = world["connectors"][world["catalog"].database("billing")]
    billing.connection.execute(
        "INSERT INTO customers VALUES (5, 'APPLE INC', 'Cupertino')"
    )
    _resolver(world, store=store).run(customer.name)

    assert not _by_raw(store, customer)["APPLE INC"].pii
    assert "apple" not in _vector_forms(fs, customer)


def test_a_run_that_lost_the_lease_writes_nothing(world) -> None:
    from auto_ontology.store.context import confirm_writer

    store = MemoryAliasStore()

    # The test's binding is a job whose lease was never taken.
    reports, failed = _resolver(world, store=store, fence=confirm_writer).run(
        world["customer"].name
    )

    assert (reports, failed) == ([], 1)
    assert store.rows == {}


def test_a_term_whose_last_certified_column_is_rejected_loses_its_aliases(
    world,
) -> None:
    from auto_ontology.dal import entity_columns as ec
    from auto_ontology.entities import decisions

    store = MemoryAliasStore()
    catalog, customer = world["catalog"], world["customer"]
    _resolver(world, store=store, allow_pii=True).run()
    rows = _by_raw(store, customer)
    decisions.merge(
        store,
        customer,
        rows["Apple Inc"].canonical_id,
        [rows["Apple Hospitality"].canonical_id],
        by="ada",
    )
    for column in ("accounts.name", "customers.company"):
        ec.reject(catalog.columns[column], catalog.terms["Customer"], by="ada")

    reports, failed = _resolver(world, store=store, allow_pii=True).run()

    assert failed == 0
    # Client still has a certified column and keeps its aliases.
    assert [report.entity_type for report in reports] == [world["client"].name]
    assert store.read(customer) == []
    assert store.pii[customer.term_id] is False
    assert store.read(world["client"])


def test_aliases_go_when_no_column_of_any_term_is_certified(world) -> None:
    from auto_ontology.dal import entity_columns as ec

    store = MemoryAliasStore()
    catalog, customer = world["catalog"], world["customer"]
    _resolver(world, store=store).run(customer.name)
    for column in ("accounts.name", "customers.company"):
        ec.reject(catalog.columns[column], catalog.terms["Customer"], by="ada")
    ec.reject(
        catalog.columns["accounts.contact_name"], catalog.terms["Client"], by="ada"
    )

    reports, failed = _resolver(world, store=store).run(customer.name)

    assert (reports, failed) == ([], 0)
    assert store.read(customer) == []


def test_a_type_that_fails_does_not_stop_the_others(world) -> None:
    class Failing(MemoryAliasStore):
        def read(self, entity_type):
            if entity_type.name == world["customer"].name:
                raise RuntimeError("feature store down")
            return super().read(entity_type)

    reports, failed = _resolver(world, store=Failing(), allow_pii=True).run()

    assert failed == 1
    assert [report.entity_type for report in reports] == [world["client"].name]


def test_run_after_compile_never_raises() -> None:
    def broken() -> Resolver:
        raise RuntimeError("no hopsworks")

    resolve.run_after_compile(broken)


@pytest.mark.parametrize(
    ("value", "text"),
    [
        (" IBM ", "IBM"),
        (42, "42"),
        (b"Contoso", "Contoso"),
        ("", None),
        (None, None),
        ("x" * 256, None),
    ],
)
def test_raw_text(value: Any, text: str | None) -> None:
    assert raw_text(value) == text


def test_context_columns_leave_out_keys_personal_data_and_non_text() -> None:
    columns = [
        {"id": "1", "column_name": "account_id", "data_type": "varchar"},
        {"id": "2", "column_name": "name", "data_type": "varchar"},
        {"id": "3", "column_name": "CustomerID", "data_type": "nvarchar"},
        {"id": "4", "column_name": "email", "data_type": "varchar"},
        {"id": "5", "column_name": "employees", "data_type": "int"},
        {"id": "6", "column_name": "country", "data_type": "varchar"},
        {"id": "7", "column_name": "city", "data_type": "text"},
        {"id": "8", "column_name": "region", "data_type": "text"},
        {"id": "9", "column_name": "segment", "data_type": "text"},
    ]

    assert context_columns(columns, "name", {"4"}) == ["country", "city", "region"]


def test_the_job_resolves_under_the_lease_then_starts_the_graph_job(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import contextlib

    from auto_ontology.hopsworks import launch
    from auto_ontology.jobs.runtime import UNPUBLISHED, Run

    calls: list[object] = []

    class Stub:
        max_values = resolve.MAX_VALUES

        def run(self, only: str | None = None) -> tuple[list[object], int]:
            calls.append(("run", only, self.max_values))
            return [], 1

    @contextlib.contextmanager
    def lease(kind: str, wait_seconds: float = 0) -> Iterator[Run]:
        calls.append("lease")
        yield UNPUBLISHED
        calls.append("released")

    monkeypatch.setattr(resolve, "pipeline", lease)
    monkeypatch.setattr(resolve, "configured_resolver", Stub)

    assert resolve.main(["--entity-type", "Customer", "--max-values", "10"]) == 1
    assert calls == ["lease", ("run", "Customer", 10), "released"]
    assert launch.JOB_MODULES["resolve"] == "resolve"
