# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The ingest job's mount step: against a fake client, and its reads of the store."""

from __future__ import annotations

import os
import uuid
from collections.abc import Iterator
from types import SimpleNamespace

import pytest

from auto_ontology.hopsworks.mount import Column, Mount, Mounter, Table
from auto_ontology.hopsworks.mounting import (
    CatalogTable,
    StoredMarks,
    catalog_tables,
    data_source,
    mount_database,
)
from auto_ontology.hopsworks.tests.test_mount import (
    FakeSource,
    FakeStore,
    feature,
    inferred,
)

ORDERS = Table("sales", "orders", (Column("order_id"), Column("email")), ("order_id",))
ITEMS = Table("sales", "items", (Column("item_id"), Column("order_id")), ("item_id",))


class FakeMarks:
    def __init__(self) -> None:
        self.ours_by_group: dict[tuple[str, int], bool] = {}

    def ours(self, mount: Mount) -> bool:
        return self.ours_by_group.get((mount.name, mount.version), False)

    def record(self, mount: Mount, ours: bool) -> None:
        self.ours_by_group[(mount.name, mount.version)] = ours


@pytest.fixture
def store() -> FakeStore:
    return FakeStore()


@pytest.fixture
def source(store: FakeStore) -> FakeSource:
    found = FakeSource(store)
    found.add("sales", "orders", order_id="bigint", email="string")
    found.add("sales", "items", item_id="bigint", order_id="bigint")
    found.answers["orders"] = inferred(
        [
            ("order_id", "order_id", "bigint", "The order."),
            ("email", "email", "string", "Where the receipt went."),
        ]
    )
    return found


def _answer_items(source: FakeSource) -> None:
    source.answers["items"] = inferred(
        [
            ("item_id", "item_id", "bigint", "The line."),
            ("order_id", "order_id", "bigint", "Its order."),
        ]
    )


def _run(
    store: FakeStore, source: FakeSource, tables: list[CatalogTable], marks: FakeMarks
) -> tuple[int, int]:
    """One ingest's mount step, with a Mounter of its own as each job run has."""
    mounter = Mounter(store, source, feature, describe=True)
    return mount_database(mounter, store, tables, marks)


def test_every_table_of_the_source_is_mounted(
    store: FakeStore, source: FakeSource
) -> None:
    _answer_items(source)
    marks = FakeMarks()

    tables = [CatalogTable(ORDERS, False), CatalogTable(ITEMS, False)]
    assert _run(store, source, tables, marks) == (2, 0)

    assert [group.name for group in store.groups] == ["orders", "items"]
    assert [group.keywords for group in store.groups] == [[], []]
    assert marks.ours_by_group == {}


def test_a_table_that_failed_is_mounted_by_the_next_run(
    store: FakeStore, source: FakeSource, caplog: pytest.LogCaptureFixture
) -> None:
    tables = [CatalogTable(ORDERS, False), CatalogTable(ITEMS, False)]

    # The model has no answer about items yet, so its call fails.
    assert _run(store, source, tables, FakeMarks()) == (1, 1)
    assert [group.name for group in store.groups] == ["orders"]
    assert "Could not mount sales.items" in caplog.text

    _answer_items(source)
    assert _run(store, source, tables, FakeMarks()) == (2, 0)

    assert [group.name for group in store.groups] == ["orders", "items"]
    # orders was reused: the model was asked about it once.
    assert source.described == ["orders", "items", "items"]


def test_the_feature_group_of_a_table_with_personal_data_carries_the_pii_keyword(
    store: FakeStore, source: FakeSource
) -> None:
    _answer_items(source)
    marks = FakeMarks()

    tables = [CatalogTable(ORDERS, True), CatalogTable(ITEMS, False)]
    assert _run(store, source, tables, marks) == (2, 0)

    orders, items = store.groups
    assert (orders.keywords, items.keywords) == (["pii"], [])
    assert marks.ours_by_group == {("orders", 1): True}

    # No column is tagged any more: the keyword the ontology set goes, and
    # the one a person set stays.
    orders.keywords.append("finance")
    assert _run(store, source, [CatalogTable(ORDERS, False)], marks) == (1, 0)

    assert orders.keywords == ["finance"]
    assert marks.ours_by_group == {("orders", 1): False}


def test_a_pii_keyword_that_cannot_be_set_is_tried_again_by_the_next_run(
    store: FakeStore, source: FakeSource, monkeypatch: pytest.MonkeyPatch
) -> None:
    marks = FakeMarks()
    _run(store, source, [CatalogTable(ORDERS, False)], marks)
    [orders] = store.groups

    def refuse(keywords: list[str]) -> list[str]:
        raise RuntimeError("503 Service Unavailable")

    monkeypatch.setattr(orders, "set_keywords", refuse)
    tagged = [CatalogTable(ORDERS, True)]
    assert _run(store, source, tagged, marks) == (0, 1)
    assert marks.ours_by_group == {}

    monkeypatch.undo()
    assert _run(store, source, tagged, marks) == (1, 0)
    assert orders.keywords == ["pii"]
    assert marks.ours_by_group == {("orders", 1): True}


def test_a_feature_group_that_refuses_a_new_column_still_gets_the_pii_keyword(
    store: FakeStore, source: FakeSource, monkeypatch: pytest.MonkeyPatch
) -> None:
    marks = FakeMarks()
    first = Table("sales", "orders", (Column("order_id"),), ("order_id",))
    _run(store, source, [CatalogTable(first, False)], marks)
    [orders] = store.groups

    def refuse(features: list) -> None:
        # As jim-ontology's backend refused a decimal column, error 270242.
        raise RuntimeError("Vector database does not support data type")

    monkeypatch.setattr(orders, "append_features", refuse)
    assert _run(store, source, [CatalogTable(ORDERS, True)], marks) == (0, 1)

    assert orders.keywords == ["pii"]
    assert marks.ours_by_group == {("orders", 1): True}
    assert [found.column_name for found in orders.features] == ["order_id"]


def test_a_data_source_that_does_not_exist_is_refused() -> None:
    fs = SimpleNamespace(
        get_data_source=lambda name: SimpleNamespace(storage_connector=None)
    )

    with pytest.raises(LookupError, match="'gone'"):
        data_source(fs, "gone")


@pytest.fixture
def catalog() -> Iterator[str]:
    if not os.environ.get("MYSQL_USER"):
        pytest.skip("MYSQL_* not set")
    from auto_ontology.dal import schema as s
    from auto_ontology.dal.ops import insert_returning
    from auto_ontology.dal.session import store
    from auto_ontology.dal.tags import (
        PII_TAG_NAME,
        TARGET_COLUMN,
        attach_tag,
        get_or_create_tag,
    )

    def add(table: object, **values: object) -> str:
        return insert_returning(table, values, [table.c.id])[0]["id"]

    name = f"mount-{uuid.uuid4().hex[:8]}"
    database = add(s.catalog_database, name=name)
    schema = add(s.catalog_schema, database_id=database, name="sales")
    orders = add(s.catalog_table, schema_id=schema, name="orders", pk=["order_id"])
    items = add(s.catalog_table, schema_id=schema, name="items", pk=["item_id"])
    add(s.catalog_table, schema_id=schema, name="no_columns")
    add(
        s.catalog_column,
        table_id=orders,
        name="order_id",
        description="The order.",
        ordinal_position=1,
    )
    email = add(s.catalog_column, table_id=orders, name="email", ordinal_position=2)
    add(s.catalog_column, table_id=items, name="item_id", ordinal_position=1)
    attach_tag(
        tag_id=get_or_create_tag(name=PII_TAG_NAME)["id"],
        kind=TARGET_COLUMN,
        item_id=email,
    )
    yield name
    store().query_write(
        s.catalog_database.delete().where(s.catalog_database.c.id == database)
    )


def test_the_catalog_gives_each_table_with_its_columns_key_and_personal_data(
    catalog: str,
) -> None:
    found = {entry.table.name: entry for entry in catalog_tables(catalog)}

    assert set(found) == {"orders", "items"}
    assert found["orders"].table == Table(
        "sales",
        "orders",
        (Column("order_id", "The order."), Column("email", None)),
        ("order_id",),
    )
    assert found["orders"].personal and not found["items"].personal
    assert found["items"].table.columns == (Column("item_id", None),)


def test_which_pii_keywords_are_the_ontologys_is_kept_in_the_store() -> None:
    if not os.environ.get("MYSQL_USER"):
        pytest.skip("MYSQL_* not set")
    marks = StoredMarks()
    mount = Mount(f"orders_{uuid.uuid4().hex[:8]}", 2, True, {})

    assert not marks.ours(mount)
    marks.record(mount, True)
    assert marks.ours(mount)
    assert not marks.ours(Mount(mount.name, 3, True, {}))
    marks.record(mount, False)
    assert not marks.ours(mount)
