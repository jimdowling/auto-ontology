# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Mounting source tables as external feature groups, against a fake client."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from auto_ontology.hopsworks.mount import (
    DESCRIPTION_LIMIT,
    NAME_LIMIT,
    Column,
    Mount,
    Mounter,
    Table,
    cut,
    feature_group_name,
    mark_pii,
    valid_name,
)

ORDERS = Table(
    schema="sales",
    name="ORDERS",
    columns=(
        Column("ORDER_ID", "the order's number"),
        Column("CUST_ID"),
        Column("ORDERED AT"),
    ),
    primary_key=("ORDER_ID",),
)


def feature(**fields: Any) -> SimpleNamespace:
    return SimpleNamespace(**fields)


class FakeFeatureGroup:
    def __init__(self, store: FakeStore, **fields: Any) -> None:
        self._store = store
        self.name = fields["name"]
        self.version = fields["version"]
        self.description = fields["description"]
        self.primary_key = fields["primary_key"]
        self.event_time = fields["event_time"]
        self.data_source = fields["data_source"]
        self.features = list(fields["features"])
        self.statistics_config = fields["statistics_config"]
        self.keywords: list[str] = []
        self.saved = False

    def save(self) -> None:
        self.saved = True
        self._store.groups.append(self)

    def append_features(self, features: list[Any]) -> None:
        self.features.extend(features)

    def get_keywords(self) -> list[str]:
        return list(self.keywords)

    def set_keywords(self, keywords: list[str]) -> list[str]:
        self.keywords = list(keywords)
        return self.keywords


class FakeStore:
    def __init__(self) -> None:
        self.groups: list[Any] = []

    def get_feature_groups(self) -> list[Any]:
        return list(self.groups)

    def get_external_feature_group(self, name: str, version: int) -> Any:
        return next(
            group
            for group in self.groups
            if (group.name, group.version) == (name, version)
        )

    def create_external_feature_group(self, **fields: Any) -> FakeFeatureGroup:
        return FakeFeatureGroup(self, **fields)


class FakeSourceTable:
    def __init__(
        self,
        source: FakeSource,
        group: str,
        table: str,
        types: dict[str, str],
        database: str | None = None,
    ) -> None:
        self._source = source
        self.group = group
        self.table = table
        self.database = database
        self._types = types

    def get_data(self) -> SimpleNamespace:
        return SimpleNamespace(
            features=[
                SimpleNamespace(name=name, type=kind)
                for name, kind in self._types.items()
            ]
        )

    def infer_metadata(self, preview_data: Any) -> SimpleNamespace:
        assert preview_data is not None
        self._source.described.append(self.table)
        if self._source.failing:
            raise RuntimeError("the model is rate limited")
        return self._source.answers[self.table]


class FakeSource:
    def __init__(self, store: FakeStore) -> None:
        self._store = store
        self.tables: list[FakeSourceTable] = []
        self.answers: dict[str, SimpleNamespace] = {}
        self.described: list[str] = []
        self.failing = False

    def add(
        self, group: str, table: str, *, database: str | None = None, **types: str
    ) -> FakeSourceTable:
        found = FakeSourceTable(self, group, table, types, database)
        self.tables.append(found)
        return found

    def get_tables(self) -> list[FakeSourceTable]:
        return list(self.tables)

    def get_feature_groups(self) -> list[Any]:
        # As the client lists them: enough to know a feature group by, and
        # not a handle it can be changed through.
        return [
            SimpleNamespace(
                name=group.name, version=group.version, data_source=group.data_source
            )
            for group in self._store.groups
            if group.data_source is not None
        ]


def inferred(
    features: list[tuple[str, str, str, str]],
    key: tuple[str, ...] = (),
    event_time: str | None = None,
    description: str | None = None,
) -> SimpleNamespace:
    return SimpleNamespace(
        features=[
            SimpleNamespace(
                original_name=original, new_name=new, type=kind, description=text
            )
            for original, new, kind, text in features
        ],
        suggested_primary_key=list(key),
        suggested_event_time=event_time,
        suggested_description=description,
    )


@pytest.fixture
def store() -> FakeStore:
    return FakeStore()


@pytest.fixture
def source(store: FakeStore) -> FakeSource:
    found = FakeSource(store)
    found.add(
        "sales",
        "ORDERS",
        **{"ORDER_ID": "bigint", "CUST_ID": "bigint", "ORDERED AT": "timestamp"},
    )
    found.answers["ORDERS"] = inferred(
        [
            ("ORDER_ID", "order_id", "bigint", "Identifier of the order."),
            ("CUST_ID", "customer_id", "bigint", "The customer who placed it."),
            ("ORDERED AT", "ordered_at", "timestamp", "When it was placed."),
        ],
        key=("customer_id",),
        event_time="ordered_at",
        description="One row per order placed in a shop.",
    )
    return found


def _by_column(group: FakeFeatureGroup) -> dict[str, SimpleNamespace]:
    return {found.column_name: found for found in group.features}


def test_names_follow_the_feature_stores_rules() -> None:
    assert valid_name("Order Items") == "order_items"
    assert valid_name("2024-sales") == "t_2024_sales"
    assert valid_name("__") == "t"
    long = valid_name("x" * 80)
    other = valid_name("x" * 79)
    assert len(long) == len(other) == NAME_LIMIT
    assert long != other
    assert valid_name("x" * NAME_LIMIT) == "x" * NAME_LIMIT


def test_a_table_takes_its_own_name_then_its_schemas_then_a_hash() -> None:
    assert feature_group_name(ORDERS, []) == "orders"
    assert feature_group_name(ORDERS, ["orders"]) == "sales_orders"
    hashed = feature_group_name(ORDERS, ["orders", "sales_orders"])
    assert (
        hashed.startswith("sales_orders_") and len(hashed) == len("sales_orders_") + 8
    )
    assert feature_group_name(Table(None, "orders", ()), ["orders"]).startswith(
        "orders_"
    )


def test_a_description_is_cut_at_a_word_within_the_limit() -> None:
    assert cut(None) is None
    assert cut("  ") is None
    assert cut("two\n  lines") == "two lines"
    exact = "a" * DESCRIPTION_LIMIT
    assert cut(exact) == exact
    shortened = cut("word " * 100)
    assert len(shortened) <= DESCRIPTION_LIMIT
    assert shortened.endswith("word...")


def test_a_described_table_keeps_its_column_names_and_takes_the_models_descriptions(
    store: FakeStore, source: FakeSource
) -> None:
    mounted = Mounter(store, source, feature, describe=True).mount(ORDERS)

    assert mounted.created and (mounted.name, mounted.version) == ("orders", 1)
    # CUST_ID stays cust_id, whatever the model would call it.
    assert mounted.features == {
        "ORDER_ID": "order_id",
        "CUST_ID": "cust_id",
        "ORDERED AT": "ordered_at",
    }
    [group] = store.groups
    assert group.saved and group.statistics_config is False
    assert group.data_source is source.tables[0]
    assert group.description == "One row per order placed in a shop."
    # The key the source declares wins over the suggested one.
    assert group.primary_key == ["order_id"]
    assert group.event_time == "ordered_at"
    features = _by_column(group)
    assert features["CUST_ID"].name == "cust_id"
    assert features["CUST_ID"].description == "The customer who placed it."
    assert features["ORDER_ID"].primary and not features["CUST_ID"].primary
    assert features["ORDERED AT"].type == "timestamp"
    assert source.described == ["ORDERS"]


def test_without_a_declared_key_the_suggested_one_is_taken(
    store: FakeStore, source: FakeSource
) -> None:
    table = Table("sales", "ORDERS", ORDERS.columns)
    Mounter(store, source, feature, describe=True).mount(table)

    # The model names the key customer_id, which is the column CUST_ID.
    [group] = store.groups
    assert group.primary_key == ["cust_id"]
    assert _by_column(group)["CUST_ID"].primary


def test_without_platform_intelligence_the_sources_names_and_comments_are_kept(
    store: FakeStore, source: FakeSource
) -> None:
    mounted = Mounter(store, source, feature, describe=False).mount(ORDERS)

    assert source.described == []
    assert mounted.features == {
        "ORDER_ID": "order_id",
        "CUST_ID": "cust_id",
        "ORDERED AT": "ordered_at",
    }
    [group] = store.groups
    assert group.description == ""
    assert (group.primary_key, group.event_time) == (["order_id"], None)
    features = _by_column(group)
    assert features["ORDER_ID"].description == "the order's number"
    assert features["CUST_ID"].description is None
    assert features["CUST_ID"].type == "bigint"


def test_two_columns_never_get_one_feature_name(
    store: FakeStore, source: FakeSource
) -> None:
    source.add("sales", "MIXED", **{"Order Id": "bigint", "order_id": "bigint"})
    # The model calls both columns "id" and names that as the key.
    source.answers["MIXED"] = inferred(
        [("Order Id", "id", "bigint", "a"), ("order_id", "id", "bigint", "b")],
        key=("id",),
        event_time="id",
    )
    table = Table("sales", "MIXED", (Column("Order Id"), Column("order_id")))

    mounted = Mounter(store, source, feature, describe=True).mount(table)

    assert mounted.features == {"Order Id": "order_id", "order_id": "order_id_2"}
    [group] = store.groups
    assert group.primary_key == ["order_id"]
    assert group.event_time == "order_id"


def test_a_feature_group_that_reads_the_table_is_reused_and_left_as_it_is(
    store: FakeStore, source: FakeSource
) -> None:
    first = Mounter(store, source, feature, describe=True).mount(ORDERS)
    [group] = store.groups
    group.description = "Edited in Hopsworks."
    group.features[1].description = "Edited too."

    again = Mounter(store, source, feature, describe=True).mount(ORDERS)

    assert not again.created
    assert (again.name, again.version, again.features) == (
        first.name,
        first.version,
        first.features,
    )
    assert store.groups == [group]
    assert group.description == "Edited in Hopsworks."
    assert group.features[1].description == "Edited too."
    # One model call in all: nothing is asked for a table that is mounted.
    assert source.described == ["ORDERS"]


def test_a_feature_group_someone_else_made_over_the_table_is_reused(
    store: FakeStore, source: FakeSource
) -> None:
    theirs = store.create_external_feature_group(
        name="shop_orders",
        version=3,
        description="",
        primary_key=[],
        event_time=None,
        data_source=SimpleNamespace(group="sales", table="ORDERS"),
        features=[
            feature(name="order_id", column_name="ORDER_ID"),
            feature(name="cust_id", column_name=None),
        ],
        statistics_config=False,
    )
    theirs.save()
    source.answers["ORDERS"] = inferred(
        [("ORDERED AT", "placed_at", "timestamp", "When it was placed.")]
    )

    mounted = Mounter(store, source, feature, describe=True).mount(
        Table("sales", "ORDERS", (*ORDERS.columns, Column("cust_id")))
    )

    assert (mounted.name, mounted.version, mounted.created) == ("shop_orders", 3, False)
    # CUST_ID and ORDERED AT were appended; cust_id was taken.
    assert mounted.features == {
        "ORDER_ID": "order_id",
        "cust_id": "cust_id",
        "CUST_ID": "cust_id_2",
        "ORDERED AT": "ordered_at",
    }
    appended = {found.column_name: found for found in theirs.features[2:]}
    assert set(appended) == {"CUST_ID", "ORDERED AT"}
    assert appended["ORDERED AT"].description == "When it was placed."
    assert not appended["CUST_ID"].primary


def test_a_table_of_another_schema_is_not_taken_for_the_same(
    store: FakeStore, source: FakeSource
) -> None:
    source.add("archive", "ORDERS", ORDER_ID="bigint")
    mounter = Mounter(store, source, feature, describe=False)
    mounter.mount(ORDERS)

    archived = mounter.mount(Table("archive", "ORDERS", (Column("ORDER_ID"),)))

    assert archived.created and archived.name == "archive_orders"
    assert [group.name for group in store.groups] == ["orders", "archive_orders"]


def test_a_mysql_table_is_found_under_its_database(store: FakeStore) -> None:
    # As the client answers for a MySQL data source on a development cluster:
    # its tables have an empty group, and the catalog's schema is the database.
    mysql = FakeSource(store)
    mysql.add("", "sales_orders", database="shop", order_id="int")
    table = Table("shop", "sales_orders", (Column("order_id"),), ("order_id",))

    first = Mounter(store, mysql, feature, describe=False).mount(table)
    [group] = store.groups
    group.data_source = SimpleNamespace(
        group=None, database="shop", table="sales_orders"
    )
    again = Mounter(store, mysql, feature, describe=False).mount(table)
    found = Mounter(store, mysql, feature, describe=False).find(table)

    assert first.created and first.name == "sales_orders"
    assert not again.created and again.name == "sales_orders"
    assert found is not None and found.features == {"order_id": "order_id"}
    assert store.groups == [group]


def test_a_table_whose_description_failed_is_mounted_by_a_later_call(
    store: FakeStore, source: FakeSource
) -> None:
    mounter = Mounter(store, source, feature, describe=True)
    source.failing = True
    with pytest.raises(RuntimeError, match="rate limited"):
        mounter.mount(ORDERS)
    assert store.groups == []

    source.failing = False
    assert mounter.mount(ORDERS).created
    assert [group.name for group in store.groups] == ["orders"]


def test_find_answers_none_for_a_table_nothing_reads_and_creates_nothing(
    store: FakeStore, source: FakeSource
) -> None:
    mounter = Mounter(store, source, feature, describe=True)
    mounter.mount(ORDERS)

    assert mounter.find(Table("archive", "ORDERS", ORDERS.columns)) is None
    assert (
        Mounter(store, FakeSource(FakeStore()), feature, describe=True).find(ORDERS)
        is None
    )
    assert [group.name for group in store.groups] == ["orders"]
    assert source.described == ["ORDERS"]


def test_find_answers_the_feature_group_that_reads_the_table_and_changes_nothing(
    store: FakeStore, source: FakeSource
) -> None:
    mounted = Mounter(store, source, feature, describe=True).mount(ORDERS)
    [group] = store.groups
    features = list(group.features)

    # A column the source gained is appended by mount, never by find.
    found = Mounter(store, source, feature, describe=True).find(
        Table("sales", "ORDERS", (*ORDERS.columns, Column("SHIPPED AT")))
    )

    assert found == Mount("orders", 1, False, mounted.features)
    assert group.features == features
    assert source.described == ["ORDERS"]


def test_find_reads_a_feature_group_someone_else_made_by_its_features(
    store: FakeStore, source: FakeSource
) -> None:
    store.create_external_feature_group(
        name="shop_orders",
        version=3,
        description="",
        primary_key=[],
        event_time=None,
        data_source=SimpleNamespace(group="sales", table="ORDERS"),
        features=[
            feature(name="order_id", column_name="ORDER_ID"),
            feature(name="cust_id", column_name=None),
        ],
        statistics_config=False,
    ).save()

    found = Mounter(store, source, feature, describe=False).find(ORDERS)

    # cust_id has no column name: it reads CUST_ID, the table's only spelling.
    assert found == Mount(
        "shop_orders", 3, False, {"ORDER_ID": "order_id", "CUST_ID": "cust_id"}
    )


def test_a_table_the_data_source_does_not_list_is_refused(
    store: FakeStore, source: FakeSource
) -> None:
    with pytest.raises(LookupError, match="sales.RETURNS"):
        Mounter(store, source, feature, describe=False).mount(
            Table("sales", "RETURNS", (Column("ID"),))
        )


def _group(keywords: list[str]) -> FakeFeatureGroup:
    group = FakeStore().create_external_feature_group(
        name="orders",
        version=1,
        description="",
        primary_key=[],
        event_time=None,
        data_source=None,
        features=[],
        statistics_config=False,
    )
    group.keywords = keywords
    return group


def test_the_pii_keyword_follows_the_tags_and_keeps_the_other_keywords() -> None:
    group = _group(["finance"])

    assert mark_pii(group, tagged=True, ours=False) is True
    assert group.keywords == ["finance", "pii"]
    assert mark_pii(group, tagged=True, ours=True) is True
    assert group.keywords == ["finance", "pii"]
    assert mark_pii(group, tagged=False, ours=True) is False
    assert group.keywords == ["finance"]
    assert mark_pii(group, tagged=False, ours=False) is False
    assert group.keywords == ["finance"]


def test_a_pii_keyword_a_person_set_is_never_removed() -> None:
    group = _group(["pii", "finance"])

    # Tagged: the keyword is there, and still not the ontology's.
    assert mark_pii(group, tagged=True, ours=False) is False
    assert mark_pii(group, tagged=False, ours=False) is False
    assert group.keywords == ["pii", "finance"]


def test_a_feature_without_a_column_name_reads_its_column_whatever_the_case(
    store: FakeStore, source: FakeSource
) -> None:
    theirs = store.create_external_feature_group(
        name="shop_orders",
        version=1,
        description="",
        primary_key=[],
        event_time=None,
        data_source=SimpleNamespace(group="sales", table="ORDERS"),
        features=[
            feature(name="order_id", column_name=None),
            feature(name="cust_id", column_name=None),
            feature(name="ordered_at", column_name="ORDERED AT"),
        ],
        statistics_config=False,
    )
    theirs.save()
    mounter = Mounter(store, source, feature, describe=False)

    mounted = mounter.mount(ORDERS)

    assert mounted.features == {
        "ORDER_ID": "order_id",
        "CUST_ID": "cust_id",
        "ORDERED AT": "ordered_at",
    }
    assert len(theirs.features) == 3
    assert mounter.find(ORDERS) == mounted


def test_a_table_without_a_preview_is_mounted_from_its_comments(
    store: FakeStore, source: FakeSource, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(FakeSourceTable, "get_data", lambda self: None)

    mounted = Mounter(store, source, feature, describe=True).mount(ORDERS)

    assert mounted.created
    assert source.described == []


def _reading(
    store: FakeStore, name: str, version: int, schema: str, table: str
) -> None:
    store.create_external_feature_group(
        name=name,
        version=version,
        description="",
        primary_key=[],
        event_time=None,
        data_source=SimpleNamespace(group=schema, table=table),
        features=[],
        statistics_config=False,
    ).save()


class CountingSource(FakeSource):
    def __init__(self, store: FakeStore) -> None:
        super().__init__(store)
        self.listed = 0

    def get_feature_groups(self) -> list[Any]:
        self.listed += 1
        return super().get_feature_groups()


def test_listed_as_names_the_feature_group_a_query_reads_from_one_listing(
    store: FakeStore,
) -> None:
    _reading(store, "orders", 2, "sales", "ORDERS")
    _reading(store, "film", 1, "public", "film")
    source = CountingSource(store)
    mounter = Mounter(store, source, feature, describe=False)

    # As a query names them: without a schema, and in another case.
    assert mounter.listed_as("sales", "ORDERS") == ("orders", 2)
    assert mounter.listed_as(None, "orders") == ("orders", 2)
    assert mounter.listed_as("SALES", "Orders") == ("orders", 2)
    assert mounter.listed_as("public", "film") == ("film", 1)
    assert mounter.listed_as("archive", "ORDERS") is None
    assert mounter.listed_as(None, "customer") is None
    assert source.listed == 1


def test_listed_as_prefers_the_exact_spelling_and_refuses_an_ambiguous_name(
    store: FakeStore,
) -> None:
    _reading(store, "cust_lower", 1, "crm", "cust")
    _reading(store, "cust_upper", 1, "crm", "CUST")
    _reading(store, "events_a", 1, "a", "events")
    _reading(store, "events_b", 1, "b", "events")
    mounter = Mounter(store, FakeSource(store), feature, describe=False)

    assert mounter.listed_as("crm", "CUST") == ("cust_upper", 1)
    assert mounter.listed_as("crm", "cust") == ("cust_lower", 1)
    with pytest.raises(LookupError):
        mounter.listed_as("crm", "Cust")
    with pytest.raises(LookupError):
        mounter.listed_as(None, "events")
    assert mounter.listed_as("b", "events") == ("events_b", 1)
