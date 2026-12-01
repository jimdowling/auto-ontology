# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The renderers' documents, from the graph alone.

The texts and the metadata a search filters on are pinned for every kind
of :func:`support.seed_shop`, with what the renderers chose where an object
has several links (plan D17, "As built, part 1"): a Term no table represents
and an attribute with no column still get a vector, a Term on several
databases takes the lowest-id one, Table text lists its columns by position,
and a SQL attribute's database comes from the graph.
"""

from __future__ import annotations

from typing import Any

from auto_ontology.vectors import render
from auto_ontology.vectors.tests import support

Row = dict[str, Any]


def _rendered(shop: dict[str, str], kind: str) -> dict[str, tuple[str, Row]]:
    """``{name: (text, metadata)}`` of every object of ``kind``, ids named by
    the shop's names and the copy under ``content_metadata`` left out."""
    names = {node_id: name for name, node_id in shop.items()}
    found = {}
    for row in render.rows(kind):
        metadata = {
            key: names.get(value, value) if key in ("id", "table_id") else value
            for key, value in row["metadata"].items()
            if key not in ("content_metadata", "source_path")
        }
        assert row["metadata"]["content_metadata"] == {
            key: value
            for key, value in row["metadata"].items()
            if key != "content_metadata"
        }
        found[metadata.pop("id")] = (row["text"], metadata)
    return found


def test_terms_and_attributes(shop: dict[str, str]) -> None:
    assert _rendered(shop, render.TERM) == {
        "Order": (
            "Term: Order. A purchase.",
            {"database_name": "shop", "label": "Term", "name": "Order"}
            | {"schema_names": ["public"]},
        ),
        "Customer": (
            "Term: Customer. Someone who buys.",
            {"database_name": "shop", "label": "Term", "name": "Customer"}
            | {"schema_names": ["public"]},
        ),
        "Orphan": (
            "Term: Orphan. Belongs nowhere.",
            {"database_name": None, "label": "Term", "name": "Orphan"},
        ),
    }
    attribute = {
        "database_name": "shop",
        "label": "ColumnAttribute",
        "schema_name": "public",
    }
    assert _rendered(shop, render.COLUMN_ATTRIBUTE) == {
        "Order id": (
            "ColumnAttribute: Order id of Term Order (purchase). The order id. "
            "Sample values: 1, 2, 3.",
            attribute
            | {"name": "Order id", "term_name": "Order", "data_type": "integer"}
            | {"source_column": "id", "table_id": "orders", "table_name": "orders"}
            | {"is_unique": True},
        ),
        "Customer id": (
            "ColumnAttribute: Customer id of Term Customer, family cust.   "
            "The customer id.",
            attribute
            | {"name": "Customer id", "term_name": "Customer", "data_type": "integer"}
            | {"source_column": "id", "table_id": "customers"}
            | {"table_name": "customers", "is_unique": True},
        ),
        "Customer name": (
            "ColumnAttribute: Customer name of Term Customer, family cust.  "
            "Sample values: Ann, Bo, Cy, Di, Ed, Flo, Gus.",
            attribute
            | {"name": "Customer name", "term_name": "Customer", "data_type": "text"}
            | {"source_column": "name", "table_id": "customers"}
            | {"table_name": "customers", "is_unique": False},
        ),
    }


def test_tables_list_their_columns_by_position_and_columns_keep_five_samples(
    shop: dict[str, str],
) -> None:
    where = "database_name: shop, schema_name: public"
    catalog = {"database_name": "shop", "schema_name": "public"}
    assert _rendered(shop, render.TABLE) == {
        "orders": (
            f"{where}, table_name: orders, table_description: Customer orders., "
            "columns: {name: id, data_type: integer, description: The order id.},"
            "{name: customer_id, data_type: integer},{name: note, data_type: text}",
            catalog | {"label": "Table", "name": "orders"},
        ),
        "customers": (
            f"{where}, table_name: customers, columns: {{name: id, data_type: "
            "integer, description: The customer id.},{name: name, data_type: "
            "text, description: What the customer is called.}",
            catalog | {"label": "Table", "name": "customers"},
        ),
    }
    columns = _rendered(shop, render.COLUMN)
    assert columns["customers.name"] == (
        f"{where}, table_name: customers, column_name: name, data_type: text, "
        "column_description: What the customer is called., "
        "sample_values: Ann, Bo, Cy, Di, Ed",
        catalog | {"label": "Column", "name": "name"},
    )
    assert columns["orders.customer_id"][0] == (
        f"{where}, table_name: orders, column_name: customer_id, data_type: integer"
    )
    assert columns["orders.note"][0].count("note ") == 5
    assert set(columns) == {
        "orders.id",
        "orders.note",
        "orders.customer_id",
        "customers.id",
        "customers.name",
    }


def test_analyses(shop: dict[str, str]) -> None:
    analysis = {"database_name": "shop"}
    assert _rendered(shop, render.SQL_ATTRIBUTE) == {
        "order count": (
            "sql_attribute: order count, description: How many orders., "
            "term: Order, sql: SELECT count(*) FROM orders",
            analysis
            | {"label": "SqlAttribute", "name": "order count", "source": "manual"},
        )
    }
    assert _rendered(shop, render.CUSTOM_ANALYSIS) == {
        "orders by month": (
            "custom_analysis: orders by month, description: Monthly orders., "
            "semantic_query: metrics order_count by month",
            analysis | {"label": "CustomAnalysis", "name": "orders by month"},
        ),
        "top customers": (
            "custom_analysis: top customers, sql: SELECT name FROM customers LIMIT 10",
            analysis | {"label": "CustomAnalysis", "name": "top customers"},
        ),
    }
    assert _rendered(shop, render.PQL_ANALYSIS) == {
        "churn": (
            "Which customers churn?: Customers without an order in 30 days.",
            {
                "database_name": None,
                "label": "PqlAnalysis",
                "name": "Which customers churn?",
            },
        )
    }


def test_the_objects_of_a_database_and_what_an_edit_reaches(
    shop: dict[str, str],
) -> None:
    assert render.database_ids("shop") == {
        render.TABLE: {shop["orders"], shop["customers"]},
        render.COLUMN: {
            shop[name]
            for name in (
                "orders.id",
                "orders.note",
                "orders.customer_id",
                "customers.id",
                "customers.name",
            )
        },
        render.TERM: {shop["Order"], shop["Customer"]},
        render.COLUMN_ATTRIBUTE: {
            shop["Order id"],
            shop["Customer id"],
            shop["Customer name"],
        },
        render.SQL_ATTRIBUTE: {shop["order count"]},
        render.CUSTOM_ANALYSIS: {shop["top customers"]},
    }
    assert render.database_ids("crm") == {
        kind: set() for kind in render.database_ids("crm")
    }
    assert render.dependents({render.TERM: [shop["Customer"]]}) == {
        render.TERM: {shop["Customer"]},
        render.COLUMN_ATTRIBUTE: {shop["Customer id"], shop["Customer name"]},
    }
    assert render.dependents({render.COLUMN: [shop["customers.name"]]}) == {
        render.COLUMN: {shop["customers.name"]},
        render.TABLE: {shop["customers"]},
        render.COLUMN_ATTRIBUTE: {shop["Customer name"]},
    }
    assert render.dependents({render.COLUMN_ATTRIBUTE: [shop["Customer id"]]}) == {
        render.COLUMN_ATTRIBUTE: {shop["Customer id"]},
        render.COLUMN: {shop["customers.id"], shop["orders.customer_id"]},
        render.TABLE: {shop["customers"], shop["orders"]},
    }


def test_a_term_on_tables_of_two_databases_is_scoped_to_the_lowest_id_one(
    shop: dict[str, str],
) -> None:
    sales = support.node("Schema", database_id=shop["crm"], name="sales")
    deals = support.node("Table", schema_id=sales, name="deals")
    support.link("REPRESENTS", ("Table", deals), ("Term", shop["Order"]))

    [row] = render.rows(render.TERM, [shop["Order"]])

    lowest = min((shop["shop"], "shop"), (shop["crm"], "crm"))
    assert row["metadata"]["database_name"] == lowest[1]
    assert row["metadata"]["schema_names"] == [
        "sales" if lowest[1] == "crm" else "public"
    ]


def test_a_renderer_reads_the_objects_asked_for_and_leaves_out_the_gone(
    shop: dict[str, str],
) -> None:
    found = render.documents(
        [render.COLUMN_ATTRIBUTE, render.PQL_ANALYSIS],
        {render.COLUMN_ATTRIBUTE: [shop["Order id"], "gone"], render.PQL_ANALYSIS: []},
    )

    assert [(made.id, made.kind) for made in found] == [
        (shop["Order id"], render.COLUMN_ATTRIBUTE)
    ]
