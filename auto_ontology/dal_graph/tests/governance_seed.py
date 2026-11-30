# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The governance named cases' store: a small catalog (``gov_shop``:
customers and orders, and an archive schema) with terms, attributes and
statements hung on it as the other groups write them (:func:`seed`)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from auto_ontology.dal_graph.tests.support import RelateOverlay, Row

DATABASE = "gov_shop"
DEAD = "00000000-0000-4000-8000-00000000dead"
#: The name the scenario's PII classifier stamps its writes with on relate.
CLASSIFIER = "pii_detection"

EMAILS = "SELECT email AS gov_email FROM customers"
CONTACTS = (
    "SELECT c.phone, o.total AS gov_contacts FROM customers c "
    "JOIN orders o ON o.customer_id = c.id"
)
NOTES = "SELECT note AS gov_note FROM orders"
TOTALS = "SELECT sum(total) AS gov_total FROM orders"
#: Each statement and the columns it reads.
STATEMENTS = {
    EMAILS: ("public.customers.email",),
    CONTACTS: ("public.customers.phone", "public.orders.total"),
    NOTES: ("public.orders.note",),
    TOTALS: ("public.orders.total",),
}

#: ``schema.table`` to its columns, each with the value profile it starts with.
CATALOG: dict[str, dict[str, Row]] = {
    "public.customers": {
        "id": {"is_unique": True},
        "name": {},
        "email": {
            "sample_values": '["a@x.io", "b@x.io"]',
            "distinct_values": '["a@x.io", "b@x.io", "c@x.io"]',
            "is_unique": True,
            "format": "email",
        },
        "phone": {"sample_values": '["555-0100"]', "distinct_ratio": 0.5},
    },
    "public.orders": {
        "id": {},
        "customer_id": {},
        "total": {"distinct_ratio": 0.9},
        "note": {"format": "text"},
    },
    "archive.customers": {
        "id": {},
        "email": {"sample_values": '["old@x.io"]'},
    },
}

TERMS = ("gov Customer", "gov Order")
#: Name to ``(term or None, column path)``.
COLUMN_ATTRIBUTES = {
    "gov customer email": ("gov Customer", "public.customers.email"),
    "gov customer phone": ("gov Customer", "public.customers.phone"),
    "gov archived email": ("gov Customer", "archive.customers.email"),
    "gov loose note": (None, "public.orders.note"),
}
#: Name to ``(term or None, statement)``.
SQL_ATTRIBUTES = {
    "gov email domain": ("gov Customer", EMAILS),
    "gov contact mix": ("gov Customer", CONTACTS),
    "gov note digest": ("gov Order", NOTES),
    "gov loose total": (None, TOTALS),
}


class Abort(RuntimeError):
    """Raised by a step to fail a transaction block from the outside."""


def seed(overlay: Any, ids: dict[str, str]) -> None:
    """The catalog, terms, attributes and statements, ids into *ids*: a
    column by ``schema.table.column``, anything else by name."""
    database = overlay.database(DATABASE)
    schemas: dict[str, str] = {}
    for path, columns in CATALOG.items():
        schema, table = path.split(".")
        if schema not in schemas:
            schemas[schema] = overlay.schema(database, schema)
        ids[path] = overlay.table(schemas[schema], table)
        for column, profile in columns.items():
            ids[f"{path}.{column}"] = overlay.column(ids[path], column, profile)
    for text, columns in STATEMENTS.items():
        ids[text] = overlay.sql(text, [ids[path] for path in columns])
    for name in TERMS:
        ids[name] = overlay.term(name, None)
    for name, (term, column) in COLUMN_ATTRIBUTES.items():
        ids[name] = overlay.column_attribute(name, ids.get(term or ""), ids[column])
    for name, (term, text) in SQL_ATTRIBUTES.items():
        ids[name] = overlay.statement_attribute(name, ids.get(term or ""), ids[text])


class RelateGovernanceOverlay(RelateOverlay):
    """The catalog through its own writes, and the other groups' nodes as the
    shared overlay stamps them."""

    def _catalog(self, label: str, values: Row) -> str:
        from auto_ontology.store import cypher, graph_schema

        return cypher.merge_node(graph_schema.node(label), values)

    def database(self, name: str) -> str:
        return self._catalog("Database", {"name": name})

    def schema(self, database_id: str, name: str) -> str:
        return self._catalog("Schema", {"database_id": database_id, "name": name})

    def table(self, schema_id: str, name: str) -> str:
        return self._catalog("Table", {"schema_id": schema_id, "name": name})

    def column(self, table_id: str, name: str, profile: Row) -> str:
        return self._catalog("Column", {"table_id": table_id, "name": name, **profile})

    def sql(self, text: str, column_ids: Sequence[str]) -> str:
        sql_id = self._catalog("Sql", {"sql_full_query": text})
        for column_id in column_ids:
            self._link(("Sql", sql_id), "SQL", ("Column", column_id))
        return sql_id

    def column_attribute(self, name: str, term_id: str | None, column_id: str) -> str:
        attribute_id = self._create(
            "ColumnAttribute",
            {
                "name": name,
                "source_column": name,
                "term_name": name,
                "table_id": "",
                "source": "semantic",
                "pii_processed": False,
            },
        )
        if term_id is not None:
            self._link(
                ("ColumnAttribute", attribute_id), "PROPERTY_OF", ("Term", term_id)
            )
        self._link(
            ("Column", column_id), "HAS_ATTRIBUTE", ("ColumnAttribute", attribute_id)
        )
        return attribute_id

    def statement_attribute(self, name: str, term_id: str | None, sql_id: str) -> str:
        attribute_id = self._create(
            "SqlAttribute",
            {"name": name, "source": "sql", "pii_processed": False, "certified": False},
        )
        self._link(("SqlAttribute", attribute_id), "HAS_SQL", ("Sql", sql_id))
        if term_id is not None:
            self._link(("SqlAttribute", attribute_id), "PROPERTY_OF", ("Term", term_id))
        return attribute_id
