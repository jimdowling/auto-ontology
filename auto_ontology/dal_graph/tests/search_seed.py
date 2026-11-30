# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The search named cases' store: two databases of ``qk`` tables, with
statements, Terms, attributes and analyses hung on them as the other groups
write them (:func:`seed`)."""

from __future__ import annotations

from typing import Any

from auto_ontology.dal_graph.tests.governance_seed import RelateGovernanceOverlay
from auto_ontology.dal_graph.tests.support import Row

MISSING = "00000000-0000-4000-8000-00000000dead"
#: ``database -> schema -> table -> (table type, description, columns)``;
#: a column is ``name -> description``.
CATALOG: dict[str, dict[str, dict[str, tuple[str | None, str | None, dict]]]] = {
    "qk_shop": {
        "public": {
            "qk_orders": (
                "base table",
                "Every qk order a customer placed",
                {
                    "qk_order_id": None,
                    "qk_total_amount": "How much the qk customer paid",
                    "qk_customer_id": None,
                    "qk_rate_%": "A qk rate, in percent",
                    "qk_rateX": None,
                    "qk_Größe": "Größe of the qk parcel",
                },
            ),
            "qk_customers": (
                "BASE TABLE",
                None,
                {
                    "qk_customer_id": None,
                    "qk_email": "Where to write to the qk customer",
                    "qk_name": None,
                },
            ),
            "qk_order_summary": (
                "VIEW",
                "qk orders per day",
                {"qk_day": None, "qk_order_count": None},
            ),
        },
        "qk_sales": {
            "qk_monthly_orders": (
                "materialized view",
                None,
                {"qk_month": None, "qk_amount": "Sum of the qk amounts"},
            ),
            "qk_targets": (None, None, {"qk_target_amount": None}),
        },
    },
    "qk_archive": {
        "public": {
            "qk_orders": (
                "base table",
                "Old qk orders",
                {"qk_order_id": None, "qk_total_amount": None},
            ),
        },
    },
}
DATABASE_DESCRIPTIONS = {"qk_shop": "The qk shop's orders", "qk_archive": None}

#: Name to ``(table path or None, source, synonyms, name certified,
#: description certified, description)``.
TERMS: dict[str, tuple[str | None, str, list[str], bool, bool, str | None]] = {
    "qk Order": (
        "qk_shop.public.qk_orders",
        "semantic",
        ["qk Purchase Order", "qk Sale"],
        True,
        True,
        "A qk customer's order",
    ),
    "qk Customer": (
        "qk_shop.public.qk_customers",
        "semantic",
        ["qk Client", "qk Business Unit"],
        True,
        False,
        None,
    ),
    "qk Revenue": (
        "qk_shop.qk_sales.qk_monthly_orders",
        "semantic",
        ["qk Takings", "qk Sales-Total"],
        False,
        False,
        "What the qk shop earns",
    ),
    "qk Unit Price": ("qk_shop.public.qk_orders", "semantic", [], False, True, None),
    # Its description holds what a synonym does: ranked as a synonym hit.
    "qk Ledger": (
        "qk_shop.public.qk_orders",
        "semantic",
        ["qk Order Book"],
        False,
        False,
        "Each qk order",
    ),
    "qk Hidden": (None, "semantic", ["qk Sale", "qk Secret Unit"], False, False, None),
    "qk Imported": (
        "qk_shop.public.qk_orders",
        "import",
        ["qk Sale"],
        False,
        False,
        None,
    ),
}
EMAILS = "SELECT qk_email AS qk_mail FROM qk_customers"
AMOUNTS = "SELECT sum(qk_amount) AS qk_sum FROM qk_monthly_orders"
#: Each statement and the columns it reads.
STATEMENTS = {
    EMAILS: ("qk_shop.public.qk_customers.qk_email",),
    AMOUNTS: ("qk_shop.qk_sales.qk_monthly_orders.qk_amount",),
}
#: Name to ``(Term or None, column path, certified, description)``.
COLUMN_ATTRIBUTES: dict[str, tuple[str | None, str, bool, str | None]] = {
    "qk order total": (
        "qk Order",
        "qk_shop.public.qk_orders.qk_total_amount",
        True,
        "Total amount of a qk order",
    ),
    "qk customer email": (
        "qk Customer",
        "qk_shop.public.qk_customers.qk_email",
        False,
        None,
    ),
    "qk loose amount": (None, "qk_shop.public.qk_orders.qk_total_amount", True, None),
    "qk hidden amount": (
        "qk Hidden",
        "qk_shop.public.qk_orders.qk_total_amount",
        True,
        None,
    ),
}
#: Name to ``(Term or None, statement, certified, description)``.
SQL_ATTRIBUTES: dict[str, tuple[str | None, str, bool, str | None]] = {
    "qk revenue sum": ("qk Revenue", AMOUNTS, True, "Sum of qk amounts"),
    "qk email domain": ("qk Customer", EMAILS, False, None),
    "qk orphan sum": (None, AMOUNTS, False, None),
}
CUSTOM_ANALYSES = {
    "qk top customers": "Who orders the most qk amount",
    "qk churn": None,
}
PQL_ANALYSES = {"qk forecast": "qk orders next month"}


def seed(overlay: Any, ids: dict[str, str]) -> None:
    """The catalog, statements, Terms, attributes and analyses, ids into
    *ids*: a catalog node by its dotted path, anything else by name."""
    for database, schemas in CATALOG.items():
        ids[database] = overlay.database_with(database, DATABASE_DESCRIPTIONS[database])
        for schema, tables in schemas.items():
            path = f"{database}.{schema}"
            ids[path] = overlay.schema(ids[database], schema)
            for table, (table_type, description, columns) in tables.items():
                ids[f"{path}.{table}"] = overlay.table_with(
                    ids[path], table, table_type, description
                )
                for column, text in columns.items():
                    ids[f"{path}.{table}.{column}"] = overlay.column(
                        ids[f"{path}.{table}"],
                        column,
                        {} if text is None else {"description": text},
                    )
    for text, columns in STATEMENTS.items():
        ids[text] = overlay.sql(text, [ids[path] for path in columns])
    for name, (table, source, synonyms, by_name, by_text, text) in TERMS.items():
        ids[name] = overlay.term_with(name, source, synonyms, by_name, by_text, text)
        if table is not None:
            overlay.represents(ids[table], ids[name])
    for name, (term, column, certified, text) in COLUMN_ATTRIBUTES.items():
        ids[name] = overlay.column_attribute(name, ids.get(term or ""), ids[column])
        overlay.attribute_facts("ColumnAttribute", ids[name], certified, text)
    for name, (term, statement, certified, text) in SQL_ATTRIBUTES.items():
        ids[name] = overlay.statement_attribute(
            name, ids.get(term or ""), ids[statement]
        )
        overlay.attribute_facts("SqlAttribute", ids[name], certified, text)
    for name, text in CUSTOM_ANALYSES.items():
        ids[name] = overlay.custom_analysis(name, text)
    for name, text in PQL_ANALYSES.items():
        ids[name] = overlay.pql_analysis(name, text)


class RelateSearchOverlay(RelateGovernanceOverlay):
    """The catalog through its own writes, the other groups' nodes as the
    shared overlay stamps them, with what search reads of them."""

    def database_with(self, name: str, description: str | None) -> str:
        return self._catalog("Database", {"name": name, "description": description})

    def table_with(
        self, schema_id: str, name: str, table_type: str | None, description: str | None
    ) -> str:
        return self._catalog(
            "Table",
            {
                "schema_id": schema_id,
                "name": name,
                "table_type": table_type,
                "description": description,
            },
        )

    def term_with(
        self,
        name: str,
        source: str,
        synonyms: list[str],
        name_certified: bool,
        description_certified: bool,
        description: str | None,
    ) -> str:
        props: Row = {
            "name": name,
            "source": source,
            "synonyms": synonyms,
            "name_certified": name_certified,
            "description_certified": description_certified,
        }
        if description is not None:
            props["description"] = description
        return self._create("Term", props)

    def attribute_facts(
        self, label: str, attribute_id: str, certified: bool, description: str | None
    ) -> None:
        from auto_ontology.store import cypher, provenance

        with provenance.source(provenance.Source.MODEL, "port-overlay"):
            cypher.write(
                f"MATCH (n:{label} {{id: $id}})\n"
                + cypher.changing("n", "SET n += $values"),
                id=attribute_id,
                values={"certified": certified, "description": description},
            )

    def custom_analysis(self, name: str, description: str | None) -> str:
        props: Row = {"name": name, "origin": "person", "state": "certified"}
        if description is not None:
            props["description"] = description
        return self._create("CustomAnalysis", props)

    def pql_analysis(self, name: str, description: str | None) -> str:
        props: Row = {"name": name, "pql": name}
        if description is not None:
            props["description"] = description
        return self._create("PqlAnalysis", props)

    def rename(self, label: str, node_id: str, name: str) -> None:
        from auto_ontology.store import cypher, graph_schema

        cypher.write(
            f"MATCH (n:{label} {{id: $id}})\n"
            + cypher.changing("n", "SET n += $values"),
            id=node_id,
            values=graph_schema.node(label).stored({"name": name}),
        )
