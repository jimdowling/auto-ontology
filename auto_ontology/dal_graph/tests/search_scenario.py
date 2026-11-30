# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The search group's scenario: global search and the rule replay on both
stores.

A small catalog of two databases (``qk_shop`` with a view, a materialized
view and a table with no type; ``qk_archive`` repeating a table name), Terms
with synonyms in the three certification states, visible and hidden, column
and SQL attributes with and without a visible Term, analyses, tags on each
taggable kind and a zone, all named with ``qk`` so the RonDB side's searches
reach nothing another test made. Then what the app does with search: rules
are created through the capped interactive search and replayed through the
uncapped match, the catalog grows past the list cap and is renamed under the
rules, two rules share a label, a rule takes ``PII`` back with its cascade,
and the replay's two halves are called directly with ids that name nothing.

:class:`SearchImplementation` is one store's implementation, as the scenario
drives it; the search and rules services run on it through :meth:`routed`.
After every step :func:`read_public` runs every filter combination the search
service builds, at the service and at the store, list, count and match.
"""

from __future__ import annotations

import contextlib
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from types import ModuleType, SimpleNamespace
from typing import Any
from unittest import mock

from auto_ontology.dal_graph.tests.differential import (
    ProvenanceGate,
    Row,
    statement_key,
)
from auto_ontology.dal_graph.tests.governance_scenario import (
    RelateGovernanceOverlay,
    RondbGovernanceOverlay,
)
from dev_tools.fixtures.write_golden.normalise import OrderError, ordered
from dev_tools.fixtures.write_golden.observer import Graph

PREFIX = "qk"
MISSING = "00000000-0000-4000-8000-00000000dead"
#: Columns the widened table gets: past :data:`LIST_LIMIT` on their own.
WIDE = 205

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


# ---------------------------------------------------------------------------
# The implementations
# ---------------------------------------------------------------------------


@dataclass
class SearchImplementation:
    """One store's implementation of the search group, with the groups its
    scenario drives: tags, PII and rules."""

    name: str
    search: ModuleType
    tags: ModuleType
    pii: ModuleType
    rules: ModuleType
    transaction: Callable[[], contextlib.AbstractContextManager[None]]
    #: The block a person's writes run in: their provenance on relate.
    person: Callable[[], contextlib.AbstractContextManager[None]]
    read_graph: Callable[[], Graph]
    overlay: Any
    #: Ids by name: what the seed made, and what the steps created.
    ids: dict[str, str] = field(default_factory=dict)
    gate: ProvenanceGate | None = None

    @contextlib.contextmanager
    def routed(self) -> Iterator[None]:
        """The search and rules services on this implementation, with the
        rules they replay narrowed to the scenario's."""
        from auto_ontology.server.rules import service as rules_service
        from auto_ontology.server.search import service as search_service

        rules = self.rules
        scoped = SimpleNamespace(
            list_rules=lambda: [
                rule
                for rule in rules.list_rules()
                if rule["name"].lower().startswith(PREFIX)
            ]
        )
        with (
            mock.patch.object(search_service, "search_dal", self.search),
            mock.patch.object(rules_service, "tags_dal", self.tags),
            mock.patch.object(rules_service, "rules_dal", scoped),
        ):
            yield


def _seed(overlay: Any, ids: dict[str, str]) -> None:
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


class RondbSearchOverlay(RondbGovernanceOverlay):
    """The other groups' rows on RonDB, with what search reads of them:
    table types, descriptions, synonyms, certification, analyses."""

    def database_with(self, name: str, description: str | None) -> str:
        from auto_ontology.dal import schema as s

        return self._insert(
            s.catalog_database, {"name": name, "description": description}
        )

    def table_with(
        self, schema_id: str, name: str, table_type: str | None, description: str | None
    ) -> str:
        from auto_ontology.dal import schema as s

        return self._insert(
            s.catalog_table,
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
        from auto_ontology.dal import schema as s

        return self._insert(
            s.term,
            {
                "name": name,
                "source": source,
                "synonyms": synonyms,
                "name_certified": name_certified,
                "description_certified": description_certified,
                "description": description,
            },
        )

    def attribute_facts(
        self, label: str, attribute_id: str, certified: bool, description: str | None
    ) -> None:
        from auto_ontology.dal import schema as s
        from auto_ontology.dal.session import store

        table = {
            "ColumnAttribute": s.column_attribute,
            "SqlAttribute": s.sql_attribute,
        }[label]
        store().query_write(
            table.update()
            .where(table.c.id == attribute_id)
            .values(certified=certified, description=description)
        )

    def custom_analysis(self, name: str, description: str | None) -> str:
        from auto_ontology.dal import schema as s

        return self._insert(
            s.custom_analysis, {"name": name, "description": description}
        )

    def pql_analysis(self, name: str, description: str | None) -> str:
        from auto_ontology.dal import schema as s

        return self._insert(
            s.pql_analysis, {"name": name, "description": description, "pql": name}
        )

    def rename(self, label: str, node_id: str, name: str) -> None:
        from auto_ontology.dal import schema as s
        from auto_ontology.dal.session import store

        table = {"Column": s.catalog_column, "Table": s.catalog_table}[label]
        store().query_write(
            table.update().where(table.c.id == node_id).values(name=name)
        )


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


# ---------------------------------------------------------------------------
# The graph
# ---------------------------------------------------------------------------

#: What a node of each kind is compared on.
_NODE_PROPERTIES: dict[str, tuple[str, ...]] = {
    "Database": ("name", "description"),
    "Schema": ("name",),
    "Table": ("name", "table_type", "description"),
    "Column": ("name", "description"),
    "Sql": ("sql_full_query",),
    "Term": (
        "name",
        "description",
        "source",
        "synonyms",
        "name_certified",
        "description_certified",
    ),
    "ColumnAttribute": ("name", "description", "certified", "pii_processed"),
    "SqlAttribute": ("name", "description", "certified", "pii_processed"),
    "CustomAnalysis": ("name", "description"),
    "PqlAnalysis": ("name", "description"),
    "Tag": ("name", "created", "created_by"),
    "Rule": ("name", "search_term", "filters", "created_by"),
    "Zone": ("name",),
}
_LINK_PROPERTIES = {
    "TAGGED": ("tagged", "tagged_by", "rule_id"),
    "APPLIES": ("position",),
}
_PARENT = {"Schema": "database_id", "Table": "schema_id", "Column": "table_id"}


def _view(
    nodes: dict[str, list[Row]], links: dict[str, list[tuple[str, str, Row]]]
) -> Graph:
    graph = Graph()
    keys: dict[str, str] = {}
    for kind, names in _NODE_PROPERTIES.items():
        graph.nodes[kind] = {}
        for row in nodes.get(kind, []):
            if kind == "Sql":
                key = statement_key(row["sql_full_query"])
            elif kind in _PARENT:
                key = f"{keys.get(row.get(_PARENT[kind]), '?')}.{row['name']}"
            else:
                key = str(row["name"])
            keys[row["id"]] = key
            graph.nodes[kind][row["id"]] = {name: row.get(name) for name in names}
            graph.identities.append((kind, key, row["id"]))
    for kind, found in links.items():
        graph.links[kind] = [
            (
                source,
                target,
                {name: props.get(name) for name in _LINK_PROPERTIES.get(kind, ())},
            )
            for source, target, props in found
        ]
    return graph


def _scoped(column: Any) -> Any:
    from sqlalchemy import func

    return func.lower(column).like(f"{PREFIX}%")


def clean_rondb() -> None:
    """Delete what a run of the scenario leaves on RonDB, ``PII`` included:
    the tag is created on demand, so one left by another test would be on the
    RonDB side only."""
    from sqlalchemy import delete

    from auto_ontology.dal import schema as s
    from auto_ontology.dal.session import store
    from auto_ontology.store.graph_schema import md5_hex

    store().query_write(
        delete(s.catalog_database).where(_scoped(s.catalog_database.c.name))
    )
    store().query_write(
        delete(s.sql_query).where(
            s.sql_query.c.sql_hash.in_([md5_hex(text) for text in STATEMENTS])
        )
    )
    for table in (
        s.term,
        s.column_attribute,
        s.sql_attribute,
        s.custom_analysis,
        s.pql_analysis,
        s.rule,
        s.zone,
    ):
        store().query_write(delete(table).where(_scoped(table.c.name)))
    store().query_write(
        delete(s.tag).where(_scoped(s.tag.c.name) | (s.tag.c.name_key == "pii"))
    )


def _rondb_graph() -> Graph:
    """DIRECT TABLE READ of what the scenario made on RonDB."""
    from sqlalchemy import select

    from auto_ontology.dal import schema as s
    from auto_ontology.dal_graph.tests.differential import _rows, _where_in
    from auto_ontology.store.graph_schema import md5_hex

    databases = _rows(
        select(s.catalog_database).where(_scoped(s.catalog_database.c.name))
    )
    schemas = _where_in(s.catalog_schema, "database_id", [r["id"] for r in databases])
    tables = _where_in(s.catalog_table, "schema_id", [r["id"] for r in schemas])
    columns = _where_in(s.catalog_column, "table_id", [r["id"] for r in tables])
    sqls = _where_in(s.sql_query, "sql_hash", [md5_hex(text) for text in STATEMENTS])

    def named(table: Any) -> list[Row]:
        return _rows(select(table).where(_scoped(table.c.name)))

    terms = named(s.term)
    column_attributes = named(s.column_attribute)
    sql_attributes = named(s.sql_attribute)
    tags = _rows(
        select(s.tag).where(_scoped(s.tag.c.name) | (s.tag.c.name_key == "pii"))
    )
    rules = named(s.rule)
    zones = named(s.zone)

    def ids(rows: list[Row]) -> list[str]:
        return [row["id"] for row in rows]

    def pairs(table: Any, source: str, target: str, sources: Sequence[str]) -> list:
        return [
            (row.pop(source), row.pop(target), row)
            for row in _where_in(table, source, sources)
        ]

    in_scope = {
        *ids(terms),
        *ids(tables),
        *ids(columns),
        *ids(column_attributes),
        *ids(sql_attributes),
    }
    tagged = []
    for row in _where_in(s.tag_target, "tag_id", ids(tags)):
        target = next(
            (
                row[name]
                for name in (
                    "term_id",
                    "table_id",
                    "column_id",
                    "column_attribute_id",
                    "sql_attribute_id",
                )
                if row[name]
            ),
            None,
        )
        if target in in_scope:
            tagged.append((target, row["tag_id"], row))
    zone_of = [
        (row["zone_id"], row["database_id"] or row["schema_id"] or row["table_id"], {})
        for row in _where_in(s.zone_target, "zone_id", ids(zones))
    ]
    return _view(
        {
            "Database": databases,
            "Schema": schemas,
            "Table": tables,
            "Column": columns,
            "Sql": sqls,
            "Term": terms,
            "ColumnAttribute": column_attributes,
            "SqlAttribute": sql_attributes,
            "CustomAnalysis": named(s.custom_analysis),
            "PqlAnalysis": named(s.pql_analysis),
            "Tag": tags,
            "Rule": rules,
            "Zone": zones,
        },
        {
            "CONTAINS": [
                *((r["database_id"], r["id"], {}) for r in schemas),
                *((r["schema_id"], r["id"], {}) for r in tables),
                *((r["table_id"], r["id"], {}) for r in columns),
            ],
            "REPRESENTS": pairs(s.table__term, "table_id", "term_id", ids(tables)),
            "HAS_ATTRIBUTE": pairs(
                s.column__has_attribute, "column_id", "attribute_id", ids(columns)
            ),
            "PROPERTY_OF": pairs(
                s.column_attribute__term,
                "attribute_id",
                "term_id",
                ids(column_attributes),
            ),
            "SQL_PROPERTY_OF": pairs(
                s.sql_attribute__term, "attribute_id", "term_id", ids(sql_attributes)
            ),
            "HAS_SQL": pairs(
                s.sql_attribute__sql,
                "attribute_id",
                "sql_query_id",
                ids(sql_attributes),
            ),
            "SQL": pairs(s.sql_query__column, "sql_query_id", "column_id", ids(sqls)),
            "TAGGED": tagged,
            "APPLIES": pairs(s.rule__tag, "rule_id", "tag_id", ids(rules)),
            "ZONE_OF": zone_of,
        },
    )


#: ``(relationship type, source label, target label)`` to the view's kind.
_RELATIONSHIPS: dict[tuple[str, str, str], str] = {
    ("CONTAINS", "Database", "Schema"): "CONTAINS",
    ("CONTAINS", "Schema", "Table"): "CONTAINS",
    ("CONTAINS", "Table", "Column"): "CONTAINS",
    ("REPRESENTS", "Table", "Term"): "REPRESENTS",
    ("HAS_ATTRIBUTE", "Column", "ColumnAttribute"): "HAS_ATTRIBUTE",
    ("PROPERTY_OF", "ColumnAttribute", "Term"): "PROPERTY_OF",
    ("PROPERTY_OF", "SqlAttribute", "Term"): "SQL_PROPERTY_OF",
    ("HAS_SQL", "SqlAttribute", "Sql"): "HAS_SQL",
    ("SQL", "Sql", "Column"): "SQL",
    ("APPLIES", "Rule", "Tag"): "APPLIES",
    ("ZONE_OF", "Zone", "Database"): "ZONE_OF",
    ("ZONE_OF", "Zone", "Schema"): "ZONE_OF",
    ("ZONE_OF", "Zone", "Table"): "ZONE_OF",
    **{
        ("TAGGED", label, "Tag"): "TAGGED"
        for label in ("Term", "Table", "Column", "ColumnAttribute", "SqlAttribute")
    },
}


def _relate_graph() -> Graph:
    """Every node and relationship of the bound graph, without provenance;
    anything the scenario has no kind for is ``UNEXPECTED``."""
    from auto_ontology.store import cypher, graph_schema

    nodes: dict[str, list[Row]] = {}
    unexpected: dict[str, Row] = {}
    for row in cypher.read(
        "MATCH (n) WHERE NOT n:Ontology RETURN labels(n)[0] AS label, properties(n) AS p"
    ):
        label, props = row["label"], row["p"]
        if label not in _NODE_PROPERTIES:
            unexpected[f"{label}:{props.get('id')}"] = {}
            continue
        if label in graph_schema.MODELS:
            props = {**props, **graph_schema.node(label).row(props)}
        nodes.setdefault(label, []).append(props)

    links: dict[str, list[tuple[str, str, Row]]] = {
        kind: [] for kind in set(_RELATIONSHIPS.values())
    }
    strays: list[tuple[str, str, Row]] = []
    for row in cypher.read(
        "MATCH (a)-[r]->(b)\n"
        "RETURN type(r) AS type, labels(a)[0] AS a, labels(b)[0] AS b,\n"
        "  a.id AS source, b.id AS target, properties(r) AS p"
    ):
        kind = _RELATIONSHIPS.get((row["type"], row["a"], row["b"]))
        if kind is None:
            strays.append((row["source"], row["target"], {"type": row["type"]}))
            continue
        links[kind].append((row["source"], row["target"], row["p"]))

    graph = _view(nodes, links)
    if unexpected:
        graph.nodes["UNEXPECTED"] = unexpected
    if strays:
        graph.links["UNEXPECTED"] = strays
    return graph


class ReplayGate(ProvenanceGate):
    """The provenance gate, knowing that a label can change hands.

    The gate knows a relationship by its type and its two ends. When one rule
    stops matching an object and another still does, the replay deletes the
    first rule's ``TAGGED`` and creates the second's between the same two
    nodes in one operation (``reapply_rules`` says why): a new label, as the
    new row is on RonDB. The gate reads that as one relationship whose
    ``gen`` changed. This accepts exactly that, and only when the label now
    carries another ``rule_id`` and its whole stamp is the operation's, by
    the new rule.
    """

    def check(self, operation: str, started: datetime) -> list[str]:
        before = dict(self._seen)
        found = super().check(operation, started)
        return [
            line
            for line in found
            if not self._changed_hands(line, before, operation, started)
        ]

    def _changed_hands(
        self, line: str, before: dict[str, Row], operation: str, started: datetime
    ) -> bool:
        key, separator, _ = line.partition(" gen went from ")
        if not separator or "-[TAGGED]->" not in key:
            return False
        now, was = self._seen.get(key), before.get(key)
        if now is None or was is None or now.get("rule_id") == was.get("rule_id"):
            return False
        return (
            now["gen"] == operation
            and now["at"] >= started
            and now["src"] == "rule"
            and now["src_ref"] == now.get("rule_id")
        )


def rondb() -> SearchImplementation:
    from auto_ontology.dal import pii, rules, search, tags
    from auto_ontology.dal.session import write_transaction

    return SearchImplementation(
        name="rondb",
        search=search,
        tags=tags,
        pii=pii,
        rules=rules,
        transaction=write_transaction,
        person=contextlib.nullcontext,
        read_graph=_rondb_graph,
        overlay=RondbSearchOverlay(),
    )


def relate() -> SearchImplementation:
    from auto_ontology.dal_graph import pii, rules, search, tags
    from auto_ontology.store import provenance
    from auto_ontology.store.context import graph_transaction

    return SearchImplementation(
        name="relate",
        search=search,
        tags=tags,
        pii=pii,
        rules=rules,
        transaction=graph_transaction,
        person=lambda: provenance.source(provenance.Source.PERSON),
        read_graph=_relate_graph,
        overlay=RelateSearchOverlay(),
        gate=ReplayGate(),
    )


# ---------------------------------------------------------------------------
# The steps
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Step:
    name: str
    run: Callable[[SearchImplementation], Any]
    #: A step that must raise on both.
    fails: bool = False


STEPS: list[Step] = []


def step(name: str, *, fails: bool = False) -> Callable[[Callable], Callable]:
    def register(run: Callable) -> Callable:
        assert all(known.name != name for known in STEPS), name
        STEPS.append(Step(name, run, fails))
        return run

    return register


def _create_rule(
    impl: SearchImplementation,
    name: str,
    search_term: str,
    filters: dict[str, Any],
    tags: list[str],
) -> dict[str, Any]:
    """``POST /rules`` as its route composes it: the capped search the dialog
    showed, then the rule and its labels in one transaction."""
    from auto_ontology.server.rules import service

    tag_ids = [impl.ids[tag] for tag in tags]
    with impl.routed():
        targets = service.find_targets(
            search_term=search_term, text_match_option="contains", filters=filters
        )
        with impl.person(), impl.transaction():
            rule_id = impl.rules.create_rule(
                name=name,
                search_term=search_term,
                text_match_option="contains",
                filters=filters,
                tags=tag_ids,
                created_by="alice",
            )
            labelled = service.label_targets(
                rule_id=rule_id, tag_ids=tag_ids, targets=targets
            )
    impl.ids[name] = rule_id
    return {"matched": len(targets), "labelled": labelled}


def _replay(impl: SearchImplementation) -> Any:
    """The ingest pass: every scenario rule's removals, then its applications,
    through the uncapped match."""
    from auto_ontology.server.rules import service

    with impl.routed():
        return service.reapply_rules()


@step("seed.catalog_and_semantics")
def _(impl: SearchImplementation) -> Any:
    _seed(impl.overlay, impl.ids)


@step("tags.create")
def _(impl: SearchImplementation) -> Any:
    t = impl.tags
    with impl.person():
        impl.ids["qk Finance"] = t.create_tag(name="qk Finance", created_by="alice")[
            "id"
        ]
        impl.ids["qk Restricted"] = t.create_tag(name="qk Restricted")["id"]
    impl.ids["PII"] = t.get_or_create_tag(name=t.PII_TAG_NAME)["id"]


@step("tags.attach_by_hand")
def _(impl: SearchImplementation) -> Any:
    t, ids = impl.tags, impl.ids
    labels = (
        ("qk Finance", t.TARGET_TABLE, "qk_shop.public.qk_orders"),
        ("qk Finance", t.TARGET_COLUMN, "qk_shop.public.qk_orders.qk_total_amount"),
        ("qk Finance", t.TARGET_SQL_ATTRIBUTE, "qk revenue sum"),
        ("qk Restricted", t.TARGET_TERM, "qk Customer"),
        ("qk Restricted", t.TARGET_COLUMN_ATTRIBUTE, "qk customer email"),
        ("qk Restricted", t.TARGET_COLUMN, "qk_shop.public.qk_customers.qk_email"),
    )
    with impl.person():
        return [
            t.attach_tag(
                tag_id=ids[tag], kind=kind, item_id=ids[item], tagged_by="alice"
            )
            for tag, kind, item in labels
        ]


@step("zones.seed")
def _(impl: SearchImplementation) -> Any:
    """A zone over a schema: search reads no zone, so nothing it answers
    changes."""
    impl.ids["qk sales zone"] = impl.overlay.zone(
        "qk sales zone", "schema", impl.ids["qk_shop.qk_sales"]
    )


@step("rules.create.money")
def _(impl: SearchImplementation) -> Any:
    return _create_rule(
        impl, "qk money", "qk amount", {"description": True}, ["qk Finance"]
    )


@step("rules.create.pii_sweep")
def _(impl: SearchImplementation) -> Any:
    created = _create_rule(
        impl, "qk pii sweep", "qk_email", {"objects": ["Column"]}, ["PII"]
    )
    return [created, impl.pii.tag_attributes_of_tagged_columns(impl.ids["PII"])]


@step("rules.create.views_of_the_shop")
def _(impl: SearchImplementation) -> Any:
    return _create_rule(
        impl,
        "qk views",
        "qk",
        {"objects": ["View"], "data": [impl.ids["qk_shop"]]},
        ["qk Restricted"],
    )


@step("rules.create.what_finance_labels")
def _(impl: SearchImplementation) -> Any:
    return _create_rule(
        impl,
        "qk finance follows",
        "qk",
        {"objects": ["Column", "Table"], "tags": [impl.ids["qk Finance"]]},
        ["qk Restricted"],
    )


@step("rules.create.aliases")
def _(impl: SearchImplementation) -> Any:
    return [
        _create_rule(
            impl, "qk sale aliases", "qk sale", {"objects": ["Term"]}, ["qk Finance"]
        ),
        _create_rule(
            impl,
            "qk no aliases",
            "qk sale",
            {"objects": ["Term"], "synonyms": False},
            ["qk Restricted"],
        ),
    ]


@step("rules.replay")
def _(impl: SearchImplementation) -> Any:
    return _replay(impl)


@step("rules.replay.settled")
def _(impl: SearchImplementation) -> Any:
    return _replay(impl)


@step("catalog.widen")
def _(impl: SearchImplementation) -> Any:
    """A table with more matching columns than a page holds, and a column
    that matches the money rule."""
    ids, overlay = impl.ids, impl.overlay
    schema = "qk_shop.qk_sales"
    ids[f"{schema}.qk_wide"] = overlay.table_with(
        ids[schema], "qk_wide", "base table", None
    )
    for position in range(WIDE):
        name = f"qk_wide_sale_c{position:03d}"
        ids[f"{schema}.qk_wide.{name}"] = overlay.column(
            ids[f"{schema}.qk_wide"], name, {}
        )
    ids[f"{schema}.qk_wide.qk_net_amount"] = overlay.column(
        ids[f"{schema}.qk_wide"], "qk_net_amount", {}
    )


@step("rules.create.past_the_cap")
def _(impl: SearchImplementation) -> Any:
    return _create_rule(
        impl, "qk wide", "qk_wide_sale_c", {"objects": ["Column"]}, ["qk Finance"]
    )


@step("rules.replay.past_the_cap")
def _(impl: SearchImplementation) -> Any:
    return _replay(impl)


@step("catalog.rename_out_of_the_pii_sweep")
def _(impl: SearchImplementation) -> Any:
    impl.overlay.rename(
        "Column", impl.ids["qk_shop.public.qk_customers.qk_email"], "qk_mail"
    )


@step("rules.replay.takes_pii_back")
def _(impl: SearchImplementation) -> Any:
    return _replay(impl)


@step("rules.create.shared_label")
def _(impl: SearchImplementation) -> Any:
    return [
        _create_rule(
            impl,
            "qk a owner",
            "qk_order_id",
            {"objects": ["Column"]},
            ["qk Restricted"],
        ),
        _create_rule(
            impl, "qk b other", "qk_order", {"objects": ["Column"]}, ["qk Restricted"]
        ),
    ]


@step("catalog.rename_out_of_the_owner")
def _(impl: SearchImplementation) -> Any:
    impl.overlay.rename(
        "Column", impl.ids["qk_shop.public.qk_orders.qk_order_id"], "qk_order_ref"
    )


@step("rules.replay.label_changes_hands")
def _(impl: SearchImplementation) -> Any:
    return _replay(impl)


@step("tags.detach_a_rule_label")
def _(impl: SearchImplementation) -> Any:
    t = impl.tags
    with impl.person():
        return t.detach_tag(
            tag_id=impl.ids["qk Finance"],
            kind=t.TARGET_COLUMN,
            item_id=impl.ids["qk_shop.qk_sales.qk_wide.qk_wide_sale_c000"],
        )


@step("rules.replay.puts_it_back")
def _(impl: SearchImplementation) -> Any:
    return _replay(impl)


@step("tags.replay_halves_with_ids_that_name_nothing")
def _(impl: SearchImplementation) -> Any:
    t, ids = impl.tags, impl.ids
    rule = ids["qk money"]
    column = ids["qk_shop.public.qk_orders.qk_rateX"]
    return {
        "applied": t.apply_labels_now_matched(
            rule_id=rule,
            tag_ids=[ids["qk Finance"], MISSING, ids["qk Finance"]],
            targets={t.TARGET_COLUMN: {column, MISSING}, t.TARGET_TERM: {MISSING}},
        ),
        "no tags": t.apply_labels_now_matched(
            rule_id=rule, tag_ids=[], targets={t.TARGET_COLUMN: {column}}
        ),
        "kept": t.remove_labels_no_longer_matched(
            rule_id=ids["qk wide"],
            targets={
                t.TARGET_COLUMN: {
                    ids[f"qk_shop.qk_sales.qk_wide.qk_wide_sale_c{n:03d}"]
                    for n in range(WIDE)
                }
            },
        ),
    }


@step("rules.replay.takes_back_what_no_search_matched")
def _(impl: SearchImplementation) -> Any:
    return _replay(impl)


@step("tags.apply.unknown_kind", fails=True)
def _(impl: SearchImplementation) -> Any:
    t, ids = impl.tags, impl.ids
    return t.apply_labels_now_matched(
        rule_id=ids["qk money"],
        tag_ids=[ids["qk Finance"]],
        targets={
            t.TARGET_COLUMN: {ids["qk_shop.qk_sales.qk_targets.qk_target_amount"]},
            "schema": {ids["qk_shop.qk_sales"]},
        },
    )


@step("tags.remove.unknown_kind", fails=True)
def _(impl: SearchImplementation) -> Any:
    return impl.tags.remove_labels_no_longer_matched(
        rule_id=impl.ids["qk money"], targets={"database": set()}
    )


@step("tags.remove.everything_of_a_rule")
def _(impl: SearchImplementation) -> Any:
    return impl.tags.remove_labels_no_longer_matched(
        rule_id=impl.ids["qk views"], targets={}
    )


@step("rules.delete")
def _(impl: SearchImplementation) -> Any:
    return impl.rules.delete_rule(impl.ids["qk wide"])


@step("rules.replay.after_delete")
def _(impl: SearchImplementation) -> Any:
    return _replay(impl)


# ---------------------------------------------------------------------------
# The public reads after a step
# ---------------------------------------------------------------------------

#: The search service's requests: ``(search term, objects, description,
#: synonyms, tags, data)``. A tag or data entry is a name in ``ids``, or the
#: ``(blanks)`` sentinel, or :data:`MISSING`.
REQUESTS: tuple[tuple[str, list[str] | None, bool, bool, list[str], list[str]], ...] = (
    ("qk", None, False, True, [], []),
    ("qk", None, True, False, [], []),
    ("qk order", None, True, True, [], []),
    ("QK-Order", ["Term"], False, True, [], []),
    ("qk unit", None, False, True, [], []),
    ("qk unit", None, False, False, [], []),
    ("qk unit", None, True, True, [], []),
    ("qk sale", ["Term"], False, True, [], []),
    ("qk sale", None, False, True, [], []),
    ("qk sale", None, False, False, [], []),
    ("qk earns", None, True, True, [], []),
    ("qk sale", ["Term"], True, True, ["qk Finance"], []),
    ("qk_rate_", None, False, True, [], []),
    ("qk_GRÖ", None, False, True, [], []),
    ("größe", ["Column"], True, True, [], []),
    ("qk", ["Table"], False, True, [], []),
    ("qk", ["View"], False, True, [], []),
    ("qk", ["Table", "View"], True, True, [], []),
    ("qk", None, False, True, ["qk Finance"], []),
    ("qk", None, False, True, ["qk Finance", "qk Restricted"], []),
    ("qk", None, False, True, ["(blanks)"], []),
    ("qk", None, False, True, ["qk Finance", "(blanks)"], []),
    ("qk", None, False, True, [MISSING], []),
    ("qk", None, False, True, [], ["qk_shop"]),
    ("qk", None, False, True, [], ["qk_shop.public"]),
    ("qk", None, True, True, [], ["qk_archive", "qk_shop.qk_sales"]),
    ("qk", None, False, True, [], ["qk_shop.public.qk_orders"]),
    ("qk order", ["Term", "Column"], False, True, [], ["qk_shop"]),
    ("qk", ["Column", "Table"], False, True, ["qk Finance"], ["qk_shop"]),
    ("qk paid", None, True, True, [], []),
    ("qk paid", None, False, True, [], []),
    ("qk", ["Tag"], True, True, [], []),
    ("qk", ["CustomAnalysis", "PqlAnalysis", "Database", "Schema"], True, True, [], []),
    ("qk amount", ["ColumnAttribute", "SqlAttribute"], True, True, [], []),
    ("qk email", ["ColumnAttribute", "SqlAttribute"], False, True, ["(blanks)"], []),
    ("qk_wide", ["Column"], False, True, [], []),
)


def _resolved(impl: SearchImplementation, names: list[str]) -> list[str]:
    return [impl.ids.get(name, name) for name in names]


def _text_match(row: Row, tokens: list[str], include_description: bool) -> bool:
    name = (row["name"] or "").lower()
    if all(token in name for token in tokens):
        return True
    description = row.get("description")
    return (
        include_description
        and row["label"] != "Tag"
        and description is not None
        and all(token in description.lower() for token in tokens)
    )


def _dal_hits(
    rows: list[Row],
    *,
    tokens: list[str],
    synonym_tokens: list[str],
    include_description: bool,
    synonym_limit: int | None,
) -> dict[str, Any]:
    """:func:`fetch_global_search`'s rows held to its promise: the ranked
    hits first, in rank order with the id breaking ties, then the Terms
    reached only by a synonym, ranked only under a *synonym_limit*."""
    from auto_ontology.dal.search import synonym_matches_tokens

    def alias_only(row: Row) -> bool:
        return row["label"] == "Term" and not _text_match(
            row, tokens, include_description
        )

    def rank(row: Row) -> tuple[int, int, str]:
        name = (row["name"] or "").lower()
        if all(token in name for token in tokens):
            bucket = 0
        elif any(
            synonym_matches_tokens(synonym, synonym_tokens)
            for synonym in row["synonyms"]
        ):
            bucket = 1
        else:
            bucket = 2
        return bucket, len(name), name

    parts = [alias_only(row) for row in rows]
    if parts != sorted(parts):
        raise OrderError("fetch_global_search: a synonym-only Term before a hit")
    hits = [row for row in rows if not alias_only(row)]
    aliases = [row for row in rows if alias_only(row)]
    return {
        "hits": ordered(
            hits, key=rank, tie=lambda row: row["id"], what="fetch_global_search"
        ),
        "aliases": aliases
        if synonym_limit is None
        else ordered(
            aliases, key=rank, tie=lambda row: row["id"], what="synonym branch"
        ),
    }


#: Direct calls of the store's functions with the arguments the service never
#: passes: a small cap, a synonym cap, and the caps the chat's catalog uses.
DIRECT: tuple[tuple[str, set[str], dict[str, Any]], ...] = (
    ("qk", {"Column", "Table", "View"}, {"limit": 5}),
    ("qk order", {"Term", "Table"}, {"limit": 3, "synonym_limit": 1}),
    ("qk sale", {"Term"}, {"limit": 1, "synonym_limit": None}),
    ("qk_wide", {"Column"}, {"limit": 200}),
)


def read_public(impl: SearchImplementation) -> dict[str, Any]:
    """Every read of the search group, on what the scenario made."""
    from auto_ontology.server.search import service
    from auto_ontology.server.search.service import rank_key

    out: dict[str, Any] = {}
    with impl.routed():
        for term, objects, described, synonyms, tags, data in REQUESTS:
            request = {
                "search_term": term,
                "text_match_option": "contains",
                "objects": objects,
                "include_description": described,
                "include_synonyms": synonyms,
                "tags": _resolved(impl, tags),
                "data": _resolved(impl, data),
            }
            key = f"{term}|{objects}|{described}|{synonyms}|{tags}|{data}"
            found = service.global_search(**request)
            out[f"global_search[{key}]"] = {
                "count": found["count"],
                "data": ordered(
                    found["data"], key=rank_key(term), what="global_search"
                ),
            }
            out[f"global_search_count[{key}]"] = service.global_search_count(**request)
            out[f"match_ids[{key}]"] = service.match_ids(**request)

    s = impl.search
    for term, types, caps in DIRECT:
        tokens = s.search_tokens(term)
        synonym_tokens = s.synonym_word_tokens(term)
        rows = s.fetch_global_search(
            tokens,
            types,
            include_description=True,
            synonym_tokens=synonym_tokens,
            **caps,
        )
        out[f"fetch_global_search[{term}|{sorted(types)}|{caps}]"] = _dal_hits(
            rows,
            tokens=tokens,
            synonym_tokens=synonym_tokens,
            include_description=True,
            synonym_limit=caps.get("synonym_limit"),
        )
    every = set(s.SEARCH_OBJECT_TYPES)
    out["fetch_global_search[no tokens]"] = s.fetch_global_search(
        [], every, include_description=True
    )
    out["count_global_search[no types]"] = s.count_global_search(
        ["qk"], set(), include_description=True
    )
    out["matching_ids[no tokens]"] = s.matching_ids([], every, include_description=True)
    out["matching_ids[an unknown type]"] = s.matching_ids(
        ["qk"], {"Nothing"}, include_description=False
    )
    return out
