# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The governance group's scenario: tags, PII and rules on both stores.

A small catalog (``gov_shop``: customers and orders, and an archive schema)
with terms, attributes and statements hung on it as the other groups would,
then everything the governance group does to it: tags created, renamed,
attached to each of the five kinds and taken off; the PII classifier's tag and
its propagation onto attributes, value profiles withheld, untagging and
realigning; rules created, applied, renamed and deleted with and without
their labels; transactions that roll back and nest.

:class:`Governance` is one store's implementation of the group, as the
scenario drives it. After every step :func:`read_public` asks each public read
of the group what it answers, under the order the read promises.
"""

from __future__ import annotations

import contextlib
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from types import ModuleType
from typing import Any

from auto_ontology.dal_graph.tests.differential import (
    ProvenanceGate,
    RelateOverlay,
    RondbOverlay,
    Row,
    statement_key,
)
from dev_tools.fixtures.write_golden.normalise import OrderError, exact, ordered
from dev_tools.fixtures.write_golden.observer import Graph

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


@dataclass
class Governance:
    """One store's implementation of the governance group."""

    name: str
    tags: ModuleType
    pii: ModuleType
    rules: ModuleType
    transaction: Callable[[], contextlib.AbstractContextManager[None]]
    #: The block a model's writes run in: its provenance on relate.
    model: Callable[[str], contextlib.AbstractContextManager[None]]
    read_graph: Callable[[], Graph]
    overlay: Any
    #: Ids by name: what the seed made, and what the steps created.
    ids: dict[str, str] = field(default_factory=dict)
    gate: ProvenanceGate | None = None


def _seed(overlay: Any, ids: dict[str, str]) -> None:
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


# ---------------------------------------------------------------------------
# RonDB
# ---------------------------------------------------------------------------


class RondbGovernanceOverlay(RondbOverlay):
    """The other groups' rows on RonDB."""

    def _link(self, table: Any, **values: str) -> None:
        from auto_ontology.dal.session import store

        store().query_write(table.insert().values(**values))

    def database(self, name: str) -> str:
        from auto_ontology.dal import schema as s

        return self._insert(s.catalog_database, {"name": name})

    def schema(self, database_id: str, name: str) -> str:
        from auto_ontology.dal import schema as s

        return self._insert(
            s.catalog_schema, {"database_id": database_id, "name": name}
        )

    def table(self, schema_id: str, name: str) -> str:
        from auto_ontology.dal import schema as s

        return self._insert(s.catalog_table, {"schema_id": schema_id, "name": name})

    def column(self, table_id: str, name: str, profile: Row) -> str:
        from auto_ontology.dal import schema as s

        inline = {k: v for k, v in profile.items() if k != "distinct_values"}
        column_id = self._insert(
            s.catalog_column, {"table_id": table_id, "name": name, **inline}
        )
        if "distinct_values" in profile:
            self._link(
                s.catalog_column_values,
                column_id=column_id,
                distinct_values=profile["distinct_values"],
            )
        return column_id

    def sql(self, text: str, column_ids: Sequence[str]) -> str:
        from auto_ontology.dal import schema as s

        sql_id = self._insert(s.sql_query, {"sql_full_query": text})
        for column_id in column_ids:
            self._link(s.sql_query__column, sql_query_id=sql_id, column_id=column_id)
        return sql_id

    def column_attribute(self, name: str, term_id: str | None, column_id: str) -> str:
        from auto_ontology.dal import schema as s

        attribute_id = self._insert(
            s.column_attribute,
            {
                "name": name,
                "source_column": name,
                "term_name": name,
                "table_id": "",
                "pii_processed": False,
            },
        )
        if term_id is not None:
            self._link(
                s.column_attribute__term, attribute_id=attribute_id, term_id=term_id
            )
        self._link(
            s.column__has_attribute, column_id=column_id, attribute_id=attribute_id
        )
        return attribute_id

    def statement_attribute(self, name: str, term_id: str | None, sql_id: str) -> str:
        from auto_ontology.dal import schema as s

        attribute_id = self._insert(
            s.sql_attribute, {"name": name, "source": "sql", "pii_processed": False}
        )
        self._link(s.sql_attribute__sql, attribute_id=attribute_id, sql_query_id=sql_id)
        if term_id is not None:
            self._link(
                s.sql_attribute__term, attribute_id=attribute_id, term_id=term_id
            )
        return attribute_id


def _scoped_tags() -> Any:
    from sqlalchemy import func, or_

    from auto_ontology.dal import schema as s

    return or_(func.lower(s.tag.c.name).like("gov%"), s.tag.c.name_key == "pii")


def clean_rondb() -> None:
    """Delete what a run of the scenario leaves on RonDB, ``PII`` included:
    the tag is created on demand, so one left by another test would be on the
    RonDB side only."""
    from sqlalchemy import delete, func

    from auto_ontology.dal import schema as s
    from auto_ontology.dal.session import store
    from auto_ontology.store.graph_schema import md5_hex

    store().query_write(
        delete(s.catalog_database).where(s.catalog_database.c.name == DATABASE)
    )
    store().query_write(
        delete(s.sql_query).where(
            s.sql_query.c.sql_hash.in_([md5_hex(text) for text in STATEMENTS])
        )
    )
    for table, names in (
        (s.term, TERMS),
        (s.column_attribute, tuple(COLUMN_ATTRIBUTES)),
        (s.sql_attribute, tuple(SQL_ATTRIBUTES)),
    ):
        store().query_write(delete(table).where(table.c.name.in_(names)))
    store().query_write(delete(s.rule).where(func.lower(s.rule.c.name).like("gov%")))
    store().query_write(delete(s.tag).where(_scoped_tags()))


def _rondb_graph() -> Graph:
    """DIRECT TABLE READ of what the scenario made on RonDB."""
    from sqlalchemy import func, select

    from auto_ontology.dal import schema as s
    from auto_ontology.dal_graph.tests.differential import _rows, _where_in
    from auto_ontology.store.graph_schema import md5_hex

    databases = _rows(
        select(s.catalog_database).where(s.catalog_database.c.name == DATABASE)
    )
    schemas = _where_in(s.catalog_schema, "database_id", [r["id"] for r in databases])
    tables = _where_in(s.catalog_table, "schema_id", [r["id"] for r in schemas])
    columns = _where_in(s.catalog_column, "table_id", [r["id"] for r in tables])
    column_ids = [r["id"] for r in columns]
    values = {
        r["column_id"]: r["distinct_values"]
        for r in _where_in(s.catalog_column_values, "column_id", column_ids)
    }
    for column in columns:
        column["distinct_values"] = values.get(column["id"])
    sqls = _where_in(s.sql_query, "sql_hash", [md5_hex(text) for text in STATEMENTS])
    terms = _where_in(s.term, "name", TERMS)
    column_attributes = _where_in(s.column_attribute, "name", list(COLUMN_ATTRIBUTES))
    sql_attributes = _where_in(s.sql_attribute, "name", list(SQL_ATTRIBUTES))
    tags = _rows(select(s.tag).where(_scoped_tags()))
    rules = _rows(select(s.rule).where(func.lower(s.rule.c.name).like("gov%")))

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
        *column_ids,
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
    return _graph(
        {
            "Database": databases,
            "Schema": schemas,
            "Table": tables,
            "Column": columns,
            "Sql": sqls,
            "Term": terms,
            "ColumnAttribute": column_attributes,
            "SqlAttribute": sql_attributes,
            "Tag": tags,
            "Rule": rules,
        },
        {
            "CONTAINS": [
                *((r["database_id"], r["id"], {}) for r in schemas),
                *((r["schema_id"], r["id"], {}) for r in tables),
                *((r["table_id"], r["id"], {}) for r in columns),
            ],
            "HAS_ATTRIBUTE": pairs(
                s.column__has_attribute, "column_id", "attribute_id", column_ids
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
        },
    )


def rondb() -> Governance:
    from auto_ontology.dal import pii, rules, tags
    from auto_ontology.dal.session import write_transaction

    return Governance(
        name="rondb",
        tags=tags,
        pii=pii,
        rules=rules,
        transaction=write_transaction,
        model=lambda name: contextlib.nullcontext(),
        read_graph=_rondb_graph,
        overlay=RondbGovernanceOverlay(),
    )


# ---------------------------------------------------------------------------
# relate
# ---------------------------------------------------------------------------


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


#: ``(relationship type, source label, target label)`` to the graph view's
#: link kind.
_RELATIONSHIPS: dict[tuple[str, str, str], str] = {
    ("CONTAINS", "Database", "Schema"): "CONTAINS",
    ("CONTAINS", "Schema", "Table"): "CONTAINS",
    ("CONTAINS", "Table", "Column"): "CONTAINS",
    ("HAS_ATTRIBUTE", "Column", "ColumnAttribute"): "HAS_ATTRIBUTE",
    ("PROPERTY_OF", "ColumnAttribute", "Term"): "PROPERTY_OF",
    ("PROPERTY_OF", "SqlAttribute", "Term"): "SQL_PROPERTY_OF",
    ("HAS_SQL", "SqlAttribute", "Sql"): "HAS_SQL",
    ("SQL", "Sql", "Column"): "SQL",
    ("APPLIES", "Rule", "Tag"): "APPLIES",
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
            stored = {**props, **graph_schema.node(label).row(props)}
        else:
            stored = props
        nodes.setdefault(label, []).append(stored)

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

    graph = _graph(nodes, links)
    if unexpected:
        graph.nodes["UNEXPECTED"] = unexpected
    if strays:
        graph.links["UNEXPECTED"] = strays
    return graph


def relate() -> Governance:
    from auto_ontology.dal_graph import pii, rules, tags
    from auto_ontology.store import provenance
    from auto_ontology.store.context import graph_transaction

    return Governance(
        name="relate",
        tags=tags,
        pii=pii,
        rules=rules,
        transaction=graph_transaction,
        model=lambda name: provenance.source(provenance.Source.MODEL, name),
        read_graph=_relate_graph,
        overlay=RelateGovernanceOverlay(),
        gate=ProvenanceGate(),
    )


# ---------------------------------------------------------------------------
# The graph view both readers build
# ---------------------------------------------------------------------------

#: What a node of each kind is compared on.
_NODE_PROPERTIES: dict[str, tuple[str, ...]] = {
    "Database": ("name",),
    "Schema": ("name",),
    "Table": ("name",),
    "Column": (
        "name",
        "pii_processed",
        "sample_values",
        "distinct_values",
        "is_unique",
        "distinct_ratio",
        "format",
    ),
    "Sql": ("sql_full_query",),
    "Term": ("name",),
    "ColumnAttribute": ("name", "pii_processed"),
    "SqlAttribute": ("name", "pii_processed"),
    "Tag": ("name", "created", "modified", "created_by", "modified_by"),
    "Rule": (
        "name",
        "search_term",
        "text_match_option",
        "filters",
        "created",
        "modified",
        "created_by",
        "modified_by",
    ),
}
#: What a link of each kind is compared on; the rest carry nothing.
_LINK_PROPERTIES = {
    "TAGGED": ("tagged", "tagged_by", "rule_id"),
    "APPLIES": ("position",),
}
_PARENT = {"Schema": "database_id", "Table": "schema_id", "Column": "table_id"}


def _graph(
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


# ---------------------------------------------------------------------------
# The steps
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Step:
    name: str
    run: Callable[[Governance], Any]
    #: A step that must raise on both.
    fails: bool = False


STEPS: list[Step] = []


def step(name: str, *, fails: bool = False) -> Callable[[Callable], Callable]:
    def register(run: Callable) -> Callable:
        assert all(known.name != name for known in STEPS), name
        STEPS.append(Step(name, run, fails))
        return run

    return register


@step("seed.catalog_and_semantics")
def _(impl: Governance) -> Any:
    _seed(impl.overlay, impl.ids)


@step("tags.create")
def _(impl: Governance) -> Any:
    finance = impl.tags.create_tag(name="gov Finance", created_by="alice")
    ops = impl.tags.create_tag(name="gov ops")
    impl.ids.update(finance=finance["id"], ops=ops["id"])
    return [finance, ops]


@step("tags.create.taken", fails=True)
def _(impl: Governance) -> Any:
    return impl.tags.create_tag(name="  GOV finance", created_by="bob")


@step("tags.get_or_create")
def _(impl: Governance) -> Any:
    found = impl.tags.get_or_create_tag(name="  gov FINANCE ", created_by="bob")
    made = impl.tags.get_or_create_tag(name=" gov Archive ", created_by="bob")
    impl.ids["archive"] = made["id"]
    return [found, made]


@step("tags.attach")
def _(impl: Governance) -> Any:
    t, ids = impl.tags, impl.ids
    finance = ids["finance"]
    answers = [
        t.attach_tag(tag_id=finance, kind=kind, item_id=ids[item], tagged_by="alice")
        for kind, item in (
            (t.TARGET_TERM, "gov Customer"),
            (t.TARGET_TABLE, "public.orders"),
            (t.TARGET_COLUMN, "public.customers.email"),
            (t.TARGET_COLUMN_ATTRIBUTE, "gov customer email"),
            (t.TARGET_SQL_ATTRIBUTE, "gov email domain"),
        )
    ]
    answers.append(
        t.attach_tag(
            tag_id=ids["ops"], kind=t.TARGET_COLUMN, item_id=ids["public.orders.total"]
        )
    )
    # A second attach, by someone else, changes nothing.
    answers.append(
        t.attach_tag(
            tag_id=finance,
            kind=t.TARGET_TERM,
            item_id=ids["gov Customer"],
            tagged_by="bob",
        )
    )
    answers.append(t.attach_tag(tag_id=finance, kind=t.TARGET_COLUMN, item_id=DEAD))
    answers.append(
        t.attach_tag(tag_id=DEAD, kind=t.TARGET_TABLE, item_id=ids["public.orders"])
    )
    return answers


@step("tags.attach.attribute_of_no_term", fails=True)
def _(impl: Governance) -> Any:
    return impl.tags.attach_tag(
        tag_id=impl.ids["finance"],
        kind=impl.tags.TARGET_SQL_ATTRIBUTE,
        item_id=impl.ids["gov loose total"],
    )


@step("tags.attach.unknown_kind", fails=True)
def _(impl: Governance) -> Any:
    return impl.tags.attach_tag(
        tag_id=impl.ids["finance"], kind="database", item_id=impl.ids["public.orders"]
    )


@step("tags.update")
def _(impl: Governance) -> Any:
    t, finance = impl.tags, impl.ids["finance"]
    return [
        t.update_tag(tag_id=finance, name="gov Money", modified_by="bob"),
        t.update_tag(tag_id=finance, name="GOV MONEY"),
        t.update_tag(tag_id=DEAD, name="gov Nothing", modified_by="bob"),
    ]


@step("tags.update.taken", fails=True)
def _(impl: Governance) -> Any:
    return impl.tags.update_tag(tag_id=impl.ids["archive"], name="gov ops ")


@step("pii.detect")
def _(impl: Governance) -> Any:
    """What PII detection writes: the tag on demand and on the columns it
    decided, stamped as the classifier's; then a person's label on an
    attribute, and the columns marked."""
    t, ids = impl.tags, impl.ids
    columns = [
        ids[path]
        for path in (
            "public.customers.email",
            "public.customers.phone",
            "archive.customers.email",
        )
    ]
    with impl.model(CLASSIFIER):
        pii = t.get_or_create_tag(name=t.PII_TAG_NAME)
        for column_id in columns:
            t.attach_tag(tag_id=pii["id"], kind=t.TARGET_COLUMN, item_id=column_id)
    ids["pii"] = pii["id"]
    t.attach_tag(
        tag_id=pii["id"],
        kind=t.TARGET_COLUMN_ATTRIBUTE,
        item_id=ids["gov archived email"],
        tagged_by="carol",
    )
    marking = [*columns, ids["public.orders.note"]]
    return [
        impl.pii.mark_columns_pii_processed(marking),
        impl.pii.mark_columns_pii_processed(marking),
        impl.pii.mark_columns_pii_processed([]),
    ]


@step("pii.propagate")
def _(impl: Governance) -> Any:
    pii = impl.ids["pii"]
    return [
        impl.pii.tag_attributes_of_tagged_columns(pii),
        impl.pii.tag_attributes_of_tagged_columns(pii),
        impl.pii.tag_attributes_of_tagged_columns(DEAD),
    ]


@step("pii.clear_values")
def _(impl: Governance) -> Any:
    ids = impl.ids
    return [
        impl.pii.clear_values_of_pii_columns(
            [ids["public.customers.phone"], ids["public.orders.total"], ""]
        ),
        impl.pii.clear_values_of_pii_columns(),
        impl.pii.clear_values_of_pii_columns(),
        impl.pii.clear_values_of_pii_columns([]),
    ]


@step("pii.reads")
def _(impl: Governance) -> Any:
    ids = impl.ids
    return {
        "attributes(email, dead)": impl.pii.fetch_attributes_of_pii_columns(
            [ids["public.customers.email"], DEAD]
        ),
        "attributes([])": impl.pii.fetch_attributes_of_pii_columns([]),
        "tagged(note, dead, '')": sorted(
            impl.pii.pii_tagged_column_ids([ids["public.orders.note"], DEAD, ""])
        ),
    }


@step("rules.create")
def _(impl: Governance) -> Any:
    """As the route saves a rule: the rule and its first labels in one
    transaction."""
    ids = impl.ids
    tag_ids = [ids["ops"], ids["finance"]]
    with impl.transaction():
        rule_id = impl.rules.create_rule(
            name="gov Contacts",
            search_term="email",
            text_match_option="contains",
            filters={"objects": ["Column"], "description": True},
            tags=tag_ids,
            created_by="carol",
        )
        applied = impl.tags.attach_tags_by_rule(
            rule_id=rule_id,
            tag_ids=tag_ids,
            targets=[
                ("column", ids["public.customers.email"]),
                ("column", ids["public.customers.phone"]),
                ("table", ids["public.customers"]),
                ("term", ids["gov Customer"]),
            ],
        )
    ids["contacts"] = rule_id
    return {
        "applied": applied,
        "nothing": impl.tags.attach_tags_by_rule(
            rule_id=rule_id, tag_ids=[], targets=[("column", DEAD)]
        ),
    }


@step("rules.create.taken", fails=True)
def _(impl: Governance) -> Any:
    return impl.rules.create_rule(
        name=" GOV contacts",
        search_term="x",
        text_match_option="contains",
        filters={},
        tags=[impl.ids["ops"]],
        created_by="carol",
    )


@step("rules.create.no_tags", fails=True)
def _(impl: Governance) -> Any:
    return impl.rules.create_rule(
        name="gov Empty",
        search_term="x",
        text_match_option="contains",
        filters={},
        tags=[],
        created_by="carol",
    )


@step("rules.create.missing_tag", fails=True)
def _(impl: Governance) -> Any:
    with impl.transaction():
        return impl.rules.create_rule(
            name="gov Ghost",
            search_term="x",
            text_match_option="contains",
            filters={},
            tags=[impl.ids["ops"], DEAD],
            created_by="carol",
        )


@step("rules.pii_sweep")
def _(impl: Governance) -> Any:
    ids = impl.ids
    tag_ids = [ids["pii"], ids["archive"]]
    with impl.transaction():
        rule_id = impl.rules.create_rule(
            name="gov PII sweep",
            search_term="note",
            text_match_option="contains",
            filters={},
            tags=tag_ids,
            created_by="dave",
        )
        applied = impl.tags.attach_tags_by_rule(
            rule_id=rule_id,
            tag_ids=tag_ids,
            targets=[
                ("column", ids["public.orders.note"]),
                ("column", ids["public.customers.email"]),
            ],
        )
    ids["sweep"] = rule_id
    return [applied, impl.pii.tag_attributes_of_tagged_columns(ids["pii"])]


@step("rules.update")
def _(impl: Governance) -> Any:
    r = impl.rules
    return [
        r.update_rule(
            rule_id=impl.ids["contacts"], name="gov Contact points", modified_by="erin"
        ),
        r.update_rule(rule_id=impl.ids["contacts"], name="GOV contact POINTS"),
        r.update_rule(rule_id=DEAD, name="gov Nothing"),
    ]


@step("rules.update.taken", fails=True)
def _(impl: Governance) -> Any:
    return impl.rules.update_rule(rule_id=impl.ids["sweep"], name="gov contact points")


@step("tags.detach")
def _(impl: Governance) -> Any:
    t, ids = impl.tags, impl.ids
    email = ids["public.customers.email"]
    return [
        t.detach_tag(tag_id=ids["finance"], kind=t.TARGET_COLUMN, item_id=email),
        t.detach_tag(tag_id=ids["finance"], kind=t.TARGET_COLUMN, item_id=email),
        t.detach_tag(
            tag_id=ids["ops"], kind=t.TARGET_TABLE, item_id=ids["public.customers"]
        ),
        t.detach_tag(tag_id=DEAD, kind=t.TARGET_TABLE, item_id=DEAD),
    ]


@step("pii.untag_column")
def _(impl: Governance) -> Any:
    """As the tags route takes ``PII`` off a column."""
    t, ids = impl.tags, impl.ids
    phone = ids["public.customers.phone"]
    with impl.transaction():
        remaining = t.detach_tag(tag_id=ids["pii"], kind=t.TARGET_COLUMN, item_id=phone)
        impl.pii.untag_attributes_of_column(phone, ids["pii"])
    return remaining


@step("pii.realign")
def _(impl: Governance) -> Any:
    ids = impl.ids
    return [
        impl.pii.realign_sql_attribute_pii(ids["gov email domain"], ids["pii"]),
        impl.pii.realign_sql_attribute_pii(ids["gov loose total"], None),
        impl.pii.realign_sql_attribute_pii(ids["gov note digest"], DEAD),
    ]


@step("rules.delete.keep_tags")
def _(impl: Governance) -> Any:
    return [
        impl.rules.delete_rule(impl.ids["contacts"], keep_tags=True),
        impl.rules.delete_rule(DEAD, keep_tags=True),
    ]


@step("rules.delete")
def _(impl: Governance) -> Any:
    return [impl.rules.delete_rule(impl.ids["sweep"]), impl.rules.delete_rule(DEAD)]


@step("tags.delete")
def _(impl: Governance) -> Any:
    return [impl.tags.delete_tag(impl.ids["ops"]), impl.tags.delete_tag(DEAD)]


@step("pii.columns_being_deleted")
def _(impl: Governance) -> Any:
    ids = impl.ids
    impl.pii.untag_attributes_of_columns_being_deleted(
        [ids["archive.customers.email"], "", ids["archive.customers.email"]]
    )
    impl.pii.untag_attributes_of_columns_being_deleted([])


@step("transaction.rolled_back", fails=True)
def _(impl: Governance) -> Any:
    t, ids = impl.tags, impl.ids
    with impl.transaction():
        t.attach_tag(
            tag_id=ids["finance"], kind=t.TARGET_TABLE, item_id=ids["archive.customers"]
        )
        t.create_tag(name="gov Temporary")
        raise Abort("the block fails after the writes")


@step("transaction.nested_commits")
def _(impl: Governance) -> Any:
    t, ids = impl.tags, impl.ids
    with impl.transaction():
        nested = t.create_tag(name="gov Nested", created_by="frank")
        with impl.transaction():
            t.attach_tag(
                tag_id=nested["id"], kind=t.TARGET_TERM, item_id=ids["gov Order"]
            )
    ids["nested"] = nested["id"]
    return nested


@step("reads.pages")
def _(impl: Governance) -> Any:
    t, ids = impl.tags, impl.ids
    pages: dict[str, Any] = {}
    for name, read in (
        (
            "list_tags",
            lambda skip, limit: t.list_tags(search="GOV", skip=skip, limit=limit),
        ),
        (
            "list_tag_targets",
            lambda skip, limit: t.list_tag_targets(
                ids["finance"], skip=skip, limit=limit
            ),
        ),
        (
            "list_rules",
            lambda skip, limit: impl.rules.list_rules(
                search="gov", skip=skip, limit=limit
            ),
        ),
    ):
        whole = [row["id"] for row in read(0, None)]
        paged: list[str] = []
        for skip in range(0, len(whole) + 2, 2):
            paged.extend(row["id"] for row in read(skip, 2))
        pages[name] = {
            "pages_are_the_whole": paged == whole,
            "past_the_end": read(1000, None),
        }
    return pages


# ---------------------------------------------------------------------------
# The public reads after a step
# ---------------------------------------------------------------------------


def _lower_name(row: Row) -> str:
    return str(row["name"]).lower()


def _row_id(row: Row) -> str:
    return str(row["id"])


def _listed(
    what: str,
    rows: list[Row],
    count: int,
    fetch: Callable[[int, int], list[Row]],
) -> Any:
    """*rows* held to lowered name then id, after checking the total and that
    the second page of two is the same slice of the list."""
    if count != len(rows):
        raise OrderError(f"{what}: counts {count} rows and lists {len(rows)}")
    if len(rows) >= 2 and [_row_id(r) for r in fetch(1, 2)] != [
        _row_id(r) for r in rows[1:3]
    ]:
        raise OrderError(f"{what}: skip=1 limit=2 is not rows 1 to 2 of the list")
    return ordered(rows, key=_lower_name, tie=_row_id, what=what)


def read_public(impl: Governance, graph: Graph) -> dict[str, Any]:
    """Every public read of the group, on what the scenario made."""
    t, p, r = impl.tags, impl.pii, impl.rules
    out: dict[str, Any] = {}

    out["list_tags(gov)"] = _listed(
        "list_tags",
        t.list_tags(search=" gov "),
        t.count_tags(search="gov"),
        lambda skip, limit: t.list_tags(search="gov", skip=skip, limit=limit),
    )
    out["count_tags(money)"] = t.count_tags(search="MONEY")
    out["get_tag_by_name(pii)"] = t.get_tag_by_name(" pii ")
    tag_ids = sorted(graph.nodes["Tag"])
    out["existing_tag_ids"] = t.existing_tag_ids([*tag_ids, DEAD])
    for tag_id in tag_ids:
        out[f"get_tag[{tag_id}]"] = t.get_tag(tag_id)
        out[f"list_tag_targets[{tag_id}]"] = _listed(
            "list_tag_targets",
            t.list_tag_targets(tag_id),
            t.count_tag_targets(tag_id),
            lambda skip, limit, tag_id=tag_id: t.list_tag_targets(
                tag_id, skip=skip, limit=limit
            ),
        )
    out["list_tag_targets[dead]"] = t.list_tag_targets(DEAD)
    out["count_tag_targets[dead]"] = t.count_tag_targets(DEAD)
    for kind, label in (
        (t.TARGET_TERM, "Term"),
        (t.TARGET_TABLE, "Table"),
        (t.TARGET_COLUMN, "Column"),
        (t.TARGET_COLUMN_ATTRIBUTE, "ColumnAttribute"),
        (t.TARGET_SQL_ATTRIBUTE, "SqlAttribute"),
    ):
        found = t.fetch_tags_map(kind, [*sorted(graph.nodes[label]), DEAD])
        out[f"fetch_tags_map[{kind}]"] = {
            item: exact(chips) for item, chips in found.items()
        }

    out["list_rules(gov)"] = _listed(
        "list_rules",
        [{**row, "tags": exact(row["tags"])} for row in r.list_rules(search="gov")],
        r.count_rules(search="gov"),
        lambda skip, limit: r.list_rules(search="gov", skip=skip, limit=limit),
    )
    for search in ("money", "ARCHIVE", "contact"):
        out[f"list_rules({search})"] = [
            {**row, "tags": exact(row["tags"])} for row in r.list_rules(search=search)
        ]
        out[f"count_rules({search})"] = r.count_rules(search=search)

    columns = sorted(graph.nodes["Column"])
    out["pii_tagged_column_ids"] = p.pii_tagged_column_ids([*columns, DEAD])
    attributes = set(graph.nodes["ColumnAttribute"])
    out["fetch_attributes_of_pii_columns"] = [
        row
        for row in p.fetch_attributes_of_pii_columns()
        if row["attribute_id"] in attributes
    ]
    return out
