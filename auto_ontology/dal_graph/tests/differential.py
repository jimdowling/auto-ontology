# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The catalog group on RonDB and on relate, side by side.

An :class:`Implementation` is one of the two: its modules, the transaction
block, a builder for the nodes of other groups the catalog reads (terms,
attributes, tags, zones), and a reader of its whole state as a
:class:`~dev_tools.fixtures.write_golden.observer.Graph`, the shape the write
golden compares. The RonDB reader reads the tables directly, scoped to what
the scenario created, since other tests share the database. The relate reader
reads the whole store, so anything the scenario did not make shows up as a
difference.

The scenario (:mod:`.catalog_scenario`) runs each step on both, and the test
compares what each step returned or raised, the graph after it and what the
public reads answer after it, under the write golden's normaliser: an id is a
token bound by natural key, ordered results compare in order and the rest as
multisets, timestamps by rule. The provenance properties, which RonDB does not
have, are left out of the comparison; :class:`ProvenanceGate` checks them on
relate after every step instead.
"""

from __future__ import annotations

import contextlib
import hashlib
import importlib
import math
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from types import ModuleType
from typing import Any

import pandas as pd

from dev_tools.fixtures.write_golden.observer import Graph

#: The catalog databases the scenario ingests, renamed from the fixtures' own
#: names so nothing else in the shared RonDB test database collides with them.
DATABASES = ("port_pagila", "port_chinook")

#: Names of the nodes of other groups the scenario creates, by label.
OVERLAY_NAMES: dict[str, tuple[str, ...]] = {
    "Term": (
        "port Film",
        "port Language",
        "port Customer",
        "port Track",
        "port Artist",
    ),
    "ColumnAttribute": (
        "port film title",
        "port language id",
        "port customer email",
        "port artist id",
        "port genre id",
        "port original language",
    ),
    "SqlAttribute": ("port email domain", "port track genre bridge"),
    "Tag": ("PII", "port finance"),
    "Zone": ("port rentals", "port music", "port analytics"),
}

Row = dict[str, Any]


def statement_key(text: str) -> str:
    """How a statement is identified across the two runs."""
    flat = " ".join(str(text).split())
    return f"{flat[:48]}~{hashlib.md5(flat.encode()).hexdigest()[:6]}"


def plain(value: Any) -> Any:
    """*value* with numpy and pandas scalars as Python ones and missing as None."""
    if isinstance(value, dict):
        return {key: plain(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [plain(item) for item in value]
    if hasattr(value, "item") and not isinstance(value, str | bytes):
        try:
            value = value.item()
        except (ValueError, AttributeError):
            pass
    if value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, float) and math.isnan(value):
        return None
    if isinstance(value, pd.Timestamp):
        return value.to_pydatetime()
    return value


def records(frame: pd.DataFrame | None) -> list[Row]:
    if frame is None or frame.empty:
        return []
    return [plain(row) for row in frame.astype(object).to_dict(orient="records")]


@dataclass
class Implementation:
    """One implementation of the catalog group, as the scenario drives it."""

    name: str
    datasources: ModuleType
    write: ModuleType
    db: ModuleType
    schemas: ModuleType
    queries: ModuleType
    #: Puts the storage-agnostic catalog code on this implementation.
    routed: Callable[[], contextlib.AbstractContextManager[None]]
    transaction: Callable[[], contextlib.AbstractContextManager[None]]
    read_graph: Callable[[set[str]], Graph]
    overlay: Any
    #: Statement texts the scenario wrote, for the RonDB reader's scope.
    statements: set[str] = field(default_factory=set)
    #: Checks the provenance after each step; relate only.
    gate: ProvenanceGate | None = None


def _modules(prefix: str) -> dict[str, ModuleType]:
    return {
        name: importlib.import_module(f"{prefix}.{path}")
        for name, path in (
            ("write", "catalog.write"),
            ("db", "catalog.store.db"),
            ("schemas", "catalog.store.schemas"),
            ("queries", "catalog.store.queries"),
        )
    }


# ---------------------------------------------------------------------------
# What a node and a link carry in the comparison
# ---------------------------------------------------------------------------

#: The parent id a catalog node keeps, which the graph view carries as
#: ``CONTAINS`` instead.
_PARENT = {"Schema": "database_id", "Table": "schema_id", "Column": "table_id"}
#: Properties compared on the nodes of other groups: what the scenario sets
#: and what the catalog's writes change.
_OVERLAY_PROPERTIES = {
    "Term": ("name", "description"),
    "ColumnAttribute": ("name", "description", "pii_processed"),
    "SqlAttribute": ("name", "source", "pii_processed"),
    "Tag": ("name",),
    "Zone": ("name",),
}


def _project(kind: str, row: Row) -> Row:
    if kind in _OVERLAY_PROPERTIES:
        return {name: row.get(name) for name in _OVERLAY_PROPERTIES[kind]}
    return {
        name: value
        for name, value in row.items()
        if name not in {"id", "sql_hash", _PARENT.get(kind)}
    }


def _node_key(kind: str, row: Row, parent_key: str | None) -> str:
    if kind == "Sql":
        return statement_key(row["sql_full_query"])
    return f"{parent_key}.{row['name']}" if parent_key else str(row["name"])


def _graph(
    nodes: dict[str, list[Row]],
    contains: list[tuple[str, str]],
    links: dict[str, list[tuple[str, str, Row]]],
) -> Graph:
    """A :class:`Graph` from rows that still hold their ids and parent ids."""
    graph = Graph()
    keys: dict[str, str] = {}
    for kind in ("Database", "Schema", "Table", "Column", "Sql", *_OVERLAY_PROPERTIES):
        graph.nodes[kind] = {}
        for row in nodes.get(kind, []):
            parent = (
                keys.get(row.get(_PARENT.get(kind, ""), ""))
                if kind in _PARENT
                else None
            )
            key = _node_key(kind, row, parent)
            keys[row["id"]] = key
            graph.nodes[kind][row["id"]] = _project(kind, row)
            graph.identities.append((kind, key, row["id"]))
    graph.links["CONTAINS"] = [(parent, child, {}) for parent, child in contains]
    graph.links.update(links)
    return graph


# ---------------------------------------------------------------------------
# RonDB
# ---------------------------------------------------------------------------


def _rows(statement: Any) -> list[Row]:
    from auto_ontology.dal.session import store

    return [dict(row) for row in store().query_read(statement)]


def _where_in(table: Any, column: str, values: Sequence[Any]) -> list[Row]:
    from sqlalchemy import select

    found: list[Row] = []
    values = list(values)
    for start in range(0, len(values), 500):
        found.extend(
            _rows(select(table).where(table.c[column].in_(values[start : start + 500])))
        )
    return found


def _rondb_graph(statements: set[str]) -> Graph:
    """DIRECT TABLE READ of what the scenario made on RonDB."""
    from sqlalchemy import select

    from auto_ontology.dal import schema as s
    from auto_ontology.store.graph_schema import md5_hex

    databases = _rows(
        select(s.catalog_database).where(s.catalog_database.c.name.in_(DATABASES))
    )
    schemas = _where_in(s.catalog_schema, "database_id", [r["id"] for r in databases])
    tables = _where_in(s.catalog_table, "schema_id", [r["id"] for r in schemas])
    columns = _where_in(s.catalog_column, "table_id", [r["id"] for r in tables])
    column_ids = [r["id"] for r in columns]
    table_ids = [r["id"] for r in tables]
    values = {
        r["column_id"]: r["distinct_values"]
        for r in _where_in(s.catalog_column_values, "column_id", column_ids)
    }
    for column in columns:
        column["distinct_values"] = values.get(column["id"])

    def pairs(table: Any, source: str, target: str, sources: Sequence[str]) -> list:
        return [
            (row.pop(source), row.pop(target), row)
            for row in _where_in(table, source, sources)
        ]

    sql_tables = [
        (row["sql_query_id"], row["table_id"], {})
        for row in _where_in(s.sql_query__table, "table_id", table_ids)
    ]
    sql_columns = [
        (row["sql_query_id"], row["column_id"], {})
        for row in _where_in(s.sql_query__column, "column_id", column_ids)
    ]
    hashes = [md5_hex(text) for text in statements]
    sql_ids = {link[0] for link in (*sql_tables, *sql_columns)}
    sqls = {r["id"]: r for r in _where_in(s.sql_query, "sql_hash", hashes)}
    sqls.update({r["id"]: r for r in _where_in(s.sql_query, "id", sorted(sql_ids))})

    overlay = {
        kind: _where_in(
            {
                "Term": s.term,
                "ColumnAttribute": s.column_attribute,
                "SqlAttribute": s.sql_attribute,
                "Tag": s.tag,
                "Zone": s.zone,
            }[kind],
            "name",
            names,
        )
        for kind, names in OVERLAY_NAMES.items()
    }
    ids = {kind: [r["id"] for r in rows] for kind, rows in overlay.items()}
    in_scope = {*table_ids, *column_ids, *ids["ColumnAttribute"], *ids["SqlAttribute"]}

    tagged = []
    for row in _where_in(s.tag_target, "tag_id", ids["Tag"]):
        target = next(
            row[name]
            for name in (
                "term_id",
                "table_id",
                "column_id",
                "column_attribute_id",
                "sql_attribute_id",
            )
            if row[name]
        )
        if target in in_scope or target in ids["Term"]:
            tagged.append((target, row["tag_id"], {}))
    zone_of = [
        (
            row["zone_id"],
            row["database_id"] or row["schema_id"] or row["table_id"],
            {},
        )
        for row in _where_in(s.zone_target, "zone_id", ids["Zone"])
    ]

    return _graph(
        {
            "Database": databases,
            "Schema": schemas,
            "Table": tables,
            "Column": columns,
            "Sql": list(sqls.values()),
            **overlay,
        },
        [
            *((r["database_id"], r["id"]) for r in schemas),
            *((r["schema_id"], r["id"]) for r in tables),
            *((r["table_id"], r["id"]) for r in columns),
        ],
        {
            "FOREIGN_KEY": pairs(
                s.column__foreign_key,
                "source_column_id",
                "target_column_id",
                column_ids,
            ),
            "COLUMN_JOIN": pairs(
                s.column__join, "source_column_id", "target_column_id", column_ids
            ),
            "COLUMN_UNION": pairs(
                s.column__union, "source_column_id", "target_column_id", column_ids
            ),
            "TABLE_JOIN": pairs(
                s.table__join, "source_table_id", "target_table_id", table_ids
            ),
            "SQL_READS_TABLE": sql_tables,
            "SQL_READS_COLUMN": sql_columns,
            "REPRESENTS": [
                (r["table_id"], r["term_id"], {})
                for r in _where_in(s.table__term, "term_id", ids["Term"])
            ],
            "PROPERTY_OF": [
                (r["attribute_id"], r["term_id"], {})
                for r in _where_in(
                    s.column_attribute__term, "attribute_id", ids["ColumnAttribute"]
                )
            ],
            "HAS_ATTRIBUTE": [
                (r["column_id"], r["attribute_id"], {})
                for r in _where_in(
                    s.column__has_attribute, "attribute_id", ids["ColumnAttribute"]
                )
            ],
            "SEMANTIC_FK": [
                (r["column_id"], r["attribute_id"], {})
                for r in _where_in(
                    s.column__semantic_fk, "attribute_id", ids["ColumnAttribute"]
                )
            ],
            "ATTRIBUTE_HAS_SQL": [
                (r["attribute_id"], r["sql_query_id"], {})
                for r in _where_in(
                    s.sql_attribute__sql, "attribute_id", ids["SqlAttribute"]
                )
            ],
            "TAGGED": tagged,
            "ZONE_OF": zone_of,
        },
    )


class RondbOverlay:
    """Nodes of other groups on RonDB, written as those groups' rows."""

    def __init__(self) -> None:
        self.created_tags: list[str] = []

    def _insert(self, table: Any, values: Row) -> str:
        from auto_ontology.dal.session import store

        values = {"id": str(uuid.uuid4()), **values}
        store().query_write(table.insert().values(**values))
        return values.get("id", "")

    def term(self, name: str, description: str | None) -> str:
        from auto_ontology.dal import schema as s

        return self._insert(s.term, {"name": name, "description": description})

    def represents(self, table_id: str, term_id: str) -> None:
        from auto_ontology.dal import schema as s
        from auto_ontology.dal.session import store

        store().query_write(
            s.table__term.insert().values(table_id=table_id, term_id=term_id)
        )

    def attribute(
        self,
        name: str,
        description: str | None,
        term_id: str,
        owner_column_id: str | None,
        *,
        pii_processed: bool = False,
    ) -> str:
        from auto_ontology.dal import schema as s
        from auto_ontology.dal.session import store

        attribute_id = self._insert(
            s.column_attribute,
            {
                "name": name,
                "description": description,
                "source_column": name,
                "term_name": name,
                "table_id": "",
                "pii_processed": pii_processed,
            },
        )
        store().query_write(
            s.column_attribute__term.insert().values(
                attribute_id=attribute_id, term_id=term_id
            )
        )
        if owner_column_id is not None:
            store().query_write(
                s.column__has_attribute.insert().values(
                    column_id=owner_column_id, attribute_id=attribute_id
                )
            )
        return attribute_id

    def semantic_fk(self, column_id: str, attribute_id: str) -> None:
        from auto_ontology.dal import schema as s
        from auto_ontology.dal.session import store

        store().query_write(
            s.column__semantic_fk.insert().values(
                column_id=column_id, attribute_id=attribute_id
            )
        )

    def sql_attribute(
        self, name: str, source: str, sql_id: str, *, pii_processed: bool = False
    ) -> str:
        from auto_ontology.dal import schema as s
        from auto_ontology.dal.session import store

        attribute_id = self._insert(
            s.sql_attribute,
            {"name": name, "source": source, "pii_processed": pii_processed},
        )
        store().query_write(
            s.sql_attribute__sql.insert().values(
                attribute_id=attribute_id, sql_query_id=sql_id
            )
        )
        return attribute_id

    def tag(self, name: str) -> str:
        from auto_ontology.dal import schema as s
        from auto_ontology.dal.tags import get_tag_by_name

        found = get_tag_by_name(name)
        if found is not None:
            return found["id"]
        tag_id = self._insert(s.tag, {"name": name})
        self.created_tags.append(tag_id)
        return tag_id

    def tagged(self, tag_id: str, kind: str, item_id: str) -> None:
        from auto_ontology.dal import schema as s

        self._insert(s.tag_target, {"tag_id": tag_id, f"{kind}_id": item_id})

    def zone(self, name: str, kind: str, target_id: str) -> str:
        from auto_ontology.dal import schema as s

        zone_id = self._insert(s.zone, {"name": name})
        self._insert(s.zone_target, {"zone_id": zone_id, f"{kind}_id": target_id})
        return zone_id

    def table_join(self, source_id: str, target_id: str, join_columns: Any) -> None:
        from auto_ontology.dal import schema as s
        from auto_ontology.dal.session import store

        store().query_write(
            s.table__join.insert().values(
                source_table_id=source_id,
                target_table_id=target_id,
                join_columns=join_columns,
            )
        )


def clean_rondb(
    statements: set[str], tags: Sequence[str] = (), *, pii: bool = False
) -> None:
    """Delete what a run of the scenario leaves on RonDB, by name and text.

    With *pii* the ``PII`` tag goes too: it is created on demand, so one left
    by another test would be on the RonDB side only and differ from step 1.
    """
    from sqlalchemy import delete

    from auto_ontology.dal import schema as s
    from auto_ontology.dal.session import store
    from auto_ontology.store.graph_schema import md5_hex

    store().query_write(
        delete(s.catalog_database).where(s.catalog_database.c.name.in_(DATABASES))
    )
    if statements:
        store().query_write(
            delete(s.sql_query).where(
                s.sql_query.c.sql_hash.in_([md5_hex(t) for t in statements])
            )
        )
    for kind, table in (
        ("Term", s.term),
        ("ColumnAttribute", s.column_attribute),
        ("SqlAttribute", s.sql_attribute),
        ("Zone", s.zone),
    ):
        store().query_write(delete(table).where(table.c.name.in_(OVERLAY_NAMES[kind])))
    store().query_write(
        delete(s.tag).where(
            s.tag.c.name.in_([n for n in OVERLAY_NAMES["Tag"] if pii or n != "PII"])
        )
    )
    if tags:
        store().query_write(delete(s.tag).where(s.tag.c.id.in_(list(tags))))


def rondb() -> Implementation:
    from auto_ontology.dal import datasources
    from auto_ontology.dal.session import write_transaction

    return Implementation(
        name="rondb",
        datasources=datasources,
        routed=contextlib.nullcontext,
        transaction=write_transaction,
        read_graph=_rondb_graph,
        overlay=RondbOverlay(),
        **_modules("auto_ontology"),
    )


# ---------------------------------------------------------------------------
# relate
# ---------------------------------------------------------------------------

#: ``(relationship type, source label, target label)`` to the graph view's
#: link kind, and whether the view stores it the other way round.
_RELATIONSHIPS: dict[tuple[str, str, str], tuple[str, bool]] = {
    ("FOREIGN_KEY", "Column", "Column"): ("FOREIGN_KEY", False),
    ("JOIN", "Column", "Column"): ("COLUMN_JOIN", False),
    ("UNION", "Column", "Column"): ("COLUMN_UNION", False),
    ("JOIN", "Table", "Table"): ("TABLE_JOIN", False),
    ("SQL", "Sql", "Table"): ("SQL_READS_TABLE", False),
    ("SQL", "Sql", "Column"): ("SQL_READS_COLUMN", False),
    ("REPRESENTS", "Table", "Term"): ("REPRESENTS", False),
    ("PROPERTY_OF", "ColumnAttribute", "Term"): ("PROPERTY_OF", False),
    ("HAS_ATTRIBUTE", "Column", "ColumnAttribute"): ("HAS_ATTRIBUTE", False),
    ("SEMANTIC_FK", "Column", "ColumnAttribute"): ("SEMANTIC_FK", False),
    ("HAS_SQL", "SqlAttribute", "Sql"): ("ATTRIBUTE_HAS_SQL", False),
    ("ZONE_OF", "Zone", "Database"): ("ZONE_OF", False),
    ("ZONE_OF", "Zone", "Schema"): ("ZONE_OF", False),
    ("ZONE_OF", "Zone", "Table"): ("ZONE_OF", False),
    **{
        ("TAGGED", label, "Tag"): ("TAGGED", False)
        for label in ("Term", "Table", "Column", "ColumnAttribute", "SqlAttribute")
    },
}
_CONTAINS = {("Database", "Schema"), ("Schema", "Table"), ("Table", "Column")}


def _relate_graph(statements: set[str]) -> Graph:
    """Every node and relationship of the bound graph, without provenance."""
    from auto_ontology.store import cypher, graph_schema, provenance

    nodes: dict[str, list[Row]] = {}
    unexpected_nodes: list[str] = []
    for row in cypher.read(
        "MATCH (n) WHERE NOT n:Ontology RETURN labels(n) AS labels, properties(n) AS p"
    ):
        label = row["labels"][0]
        props = row["p"]
        if label in graph_schema.MODELS:
            model = graph_schema.node(label)
            stored = {"id": props["id"], **model.row(props)}
            if label == "Column":
                stored["distinct_values"] = props.get("distinct_values")
            nodes.setdefault(label, []).append(stored)
        elif label in _OVERLAY_PROPERTIES:
            nodes.setdefault(label, []).append(props)
        else:
            unexpected_nodes.append(f"{label}:{props.get('id')}")

    contains: list[tuple[str, str]] = []
    links: dict[str, list[tuple[str, str, Row]]] = {
        kind: [] for kind, _ in _RELATIONSHIPS.values()
    }
    unexpected: list[tuple[str, str, Row]] = []
    for row in cypher.read(
        "MATCH (a)-[r]->(b)\n"
        "RETURN type(r) AS type, labels(a)[0] AS a, labels(b)[0] AS b,\n"
        "  a.id AS source, b.id AS target, properties(r) AS p"
    ):
        if row["type"] == "CONTAINS" and (row["a"], row["b"]) in _CONTAINS:
            contains.append((row["source"], row["target"]))
            continue
        found = _RELATIONSHIPS.get((row["type"], row["a"], row["b"]))
        if found is None:
            unexpected.append((row["source"], row["target"], {"type": row["type"]}))
            continue
        props = {
            name: value
            for name, value in row["p"].items()
            if name not in provenance.PROPERTIES
        }
        if found[0] == "TABLE_JOIN":
            props["join_columns"] = graph_schema.decode_join_columns(
                props.get("join_columns")
            )
        if found[0] in {"FOREIGN_KEY", "COLUMN_JOIN", "COLUMN_UNION", "TABLE_JOIN"}:
            links[found[0]].append((row["source"], row["target"], props))
        elif found[0] == "TAGGED":
            links["TAGGED"].append((row["source"], row["target"], {}))
        else:
            links[found[0]].append((row["source"], row["target"], {}))

    graph = _graph(nodes, contains, links)
    if unexpected_nodes:
        graph.nodes["UNEXPECTED"] = {name: {} for name in unexpected_nodes}
    if unexpected:
        graph.links["UNEXPECTED"] = unexpected
    return graph


class RelateOverlay:
    """Nodes of other groups on relate, in the graph schema document's shape,
    stamped as those groups will stamp them: as a model's, which is not the
    binding's default."""

    def __init__(self) -> None:
        self.created_tags: list[str] = []

    def _create(self, label: str, props: Row) -> str:
        from auto_ontology.store import cypher, provenance

        props = {"id": str(uuid.uuid4()), **props}
        with provenance.source(provenance.Source.MODEL, "port-overlay"):
            cypher.write(
                f"CREATE (n:{label}) SET n = $props SET n += $prov", props=props
            )
        return props["id"]

    def _link(
        self,
        source: tuple[str, str],
        kind: str,
        target: tuple[str, str],
        props: Row | None = None,
    ) -> None:
        from auto_ontology.store import cypher, provenance

        with provenance.source(provenance.Source.MODEL, "port-overlay"):
            rows = cypher.write(
                f"MATCH (a:{source[0]} {{id: $a}}) MATCH (b:{target[0]} {{id: $b}})\n"
                f"CREATE (a)-[r:{kind}]->(b) SET r = $props SET r += $prov\n"
                "RETURN count(r) AS n",
                a=source[1],
                b=target[1],
                props=props or {},
            )
        assert rows and rows[0]["n"] == 1, (source, kind, target)

    def term(self, name: str, description: str | None) -> str:
        props = {"name": name, "source": "semantic"}
        if description is not None:
            props["description"] = description
        return self._create("Term", props)

    def represents(self, table_id: str, term_id: str) -> None:
        self._link(("Table", table_id), "REPRESENTS", ("Term", term_id))

    def attribute(
        self,
        name: str,
        description: str | None,
        term_id: str,
        owner_column_id: str | None,
        *,
        pii_processed: bool = False,
    ) -> str:
        props = {
            "name": name,
            "source_column": name,
            "term_name": name,
            "table_id": "",
            "source": "semantic",
            "pii_processed": pii_processed,
        }
        if description is not None:
            props["description"] = description
        attribute_id = self._create("ColumnAttribute", props)
        self._link(("ColumnAttribute", attribute_id), "PROPERTY_OF", ("Term", term_id))
        if owner_column_id is not None:
            self._link(
                ("Column", owner_column_id),
                "HAS_ATTRIBUTE",
                ("ColumnAttribute", attribute_id),
            )
        return attribute_id

    def semantic_fk(self, column_id: str, attribute_id: str) -> None:
        self._link(
            ("Column", column_id),
            "SEMANTIC_FK",
            ("ColumnAttribute", attribute_id),
            {"use_in_join_paths": True},
        )

    def sql_attribute(
        self, name: str, source: str, sql_id: str, *, pii_processed: bool = False
    ) -> str:
        attribute_id = self._create(
            "SqlAttribute",
            # The analyses group's node key and NOT NULL flags.
            {
                "name": name,
                "source": source,
                "pii_processed": pii_processed,
                "certified": False,
            },
        )
        self._link(("SqlAttribute", attribute_id), "HAS_SQL", ("Sql", sql_id))
        return attribute_id

    def tag(self, name: str) -> str:
        from auto_ontology.dal_graph.tags import get_tag_by_name

        found = get_tag_by_name(name)
        if found is not None:
            return found["id"]
        tag_id = self._create("Tag", {"name": name, "name_key": name.strip().lower()})
        self.created_tags.append(tag_id)
        return tag_id

    def tagged(self, tag_id: str, kind: str, item_id: str) -> None:
        from auto_ontology.dal_graph.tags import _TARGET_LABELS

        self._link((_TARGET_LABELS[kind], item_id), "TAGGED", ("Tag", tag_id))

    def zone(self, name: str, kind: str, target_id: str) -> str:
        zone_id = self._create("Zone", {"name": name, "enabled": True})
        label = {"database": "Database", "schema": "Schema", "table": "Table"}[kind]
        self._link(("Zone", zone_id), "ZONE_OF", (label, target_id))
        return zone_id

    def table_join(self, source_id: str, target_id: str, join_columns: Any) -> None:
        from auto_ontology.store import graph_schema

        self._link(
            ("Table", source_id),
            "JOIN",
            ("Table", target_id),
            {"join_columns": graph_schema.encode_join_columns(join_columns)},
        )


class ProvenanceGate:
    """The provenance of the whole bound graph, step by step: what every
    group's port of the data-access layer inherits.

    :meth:`check` after a step that ran as operation *operation* from
    *started* on holds that every node but ``Ontology``, and every
    relationship, carries the five properties with their types; that a new
    one has the step's ``gen`` and an ``at`` from the step; that one that was
    there keeps its ``gen``; that one whose other properties the step changed
    has an ``at`` from the step; and that one the step did not change has the
    five it had. A relationship is known by its type and its two ends.
    """

    def __init__(self) -> None:
        self._seen: dict[str, Row] = {}

    def check(self, operation: str, started: datetime) -> list[str]:
        """What is wrong, one line per node or relationship; empty when
        nothing is."""
        from auto_ontology.store import cypher, provenance

        current: dict[str, Row] = {}
        for row in cypher.read(
            "MATCH (n) WHERE NOT n:Ontology\n"
            "RETURN labels(n)[0] AS label, n.id AS id, properties(n) AS p"
        ):
            current[f"({row['label']} {row['id']})"] = row["p"]
        for row in cypher.read(
            "MATCH (a)-[r]->(b)\n"
            "RETURN type(r) AS type, a.id AS a, b.id AS b, properties(r) AS p"
        ):
            current[f"({row['a']})-[{row['type']}]->({row['b']})"] = row["p"]

        def stamp(props: Row) -> Row:
            return {name: props.get(name) for name in provenance.PROPERTIES}

        def facts(props: Row) -> Row:
            return {k: v for k, v in props.items() if k not in provenance.PROPERTIES}

        found: list[str] = []
        for key, props in sorted(current.items()):
            wrong = provenance.problems(props)
            if wrong:
                found.append(f"{key}: {'; '.join(wrong)}")
                continue
            before = self._seen.get(key)
            if before is None:
                if props["gen"] != operation or props["at"] < started:
                    found.append(
                        f"{key} is new and stamped {stamp(props)}, not by "
                        f"operation {operation} from {started}"
                    )
            elif props["gen"] != before.get("gen"):
                found.append(
                    f"{key} gen went from {before.get('gen')} to {props['gen']}"
                )
            elif facts(props) != facts(before):
                if props["at"] < started:
                    found.append(f"{key} changed and kept its stamp {stamp(props)}")
            elif stamp(props) != stamp(before):
                found.append(
                    f"{key} did not change and was restamped from "
                    f"{stamp(before)} to {stamp(props)}"
                )
        self._seen = current
        return found


def relate() -> Implementation:
    from auto_ontology.dal_graph import datasources
    from auto_ontology.dal_graph.tests import support
    from auto_ontology.store.context import graph_transaction

    return Implementation(
        name="relate",
        datasources=datasources,
        routed=support.routed,
        transaction=graph_transaction,
        read_graph=_relate_graph,
        overlay=RelateOverlay(),
        gate=ProvenanceGate(),
        **_modules("auto_ontology.dal_graph"),
    )
