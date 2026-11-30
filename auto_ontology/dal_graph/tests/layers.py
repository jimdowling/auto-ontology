# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What the reset and the model interchange scenarios share: both layers of
the ontology on one store, read whole, and the run that compares two stores.

A reset deletes and an import writes nodes of every group, so the graph after
each step is read in full: the catalog, Sql, Terms, ColumnAttributes,
TermFamilies, SqlAttributes, CustomAnalyses, PqlAnalyses, and the tags and
zones hung on them, with every relationship between them. The RonDB reader
reads the tables directly, scoped to what the scenario made (its databases,
its statements, and every semantic object whose name starts with
:data:`PREFIX`); the relate reader reads the whole store, so anything the
scenario did not make shows up as a difference.

:data:`SETUP` builds the two fixture catalogs and a semantic layer on them
through the ported write functions: Terms (one shared by both databases),
ColumnAttributes, semantic foreign keys, term families, SqlAttributes and
CustomAnalyses (one of each reading both databases), PqlAnalyses, a tag and
zones. The vector store is a stub per implementation, which records what each
reset asked it to delete.
"""

from __future__ import annotations

import contextlib
import importlib
import json
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from datetime import UTC, datetime
from types import ModuleType, SimpleNamespace
from typing import Any
from unittest import mock

import relate as relate_db
from sqlalchemy.exc import IntegrityError

from auto_ontology.dal_graph.tests import catalog_scenario, differential, support
from auto_ontology.dal_graph.tests.catalog_scenario import (
    CHINOOK,
    DIALECTS,
    PAGILA,
    Names,
)
from auto_ontology.dal_graph.tests.differential import Implementation, Row
from auto_ontology.dal_graph.tests.terms_scenario import _without_times
from dev_tools.fixtures.write_golden.normalise import (
    Binder,
    Clock,
    OracleError,
    exact,
    make_normaliser,
    ordered,
)
from dev_tools.fixtures.write_golden.observer import Graph, normalise_graph
from dev_tools.fixtures.write_golden.runner import difference

#: Every semantic object the scenarios name starts so.
PREFIX = "f "
#: The database an import copies a document into.
COPY = "port_f_copy"
DATABASES = (PAGILA, CHINOOK, COPY)
MODEL = "f-model"
MISSING = "00000000-0000-4000-8000-00000000dead"
TAG = "f finance"
ZONES = ("f rentals", "f music")

EMAIL = "SELECT lower(email) AS f_email FROM customer"
FILM_RENTALS = (
    "SELECT i.film_id, count(r.rental_id) AS f_rentals FROM rental r "
    "JOIN inventory i ON i.inventory_id = r.inventory_id GROUP BY i.film_id"
)
TRACKS = "SELECT count(TrackId) AS f_tracks FROM Track"
STAFF = "SELECT count(staff_id) AS f_staff FROM staff"
EMPLOYEES = "SELECT count(EmployeeId) AS f_employees FROM Employee"
SPEND = "SELECT customer_id, sum(amount) AS f_spend FROM payment GROUP BY customer_id"
ALBUMS = "SELECT ArtistId, count(AlbumId) AS f_albums FROM Album GROUP BY ArtistId"
FILMS = "SELECT count(film_id) AS f_films FROM film"
GENRES = "SELECT count(GenreId) AS f_genres FROM Genre"
STATEMENTS = {
    EMAIL,
    FILM_RENTALS,
    TRACKS,
    STAFF,
    EMPLOYEES,
    SPEND,
    ALBUMS,
    FILMS,
    GENRES,
}

#: Every vector collection a reset deletes from, by its factory's name.
VECTOR_STORES = (
    "get_semantic_vdb",
    "get_data_vdb",
    "get_conversation_vdb",
    "get_conversation_semantic_vdb",
    "get_one_hop_path_vdb",
)


class VectorStub:
    """A vector collection that records what it is asked to delete."""

    def __init__(self, name: str, calls: list[tuple[str, ...]]) -> None:
        self.name = name
        self.calls = calls

    def delete_all(self) -> int:
        self.calls.append((self.name, "all"))
        return 7

    def delete_by_database(self, database_name: str) -> list[str]:
        self.calls.append((self.name, database_name))
        return ["a", "b", "c"]


# ---------------------------------------------------------------------------
# The implementations
# ---------------------------------------------------------------------------


@dataclass
class LayersImplementation:
    """Both layers of the ontology on one store."""

    base: Implementation
    terms: ModuleType
    attributes: ModuleType
    term_families: ModuleType
    sql_attributes: ModuleType
    custom_analyses: ModuleType
    pql_analyses: ModuleType
    reset: ModuleType
    model_interchange: ModuleType
    read_graph: Callable[[set[str]], Graph]
    #: Writes compilation's model makes, a person's, the query history's, a
    #: rule's, as the bindings will stamp them.
    model: Callable[[], contextlib.AbstractContextManager[None]]
    person: Callable[[], contextlib.AbstractContextManager[None]]
    rule: Callable[[], contextlib.AbstractContextManager[None]]
    #: A block whose writes are undone when it ends: an unscoped reset on the
    #: shared RonDB test database. Nothing on relate, whose store is the
    #: test's own.
    undone: Callable[[], contextlib.AbstractContextManager[None]]
    memo: dict[str, Any] = field(default_factory=dict)
    vector_calls: list[tuple[str, ...]] = field(default_factory=list)

    @property
    def name(self) -> str:
        return self.base.name

    @contextlib.contextmanager
    def vectors(self) -> Iterator[None]:
        """The reset's vector collections replaced by stubs, for the block."""
        with contextlib.ExitStack() as stack:
            for factory in VECTOR_STORES:
                stub = VectorStub(factory, self.vector_calls)
                stack.enter_context(
                    mock.patch.object(self.reset, factory, lambda stub=stub: stub)
                )
            yield


def _modules(prefix: str) -> dict[str, ModuleType]:
    return {
        name: importlib.import_module(f"{prefix}.{name}")
        for name in (
            "terms",
            "attributes",
            "term_families",
            "sql_attributes",
            "custom_analyses",
            "pql_analyses",
            "reset",
            "model_interchange",
        )
    }


class _Undone(Exception):
    """Unwinds a RonDB transaction block without a failure."""


@contextlib.contextmanager
def _undone_on_rondb() -> Iterator[None]:
    from auto_ontology.dal.session import write_transaction

    try:
        with write_transaction():
            yield
            raise _Undone
    except _Undone:
        pass


def rondb() -> LayersImplementation:
    from auto_ontology.dal_graph.tests.terms_scenario import RondbTermsOverlay

    base = differential.rondb()
    base.overlay = RondbTermsOverlay()
    return LayersImplementation(
        base=base,
        read_graph=rondb_graph,
        model=contextlib.nullcontext,
        person=contextlib.nullcontext,
        rule=contextlib.nullcontext,
        undone=_undone_on_rondb,
        **_modules("auto_ontology.dal"),
    )


#: Where the storage-agnostic SQL parsing reaches the catalog: the import and
#: the export's column resolver parse statements against it.
_PARSING_SEAMS = (
    ("auto_ontology.server.sql_utils", "fetch_schema_ids_for_database"),
    ("auto_ontology.server.sql_utils", "fetch_all_schema_ids"),
    ("auto_ontology.retrieval.data_access.graph_schemas", "fetch_all_schema_ids"),
)


@contextlib.contextmanager
def _routed_to_relate() -> Iterator[None]:
    from auto_ontology.dal_graph import datasources

    with contextlib.ExitStack() as stack:
        stack.enter_context(support.routed())
        for module, name in _PARSING_SEAMS:
            stack.enter_context(
                mock.patch.object(
                    importlib.import_module(module), name, getattr(datasources, name)
                )
            )
        yield


def relate() -> LayersImplementation:
    from auto_ontology.dal_graph.tests.terms_scenario import RelateTermsOverlay
    from auto_ontology.store import provenance
    from auto_ontology.store.provenance import Source

    base = differential.relate()
    base.overlay = RelateTermsOverlay()
    base.routed = _routed_to_relate
    return LayersImplementation(
        base=base,
        read_graph=relate_graph,
        model=lambda: provenance.source(Source.MODEL, MODEL),
        person=lambda: provenance.source(Source.PERSON),
        rule=lambda: provenance.source(Source.RULE, "term_families"),
        undone=contextlib.nullcontext,
        **_modules("auto_ontology.dal_graph"),
    )


# ---------------------------------------------------------------------------
# The graph
# ---------------------------------------------------------------------------

LABELS = (
    "Database",
    "Schema",
    "Table",
    "Column",
    "Sql",
    "Term",
    "ColumnAttribute",
    "TermFamily",
    "SqlAttribute",
    "CustomAnalysis",
    "PqlAnalysis",
    "Tag",
    "Zone",
)
#: Made by the overlay, which writes their names only.
_NAME_ONLY = {"Tag", "Zone"}
#: The parent id a node keeps, which the graph view carries as ``CONTAINS``.
_PARENT = {
    "Schema": "database_id",
    "Table": "schema_id",
    "Column": "table_id",
    "TermFamily": "schema_id",
}
#: ``(type, source label, target label)`` to the graph view's link kind.
_KINDS: dict[tuple[str, str, str], str] = {
    ("CONTAINS", "Database", "Schema"): "CONTAINS",
    ("CONTAINS", "Schema", "Table"): "CONTAINS",
    ("CONTAINS", "Table", "Column"): "CONTAINS",
    ("CONTAINS", "Schema", "TermFamily"): "CONTAINS",
    ("FOREIGN_KEY", "Column", "Column"): "FOREIGN_KEY",
    ("JOIN", "Column", "Column"): "COLUMN_JOIN",
    ("UNION", "Column", "Column"): "COLUMN_UNION",
    ("JOIN", "Table", "Table"): "TABLE_JOIN",
    ("SQL", "Sql", "Table"): "SQL_READS_TABLE",
    ("SQL", "Sql", "Column"): "SQL_READS_COLUMN",
    ("REPRESENTS", "Table", "Term"): "REPRESENTS",
    ("PROPERTY_OF", "ColumnAttribute", "Term"): "PROPERTY_OF",
    ("PROPERTY_OF", "SqlAttribute", "Term"): "SQL_PROPERTY_OF",
    ("HAS_ATTRIBUTE", "Column", "ColumnAttribute"): "HAS_ATTRIBUTE",
    ("SEMANTIC_FK", "Column", "ColumnAttribute"): "SEMANTIC_FK",
    ("MEMBER_OF", "Term", "TermFamily"): "MEMBER_OF",
    ("HAS_SQL", "SqlAttribute", "Sql"): "ATTRIBUTE_HAS_SQL",
    ("HAS_SQL", "CustomAnalysis", "Sql"): "ANALYSIS_HAS_SQL",
    **{
        ("TAGGED", label, "Tag"): "TAGGED"
        for label in ("Term", "Table", "Column", "ColumnAttribute", "SqlAttribute")
    },
    **{
        ("ZONE_OF", "Zone", label): "ZONE_OF"
        for label in ("Database", "Schema", "Table")
    },
}
#: The relationship properties compared, by kind.
_LINK_PROPERTIES = {
    "FOREIGN_KEY": ("last_seen",),
    "COLUMN_JOIN": ("refs",),
    "COLUMN_UNION": ("refs",),
    "TABLE_JOIN": ("join_columns",),
    "SEMANTIC_FK": ("use_in_join_paths",),
    "MEMBER_OF": ("base_name",),
}


def _project(label: str, row: Row) -> Row:
    from auto_ontology.store import graph_schema

    if label in _NAME_ONLY:
        return {"name": row.get("name")}
    names = graph_schema.node(label).names
    out = {
        name: row.get(name) for name in names if name not in {"id", _PARENT.get(label)}
    }
    if label == "Column":
        out["distinct_values"] = row.get("distinct_values")
    return out


def _graph(
    nodes: dict[str, list[Row]], links: list[tuple[str, str, str, Row]]
) -> Graph:
    """A :class:`Graph` from rows that still hold their ids and parent ids;
    *links* are ``(kind, source, target, properties)``."""
    graph = Graph()
    keys: dict[str, str] = {}
    for label in LABELS:
        graph.nodes[label] = {}
        for row in sorted(nodes.get(label, []), key=lambda row: row["id"]):
            parent = keys.get(row.get(_PARENT.get(label, ""), ""), "")
            if label == "Sql":
                key = differential.statement_key(row["sql_full_query"])
            elif label == "ColumnAttribute":
                key = f"{row['term_name']}|{row['source_column']}|{row['name']}"
            elif label == "TermFamily":
                key = f"{parent}|{row['prefix']}"
            elif label in _PARENT:
                key = f"{parent}.{row['name']}"
            else:
                key = str(row["name"])
            keys[row["id"]] = key
            graph.nodes[label][row["id"]] = _project(label, row)
            graph.identities.append((label, key, row["id"]))
    graph.links = {kind: [] for kind in sorted(set(_KINDS.values()))}
    for kind, source, target, props in links:
        graph.links.setdefault(kind, []).append(
            (
                source,
                target,
                {name: props.get(name) for name in _LINK_PROPERTIES.get(kind, ())},
            )
        )
    return graph


def rondb_graph(statements: set[str]) -> Graph:
    """DIRECT TABLE READ of what the scenario made on RonDB."""
    from sqlalchemy import select

    from auto_ontology.dal import schema as s
    from auto_ontology.dal_graph.tests.differential import _rows, _where_in
    from auto_ontology.store.graph_schema import md5_hex

    def named(table: Any) -> list[Row]:
        return _rows(select(table).where(table.c.name.like(f"{PREFIX}%")))

    databases = _rows(
        select(s.catalog_database).where(s.catalog_database.c.name.in_(DATABASES))
    )
    schemas = _where_in(s.catalog_schema, "database_id", [r["id"] for r in databases])
    tables = _where_in(s.catalog_table, "schema_id", [r["id"] for r in schemas])
    columns = _where_in(s.catalog_column, "table_id", [r["id"] for r in tables])
    values = {
        r["column_id"]: r["distinct_values"]
        for r in _where_in(
            s.catalog_column_values, "column_id", [r["id"] for r in columns]
        )
    }
    for column in columns:
        column["distinct_values"] = values.get(column["id"])
    nodes: dict[str, list[Row]] = {
        "Database": databases,
        "Schema": schemas,
        "Table": tables,
        "Column": columns,
        "Term": named(s.term),
        "ColumnAttribute": named(s.column_attribute),
        "TermFamily": _where_in(s.term_family, "schema_id", [r["id"] for r in schemas]),
        "SqlAttribute": named(s.sql_attribute),
        "CustomAnalysis": named(s.custom_analysis),
        "PqlAnalysis": named(s.pql_analysis),
        "Tag": _where_in(s.tag, "name", [TAG]),
        "Zone": _where_in(s.zone, "name", list(ZONES)),
    }
    ids = {label: [row["id"] for row in rows] for label, rows in nodes.items()}

    def pairs(
        kind: str, table: Any, source: str, target: str, by: str, of: list
    ) -> list:
        return [
            (kind, row.pop(source), row.pop(target), row)
            for row in _where_in(table, by, of)
        ]

    links = [
        *(("CONTAINS", r["database_id"], r["id"], {}) for r in schemas),
        *(("CONTAINS", r["schema_id"], r["id"], {}) for r in tables),
        *(("CONTAINS", r["table_id"], r["id"], {}) for r in columns),
        *(("CONTAINS", r["schema_id"], r["id"], {}) for r in nodes["TermFamily"]),
        *pairs(
            "FOREIGN_KEY",
            s.column__foreign_key,
            "source_column_id",
            "target_column_id",
            "source_column_id",
            ids["Column"],
        ),
        *pairs(
            "COLUMN_JOIN",
            s.column__join,
            "source_column_id",
            "target_column_id",
            "source_column_id",
            ids["Column"],
        ),
        *pairs(
            "COLUMN_UNION",
            s.column__union,
            "source_column_id",
            "target_column_id",
            "source_column_id",
            ids["Column"],
        ),
        *pairs(
            "TABLE_JOIN",
            s.table__join,
            "source_table_id",
            "target_table_id",
            "source_table_id",
            ids["Table"],
        ),
        *(
            ("SQL_READS_TABLE", sql, table, {})
            for _, sql, table, _ in pairs(
                "",
                s.sql_query__table,
                "sql_query_id",
                "table_id",
                "table_id",
                ids["Table"],
            )
        ),
        *(
            ("SQL_READS_COLUMN", sql, column, {})
            for _, sql, column, _ in pairs(
                "",
                s.sql_query__column,
                "sql_query_id",
                "column_id",
                "column_id",
                ids["Column"],
            )
        ),
        *pairs(
            "REPRESENTS", s.table__term, "table_id", "term_id", "term_id", ids["Term"]
        ),
        *pairs(
            "PROPERTY_OF",
            s.column_attribute__term,
            "attribute_id",
            "term_id",
            "attribute_id",
            ids["ColumnAttribute"],
        ),
        *pairs(
            "SQL_PROPERTY_OF",
            s.sql_attribute__term,
            "attribute_id",
            "term_id",
            "attribute_id",
            ids["SqlAttribute"],
        ),
        *pairs(
            "HAS_ATTRIBUTE",
            s.column__has_attribute,
            "column_id",
            "attribute_id",
            "attribute_id",
            ids["ColumnAttribute"],
        ),
        *pairs(
            "SEMANTIC_FK",
            s.column__semantic_fk,
            "column_id",
            "attribute_id",
            "attribute_id",
            ids["ColumnAttribute"],
        ),
        *pairs(
            "MEMBER_OF",
            s.term__term_family,
            "term_id",
            "family_id",
            "family_id",
            ids["TermFamily"],
        ),
        *pairs(
            "ATTRIBUTE_HAS_SQL",
            s.sql_attribute__sql,
            "attribute_id",
            "sql_query_id",
            "attribute_id",
            ids["SqlAttribute"],
        ),
        *pairs(
            "ANALYSIS_HAS_SQL",
            s.custom_analysis__sql,
            "analysis_id",
            "sql_query_id",
            "analysis_id",
            ids["CustomAnalysis"],
        ),
    ]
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
        links.append(("TAGGED", target, row["tag_id"], {}))
    for row in _where_in(s.zone_target, "zone_id", ids["Zone"]):
        target = row["database_id"] or row["schema_id"] or row["table_id"]
        links.append(("ZONE_OF", row["zone_id"], target, {}))

    linked = {
        link[1] for link in links if link[0] in {"SQL_READS_TABLE", "SQL_READS_COLUMN"}
    } | {
        link[2]
        for link in links
        if link[0] in {"ATTRIBUTE_HAS_SQL", "ANALYSIS_HAS_SQL"}
    }
    texts = statements | STATEMENTS
    sqls = {
        r["id"]: r
        for r in _where_in(s.sql_query, "sql_hash", [md5_hex(t) for t in texts])
    }
    sqls.update({r["id"]: r for r in _where_in(s.sql_query, "id", sorted(linked))})
    nodes["Sql"] = list(sqls.values())
    return _graph(nodes, links)


def relate_graph(statements: set[str]) -> Graph:
    """Every node and relationship of the bound graph, without provenance."""
    from auto_ontology.store import cypher, graph_schema

    nodes: dict[str, list[Row]] = {}
    unexpected: list[str] = []
    for row in cypher.read(
        "MATCH (n) WHERE NOT n:Ontology RETURN labels(n)[0] AS label, properties(n) AS p"
    ):
        label, props = row["label"], row["p"]
        if label not in LABELS:
            unexpected.append(f"{label}:{props.get('id')}")
            continue
        if label in _NAME_ONLY:
            nodes.setdefault(label, []).append(props)
            continue
        model = graph_schema.node(label)
        stored = {"id": props["id"], **model.row(props)}
        if label == "Column":
            stored["distinct_values"] = props.get("distinct_values")
        nodes.setdefault(label, []).append(stored)

    links: list[tuple[str, str, str, Row]] = []
    for row in cypher.read(
        "MATCH (a)-[r]->(b)\n"
        "RETURN type(r) AS type, labels(a)[0] AS a, labels(b)[0] AS b,\n"
        "  a.id AS source, b.id AS target, properties(r) AS p"
    ):
        kind = _KINDS.get((row["type"], row["a"], row["b"]))
        if kind is None:
            links.append(("UNEXPECTED", row["source"], row["target"], {}))
            unexpected.append(f"{row['a']}-[{row['type']}]->{row['b']}")
            continue
        props = dict(row["p"])
        if kind == "TABLE_JOIN":
            props["join_columns"] = graph_schema.decode_join_columns(
                props.get("join_columns")
            )
        links.append((kind, row["source"], row["target"], props))

    graph = _graph(nodes, links)
    if unexpected:
        graph.nodes["UNEXPECTED"] = {name: {} for name in sorted(set(unexpected))}
        graph.links.pop("UNEXPECTED", None)
    return graph


def clean_rondb(statements: set[str], tags: list[str]) -> None:
    """Delete what a run of a scenario leaves on RonDB: its databases, its
    statements, its semantic objects by name, its tag and zones."""
    from sqlalchemy import delete

    from auto_ontology.dal import schema as s
    from auto_ontology.dal.session import store
    from auto_ontology.store.graph_schema import md5_hex

    store().query_write(
        delete(s.catalog_database).where(s.catalog_database.c.name.in_(DATABASES))
    )
    texts = statements | STATEMENTS
    store().query_write(
        delete(s.sql_query).where(
            s.sql_query.c.sql_hash.in_([md5_hex(t) for t in texts])
        )
    )
    for table in (
        s.term,
        s.column_attribute,
        s.sql_attribute,
        s.custom_analysis,
        s.pql_analysis,
    ):
        store().query_write(delete(table).where(table.c.name.like(f"{PREFIX}%")))
    store().query_write(delete(s.zone).where(s.zone.c.name.in_(ZONES)))
    store().query_write(delete(s.tag).where(s.tag.c.name == TAG))
    if tags:
        store().query_write(delete(s.tag).where(s.tag.c.id.in_(tags)))


# ---------------------------------------------------------------------------
# The steps
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Step:
    name: str
    run: Callable[[LayersImplementation, Names, dict[str, Any]], Any]
    #: A step that must raise on both.
    fails: bool = False
    #: A step whose writes RonDB undoes after the graph is read: an unscoped
    #: reset would otherwise wipe the shared test database.
    undone: bool = False


def steps() -> tuple[list[Step], Callable[..., Callable[[Callable], Callable]]]:
    """A new list of steps, and the decorator that appends to it."""
    found: list[Step] = []

    def step(
        name: str, *, fails: bool = False, undone: bool = False
    ) -> Callable[[Callable], Callable]:
        def register(run: Callable) -> Callable:
            assert all(known.name != name for known in found), name
            found.append(Step(name, run, fails, undone))
            return run

        return register

    return found, step


def table(names: Names, database: str, name: str) -> str:
    schema = "public" if database == PAGILA else "main"
    return names.table(f"{database}.{schema}.{name}")


def column(names: Names, database: str, name: str, of: str) -> str:
    schema = "public" if database == PAGILA else "main"
    return names.column(f"{database}.{schema}.{of}.{name}")


def parsed(impl: LayersImplementation, database: str, sql: str) -> Any:
    """*sql* parsed against *database*'s catalog, as ``validate_sql`` does."""
    from auto_ontology.catalog.sql_parse import parse_query_single
    from auto_ontology.retrieval.data_access.graph_schemas import get_schemas_by_ids

    schemas = get_schemas_by_ids(
        impl.base.datasources.fetch_schema_ids_for_database(database)
    )
    query = parse_query_single(sql=sql, schemas=schemas, dialects=[DIALECTS[database]])
    assert query is not None, sql
    return query


def owned_statement(
    impl: LayersImplementation,
    label: str,
    owner_id: str,
    name: str,
    database: str,
    sql: str,
) -> None:
    """*sql* stored with ``add_query`` and had by the *label* node *owner_id*,
    as the services write an owner's statement."""
    from auto_ontology.catalog.constants import Props
    from auto_ontology.catalog.model import CatalogNode

    query = parsed(impl, database, sql)
    node = CatalogNode(
        name=name,
        label=label,
        props={"name": name},
        match_props={"id": owner_id},
        existing_id=owner_id,
    )
    impl.base.statements.add(sql)
    query.sql_node.match_props = {"sql_full_query": sql}
    query.edges.append((node, query.sql_node, {Props.ANALYSIS_ID: owner_id}))
    impl.base.queries.add_query(query.get_edges())


def create_sql_attribute(
    impl: LayersImplementation,
    *,
    name: str,
    term: str,
    database: str,
    expression: str,
    source: str = "manual",
) -> str:
    """``server.sql_attributes.service.create_sql_attribute`` on *impl*."""
    from auto_ontology.catalog.constants import Props
    from auto_ontology.catalog.model import CatalogNode

    query = parsed(impl, database, expression)
    node = CatalogNode(
        name=name,
        label="SqlAttribute",
        props={
            "name": name,
            "description": f"The {name[len(PREFIX) :]}.",
            "expression": expression,
            "source": source,
        },
        match_props={"name": name},
    )
    impl.base.statements.add(expression)
    query.sql_node.match_props = {"sql_full_query": expression}
    query.edges.append((node, query.sql_node, {Props.ANALYSIS_ID: node.get_id()}))
    impl.base.queries.add_query(query.get_edges())
    impl.sql_attributes.link_to_term(node.get_id(), impl.memo[f"term {term}"])
    return node.get_id()


def create_custom_analysis(
    impl: LayersImplementation, *, name: str, database: str, sql: str
) -> str:
    """``server.custom_analyses.service.create_custom_analysis`` on *impl*,
    without the embedding."""
    from auto_ontology.catalog.constants import Props
    from auto_ontology.catalog.model import CatalogNode

    query = parsed(impl, database, sql)
    node = CatalogNode(
        name=name,
        label="CustomAnalysis",
        props={"name": name, "description": f"The {name[len(PREFIX) :]}."},
        match_props={"name": name},
    )
    impl.base.statements.add(sql)
    query.sql_node.match_props = {"sql_full_query": sql}
    query.edges.append((node, query.sql_node, {Props.ANALYSIS_ID: node.get_id()}))
    impl.base.queries.add_query(query.get_edges())
    return node.get_id()


SETUP, _setup = steps()

#: ``(memo key, database, table, proposal)`` compilation writes.
_TERMS = (
    ("customer", PAGILA, "customer", "f Customer"),
    ("film", PAGILA, "film", "f Film"),
    ("rental", PAGILA, "rental", "f Rental"),
    ("payment", PAGILA, "payment", "f Payment"),
    ("track", CHINOOK, "Track", "f Track"),
    ("album", CHINOOK, "Album", "f Album"),
    ("genre", CHINOOK, "Genre", "f Genre"),
)
#: ``(memo key, term, database, table, column, attribute)``.
_ATTRIBUTES = (
    ("customer id", "f Customer", PAGILA, "customer", "customer_id", "f customer id"),
    ("customer email", "f Customer", PAGILA, "customer", "email", "f customer email"),
    ("film id", "f Film", PAGILA, "film", "film_id", "f film id"),
    ("rental id", "f Rental", PAGILA, "rental", "rental_id", "f rental id"),
    ("chinook customer", "f Customer", CHINOOK, "Customer", "CustomerId", "f buyer id"),
    ("track id", "f Track", CHINOOK, "Track", "TrackId", "f track id"),
    ("album id", "f Album", CHINOOK, "Album", "AlbumId", "f album id"),
)
#: ``(database, table, column, attribute memo key)``.
_SEMANTIC_FKS = (
    (PAGILA, "rental", "customer_id", "customer id"),
    (PAGILA, "payment", "customer_id", "customer id"),
    (PAGILA, "inventory", "film_id", "film id"),
    (CHINOOK, "Invoice", "CustomerId", "chinook customer"),
    (CHINOOK, "PlaylistTrack", "TrackId", "track id"),
    (CHINOOK, "Track", "AlbumId", "album id"),
)


@_setup("ingest.pagila")
def _(impl: LayersImplementation, names: Names, data: dict[str, Any]) -> Any:
    return catalog_scenario._ingest(impl.base, data[PAGILA])


@_setup("ingest.chinook")
def _(impl: LayersImplementation, names: Names, data: dict[str, Any]) -> Any:
    return catalog_scenario._ingest(impl.base, data[CHINOOK])


@_setup("terms.compile")
def _(impl: LayersImplementation, names: Names, data: dict[str, Any]) -> Any:
    out = {}
    with impl.model():
        for key, database, name, proposal in _TERMS:
            found = impl.terms.upsert_table_term(
                proposal, f"The {key}.", table(names, database, name)
            )
            impl.memo[f"term {proposal}"] = found[0]
            out[key] = found
    # A Term both databases represent.
    impl.base.overlay.represents(
        table(names, CHINOOK, "Customer"), impl.memo["term f Customer"]
    )
    return out


@_setup("attributes.compile")
def _(impl: LayersImplementation, names: Names, data: dict[str, Any]) -> Any:
    out = {}
    with impl.model():
        for key, term, database, name, source_column, attribute in _ATTRIBUTES:
            impl.memo[f"attribute {key}"] = out[key] = (
                impl.attributes.merge_column_attribute(
                    term_name=term,
                    table_id=table(names, database, name),
                    source_column=source_column,
                    attr_name=attribute,
                    datatype="integer"
                    if source_column.lower().endswith("id")
                    else "text",
                )
            )
        for database, name, source_column, attribute in _SEMANTIC_FKS:
            impl.attributes.merge_semantic_fk(
                column(names, database, source_column, name),
                impl.memo[f"attribute {attribute}"],
            )
    return out


@_setup("families.replace")
def _(impl: LayersImplementation, names: Names, data: dict[str, Any]) -> Any:
    m = impl.memo
    with impl.rule():
        return [
            impl.term_families.replace_term_families(
                PAGILA,
                [
                    (
                        names.schema(f"{PAGILA}.public"),
                        "f",
                        {m["term f Film"]: "film", m["term f Rental"]: "rental"},
                    )
                ],
            ),
            impl.term_families.replace_term_families(
                CHINOOK,
                [
                    (
                        names.schema(f"{CHINOOK}.main"),
                        "f",
                        {m["term f Track"]: "track", m["term f Album"]: "album"},
                    )
                ],
            ),
        ]


@_setup("sql_attributes.create")
def _(impl: LayersImplementation, names: Names, data: dict[str, Any]) -> Any:
    out = {}
    with impl.person():
        for key, name, term, database, expression in (
            ("email", "f customer email lower", "f Customer", PAGILA, EMAIL),
            ("film rentals", "f film rentals", "f Film", PAGILA, FILM_RENTALS),
            ("tracks", "f track count", "f Track", CHINOOK, TRACKS),
            ("headcount", "f headcount", "f Customer", PAGILA, STAFF),
        ):
            impl.memo[f"sql attribute {key}"] = out[key] = create_sql_attribute(
                impl, name=name, term=term, database=database, expression=expression
            )
        # Its second statement reads the other database.
        owned_statement(
            impl,
            "SqlAttribute",
            impl.memo["sql attribute headcount"],
            "f headcount",
            CHINOOK,
            EMPLOYEES,
        )
    return out


@_setup("custom_analyses.create")
def _(impl: LayersImplementation, names: Names, data: dict[str, Any]) -> Any:
    out = {}
    with impl.person():
        for key, name, database, sql in (
            ("spend", "f spend", PAGILA, SPEND),
            ("albums", "f albums", CHINOOK, ALBUMS),
            ("catalogue", "f catalogue size", PAGILA, FILMS),
        ):
            impl.memo[f"analysis {key}"] = out[key] = create_custom_analysis(
                impl, name=name, database=database, sql=sql
            )
        owned_statement(
            impl,
            "CustomAnalysis",
            impl.memo["analysis catalogue"],
            "f catalogue size",
            CHINOOK,
            GENRES,
        )
    return out


@_setup("pql_analyses.upsert")
def _(impl: LayersImplementation, names: Names, data: dict[str, Any]) -> Any:
    import uuid

    with impl.person():
        for key, pql in (
            ("churn", "PREDICT COUNT(rental.*, 0, 30)"),
            ("ltv", "PREDICT x"),
        ):
            impl.memo[f"pql {key}"] = str(uuid.uuid4())
            impl.pql_analyses.upsert_pql_analysis_node(
                impl.memo[f"pql {key}"], f"f {key}", None, pql
            )


@_setup("overlay.governance")
def _(impl: LayersImplementation, names: Names, data: dict[str, Any]) -> Any:
    o = impl.base.overlay
    finance = impl.memo["tag"] = o.tag(TAG)
    o.tagged(finance, "table", table(names, PAGILA, "payment"))
    o.tagged(finance, "term", impl.memo["term f Payment"])
    o.tagged(finance, "column_attribute", impl.memo["attribute track id"])
    o.tagged(finance, "sql_attribute", impl.memo["sql attribute tracks"])
    o.zone(ZONES[0], "table", table(names, PAGILA, "rental"))
    o.zone(ZONES[1], "database", names.database(CHINOOK))


# ---------------------------------------------------------------------------
# The public reads after a step
# ---------------------------------------------------------------------------


def _database_ids(graph: Graph) -> dict[str, str]:
    return {
        key: node_id
        for kind, key, node_id in graph.identities
        if kind == "Database" and node_id in graph.nodes["Database"]
    }


def _export_rows(rows: dict[str, Any], what: str) -> dict[str, Any]:
    """``fetch_export_rows``'s rows under the order each part promises."""

    def by_name(row: Row) -> str:
        return str(row["name"])

    return {
        "catalog": ordered(
            rows["catalog"],
            key=lambda row: (
                row["db_name"],
                row["schema_name"],
                row["table_name"],
                row["ordinal_position"] is not None,
                row["ordinal_position"] or 0,
            ),
            what=f"{what}.catalog",
        ),
        "terms": exact(rows["terms"]),
        "sql_attributes": ordered(
            rows["sql_attributes"], key=by_name, what=f"{what}.sql_attributes"
        ),
        "custom_analyses": ordered(
            rows["custom_analyses"], key=by_name, what=f"{what}.custom_analyses"
        ),
        **{part: rows[part] for part in ("foreign_keys", "joins", "semantic_fks")},
    }


def read_public(impl: LayersImplementation, graph: Graph) -> dict[str, Any]:
    """The model interchange's reads, on what the scenario made: the export
    rows and the document of each database, and of all of them at once."""
    mi = impl.model_interchange
    out: dict[str, Any] = {}
    databases = _database_ids(graph)
    mine = set(databases.values())
    for name, database_id in sorted(databases.items()):
        rows = mi.fetch_export_rows([database_id])
        out[f"fetch_export_rows[{name}]"] = _export_rows(rows, name)
        out[f"assemble_export_document[{name}]"] = document(
            mi.assemble_export_document(
                rows,
                dialect_by_db_name=dict(DIALECTS),
                sql_column_resolver=mi.make_cached_sql_column_resolver(),
            )
        )
    everything = mi.fetch_export_rows([])
    columns = set(graph.nodes["Column"])
    tables = set(graph.nodes["Table"])
    out["fetch_export_rows[all, ours]"] = _export_rows(
        {
            "catalog": [r for r in everything["catalog"] if r["db_id"] in mine],
            "terms": [r for r in everything["terms"] if r["name"].startswith(PREFIX)],
            "sql_attributes": [
                r for r in everything["sql_attributes"] if r["name"].startswith(PREFIX)
            ],
            "custom_analyses": [
                r for r in everything["custom_analyses"] if r["name"].startswith(PREFIX)
            ],
            "foreign_keys": [
                r
                for r in everything["foreign_keys"]
                if r["source_column_id"] in columns
            ],
            "joins": [r for r in everything["joins"] if r["source_table_id"] in tables],
            "semantic_fks": [
                r for r in everything["semantic_fks"] if r["column_id"] in columns
            ],
        },
        "all",
    )
    mi.validate_database_ids(sorted(mine))
    try:
        mi.validate_database_ids([*sorted(mine), MISSING])
    except mi.UnknownDatabaseIdsError as exc:
        out["validate_database_ids[missing]"] = exc.database_ids
    return {
        key: _without_times(catalog_scenario.plain_keep(value))
        for key, value in out.items()
    }


def document(found: Any) -> Any:
    """An export document as the public reads compare it: lists the export
    orders by name in order, the ones it orders by id as multisets."""
    dumped = found.model_dump(mode="python")
    for database in dumped["data_layer"]["databases"]:
        for schema in database["schemas"]:
            schema["tables"] = exact(
                [
                    {**table, "columns": exact(table["columns"])}
                    for table in schema["tables"]
                ]
            )
        database["schemas"] = exact(database["schemas"])
    layer = dumped["semantic_layer"]
    layer["terms"] = exact(layer["terms"])
    for key in ("manual", "table", "sql", "bridge_table"):
        layer["sql_attributes"][key] = exact(layer["sql_attributes"][key])
    layer["custom_analyses"] = exact(layer["custom_analyses"])
    return dumped


def canonical_yaml(found: Any, binder: Binder) -> str:
    """An export document as YAML with every id replaced by its token and the
    lists the export orders by id (databases, represents, attributes, keys,
    joins) or by nothing (the columns a statement reads) sorted by token: what two stores that hold the same ontology
    under other ids export alike."""
    import yaml

    def tokens(value: Any) -> Any:
        if isinstance(value, dict):
            return {key: tokens(item) for key, item in value.items()}
        if isinstance(value, list):
            return [tokens(item) for item in value]
        if isinstance(value, str):
            return binder.text(value)
        return value

    dumped = tokens(found.model_dump(mode="python"))
    data, layer = dumped["data_layer"], dumped["semantic_layer"]
    data["databases"].sort(key=lambda database: database["id"])
    for part in ("foreign_keys", "joins"):
        data[part].sort(key=lambda row: json.dumps(row, sort_keys=True))
    for term in layer["terms"]:
        term["represents"].sort()
        term["columns_attributes"].sort(key=lambda row: row["id"])
    for owner in (
        *(row for rows in layer["sql_attributes"].values() for row in rows),
        *layer["custom_analyses"],
    ):
        owner["sql_column_is"].sort()
    layer["semantic_fks"].sort(key=lambda row: json.dumps(row, sort_keys=True))
    return yaml.safe_dump(dumped, sort_keys=False)


# ---------------------------------------------------------------------------
# The run
# ---------------------------------------------------------------------------


def _raised(exc: BaseException, binder: Binder) -> dict[str, Any]:
    if isinstance(exc, IntegrityError | relate_db.IntegrityError):
        return {"raised": "integrity"}
    return {"raised": type(exc).__name__, "message": binder.text(str(exc))}


class Run:
    """One implementation's pass over a scenario."""

    def __init__(self, impl: LayersImplementation, clock: Clock) -> None:
        self.impl = impl
        self.binder = Binder()
        self.binder.reserve(MISSING, "<missing>")
        self.normaliser = make_normaliser(
            self.binder, clock, catalog_scenario.LITERAL_TIMESTAMPS
        )
        self.names = Names(impl.base)
        self.steps_run = 0
        self.failures = 0
        self._graph: dict[str, Any] | None = None
        self._public: dict[str, Any] = {}

    def step(self, step: Step, data: dict[str, Any], operation: str) -> dict[str, Any]:
        base = self.impl.base
        started = datetime.now(UTC)
        undone = self.impl.undone if step.undone else contextlib.nullcontext
        with base.routed(), self.impl.vectors(), undone():
            del self.impl.vector_calls[:]
            try:
                returned = step.run(self.impl, self.names, data)
                failure = None
            except Exception as exc:  # noqa: BLE001 - a raising step is a recorded fact
                failure = exc
            self.steps_run += 1
            self.failures += failure is not None
            graph = self.impl.read_graph(base.statements)
            gate = base.gate.check(operation, started) if base.gate else []
            self.binder.bind_new(graph.identities)
            try:
                normalised = normalise_graph(graph, self.normaliser)
            except OracleError as exc:
                normalised = {"oracle": str(exc)}
            if normalised != self._graph:
                try:
                    public = read_public(self.impl, graph)
                    self._public = {
                        key: self.normaliser.value(value, f"public|{key}")
                        for key, value in public.items()
                    }
                except OracleError as exc:
                    self._public = {"oracle": str(exc)}
            self._graph = normalised
            if failure is not None:
                outcome = _raised(failure, self.binder)
            else:
                try:
                    outcome = {"returned": self._returned(returned)}
                except OracleError as exc:
                    outcome = {"oracle": str(exc)}
            outcome["vectors"] = list(self.impl.vector_calls)
        return {
            "outcome": outcome,
            "fails_as_declared": (failure is not None) == step.fails,
            "graph": normalised,
            "public": self._public,
            "provenance": gate,
        }

    def _returned(self, returned: Any) -> Any:
        from auto_ontology.server.model_interchange.schemas import (
            AutoOntologyModelDocument,
        )

        if isinstance(returned, AutoOntologyModelDocument):
            return canonical_yaml(returned, self.binder)
        return self.normaliser.returned(_without_times(returned))


def compare(
    scenario: list[Step], catalogs: dict[str, dict[str, Any]], base: Any
) -> tuple[list[Run], list[str]]:
    """Run *scenario* on RonDB and on relate, step by step, in a new graph
    job under *base*; return both runs and every difference found."""
    from auto_ontology.dal import types as dal_types

    clock = Clock()
    rondb_impl, relate_impl = rondb(), relate()
    clean_rondb(catalog_scenario.STATEMENTS, [])
    runs = [Run(rondb_impl, clock), Run(relate_impl, clock)]
    differences: list[str] = []
    try:
        with (
            support.graph_job(base) as job,
            mock.patch.object(dal_types, "datetime", SimpleNamespace(now=clock.now)),
        ):
            support.index_foreign_lookups()
            for index, step in enumerate(scenario, start=1):
                clock.advance()
                job.operation_id = f"step-{index}"
                expected, actual = (
                    run.step(step, catalogs, job.operation_id) for run in runs
                )
                if actual["provenance"]:
                    differences.append(
                        f"step {index} {step.name}: provenance on relate\n"
                        + "\n".join(actual["provenance"][:40])
                    )
                for run, record in zip(runs, (expected, actual), strict=True):
                    if not record["fails_as_declared"]:
                        differences.append(
                            f"step {index} {step.name} on {run.impl.name}: "
                            f"declared fails={step.fails}, got {record['outcome']}"
                        )
                for section in ("outcome", "graph", "public"):
                    if expected[section] != actual[section]:
                        differences.append(
                            difference(
                                expected[section],
                                actual[section],
                                f"step {index} {step.name}: {section} differs "
                                "(- RonDB, + relate)",
                                lines=120,
                            )
                        )
    finally:
        clean_rondb(
            catalog_scenario.STATEMENTS | rondb_impl.base.statements,
            rondb_impl.base.overlay.created_tags,
        )
    return runs, differences


def provenance(
    scenario: list[Step], catalogs: dict[str, dict[str, Any]], base: Any
) -> list[str]:
    """*scenario* on relate alone, under the provenance gate: what
    :func:`compare` checks of provenance, without RonDB or the public reads,
    so a change to a write path is checked in seconds."""
    impl = relate()
    names = Names(impl.base)
    problems: list[str] = []
    with support.graph_job(base) as job:
        support.index_foreign_lookups()
        for index, step in enumerate(scenario, start=1):
            job.operation_id = f"step-{index}"
            started = datetime.now(UTC)
            with impl.base.routed(), impl.vectors():
                try:
                    step.run(impl, names, catalogs)
                except Exception:  # noqa: BLE001 - the comparison checks outcomes
                    assert step.fails, step.name
            problems += [
                f"step {index} {step.name}: {line}"
                for line in impl.base.gate.check(job.operation_id, started)
            ]
    return problems
