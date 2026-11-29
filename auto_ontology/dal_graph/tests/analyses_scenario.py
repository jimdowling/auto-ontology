# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The analyses group's scenario: what its differential test runs on both
stores.

The two fixture catalogs of :mod:`.catalog_scenario` are ingested, Terms,
zones and a tag are hung on them through the overlay, and then the app's
writes run as its services drive them: a person, a model and the query
history create SQL attributes (``add_query`` with the attribute, then
``link_to_term``), a person edits them, certifies them, moves one to another
Term and deletes one; custom analyses are created, edited and deleted, one of
them over a statement of the query history; the suggestion step stores
questions, a person certifies and rejects them; PQL analyses and acronyms are
created, overwritten and deleted; a zone is disabled and a table read by
attributes and analyses is deleted under them.

After every step :func:`read_public` asks every public read of the group what
it answers, under the order that read promises.
"""

from __future__ import annotations

import contextlib
import importlib
from collections.abc import Callable
from dataclasses import dataclass, field
from types import ModuleType
from typing import Any
from unittest import mock

from auto_ontology.dal_graph.tests import catalog_scenario, differential
from auto_ontology.dal_graph.tests.catalog_scenario import (
    CHINOOK,
    DIALECTS,
    PAGILA,
    RENTALS,
    Names,
)
from auto_ontology.dal_graph.tests.differential import Implementation, Row
from auto_ontology.dal_graph.tests.terms_scenario import _without_times
from dev_tools.fixtures.write_golden.normalise import exact, ordered
from dev_tools.fixtures.write_golden.observer import Graph

#: Every SqlAttribute, CustomAnalysis and PqlAnalysis the scenario makes is
#: named so, and every Acronym starts with :data:`ACRONYM_PREFIX`: how the
#: RonDB reader and the clean-up find them.
PREFIX = "b2 "
ACRONYM_PREFIX = "B2"
MODEL = "b2-model"
MISSING = "00000000-0000-4000-8000-00000000dead"

#: The Terms the attributes belong to, named as the catalog overlay names them.
TERMS = ("port Customer", "port Film", "port Track")

#: ``(memo key, name, Term, database, expression, source)``.
_ATTRIBUTES = (
    (
        "email",
        "b2 customer email",
        "port Customer",
        PAGILA,
        "SELECT lower(email) AS b2_email FROM customer",
        "manual",
    ),
    (
        "rentals",
        "b2 rentals per customer",
        "port Customer",
        PAGILA,
        "SELECT customer_id, count(rental_id) AS b2_rentals FROM rental "
        "GROUP BY customer_id",
        "manual",
    ),
    (
        "joined",
        "b2 customer rentals",
        "port Customer",
        PAGILA,
        "SELECT c.email, count(r.rental_id) AS b2_n FROM customer c "
        "JOIN rental r ON r.customer_id = c.customer_id GROUP BY c.email",
        "manual",
    ),
    (
        "rentals again",
        "b2 rentals of films",
        "port Film",
        PAGILA,
        "SELECT customer_id, count(rental_id) AS b2_rentals FROM rental "
        "GROUP BY customer_id",
        "bridgeTable",
    ),
)
TITLES = "SELECT upper(title) AS b2_title FROM film"
TITLES_LOWER = "SELECT lower(title) AS b2_title FROM film"
GENRES = (
    "SELECT t.Name, g.Name AS b2_genre FROM Track t JOIN Genre g "
    "ON t.GenreId = g.GenreId"
)
SPEND = "SELECT customer_id, sum(amount) AS b2_spend FROM payment GROUP BY customer_id"
INVOICES = "SELECT CustomerId, count(InvoiceId) AS b2_invoices FROM Invoice GROUP BY CustomerId"
INVOICES_AGAIN = (
    "SELECT CustomerId, count(*) AS b2_invoice_count FROM Invoice GROUP BY CustomerId"
)
FILMS_AND_RENTALS = (
    "SELECT f.title, count(r.rental_id) AS b2_rented FROM film f "
    "JOIN inventory i ON i.film_id = f.film_id "
    "JOIN rental r ON r.inventory_id = i.inventory_id GROUP BY f.title"
)
STATEMENTS = {
    *(expression for *_, expression, _ in _ATTRIBUTES),
    TITLES,
    TITLES_LOWER,
    GENRES,
    SPEND,
    INVOICES,
    INVOICES_AGAIN,
    FILMS_AND_RENTALS,
}

_LABELS = ("SqlAttribute", "CustomAnalysis", "PqlAnalysis", "Acronym")


# ---------------------------------------------------------------------------
# The implementations
# ---------------------------------------------------------------------------


@dataclass
class AnalysesImplementation:
    """The analyses group on one store, over that store's catalog group."""

    base: Implementation
    sql_attributes: ModuleType
    custom_analyses: ModuleType
    pql_analyses: ModuleType
    #: ``dal.settings`` on RonDB, ``dal_graph.acronyms`` on relate.
    acronyms: ModuleType
    zones: ModuleType
    read_graph: Callable[[set[str]], Graph]
    #: A person's writes, as a writing request stamps them.
    person: Callable[[], contextlib.AbstractContextManager[None]]
    #: What compilation's model or the suggestion step's model writes.
    model: Callable[[], contextlib.AbstractContextManager[None]]
    #: What is learnt from the query history.
    history: Callable[[], contextlib.AbstractContextManager[None]]
    memo: dict[str, Any] = field(default_factory=dict)

    @property
    def name(self) -> str:
        return self.base.name


def _modules(prefix: str, acronyms: str) -> dict[str, ModuleType]:
    found = {
        name: importlib.import_module(f"{prefix}.{name}")
        for name in ("sql_attributes", "custom_analyses", "pql_analyses", "zones")
    }
    found["acronyms"] = importlib.import_module(f"{prefix}.{acronyms}")
    return found


def rondb() -> AnalysesImplementation:
    return AnalysesImplementation(
        base=differential.rondb(),
        read_graph=rondb_graph,
        person=contextlib.nullcontext,
        model=contextlib.nullcontext,
        history=contextlib.nullcontext,
        **_modules("auto_ontology.dal", "settings"),
    )


def relate() -> AnalysesImplementation:
    from auto_ontology.store import provenance
    from auto_ontology.store.provenance import Source

    return AnalysesImplementation(
        base=differential.relate(),
        read_graph=relate_graph,
        person=lambda: provenance.source(Source.PERSON),
        model=lambda: provenance.source(Source.MODEL, MODEL),
        history=lambda: provenance.source(Source.QUERY_HISTORY),
        **_modules("auto_ontology.dal_graph", "acronyms"),
    )


# ---------------------------------------------------------------------------
# The graph
# ---------------------------------------------------------------------------

_PROJECTIONS = {
    "SqlAttribute": (
        "name",
        "description",
        "expression",
        "source",
        "certified",
        "owner_id",
        "description_suggestion",
        "pii_processed",
        "created",
        "modified",
        "created_by",
        "modified_by",
        "imported_id",
    ),
    "CustomAnalysis": (
        "name",
        "description",
        "imported_id",
        "origin",
        "state",
        "structured_query",
    ),
    "PqlAnalysis": ("name", "description", "pql", "imported_id"),
    "Acronym": ("name", "description", "created_at", "updated_at"),
}
#: Links this group reads in full on both stores, replacing the catalog
#: reader's partial view of them.
_LINKS = ("SQL_PROPERTY_OF", "ATTRIBUTE_HAS_SQL", "ANALYSIS_HAS_SQL", "TAGGED")


def _with_analyses(
    graph: Graph,
    nodes: dict[str, list[Row]],
    links: dict[str, list[tuple[str, str, Row]]],
) -> Graph:
    """*graph*, the catalog reader's, with this group's nodes and links read
    in full in place of its partial view of them."""
    graph.identities = [
        identity for identity in graph.identities if identity[0] not in _LABELS
    ]
    for kind in _LABELS:
        graph.nodes[kind] = {}
        for row in nodes.get(kind, []):
            graph.nodes[kind][row["id"]] = {
                name: row.get(name) for name in _PROJECTIONS[kind]
            }
            graph.identities.append((kind, str(row["name"]), row["id"]))
    for kind in _LINKS:
        graph.links[kind] = links.get(kind, [])
    return graph


def rondb_graph(statements: set[str]) -> Graph:
    """DIRECT TABLE READ of what the scenario made on RonDB."""
    from sqlalchemy import select

    from auto_ontology.dal import schema as s
    from auto_ontology.dal_graph.tests.differential import _rows, _where_in

    graph = differential._rondb_graph(statements)
    nodes = {
        "SqlAttribute": _rows(
            select(s.sql_attribute).where(s.sql_attribute.c.name.like(f"{PREFIX}%"))
        ),
        "CustomAnalysis": _rows(
            select(s.custom_analysis).where(s.custom_analysis.c.name.like(f"{PREFIX}%"))
        ),
        "PqlAnalysis": _rows(
            select(s.pql_analysis).where(s.pql_analysis.c.name.like(f"{PREFIX}%"))
        ),
        "Acronym": _rows(
            select(s.acronyms).where(s.acronyms.c.name.like(f"{ACRONYM_PREFIX}%"))
        ),
    }
    attribute_ids = [row["id"] for row in nodes["SqlAttribute"]]
    analysis_ids = [row["id"] for row in nodes["CustomAnalysis"]]

    def pairs(table: Any, source: str, target: str, ids: list[str]) -> list:
        return [(row[source], row[target], {}) for row in _where_in(table, source, ids)]

    in_scope = {
        *graph.nodes["Table"],
        *graph.nodes["Column"],
        *graph.nodes.get("Term", {}),
        *attribute_ids,
    }
    tagged = []
    for row in _where_in(s.tag_target, "tag_id", sorted(graph.nodes.get("Tag", {}))):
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
        if target in in_scope:
            tagged.append((target, row["tag_id"], {}))
    links = {
        "SQL_PROPERTY_OF": pairs(
            s.sql_attribute__term, "attribute_id", "term_id", attribute_ids
        ),
        "ATTRIBUTE_HAS_SQL": pairs(
            s.sql_attribute__sql, "attribute_id", "sql_query_id", attribute_ids
        ),
        "ANALYSIS_HAS_SQL": pairs(
            s.custom_analysis__sql, "analysis_id", "sql_query_id", analysis_ids
        ),
        "TAGGED": tagged,
    }
    return _with_analyses(graph, nodes, links)


def relate_graph(statements: set[str]) -> Graph:
    """Every node and relationship of the bound graph, without provenance."""
    from auto_ontology.store import cypher, graph_schema

    graph = differential._relate_graph(statements)
    nodes: dict[str, list[Row]] = {}
    for label in _LABELS:
        model = graph_schema.node(label)
        for row in cypher.read(f"MATCH (n:{label}) RETURN properties(n) AS p"):
            nodes.setdefault(label, []).append(
                {**model.row(row["p"]), "id": row["p"]["id"]}
            )

    ours = {
        ("PROPERTY_OF", "SqlAttribute", "Term"): "SQL_PROPERTY_OF",
        ("HAS_SQL", "SqlAttribute", "Sql"): "ATTRIBUTE_HAS_SQL",
        ("HAS_SQL", "CustomAnalysis", "Sql"): "ANALYSIS_HAS_SQL",
    }
    links: dict[str, list[tuple[str, str, Row]]] = {kind: [] for kind in _LINKS}
    handled: set[tuple[str, str, str]] = set()
    for row in cypher.read(
        "MATCH (a)-[r]->(b)\n"
        "RETURN type(r) AS type, labels(a)[0] AS a, labels(b)[0] AS b,\n"
        "  a.id AS source, b.id AS target"
    ):
        kind = ours.get((row["type"], row["a"], row["b"]))
        if row["type"] == "TAGGED":
            kind = "TAGGED"
        if kind is None:
            continue
        links[kind].append((row["source"], row["target"], {}))
        handled.add((row["source"], row["type"], row["target"]))

    if "UNEXPECTED" in graph.links:
        left = [
            (source, target, props)
            for source, target, props in graph.links["UNEXPECTED"]
            if (source, props["type"], target) not in handled
        ]
        if left:
            graph.links["UNEXPECTED"] = left
        else:
            del graph.links["UNEXPECTED"]
    return _with_analyses(graph, nodes, links)


def clean_rondb(statements: set[str], tags: list[str]) -> None:
    """Delete what a run of the scenario leaves on RonDB: the catalog
    overlay's, the statements, a ``PII`` tag another test left, and this
    group's nodes by name."""
    from sqlalchemy import delete

    from auto_ontology.dal import schema as s
    from auto_ontology.dal.session import store

    differential.clean_rondb(statements, tags, pii=True)
    for table in (s.sql_attribute, s.custom_analysis, s.pql_analysis):
        store().query_write(delete(table).where(table.c.name.like(f"{PREFIX}%")))
    store().query_write(
        delete(s.acronyms).where(s.acronyms.c.name.like(f"{ACRONYM_PREFIX}%"))
    )


# ---------------------------------------------------------------------------
# The writes as the services make them
# ---------------------------------------------------------------------------


def _parsed(impl: AnalysesImplementation, database: str, sql: str) -> Any:
    """*sql* parsed against *database*'s catalog, as ``validate_sql`` does."""
    from auto_ontology.catalog.sql_parse import parse_query_single
    from auto_ontology.retrieval.data_access.graph_schemas import get_schemas_by_ids

    schemas = get_schemas_by_ids(
        impl.base.datasources.fetch_schema_ids_for_database(database)
    )
    query = parse_query_single(sql=sql, schemas=schemas, dialects=[DIALECTS[database]])
    assert query is not None, sql
    return query


def _persist(impl: AnalysesImplementation, node: Any, sql: str, query: Any) -> None:
    """The owner, its statement and ``HAS_SQL`` between them, as
    ``_persist_attr_with_sql`` and ``_persist_analysis_with_sql`` write them."""
    from auto_ontology.catalog.constants import Props

    impl.base.statements.add(sql)
    query.sql_node.match_props = {"sql_full_query": sql}
    query.edges.append((node, query.sql_node, {Props.ANALYSIS_ID: node.get_id()}))
    impl.base.queries.add_query(query.get_edges())


def create_sql_attribute(
    impl: AnalysesImplementation,
    names: Names,
    *,
    name: str,
    term: str,
    database: str,
    expression: str,
    source: str = "manual",
    description: str = "",
    owner_id: str | None = None,
    created_by: str | None = None,
) -> str:
    """``server.sql_attributes.service.create_sql_attribute`` on *impl*."""
    from auto_ontology.catalog.model import CatalogNode

    sa = impl.sql_attributes
    term_id = impl.memo[f"term {term}"]
    if sa.find_attr_by_name(name, exclude_id=None) is not None:
        raise sa.SqlAttributeNameConflict(name)
    if (
        sa.find_attr_by_expression(
            term_id=term_id, expression=expression, exclude_id=None
        )
        is not None
    ):
        raise sa.SqlAttributeExpressionConflict("SQL snippet already exists")
    query = _parsed(impl, database, expression)
    props = {
        "name": name,
        "description": description,
        "expression": expression,
        "source": source,
    }
    if owner_id is not None:
        props["owner_id"] = owner_id
    if created_by is not None:
        props["created_by"] = created_by
    node = CatalogNode(
        name=name, label="SqlAttribute", props=props, match_props={"name": name}
    )
    _persist(impl, node, expression, query)
    sa.link_to_term(node.get_id(), term_id)
    return node.get_id()


def change_sql_attribute_expression(
    impl: AnalysesImplementation,
    attr_id: str,
    *,
    name: str,
    term: str,
    database: str,
    expression: str,
    modified_by: str,
) -> None:
    """``update_sql_attribute`` of the service with an expression: the
    statement replaced, the record rewritten, the Term relinked."""
    from auto_ontology.catalog.model import CatalogNode

    sa = impl.sql_attributes
    query = _parsed(impl, database, expression)
    sa.detach_existing_sql_edges(attr_id)
    sa.clear_sql_attribute_description_suggestion(attr_id)
    sa.update_sql_attribute(
        attr_id,
        name=name,
        description="",
        expression=expression,
        source="manual",
        modified_by=modified_by,
        touch=True,
    )
    node = CatalogNode(
        name=name,
        label="SqlAttribute",
        props={
            "name": name,
            "description": "",
            "expression": expression,
            "source": "manual",
        },
        match_props={"id": attr_id},
        existing_id=attr_id,
    )
    _persist(impl, node, expression, query)
    sa.link_to_term(attr_id, impl.memo[f"term {term}"])


def create_custom_analysis(
    impl: AnalysesImplementation,
    *,
    name: str,
    description: str,
    database: str,
    sql: str,
) -> str:
    """``server.custom_analyses.service.create_custom_analysis`` on *impl*,
    without the embedding."""
    from auto_ontology.catalog.model import CatalogNode

    ca = impl.custom_analyses
    if ca.find_analysis_by_name(name, exclude_id=None) is not None:
        raise ca.CustomAnalysisNameConflict(name)
    if ca.find_analysis_by_sql(sql, exclude_id=None) is not None:
        raise ca.CustomAnalysisSqlConflict(sql)
    query = _parsed(impl, database, sql)
    node = CatalogNode(
        name=name,
        label="CustomAnalysis",
        props={"name": name, "description": description},
        match_props={"name": name},
    )
    _persist(impl, node, sql, query)
    return node.get_id()


def update_custom_analysis(
    impl: AnalysesImplementation,
    analysis_id: str,
    *,
    name: str,
    description: str,
    database: str,
    sql: str,
) -> bool:
    """``server.custom_analyses.service.update_custom_analysis`` on *impl*,
    without the embedding."""
    from auto_ontology.catalog.model import CatalogNode

    ca = impl.custom_analyses
    if ca.get_custom_analysis_by_id(analysis_id) is None:
        return False
    if ca.find_analysis_by_name(name, exclude_id=analysis_id) is not None:
        raise ca.CustomAnalysisNameConflict(name)
    if ca.find_analysis_by_sql(sql, exclude_id=analysis_id) is not None:
        raise ca.CustomAnalysisSqlConflict(sql)
    query = _parsed(impl, database, sql)
    ca.detach_existing_sql_edges(analysis_id)
    node = CatalogNode(
        name=name,
        label="CustomAnalysis",
        props={"name": name, "description": description},
        match_props={"id": analysis_id},
        existing_id=analysis_id,
        override_existing_props={"name": name, "description": description},
    )
    _persist(impl, node, sql, query)
    return True


def suggestion(database: str, name: str, source: str) -> dict[str, Any]:
    """A ``structured_query`` as ``hopsworks.semantic_suggest`` stores it."""
    return {
        "database": database,
        "name": name,
        "question": f"{name} in {database}?",
        "metrics": ["total_revenue"],
        "group_by": ["customer_id__country"],
        "where": [],
        "order_by": ["-total_revenue"],
        "limit": 10,
        "why": "Where the money comes from.",
        "source": source,
        "model": MODEL if source == "model" else None,
    }


# ---------------------------------------------------------------------------
# The steps
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Step:
    name: str
    run: Callable[[AnalysesImplementation, Names, dict[str, Any]], Any]
    #: A step that must raise on both.
    fails: bool = False


STEPS: list[Step] = []


def step(name: str, *, fails: bool = False) -> Callable[[Callable], Callable]:
    def register(run: Callable) -> Callable:
        assert all(known.name != name for known in STEPS), name
        STEPS.append(Step(name, run, fails))
        return run

    return register


def _pagila(names: Names, table: str) -> str:
    return names.table(f"{PAGILA}.public.{table}")


@step("ingest.pagila")
def _(impl: AnalysesImplementation, names: Names, data: dict[str, Any]) -> Any:
    return catalog_scenario._ingest(impl.base, data[PAGILA])


@step("ingest.chinook")
def _(impl: AnalysesImplementation, names: Names, data: dict[str, Any]) -> Any:
    return catalog_scenario._ingest(impl.base, data[CHINOOK])


@step("overlay")
def _(impl: AnalysesImplementation, names: Names, data: dict[str, Any]) -> Any:
    o = impl.base.overlay
    for term in TERMS:
        impl.memo[f"term {term}"] = o.term(term, f"The {term}.")
    impl.memo["zone rentals"] = o.zone(
        "port rentals", "table", _pagila(names, "rental")
    )
    impl.memo["zone music"] = o.zone("port music", "database", names.database(CHINOOK))
    impl.memo["zone analytics"] = o.zone(
        "port analytics", "schema", names.schema(f"{PAGILA}.public")
    )
    impl.memo["tag finance"] = o.tag("port finance")


@step("sql_attributes.create_by_a_person")
def _(impl: AnalysesImplementation, names: Names, data: dict[str, Any]) -> Any:
    out = {}
    with impl.person():
        for key, name, term, database, expression, source in _ATTRIBUTES:
            impl.memo[f"attribute {key}"] = out[key] = create_sql_attribute(
                impl,
                names,
                name=name,
                term=term,
                database=database,
                expression=expression,
                source=source,
                description=f"The {key}." if key != "joined" else "",
                owner_id="alice" if key == "email" else None,
                created_by="alice",
            )
    return out


@step("sql_attributes.create_by_the_model")
def _(impl: AnalysesImplementation, names: Names, data: dict[str, Any]) -> Any:
    with impl.model():
        impl.memo["attribute titles"] = create_sql_attribute(
            impl,
            names,
            name="b2 film titles",
            term="port Film",
            database=PAGILA,
            expression=TITLES,
            source="sql",
            description="Titles in capitals.",
        )
    return impl.memo["attribute titles"]


@step("sql_attributes.create_from_the_query_history")
def _(impl: AnalysesImplementation, names: Names, data: dict[str, Any]) -> Any:
    with impl.history():
        impl.memo["attribute genres"] = create_sql_attribute(
            impl,
            names,
            name="b2 track genre",
            term="port Track",
            database=CHINOOK,
            expression=GENRES,
            source="sql",
        )
    return impl.memo["attribute genres"]


@step("sql_attributes.create_a_taken_name", fails=True)
def _(impl: AnalysesImplementation, names: Names, data: dict[str, Any]) -> Any:
    with impl.person():
        create_sql_attribute(
            impl,
            names,
            name="b2 film titles",
            term="port Customer",
            database=PAGILA,
            expression=TITLES_LOWER,
        )


@step("sql_attributes.create_an_equivalent_expression", fails=True)
def _(impl: AnalysesImplementation, names: Names, data: dict[str, Any]) -> Any:
    with impl.person():
        create_sql_attribute(
            impl,
            names,
            name="b2 email again",
            term="port Customer",
            database=PAGILA,
            expression="select LOWER(email)   as b2_email from customer",
        )


@step("overlay.tag")
def _(impl: AnalysesImplementation, names: Names, data: dict[str, Any]) -> Any:
    impl.base.overlay.tagged(
        impl.memo["tag finance"], "sql_attribute", impl.memo["attribute email"]
    )


@step("sql_attributes.edit")
def _(impl: AnalysesImplementation, names: Names, data: dict[str, Any]) -> Any:
    sa = impl.sql_attributes
    m = impl.memo
    with impl.person():
        sa.update_sql_attribute(
            m["attribute email"],
            description="Lower case.",
            certified=True,
            owner_id="bob",
            set_owner=True,
            modified_by="bob",
            touch=True,
        )
        sa.update_sql_attribute(m["attribute rentals"], name="b2 rental totals")
        sa.update_sql_attribute(m["attribute joined"])
        sa.update_sql_attribute(MISSING, certified=True)
        sa.update_sql_attribute(m["attribute titles"], certified=False)
        sa.update_sql_attribute(
            m["attribute rentals again"], set_owner=True, owner_id=None
        )
    with impl.model():
        sa.set_sql_attribute_description_suggestion(
            m["attribute joined"], "Rentals by address."
        )
        sa.set_sql_attribute_description_suggestion(
            m["attribute rentals"], "Rentals per customer."
        )
        sa.set_sql_attribute_description_suggestion(
            m["attribute titles"], "Every title."
        )


@step("sql_attributes.clear_suggestions")
def _(impl: AnalysesImplementation, names: Names, data: dict[str, Any]) -> Any:
    sa = impl.sql_attributes
    with impl.person():
        sa.clear_sql_attribute_description_suggestions_for_term(
            impl.memo["term port Customer"]
        )
        sa.clear_sql_attribute_description_suggestion(impl.memo["attribute email"])
        sa.clear_sql_attribute_description_suggestions_for_term(MISSING)


@step("sql_attributes.rename_onto_a_taken_name", fails=True)
def _(impl: AnalysesImplementation, names: Names, data: dict[str, Any]) -> Any:
    with impl.base.transaction(), impl.person():
        impl.sql_attributes.update_sql_attribute(
            impl.memo["attribute joined"], name="b2 film titles"
        )


@step("sql_attributes.link_to_a_missing_term", fails=True)
def _(impl: AnalysesImplementation, names: Names, data: dict[str, Any]) -> Any:
    with impl.base.transaction(), impl.person():
        impl.sql_attributes.link_to_term(impl.memo["attribute email"], MISSING)


@step("sql_attributes.change_expression_and_term")
def _(impl: AnalysesImplementation, names: Names, data: dict[str, Any]) -> Any:
    with impl.person():
        change_sql_attribute_expression(
            impl,
            impl.memo["attribute titles"],
            name="b2 film titles",
            term="port Customer",
            database=PAGILA,
            expression=TITLES_LOWER,
            modified_by="carol",
        )
        impl.sql_attributes.link_to_term(
            impl.memo["attribute titles"], impl.memo["term port Customer"]
        )


@step("custom_analyses.create")
def _(impl: AnalysesImplementation, names: Names, data: dict[str, Any]) -> Any:
    out = {}
    with impl.person():
        for key, name, description, database, sql in (
            ("spend", "b2 alpha spend", "Spend per customer.", PAGILA, SPEND),
            ("rentals", "b2 Beta rentals", "", PAGILA, RENTALS),
            ("invoices", "b2 invoices", "Invoices per customer.", CHINOOK, INVOICES),
            (
                "films",
                "b2 films rented",
                "Rentals per film.",
                PAGILA,
                FILMS_AND_RENTALS,
            ),
        ):
            impl.memo[f"analysis {key}"] = out[key] = create_custom_analysis(
                impl, name=name, description=description, database=database, sql=sql
            )
    return out


@step("custom_analyses.create_a_taken_sql", fails=True)
def _(impl: AnalysesImplementation, names: Names, data: dict[str, Any]) -> Any:
    with impl.person():
        create_custom_analysis(
            impl, name="b2 spend again", description="", database=PAGILA, sql=SPEND
        )


@step("suggestions.store")
def _(impl: AnalysesImplementation, names: Names, data: dict[str, Any]) -> Any:
    ca = impl.custom_analyses
    out = {}
    with impl.model():
        for key, database in (("revenue", PAGILA), ("tracks", CHINOOK)):
            name = f"b2 suggested {key}"
            out[key] = ca.insert_suggestion(
                name, f"Why {key}.", suggestion(database, name, "model")
            )
            impl.memo[f"suggestion {key}"] = out[key]["id"]
    with impl.history():
        name = "b2 Suggested history"
        out["history"] = ca.insert_suggestion(
            name, None, suggestion(PAGILA, name, "history")
        )
        impl.memo["suggestion history"] = out["history"]["id"]
    return out


@step("suggestions.store_a_taken_name", fails=True)
def _(impl: AnalysesImplementation, names: Names, data: dict[str, Any]) -> Any:
    with impl.model():
        impl.custom_analyses.insert_suggestion(
            "b2 alpha spend", None, suggestion(PAGILA, "b2 alpha spend", "model")
        )


@step("suggestions.certify_and_reject")
def _(impl: AnalysesImplementation, names: Names, data: dict[str, Any]) -> Any:
    ca = impl.custom_analyses
    m = impl.memo
    with impl.person():
        return {
            "certified": ca.set_suggestion_state(m["suggestion revenue"], "certified"),
            "rejected": ca.set_suggestion_state(m["suggestion history"], "rejected"),
            "again": ca.set_suggestion_state(m["suggestion revenue"], "certified"),
            "not a suggestion": ca.set_suggestion_state(
                m["analysis spend"], "rejected"
            ),
            "missing": ca.set_suggestion_state(MISSING, "certified"),
        }


@step("suggestions.an_unknown_state", fails=True)
def _(impl: AnalysesImplementation, names: Names, data: dict[str, Any]) -> Any:
    with impl.person():
        impl.custom_analyses.set_suggestion_state(
            impl.memo["suggestion tracks"], "maybe"
        )


@step("custom_analyses.update")
def _(impl: AnalysesImplementation, names: Names, data: dict[str, Any]) -> Any:
    with impl.person():
        return [
            update_custom_analysis(
                impl,
                impl.memo["analysis invoices"],
                name="b2 invoice counts",
                description="Invoices, counted.",
                database=CHINOOK,
                sql=INVOICES_AGAIN,
            ),
            update_custom_analysis(
                impl, MISSING, name="b2 x", description="", database=PAGILA, sql=SPEND
            ),
        ]


@step("custom_analyses.detach")
def _(impl: AnalysesImplementation, names: Names, data: dict[str, Any]) -> Any:
    with impl.person():
        impl.custom_analyses.detach_existing_sql_edges(impl.memo["analysis films"])


@step("pql_analyses.upsert")
def _(impl: AnalysesImplementation, names: Names, data: dict[str, Any]) -> Any:
    import uuid

    pa = impl.pql_analyses
    with impl.person():
        for key, name, description, pql in (
            ("churn", "b2 churn", "Who will churn?", "PREDICT COUNT(rental.*, 0, 30)"),
            ("upsell", "b2 Upsell", None, "PREDICT SUM(payment.amount, 0, 30)"),
            ("Alpha", "b2 Alpha", "  ", " PREDICT x "),
        ):
            impl.memo[f"pql {key}"] = str(uuid.uuid4())
            pa.upsert_pql_analysis_node(impl.memo[f"pql {key}"], name, description, pql)


@step("pql_analyses.overwrite_and_twin")
def _(impl: AnalysesImplementation, names: Names, data: dict[str, Any]) -> Any:
    import uuid

    pa = impl.pql_analyses
    with impl.person():
        pa.upsert_pql_analysis_node(
            impl.memo["pql churn"], "b2 churn", None, "PREDICT COUNT(rental.*, 0, 60)"
        )
        pa.upsert_pql_analysis_node(
            impl.memo["pql upsell"],
            "b2 Upsell",
            None,
            "PREDICT SUM(payment.amount, 0, 30)",
        )
        impl.memo["pql twin"] = str(uuid.uuid4())
        pa.upsert_pql_analysis_node(
            impl.memo["pql twin"], "b2 Churn", "The same, by name.", "PREDICT y"
        )


@step("pql_analyses.delete")
def _(impl: AnalysesImplementation, names: Names, data: dict[str, Any]) -> Any:
    with impl.person():
        impl.pql_analyses.delete_pql_analysis_node(impl.memo["pql Alpha"])
        impl.pql_analyses.delete_pql_analysis_node(MISSING)


@step("acronyms.create_arr")
def _(impl: AnalysesImplementation, names: Names, data: dict[str, Any]) -> Any:
    with impl.person():
        impl.memo["acronym ARR"] = impl.acronyms.create_acronym(
            "B2ARR", "Annual recurring revenue"
        )
        return impl.memo["acronym ARR"]


@step("acronyms.create_mrr")
def _(impl: AnalysesImplementation, names: Names, data: dict[str, Any]) -> Any:
    with impl.person():
        impl.memo["acronym MRR"] = impl.acronyms.create_acronym("B2MRR")
        return impl.memo["acronym MRR"]


@step("acronyms.create_lower_case")
def _(impl: AnalysesImplementation, names: Names, data: dict[str, Any]) -> Any:
    with impl.person():
        impl.memo["acronym arr"] = impl.acronyms.create_acronym("B2arr", "Not ARR.")
        return impl.memo["acronym arr"]


@step("acronyms.create_a_taken_name", fails=True)
def _(impl: AnalysesImplementation, names: Names, data: dict[str, Any]) -> Any:
    with impl.base.transaction(), impl.person():
        impl.acronyms.create_acronym("B2ARR", "Again")


@step("acronyms.update")
def _(impl: AnalysesImplementation, names: Names, data: dict[str, Any]) -> Any:
    a = impl.acronyms
    with impl.person():
        return [
            a.update_acronym(
                impl.memo["acronym MRR"]["id"], description="Monthly recurring revenue"
            ),
            a.update_acronym(impl.memo["acronym arr"]["id"], name="B2Arr"),
            a.update_acronym(MISSING, description="x"),
        ]


@step("acronyms.rename_onto_a_taken_name", fails=True)
def _(impl: AnalysesImplementation, names: Names, data: dict[str, Any]) -> Any:
    with impl.base.transaction(), impl.person():
        impl.acronyms.update_acronym(impl.memo["acronym MRR"]["id"], name="B2ARR")


@step("acronyms.delete")
def _(impl: AnalysesImplementation, names: Names, data: dict[str, Any]) -> Any:
    a = impl.acronyms
    with impl.person():
        return [
            a.delete_acronym(impl.memo["acronym arr"]["id"]),
            a.delete_acronym(impl.memo["acronym arr"]["id"]),
        ]


@step("zones.disable_rentals")
def _(impl: AnalysesImplementation, names: Names, data: dict[str, Any]) -> Any:
    with impl.person():
        impl.zones.set_zone_enabled(impl.memo["zone rentals"], False)


@step("sql_attributes.delete")
def _(impl: AnalysesImplementation, names: Names, data: dict[str, Any]) -> Any:
    with impl.person():
        impl.sql_attributes.delete_sql_attribute_node(
            impl.memo["attribute rentals again"]
        )
        impl.sql_attributes.delete_sql_attribute_node(MISSING)


@step("custom_analyses.delete_one_over_the_history")
def _(impl: AnalysesImplementation, names: Names, data: dict[str, Any]) -> Any:
    with impl.person():
        impl.custom_analyses.delete_custom_analysis_node(impl.memo["analysis rentals"])
        impl.custom_analyses.delete_custom_analysis_node(MISSING)


@step("delete.table_read_by_attributes")
def _(impl: AnalysesImplementation, names: Names, data: dict[str, Any]) -> Any:
    impl.base.db.delete_table(_pagila(names, "rental"))


# ---------------------------------------------------------------------------
# The public reads after a step
# ---------------------------------------------------------------------------


@dataclass
class Scope:
    """What the scenario made, by name, from one implementation's graph."""

    databases: dict[str, str]
    tables: dict[str, str]
    terms: dict[str, str]
    zones: dict[str, str]
    attributes: dict[str, str]
    analyses: dict[str, str]
    pqls: dict[str, str]
    acronyms: dict[str, str]

    @classmethod
    def of(cls, graph: Graph) -> Scope:
        by_kind: dict[str, dict[str, str]] = {}
        for kind, key, node_id in graph.identities:
            if node_id in graph.nodes.get(kind, {}):
                by_kind.setdefault(kind, {})[key] = node_id
        return cls(
            databases=by_kind.get("Database", {}),
            tables=by_kind.get("Table", {}),
            terms={k: v for k, v in by_kind.get("Term", {}).items() if k in TERMS},
            zones=by_kind.get("Zone", {}),
            attributes=by_kind.get("SqlAttribute", {}),
            analyses=by_kind.get("CustomAnalysis", {}),
            pqls=by_kind.get("PqlAnalysis", {}),
            acronyms=by_kind.get("Acronym", {}),
        )


def _zone_sets(scope: Scope) -> dict[str, list[str] | None]:
    sets: dict[str, list[str] | None] = {"admin": None, "none": []}
    for label, zone_names in (
        ("rentals", ("port rentals",)),
        ("analytics", ("port analytics",)),
        ("music", ("port music",)),
        ("analytics+music+rentals", ("port analytics", "port music", "port rentals")),
    ):
        ids = [scope.zones.get(name) for name in zone_names]
        if None not in ids:
            sets[label] = ids
    return sets


def _by(rows: list[Row], key: Callable[[Row], Any], what: str, total: bool) -> Any:
    return ordered(rows, key=key, tie=(lambda r: r["id"]) if total else None, what=what)


def _lower_name(row: Row) -> str:
    return (row["name"] or "").lower()


def _with_exact_columns(tables: list[Row]) -> list[Row]:
    """Tables, compared as a set, each with its columns in their order."""
    return [{**table, "columns": exact(table["columns"])} for table in tables]


class _Embedded:
    """Records what an ``embed_*`` function hands to the vector store."""

    def __init__(self) -> None:
        self.rows: list[Row] = []

    def __call__(self, rows: list[Row], *args: Any, **kwargs: Any) -> None:
        self.rows.extend(rows)


def _embedded(call: Callable[[], None]) -> list[Row]:
    recorder = _Embedded()
    with mock.patch("auto_ontology.utils.embedding.embed_rows_into_vdb", recorder):
        call()
    return recorder.rows


def read_public(impl: AnalysesImplementation, graph: Graph) -> dict[str, Any]:
    """Every public read of the group, on what the scenario made."""
    sa, ca, pa, ac = (
        impl.sql_attributes,
        impl.custom_analyses,
        impl.pql_analyses,
        impl.acronyms,
    )
    total = impl.name == "relate"
    scope = Scope.of(graph)
    out: dict[str, Any] = {}
    attribute_ids = sorted(scope.attributes.values())
    analysis_ids = sorted(scope.analyses.values())
    pql_ids = sorted(scope.pqls.values())
    term_ids = sorted(scope.terms.values())
    mine_attributes = set(attribute_ids)
    mine_analyses = set(analysis_ids)

    out["list_sql_attributes"] = exact(
        [r for r in sa.list_sql_attributes() if r["id"] in mine_attributes]
    )
    for label, zone_ids in _zone_sets(scope).items():
        out[f"fetch_sql_attribute_counts[{label}]"] = [
            r
            for r in sa.fetch_sql_attribute_counts(zone_ids)
            if r["term_id"] in term_ids
        ]
        out[f"fetch_sql_attribute_counts[{label}, terms]"] = (
            sa.fetch_sql_attribute_counts(zone_ids, term_ids=term_ids + [MISSING])
        )
        for name, term_id in sorted(scope.terms.items()):
            listed = sa.fetch_sql_attributes_by_term_id(term_id, zone_ids)
            out[f"fetch_sql_attributes_by_term_id:{name}[{label}]"] = _by(
                listed, lambda r: r["name"], "fetch_sql_attributes_by_term_id", total
            )
            out[f"count_sql_attributes_by_term_id:{name}[{label}]"] = (
                sa.count_sql_attributes_by_term_id(term_id, zone_ids)
            )
        for name, attr_id in sorted(scope.attributes.items()):
            out[f"get_full_sql_attribute_by_id:{name}[{label}]"] = (
                sa.get_full_sql_attribute_by_id(attr_id, zone_ids)
            )
        listed = [
            r for r in ca.list_custom_analyses(zone_ids) if r["id"] in mine_analyses
        ]
        out[f"list_custom_analyses[{label}]"] = _by(
            listed, _lower_name, "list_custom_analyses", total
        )
        out[f"count_custom_analyses[{label}, b2]"] = ca.count_custom_analyses(
            zone_ids, search="B2 "
        )
    out["fetch_sql_attribute_counts[terms=[]]"] = sa.fetch_sql_attribute_counts(
        None, term_ids=[]
    )
    for name, term_id in sorted(scope.terms.items()):
        whole = sa.fetch_sql_attributes_by_term_id(term_id)
        pages: list[Row] = []
        for skip in range(0, len(whole) + 2, 2):
            pages.extend(
                sa.fetch_sql_attributes_by_term_id(term_id, skip=skip, limit=2)
            )
        out[f"fetch_sql_attributes_by_term_id[pages]:{name}"] = [
            r["id"] for r in pages
        ] == [r["id"] for r in whole]
    out["get_full_sql_attribute_by_id:missing"] = sa.get_full_sql_attribute_by_id(
        MISSING
    )

    for name, attr_id in sorted(scope.attributes.items()):
        out[f"find_attr_by_name:{name}"] = sa.find_attr_by_name(name, None)
        out[f"find_attr_by_name:{name}[itself]"] = sa.find_attr_by_name(name, attr_id)
        out[f"get_sql_attribute_by_id:{name}"] = sa.get_sql_attribute_by_id(attr_id)
        out[f"fetch_sql_attribute_docs:{name}"] = sa.fetch_sql_attribute_docs(attr_id)
    out["find_attr_by_name:missing"] = sa.find_attr_by_name("b2 nothing", None)
    out["find_attr_by_name:other case"] = sa.find_attr_by_name(
        "B2 CUSTOMER EMAIL", None
    )
    out["get_sql_attribute_by_id:missing"] = sa.get_sql_attribute_by_id(MISSING)
    for name, term_id in sorted(scope.terms.items()):
        for expression in (
            "SELECT LOWER(email)  AS b2_email\nFROM customer",
            TITLES_LOWER,
            "SELECT 'Open' AS b2_x FROM customer",
        ):
            out[f"find_attr_by_expression:{name}:{expression}"] = (
                sa.find_attr_by_expression(
                    term_id=term_id, expression=expression, exclude_id=None
                )
            )
        for attribute, attr_id in sorted(scope.attributes.items()):
            found = sa.find_attr_by_expression(
                term_id=term_id, expression=TITLES_LOWER, exclude_id=attr_id
            )
            out[f"find_attr_by_expression:{name}:excluding {attribute}"] = found
    out["fetch_sql_attributes_with_sql"] = sa.fetch_sql_attributes_with_sql(
        attribute_ids + [MISSING]
    )
    out["fetch_sql_attributes_with_sql[]"] = sa.fetch_sql_attributes_with_sql([])
    out["fetch_tables_from_sql_attributes"] = _with_exact_columns(
        sa.fetch_tables_from_sql_attributes(attribute_ids)
    )
    out["fetch_tables_from_sql_attributes[]"] = sa.fetch_tables_from_sql_attributes([])

    whole = [
        r for r in ca.list_custom_analyses(search="b2") if r["id"] in mine_analyses
    ]
    out["list_custom_analyses[search=b2]"] = _by(
        whole, _lower_name, "list_custom_analyses", total
    )
    out["list_custom_analyses[search=beta]"] = [
        r for r in ca.list_custom_analyses(search=" BETA ") if r["id"] in mine_analyses
    ]
    out["count_custom_analyses[search=%]"] = ca.count_custom_analyses(search="%")
    pages = []
    for skip in range(0, len(whole) + 2, 2):
        pages.extend(ca.list_custom_analyses(search="b2", skip=skip, limit=2))
    out["list_custom_analyses[pages are the whole]"] = [r["id"] for r in pages] == [
        r["id"] for r in whole
    ]
    for name, analysis_id in sorted(scope.analyses.items()):
        out[f"find_analysis_by_name:{name}"] = ca.find_analysis_by_name(name, None)
        out[f"find_analysis_by_name:{name}[itself]"] = ca.find_analysis_by_name(
            name, analysis_id
        )
        out[f"get_custom_analysis_by_id:{name}"] = ca.get_custom_analysis_by_id(
            analysis_id
        )
        out[f"fetch_database_name_for_analysis:{name}"] = (
            ca.fetch_database_name_for_analysis(analysis_id)
        )
        out[f"_custom_analysis_docs:{name}"] = ca._custom_analysis_docs(analysis_id)
        out[f"get_suggestion:{name}"] = ca.get_suggestion(analysis_id)
    # Not with a trailing space: RonDB's PAD SPACE collation ignored it, relate
    # does not (test_analyses_named_cases pins both).
    for sql in (SPEND, RENTALS, INVOICES, INVOICES_AGAIN, "select 1"):
        out[f"find_analysis_by_sql:{sql}"] = ca.find_analysis_by_sql(sql, None)
    out["find_analysis_by_sql:excluding"] = ca.find_analysis_by_sql(
        SPEND, scope.analyses.get("b2 alpha spend")
    )
    out["get_custom_analysis_by_id:missing"] = ca.get_custom_analysis_by_id(MISSING)
    out["get_suggestion:missing"] = ca.get_suggestion(MISSING)
    out["fetch_custom_analyses"] = exact(
        [r for r in ca.fetch_custom_analyses() if r["name"].startswith(PREFIX)]
    )
    out["fetch_custom_analyses_with_sql"] = ca.fetch_custom_analyses_with_sql(
        analysis_ids + [MISSING]
    )
    out["fetch_custom_analyses_with_sql[]"] = ca.fetch_custom_analyses_with_sql([])
    out["fetch_tables_from_custom_analyses"] = _with_exact_columns(
        ca.fetch_tables_from_custom_analyses(analysis_ids)
    )
    out["fetch_tables_from_custom_analyses[]"] = ca.fetch_tables_from_custom_analyses(
        []
    )
    for database in (None, PAGILA, CHINOOK, "b2 no such database"):
        out[f"custom_analysis_exists:{database}"] = ca.custom_analysis_exists(database)
    out["_custom_analysis_docs"] = [
        r for r in ca._custom_analysis_docs(None) if r["id"] in mine_analyses
    ]
    out["embed_custom_analyses"] = [
        r
        for r in _embedded(
            lambda: ca.embed_custom_analyses(None, None, database_name=PAGILA)
        )
        if r["metadata"]["id"] in mine_analyses
    ]
    for database in (None, PAGILA, CHINOOK):
        out[f"list_suggestions:{database}"] = _by(
            [r for r in ca.list_suggestions(database) if r["id"] in mine_analyses],
            _lower_name,
            "list_suggestions",
            total,
        )
    out["list_suggestions[certified]"] = [
        r for r in ca.list_suggestions(states=["certified"]) if r["id"] in mine_analyses
    ]
    out["list_suggestions[suggested, rejected]"] = [
        r
        for r in ca.list_suggestions(PAGILA, states=("suggested", "rejected"))
        if r["id"] in mine_analyses
    ]
    out["list_suggestions[no state]"] = ca.list_suggestions(PAGILA, states=[])

    listed = [r for r in pa.list_pql_analyses(search="b2") if r["id"] in pql_ids]
    out["list_pql_analyses[search=b2]"] = _by(
        listed, _lower_name, "list_pql_analyses", total
    )
    out["count_pql_analyses[search=B2 ]"] = pa.count_pql_analyses(search="B2 ")
    out["list_pql_analyses[search=churn]"] = [
        r for r in pa.list_pql_analyses(search=" CHURN") if r["id"] in pql_ids
    ]
    pages = []
    for skip in range(0, len(listed) + 2, 2):
        pages.extend(pa.list_pql_analyses(search="b2", skip=skip, limit=2))
    out["list_pql_analyses[pages are the whole]"] = [r["id"] for r in pages] == [
        r["id"] for r in listed
    ]
    for name in ("b2 churn", "b2 Churn", "b2 Upsell", "b2 Alpha", "b2 nothing"):
        out[f"find_pql_analysis_by_name:{name}"] = pa.find_pql_analysis_by_name(
            name, None
        )
    for pql in (
        "PREDICT COUNT(rental.*, 0, 60)",
        "PREDICT SUM(payment.amount, 0, 30)",
        "PREDICT x",
        " PREDICT x ",
    ):
        out[f"find_pql_analysis_by_pql:{pql}"] = pa.find_pql_analysis_by_pql(pql, None)
    for name, pql_id in sorted(scope.pqls.items()):
        out[f"get_pql_analysis_by_id:{name}"] = pa.get_pql_analysis_by_id(pql_id)
        out[f"find_pql_analysis_by_name[itself]:{name}"] = pa.find_pql_analysis_by_name(
            name, pql_id
        )
        out[f"_pql_analysis_docs:{name}"] = pa._pql_analysis_docs(pql_id)
    out["get_pql_analysis_by_id:missing"] = pa.get_pql_analysis_by_id(MISSING)
    out["fetch_pql_analyses_by_ids"] = pa.fetch_pql_analyses_by_ids(pql_ids + [MISSING])
    out["fetch_pql_analyses_by_ids[]"] = pa.fetch_pql_analyses_by_ids([])
    out["_pql_analysis_docs"] = [
        r for r in pa._pql_analysis_docs(None) if r["id"] in pql_ids
    ]
    out["embed_pql_analyses"] = [
        r
        for r in _embedded(lambda: pa.embed_pql_analyses(None, None))
        if r["metadata"]["id"] in pql_ids
    ]

    for newest_first in (False, True):
        rows = [
            r
            for r in ac.list_acronyms(newest_first=newest_first)
            if r["name"].startswith(ACRONYM_PREFIX)
        ]
        out[f"list_acronyms[newest_first={newest_first}]"] = rows
        # Acronyms made in one step have one creation time on relate's clock
        # and successive ones on RonDB's: what both hold is the time order.
        times = [r["created_at"] for r in rows]
        out[f"list_acronyms[in time order, newest_first={newest_first}]"] = (
            times == sorted(times, reverse=newest_first)
        )
    for name in ("B2ARR", "B2MRR", "B2arr", "B2Arr", "b2arr", "B2"):
        out[f"find_acronym:{name}"] = ac.find_acronym(name)
    return {
        key: _without_times(catalog_scenario.plain_keep(value))
        for key, value in out.items()
    }
