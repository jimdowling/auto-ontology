# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The terms group's scenario: what its differential test runs on both stores.

The two fixture catalogs of :mod:`.catalog_scenario` are ingested, and on
them compilation writes Terms (a collision, a placeholder, an empty proposal),
ColumnAttributes and semantic foreign keys, as its model step does; a person
edits Terms and attributes; term families are replaced; other groups' nodes
(tags, zones, SQL attributes, an analysis) are hung on them through the
overlay; and the catalog changes under them: a table and columns deleted, a
schema dropped with its family.

After every step :func:`read_public` asks every public read of the group what
it answers, under the order that read promises.
"""

from __future__ import annotations

import contextlib
from collections.abc import Callable
from datetime import datetime
from dataclasses import dataclass, field
from types import ModuleType
from typing import Any

from auto_ontology.dal_graph.tests import catalog_scenario, differential
from auto_ontology.dal_graph.tests.catalog_scenario import (
    CHINOOK,
    EMAILS,
    PAGILA,
    RENTALS,
    TRACK_GENRE,
    Names,
)
from auto_ontology.dal_graph.tests.differential import Implementation, Row
from dev_tools.fixtures.write_golden.normalise import exact, ordered
from dev_tools.fixtures.write_golden.observer import Graph

#: Every Term and ColumnAttribute the scenario names starts so, which is how
#: the RonDB reader and the clean-up find them.
PREFIX = "b1 "
#: Terms whose proposal was empty and fell back to the table's name.
FALLBACK_NAMES = ("PlaylistTrack",)
ANALYSES = ("b1 rentals per customer",)
MODEL = "b1-model"

MISSING = "00000000-0000-4000-8000-00000000dead"

_LABELS = ("Term", "ColumnAttribute", "TermFamily", "CustomAnalysis")


# ---------------------------------------------------------------------------
# The implementations
# ---------------------------------------------------------------------------


@dataclass
class TermsImplementation:
    """The terms group on one store, over that store's catalog group."""

    base: Implementation
    terms: ModuleType
    attributes: ModuleType
    term_families: ModuleType
    candidates: ModuleType
    read_graph: Callable[[set[str]], Graph]
    #: Writes compilation's model makes, as it will stamp them.
    model: Callable[[], contextlib.AbstractContextManager[None]]
    #: A person's edits, as a writing request stamps them.
    person: Callable[[], contextlib.AbstractContextManager[None]]
    #: Term families, a rule's: the detector is deterministic.
    rule: Callable[[], contextlib.AbstractContextManager[None]]
    memo: dict[str, str] = field(default_factory=dict)

    @property
    def name(self) -> str:
        return self.base.name


class RondbTermsOverlay(differential.RondbOverlay):
    """The other groups' nodes the terms scenario needs, on RonDB."""

    def sql_attribute_of(self, attribute_id: str, term_id: str) -> None:
        from auto_ontology.dal import schema as s
        from auto_ontology.dal.session import store

        store().query_write(
            s.sql_attribute__term.insert().values(
                attribute_id=attribute_id, term_id=term_id
            )
        )

    def custom_analysis(self, name: str, description: str, sql_id: str) -> str:
        from auto_ontology.dal import schema as s
        from auto_ontology.dal.session import store

        analysis_id = self._insert(
            s.custom_analysis, {"name": name, "description": description}
        )
        store().query_write(
            s.custom_analysis__sql.insert().values(
                analysis_id=analysis_id, sql_query_id=sql_id
            )
        )
        return analysis_id


class RelateTermsOverlay(differential.RelateOverlay):
    """The other groups' nodes the terms scenario needs, on relate, with the
    defaults their SQL columns had."""

    def sql_attribute(
        self, name: str, source: str, sql_id: str, *, pii_processed: bool = False
    ) -> str:
        from auto_ontology.dal.types import utcnow

        attribute_id = self._create(
            "SqlAttribute",
            {
                "name": name,
                "source": source,
                "pii_processed": pii_processed,
                "certified": False,
                "created": utcnow(),
            },
        )
        self._link(("SqlAttribute", attribute_id), "HAS_SQL", ("Sql", sql_id))
        return attribute_id

    def sql_attribute_of(self, attribute_id: str, term_id: str) -> None:
        self._link(("SqlAttribute", attribute_id), "PROPERTY_OF", ("Term", term_id))

    def custom_analysis(self, name: str, description: str, sql_id: str) -> str:
        analysis_id = self._create(
            "CustomAnalysis",
            {
                "name": name,
                "description": description,
                "origin": "person",
                "state": "certified",
            },
        )
        self._link(("CustomAnalysis", analysis_id), "HAS_SQL", ("Sql", sql_id))
        return analysis_id


def _modules(prefix: str) -> dict[str, ModuleType]:
    import importlib

    return {
        name: importlib.import_module(f"{prefix}.{name}")
        for name in ("terms", "attributes", "term_families", "candidates")
    }


def rondb() -> TermsImplementation:
    base = differential.rondb()
    base.overlay = RondbTermsOverlay()
    return TermsImplementation(
        base=base,
        read_graph=rondb_graph,
        model=contextlib.nullcontext,
        person=contextlib.nullcontext,
        rule=contextlib.nullcontext,
        **_modules("auto_ontology.dal"),
    )


def relate() -> TermsImplementation:
    from auto_ontology.store import provenance
    from auto_ontology.store.provenance import Source

    base = differential.relate()
    base.overlay = RelateTermsOverlay()
    return TermsImplementation(
        base=base,
        read_graph=relate_graph,
        model=lambda: provenance.source(Source.MODEL, MODEL),
        person=lambda: provenance.source(Source.PERSON),
        rule=lambda: provenance.source(Source.RULE, "term_families"),
        **_modules("auto_ontology.dal_graph"),
    )


# ---------------------------------------------------------------------------
# The graph
# ---------------------------------------------------------------------------

_TERM_COLUMNS = (
    "name",
    "description",
    "source",
    "synonyms",
    "name_certified",
    "description_certified",
    "generation_status",
    "generation_note",
    "owner_id",
    "created",
    "modified",
    "created_by",
    "modified_by",
    "imported_id",
)
_ATTRIBUTE_COLUMNS = (
    "name",
    "description",
    "datatype",
    "source",
    "source_column",
    "term_name",
    "table_id",
    "certified",
    "description_suggestion",
    "pii_processed",
    "created",
    "modified",
    "created_by",
    "modified_by",
    "imported_id",
)
_PROJECTIONS = {
    "Term": _TERM_COLUMNS,
    "ColumnAttribute": _ATTRIBUTE_COLUMNS,
    "TermFamily": ("schema_id", "prefix"),
    "CustomAnalysis": ("name", "description", "imported_id"),
}
#: Links this group reads in full on both stores, replacing the catalog
#: reader's partial view of them.
_LINKS = (
    "REPRESENTS",
    "PROPERTY_OF",
    "HAS_ATTRIBUTE",
    "SEMANTIC_FK",
    "MEMBER_OF",
    "ANALYSIS_HAS_SQL",
    "TAGGED",
)


def _with_terms(
    graph: Graph,
    nodes: dict[str, list[Row]],
    links: dict[str, list[tuple[str, str, Row]]],
    family_contains: list[tuple[str, str]],
) -> Graph:
    """*graph*, the catalog reader's, with this group's nodes and links read
    in full in place of its partial view of them."""
    schemas = {
        node_id: key for kind, key, node_id in graph.identities if kind == "Schema"
    }
    graph.identities = [
        identity for identity in graph.identities if identity[0] not in _LABELS
    ]
    for kind in _LABELS:
        graph.nodes[kind] = {}
        for row in nodes.get(kind, []):
            if kind == "ColumnAttribute":
                key = f"{row['term_name']}|{row['source_column']}|{row['name']}"
            elif kind == "TermFamily":
                key = f"{schemas.get(row['schema_id'])}|{row['prefix']}"
            else:
                key = str(row["name"])
            graph.nodes[kind][row["id"]] = {
                name: row.get(name) for name in _PROJECTIONS[kind]
            }
            graph.identities.append((kind, key, row["id"]))
    for kind in _LINKS:
        graph.links[kind] = links.get(kind, [])
    graph.links["CONTAINS"] = [
        *graph.links.get("CONTAINS", []),
        *((schema, family, {}) for schema, family in family_contains),
    ]
    return graph


def rondb_graph(statements: set[str]) -> Graph:
    """DIRECT TABLE READ of what the scenario made on RonDB."""
    from sqlalchemy import or_, select

    from auto_ontology.dal import schema as s
    from auto_ontology.dal_graph.tests.differential import _rows, _where_in

    graph = differential._rondb_graph(statements)
    terms = _rows(
        select(s.term).where(
            or_(s.term.c.name.like(f"{PREFIX}%"), s.term.c.name.in_(FALLBACK_NAMES))
        )
    )
    attributes = _rows(
        select(s.column_attribute).where(s.column_attribute.c.name.like(f"{PREFIX}%"))
    )
    families = _where_in(s.term_family, "schema_id", sorted(graph.nodes["Schema"]))
    analyses = _where_in(s.custom_analysis, "name", ANALYSES)
    term_ids = [row["id"] for row in terms]
    attribute_ids = [row["id"] for row in attributes]
    sql_attribute_ids = sorted(graph.nodes.get("SqlAttribute", {}))

    def pairs(table: Any, source: str, target: str, column: str, ids: list) -> list:
        return [
            (row.pop(source), row.pop(target), row)
            for row in _where_in(table, column, ids)
        ]

    in_scope = {
        *graph.nodes["Table"],
        *graph.nodes["Column"],
        *attribute_ids,
        *sql_attribute_ids,
        *term_ids,
    }
    tag_ids = sorted(graph.nodes.get("Tag", {}))
    tagged = []
    for row in _where_in(s.tag_target, "tag_id", tag_ids):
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
        "REPRESENTS": pairs(s.table__term, "table_id", "term_id", "term_id", term_ids),
        "PROPERTY_OF": [
            *pairs(
                s.column_attribute__term,
                "attribute_id",
                "term_id",
                "attribute_id",
                attribute_ids,
            ),
            *pairs(
                s.sql_attribute__term,
                "attribute_id",
                "term_id",
                "attribute_id",
                sql_attribute_ids,
            ),
        ],
        "HAS_ATTRIBUTE": pairs(
            s.column__has_attribute,
            "column_id",
            "attribute_id",
            "attribute_id",
            attribute_ids,
        ),
        "SEMANTIC_FK": pairs(
            s.column__semantic_fk,
            "column_id",
            "attribute_id",
            "attribute_id",
            attribute_ids,
        ),
        "MEMBER_OF": pairs(
            s.term__term_family,
            "term_id",
            "family_id",
            "family_id",
            [row["id"] for row in families],
        ),
        "ANALYSIS_HAS_SQL": pairs(
            s.custom_analysis__sql,
            "analysis_id",
            "sql_query_id",
            "analysis_id",
            [row["id"] for row in analyses],
        ),
        "TAGGED": tagged,
    }
    return _with_terms(
        graph,
        {
            "Term": terms,
            "ColumnAttribute": attributes,
            "TermFamily": families,
            "CustomAnalysis": analyses,
        },
        links,
        [(row["schema_id"], row["id"]) for row in families],
    )


def relate_graph(statements: set[str]) -> Graph:
    """Every node and relationship of the bound graph, without provenance."""
    from auto_ontology.store import cypher, graph_schema, provenance

    graph = differential._relate_graph(statements)
    nodes: dict[str, list[Row]] = {}
    for label in _LABELS:
        model = graph_schema.MODELS.get(label)
        for row in cypher.read(f"MATCH (n:{label}) RETURN properties(n) AS p"):
            props = row["p"]
            stored = model.row(props) if model is not None else props
            nodes.setdefault(label, []).append({**stored, "id": props["id"]})

    links: dict[str, list[tuple[str, str, Row]]] = {kind: [] for kind in _LINKS}
    family_contains: list[tuple[str, str]] = []
    ours = {
        ("REPRESENTS", "Table", "Term"): "REPRESENTS",
        ("PROPERTY_OF", "ColumnAttribute", "Term"): "PROPERTY_OF",
        ("PROPERTY_OF", "SqlAttribute", "Term"): "PROPERTY_OF",
        ("HAS_ATTRIBUTE", "Column", "ColumnAttribute"): "HAS_ATTRIBUTE",
        ("SEMANTIC_FK", "Column", "ColumnAttribute"): "SEMANTIC_FK",
        ("MEMBER_OF", "Term", "TermFamily"): "MEMBER_OF",
        ("HAS_SQL", "CustomAnalysis", "Sql"): "ANALYSIS_HAS_SQL",
    }
    handled: set[tuple[str, str, str]] = set()
    for row in cypher.read(
        "MATCH (a)-[r]->(b)\n"
        "RETURN type(r) AS type, labels(a)[0] AS a, labels(b)[0] AS b,\n"
        "  a.id AS source, b.id AS target, properties(r) AS p"
    ):
        props = {
            name: value
            for name, value in row["p"].items()
            if name not in provenance.PROPERTIES
        }
        kind = ours.get((row["type"], row["a"], row["b"]))
        if row["type"] == "TAGGED":
            links["TAGGED"].append((row["source"], row["target"], {}))
        elif kind is not None:
            links[kind].append((row["source"], row["target"], props))
        elif (row["type"], row["a"], row["b"]) == ("CONTAINS", "Schema", "TermFamily"):
            family_contains.append((row["source"], row["target"]))
        else:
            continue
        handled.add((row["source"], row["type"], row["target"]))

    unexpected_nodes = graph.nodes.get("UNEXPECTED", {})
    for name in list(unexpected_nodes):
        if name.split(":", 1)[0] in _LABELS:
            del unexpected_nodes[name]
    if "UNEXPECTED" in graph.nodes and not unexpected_nodes:
        del graph.nodes["UNEXPECTED"]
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
    return _with_terms(graph, nodes, links, family_contains)


def clean_rondb(statements: set[str], tags: list[str]) -> None:
    """Delete what a run of the scenario leaves on RonDB: the catalog
    scenario's, and this group's Terms, attributes and analyses by name."""
    from sqlalchemy import delete, or_

    from auto_ontology.dal import schema as s
    from auto_ontology.dal.session import store

    differential.clean_rondb(statements, tags, pii=True)
    store().query_write(
        delete(s.term).where(
            or_(s.term.c.name.like(f"{PREFIX}%"), s.term.c.name.in_(FALLBACK_NAMES))
        )
    )
    store().query_write(
        delete(s.column_attribute).where(s.column_attribute.c.name.like(f"{PREFIX}%"))
    )
    store().query_write(
        delete(s.custom_analysis).where(s.custom_analysis.c.name.in_(ANALYSES))
    )


# ---------------------------------------------------------------------------
# The steps
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Step:
    name: str
    run: Callable[[TermsImplementation, Names, dict[str, Any]], Any]
    #: A step that must raise on both.
    fails: bool = False


STEPS: list[Step] = []


def step(name: str, *, fails: bool = False) -> Callable[[Callable], Callable]:
    def register(run: Callable) -> Callable:
        assert all(known.name != name for known in STEPS), name
        STEPS.append(Step(name, run, fails))
        return run

    return register


def _pagila(names: Names, table: str, column: str | None = None) -> str:
    if column is None:
        return names.table(f"{PAGILA}.public.{table}")
    return names.column(f"{PAGILA}.public.{table}.{column}")


def _chinook(names: Names, table: str, column: str | None = None) -> str:
    if column is None:
        return names.table(f"{CHINOOK}.main.{table}")
    return names.column(f"{CHINOOK}.main.{table}.{column}")


@step("ingest.pagila")
def _(impl: TermsImplementation, names: Names, data: dict[str, Any]) -> Any:
    return catalog_scenario._ingest(impl.base, data[PAGILA])


@step("ingest.chinook")
def _(impl: TermsImplementation, names: Names, data: dict[str, Any]) -> Any:
    return catalog_scenario._ingest(impl.base, data[CHINOOK])


@step("overlay.governance")
def _(impl: TermsImplementation, names: Names, data: dict[str, Any]) -> Any:
    o = impl.base.overlay
    pii = o.tag("PII")
    o.tagged(pii, "column", _pagila(names, "customer", "email"))
    o.tagged(pii, "column", _pagila(names, "store", "store_id"))
    finance = o.tag("port finance")
    o.tagged(finance, "table", _pagila(names, "payment"))
    impl.memo["port finance"] = finance
    impl.memo["zone rentals"] = o.zone(
        "port rentals", "table", _pagila(names, "rental")
    )
    impl.memo["zone music"] = o.zone("port music", "database", names.database(CHINOOK))
    impl.memo["zone analytics"] = o.zone(
        "port analytics", "schema", names.schema(f"{PAGILA}.public")
    )
    impl.base.datasources.mark_table_as_junction(_pagila(names, "film_actor"))
    impl.base.datasources.store_column_uniqueness(
        _pagila(names, "language"), {"language_id": True}
    )
    impl.base.datasources.store_column_uniqueness(
        _pagila(names, "store"), {"store_id": True}
    )
    impl.base.datasources.store_column_distinct_values(
        _pagila(names, "language"), {"language_id": [1, 2, 3]}
    )


#: ``(term, database, table, proposal, fallback reason)`` compilation writes.
_TERMS = (
    ("film", PAGILA, "film", "b1 Film", None),
    ("language", PAGILA, "language", "b1 Language", None),
    ("customer", PAGILA, "customer", "b1 Customer", None),
    ("rental", PAGILA, "rental", "b1 Rental", None),
    ("inventory", PAGILA, "inventory", "b1 Inventory", None),
    ("store", PAGILA, "store", "b1 Store", None),
    ("credit", PAGILA, "film_actor", "b1 Credit", None),
    ("actor", PAGILA, "actor", "  b1 Actor  ", None),
    ("payment", PAGILA, "payment", "b1 Payment", "the model timed out"),
    ("chinook customer", CHINOOK, "Customer", "b1 Customer", None),
    ("track", CHINOOK, "Track", "b1 Track", None),
    ("album", CHINOOK, "Album", "b1 Album", None),
    ("artist", CHINOOK, "Artist", "b1 Artist", None),
    ("genre", CHINOOK, "Genre", "b1 Genre", None),
    ("media", CHINOOK, "MediaType", "b1 Media Type", None),
    ("playlist track", CHINOOK, "PlaylistTrack", "   ", None),
)


def _term_table(names: Names, database: str, table: str) -> str:
    schema = "public" if database == PAGILA else "main"
    return names.table(f"{database}.{schema}.{table}")


@step("terms.compile")
def _(impl: TermsImplementation, names: Names, data: dict[str, Any]) -> Any:
    out = {}
    with impl.model():
        for key, database, table, proposal, fallback in _TERMS:
            found = impl.terms.upsert_table_term(
                proposal,
                f"The {key}.",
                _term_table(names, database, table),
                synonyms=[f"{key}s", ""] if key == "film" else None,
                fallback_reason=fallback,
            )
            impl.memo[f"term {key}"] = found[0]
            out[key] = found
        out["missing"] = impl.terms.upsert_table_term("b1 Nothing", "x", MISSING)
    return out


@step("terms.compile_again")
def _(impl: TermsImplementation, names: Names, data: dict[str, Any]) -> Any:
    with impl.model():
        return [
            impl.terms.upsert_table_term(
                "b1 Film", "Every film.", _pagila(names, "film"), synonyms=["movie"]
            ),
            # A real proposal clears the placeholder.
            impl.terms.upsert_table_term(
                "b1 Payment", "A payment.", _pagila(names, "payment")
            ),
            impl.terms.upsert_table_term(
                "b1 Customer", "A buyer.", _chinook(names, "Customer")
            ),
            impl.terms.upsert_table_term(
                "b1 Film", "Not the film's.", _pagila(names, "film_category")
            ),
        ]


#: ``(memo key, term, database, table, column, attribute name)``.
_ATTRIBUTES = (
    ("film id", "film", PAGILA, "film", "film_id", "b1 film id"),
    ("film title", "film", PAGILA, "film", "title", "b1 film title"),
    ("film heading", "film", PAGILA, "film", "title", "b1 film heading"),
    ("film language", "film", PAGILA, "film", "language_id", "b1 film language"),
    ("language id", "language", PAGILA, "language", "language_id", "b1 language id"),
    ("language name", "language", PAGILA, "language", "name", "b1 language name"),
    ("customer id", "customer", PAGILA, "customer", "customer_id", "b1 customer id"),
    ("customer email", "customer", PAGILA, "customer", "email", "b1 customer email"),
    ("rental id", "rental", PAGILA, "rental", "rental_id", "b1 rental id"),
    ("inventory id", "inventory", PAGILA, "inventory", "inventory_id", "b1 inv id"),
    ("store id", "store", PAGILA, "store", "store_id", "b1 store id"),
    ("actor id", "actor", PAGILA, "actor", "actor_id", "b1 actor id"),
    ("credit actor", "credit", PAGILA, "film_actor", "actor_id", "b1 credit actor"),
    ("track id", "track", CHINOOK, "Track", "TrackId", "b1 track id"),
    ("album id", "album", CHINOOK, "Album", "AlbumId", "b1 album id"),
    ("artist id", "artist", CHINOOK, "Artist", "ArtistId", "b1 artist id"),
    ("genre id", "genre", CHINOOK, "Genre", "GenreId", "b1 genre id"),
    ("media id", "media", CHINOOK, "MediaType", "MediaTypeId", "b1 media id"),
    (
        "chinook customer id",
        "chinook customer",
        CHINOOK,
        "Customer",
        "CustomerId",
        "b1 customer id",
    ),
)


@step("attributes.compile")
def _(impl: TermsImplementation, names: Names, data: dict[str, Any]) -> Any:
    out = {}
    terms = {key: name for key, name in impl.memo.items() if key.startswith("term ")}
    persisted = {
        key: impl.terms.get_slim_term_by_id(term_id)["name"]
        for key, term_id in terms.items()
    }
    with impl.model():
        for key, term, database, table, column, name in _ATTRIBUTES:
            found = impl.attributes.merge_column_attribute(
                term_name=persisted[f"term {term}"],
                table_id=_term_table(names, database, table),
                source_column=column,
                attr_name=name,
                datatype="integer" if column.lower().endswith("id") else "text",
                description="The film's own title." if key == "film title" else None,
            )
            impl.memo[f"attribute {key}"] = found
            out[key] = found
        out["missing column"] = impl.attributes.merge_column_attribute(
            term_name="b1 Film",
            table_id=_pagila(names, "film"),
            source_column="nope",
            attr_name="b1 nope",
            datatype="text",
        )
        out["missing term"] = impl.attributes.merge_column_attribute(
            term_name="b1 Nothing",
            table_id=_pagila(names, "film"),
            source_column="title",
            attr_name="b1 nope",
            datatype="text",
        )
        # Again, with nothing to say about the description: it is kept.
        out["again"] = impl.attributes.merge_column_attribute(
            term_name="b1 Film",
            table_id=_pagila(names, "film"),
            source_column="title",
            attr_name="b1 film title",
            datatype="varchar",
        )
    return out


#: ``(database, table, column, attribute memo key)`` of the semantic FKs.
_SEMANTIC_FKS = (
    (PAGILA, "rental", "customer_id", "customer id"),
    (PAGILA, "rental", "inventory_id", "inventory id"),
    (PAGILA, "inventory", "film_id", "film id"),
    (PAGILA, "film", "language_id", "language id"),
    (PAGILA, "film", "original_language_id", "language id"),
    (PAGILA, "film_actor", "actor_id", "actor id"),
    (PAGILA, "film_actor", "film_id", "film id"),
    (PAGILA, "customer", "store_id", "store id"),
    (PAGILA, "inventory", "store_id", "store id"),
    (CHINOOK, "Track", "AlbumId", "album id"),
    (CHINOOK, "Album", "ArtistId", "artist id"),
    (CHINOOK, "Track", "GenreId", "genre id"),
    (CHINOOK, "Track", "MediaTypeId", "media id"),
    (CHINOOK, "PlaylistTrack", "TrackId", "track id"),
)


def _column(names: Names, database: str, table: str, column: str) -> str:
    schema = "public" if database == PAGILA else "main"
    return names.column(f"{database}.{schema}.{table}.{column}")


@step("semantic_fk.compile")
def _(impl: TermsImplementation, names: Names, data: dict[str, Any]) -> Any:
    out = []
    with impl.model():
        for database, table, column, attribute in _SEMANTIC_FKS:
            out.append(
                impl.attributes.merge_semantic_fk(
                    _column(names, database, table, column),
                    impl.memo[f"attribute {attribute}"],
                )
            )
        out.append(
            impl.attributes.merge_semantic_fk(
                _pagila(names, "rental", "customer_id"),
                impl.memo["attribute chinook customer id"],
            )
        )
        out.append(
            impl.attributes.merge_semantic_fk(
                _pagila(names, "rental", "customer_id"),
                impl.memo["attribute customer id"],
            )
        )
        # Compilation picks one of two parallel keys at once, as
        # select_semantic_fk_join_defaults does: which path a join takes is
        # then the one it chose, not a tie the random ids decide.
        impl.attributes.set_semantic_fk_join_default(
            _pagila(names, "film"),
            impl.memo["attribute language id"],
            _pagila(names, "film", "original_language_id"),
        )
    return out


@step("semantic_fk.join_default")
def _(impl: TermsImplementation, names: Names, data: dict[str, Any]) -> Any:
    with impl.person():
        impl.attributes.set_semantic_fk_join_default(
            _pagila(names, "film"),
            impl.memo["attribute language id"],
            _pagila(names, "film", "language_id"),
        )


@step("semantic_fk.join_default_elsewhere", fails=True)
def _(impl: TermsImplementation, names: Names, data: dict[str, Any]) -> Any:
    with impl.base.transaction(), impl.person():
        impl.attributes.set_semantic_fk_join_default(
            _pagila(names, "film"),
            impl.memo["attribute language id"],
            _pagila(names, "film", "title"),
        )


@step("descriptions.compile")
def _(impl: TermsImplementation, names: Names, data: dict[str, Any]) -> Any:
    with impl.person():
        impl.attributes.update_column_attribute(
            impl.memo["attribute film id"],
            impl.memo["term film"],
            description="Curated: the film's key.",
            touch=True,
            modified_by="carol",
        )
    with impl.model():
        return impl.attributes.store_attribute_descriptions(
            {
                impl.memo["attribute film id"]: "Not written: curated.",
                impl.memo["attribute film title"]: "Not written: described.",
                impl.memo["attribute language id"]: "A language's key.",
                impl.memo["attribute rental id"]: "A rental's key.",
                MISSING: "Nothing.",
            }
        )


@step("person.edits")
def _(impl: TermsImplementation, names: Names, data: dict[str, Any]) -> Any:
    t = impl.terms
    a = impl.attributes
    with impl.person():
        return {
            "film": t.update_term(
                impl.memo["term film"],
                description="Every film the stores rent.",
                name_certified=True,
                description_certified=True,
                owner_id="alice",
                set_owner=True,
                modified_by="alice",
                touch=True,
            ),
            "rename": t.update_term(impl.memo["term language"], name="b1 Tongue"),
            "certify payment": t.update_term(
                impl.memo["term payment"], description_certified=True, touch=True
            ),
            "missing": t.update_term(MISSING, name="b1 Ghost"),
            "attribute": a.update_column_attribute(
                impl.memo["attribute film title"],
                impl.memo["term film"],
                certified=True,
                touch=True,
                modified_by="bob",
            ),
            "attribute rename": a.update_column_attribute(
                impl.memo["attribute language name"],
                impl.memo["term language"],
                name="b1 language label",
            ),
            "wrong term": a.update_column_attribute(
                impl.memo["attribute film title"],
                impl.memo["term language"],
                name="b1 hijacked",
            ),
            "missing attribute": a.update_column_attribute(
                MISSING, impl.memo["term film"], certified=True
            ),
            "certify credits": [
                a.update_column_attribute(
                    impl.memo["attribute credit actor"],
                    impl.memo["term credit"],
                    certified=True,
                ),
                t.update_term(
                    impl.memo["term credit"],
                    name_certified=True,
                    description_certified=True,
                ),
            ],
        }


@step("person.rename_onto_a_taken_key", fails=True)
def _(impl: TermsImplementation, names: Names, data: dict[str, Any]) -> Any:
    with impl.base.transaction(), impl.person():
        impl.attributes.update_column_attribute(
            impl.memo["attribute film heading"],
            impl.memo["term film"],
            name="b1 film title",
        )


@step("person.rename_term_onto_a_taken_name", fails=True)
def _(impl: TermsImplementation, names: Names, data: dict[str, Any]) -> Any:
    with impl.person():
        impl.terms.update_term(impl.memo["term rental"], name="b1 Film")


@step("families.replace")
def _(impl: TermsImplementation, names: Names, data: dict[str, Any]) -> Any:
    public = names.schema(f"{PAGILA}.public")
    main = names.schema(f"{CHINOOK}.main")
    m = impl.memo
    with impl.rule():
        return [
            impl.term_families.replace_term_families(
                PAGILA,
                [
                    (
                        public,
                        "b1",
                        {m["term film"]: "film", m["term rental"]: "rental"},
                    ),
                    (public, "b1x", {m["term customer"]: "customer"}),
                    (public, "b1y", {}),
                ],
            ),
            impl.term_families.replace_term_families(
                CHINOOK,
                [(main, "b1", {m["term track"]: "track", m["term album"]: "album"})],
            ),
        ]


@step("families.replace_again")
def _(impl: TermsImplementation, names: Names, data: dict[str, Any]) -> Any:
    public = names.schema(f"{PAGILA}.public")
    with impl.rule():
        return impl.term_families.replace_term_families(
            PAGILA, [(public, "b2", {impl.memo["term film"]: "film"})]
        )


@step("families.term_in_two", fails=True)
def _(impl: TermsImplementation, names: Names, data: dict[str, Any]) -> Any:
    public = names.schema(f"{PAGILA}.public")
    film = impl.memo["term film"]
    with impl.rule():
        impl.term_families.replace_term_families(
            PAGILA, [(public, "b3", {film: "film"}), (public, "b4", {film: "film"})]
        )


@step("families.same_prefix_twice", fails=True)
def _(impl: TermsImplementation, names: Names, data: dict[str, Any]) -> Any:
    public = names.schema(f"{PAGILA}.public")
    with impl.rule():
        impl.term_families.replace_term_families(
            PAGILA,
            [
                (public, "b5", {impl.memo["term film"]: "film"}),
                (public, "b5", {impl.memo["term rental"]: "rental"}),
            ],
        )


@step("overlay.semantic")
def _(impl: TermsImplementation, names: Names, data: dict[str, Any]) -> Any:
    o = impl.base.overlay
    domain = o.sql_attribute("port email domain", "sql", names.sql(EMAILS))
    o.sql_attribute_of(domain, impl.memo["term customer"])
    impl.memo["sql attribute domain"] = domain
    bridge = o.sql_attribute(
        "port track genre bridge", "bridgeTable", names.sql(TRACK_GENRE)
    )
    o.sql_attribute_of(bridge, impl.memo["term track"])
    impl.memo["sql attribute bridge"] = bridge
    impl.memo["analysis"] = o.custom_analysis(
        ANALYSES[0], "Rentals per customer.", names.sql(RENTALS)
    )
    finance = impl.memo["port finance"]
    o.tagged(finance, "term", impl.memo["term film"])
    o.tagged(finance, "column_attribute", impl.memo["attribute film title"])


@step("reingest.chinook.changed")
def _(impl: TermsImplementation, names: Names, data: dict[str, Any]) -> Any:
    return catalog_scenario._ingest(
        impl.base, catalog_scenario.chinook_changed(data[CHINOOK], archive=True)
    )


@step("families.archive")
def _(impl: TermsImplementation, names: Names, data: dict[str, Any]) -> Any:
    archive = names.schema(f"{CHINOOK}.archive")
    with impl.rule():
        return impl.term_families.replace_term_families(
            CHINOOK, [(archive, "b1", {impl.memo["term album"]: "album"})]
        )


@step("reingest.chinook.schema_dropped")
def _(impl: TermsImplementation, names: Names, data: dict[str, Any]) -> Any:
    return catalog_scenario._ingest(
        impl.base, catalog_scenario.chinook_changed(data[CHINOOK], archive=False)
    )


@step("delete.columns")
def _(impl: TermsImplementation, names: Names, data: dict[str, Any]) -> Any:
    impl.base.db.delete_columns_batch(
        [
            _pagila(names, "film", "original_language_id"),
            _pagila(names, "customer", "email"),
        ]
    )


# After the columns: the attribute the table owned is then referenced by one
# column, not by two whose order the random ids decide.
@step("delete.table")
def _(impl: TermsImplementation, names: Names, data: dict[str, Any]) -> Any:
    impl.base.db.delete_table(_pagila(names, "language"))


# ---------------------------------------------------------------------------
# The public reads after a step
# ---------------------------------------------------------------------------


@dataclass
class Scope:
    """What the scenario made, by name, from one implementation's graph."""

    databases: dict[str, str]
    schemas: dict[str, str]
    tables: dict[str, str]
    columns: dict[str, str]
    terms: dict[str, str]
    attributes: dict[str, str]
    zones: dict[str, str]
    sql_attributes: dict[str, str]
    analyses: dict[str, str]

    @classmethod
    def of(cls, graph: Graph) -> Scope:
        by_kind: dict[str, dict[str, str]] = {}
        for kind, key, node_id in graph.identities:
            if node_id in graph.nodes.get(kind, {}):
                by_kind.setdefault(kind, {})[key] = node_id
        return cls(
            databases=by_kind.get("Database", {}),
            schemas=by_kind.get("Schema", {}),
            tables=by_kind.get("Table", {}),
            columns=by_kind.get("Column", {}),
            terms=by_kind.get("Term", {}),
            attributes=by_kind.get("ColumnAttribute", {}),
            zones=by_kind.get("Zone", {}),
            sql_attributes=by_kind.get("SqlAttribute", {}),
            analyses=by_kind.get("CustomAnalysis", {}),
        )


def _by_name(rows: list[Row], what: str, total: bool, *, lower: bool = True) -> Any:
    """*rows* held to an order by name, lowered or as stored, then by id."""
    return ordered(
        rows,
        key=lambda r: (r["name"] or "").lower() if lower else (r["name"] or ""),
        tie=(lambda r: r["id"]) if total else None,
        what=what,
    )


def _by_term(rows: list[Row], ours: set[str]) -> dict[str, Any]:
    """``fetch_terms_with_sqls`` keyed by Term and statement id, so the
    statements' timestamps have an id to anchor them."""
    return {
        row["term_id"]: {
            **{key: value for key, value in row.items() if key != "sqls"},
            "sqls": {sql["sql_id"]: sql for sql in row["sqls"]},
        }
        for row in rows
        if row["term_id"] in ours
    }


#: A pair with two shortest join paths. Which one a store returns depends
#: on the random ids, in SQL and on relate alike, so only the path's shape is
#: compared.
_TIED_JOINS = {
    ("port_pagila.public.customer.store_id", "port_pagila.public.inventory.store_id")
}


def _join_path_shape(hops: list[Row]) -> dict[str, Any]:
    return {
        "hops": len(hops),
        "from": hops[0]["source_table"] if hops else None,
        "to": hops[-1]["target_table"] if hops else None,
    }


def _link_path_shape(path: list[Row]) -> dict[str, Any]:
    """A path's length and ends, after checking it is one: a Term pair
    usually has several shortest paths, through a column's attribute or
    through its Term, and which one is found the random ids decide."""
    for before, after in zip(path, path[1:], strict=False):
        assert before["target"]["id"] == after["source"]["id"], path
    return {
        "length": len(path),
        "from": path[0]["source"]["id"] if path else None,
        "to": path[-1]["target"]["id"] if path else None,
    }


#: Term pairs whose link path is read, by name.
_LINKED_TERMS = (
    ("b1 Film", "b1 Tongue"),
    ("b1 Film", "b1 Language"),
    ("b1 Rental", "b1 Customer"),
    ("b1 Rental", "b1 Film"),
    ("b1 Credit", "b1 Actor"),
    ("b1 Track", "b1 Album"),
    ("b1 Track", "b1 Artist"),
    ("b1 Film", "b1 Track"),
    ("b1 Store", "b1 Customer"),
)


def _zone_sets(scope: Scope) -> dict[str, list[str] | None]:
    sets: dict[str, list[str] | None] = {"admin": None, "none": []}
    for label, names in (
        ("rentals", ("port rentals",)),
        ("music", ("port music",)),
        ("public+music", ("port analytics", "port music")),
    ):
        ids = [scope.zones.get(name) for name in names]
        if None not in ids:
            sets[label] = ids
    return sets


def read_public(impl: TermsImplementation, graph: Graph) -> dict[str, Any]:
    """Every public read of the group, on what the scenario made."""
    t, a, f, c = impl.terms, impl.attributes, impl.term_families, impl.candidates
    total = impl.name == "relate"
    scope = Scope.of(graph)
    out: dict[str, Any] = {}
    term_ids = sorted(scope.terms.values())
    attribute_ids = sorted(scope.attributes.values())
    table_ids = sorted(scope.tables.values())
    ours = set(term_ids)

    def mine(rows: list[Row], key: str = "id") -> list[Row]:
        return [row for row in rows if row[key] in ours]

    out["semantic_layer_calculated"] = t.semantic_layer_calculated()
    for label, zone_ids in _zone_sets(scope).items():
        listed = mine(t.fetch_all_terms(zone_ids))
        out[f"fetch_all_terms[{label}]"] = _by_name(listed, "fetch_all_terms", total)
        listed_terms, listed_attributes = t.fetch_all_terms_and_attributes(zone_ids)
        out[f"fetch_all_terms_and_attributes[{label}]"] = {
            "terms": _by_name(mine(listed_terms), "fetch_all_terms", total),
            "attributes": [
                row for row in listed_attributes if row["id"] in set(attribute_ids)
            ],
        }
        out[f"fetch_term_zones_map[{label}]"] = {
            key: value
            for key, value in t.fetch_term_zones_map(zone_ids).items()
            if key in ours
        }
        out[f"fetch_term_zones_map[{label}, ids]"] = t.fetch_term_zones_map(
            zone_ids, term_ids=term_ids
        )
        out[f"fetch_column_attribute_counts[{label}]"] = [
            row
            for row in t.fetch_column_attribute_counts(zone_ids)
            if row["term_id"] in ours
        ]
        out[f"fetch_related_terms_counts[{label}]"] = [
            row
            for row in t.fetch_related_terms_counts(zone_ids)
            if row["term_id"] in ours
        ]
        out[f"fetch_term_table_pairs[{label}]"] = [
            row for row in t.fetch_term_table_pairs(zone_ids) if row["term_id"] in ours
        ]
        for name, term_id in sorted(scope.terms.items()):
            out[f"term_is_in_scope:{name}[{label}]"] = t.term_is_in_scope(
                term_id, zone_ids
            )
            out[f"get_term_certification:{name}[{label}]"] = t.get_term_certification(
                term_id, zone_ids
            )
            full = t.get_full_term_by_id(term_id, zone_ids)
            out[f"get_full_term_by_id:{name}[{label}]"] = full
            out[f"fetch_column_attributes_by_term_id:{name}[{label}]"] = _by_name(
                t.fetch_column_attributes_by_term_id(term_id, zone_ids),
                "fetch_column_attributes_by_term_id",
                total,
                lower=False,
            )
            out[f"count_column_attributes_by_term_id:{name}[{label}]"] = (
                t.count_column_attributes_by_term_id(term_id, zone_ids)
            )
            out[f"fetch_related_terms:{name}[{label}]"] = _by_name(
                mine(t.fetch_related_terms(term_id, zone_ids)),
                "fetch_related_terms",
                total,
            )
    out["count_terms"] = t.count_terms()
    out["count_terms[search=CUSTOM]"] = t.count_terms(search=" CUSTOM ")
    out["fetch_all_terms[search=CUSTOM]"] = _by_name(
        mine(t.fetch_all_terms(search=" CUSTOM ")), "fetch_all_terms", total
    )
    out["fetch_all_terms[search=_]"] = _by_name(
        mine(t.fetch_all_terms(search="_")), "fetch_all_terms", total
    )
    whole = mine(t.fetch_all_terms())
    paged: list[Row] = []
    count = t.count_terms()
    for skip in range(0, count + 4, 4):
        paged.extend(mine(t.fetch_all_terms(skip=skip, limit=4)))
    out["fetch_all_terms[pages are the whole]"] = [r["id"] for r in paged] == [
        r["id"] for r in whole
    ]

    for name, term_id in sorted(scope.terms.items()):
        out[f"get_slim_term_by_id:{name}"] = t.get_slim_term_by_id(term_id)
        out[f"fetch_term_and_column_attributes_for_embedding:{name}"] = list(
            t.fetch_term_and_column_attributes_for_embedding(term_id)
        )
        out[f"fetch_related_term_ids:{name}"] = [
            i for i in t.fetch_related_term_ids(term_id) if i in ours
        ]
        attributes = t.fetch_column_attributes_by_term_id(term_id)
        pages: list[Row] = []
        for skip in range(0, len(attributes) + 2, 2):
            pages.extend(
                t.fetch_column_attributes_by_term_id(term_id, skip=skip, limit=2)
            )
        out[f"fetch_column_attributes_by_term_id[pages]:{name}"] = [
            r["id"] for r in pages
        ] == [r["id"] for r in attributes]
    out["get_slim_term_by_id:missing"] = t.get_slim_term_by_id(MISSING)
    out["get_full_term_by_id:missing"] = t.get_full_term_by_id(MISSING)
    out["fetch_terms_by_ids"] = _by_name(
        t.fetch_terms_by_ids(term_ids + [MISSING]), "fetch_terms_by_ids", total
    )
    out["fetch_terms_by_ids[page]"] = _by_name(
        t.fetch_terms_by_ids(term_ids, skip=2, limit=3), "fetch_terms_by_ids", total
    )
    out["fetch_terms_by_ids[]"] = t.fetch_terms_by_ids([])
    out["fetch_related_terms_counts[ids]"] = t.fetch_related_terms_counts(
        term_ids=term_ids
    )
    out["fetch_column_attribute_counts[ids]"] = t.fetch_column_attribute_counts(
        term_ids=term_ids
    )
    out["fetch_term_synonyms"] = t.fetch_term_synonyms(attribute_ids)
    out["fetch_fallback_term_names"] = t.fetch_fallback_term_names(table_ids)
    for path, table_id in sorted(scope.tables.items()):
        record = t.get_term_record_for_table(table_id)
        if record is not None:
            out[f"get_term_record_for_table:{path}"] = record
            out[f"fetch_terms_and_attributes_for_table:{path}"] = list(
                t.fetch_terms_and_attributes_for_table(table_id)
            )
    semantic = {
        node_id
        for node_id, props in graph.nodes["ColumnAttribute"].items()
        if props["source"] == "semantic"
    }
    owners: dict[str, list[str]] = {}
    for column_id, attribute_id, _ in graph.links["HAS_ATTRIBUTE"]:
        if attribute_id in semantic:
            owners.setdefault(column_id, []).append(attribute_id)
    for path, column_id in sorted(scope.columns.items()):
        contexts = t.fetch_column_attribute_embedding_contexts_by_column_id(column_id)
        if contexts:
            out[f"fetch_column_attribute_embedding_contexts_by_column_id:{path}"] = (
                exact([list(context) for context in contexts])
            )
        found = t.find_column_attribute_by_column_id(column_id)
        if found is not None:
            owned = owners.get(column_id, [])
            out[f"find_column_attribute_by_column_id:{path}"] = (
                # Of several, the lowest id: which one that is the random ids
                # decide, so what is compared is that the rule held.
                {"lowest of": owned, "held": found == min(owned)}
                if len(owned) > 1
                else found
            )
            assert a.find_column_attribute_by_column_id(column_id) == found
        if a.column_participates_in_semantic_fk(column_id):
            out[f"column_participates_in_semantic_fk:{path}"] = True
    columns = sorted(scope.columns.values())
    out["fetch_semantic_coverage"] = [
        sorted(part) for part in t.fetch_semantic_coverage(columns, table_ids)
    ]
    for database in sorted(scope.databases):
        out[f"fetch_fallback_term_names_for_database:{database}"] = (
            t.fetch_fallback_term_names_for_database(database)
        )
        schemas_of: dict[str, set[str]] = {}
        for path in scope.tables:
            if path.startswith(f"{database}."):
                schema, name = path.split(".")[1], path.split(".")[-1]
                schemas_of.setdefault(name.lower(), set()).add(schema)
        out[f"fetch_table_schema_map:{database}"] = {
            # A name in two schemas resolves to either: the higher table id
            # wins, and ids are random.
            name: "<either>"
            if len(schemas_of.get(name, ())) > 1 and schema in schemas_of[name]
            else schema
            for name, schema in t.fetch_table_schema_map(database).items()
        }
        out[f"fetch_terms_with_sqls:{database}"] = _by_term(
            t.fetch_terms_with_sqls(database_name=database), ours
        )
        out[f"fetch_term_table_pairs:{database}"] = [
            row
            for row in t.fetch_term_table_pairs(database_name=database)
            if row["term_id"] in ours
        ]
        out[f"find_unlinked_fk_columns:{database}"] = a.find_unlinked_fk_columns(
            database
        )
        out[f"fetch_value_key_candidates:{database}"] = ordered(
            a.fetch_value_key_candidates(database),
            key=lambda r: (r["table_name"], r["column_name"]),
            tie=(lambda r: r["column_id"]) if total else None,
            what="fetch_value_key_candidates",
        )
        out[f"fetch_attributes_to_describe:{database}"] = [
            row
            for row in a.fetch_attributes_to_describe(database)
            if row["attribute_id"] in set(attribute_ids)
        ]
        out[f"fetch_semantic_fk_ends:{database}"] = a.fetch_semantic_fk_ends(database)
        out[f"fetch_semantic_fk_join_groups:{database}"] = (
            a.fetch_semantic_fk_join_groups(database)
        )
        out[f"fetch_family_candidates:{database}"] = [
            row for row in f.fetch_family_candidates(database) if row["term_id"] in ours
        ]
        out[f"fetch_family_edges:{database}"] = f.fetch_family_edges(database)
        out[f"fetch_table_families:{database}"] = f.fetch_table_families(database)
    out["fetch_terms_with_sqls"] = _by_term(t.fetch_terms_with_sqls(), ours)
    out["fetch_term_table_pairs[terms]"] = t.fetch_term_table_pairs(term_ids=term_ids)
    out["fetch_term_table_pairs[tables]"] = [
        row
        for row in t.fetch_term_table_pairs(table_ids=table_ids)
        if row["term_id"] in ours
    ]
    out["fetch_term_table_pairs[[]]"] = t.fetch_term_table_pairs(term_ids=[])

    out["fetch_attr_column_contexts"] = a.fetch_attr_column_contexts(
        attribute_ids, database_name=None
    )
    out[f"fetch_attr_column_contexts[{PAGILA}]"] = a.fetch_attr_column_contexts(
        attribute_ids, database_name=PAGILA
    )
    out["fetch_column_attribute_columns_map"] = a.fetch_column_attribute_columns_map(
        attribute_ids
    )
    for name, attribute_id in sorted(scope.attributes.items()):
        out[f"fetch_column_attribute_column:{name}"] = a.fetch_column_attribute_column(
            attribute_id
        )

    def column(path: str) -> str | None:
        return scope.columns.get(path)

    def table(path: str) -> str | None:
        return scope.tables.get(path)

    p, ch = f"{PAGILA}.public", f"{CHINOOK}.main"
    pairs = (
        (f"{p}.rental.customer_id", f"{p}.language.name"),
        (f"{p}.rental.rental_id", f"{p}.film.title"),
        (f"{p}.film_actor.actor_id", f"{p}.inventory.store_id"),
        (f"{p}.customer.store_id", f"{p}.inventory.store_id"),
        (f"{p}.film.title", f"{p}.film.film_id"),
        (f"{ch}.Track.Name", f"{ch}.Artist.Name"),
        (f"{p}.film.title", f"{ch}.Album.Title"),
    )
    for one, other in pairs:
        if column(one) and column(other):
            hops = a.find_join_path(column(one), column(other))
            out[f"find_join_path:{one}->{other}"] = (
                _join_path_shape(hops) if (one, other) in _TIED_JOINS else exact(hops)
            )
            out[f"find_shared_hub_bridge:{one}~{other}"] = a.find_shared_hub_bridge(
                column(one), column(other)
            )
    for one, other in (
        (f"{p}.customer.store_id", f"{p}.inventory.store_id"),
        (f"{p}.film.language_id", f"{p}.film.original_language_id"),
    ):
        if column(one) and column(other):
            out[f"find_shared_hub_bridge:{one}~{other}"] = a.find_shared_hub_bridge(
                column(one), column(other)
            )
    for path in (f"{p}.rental", f"{p}.inventory", f"{p}.film_actor", f"{ch}.Track"):
        if table(path):
            out[f"find_anchor_hub_siblings:{path}"] = list(
                a.find_anchor_hub_siblings(table(path))
            )
            out[f"find_anchor_hub_siblings[1]:{path}"] = list(
                a.find_anchor_hub_siblings(table(path), 1)
            )
    for one, other in (
        (f"{p}.rental", f"{p}.film"),
        (f"{p}.rental", f"{p}.language"),
        (f"{ch}.Track", f"{ch}.Artist"),
        (f"{ch}.PlaylistTrack", f"{ch}.Artist"),
    ):
        if table(one) and table(other):
            out[f"find_table_bridge:{one}~{other}"] = list(
                a.find_table_bridge(table(one), table(other))
            )
            out[f"find_table_bridge[allowed]:{one}~{other}"] = list(
                a.find_table_bridge(table(one), table(other), {table(one)})
            )
    kept = [
        table(path)
        for path in (f"{p}.rental", f"{p}.film", f"{p}.language", f"{p}.actor")
        if table(path)
    ]
    out["find_kept_table_bridges"] = list(a.find_kept_table_bridges(kept))
    out["find_kept_table_bridges[cap 1]"] = list(
        a.find_kept_table_bridges(kept, max_bridge_tables=1)
    )
    junctions = [
        table(path)
        for path in (f"{p}.actor", f"{p}.film", f"{p}.language")
        if table(path)
    ]
    out["find_connected_junction_tables"] = list(
        a.find_connected_junction_tables(junctions)
    )

    for one, other in _LINKED_TERMS:
        if one in scope.terms and other in scope.terms:
            path = t.find_term_link_path(scope.terms[one], scope.terms[other])
            out[f"find_term_link_path:{one}->{other}"] = _link_path_shape(path)
    requested = [
        {"id": scope.sql_attributes.get("port email domain"), "label": "SqlAttribute"},
        {
            "id": scope.sql_attributes.get("port track genre bridge"),
            "label": "SqlAttribute",
        },
        {"id": scope.analyses.get(ANALYSES[0]), "label": "CustomAnalysis"},
        {"id": column(f"{p}.film.title"), "label": "Column"},
        {"id": column(f"{ch}.Track.Name"), "label": "Column"},
        {"id": table(f"{p}.rental"), "label": "Table"},
        {"id": scope.databases.get(CHINOOK), "label": "Database"},
        {"id": scope.schemas.get(p), "label": "Schema"},
        {"id": MISSING, "label": "Table"},
        {"id": term_ids[0] if term_ids else None, "label": "Term"},
        {"id": "x", "label": ""},
        "not a dict",
    ]
    out["expand_info"] = c.expand_info(requested)
    return {
        key: _without_times(catalog_scenario.plain_keep(value))
        for key, value in out.items()
    }


def _without_times(value: Any) -> Any:
    """*value* with every timestamp as a marker: the graph comparison holds
    each one to its rule, and a read that shows a node first after the step
    that stamped it would break that rule here."""
    from dev_tools.fixtures.write_golden.normalise import Ordered

    if isinstance(value, datetime):
        return "<timestamp>"
    if isinstance(value, Ordered):
        return Ordered(
            tuple(
                tuple(_without_times(item) for item in group) for group in value.groups
            )
        )
    if isinstance(value, dict):
        return {key: _without_times(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_without_times(item) for item in value]
    return value
