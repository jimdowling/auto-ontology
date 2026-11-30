# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The Exploration scenario: what its differential test runs on both stores.

Exploration owns no label and writes nothing, so its scenario is the terms
group's (:mod:`.terms_scenario`): the two fixture catalogs with their query
history, foreign keys and a self-referential one, compilation's Terms,
attributes and semantic foreign keys, a person's edits, SQL attributes and an
analysis, zones; then a re-ingest, a dropped schema, deleted columns and a
deleted table. Three steps of its own add what only Exploration tells apart:
a ``manual`` Term and attribute, a statement that reads both databases, and
statements of spaces only and of a newline, which MySQL's ``TRIM`` told apart.

After every step that changed the graph :func:`read_public` asks every
Exploration read what it answers, for an admin and through each set of
zones, under the order that read promises. Where the SQL took one row of
several with no order, the comparison is that the answer is one of them.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable
from dataclasses import dataclass
from types import ModuleType
from typing import Any

from auto_ontology.dal_graph.tests import catalog_scenario, terms_scenario
from auto_ontology.dal_graph.tests.catalog_scenario import CHINOOK, PAGILA, Names
from auto_ontology.dal_graph.tests.differential import Row
from auto_ontology.dal_graph.tests.terms_scenario import (
    TermsImplementation,
    _link_path_shape,
    _without_times,
)
from dev_tools.fixtures.write_golden.normalise import ordered
from dev_tools.fixtures.write_golden.observer import Graph

MISSING = terms_scenario.MISSING

CROSS = "SELECT r.customer_id, t.Name AS x1_cross FROM rental r, Track t"
SPACES = "     "
NEWLINE = " \n "
STATEMENTS = {CROSS, SPACES, NEWLINE}


# ---------------------------------------------------------------------------
# The implementations
# ---------------------------------------------------------------------------


@dataclass
class ExplorationImplementation:
    """Exploration on one store, over that store's terms scenario."""

    terms: TermsImplementation
    exploration: ModuleType

    @property
    def name(self) -> str:
        return self.terms.name

    @property
    def base(self) -> Any:
        return self.terms.base

    @property
    def read_graph(self) -> Callable[[set[str]], Graph]:
        return self.terms.read_graph


class RondbExplorationOverlay(terms_scenario.RondbTermsOverlay):
    def statement(self, text: str, table_ids: list[str], column_ids: list[str]) -> str:
        from auto_ontology.dal import schema as s
        from auto_ontology.dal.session import store

        sql_id = self._insert(s.sql_query, {"sql_full_query": text})
        for table_id in table_ids:
            store().query_write(
                s.sql_query__table.insert().values(
                    sql_query_id=sql_id, table_id=table_id
                )
            )
        for column_id in column_ids:
            store().query_write(
                s.sql_query__column.insert().values(
                    sql_query_id=sql_id, column_id=column_id
                )
            )
        return sql_id

    def manual_term(self, name: str, table_id: str) -> str:
        from auto_ontology.dal import schema as s

        term_id = self._insert(s.term, {"name": name, "source": "manual"})
        self.represents(table_id, term_id)
        return term_id

    def manual_attribute(self, name: str, term_id: str, column_id: str) -> str:
        from auto_ontology.dal import schema as s
        from auto_ontology.dal.session import store

        attribute_id = self._insert(
            s.column_attribute,
            {
                "name": name,
                "source": "manual",
                "source_column": name,
                "term_name": name,
                "table_id": "",
            },
        )
        store().query_write(
            s.column_attribute__term.insert().values(
                attribute_id=attribute_id, term_id=term_id
            )
        )
        store().query_write(
            s.column__has_attribute.insert().values(
                column_id=column_id, attribute_id=attribute_id
            )
        )
        return attribute_id


class RelateExplorationOverlay(terms_scenario.RelateTermsOverlay):
    """With the defaults the SQL columns had, as the groups' own writes set
    them."""

    def statement(self, text: str, table_ids: list[str], column_ids: list[str]) -> str:
        from auto_ontology.store import graph_schema

        sql_id = self._create(
            "Sql", graph_schema.node("Sql").created({"sql_full_query": text})
        )
        for table_id in table_ids:
            self._link(("Sql", sql_id), "SQL", ("Table", table_id))
        for column_id in column_ids:
            self._link(("Sql", sql_id), "SQL", ("Column", column_id))
        return sql_id

    def manual_term(self, name: str, table_id: str) -> str:
        from auto_ontology.dal.types import utcnow

        term_id = self._create(
            "Term",
            {
                "name": name,
                "source": "manual",
                "generation_status": "generated",
                "created": utcnow(),
            },
        )
        self.represents(table_id, term_id)
        return term_id

    def manual_attribute(self, name: str, term_id: str, column_id: str) -> str:
        from auto_ontology.dal.types import utcnow

        attribute_id = self._create(
            "ColumnAttribute",
            {
                "name": name,
                "source": "manual",
                "source_column": name,
                "term_name": name,
                "table_id": "",
                "certified": False,
                "pii_processed": False,
                "created": utcnow(),
            },
        )
        self._link(("ColumnAttribute", attribute_id), "PROPERTY_OF", ("Term", term_id))
        self._link(
            ("Column", column_id), "HAS_ATTRIBUTE", ("ColumnAttribute", attribute_id)
        )
        return attribute_id


def _with(impl: TermsImplementation, overlay: Any, prefix: str) -> Any:
    impl.base.overlay = overlay
    return ExplorationImplementation(
        terms=impl, exploration=importlib.import_module(f"{prefix}.exploration")
    )


def rondb() -> ExplorationImplementation:
    return _with(terms_scenario.rondb(), RondbExplorationOverlay(), "auto_ontology.dal")


def relate() -> ExplorationImplementation:
    return _with(
        terms_scenario.relate(), RelateExplorationOverlay(), "auto_ontology.dal_graph"
    )


def clean_rondb(statements: set[str], tags: list[str]) -> None:
    terms_scenario.clean_rondb(statements | STATEMENTS, tags)


# ---------------------------------------------------------------------------
# The steps
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Step:
    name: str
    run: Callable[[ExplorationImplementation, Names, dict[str, Any]], Any]
    #: A step that must raise on both.
    fails: bool = False


def _of_terms(name: str) -> Step:
    found = next(step for step in terms_scenario.STEPS if step.name == name)
    return Step(
        name,
        lambda impl, names, data: found.run(impl.terms, names, data),
        found.fails,
    )


def _overlay_exploration(
    impl: ExplorationImplementation, names: Names, data: dict[str, Any]
) -> Any:
    o = impl.base.overlay
    film = names.table(f"{PAGILA}.public.film")
    title = names.column(f"{PAGILA}.public.film.title")
    term = o.manual_term("b1 Manual Film", film)
    o.manual_attribute("b1 manual title", term, title)
    rental = names.table(f"{PAGILA}.public.rental")
    track = names.table(f"{CHINOOK}.main.Track")
    impl.base.statements.add(CROSS)
    o.statement(
        CROSS,
        [rental, track],
        [
            names.column(f"{PAGILA}.public.rental.customer_id"),
            names.column(f"{CHINOOK}.main.Track.Name"),
        ],
    )


def _blank(text: str, tables: tuple[str, ...]) -> Callable[..., Any]:
    def run(impl: ExplorationImplementation, names: Names, data: dict[str, Any]) -> Any:
        impl.base.statements.add(text)
        impl.base.overlay.statement(
            text, [names.table(f"{PAGILA}.public.{table}") for table in tables], []
        )

    return run


STEPS: list[Step] = [
    *(
        _of_terms(name)
        for name in (
            "ingest.pagila",
            "ingest.chinook",
            "overlay.governance",
            "terms.compile",
            "terms.compile_again",
            "attributes.compile",
            "semantic_fk.compile",
            "descriptions.compile",
            "person.edits",
            "overlay.semantic",
        )
    ),
    Step("overlay.exploration", _overlay_exploration),
    Step("overlay.statement_of_spaces", _blank(SPACES, ("actor", "store"))),
    Step("overlay.statement_of_a_newline", _blank(NEWLINE, ("actor", "payment"))),
    *(
        _of_terms(name)
        for name in (
            "reingest.chinook.changed",
            "reingest.chinook.schema_dropped",
            "delete.columns",
            "delete.table",
        )
    ),
]


# ---------------------------------------------------------------------------
# The public reads after a step
# ---------------------------------------------------------------------------


@dataclass
class Scope:
    """What the scenario made, from one implementation's graph."""

    keys: dict[str, str]
    databases: dict[str, str]
    tables: dict[str, str]
    columns: dict[str, str]
    terms: dict[str, str]
    attributes: dict[str, str]
    sql_attributes: dict[str, str]
    statements: dict[str, str]
    zones: dict[str, str]

    @classmethod
    def of(cls, graph: Graph) -> Scope:
        by_kind: dict[str, dict[str, str]] = {}
        keys: dict[str, str] = {}
        for kind, key, node_id in graph.identities:
            if node_id in graph.nodes.get(kind, {}):
                by_kind.setdefault(kind, {})[key] = node_id
                keys[node_id] = key
        return cls(
            keys=keys,
            databases=by_kind.get("Database", {}),
            tables=by_kind.get("Table", {}),
            columns=by_kind.get("Column", {}),
            terms=by_kind.get("Term", {}),
            attributes=by_kind.get("ColumnAttribute", {}),
            sql_attributes=by_kind.get("SqlAttribute", {}),
            statements=by_kind.get("Sql", {}),
            zones=by_kind.get("Zone", {}),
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


_P, _C = f"{PAGILA}.public", f"{CHINOOK}.main"
#: Columns whose expansion is read, by catalog path.
_COLUMNS = tuple(
    f"{_P}.{path}"
    for path in (
        "rental.customer_id",
        "rental.inventory_id",
        "customer.customer_id",
        "customer.email",
        "customer.store_id",
        "film.film_id",
        "film.title",
        "film.language_id",
        "film.original_language_id",
        "language.language_id",
        "inventory.film_id",
        "actor.actor_id",
    )
) + tuple(
    f"{_C}.{path}"
    for path in (
        "Track.Name",
        "Track.GenreId",
        "Genre.GenreId",
        "Artist.ArtistId",
        "Employee.EmployeeId",
        "Employee.ReportsTo",
    )
)
#: Tables whose related pages are read page by page.
_PAGED_TABLES = (f"{_P}.film", f"{_P}.language", f"{_C}.Track", f"{_P}.customer")


def _by_name(rows: list[Row], what: str, total: bool, *, lower: bool = False) -> Any:
    return ordered(
        rows,
        key=lambda r: (r["name"] or "").lower() if lower else (r["name"] or ""),
        tie=(lambda r: r["id"]) if total else None,
        what=what,
    )


def _by_table_and_name(rows: list[Row], what: str, total: bool) -> Any:
    return ordered(
        rows,
        key=lambda r: (r["table_name"] or "", r["name"] or ""),
        tie=(lambda r: r["id"]) if total else None,
        what=what,
    )


def _edge(edge: Row, keys: dict[str, str]) -> Row:
    """*edge* turned to the natural-key order of its tables, which two runs
    share: the stores order it by their random ids, and swap the column pairs
    of its foreign keys with it."""
    if keys[edge["source"]] <= keys[edge["target"]]:
        return edge
    return {
        **edge,
        "source": edge["target"],
        "target": edge["source"],
        "foreign_keys": [
            {
                "source_column": key["target_column"],
                "target_column": key["source_column"],
                "source_sample_values": key["target_sample_values"],
                "target_sample_values": key["source_sample_values"],
            }
            for key in edge["foreign_keys"]
        ],
    }


def _edges(edges: list[Row], scope: Scope, what: str) -> dict[str, Any]:
    ours = [
        edge
        for edge in edges
        if edge["source"] in scope.keys and edge["target"] in scope.keys
    ]
    return {
        "edges": [_edge(edge, scope.keys) for edge in ours],
        "ordered by id": [(e["source"], e["target"]) for e in ours]
        == sorted((e["source"], e["target"]) for e in ours),
        "source below target": all(e["source"] < e["target"] for e in ours),
    }


def _term_links(links: list[Row], scope: Scope) -> dict[str, Any]:
    """The semantic graph's links between the scenario's Terms, each turned to
    the natural-key order of its ends as :func:`_edge` turns an edge."""
    ours = [
        link
        for link in links
        if {link["source"], link["target"]} <= set(scope.terms.values())
    ]
    return {
        "links": [
            link
            if scope.keys[link["source"]] <= scope.keys[link["target"]]
            else {**link, "source": link["target"], "target": link["source"]}
            for link in ours
        ],
        "ordered by id": [(k["source"], k["target"]) for k in ours]
        == sorted((k["source"], k["target"]) for k in ours),
        "source below target": all(k["source"] < k["target"] for k in ours),
    }


def _one_of(chosen: Row | None, candidates: set[str]) -> Any:
    """What a ``LIMIT 1`` with no order chose: itself when there was one
    candidate, else that it is one of them."""
    if chosen is None or len(candidates) <= 1:
        return chosen
    return {"one of": sorted(candidates), "is one": chosen["id"] in candidates}


def _attribute_candidates(graph: Graph, column_id: str) -> set[str]:
    semantic = {
        node_id
        for node_id, props in graph.nodes.get("ColumnAttribute", {}).items()
        if props.get("source") == "semantic"
    }
    return {
        target
        for kind in ("HAS_ATTRIBUTE", "SEMANTIC_FK")
        for source, target, _ in graph.links.get(kind, [])
        if source == column_id and target in semantic
    }


def _key_targets(graph: Graph, column_id: str, visible: set[str] | None) -> set[str]:
    tables = {
        child: parent
        for parent, child, _ in graph.links.get("CONTAINS", [])
        if child in graph.nodes.get("Column", {})
    }
    return {
        target
        for source, target, _ in graph.links.get("FOREIGN_KEY", [])
        if source == column_id and (visible is None or tables.get(target) in visible)
    }


def read_public(impl: ExplorationImplementation, graph: Graph) -> dict[str, Any]:
    """Every Exploration read, on what the scenario made."""
    e = impl.exploration
    users = importlib.import_module(
        "auto_ontology.dal_graph.users"
        if impl.name == "relate"
        else "auto_ontology.dal.users"
    )
    total = impl.name == "relate"
    scope = Scope.of(graph)
    ours_tables = set(scope.tables.values())
    ours_terms = set(scope.terms.values())
    out: dict[str, Any] = {}

    for label, zone_ids in _zone_sets(scope).items():
        resolved = users.resolve_accessible_catalog_ids(zone_ids)
        visible = None if resolved is None else set(resolved["table_ids"])
        edges = e.fetch_data_exploration_edges(zone_ids)
        out[f"fetch_data_exploration_edges[{label}]"] = _edges(
            edges, scope, "fetch_data_exploration_edges"
        )
        out[f"fetch_table_zones_map[{label}]"] = {
            key: value
            for key, value in e.fetch_table_zones_map(zone_ids).items()
            if key in ours_tables
        }

        payload = e.fetch_data_exploration_graph(zone_ids)
        nodes = [node for node in payload["nodes"] if node["id"] in ours_tables]
        out[f"fetch_data_exploration_graph[{label}]"] = {
            "nodes": _by_name(nodes, "fetch_data_exploration_graph", total),
            "links": _edges(payload["links"], scope, "links")["edges"],
        }
        degrees = {node["id"]: node["relationship_count"] for node in nodes}
        totals = {
            table_id: e.fetch_exploration_related_nodes(table_id, "data", zone_ids)[
                "total"
            ]
            for table_id in sorted(degrees)
        }
        out[f"degree is the related total[{label}]"] = degrees == totals
        if zone_ids:
            limited = e.fetch_data_exploration_graph(zone_ids, limit=3)
            out[f"fetch_data_exploration_graph[{label}, limit 3]"] = [
                node["name"] for node in limited["nodes"]
            ]
        for database, database_id in sorted(scope.databases.items()):
            whole = e.fetch_data_exploration_graph(
                zone_ids, limit=1, database_id=database_id
            )
            out[f"fetch_data_exploration_graph[{label}, {database}]"] = {
                "nodes": _by_name(whole["nodes"], "graph by database", total),
                "links": _edges(whole["links"], scope, "links")["edges"],
            }
            semantic = e.fetch_semantic_exploration_graph(
                zone_ids, limit=1, database_id=database_id
            )
            out[f"fetch_semantic_exploration_graph[{label}, {database}]"] = {
                "nodes": [n["id"] for n in semantic["nodes"] if n["id"] in ours_terms],
                "links": _term_links(semantic["links"], scope),
            }

        semantic = e.fetch_semantic_exploration_graph(zone_ids)
        terms = [node for node in semantic["nodes"] if node["id"] in ours_terms]
        out[f"fetch_semantic_exploration_graph[{label}]"] = {
            "nodes": _by_name(terms, "fetch_semantic_exploration_graph", total),
            "links": _term_links(semantic["links"], scope),
        }
        related = {
            term["id"]: e.fetch_exploration_related_nodes(
                term["id"], "semantic", zone_ids
            )
            for term in terms
        }
        out[f"semantic degree is the related total[{label}]"] = all(
            term["relationship_count"] == related[term["id"]]["total"] for term in terms
        )
        if zone_ids:
            limited = e.fetch_semantic_exploration_graph(zone_ids, limit=2)
            out[f"fetch_semantic_exploration_graph[{label}, limit 2]"] = [
                node["name"] for node in limited["nodes"]
            ]

        if label in ("none", "music"):
            continue
        for path, table_id in sorted(scope.tables.items()):
            details = e.fetch_table_exploration_details(table_id, zone_ids)
            out[f"fetch_table_exploration_details:{path}[{label}]"] = {
                **details,
                "queries": details["queries"],
                "queries by id": [q["id"] for q in details["queries"]]
                == sorted(q["id"] for q in details["queries"]),
                "terms": _by_name(details["terms"], "table details", total),
            }
            page = e.fetch_exploration_related_nodes(table_id, "data", zone_ids)
            out[f"related nodes:{path}[{label}]"] = {
                **page,
                "nodes": _by_name(page["nodes"], "related nodes", total),
            }
        for name, term_id in sorted(scope.terms.items()):
            details = e.fetch_term_exploration_details(term_id, zone_ids)
            out[f"fetch_term_exploration_details:{name}[{label}]"] = {
                **details,
                "tables": _by_name(details["tables"], "term details", total),
            }
            page = related.get(term_id) or e.fetch_exploration_related_nodes(
                term_id, "semantic", zone_ids
            )
            out[f"related terms:{name}[{label}]"] = {
                **page,
                "nodes": _by_name(page["nodes"], "related terms", total, lower=True),
            }
        for path in _COLUMNS:
            column_id = scope.columns.get(path)
            if column_id is None:
                continue
            details = e.fetch_column_exploration_details(column_id, zone_ids)
            out[f"fetch_column_exploration_details:{path}[{label}]"] = {
                "column_attribute": _one_of(
                    details["column_attribute"],
                    _attribute_candidates(graph, column_id),
                ),
                "foreign_key_column": _one_of(
                    details["foreign_key_column"],
                    _key_targets(graph, column_id, visible),
                ),
                "referencing_columns": _by_table_and_name(
                    details["referencing_columns"], "referencing", total
                ),
                "sql_queries": details["sql_queries"],
            }
        for name, attribute_id in sorted(scope.attributes.items()):
            details = e.fetch_column_attribute_exploration_details(
                attribute_id, zone_ids
            )
            out[f"fetch_column_attribute_exploration_details:{name}[{label}]"] = {
                **details,
                "columns": _by_table_and_name(details["columns"], "columns", total),
            }
        for name, attribute_id in sorted(scope.sql_attributes.items()):
            out[f"fetch_sql_attribute_exploration_details:{name}[{label}]"] = (
                e.fetch_sql_attribute_exploration_details(attribute_id, zone_ids)
            )
        for key, sql_id in sorted(scope.statements.items()):
            details = e.fetch_sql_exploration_details(sql_id, zone_ids)
            out[f"fetch_sql_exploration_details:{key}[{label}]"] = {
                "custom_analyses": _by_name(details["custom_analyses"], "a", total),
                "columns": _by_table_and_name(details["columns"], "columns", total),
                "tables": _by_name(details["tables"], "tables", total),
                "sql_attributes": _by_name(details["sql_attributes"], "s", total),
            }

    for path in _PAGED_TABLES:
        table_id = scope.tables.get(path)
        if table_id is None:
            continue
        whole = e.fetch_exploration_related_nodes(table_id, "data")
        pages: list[Row] = []
        for skip in range(0, whole["total"] + 2, 2):
            pages.extend(
                e.fetch_exploration_related_nodes(table_id, "data", skip=skip, limit=2)[
                    "nodes"
                ]
            )
        out[f"related nodes[pages are the whole]:{path}"] = pages == whole["nodes"]
        terms = e.fetch_table_exploration_details(table_id)
        paged = e.fetch_table_exploration_details(table_id, skip=1, limit=1)
        out[f"table details[page]:{path}"] = (
            paged["terms"] == terms["terms"][1:2]
            and paged["terms_total"] == terms["terms_total"]
        )
    for one, other in terms_scenario._LINKED_TERMS:
        if one in scope.terms and other in scope.terms:
            path = e.fetch_semantic_link_path(scope.terms[one], scope.terms[other])
            out[f"fetch_semantic_link_path:{one}->{other}"] = _link_path_shape(
                path["hops"]
            )
            out[f"fetch_semantic_link_path:{one}->{other}[none]"] = (
                e.fetch_semantic_link_path(scope.terms[one], scope.terms[other], [])
            )
    out["fetch_semantic_link_path:missing"] = e.fetch_semantic_link_path(
        MISSING, MISSING
    )
    out["fetch_table_exploration_details:missing"] = e.fetch_table_exploration_details(
        MISSING
    )
    out["fetch_column_exploration_details:missing"] = (
        e.fetch_column_exploration_details(MISSING)
    )
    out["fetch_sql_exploration_details:missing"] = e.fetch_sql_exploration_details(
        MISSING
    )
    return {
        key: _without_times(catalog_scenario.plain_keep(value))
        for key, value in out.items()
    }
