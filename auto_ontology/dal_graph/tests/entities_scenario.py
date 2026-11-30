# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The sources and entity-columns scenario: what their differential test runs
on both stores.

``ontology.yaml`` seeds the sources of the two fixture catalogs of
:mod:`.catalog_scenario` before anything is ingested; the catalogs are
ingested under them; a person edits a source and the credentials it must
refuse. Terms are hung on the catalog through the overlay, and then the model
proposes which columns name entities of which Term, a person certifies and
rejects, and may not certify a column for a second Term; the model proposes
again around those decisions and withdraws what it no longer picks. The catalog changes under the links: a re-ingest drops a
linked column, a Term is deleted, a column is deleted. Last, a source is
cleared and one is added for a database not ingested yet.

After every step :func:`read_public` asks every public read of the two
modules what it answers, under the order that read promises.
"""

from __future__ import annotations

import contextlib
import importlib
from collections.abc import Callable
from dataclasses import dataclass, field
from types import ModuleType
from typing import Any

from auto_ontology.dal_graph.tests import catalog_scenario, differential
from auto_ontology.dal_graph.tests.catalog_scenario import CHINOOK, PAGILA, Names
from auto_ontology.dal_graph.tests.differential import Implementation, Row
from auto_ontology.dal_graph.tests.terms_scenario import _without_times
from dev_tools.fixtures.write_golden.normalise import exact
from dev_tools.fixtures.write_golden.observer import Graph

#: A database the scenario makes outside the fixture catalogs is named so.
PREFIX = "e2 "
MODEL = "e2-model"
MISSING = "00000000-0000-4000-8000-00000000dead"

#: The Terms the links point at, named as the catalog overlay names them.
TERMS = ("port Customer", "port Artist", "port Track")

#: What a link carries, as the SQL row held it.
_NAMES_PROPERTIES = (
    "state",
    "proposed_by",
    "proposer",
    "reason",
    "proposed_at",
    "decided_by",
    "decided_at",
)


# ---------------------------------------------------------------------------
# The implementations
# ---------------------------------------------------------------------------


@dataclass
class EntitiesImplementation:
    """The connections and entity-columns modules on one store, over that
    store's catalog group."""

    base: Implementation
    connections: ModuleType
    entity_columns: ModuleType
    read_graph: Callable[[set[str]], Graph]
    #: A person's writes, as a writing request stamps them.
    person: Callable[[], contextlib.AbstractContextManager[None]]
    #: ``ontology.yaml``'s sources, stored by the ingest job's seeding.
    configuration: Callable[[], contextlib.AbstractContextManager[None]]
    memo: dict[str, Any] = field(default_factory=dict)

    @property
    def name(self) -> str:
        return self.base.name


class RondbEntitiesOverlay(differential.RondbOverlay):
    def delete_term(self, term_id: str) -> None:
        from auto_ontology.dal import schema as s
        from auto_ontology.dal.session import store

        store().query_write(s.term.delete().where(s.term.c.id == term_id))


class RelateEntitiesOverlay(differential.RelateOverlay):
    def delete_term(self, term_id: str) -> None:
        from auto_ontology.store import cypher, graph_schema

        cypher.delete_nodes(graph_schema.TERM, [term_id])


def _modules(prefix: str) -> dict[str, ModuleType]:
    return {
        name: importlib.import_module(f"{prefix}.{name}")
        for name in ("connections", "entity_columns")
    }


def rondb() -> EntitiesImplementation:
    base = differential.rondb()
    base.overlay = RondbEntitiesOverlay()
    return EntitiesImplementation(
        base=base,
        read_graph=rondb_graph,
        person=contextlib.nullcontext,
        configuration=contextlib.nullcontext,
        **_modules("auto_ontology.dal"),
    )


def relate() -> EntitiesImplementation:
    from auto_ontology.store import provenance
    from auto_ontology.store.provenance import Source

    base = differential.relate()
    base.overlay = RelateEntitiesOverlay()
    return EntitiesImplementation(
        base=base,
        read_graph=relate_graph,
        person=lambda: provenance.source(Source.PERSON),
        configuration=lambda: provenance.source(Source.IMPORT, "ontology.yaml"),
        **_modules("auto_ontology.dal_graph"),
    )


# ---------------------------------------------------------------------------
# The graph
# ---------------------------------------------------------------------------


def _with_entities(
    graph: Graph, databases: list[Row], links: list[tuple[str, str, Row]]
) -> Graph:
    """*graph*, the catalog reader's, with the scenario's own databases and
    every ``NAMES`` link."""
    for row in databases:
        if row["id"] not in graph.nodes["Database"]:
            graph.nodes["Database"][row["id"]] = differential._project("Database", row)
            graph.identities.append(("Database", str(row["name"]), row["id"]))
    graph.links["NAMES"] = links
    return graph


def rondb_graph(statements: set[str]) -> Graph:
    """DIRECT TABLE READ of what the scenario made on RonDB."""
    from sqlalchemy import select

    from auto_ontology.dal import schema as s
    from auto_ontology.dal_graph.tests.differential import _rows, _where_in

    graph = differential._rondb_graph(statements)
    databases = _rows(
        select(s.catalog_database).where(s.catalog_database.c.name.like(f"{PREFIX}%"))
    )
    links = [
        (
            row["column_id"],
            row["term_id"],
            {name: row[name] for name in _NAMES_PROPERTIES},
        )
        for row in _where_in(
            s.column__names, "column_id", sorted(graph.nodes["Column"])
        )
    ]
    return _with_entities(graph, databases, links)


def relate_graph(statements: set[str]) -> Graph:
    """Every node and relationship of the bound graph, without provenance."""
    from auto_ontology.store import cypher

    graph = differential._relate_graph(statements)
    links = [
        (row["source"], row["target"], {n: row["p"].get(n) for n in _NAMES_PROPERTIES})
        for row in cypher.read(
            "MATCH (c:Column)-[r:NAMES]->(t:Term)\n"
            "RETURN c.id AS source, t.id AS target, properties(r) AS p"
        )
    ]
    if "UNEXPECTED" in graph.links:
        left = [
            (source, target, props)
            for source, target, props in graph.links["UNEXPECTED"]
            if props["type"] != "NAMES"
        ]
        if left:
            graph.links["UNEXPECTED"] = left
        else:
            del graph.links["UNEXPECTED"]
    return _with_entities(graph, [], links)


def clean_rondb(statements: set[str], tags: list[str]) -> None:
    """Delete what a run of the scenario leaves on RonDB: the catalog
    scenario's, and the databases made by name."""
    from sqlalchemy import delete

    from auto_ontology.dal import schema as s
    from auto_ontology.dal.session import store

    differential.clean_rondb(statements, tags)
    store().query_write(
        delete(s.catalog_database).where(s.catalog_database.c.name.like(f"{PREFIX}%"))
    )


# ---------------------------------------------------------------------------
# The steps
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Step:
    name: str
    run: Callable[[EntitiesImplementation, Names, dict[str, Any]], Any]
    #: A step that must raise on both.
    fails: bool = False


STEPS: list[Step] = []


def step(name: str, *, fails: bool = False) -> Callable[[Callable], Callable]:
    def register(run: Callable) -> Callable:
        assert all(known.name != name for known in STEPS), name
        STEPS.append(Step(name, run, fails))
        return run

    return register


def _pagila(names: Names, path: str) -> str:
    return names.column(f"{PAGILA}.public.{path}")


def _chinook(names: Names, path: str) -> str:
    if path.count(".") == 0:
        return names.table(f"{CHINOOK}.main.{path}")
    return names.column(f"{CHINOOK}.main.{path}")


def _term(impl: EntitiesImplementation, name: str) -> str:
    return impl.memo[f"term {name}"]


@step("sources.seed_from_the_configuration")
def _(impl: EntitiesImplementation, names: Names, data: dict[str, Any]) -> Any:
    c = impl.connections
    with impl.configuration():
        return [
            c.insert_connection(
                connection={"data_source": "pagila_ds", "schemas": ["public"]},
                database_name=PAGILA,
            ),
            c.insert_connection(
                connection='{"data_source": " chinook_ds ", "schemas": []}',
                database_name=CHINOOK,
            ),
        ]


@step("ingest.pagila")
def _(impl: EntitiesImplementation, names: Names, data: dict[str, Any]) -> Any:
    return catalog_scenario._ingest(impl.base, data[PAGILA])


@step("ingest.chinook")
def _(impl: EntitiesImplementation, names: Names, data: dict[str, Any]) -> Any:
    return catalog_scenario._ingest(impl.base, data[CHINOOK])


@step("sources.edit_by_a_person")
def _(impl: EntitiesImplementation, names: Names, data: dict[str, Any]) -> Any:
    c = impl.connections
    with impl.person():
        return [
            c.insert_connection(
                connection={"data_source": "pagila_ds", "schemas": [" public "]},
                database_name=PAGILA,
            ),
            c.insert_connection(
                connection={"data_source": "chinook_ds", "table_regex": "^[A-Z]"},
                database_name=CHINOOK,
            ),
        ]


@step("sources.refuse_credentials", fails=True)
def _(impl: EntitiesImplementation, names: Names, data: dict[str, Any]) -> Any:
    with impl.person():
        impl.connections.insert_connection(
            connection={"data_source": "pagila_ds", "user": "u", "password": "p"},
            database_name=PAGILA,
        )


@step("overlay.terms")
def _(impl: EntitiesImplementation, names: Names, data: dict[str, Any]) -> Any:
    o = impl.base.overlay
    for term in TERMS:
        impl.memo[f"term {term}"] = o.term(term, f"The {term}.")
    o.represents(names.table(f"{PAGILA}.public.customer"), _term(impl, "port Customer"))
    o.represents(_chinook(names, "Customer"), _term(impl, "port Customer"))
    o.represents(_chinook(names, "Artist"), _term(impl, "port Artist"))
    o.represents(_chinook(names, "Track"), _term(impl, "port Track"))


#: ``(column, Term, reason)`` the model proposes first.
_PROPOSALS = (
    ("pagila customer.last_name", "port Customer", "surnames of customers"),
    ("pagila customer.email", "port Customer", "one address per customer"),
    ("chinook Customer.Company", "port Customer", "companies that buy"),
    ("chinook Customer.LastName", "port Customer", None),
    ("chinook Customer.Company", "port Artist", "a guess"),
    ("chinook Artist.Name", "port Artist", "artist names"),
    ("chinook Track.MediaTypeId", "port Track", "a media type"),
)


def _column(names: Names, path: str) -> str:
    database, rest = path.split(" ", 1)
    return _pagila(names, rest) if database == "pagila" else _chinook(names, rest)


@step("entities.propose")
def _(impl: EntitiesImplementation, names: Names, data: dict[str, Any]) -> Any:
    ec = impl.entity_columns
    return [
        ec.propose(
            _column(names, column), _term(impl, term), proposer=MODEL, reason=reason
        )
        for column, term, reason in _PROPOSALS
    ]


@step("entities.propose_again")
def _(impl: EntitiesImplementation, names: Names, data: dict[str, Any]) -> Any:
    ec = impl.entity_columns
    customer = _term(impl, "port Customer")
    out = [
        ec.propose(
            _column(names, "pagila customer.last_name"),
            customer,
            proposer=MODEL,
            reason="family names",
        ),
        ec.propose(
            _column(names, "chinook Customer.LastName"),
            customer,
            proposer=MODEL,
        ),
    ]
    with impl.person():
        out.append(
            ec.propose(
                _column(names, "chinook Customer.Email"),
                customer,
                proposed_by="person",
                proposer="bob",
                reason="an address names its customer",
            )
        )
    return out


@step("entities.decide")
def _(impl: EntitiesImplementation, names: Names, data: dict[str, Any]) -> Any:
    ec = impl.entity_columns
    with impl.person():
        return [
            ec.certify(
                _column(names, "chinook Customer.Company"),
                _term(impl, "port Customer"),
                by="ada",
            ),
            ec.reject(
                _column(names, "chinook Customer.Company"),
                _term(impl, "port Artist"),
                by="ada",
            ),
            ec.certify(
                _column(names, "chinook Track.Composer"),
                _term(impl, "port Artist"),
                by="ada",
            ),
            ec.certify(
                _column(names, "chinook Artist.Name"),
                _term(impl, "port Artist"),
                by=None,
            ),
            ec.certify(
                _column(names, "chinook Artist.Name"),
                _term(impl, "port Artist"),
                by="ada",
            ),
        ]


@step("entities.certify_for_a_second_term", fails=True)
def _(impl: EntitiesImplementation, names: Names, data: dict[str, Any]) -> Any:
    with impl.person():
        impl.entity_columns.certify(
            _column(names, "chinook Customer.Company"),
            _term(impl, "port Artist"),
            by="bob",
        )


@step("entities.certify_again_and_reject_elsewhere")
def _(impl: EntitiesImplementation, names: Names, data: dict[str, Any]) -> Any:
    ec = impl.entity_columns
    company = _column(names, "chinook Customer.Company")
    with impl.person():
        return [
            ec.certify(company, _term(impl, "port Customer"), by="bob"),
            ec.reject(company, _term(impl, "port Track"), by="bob"),
        ]


@step("entities.propose_around_decisions")
def _(impl: EntitiesImplementation, names: Names, data: dict[str, Any]) -> Any:
    ec = impl.entity_columns
    company = _column(names, "chinook Customer.Company")
    return [
        ec.propose(company, _term(impl, "port Customer"), proposer=MODEL),
        ec.propose(company, _term(impl, "port Artist"), proposer=MODEL),
        ec.propose(company, _term(impl, "port Track"), proposer=MODEL),
        ec.propose(
            _column(names, "chinook Customer.LastName"),
            _term(impl, "port Artist"),
            proposer=MODEL,
            reason="maybe",
        ),
    ]


@step("entities.withdraw")
def _(impl: EntitiesImplementation, names: Names, data: dict[str, Any]) -> Any:
    ec = impl.entity_columns
    keep = [(_column(names, "chinook Customer.LastName"), _term(impl, "port Customer"))]
    return [
        ec.withdraw_proposals(_chinook(names, "Customer"), keep),
        ec.withdraw_proposals(_chinook(names, "Customer"), keep),
        ec.withdraw_proposals(_chinook(names, "Genre")),
    ]


@step("entities.link_to_a_missing_column", fails=True)
def _(impl: EntitiesImplementation, names: Names, data: dict[str, Any]) -> Any:
    impl.entity_columns.propose(MISSING, _term(impl, "port Customer"), proposer=MODEL)


@step("entities.certify_a_missing_term", fails=True)
def _(impl: EntitiesImplementation, names: Names, data: dict[str, Any]) -> Any:
    with impl.person():
        impl.entity_columns.certify(
            _column(names, "chinook Customer.Company"), MISSING, by="ada"
        )


@step("reingest.chinook.changed")
def _(impl: EntitiesImplementation, names: Names, data: dict[str, Any]) -> Any:
    return catalog_scenario._ingest(
        impl.base, catalog_scenario.chinook_changed(data[CHINOOK], archive=True)
    )


@step("delete.term")
def _(impl: EntitiesImplementation, names: Names, data: dict[str, Any]) -> Any:
    impl.base.overlay.delete_term(_term(impl, "port Artist"))


@step("entities.certify_once_the_term_is_gone")
def _(impl: EntitiesImplementation, names: Names, data: dict[str, Any]) -> Any:
    with impl.person():
        return impl.entity_columns.certify(
            _column(names, "chinook Track.Composer"),
            _term(impl, "port Track"),
            by="ada",
        )


@step("delete.columns")
def _(impl: EntitiesImplementation, names: Names, data: dict[str, Any]) -> Any:
    impl.base.db.delete_columns_batch([_column(names, "pagila customer.email")])


@step("sources.clear")
def _(impl: EntitiesImplementation, names: Names, data: dict[str, Any]) -> Any:
    with impl.person():
        impl.connections.clear_connection(database_name=CHINOOK)
        impl.connections.clear_connection(database_name=CHINOOK)
        impl.connections.clear_connection(database_name=f"{PREFIX}nowhere")


@step("sources.add_before_ingest")
def _(impl: EntitiesImplementation, names: Names, data: dict[str, Any]) -> Any:
    with impl.person():
        return impl.connections.insert_connection(
            connection={"data_source": "fresh_ds"}, database_name=f"{PREFIX}fresh"
        )


@step("reingest.pagila.keeps_its_source")
def _(impl: EntitiesImplementation, names: Names, data: dict[str, Any]) -> Any:
    return catalog_scenario._ingest(
        impl.base, {k: v for k, v in data[PAGILA].items() if k != "queries"}
    )


# ---------------------------------------------------------------------------
# The public reads after a step
# ---------------------------------------------------------------------------


@dataclass
class Scope:
    """What the scenario made, by name, from one implementation's graph."""

    databases: dict[str, str]
    tables: dict[str, str]
    columns: dict[str, str]
    terms: dict[str, str]

    @classmethod
    def of(cls, graph: Graph) -> Scope:
        by_kind: dict[str, dict[str, str]] = {}
        for kind, key, node_id in graph.identities:
            if node_id in graph.nodes.get(kind, {}):
                by_kind.setdefault(kind, {})[key] = node_id
        return cls(
            databases=by_kind.get("Database", {}),
            tables=by_kind.get("Table", {}),
            columns=by_kind.get("Column", {}),
            terms={k: v for k, v in by_kind.get("Term", {}).items() if k in TERMS},
        )


#: Columns whose links are read one by one, by catalog path.
_COLUMNS = (
    f"{PAGILA}.public.customer.last_name",
    f"{PAGILA}.public.customer.email",
    f"{CHINOOK}.main.Customer.Company",
    f"{CHINOOK}.main.Customer.LastName",
    f"{CHINOOK}.main.Customer.Email",
    f"{CHINOOK}.main.Artist.Name",
    f"{CHINOOK}.main.Track.Composer",
    f"{CHINOOK}.main.Track.MediaTypeId",
)
_TABLES = (
    f"{PAGILA}.public.customer",
    f"{CHINOOK}.main.Customer",
    f"{CHINOOK}.main.Artist",
    f"{CHINOOK}.main.Track",
)


def read_public(impl: EntitiesImplementation, graph: Graph) -> dict[str, Any]:
    """Every public read of the two modules, on what the scenario made."""
    c, ec = impl.connections, impl.entity_columns
    scope = Scope.of(graph)
    ours = set(scope.databases)
    terms = set(scope.terms.values())
    out: dict[str, Any] = {}

    out["list_connections"] = exact(
        [row for row in c.list_connections() if row["database_name"] in ours]
    )
    out["verify_connectivity"] = c.verify_connectivity()

    for column_path in _COLUMNS:
        column_id = scope.columns.get(column_path)
        if column_id is None:
            continue
        for term, term_id in sorted(scope.terms.items()):
            out[f"get_link:{column_path}->{term}"] = ec.get_link(column_id, term_id)
    for term, term_id in sorted(scope.terms.items()):
        for label, states in (
            ("any", None),
            ("proposed", ["proposed"]),
            ("decided", ("certified", "rejected")),
            ("none", []),
        ):
            out[f"list_by_term:{term}[{label}]"] = exact(
                ec.list_by_term(term_id, states=states)
            )
    out["list_by_term:missing"] = ec.list_by_term(MISSING)
    for table_path in _TABLES:
        table_id = scope.tables.get(table_path)
        if table_id is not None:
            out[f"list_for_table:{table_path}"] = exact(ec.list_for_table(table_id))
    out["list_for_table:missing"] = ec.list_for_table(MISSING)
    out["list_certified"] = exact(
        [row for row in ec.list_certified() if row["term_id"] in terms]
    )
    for database in sorted(ours):
        out[f"tables_with_terms:{database}"] = exact(
            [
                {**table, "terms": exact(table["terms"])}
                for table in ec.tables_with_terms(database)
            ]
        )
    return {
        key: _without_times(catalog_scenario.plain_keep(value))
        for key, value in out.items()
    }
