# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The scripted mutation scenario: every write the oracle pins, in a fixed order.

Each step is one write as the application makes it. Where a route composes
several calls itself (saving a rule, taking ``PII`` off a column, editing a
term), the step makes the same calls in the same order, because the route
handlers need a signed request and add nothing the store sees. Every call into
the application goes through :meth:`Context.call`, which is how the recorder
knows which functions the scenario reaches.

A step finds the objects it works on by name, through public reads, at the
moment it runs. It never carries an id over from the recording, so the same
script runs against any store.
"""

from __future__ import annotations

from collections.abc import Callable
from contextlib import AbstractContextManager
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from dev_tools.fixtures.write_golden.normalise import MaybeUnstored

#: An id nothing has. Bound to ``<missing>`` so it may appear in an error.
MISSING_ID = "00000000-0000-4000-8000-00000000dead"

#: Data source name to the database its (stubbed) connector reports.
SOURCE_DATABASES = {
    "pagila_source": "pagila",
    "pagila_copy": "pagila",
    "crm_source": "crm",
}

#: Tables whose column listing is read after every step, with any table the
#: scenario creates. The graph and the export rows carry every column anyway.
WATCHED_TABLES = frozenset(
    {
        "pagila.public.actor",
        "pagila.public.customer",
        "pagila.public.film",
        "pagila.public.film_actor",
        "pagila.public.language",
        "pagila.public.payment",
        "chinook.main.Track",
    }
)

#: When the query history of the ``history.*`` steps says its statements ran.
HISTORY_FIRST_RUN = datetime(2026, 3, 1, 9, 0, tzinfo=UTC)
HISTORY_SECOND_RUN = datetime(2026, 3, 2, 9, 0, tzinfo=UTC)

#: Timestamps the scenario passes in itself, which the oracle keeps verbatim.
LITERAL_TIMESTAMPS = (HISTORY_FIRST_RUN, HISTORY_SECOND_RUN)


class ScenarioAbort(RuntimeError):
    """Raised by a step to fail a transaction from the outside."""


def transaction() -> Callable[[], AbstractContextManager[None]]:
    """The explicit transaction block of the store the DAL is on: RonDB's
    ``write_transaction``, or ``graph_transaction`` with
    ``AUTO_ONTOLOGY_DAL=graph``, where the RonDB one would bracket nothing the
    graph writes."""
    from auto_ontology._dal_switch import graph_mode

    if graph_mode():
        from auto_ontology.store.context import graph_transaction

        return graph_transaction
    from auto_ontology.dal.session import write_transaction

    return write_transaction


def integrity_error() -> type[Exception]:
    """What the store raises for a duplicate key, which a route that tries a
    write and goes on catches: SQLAlchemy's ``IntegrityError``, or relate's
    with ``AUTO_ONTOLOGY_DAL=graph``."""
    from auto_ontology._dal_switch import graph_mode

    if graph_mode():
        import relate

        return relate.IntegrityError
    from sqlalchemy.exc import IntegrityError

    return IntegrityError


class Context:
    """What a step works with: a recording call, and lookups by name."""

    def __init__(self) -> None:
        self.called: set[str] = set()

    def call(self, function: Callable[..., Any], /, *args: Any, **kwargs: Any) -> Any:
        module = function.__module__.removeprefix("auto_ontology.")
        self.called.add(f"{module}.{function.__name__}")
        return function(*args, **kwargs)

    def _only(self, found: list[Any], what: str) -> Any:
        if len(found) != 1:
            raise LookupError(f"{what}: found {len(found)}, expected one")
        return found[0]

    def table(self, path: str) -> str:
        """The id of ``database.schema.table``."""
        from auto_ontology.dal import datasources

        database, schema, table = path.split(".")
        found = {
            row["table_id"]
            for row in self.call(datasources.fetch_schemas_by_ids)
            if (row["database_name"], row["table_schema"], row["table_name"])
            == (database, schema, table)
        }
        return self._only(sorted(found), path)

    def column(self, path: str) -> str:
        """The id of ``database.schema.table.column``."""
        from auto_ontology.dal import datasources

        database, schema, table, column = path.split(".")
        found = [
            row["column_id"]
            for row in self.call(datasources.fetch_schemas_by_ids)
            if (
                row["database_name"],
                row["table_schema"],
                row["table_name"],
                row["column_name"],
            )
            == (database, schema, table, column)
        ]
        return self._only(found, path)

    def database(self, name: str) -> str:
        from auto_ontology.dal import datasources

        found = [
            row["id"]
            for row in self.call(datasources.fetch_databases)
            if row["name"] == name
        ]
        return self._only(found, name)

    def schema(self, path: str) -> str:
        from auto_ontology.dal import datasources

        database, schema = path.split(".")
        listed = self.call(
            datasources.fetch_schemas_for_database, self.database(database)
        )
        found = [row["id"] for row in listed["schemas"] if row["schema_name"] == schema]
        return self._only(found, path)

    def term(self, name: str) -> str:
        from auto_ontology.dal import terms

        found = [
            row["id"] for row in self.call(terms.fetch_all_terms) if row["name"] == name
        ]
        return self._only(found, f"term {name}")

    def attribute(self, term: str, name: str) -> str:
        """The id of column attribute *name* of term *term*."""
        from auto_ontology.dal import terms

        found = [
            row["id"]
            for row in self.call(
                terms.fetch_column_attributes_by_term_id, self.term(term)
            )
            if row["name"] == name
        ]
        return self._only(found, f"attribute {term}/{name}")

    def sql_attribute(self, name: str) -> str:
        from auto_ontology.dal import sql_attributes

        found = self.call(sql_attributes.find_attr_by_name, name, None)
        return self._only([found] if found else [], f"sql attribute {name}")["id"]

    def analysis(self, name: str) -> str:
        from auto_ontology.dal import custom_analyses

        found = self.call(custom_analyses.find_analysis_by_name, name, None)
        return self._only([found] if found else [], f"analysis {name}")["id"]

    def pql(self, name: str) -> str:
        from auto_ontology.dal import pql_analyses

        found = self.call(pql_analyses.find_pql_analysis_by_name, name, None)
        return self._only([found] if found else [], f"pql analysis {name}")["id"]

    def tag(self, name: str) -> str:
        from auto_ontology.dal import tags

        found = self.call(tags.get_tag_by_name, name)
        return self._only([found] if found else [], f"tag {name}")["id"]

    def rule(self, name: str) -> str:
        from auto_ontology.dal import rules

        found = [
            row["id"] for row in self.call(rules.list_rules) if row["name"] == name
        ]
        return self._only(found, f"rule {name}")

    def acronym(self, name: str) -> str:
        from auto_ontology.dal import settings

        found = self.call(settings.find_acronym, name)
        return self._only([found] if found else [], f"acronym {name}")["id"]

    def zone(self, name: str, holding: str) -> str:
        """The id of the zone *name* that has an item called *holding*."""
        from auto_ontology.dal import zones

        found = [
            zone["id"]
            for zone in self.call(zones.list_zones)
            if zone["name"] == name
            and holding
            in {
                item["name"]
                for item in self.call(zones.get_zone_by_id, zone["id"])["items"]
            }
        ]
        return self._only(found, f"zone {name} holding {holding}")

    def group(self, name: str) -> str:
        from auto_ontology.dal import groups

        found = [
            row["id"] for row in self.call(groups.list_groups) if row["name"] == name
        ]
        return self._only(found, f"group {name}")


@dataclass(frozen=True)
class Step:
    """One write. ``fails`` marks a deliberate failure, which must raise."""

    name: str
    run: Callable[[Context], Any]
    fails: bool = False


STEPS: list[Step] = []


def step(
    name: str, *, fails: bool = False
) -> Callable[[Callable[[Context], Any]], Callable[[Context], Any]]:
    """Append the decorated function to :data:`STEPS` under *name*."""

    def register(run: Callable[[Context], Any]) -> Callable[[Context], Any]:
        if any(known.name == name for known in STEPS):
            raise ValueError(f"two steps are named {name!r}")
        STEPS.append(Step(name, run, fails))
        return run

    return register


# ---------------------------------------------------------------------------
# Terms
# ---------------------------------------------------------------------------
#
# The DAL has no function that deletes a term or a column attribute. They go
# with a semantic reset, a replacing import, or the table they hang off, all
# further down.


def _edit_term(c: Context, term_id: str, *, by: str | None, **patch: Any) -> Any:
    """``PATCH /terms/{id}``, as its route composes it."""
    from auto_ontology.dal import sql_attributes, terms
    from auto_ontology.server.terms import service

    row = c.call(
        terms.update_term,
        term_id,
        name=patch.get("name"),
        description=patch.get("description"),
        name_certified=patch.get("name_certified"),
        description_certified=patch.get("description_certified"),
        owner_id=patch.get("owner_id"),
        set_owner="owner_id" in patch,
        modified_by=by,
        touch=True,
    )
    if row is None:
        return None
    content = "name" in patch or "description" in patch
    renamed = content and (row.get("old_name") or "").strip() != row["name"].strip()
    if renamed:
        c.call(
            sql_attributes.clear_sql_attribute_description_suggestions_for_term,
            term_id,
        )
    if content:
        c.call(
            service.refresh_term_embeddings, term_id, refresh_dependent_attrs=renamed
        )
    return {**row, "certification": c.call(terms.get_term_certification, term_id)}


@step("term.upsert.create")
def _(c: Context) -> Any:
    from auto_ontology.dal import terms

    return c.call(
        terms.upsert_table_term,
        "Actor",
        "A performer credited in a film.",
        c.table("pagila.public.actor"),
        ["performer", "cast member"],
    )


@step("term.upsert.same_table_again")
def _(c: Context) -> Any:
    from auto_ontology.dal import terms

    return c.call(
        terms.upsert_table_term,
        "Actor",
        "Someone who appears in a film.",
        c.table("pagila.public.actor"),
        None,
    )


@step("term.upsert.name_owned_by_another_table")
def _(c: Context) -> Any:
    from auto_ontology.dal import terms

    return c.call(
        terms.upsert_table_term,
        "Film",
        "Which actor appears in which film.",
        c.table("pagila.public.film_actor"),
        ["casting"],
    )


@step("term.upsert.missing_table")
def _(c: Context) -> Any:
    from auto_ontology.dal import terms

    return c.call(terms.upsert_table_term, "Ghost", "No such table.", MISSING_ID)


@step("term.upsert.second_term")
def _(c: Context) -> Any:
    from auto_ontology.dal import terms

    return c.call(
        terms.upsert_table_term,
        "Language",
        "A language a film is spoken in.",
        c.table("pagila.public.language"),
        ["tongue"],
    )


@step("term.edit.description")
def _(c: Context) -> Any:
    return _edit_term(
        c, c.term("Actor"), by="alice", description="A credited performer."
    )


@step("sql_attribute.suggestion.cache")
def _(c: Context) -> Any:
    # The suggester asks an LLM and then stores its answer with this call;
    # only the store's half is driven here.
    from auto_ontology.dal import sql_attributes

    return c.call(
        sql_attributes.set_sql_attribute_description_suggestion,
        c.sql_attribute("film count"),
        "How many films the catalog holds.",
    )


@step("term.edit.rename")
def _(c: Context) -> Any:
    return _edit_term(c, c.term("Film"), by="bob", name="Movie")


@step("term.edit.certify")
def _(c: Context) -> Any:
    return _edit_term(
        c,
        c.term("Actor"),
        by="alice",
        name_certified=True,
        description_certified=True,
    )


@step("term.edit.owner.set")
def _(c: Context) -> Any:
    return _edit_term(c, c.term("Actor"), by="bob", owner_id="alice")


@step("term.edit.owner.clear")
def _(c: Context) -> Any:
    return _edit_term(c, c.term("Actor"), by=None, owner_id=None)


@step("term.compile.description")
def _(c: Context) -> Any:
    # Compilation rewrites a description without ``touch``.
    from auto_ontology.dal import terms

    return c.call(
        terms.update_term, c.term("Language"), description="A spoken language."
    )


@step("term.edit.missing")
def _(c: Context) -> Any:
    return _edit_term(c, MISSING_ID, by="alice", name="Nobody")


@step("term.edit.rename_onto_existing_name", fails=True)
def _(c: Context) -> Any:
    return _edit_term(c, c.term("Customer"), by="alice", name="Movie")


# ---------------------------------------------------------------------------
# Column attributes and semantic foreign keys
# ---------------------------------------------------------------------------


def _merge_attribute(
    c: Context,
    term: str,
    table: str,
    column: str,
    name: str,
    datatype: str,
    description: str | None,
) -> Any:
    from auto_ontology.dal import attributes

    return c.call(
        attributes.merge_column_attribute,
        term_name=term,
        table_id=c.table(table) if table != MISSING_ID else MISSING_ID,
        source_column=column,
        attr_name=name,
        datatype=datatype,
        description=description,
    )


def _edit_attribute(
    c: Context, term: str, attribute: str, *, under: str | None = None, **patch: Any
) -> Any:
    """``PATCH /terms/{id}/column-attributes/{id}``, through its service.

    *under* is the term the request names when it is not the attribute's own.
    """
    from auto_ontology.server.terms import service

    return c.call(
        service.update_column_attribute,
        c.term(under or term),
        c.attribute(term, attribute),
        touch=True,
        **patch,
    )


@step("attribute.merge.create")
def _(c: Context) -> Any:
    return _merge_attribute(
        c,
        "Actor",
        "pagila.public.actor",
        "first_name",
        "actor first name",
        "text",
        "The actor's given name.",
    )


@step("attribute.merge.same_key_again")
def _(c: Context) -> Any:
    return _merge_attribute(
        c,
        "Actor",
        "pagila.public.actor",
        "first_name",
        "actor first name",
        "character varying",
        None,
    )


@step("attribute.merge.second_on_same_column")
def _(c: Context) -> Any:
    return _merge_attribute(
        c,
        "Actor",
        "pagila.public.actor",
        "first_name",
        "actor forename",
        "text",
        "Another name for the same column.",
    )


@step("attribute.merge.key_column")
def _(c: Context) -> Any:
    return _merge_attribute(
        c,
        "Actor",
        "pagila.public.actor",
        "actor_id",
        "actor id",
        "integer",
        "Primary key of actor.",
    )


@step("attribute.merge.language_key")
def _(c: Context) -> Any:
    return _merge_attribute(
        c,
        "Language",
        "pagila.public.language",
        "language_id",
        "language id",
        "integer",
        "Primary key of language.",
    )


@step("attribute.merge.missing_column")
def _(c: Context) -> Any:
    return _merge_attribute(
        c, "Actor", "pagila.public.actor", "no_such_column", "ghost", "text", None
    )


@step("attribute.merge.missing_term")
def _(c: Context) -> Any:
    return _merge_attribute(
        c, "No such term", "pagila.public.actor", "last_name", "ghost", "text", None
    )


@step("attribute.edit.rename_and_describe")
def _(c: Context) -> Any:
    return _edit_attribute(
        c,
        "Actor",
        "actor first name",
        name="actor given name",
        description="The name an actor is credited under.",
        modified_by="alice",
    )


@step("attribute.edit.certify")
def _(c: Context) -> Any:
    return _edit_attribute(
        c, "Actor", "actor given name", certified=True, modified_by="bob"
    )


@step("attribute.edit.sample_values")
def _(c: Context) -> Any:
    return _edit_attribute(
        c,
        "Actor",
        "actor given name",
        sample_values=["PENELOPE", "NICK"],
        modified_by="alice",
    )


@step("attribute.edit.sample_values_on_a_number", fails=True)
def _(c: Context) -> Any:
    return _edit_attribute(
        c, "Actor", "actor id", sample_values=["1", "2"], modified_by="alice"
    )


@step("attribute.edit.under_the_wrong_term")
def _(c: Context) -> Any:
    return _edit_attribute(
        c,
        "Actor",
        "actor id",
        under="Customer",
        description="Not mine.",
        modified_by="alice",
    )


@step("attribute.edit.rename_onto_existing_key", fails=True)
def _(c: Context) -> Any:
    return _edit_attribute(
        c, "Actor", "actor forename", name="actor given name", modified_by="alice"
    )


def _semantic_fk(c: Context, column: str, term: str, attribute: str) -> Any:
    from auto_ontology.dal import attributes

    return c.call(
        attributes.merge_semantic_fk, c.column(column), c.attribute(term, attribute)
    )


@step("semantic_fk.merge")
def _(c: Context) -> Any:
    return _semantic_fk(c, "pagila.public.film_actor.actor_id", "Actor", "actor id")


@step("semantic_fk.merge.again")
def _(c: Context) -> Any:
    return _semantic_fk(c, "pagila.public.film_actor.actor_id", "Actor", "actor id")


@step("semantic_fk.merge.across_databases")
def _(c: Context) -> Any:
    return _semantic_fk(c, "chinook.main.Track.TrackId", "Actor", "actor id")


@step("semantic_fk.merge.first_of_two")
def _(c: Context) -> Any:
    return _semantic_fk(c, "pagila.public.film.language_id", "Language", "language id")


@step("semantic_fk.merge.second_of_two")
def _(c: Context) -> Any:
    return _semantic_fk(
        c, "pagila.public.film.original_language_id", "Language", "language id"
    )


@step("semantic_fk.join_default")
def _(c: Context) -> Any:
    from auto_ontology.dal import attributes

    return c.call(
        attributes.set_semantic_fk_join_default,
        c.table("pagila.public.film"),
        c.attribute("Language", "language id"),
        c.column("pagila.public.film.original_language_id"),
    )


@step("semantic_fk.join_default.column_outside_the_group", fails=True)
def _(c: Context) -> Any:
    from auto_ontology.dal import attributes

    return c.call(
        attributes.set_semantic_fk_join_default,
        c.table("pagila.public.film"),
        c.attribute("Language", "language id"),
        c.column("pagila.public.film.film_id"),
    )


# ---------------------------------------------------------------------------
# Catalog nodes
# ---------------------------------------------------------------------------


def _edit_node(c: Context, node_id: str, properties: dict[str, Any]) -> Any:
    """``PATCH /nodes/{id}``, through its service."""
    from auto_ontology.server.datasources import service

    return c.call(service.update_node_properties, node_id, properties)


@step("catalog.edit.table")
def _(c: Context) -> Any:
    return _edit_node(
        c,
        c.table("pagila.public.film"),
        {"description": "Every film the stores rent.", "description_certified": True},
    )


@step("catalog.edit.table.owner")
def _(c: Context) -> Any:
    return _edit_node(c, c.table("pagila.public.film"), {"owner_id": "alice"})


@step("catalog.edit.column")
def _(c: Context) -> Any:
    return _edit_node(
        c,
        c.column("pagila.public.actor.last_name"),
        {"description": "Family name.", "sample_values": ["GUINESS", "WAHLBERG"]},
    )


@step("catalog.edit.column.clear_samples")
def _(c: Context) -> Any:
    return _edit_node(
        c, c.column("pagila.public.actor.last_name"), {"sample_values": []}
    )


@step("catalog.edit.schema")
def _(c: Context) -> Any:
    return _edit_node(
        c, c.schema("pagila.public"), {"description": "The rental business."}
    )


@step("catalog.edit.database")
def _(c: Context) -> Any:
    return _edit_node(
        c,
        c.database("pagila"),
        {"description": "DVD rental sample.", "description_certified": True},
    )


@step("catalog.edit.unknown_property")
def _(c: Context) -> Any:
    return _edit_node(c, c.table("pagila.public.actor"), {"nickname": "cast"})


@step("catalog.edit.missing")
def _(c: Context) -> Any:
    return _edit_node(c, MISSING_ID, {"description": "Nothing here."})


@step("catalog.edit.sample_values_on_a_number", fails=True)
def _(c: Context) -> Any:
    return _edit_node(
        c, c.column("pagila.public.actor.actor_id"), {"sample_values": ["1"]}
    )


@step("catalog.profile.sample_values")
def _(c: Context) -> Any:
    from auto_ontology.dal import datasources

    return c.call(
        datasources.store_column_sample_values,
        c.table("pagila.public.actor"),
        {"actor_id": [1, 2, 3], "last_name": ["GUINESS", None], "last_update": [None]},
    )


@step("catalog.profile.uniqueness")
def _(c: Context) -> Any:
    from auto_ontology.dal import datasources

    return c.call(
        datasources.store_column_uniqueness,
        c.table("pagila.public.actor"),
        {"actor_id": True, "first_name": False},
    )


@step("catalog.profile.formats")
def _(c: Context) -> Any:
    from auto_ontology.dal import datasources

    return c.call(
        datasources.store_column_date_formats,
        c.table("pagila.public.actor"),
        {"last_update": "YYYY-MM-DD", "first_name": ""},
    )


@step("catalog.junction.mark")
def _(c: Context) -> Any:
    from auto_ontology.dal import datasources

    return c.call(
        datasources.mark_table_as_junction, c.table("pagila.public.film_actor")
    )


@step("catalog.junction.mark_again")
def _(c: Context) -> Any:
    from auto_ontology.dal import datasources

    return c.call(
        datasources.mark_table_as_junction, c.table("pagila.public.film_actor")
    )


@step("catalog.metadata_batch")
def _(c: Context) -> Any:
    from auto_ontology.dal import datasources

    return c.call(
        datasources.apply_metadata_batch,
        "pagila",
        [
            {"table_name": "film", "description": None},
            {"table_name": "actor", "description": "People credited in films."},
        ],
        [
            {
                "table_name": "actor",
                "column_name": "last_name",
                "description": None,
                "sample_values": '["CHASE"]',
            },
            {
                "table_name": "actor",
                "column_name": "first_name",
                "description": "Given name.",
                "sample_values": None,
            },
        ],
    )


@step("pii.mark_processed")
def _(c: Context) -> Any:
    from auto_ontology.dal import pii

    return c.call(
        pii.mark_columns_pii_processed,
        [
            c.column("pagila.public.customer.email"),
            c.column("pagila.public.customer.first_name"),
        ],
    )


@step("pii.mark_processed.partly_again")
def _(c: Context) -> Any:
    from auto_ontology.dal import pii

    return c.call(
        pii.mark_columns_pii_processed,
        [
            c.column("pagila.public.customer.email"),
            c.column("pagila.public.customer.last_name"),
        ],
    )


# ---------------------------------------------------------------------------
# SQL attributes, and the statements they share with query history
# ---------------------------------------------------------------------------

RENTAL_COUNT_SQL = "SELECT count(rental_id) FROM rental"
RENTALS_PER_STORE_SQL = (
    "SELECT i.store_id, count(r.rental_id) FROM rental r "
    "JOIN inventory i ON i.inventory_id = r.inventory_id GROUP BY i.store_id"
)


def _create_sql_attribute(
    c: Context, name: str, expression: str, term_id: str, **more: Any
) -> Any:
    from auto_ontology.server.sql_attributes import service

    row = c.call(
        service.create_sql_attribute,
        name=name,
        description=more.pop("description", f"About {name}."),
        expression=expression,
        term_id=term_id,
        **more,
    )
    # The parser's id for the statement, which is the stored one only when
    # this call created the row and not when the text was already there.
    return {**row, "sql_id": MaybeUnstored(row["sql_id"])}


def _update_sql_attribute(c: Context, attr_id: str, **patch: Any) -> Any:
    from auto_ontology.server.sql_attributes import service

    return c.call(service.update_sql_attribute, attr_id=attr_id, touch=True, **patch)


def _ingest_history(c: Context, rows: list[dict[str, Any]]) -> Any:
    """Query history, through the catalog's own ingestion of a query log."""
    import pandas as pd

    from auto_ontology.catalog import sql_parse
    from auto_ontology.server import sql_utils

    return c.call(
        sql_parse.populate_queries,
        c.call(sql_utils.get_schemas, "pagila"),
        pd.DataFrame(rows),
        1,
        ["postgres"],
    )


@step("sql_attribute.create")
def _(c: Context) -> Any:
    return _create_sql_attribute(
        c,
        "actor count",
        "SELECT count(actor_id) FROM actor",
        c.term("Actor"),
        description="How many actors there are.",
        created_by="alice",
        owner_id="alice",
    )


@step("sql_attribute.create.name_taken", fails=True)
def _(c: Context) -> Any:
    return _create_sql_attribute(
        c, "actor count", "SELECT max(actor_id) FROM actor", c.term("Actor")
    )


@step("sql_attribute.create.same_sql_on_the_term", fails=True)
def _(c: Context) -> Any:
    return _create_sql_attribute(
        c, "actor total", "select  COUNT(actor_id)\nfrom actor", c.term("Actor")
    )


@step("sql_attribute.create.missing_term", fails=True)
def _(c: Context) -> Any:
    return _create_sql_attribute(
        c, "orphan count", "SELECT count(actor_id) FROM actor", MISSING_ID
    )


@step("sql_attribute.create.unknown_table", fails=True)
def _(c: Context) -> Any:
    return _create_sql_attribute(
        c, "ghost count", "SELECT count(ghost_id) FROM ghost", c.term("Actor")
    )


@step("sql_attribute.edit.description")
def _(c: Context) -> Any:
    return _update_sql_attribute(
        c,
        c.sql_attribute("actor count"),
        description="The number of credited actors.",
        modified_by="bob",
    )


@step("sql_attribute.edit.certify_and_reassign")
def _(c: Context) -> Any:
    return _update_sql_attribute(
        c,
        c.sql_attribute("actor count"),
        certified=True,
        owner_id="bob",
        set_owner=True,
        modified_by="alice",
    )


@step("sql_attribute.suggestion.cache_again")
def _(c: Context) -> Any:
    from auto_ontology.dal import sql_attributes

    return c.call(
        sql_attributes.set_sql_attribute_description_suggestion,
        c.sql_attribute("actor count"),
        "Counts the rows of actor.",
    )


@step("sql_attribute.edit.rename")
def _(c: Context) -> Any:
    return _update_sql_attribute(
        c, c.sql_attribute("actor count"), name="number of actors", modified_by="bob"
    )


@step("sql_attribute.edit.nothing_changes")
def _(c: Context) -> Any:
    return _update_sql_attribute(
        c, c.sql_attribute("number of actors"), name="number of actors"
    )


@step("sql_attribute.edit.name_taken", fails=True)
def _(c: Context) -> Any:
    return _update_sql_attribute(
        c, c.sql_attribute("number of actors"), name="film count"
    )


@step("sql_attribute.replace.expression")
def _(c: Context) -> Any:
    return _update_sql_attribute(
        c,
        c.sql_attribute("number of actors"),
        name="number of actors",
        description="Distinct credited actors.",
        expression="SELECT count(DISTINCT actor_id) FROM film_actor",
        term_id=c.term("Actor"),
        modified_by="alice",
    )


@step("sql_attribute.replace.name_taken", fails=True)
def _(c: Context) -> Any:
    return _update_sql_attribute(
        c,
        c.sql_attribute("number of actors"),
        name="film count",
        expression="SELECT count(actor_id) FROM actor",
        term_id=c.term("Actor"),
    )


@step("sql_attribute.replace.missing")
def _(c: Context) -> Any:
    return _update_sql_attribute(
        c,
        MISSING_ID,
        name="nobody",
        expression="SELECT count(actor_id) FROM actor",
        term_id=c.term("Actor"),
    )


@step("history.ingest")
def _(c: Context) -> Any:
    return _ingest_history(
        c,
        [
            {"query_text": RENTAL_COUNT_SQL, "end_time": HISTORY_FIRST_RUN, "count": 3},
            {
                "query_text": RENTALS_PER_STORE_SQL,
                "end_time": HISTORY_FIRST_RUN,
                "count": 1,
            },
        ],
    )


@step("history.ingest.statement_seen_again")
def _(c: Context) -> Any:
    return _ingest_history(
        c,
        [{"query_text": RENTAL_COUNT_SQL, "end_time": HISTORY_SECOND_RUN, "count": 2}],
    )


@step("sql_attribute.create.on_a_statement_history_holds")
def _(c: Context) -> Any:
    return _create_sql_attribute(
        c, "rental count", RENTAL_COUNT_SQL, c.term("Rental"), source="sql"
    )


@step("sql_attribute.delete.statement_stays")
def _(c: Context) -> Any:
    from auto_ontology.server.sql_attributes import service

    return c.call(service.delete_sql_attribute, c.sql_attribute("rental count"))


@step("sql_attribute.delete.missing")
def _(c: Context) -> Any:
    from auto_ontology.server.sql_attributes import service

    return c.call(service.delete_sql_attribute, MISSING_ID)


# ---------------------------------------------------------------------------
# Custom analyses
# ---------------------------------------------------------------------------


def _analyses() -> Any:
    from auto_ontology.server.custom_analyses import service

    return service


@step("analysis.create")
def _(c: Context) -> Any:
    return c.call(
        _analyses().create_custom_analysis,
        "Actors per film",
        "How many actors each film credits.",
        "SELECT film_id, count(actor_id) FROM film_actor GROUP BY film_id",
    )


@step("analysis.create.name_taken", fails=True)
def _(c: Context) -> Any:
    return c.call(
        _analyses().create_custom_analysis,
        "Actors per film",
        "Again.",
        "SELECT film_id, max(actor_id) FROM film_actor GROUP BY film_id",
    )


@step("analysis.create.sql_taken", fails=True)
def _(c: Context) -> Any:
    return c.call(
        _analyses().create_custom_analysis,
        "Cast size",
        "The same statement under another name.",
        "SELECT film_id, count(actor_id) FROM film_actor GROUP BY film_id",
    )


@step("analysis.create.unknown_table", fails=True)
def _(c: Context) -> Any:
    return c.call(
        _analyses().create_custom_analysis,
        "Ghosts",
        "Reads nothing the catalog has.",
        "SELECT ghost_id FROM ghost",
    )


@step("analysis.create.on_a_statement_history_holds")
def _(c: Context) -> Any:
    return c.call(
        _analyses().create_custom_analysis,
        "Rentals per store",
        "Rental counts by store.",
        RENTALS_PER_STORE_SQL,
    )


@step("sql_attribute.create.on_the_analysis_statement")
def _(c: Context) -> Any:
    return _create_sql_attribute(
        c, "rentals by store", RENTALS_PER_STORE_SQL, c.term("Rental")
    )


@step("analysis.replace")
def _(c: Context) -> Any:
    return c.call(
        _analyses().update_custom_analysis,
        c.analysis("Actors per film"),
        "Cast size per film",
        "The number of actors credited on each film.",
        "SELECT film_id, count(DISTINCT actor_id) FROM film_actor GROUP BY film_id",
    )


@step("analysis.replace.name_taken", fails=True)
def _(c: Context) -> Any:
    return c.call(
        _analyses().update_custom_analysis,
        c.analysis("Cast size per film"),
        "Rentals per store",
        "Clashes.",
        "SELECT film_id, min(actor_id) FROM film_actor GROUP BY film_id",
    )


@step("analysis.replace.missing")
def _(c: Context) -> Any:
    return c.call(
        _analyses().update_custom_analysis,
        MISSING_ID,
        "Nobody",
        "Nothing.",
        "SELECT film_id FROM film_actor",
    )


@step("analysis.delete.takes_the_shared_statement")
def _(c: Context) -> Any:
    return c.call(_analyses().delete_custom_analysis, c.analysis("Rentals per store"))


@step("analysis.delete.missing")
def _(c: Context) -> Any:
    return c.call(_analyses().delete_custom_analysis, MISSING_ID)


# ---------------------------------------------------------------------------
# PQL analyses
# ---------------------------------------------------------------------------

LATE_RETURNS_PQL = "PREDICT COUNT(rental.*, 7, days) > 0 FOR EACH customer.customer_id"


def _pql() -> Any:
    from auto_ontology.server.pql_analyses import service

    return service


@step("pql.create")
def _(c: Context) -> Any:
    return c.call(
        _pql().create_pql_analysis,
        "Late returns",
        "Which customers will rent next week.",
        LATE_RETURNS_PQL,
    )


@step("pql.create.name_taken", fails=True)
def _(c: Context) -> Any:
    return c.call(
        _pql().create_pql_analysis,
        "Late returns",
        "Again.",
        "PREDICT SUM(payment.amount, 30, days) FOR EACH customer.customer_id",
    )


@step("pql.create.pql_taken", fails=True)
def _(c: Context) -> Any:
    return c.call(
        _pql().create_pql_analysis, "Next week", "Same query.", LATE_RETURNS_PQL
    )


@step("pql.replace")
def _(c: Context) -> Any:
    return c.call(
        _pql().update_pql_analysis,
        c.pql("Late returns"),
        "Rentals next week",
        "Whether a customer rents in the next seven days.",
        "PREDICT COUNT(rental.*, 7, days) >= 1 FOR EACH customer.customer_id",
    )


@step("pql.replace.missing")
def _(c: Context) -> Any:
    return c.call(
        _pql().update_pql_analysis, MISSING_ID, "Nobody", "Nothing.", "PREDICT 1"
    )


@step("pql.delete")
def _(c: Context) -> Any:
    return c.call(_pql().delete_pql_analysis, c.pql("Customer churn"))


@step("pql.delete.missing")
def _(c: Context) -> Any:
    return c.call(_pql().delete_pql_analysis, MISSING_ID)


# ---------------------------------------------------------------------------
# Tags
# ---------------------------------------------------------------------------


def _attach(c: Context, tag: str, kind: str, item_id: str, by: str | None) -> Any:
    from auto_ontology.dal import tags

    return c.call(
        tags.attach_tag, tag_id=c.tag(tag), kind=kind, item_id=item_id, tagged_by=by
    )


@step("tag.create")
def _(c: Context) -> Any:
    from auto_ontology.dal import tags

    return c.call(tags.create_tag, name="Finance", created_by="alice")


@step("tag.create.without_an_author")
def _(c: Context) -> Any:
    from auto_ontology.dal import tags

    return c.call(tags.create_tag, name="Sensitive")


@step("tag.create.name_taken", fails=True)
def _(c: Context) -> Any:
    from auto_ontology.dal import tags

    return c.call(tags.create_tag, name="finance", created_by="bob")


@step("tag.rename")
def _(c: Context) -> Any:
    from auto_ontology.dal import tags

    return c.call(
        tags.update_tag, tag_id=c.tag("Sensitive"), name="Restricted", modified_by="bob"
    )


@step("tag.rename.case_only")
def _(c: Context) -> Any:
    from auto_ontology.dal import tags

    return c.call(tags.update_tag, tag_id=c.tag("Restricted"), name="RESTRICTED")


@step("tag.rename.name_taken", fails=True)
def _(c: Context) -> Any:
    from auto_ontology.dal import tags

    return c.call(
        tags.update_tag, tag_id=c.tag("Restricted"), name="Finance", modified_by="bob"
    )


@step("tag.rename.missing")
def _(c: Context) -> Any:
    from auto_ontology.dal import tags

    return c.call(tags.update_tag, tag_id=MISSING_ID, name="Nobody")


@step("tag.get_or_create.existing")
def _(c: Context) -> Any:
    from auto_ontology.dal import tags

    return c.call(tags.get_or_create_tag, name=" finance ", created_by="bob")


@step("tag.get_or_create.system_tag")
def _(c: Context) -> Any:
    # How PII detection gets its tag: by name, with no author.
    from auto_ontology.dal import tags

    return c.call(tags.get_or_create_tag, name="PII")


@step("tag.attach.term")
def _(c: Context) -> Any:
    return _attach(c, "Finance", "term", c.term("Customer"), "alice")


@step("tag.attach.table")
def _(c: Context) -> Any:
    return _attach(c, "Finance", "table", c.table("pagila.public.payment"), "alice")


@step("tag.attach.column")
def _(c: Context) -> Any:
    return _attach(
        c, "Restricted", "column", c.column("pagila.public.staff.password"), "bob"
    )


@step("tag.attach.column_attribute")
def _(c: Context) -> Any:
    return _attach(
        c, "Restricted", "column_attribute", c.attribute("Actor", "actor id"), None
    )


@step("tag.attach.sql_attribute")
def _(c: Context) -> Any:
    return _attach(
        c, "Finance", "sql_attribute", c.sql_attribute("total revenue"), "alice"
    )


@step("tag.attach.again_by_someone_else")
def _(c: Context) -> Any:
    return _attach(c, "Finance", "term", c.term("Customer"), "bob")


@step("tag.attach.second_tag")
def _(c: Context) -> Any:
    return _attach(c, "Restricted", "term", c.term("Customer"), "bob")


@step("tag.attach.missing_object")
def _(c: Context) -> Any:
    return _attach(c, "Finance", "table", MISSING_ID, "alice")


@step("tag.attach.missing_tag")
def _(c: Context) -> Any:
    from auto_ontology.dal import tags

    return c.call(
        tags.attach_tag, tag_id=MISSING_ID, kind="term", item_id=c.term("Customer")
    )


@step("tag.attach.unknown_kind", fails=True)
def _(c: Context) -> Any:
    return _attach(c, "Finance", "database", c.database("pagila"), "alice")


@step("tag.detach")
def _(c: Context) -> Any:
    from auto_ontology.dal import tags

    return c.call(
        tags.detach_tag,
        tag_id=c.tag("Restricted"),
        kind="term",
        item_id=c.term("Customer"),
    )


@step("tag.detach.not_attached")
def _(c: Context) -> Any:
    from auto_ontology.dal import tags

    return c.call(
        tags.detach_tag,
        tag_id=c.tag("Restricted"),
        kind="term",
        item_id=c.term("Customer"),
    )


# -- PII: the one tag whose labels travel from a column to its attributes ----


@step("pii.setup.term")
def _(c: Context) -> Any:
    from auto_ontology.dal import terms

    return c.call(
        terms.upsert_table_term,
        "Staff",
        "Someone who works in a store.",
        c.table("pagila.public.staff"),
        ["employee"],
    )


@step("pii.setup.attribute")
def _(c: Context) -> Any:
    return _merge_attribute(
        c,
        "Staff",
        "pagila.public.staff",
        "email",
        "staff email",
        "text",
        "Work address.",
    )


@step("pii.setup.sql_attribute")
def _(c: Context) -> Any:
    return _create_sql_attribute(
        c, "staff with email", "SELECT count(email) FROM staff", c.term("Staff")
    )


@step("pii.tag_column")
def _(c: Context) -> Any:
    return _attach(c, "PII", "column", c.column("pagila.public.staff.email"), None)


@step("pii.propagate")
def _(c: Context) -> Any:
    from auto_ontology.dal import pii

    return c.call(pii.tag_attributes_of_tagged_columns, c.tag("PII"))


@step("pii.propagate.again")
def _(c: Context) -> Any:
    from auto_ontology.dal import pii

    return c.call(pii.tag_attributes_of_tagged_columns, c.tag("PII"))


@step("pii.sql_attribute_stops_reading_the_column")
def _(c: Context) -> Any:
    return _update_sql_attribute(
        c,
        c.sql_attribute("staff with email"),
        name="staff with email",
        expression="SELECT count(staff_id) FROM staff",
        term_id=c.term("Staff"),
        modified_by="alice",
    )


@step("pii.untag_column")
def _(c: Context) -> Any:
    # ``DELETE /tags/{id}/targets/column/{id}`` for the system tag: the route
    # detaches and realigns the attributes in one transaction.
    from auto_ontology.dal import pii, tags

    column_id = c.column("pagila.public.staff.email")
    tag_id = c.tag("PII")
    with transaction()():
        chips = c.call(tags.detach_tag, tag_id=tag_id, kind="column", item_id=column_id)
        c.call(pii.untag_attributes_of_column, column_id, tag_id)
    return chips


@step("pii.tag_column.again")
def _(c: Context) -> Any:
    return _attach(c, "PII", "column", c.column("pagila.public.staff.email"), "alice")


@step("pii.propagate.after_retagging")
def _(c: Context) -> Any:
    from auto_ontology.dal import pii

    return c.call(pii.tag_attributes_of_tagged_columns, c.tag("PII"))


@step("pii.columns_leaving_the_catalog")
def _(c: Context) -> Any:
    # What an ingest calls before it drops columns the source no longer has.
    from auto_ontology.dal import pii

    return c.call(
        pii.untag_attributes_of_columns_being_deleted,
        [c.column("pagila.public.staff.email")],
    )


@step("tag.delete")
def _(c: Context) -> Any:
    from auto_ontology.dal import tags

    return c.call(tags.delete_tag, c.tag("Restricted"))


@step("tag.delete.missing")
def _(c: Context) -> Any:
    from auto_ontology.dal import tags

    return c.call(tags.delete_tag, MISSING_ID)


# ---------------------------------------------------------------------------
# Rules
# ---------------------------------------------------------------------------


def _create_rule(
    c: Context, name: str, search_term: str, tag_ids: list[str], by: str
) -> Any:
    """``POST /rules``, as its route composes it: search, then one transaction."""
    from auto_ontology.dal import rules
    from auto_ontology.server.rules import service

    filters = {"description": False, "synonyms": True}
    targets = c.call(
        service.find_targets,
        search_term=search_term,
        text_match_option="contains",
        filters=filters,
    )
    with transaction()():
        rule_id = c.call(
            rules.create_rule,
            name=name,
            search_term=search_term,
            text_match_option="contains",
            filters=filters,
            tags=tag_ids,
            created_by=by,
        )
        labelled = c.call(
            service.label_targets, rule_id=rule_id, tag_ids=tag_ids, targets=targets
        )
    return {"id": rule_id, "matched": len(targets), "labelled": labelled}


def _replay_rules(c: Context) -> Any:
    from auto_ontology.server.rules import service

    return c.call(service.reapply_rules)


@step("rule.setup.label_by_hand")
def _(c: Context) -> Any:
    return _attach(c, "Finance", "table", c.table("pagila.public.customer"), "alice")


@step("rule.create")
def _(c: Context) -> Any:
    return _create_rule(c, "Customer data", "customer", [c.tag("Finance")], "alice")


@step("rule.create.name_taken", fails=True)
def _(c: Context) -> Any:
    return _create_rule(c, "customer DATA", "payment", [c.tag("Finance")], "bob")


@step("rule.create.without_tags", fails=True)
def _(c: Context) -> Any:
    return _create_rule(c, "Tagless", "payment", [], "bob")


@step("rule.create.missing_tag", fails=True)
def _(c: Context) -> Any:
    return _create_rule(c, "Dangling", "payment", [MISSING_ID], "bob")


@step("rule.rename")
def _(c: Context) -> Any:
    from auto_ontology.dal import rules

    return c.call(
        rules.update_rule,
        rule_id=c.rule("Customer data"),
        name="Customer objects",
        modified_by="bob",
    )


@step("rule.rename.missing")
def _(c: Context) -> Any:
    from auto_ontology.dal import rules

    return c.call(rules.update_rule, rule_id=MISSING_ID, name="Nobody")


@step("rule.replay.nothing_changed")
def _(c: Context) -> Any:
    return _replay_rules(c)


@step("rule.setup.rename_a_rule_label_away")
def _(c: Context) -> Any:
    return _edit_attribute(
        c, "Customer", "customer email", name="contact address", modified_by="bob"
    )


@step("rule.setup.rename_a_hand_label_away")
def _(c: Context) -> Any:
    return _edit_term(c, c.term("Customer"), by="alice", name="Client")


@step("rule.setup.add_a_match")
def _(c: Context) -> Any:
    from auto_ontology.dal import terms

    return c.call(
        terms.upsert_table_term,
        "Customer list",
        "Customers with their addresses.",
        c.table("pagila.public.customer_list"),
    )


@step("rule.replay.after_changes")
def _(c: Context) -> Any:
    return _replay_rules(c)


@step("rule.create.overlapping")
def _(c: Context) -> Any:
    return _create_rule(c, "Customer keys", "customer_id", [c.tag("Finance")], "bob")


@step("rule.rename.name_taken", fails=True)
def _(c: Context) -> Any:
    from auto_ontology.dal import rules

    return c.call(
        rules.update_rule, rule_id=c.rule("Customer keys"), name="customer objects"
    )


@step("rule.delete")
def _(c: Context) -> Any:
    from auto_ontology.dal import rules

    return c.call(rules.delete_rule, c.rule("Customer objects"))


@step("rule.replay.other_rule_takes_over")
def _(c: Context) -> Any:
    return _replay_rules(c)


@step("rule.delete.keeping_its_labels")
def _(c: Context) -> Any:
    from auto_ontology.dal import rules

    return c.call(rules.delete_rule, c.rule("Customer keys"), keep_tags=True)


@step("rule.setup.tag_only_a_rule_uses")
def _(c: Context) -> Any:
    from auto_ontology.dal import tags

    return c.call(tags.create_tag, name="Scratch", created_by="bob")


@step("rule.create.with_its_own_tag")
def _(c: Context) -> Any:
    return _create_rule(c, "Categories", "category", [c.tag("Scratch")], "bob")


@step("rule.delete.takes_its_emptied_tag")
def _(c: Context) -> Any:
    from auto_ontology.dal import rules

    return c.call(rules.delete_rule, c.rule("Categories"))


@step("rule.delete.missing")
def _(c: Context) -> Any:
    from auto_ontology.dal import rules

    return c.call(rules.delete_rule, MISSING_ID)


# ---------------------------------------------------------------------------
# Acronyms
# ---------------------------------------------------------------------------


@step("acronym.create")
def _(c: Context) -> Any:
    from auto_ontology.dal import settings

    return c.call(settings.create_acronym, "LTV", "Lifetime value.")


@step("acronym.create.second")
def _(c: Context) -> Any:
    from auto_ontology.dal import settings

    return c.call(settings.create_acronym, "ARPU")


@step("acronym.create.name_taken", fails=True)
def _(c: Context) -> Any:
    from auto_ontology.dal import settings

    return c.call(settings.create_acronym, "LTV", "Again.")


@step("acronym.edit.description")
def _(c: Context) -> Any:
    from auto_ontology.dal import settings

    return c.call(
        settings.update_acronym,
        c.acronym("ARPU"),
        description="Average revenue per user.",
    )


@step("acronym.rename")
def _(c: Context) -> Any:
    from auto_ontology.dal import settings

    return c.call(settings.update_acronym, c.acronym("LTV"), name="CLV")


@step("acronym.rename.name_taken", fails=True)
def _(c: Context) -> Any:
    from auto_ontology.dal import settings

    return c.call(settings.update_acronym, c.acronym("CLV"), name="ARPU")


@step("acronym.edit.missing")
def _(c: Context) -> Any:
    from auto_ontology.dal import settings

    return c.call(settings.update_acronym, MISSING_ID, description="Nobody.")


@step("acronym.delete")
def _(c: Context) -> Any:
    from auto_ontology.dal import settings

    return c.call(settings.delete_acronym, c.acronym("CLV"))


@step("acronym.delete.missing")
def _(c: Context) -> Any:
    from auto_ontology.dal import settings

    return c.call(settings.delete_acronym, MISSING_ID)


# ---------------------------------------------------------------------------
# Zones and user groups
# ---------------------------------------------------------------------------
#
# Neither is exposed on Hopsworks, where project roles decide access, so no
# route calls these. They are stored objects all the same, the fixture seeds
# zones, and a catalog deletion cascades into them.


@step("zone.create")
def _(c: Context) -> Any:
    from auto_ontology.dal import zones

    return c.call(
        zones.create_zone,
        name="Staff area",
        description="What only staff may read.",
        color="#111111",
        item_ids=[c.table("pagila.public.staff"), c.schema("pagila.analytics")],
    )


@step("zone.create.name_taken_in_the_database", fails=True)
def _(c: Context) -> Any:
    from auto_ontology.dal import zones

    return c.call(
        zones.create_zone,
        name=" staff AREA ",
        description=None,
        color="#111111",
        item_ids=[c.table("pagila.public.store")],
    )


@step("zone.create.same_name_in_another_database")
def _(c: Context) -> Any:
    from auto_ontology.dal import zones

    return c.call(
        zones.create_zone,
        name="Staff area",
        description=None,
        color="#444444",
        item_ids=[c.table("chinook.main.Employee")],
    )


@step("zone.edit")
def _(c: Context) -> Any:
    from auto_ontology.dal import zones

    return c.call(
        zones.update_zone,
        zone_id=c.zone("Staff area", "staff"),
        updates={"description": "Staff records.", "color": "#222222"},
        item_ids=None,
    )


@step("zone.edit.replace_items")
def _(c: Context) -> Any:
    from auto_ontology.dal import zones

    return c.call(
        zones.update_zone,
        zone_id=c.zone("Staff area", "staff"),
        updates={},
        item_ids=[c.table("pagila.public.staff"), c.database("pagila")],
    )


@step("zone.edit.name_taken", fails=True)
def _(c: Context) -> Any:
    from auto_ontology.dal import zones

    return c.call(
        zones.update_zone,
        zone_id=c.zone("Staff area", "staff"),
        updates={"name": "film domain"},
        item_ids=None,
    )


@step("zone.edit.missing")
def _(c: Context) -> Any:
    from auto_ontology.dal import zones

    return c.call(
        zones.update_zone, zone_id=MISSING_ID, updates={"name": "Nobody"}, item_ids=None
    )


@step("zone.disable")
def _(c: Context) -> Any:
    from auto_ontology.dal import zones

    return c.call(zones.set_zone_enabled, c.zone("Staff area", "Employee"), False)


@step("zone.disable.missing")
def _(c: Context) -> Any:
    from auto_ontology.dal import zones

    return c.call(zones.set_zone_enabled, MISSING_ID, False)


@step("zone.delete")
def _(c: Context) -> Any:
    from auto_ontology.dal import zones

    return c.call(zones.delete_zone, c.zone("Staff area", "Employee"))


@step("zone.delete.missing")
def _(c: Context) -> Any:
    from auto_ontology.dal import zones

    return c.call(zones.delete_zone, MISSING_ID)


@step("group.create")
def _(c: Context) -> Any:
    from auto_ontology.dal import groups

    return c.call(
        groups.create_group,
        name="Stewards",
        description="Who curates the glossary.",
        color="#333333",
        role="admin",
        user_ids=["bob", "alice"],
    )


@step("group.create.name_taken", fails=True)
def _(c: Context) -> Any:
    from auto_ontology.dal import groups

    return c.call(
        groups.create_group,
        name="stewards ",
        description=None,
        color="#333333",
        role="viewer",
        user_ids=[],
    )


@step("group.create.unknown_role", fails=True)
def _(c: Context) -> Any:
    from auto_ontology.dal import groups

    return c.call(
        groups.create_group,
        name="Owners",
        description=None,
        color="#333333",
        role="owner",
        user_ids=["alice"],
    )


@step("group.edit")
def _(c: Context) -> Any:
    from auto_ontology.dal import groups

    return c.call(
        groups.update_group,
        group_id=c.group("Stewards"),
        updates={"description": "Glossary curators.", "role": "viewer"},
        user_ids=None,
    )


@step("group.edit.replace_members")
def _(c: Context) -> Any:
    from auto_ontology.dal import groups

    return c.call(
        groups.update_group,
        group_id=c.group("Stewards"),
        updates={},
        user_ids=["carol"],
    )


@step("group.edit.missing")
def _(c: Context) -> Any:
    from auto_ontology.dal import groups

    return c.call(
        groups.update_group,
        group_id=MISSING_ID,
        updates={"name": "Nobody"},
        user_ids=None,
    )


@step("group.owns_a_term")
def _(c: Context) -> Any:
    return _edit_term(c, c.term("Actor"), by="alice", owner_id=c.group("Stewards"))


@step("group.delete.leaves_what_it_owned")
def _(c: Context) -> Any:
    from auto_ontology.dal import groups

    return c.call(groups.delete_group, c.group("Stewards"))


@step("group.delete.missing")
def _(c: Context) -> Any:
    from auto_ontology.dal import groups

    return c.call(groups.delete_group, MISSING_ID)


# ---------------------------------------------------------------------------
# Sources
# ---------------------------------------------------------------------------
#
# A source is the ``connection`` on a catalog database. The routes also start
# an ingest or a reset job on Hopsworks, which is not driven here, and the
# connector that names the database is a stub (:data:`SOURCE_DATABASES`).


def _sources() -> Any:
    from auto_ontology.connectors import sources

    return sources


@step("source.add")
def _(c: Context) -> Any:
    return c.call(_sources().add_source, "pagila_source", ["public"], "^film")


@step("source.add.again_changes_its_filters")
def _(c: Context) -> Any:
    return c.call(_sources().add_source, "pagila_source")


@step("source.add.database_not_ingested_yet")
def _(c: Context) -> Any:
    return c.call(_sources().add_source, "crm_source", ["sales", " "], None)


@step("source.add.database_already_read", fails=True)
def _(c: Context) -> Any:
    return c.call(_sources().add_source, "pagila_copy")


@step("source.add.bad_pattern", fails=True)
def _(c: Context) -> Any:
    return c.call(_sources().add_source, "crm_source", None, "(")


@step("source.remove")
def _(c: Context) -> Any:
    return c.call(_sources().remove_source, "pagila_source")


@step("source.remove.again")
def _(c: Context) -> Any:
    return c.call(_sources().remove_source, "pagila_source")


@step("source.remove.database_without_a_catalog")
def _(c: Context) -> Any:
    return c.call(_sources().remove_source, "crm_source")


# ---------------------------------------------------------------------------
# Transactions
# ---------------------------------------------------------------------------


@step("transaction.failure_mid_block", fails=True)
def _(c: Context) -> Any:
    from auto_ontology.dal import settings, tags, terms

    with c.call(transaction()):
        c.call(tags.create_tag, name="Half written", created_by="alice")
        c.call(settings.create_acronym, "HALF", "Never committed.")
        c.call(terms.update_term, c.term("Actor"), description="Never committed.")
        raise ScenarioAbort("stopped between two writes")


@step("transaction.nested_block_joins_the_outer")
def _(c: Context) -> Any:
    from auto_ontology.dal import settings, tags

    with c.call(transaction()):
        tag = c.call(tags.create_tag, name="Outer", created_by="alice")
        with c.call(transaction()):
            acronym = c.call(settings.create_acronym, "INNER", "From the inner block.")
    return {"tag": tag, "acronym": acronym}


@step("transaction.failure_after_nested_block", fails=True)
def _(c: Context) -> Any:
    from auto_ontology.dal import settings, tags

    with c.call(transaction()):
        c.call(tags.create_tag, name="Outer again", created_by="alice")
        with c.call(transaction()):
            c.call(settings.create_acronym, "INNER2", "Leaves its block cleanly.")
        raise ScenarioAbort("stopped after the inner block ended")


@step("transaction.caught_failure_then_commit")
def _(c: Context) -> Any:
    from auto_ontology.dal import settings, tags

    refused = False
    with c.call(transaction()):
        before = c.call(tags.create_tag, name="Before the failure", created_by="alice")
        try:
            c.call(settings.create_acronym, "ARPU", "Taken.")
        except integrity_error():
            refused = True
        after = c.call(settings.create_acronym, "AFTER", "After the failure.")
    # Both writes returned a row. Which of them the commit kept is the store's
    # answer, read from the state, so neither id is assumed to exist.
    return {
        "refused": refused,
        "written_before": MaybeUnstored(before["id"]),
        "written_after": MaybeUnstored(after["id"]),
    }


# ---------------------------------------------------------------------------
# Model import
# ---------------------------------------------------------------------------
#
# The documents are built from the store's own export of ``pagila``, so they
# name existing objects by their live ids, and are then edited. The route also
# embeds what an import creates; ``embed=False`` is the service's own switch
# for leaving that out.


def _export(c: Context, database: str) -> Any:
    """The native document for one database, as the export route assembles it."""
    from auto_ontology.dal import model_interchange

    database_ids = [c.database(database)]
    c.call(model_interchange.validate_database_ids, database_ids)
    return c.call(
        model_interchange.assemble_export_document,
        c.call(model_interchange.fetch_export_rows, database_ids),
        dialect_by_db_name={},
        sql_column_resolver=c.call(model_interchange.make_cached_sql_column_resolver),
    )


def _import(c: Context, document: Any, *, replace: bool) -> Any:
    import yaml

    from auto_ontology.server.model_interchange import service

    text = yaml.safe_dump(document.model_dump(mode="python"), sort_keys=False)
    return c.call(service.import_model, text, replace=replace, embed=False)


def _document_with_additions(c: Context) -> Any:
    """The export of ``pagila`` plus one of everything a document can carry."""
    from auto_ontology.server.model_interchange import schemas as m

    document = _export(c, "pagila")
    customer = c.table("pagila.public.customer")
    schema = next(
        schema
        for database in document.data_layer.databases
        for schema in database.schemas
        if schema.name == "public"
    )
    schema.tables.append(
        m.ModelTable(
            id="doc-table-loyalty",
            name="loyalty_tier",
            description="Which tier a customer is in.",
            pk=["customer_id"],
            type="base table",
            columns=[
                m.ModelColumn(
                    id="doc-column-loyalty-customer",
                    name="customer_id",
                    type="integer",
                    is_nullable=False,
                    is_unique=True,
                ),
                m.ModelColumn(
                    id="doc-column-loyalty-tier",
                    name="tier",
                    description="gold, silver or bronze.",
                    type="text",
                    sample_values=["gold", "silver"],
                ),
            ],
        )
    )
    document.data_layer.foreign_keys.append(
        m.ModelForeignKey(
            source_column_id="doc-column-loyalty-customer",
            target_column_id=c.column("pagila.public.customer.customer_id"),
        )
    )
    document.data_layer.joins.append(
        m.ModelJoin(
            source_table_id="doc-table-loyalty",
            target_table_id=customer,
            join_columns=[{"source": "customer_id", "target": "customer_id"}],
        )
    )
    for term in document.semantic_layer.terms:
        if term.name == "Client":
            # An object the store already has is found, not rewritten.
            term.description = "Changed in the document only."
    document.semantic_layer.terms.append(
        m.ModelTerm(
            id="doc-term-loyalty",
            name="Loyalty",
            description="How loyal a customer is.",
            represents=["doc-table-loyalty", "doc-table-elsewhere"],
            columns_attributes=[
                m.ModelColumnAttribute(
                    id="doc-attribute-tier",
                    name="loyalty tier",
                    description="The tier itself.",
                    column_id="doc-column-loyalty-tier",
                )
            ],
        )
    )
    document.semantic_layer.semantic_fks.append(
        m.ModelSemanticFk(
            column_attribute_id="doc-attribute-tier",
            column_id=c.column("pagila.public.customer.active"),
            use_in_join_paths=False,
        )
    )
    document.semantic_layer.sql_attributes.manual.append(
        m.ModelSqlAttribute(
            id="doc-sql-attribute-stores",
            name="stores served",
            description="How many stores have customers.",
            sql="SELECT count(DISTINCT store_id) FROM staff",
            term_id="doc-term-loyalty",
        )
    )
    document.semantic_layer.custom_analyses.append(
        m.ModelCustomAnalysis(
            id="doc-analysis-staff",
            name="Staff per store",
            description="Head count by store.",
            sql="SELECT store_id, count(staff_id) FROM staff GROUP BY store_id",
            sql_column_is=[c.column("pagila.public.staff.store_id")],
        )
    )
    return document


@step("import.merge")
def _(c: Context) -> Any:
    return _import(c, _document_with_additions(c), replace=False)


@step("import.merge.same_document_again")
def _(c: Context) -> Any:
    # Exported afresh, so the objects the first import created are named by
    # their live ids now and still have to be found, not created.
    return _import(c, _export(c, "pagila"), replace=False)


@step("import.broken_reference", fails=True)
def _(c: Context) -> Any:
    from auto_ontology.server.model_interchange import schemas as m

    document = _export(c, "pagila")
    document.data_layer.foreign_keys.append(
        m.ModelForeignKey(
            source_column_id="doc-column-nowhere",
            target_column_id=c.column("pagila.public.customer.customer_id"),
        )
    )
    document.semantic_layer.terms.append(
        m.ModelTerm(id="doc-term-never", name="Never written", represents=[])
    )
    return _import(c, document, replace=False)


@step("import.replace")
def _(c: Context) -> Any:
    document = _export(c, "pagila")
    semantic = document.semantic_layer
    semantic.terms = [term for term in semantic.terms if term.name != "Rental"]
    semantic.sql_attributes.manual = [
        attribute
        for attribute in semantic.sql_attributes.manual
        if attribute.name != "total revenue"
    ]
    semantic.custom_analyses = [
        analysis
        for analysis in semantic.custom_analyses
        if analysis.name != "Revenue by staff"
    ]
    return _import(c, document, replace=True)


# ---------------------------------------------------------------------------
# Resets, and what a deletion takes with it
# ---------------------------------------------------------------------------


@step("reset.setup.label_what_will_go")
def _(c: Context) -> Any:
    return _attach(c, "Finance", "term", c.term("Track"), "alice")


@step("reset.semantic_layer.one_database")
def _(c: Context) -> Any:
    from auto_ontology.dal import reset

    return c.call(reset.delete_semantic_layer, "chinook")


@step("reset.everything.one_database")
def _(c: Context) -> Any:
    from auto_ontology.dal import reset

    return c.call(reset.delete_all_data, "pagila")


@step("reset.everything.database_without_a_catalog")
def _(c: Context) -> Any:
    from auto_ontology.dal import reset

    return c.call(reset.delete_all_data, "crm")


@step("reset.everything.unknown_database")
def _(c: Context) -> Any:
    from auto_ontology.dal import reset

    return c.call(reset.delete_all_data, "no_such_database")


@step("reset.data_layer.one_database")
def _(c: Context) -> Any:
    from auto_ontology.dal import reset

    return c.call(reset.delete_data_layer, "chinook")
