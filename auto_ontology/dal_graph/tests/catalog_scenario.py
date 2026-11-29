# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The catalog group's scenario: what the differential test runs on both stores.

Two real catalogs (pagila from Postgres, chinook from SQLite) go through the
catalog write path with a query history, are edited and profiled through
``datasources``, have terms, attributes, tags, zones and a table join hung on
them as the other groups would, are re-ingested with tables, columns, keys,
types and a whole schema added, changed and removed, lose a table and columns
by direct deletes, and are searched and read page by page.

After every step :func:`read_public` asks each public read of the group what
it answers, under the order that read promises.
"""

from __future__ import annotations

import copy
import os
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

import pandas as pd

from auto_ontology.catalog.normalize import normalize_columns, normalize_tables
from auto_ontology.dal_graph.tests.differential import (
    DATABASES,
    Implementation,
    Row,
    plain,
    records,
    statement_key,
)
from dev_tools.fixtures.write_golden.normalise import exact, ordered
from dev_tools.fixtures.write_golden.observer import Graph

PAGILA, CHINOOK = DATABASES
FIRST_RUN = datetime(2026, 3, 1, 9, 0, tzinfo=UTC)
SECOND_RUN = datetime(2026, 3, 2, 9, 0, tzinfo=UTC)
LITERAL_TIMESTAMPS = (FIRST_RUN, SECOND_RUN)

FILM_LANGUAGE = (
    "SELECT f.title, l.name AS port_language FROM film f "
    "JOIN language l ON f.language_id = l.language_id"
)
RENTALS = "SELECT count(rental_id) AS port_rentals FROM rental"
NAMES = (
    "SELECT first_name AS port_name FROM actor UNION SELECT first_name FROM customer"
)
EMAILS = "SELECT email AS port_email FROM customer"
TRACK_GENRE = "SELECT t.Name, g.Name AS port_genre FROM Track t JOIN Genre g ON t.GenreId = g.GenreId"
BRIDGE = "SELECT TrackId, GenreId AS port_bridge FROM TrackGenre"
STATEMENTS = {FILM_LANGUAGE, RENTALS, NAMES, EMAILS, TRACK_GENRE, BRIDGE}

DIALECTS = {PAGILA: "postgres", CHINOOK: "sqlite"}


class Abort(RuntimeError):
    """Raised by a step to fail a transaction block from the outside."""


# ---------------------------------------------------------------------------
# The fixture catalogs
# ---------------------------------------------------------------------------


def _history(*rows: tuple[str, datetime, int]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"query_text": text, "end_time": at, "count": count}
            for text, at, count in rows
        ]
    )


def extract() -> dict[str, dict[str, Any]]:
    """The two catalogs as the connectors extract them, renamed, with the
    scenario's query history in place of the source's."""
    from auto_ontology.catalog.extract import extract_tabular_db_data
    from auto_ontology.connectors.registry import create_connector

    found: dict[str, dict[str, Any]] = {}
    for connection_string in os.environ["CONNECTION_STRINGS"].split(","):
        connector = create_connector(connection_string)
        try:
            data = extract_tabular_db_data(connector)
        finally:
            connector.close()
        name = f"port_{data['database_name']}"
        data.pop("views", None)
        data["database_name"] = name
        found[name] = data
    found[PAGILA]["queries"] = _history(
        (FILM_LANGUAGE, FIRST_RUN, 1),
        (RENTALS, FIRST_RUN, 3),
        (NAMES, FIRST_RUN, 1),
        (EMAILS, FIRST_RUN, 1),
    )
    found[CHINOOK]["queries"] = _history((TRACK_GENRE, FIRST_RUN, 2))
    return found


def _edited(
    data: dict[str, Any],
    *,
    drop_tables: set[str] = frozenset(),
    drop_columns: set[tuple[str, str]] = frozenset(),
    tables: list[Row] = (),
    columns: list[Row] = (),
    fks: list[Row] = (),
    pks: list[Row] = (),
    changed_columns: dict[tuple[str, str], Row] | None = None,
    changed_tables: dict[str, Row] | None = None,
    drop_pks: set[str] = frozenset(),
) -> dict[str, Any]:
    """*data* as a source that changed: tables and columns are named by
    ``table`` or ``(table, column)`` within the ``public`` or ``main`` schema
    unless a row says otherwise. No query history."""
    out = copy.deepcopy({k: v for k, v in data.items() if k != "queries"})
    table_rows = [
        {**row, **(changed_tables or {}).get(row["table_name"], {})}
        for row in records(out["tables"])
        if row["table_name"] not in drop_tables
    ]
    column_rows = [
        {
            **row,
            **(changed_columns or {}).get((row["table_name"], row["column_name"]), {}),
        }
        for row in records(out["columns"])
        if row["table_name"] not in drop_tables
        and (row["table_name"], row["column_name"]) not in drop_columns
    ]
    out["tables"] = normalize_tables(pd.DataFrame([*table_rows, *tables]))
    out["columns"] = normalize_columns(pd.DataFrame([*column_rows, *columns]))
    out["fks"] = pd.DataFrame(
        [
            row
            for row in records(out["fks"])
            if row["table_name"] not in drop_tables
            and row["referenced_table"] not in drop_tables
            and (row["table_name"], row["column_name"]) not in drop_columns
        ]
        + list(fks)
    )
    out["pks"] = pd.DataFrame(
        [
            row
            for row in records(out["pks"])
            if row["table_name"] not in drop_tables | drop_pks
        ]
        + list(pks)
    )
    return out


def _table(schema: str, name: str, description: str | None = None) -> Row:
    return {
        "table_schema": schema,
        "table_name": name,
        "table_type": "base table",
        "created": None,
        "description": description,
    }


def _column(
    schema: str, table: str, name: str, data_type: str, position: int | None
) -> Row:
    return {
        "table_schema": schema,
        "table_name": table,
        "column_name": name,
        "data_type": data_type,
        "is_nullable": True,
        "ordinal_position": position,
        "description": None,
    }


def _fk(schema: str, table: str, column: str, target: str, target_column: str) -> Row:
    return {
        "table_schema": schema,
        "table_name": table,
        "column_name": column,
        "referenced_schema": schema,
        "referenced_table": target,
        "referenced_column": target_column,
    }


def _pk(schema: str, table: str, column: str, position: int) -> Row:
    return {
        "table_schema": schema,
        "table_name": table,
        "column_name": column,
        "ordinal_position": position,
    }


def chinook_changed(data: dict[str, Any], *, archive: bool) -> dict[str, Any]:
    """chinook after a release: one table gone, two junctions added (one with
    keys, one without), a column gone and one added, a type and a table type
    changed, a composite key, and with *archive* a second schema."""
    archive_tables = [_table("archive", "Artist"), _table("archive", "Album")]
    archive_columns = [
        _column("archive", "Artist", "ArtistId", "INTEGER", 1),
        _column("archive", "Artist", "Name", "NVARCHAR(120)", 2),
        _column("archive", "Album", "AlbumId", "INTEGER", 1),
        _column("archive", "Album", "Title", "NVARCHAR(160)", 2),
        _column("archive", "Album", "ArtistId", "INTEGER", 3),
    ]
    return _edited(
        data,
        drop_tables={"MediaType"},
        drop_columns={("Track", "Bytes"), ("Track", "MediaTypeId")},
        tables=[
            _table("main", "TrackGenre"),
            _table("main", "ArtistGenre"),
            *(archive_tables if archive else []),
        ],
        columns=[
            _column("main", "Album", "ReleaseYear", "INTEGER", 4),
            _column("main", "TrackGenre", "TrackId", "INTEGER", 1),
            _column("main", "TrackGenre", "GenreId", "INTEGER", 2),
            # No positions: their order is the id tie-break's.
            _column("main", "ArtistGenre", "ArtistId", "INTEGER", None),
            _column("main", "ArtistGenre", "GenreId", "INTEGER", None),
            *(archive_columns if archive else []),
        ],
        fks=[
            _fk("main", "TrackGenre", "TrackId", "Track", "TrackId"),
            _fk("main", "TrackGenre", "GenreId", "Genre", "GenreId"),
            *(
                [_fk("archive", "Album", "ArtistId", "Artist", "ArtistId")]
                if archive
                else []
            ),
        ],
        pks=[
            # Out of key order on purpose: the key is (AlbumId, Title).
            _pk("main", "Album", "Title", 2),
            _pk("main", "Album", "AlbumId", 1),
            _pk("main", "TrackGenre", "TrackId", 1),
            _pk("main", "TrackGenre", "GenreId", 2),
            *([_pk("archive", "Artist", "ArtistId", 1)] if archive else []),
        ],
        drop_pks={"Album"},
        # A changed column takes the source's description only where none
        # was written: Email has a curated one, Phone has none.
        changed_columns={
            ("Customer", "Email"): {
                "data_type": "NVARCHAR(120)",
                "description": "Email, from the source.",
            },
            ("Customer", "Phone"): {
                "data_type": "NVARCHAR(30)",
                "description": "Phone, from the source.",
            },
            # A column that moved is updated in place, and one whose position
            # the source no longer reports keeps the stored one.
            ("Customer", "Fax"): {"ordinal_position": 20},
            ("Employee", "Title"): {"ordinal_position": None},
        },
        changed_tables={
            "Invoice": {"table_type": "view"},
            "Artist": {"description": "Recording artists."},
        },
    )


def pagila_changed(data: dict[str, Any]) -> dict[str, Any]:
    """pagila after a release: a PII column and a table with keys into it
    gone, a column added, and a source description where one was curated."""
    return _edited(
        data,
        drop_tables={"staff", "staff_list"},
        drop_columns={("customer", "email")},
        columns=[_column("public", "film", "port_score", "numeric", 15)],
        changed_tables={"actor": {"description": "From the source."}},
    )


# ---------------------------------------------------------------------------
# Lookups, by name, through each implementation's own reads
# ---------------------------------------------------------------------------


class Names:
    """Ids of the objects the steps name, as the implementation under test
    stores them."""

    def __init__(self, impl: Implementation) -> None:
        self.impl = impl

    def _flat(self) -> list[Row]:
        return self.impl.datasources.fetch_schemas_by_ids()

    def table(self, path: str) -> str:
        database, schema, table = path.split(".")
        found = {
            row["table_id"]
            for row in self._flat()
            if (row["database_name"], row["table_schema"], row["table_name"])
            == (database, schema, table)
        }
        assert len(found) == 1, (path, found)
        return found.pop()

    def column(self, path: str) -> str:
        database, schema, table, column = path.split(".")
        found = [
            row["column_id"]
            for row in self._flat()
            if (
                row["database_name"],
                row["table_schema"],
                row["table_name"],
                row["column_name"],
            )
            == (database, schema, table, column)
        ]
        assert len(found) == 1, (path, found)
        return found[0]

    def database(self, name: str) -> str:
        found = [
            row["id"]
            for row in self.impl.datasources.fetch_databases()
            if row["name"] == name
        ]
        assert len(found) == 1, (name, found)
        return found[0]

    def schema(self, path: str) -> str:
        database, schema = path.split(".")
        listed = self.impl.datasources.fetch_schemas_for_database(
            self.database(database)
        )
        found = [row["id"] for row in listed["schemas"] if row["schema_name"] == schema]
        assert len(found) == 1, (path, found)
        return found[0]

    def sql(self, text: str) -> str:
        found = self.impl.queries.get_sql_by_full_query(text)
        assert found is not None, text
        return found


# ---------------------------------------------------------------------------
# The steps
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Step:
    name: str
    run: Callable[[Implementation, Names, dict[str, Any]], Any]
    #: A step that must raise on both.
    fails: bool = False


STEPS: list[Step] = []


def step(name: str, *, fails: bool = False) -> Callable[[Callable], Callable]:
    def register(run: Callable) -> Callable:
        assert all(known.name != name for known in STEPS), name
        STEPS.append(Step(name, run, fails))
        return run

    return register


def _ingest(impl: Implementation, data: dict[str, Any]) -> Any:
    copied = copy.deepcopy(data)
    impl.statements.update(
        copied["queries"]["query_text"] if "queries" in copied else []
    )
    schemas = impl.write.populate_tabular_data(
        copied, 2, DIALECTS[copied["database_name"]]
    )
    return sorted(schemas)


def _history_of(impl: Implementation, database: str, frame: pd.DataFrame) -> Any:
    from auto_ontology.catalog import sql_parse
    from auto_ontology.retrieval.data_access.graph_schemas import get_schemas_by_ids

    impl.statements.update(frame["query_text"])
    schemas = get_schemas_by_ids(
        impl.datasources.fetch_schema_ids_for_database(database)
    )
    failed = sql_parse.populate_queries(schemas, frame, 2, [DIALECTS[database]])
    return len(failed)


@step("ingest.pagila")
def _(impl: Implementation, names: Names, data: dict[str, Any]) -> Any:
    return _ingest(impl, data[PAGILA])


@step("ingest.chinook")
def _(impl: Implementation, names: Names, data: dict[str, Any]) -> Any:
    return _ingest(impl, data[CHINOOK])


@step("reingest.pagila.unchanged")
def _(impl: Implementation, names: Names, data: dict[str, Any]) -> Any:
    return _ingest(impl, {k: v for k, v in data[PAGILA].items() if k != "queries"})


@step("history.seen_again")
def _(impl: Implementation, names: Names, data: dict[str, Any]) -> Any:
    return _history_of(
        impl, PAGILA, _history((RENTALS, SECOND_RUN, 2), (FILM_LANGUAGE, SECOND_RUN, 1))
    )


@step("patch.table")
def _(impl: Implementation, names: Names, data: dict[str, Any]) -> Any:
    return impl.datasources.patch_catalog_node(
        names.table(f"{PAGILA}.public.film"),
        {"description": "Every film the stores rent.", "description_certified": True},
    )


@step("patch.column")
def _(impl: Implementation, names: Names, data: dict[str, Any]) -> Any:
    return impl.datasources.patch_catalog_node(
        names.column(f"{PAGILA}.public.actor.last_name"),
        {"description": "Family name.", "sample_values": ["GUINESS", "WAHLBERG"]},
    )


@step("patch.column.clear_samples")
def _(impl: Implementation, names: Names, data: dict[str, Any]) -> Any:
    return impl.datasources.patch_catalog_node(
        names.column(f"{PAGILA}.public.actor.last_name"), {"sample_values": []}
    )


@step("patch.schema_and_database")
def _(impl: Implementation, names: Names, data: dict[str, Any]) -> Any:
    return [
        impl.datasources.patch_catalog_node(
            names.schema(f"{PAGILA}.public"), {"description": "The rental business."}
        ),
        impl.datasources.patch_catalog_node(
            names.database(PAGILA),
            {"description": "DVD rental sample.", "owner_id": "alice", "nickname": 1},
        ),
        impl.datasources.patch_catalog_node(
            "00000000-0000-4000-8000-00000000dead", {"description": "Nothing here."}
        ),
        impl.datasources.patch_catalog_node(names.table(f"{CHINOOK}.main.Album"), {}),
    ]


@step("patch.column.curated")
def _(impl: Implementation, names: Names, data: dict[str, Any]) -> Any:
    return impl.datasources.patch_catalog_node(
        names.column(f"{CHINOOK}.main.Customer.Email"),
        {"description": "Curated email.", "description_certified": True},
    )


@step("patch.column.moves_it")
def _(impl: Implementation, names: Names, data: dict[str, Any]) -> Any:
    return impl.datasources.patch_catalog_node(
        names.column(f"{CHINOOK}.main.Track.Composer"),
        {"table_id": names.table(f"{CHINOOK}.main.Album")},
    )


@step("profile.values")
def _(impl: Implementation, names: Names, data: dict[str, Any]) -> Any:
    ds = impl.datasources
    actor = names.table(f"{PAGILA}.public.actor")
    customer = names.table(f"{PAGILA}.public.customer")
    ds.store_column_sample_values(
        actor,
        {
            "actor_id": [1, 2, 3],
            "first_name": ["PENELOPE", None],
            "last_update": [None],
        },
    )
    ds.store_column_uniqueness(
        actor, {"actor_id": True, "first_name": False, "nope": True}
    )
    ds.store_column_distinct_values(
        customer, {"customer_id": [1, 2], "store_id": [None]}
    )
    ds.store_column_distinct_ratios(customer, {"customer_id": 1.0, "store_id": 0.25})
    ds.store_column_uniqueness(customer, {"customer_id": True, "store_id": True})
    ds.store_column_date_formats(actor, {"last_update": "YYYY-MM-DD", "first_name": ""})
    ds.store_column_sample_values(actor, {})


@step("profile.descriptions")
def _(impl: Implementation, names: Names, data: dict[str, Any]) -> Any:
    ds = impl.datasources
    actor = names.table(f"{PAGILA}.public.actor")
    impl.datasources.patch_catalog_node(
        names.column(f"{PAGILA}.public.actor.actor_id"), {"description": " ACTOR_ID "}
    )
    impl.datasources.patch_catalog_node(
        names.column(f"{PAGILA}.public.actor.last_update"),
        {"description_certified": True},
    )
    return sorted(
        ds.store_column_descriptions(
            actor,
            {
                "actor_id": "Surrogate key of an actor.",
                "first_name": "Given name.",
                "last_name": "Not written: a curated one is there.",
                "last_update": "Not written: certified.",
            },
        )
    )


@step("profile.clear_values")
def _(impl: Implementation, names: Names, data: dict[str, Any]) -> Any:
    impl.datasources.clear_column_values(
        names.table(f"{PAGILA}.public.customer"), ["customer_id", "nope"]
    )
    impl.datasources.clear_column_values(names.table(f"{PAGILA}.public.actor"), [])


@step("junction.mark_twice")
def _(impl: Implementation, names: Names, data: dict[str, Any]) -> Any:
    film_actor = names.table(f"{PAGILA}.public.film_actor")
    impl.datasources.mark_table_as_junction(film_actor)
    impl.datasources.mark_table_as_junction(film_actor)


@step("metadata_batch")
def _(impl: Implementation, names: Names, data: dict[str, Any]) -> Any:
    return impl.datasources.apply_metadata_batch(
        PAGILA,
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
                "description": "Given name, as batched.",
                "sample_values": None,
            },
        ],
    )


@step("overlay.semantic_and_governance")
def _(impl: Implementation, names: Names, data: dict[str, Any]) -> Any:
    o = impl.overlay
    film = names.table(f"{PAGILA}.public.film")
    language = names.table(f"{PAGILA}.public.language")
    customer = names.table(f"{PAGILA}.public.customer")
    film_term = o.term("port Film", "A movie in the catalogue.")
    o.represents(film, film_term)
    language_term = o.term("port Language", None)
    customer_term = o.term("port Customer", "   ")
    o.represents(customer, customer_term)
    track_term = o.term("port Track", "A song.")
    o.represents(names.table(f"{CHINOOK}.main.Track"), track_term)
    o.attribute(
        "port film title",
        "The film's title.",
        film_term,
        names.column(f"{PAGILA}.public.film.title"),
    )
    language_id = o.attribute(
        "port language id",
        "Language key.",
        language_term,
        names.column(f"{PAGILA}.public.language.language_id"),
    )
    original_language = names.column(f"{PAGILA}.public.film.original_language_id")
    o.semantic_fk(original_language, language_id)
    # The attribute a column is describes it before one it references.
    o.attribute(
        "port original language",
        "The language the film was made in.",
        language_term,
        original_language,
    )
    email = names.column(f"{PAGILA}.public.customer.email")
    email_attribute = o.attribute(
        "port customer email", None, customer_term, email, pii_processed=True
    )
    domain = o.sql_attribute(
        "port email domain", "sql", names.sql(EMAILS), pii_processed=True
    )
    pii = o.tag("PII")
    o.tagged(pii, "column", email)
    o.tagged(pii, "column_attribute", email_attribute)
    o.tagged(pii, "sql_attribute", domain)
    finance = o.tag("port finance")
    o.tagged(finance, "table", names.table(f"{PAGILA}.public.payment"))
    o.tagged(finance, "column", names.column(f"{PAGILA}.public.payment.amount"))
    o.zone("port rentals", "table", names.table(f"{PAGILA}.public.rental"))
    o.zone("port analytics", "schema", names.schema(f"{PAGILA}.analytics"))
    o.zone("port music", "database", names.database(CHINOOK))
    o.table_join(film, language, [["language_id", "language_id"]])


@step("reingest.chinook.changed")
def _(impl: Implementation, names: Names, data: dict[str, Any]) -> Any:
    return _ingest(impl, chinook_changed(data[CHINOOK], archive=True))


@step("history.chinook_bridge")
def _(impl: Implementation, names: Names, data: dict[str, Any]) -> Any:
    return _history_of(impl, CHINOOK, _history((BRIDGE, SECOND_RUN, 1)))


@step("overlay.bridges")
def _(impl: Implementation, names: Names, data: dict[str, Any]) -> Any:
    o = impl.overlay
    artist_term = o.term("port Artist", None)
    artist_id = o.attribute(
        "port artist id",
        None,
        artist_term,
        names.column(f"{CHINOOK}.main.Artist.ArtistId"),
    )
    genre_id = o.attribute(
        "port genre id",
        None,
        artist_term,
        names.column(f"{CHINOOK}.main.Genre.GenreId"),
    )
    o.semantic_fk(names.column(f"{CHINOOK}.main.ArtistGenre.ArtistId"), artist_id)
    o.semantic_fk(names.column(f"{CHINOOK}.main.ArtistGenre.GenreId"), genre_id)
    o.sql_attribute("port track genre bridge", "bridgeTable", names.sql(BRIDGE))


def _search_cases(impl: Implementation, names: Names) -> list[tuple[str, Any]]:
    ds = impl.datasources
    cases: list[tuple[str, Any]] = []
    for table, column, database in (
        ("customer", "email", None),
        ("Customer", "EMAIL", CHINOOK),
        ("track", "name", None),
        ("TRACK", "name", PAGILA),
        ("nope", "x", None),
        ("", "x", None),
        ("film", "", PAGILA),
    ):
        cases.append(
            (
                f"find_column_id_by_table_and_name({table!r}, {column!r}, {database!r})",
                ds.find_column_id_by_table_and_name(table, column, database),
            )
        )
    for table, database in (
        ("CUSTOMER", None),
        ("customer", PAGILA),
        ("artist", None),
        ("rental", None),
        ("", None),
    ):
        cases.append(
            (
                f"find_table_id_by_name({table!r}, {database!r})",
                ds.find_table_id_by_name(table, database),
            )
        )
    for table, database in (
        ("Track", CHINOOK),
        ("actor", PAGILA),
        ("ACTOR", None),
        ("nope", None),
    ):
        cases.append(
            (
                f"find_table_key_columns({table!r}, {database!r})",
                ds.find_table_key_columns(table, database),
            )
        )
    for name in ("film", "FILM", "Track", "nope"):
        cases.append((f"fetch_table_by_name({name!r})", ds.fetch_table_by_name(name)))
    return cases


@step("search.with_duplicates")
def _(impl: Implementation, names: Names, data: dict[str, Any]) -> Any:
    return dict(_search_cases(impl, names))


@step("reingest.chinook.schema_dropped")
def _(impl: Implementation, names: Names, data: dict[str, Any]) -> Any:
    return _ingest(impl, chinook_changed(data[CHINOOK], archive=False))


@step("reingest.pagila.changed")
def _(impl: Implementation, names: Names, data: dict[str, Any]) -> Any:
    return _ingest(impl, pagila_changed(data[PAGILA]))


@step("delete.table")
def _(impl: Implementation, names: Names, data: dict[str, Any]) -> Any:
    impl.db.delete_table(names.table(f"{PAGILA}.public.language"))


@step("delete.columns")
def _(impl: Implementation, names: Names, data: dict[str, Any]) -> Any:
    impl.db.delete_columns_batch(
        [
            names.column(f"{PAGILA}.public.payment.amount"),
            names.column(f"{PAGILA}.public.film.title"),
        ]
    )


@step("transaction.rolled_back", fails=True)
def _(impl: Implementation, names: Names, data: dict[str, Any]) -> Any:
    album = names.table(f"{CHINOOK}.main.Album")
    with impl.transaction():
        impl.db.delete_table(album)
        impl.datasources.mark_table_as_junction(names.table(f"{CHINOOK}.main.Genre"))
        raise Abort("the block fails after the delete")


@step("transaction.nested_commits")
def _(impl: Implementation, names: Names, data: dict[str, Any]) -> Any:
    genre = names.table(f"{CHINOOK}.main.Genre")
    playlist_track = names.table(f"{CHINOOK}.main.PlaylistTrack")
    with impl.transaction():
        impl.db.delete_table(genre)
        with impl.transaction():
            impl.datasources.mark_table_as_junction(playlist_track)


@step("search.after_changes")
def _(impl: Implementation, names: Names, data: dict[str, Any]) -> Any:
    return dict(_search_cases(impl, names))


@step("read.pages")
def _(impl: Implementation, names: Names, data: dict[str, Any]) -> Any:
    ds = impl.datasources
    pages: dict[str, Any] = {}
    for row in ds.fetch_schemas_by_ids():
        if row["database_name"] not in DATABASES:
            continue
        table_id = row["table_id"]
        key = f"{row['database_name']}.{row['table_schema']}.{row['table_name']}"
        if key in pages:
            continue
        whole = ds.fetch_columns_for_table(table_id)["columns"]
        paged: list[Row] = []
        for skip in range(0, len(whole) + 3, 3):
            paged.extend(
                ds.fetch_columns_for_table(table_id, skip=skip, limit=3)["columns"]
            )
        pages[key] = {
            "pages_are_the_whole": [c["id"] for c in paged] == [c["id"] for c in whole],
            "past_the_end": ds.fetch_columns_for_table(table_id, skip=1000)["columns"],
        }
    pages["missing table"] = ds.fetch_columns_for_table(
        "00000000-0000-4000-8000-00000000dead"
    )
    return pages


# ---------------------------------------------------------------------------
# The public reads after a step
# ---------------------------------------------------------------------------

#: Lists whose stored or promised order is total and reproducible.
_EXACT_LISTS = frozenset({"pk", "sample_values", "tags", "schemas"})


def _leaves(value: Any) -> Any:
    """*value* with the lists under :data:`_EXACT_LISTS` held to their order."""
    if isinstance(value, dict):
        return {
            key: exact(_leaves(item))
            if key in _EXACT_LISTS and isinstance(item, list)
            else _leaves(item)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [_leaves(item) for item in value]
    return value


@dataclass
class Scope:
    """What the scenario made, by path, from one implementation's graph."""

    databases: dict[str, str]
    schemas: dict[str, str]
    tables: dict[str, str]
    columns: dict[str, str]
    sqls: dict[str, str]
    zones: dict[str, str]
    #: ``(table id, column name)`` to the column's ordinal position.
    positions: dict[tuple[str, str], int | None]
    table_joins: set[str]

    @classmethod
    def of(cls, graph: Graph) -> Scope:
        by_kind: dict[str, dict[str, str]] = {}
        for kind, key, node_id in graph.identities:
            by_kind.setdefault(kind, {})[key] = node_id
        parents = {child: parent for parent, child, _ in graph.links["CONTAINS"]}
        positions = {
            # An orphan has no parent: the graph comparison is what reports it.
            (parents.get(column_id), props["name"]): props["ordinal_position"]
            for column_id, props in graph.nodes["Column"].items()
        }
        return cls(
            databases=by_kind.get("Database", {}),
            schemas=by_kind.get("Schema", {}),
            tables=by_kind.get("Table", {}),
            columns=by_kind.get("Column", {}),
            sqls=by_kind.get("Sql", {}),
            zones=by_kind.get("Zone", {}),
            positions=positions,
            table_joins={
                end
                for source, target, _ in graph.links.get("TABLE_JOIN", [])
                for end in (source, target)
            },
        )


def _ordinal_last(position: int | None) -> tuple[bool, int]:
    return (position is None, position or 0)


def _ordinal_first(position: int | None) -> tuple[bool, int]:
    return (position is not None, position or 0)


def read_public(impl: Implementation, graph: Graph) -> dict[str, Any]:
    """Every public read of the group, on what the scenario made.

    A read whose SQL order is not total is compared under that order, and on
    relate also held to the total order its port documents.
    """
    ds = impl.datasources
    total = impl.name == "relate"
    scope = Scope.of(graph)
    tables = set(scope.tables.values())
    out: dict[str, Any] = {}

    def table_rows(rows: list[Row], key: str = "id") -> list[Row]:
        return [row for row in rows if row[key] in tables]

    out["fetch_databases"] = exact(
        [_leaves(r) for r in ds.fetch_databases() if r["name"] in DATABASES]
    )
    zone_sets = {
        "none": [],
        "rentals": [scope.zones.get("port rentals")],
        "music+analytics": [
            scope.zones.get("port music"),
            scope.zones.get("port analytics"),
        ],
    }
    for label, zone_ids in zone_sets.items():
        if None in zone_ids:
            continue
        out[f"fetch_databases[zones={label}]"] = exact(
            [_leaves(r) for r in ds.fetch_databases(zone_ids) if r["name"] in DATABASES]
        )
        for path, database_id in sorted(scope.databases.items()):
            out[f"fetch_schemas_for_database:{path}[zones={label}]"] = _leaves(
                ds.fetch_schemas_for_database(database_id, zone_ids)
            )
        public = scope.schemas.get(f"{PAGILA}.public")
        if public:
            out[f"fetch_tables_for_schema:{PAGILA}.public[zones={label}]"] = exact(
                [
                    _leaves(r)
                    for r in ds.fetch_tables_for_schema(public, zone_ids=zone_ids)
                ]
            )

    for path, database_id in sorted(scope.databases.items()):
        out[f"fetch_schemas_for_database:{path}"] = _leaves(
            ds.fetch_schemas_for_database(database_id)
        )
        out[f"fetch_schema_ids_for_database:{path}"] = ds.fetch_schema_ids_for_database(
            path
        )
        out[f"fetch_all_tables_without_term:{path}"] = ordered(
            ds.fetch_all_tables_without_term(path),
            key=lambda r: r["name"],
            tie=(lambda r: r["id"]) if total else None,
            what="fetch_all_tables_without_term",
        )
        out[f"fetch_table_column_names:{path}"] = [
            {
                **r,
                "columns": ordered(
                    r["columns"],
                    key=lambda name, t=r["id"]: _ordinal_first(
                        scope.positions[(t, name)]
                    ),
                    what="fetch_table_column_names",
                ),
            }
            for r in ds.fetch_table_column_names(path)
        ]
        out[f"fetch_bridge_table_candidates:{path}"] = ordered(
            ds.fetch_bridge_table_candidates(path),
            key=lambda r: r["table_name"],
            tie=(lambda r: r["table_id"]) if total else None,
            what="fetch_bridge_table_candidates",
        )
        out[f"get_schemas_ids_and_names:{path}"] = (
            impl.schemas.get_schemas_ids_and_names(database_name=path)
        )
        out[f"db_exists:{path}"] = list(
            impl.db.db_exists(type("Named", (), {"get_name": lambda self, p=path: p})())
        )

    for path, schema_id in sorted(scope.schemas.items()):
        database, schema = path.split(".")
        out[f"fetch_tables_for_schema:{path}"] = exact(
            [
                _leaves(r)
                for r in ds.fetch_tables_for_schema(schema_id, database_name="x")
            ]
        )
        out[f"get_schema_tables:{path}"] = records(
            impl.schemas.get_schema_tables(database, schema)
        )
        out[f"get_schema_columns:{path}"] = records(
            impl.schemas.get_schema_columns(database, schema)
        )

    for path, table_id in sorted(scope.tables.items()):
        database = path.split(".")[0]
        name = path.split(".")[-1]
        whole = ds.fetch_columns_for_table(table_id)
        whole["columns"] = ordered(
            [_leaves(c) for c in whole["columns"]],
            key=lambda c: _ordinal_last(c["ordinal_position"]),
            tie=lambda c: c["id"],
            what="fetch_columns_for_table",
        )
        out[f"fetch_columns_for_table:{path}"] = whole
        context = ds.fetch_table_context(table_id)
        context["columns"] = ordered(
            [_leaves(c) for c in context["columns"]],
            key=lambda c: _ordinal_last(c["ordinal_position"]),
            tie=lambda c: c["id"],
            what="fetch_table_context",
        )
        out[f"fetch_table_context:{path}"] = context
        out[f"fetch_table_key_profile:{path}"] = _leaves(
            ds.fetch_table_key_profile(table_id)
        )
        if _unique_name(scope, path):
            out[f"find_table_key_columns:{path}"] = _leaves(
                ds.find_table_key_columns(name, database)
            )
        out[f"count_columns_for_table:{path}"] = ds.count_columns_for_table(table_id)
        out[f"fetch_table_by_id:{path}"] = _leaves(ds.fetch_table_by_id(table_id))
        if table_id in scope.table_joins:
            out[f"fetch_join_neighbors:{path}"] = ds.fetch_join_neighbors(table_id)

    out["fetch_sorted_tables"] = ordered(
        [_leaves(r) for r in table_rows(ds.fetch_sorted_tables())],
        key=lambda r: (-r["query_count"], r["name"]),
        # The SQL breaks ties by name only, which repeats across schemas.
        tie=(lambda r: r["id"]) if total else None,
        what="fetch_sorted_tables",
    )
    out["fetch_all_schema_ids"] = [
        i for i in ds.fetch_all_schema_ids() if i in set(scope.schemas.values())
    ]
    out["fetch_schemas_by_ids"] = ds.fetch_schemas_by_ids(
        sorted(scope.schemas.values())
    )
    out["fetch_join_edges"] = [
        r for r in ds.fetch_join_edges() if r["source_table_id"] in tables
    ]
    by_ids = ds.fetch_tables_by_ids(sorted(tables))
    for table in by_ids:
        table["pk"] = exact(table["pk"])
        table["columns"] = ordered(
            [_leaves(c) for c in table["columns"]],
            key=lambda c, t=table["id"]: _ordinal_last(scope.positions[(t, c["name"])]),
            what="fetch_tables_by_ids",
        )
    out["fetch_tables_by_ids"] = by_ids

    pagila_tables = sorted(p for p in scope.tables if p.startswith(f"{PAGILA}."))
    pagila_columns = sorted(p for p in scope.columns if p.startswith(f"{PAGILA}."))
    picked = [scope.tables[p] for p in pagila_tables[:3]] + [
        scope.columns[p] for p in pagila_columns[-6:]
    ]
    tables_df, columns_df, database_name = ds.fetch_tables_and_columns_by_node_ids(
        picked
    )
    out["fetch_tables_and_columns_by_node_ids"] = {
        "tables": [_leaves(r) for r in records(tables_df)],
        "columns": [_leaves(r) for r in records(columns_df)],
        "database_name": database_name,
    }
    out["fetch_col_table_contexts"] = ds.fetch_col_table_contexts(
        [scope.columns[p] for p in pagila_columns[:5]]
    )
    for label, found in (
        ("Database", scope.databases),
        ("Schema", scope.schemas),
        ("Table", scope.tables),
        ("Column", scope.columns),
    ):
        first = sorted(found)[:1]
        for path in first:
            out[f"fetch_node_properties_by_id:{label}:{path}"] = _leaves(
                ds.fetch_node_properties_by_id(found[path], [label])
            )
    out["fetch_parent_table_id_for_column"] = [
        ds.fetch_parent_table_id_for_column(scope.columns[p])
        for p in pagila_columns[:3]
    ]
    sqls = set(scope.sqls.values())
    out["load_sqls_to_tables"] = [
        r for r in records(impl.queries.load_sqls_to_tables()) if r["sql_id"] in sqls
    ]
    return {key: plain_keep(value) for key, value in out.items()}


def _unique_name(scope: Scope, path: str) -> bool:
    """Whether no other table of the database has the same name, ignoring case:
    otherwise which one a name lookup picks is not reproducible."""
    database, *_, name = path.split(".")
    return [
        p
        for p in scope.tables
        if p.startswith(f"{database}.") and p.split(".")[-1].lower() == name.lower()
    ] == [path]


def plain_keep(value: Any) -> Any:
    """:func:`plain`, keeping the order wrappers."""
    from dev_tools.fixtures.write_golden.normalise import Ordered

    if isinstance(value, Ordered):
        return Ordered(
            tuple(tuple(plain_keep(item) for item in group) for group in value.groups)
        )
    if isinstance(value, dict):
        return {key: plain_keep(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [plain_keep(item) for item in value]
    return plain(value)


def statement_keys() -> dict[str, str]:
    return {text: statement_key(text) for text in STATEMENTS}
