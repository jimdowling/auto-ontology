# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Model YAML export and import.

Two things carry the weight here.

**The round trip must be idempotent.** Export a catalog, import it back, import
it again — the second import must create nothing. That is the plan's Done
criterion, and it exercises the `imported_id` matching that the
whole import turns on: an entity is found by the YAML id against `imported_id`
*or* the live id, so a document lands once however many times it is applied.

**Bug 3.** The catalog stores `'YES'`/`'NO'` and the old reader was `bool(...)`,
so every column in every export claimed to be nullable. It is asserted directly
against both stored values, because the failure was invisible — a bool is what
the schema expects, and `True` is a plausible one.
"""

from __future__ import annotations

import os
import uuid

import pytest

from auto_ontology._dal_switch import graph_mode
from auto_ontology.catalog.store.rows import resolve_id
from auto_ontology.catalog.store.schemas import get_schema_tables
from auto_ontology.dal import model_interchange as mi
from auto_ontology.dal import session
from auto_ontology.dal.attributes import fetch_semantic_fk_join_groups
from auto_ontology.dal.datasources import fetch_node_properties_by_id
from auto_ontology.dal.terms import (
    fetch_all_terms,
    fetch_term_table_pairs,
    fetch_terms_by_ids,
    upsert_table_term,
)
from auto_ontology.dal.tests.builders import Ontology
from auto_ontology.server.model_interchange.schemas import (
    ModelSqlAttribute,
)


class World:
    """A small but complete catalog: two tables, a key, a term, an attribute."""

    def __init__(self, ontology: Ontology, schema: str = "public") -> None:
        self.ontology = ontology
        self.prefix = prefix = ontology.prefix
        self.database = ontology.database(prefix)
        self.schema = ontology.schema(self.database, schema)

        self.orders = ontology.table(
            self.schema,
            "orders",
            description="an order",
            table_type="base table",
            pk=["id"],
        )
        self.customers = ontology.table(self.schema, "customers")
        self.order_id = ontology.column(
            self.orders,
            "id",
            data_type="integer",
            ordinal_position=1,
            is_nullable=False,
        )
        self.customer_ref = ontology.column(
            self.orders,
            "customer_id",
            data_type="integer",
            ordinal_position=2,
            is_nullable=True,
        )
        self.customer_id = ontology.column(
            self.customers,
            "id",
            data_type="integer",
            ordinal_position=1,
            is_nullable=False,
        )
        ontology.foreign_key(self.customer_ref, self.customer_id)
        ontology.table_join(
            self.orders, self.customers, [{"source": "customer_id", "target": "id"}]
        )

        self.term = ontology.term(
            f"{prefix}-Order", represents=[self.orders], description="a purchase"
        )
        self.attribute = ontology.attribute(
            f"{prefix}-order-id",
            term_id=self.term,
            column_id=self.order_id,
            description="the identifier",
        )
        ontology.semantic_fk(self.customer_ref, self.attribute)

    def copy(self) -> str:
        """The name an import copies this catalog to, deleted with the test's
        ontology."""
        target = f"{self.prefix}-copy"
        self.ontology.adopt_database(target)
        return target

    def other_table(self, name: str = "elsewhere") -> str:
        """A table of another database of the test's."""
        database = self.ontology.database(f"{self.prefix}-other")
        return self.ontology.table(self.ontology.schema(database), name)


@pytest.fixture
def world(ontology: Ontology) -> World:
    return World(ontology)


def _database_id(name: str) -> str | None:
    return resolve_id("Database", {"name": name})


def _term_exists(term_id: str) -> bool:
    return bool(fetch_terms_by_ids([term_id]))


def _reid(document, seed: str):
    """Rewrite every id, as an export from another deployment would look.

    A document exported here carries this store's live ids, and the import
    matches those against `catalog_table.id` — so re-importing it *adopts* the
    rows rather than copying them, which is correct and is what
    `test_importing_onto_the_source_catalog_adopts_it` asserts. To exercise the
    create path the ids have to be foreign, which is exactly what a document
    from a different deployment has.
    """
    mapping: dict[str, str] = {}

    def new(old: str) -> str:
        return mapping.setdefault(old, f"{seed}-{uuid.uuid4().hex[:8]}")

    for database in document.data_layer.databases:
        database.id = new(database.id)
        for schema in database.schemas:
            schema.id = new(schema.id)
            for table in schema.tables:
                table.id = new(table.id)
                for column in table.columns:
                    column.id = new(column.id)
    for fk in document.data_layer.foreign_keys:
        fk.source_column_id = new(fk.source_column_id)
        fk.target_column_id = new(fk.target_column_id)
    for join in document.data_layer.joins:
        join.source_table_id = new(join.source_table_id)
        join.target_table_id = new(join.target_table_id)
    for term in document.semantic_layer.terms:
        term.id = new(term.id)
        term.represents = [new(table_id) for table_id in term.represents]
        # Names are re-seeded too. `term` is UNIQUE(name, source) and
        # `column_attribute` has a five-part merge key, so a document whose
        # entities merely *look* like existing ones collides — which is the
        # constraint doing its job, and is pinned separately below rather than
        # fought here. A genuinely foreign document has foreign names.
        term.name = f"{seed}-{term.name}"
        for attr in term.columns_attributes:
            attr.id = new(attr.id)
            attr.column_id = new(attr.column_id)
            attr.name = f"{seed}-{attr.name}"
    for fk in document.semantic_layer.semantic_fks:
        fk.column_id = new(fk.column_id)
        fk.column_attribute_id = new(fk.column_attribute_id)
    return document


def _document(world: World):
    rows = mi.fetch_export_rows([world.database])
    return mi.assemble_export_document(
        rows,
        dialect_by_db_name={world.prefix: "postgres"},
        sql_column_resolver=lambda sql, database_name: [],
    )


@pytest.mark.parametrize(
    ("condition_column", "should_publish"),
    [("customer_id", True), ("missing_customer_id", False)],
    ids=["valid-control", "unresolved-column"],
)
def test_bound_import_does_not_publish_analysis_with_an_unresolved_column(
    ontology: Ontology,
    monkeypatch: pytest.MonkeyPatch,
    condition_column: str,
    should_publish: bool,
) -> None:
    import psycopg
    import yaml
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from auto_ontology.connectors.postgres import PostgresDatabase
    from auto_ontology.server import sql_utils
    from auto_ontology.server.model_interchange.router import router
    from auto_ontology.server.model_interchange.schemas import ModelCustomAnalysis

    # The source is the fixture Postgres, as it is for the connector tests; the
    # catalog under test is in the store.
    if not os.environ.get("POSTGRES_USER"):
        pytest.skip("POSTGRES_* not set; run dev_tools.fixtures.seed_fixtures first")
    source_url = "postgresql://{user}:{password}@{host}:{port}/{database}".format(
        user=os.environ["POSTGRES_USER"],
        password=os.environ["POSTGRES_PASSWORD"],
        host=os.environ.get("POSTGRES_HOST", "localhost"),
        port=os.environ.get("POSTGRES_PORT", "5432"),
        database=os.environ.get("POSTGRES_DATABASE", "postgres"),
    )
    try:
        source = psycopg.connect(source_url, autocommit=True, connect_timeout=3)
    except Exception as exc:  # noqa: BLE001 -- no source, nothing to assert
        pytest.skip(f"postgres not reachable: {exc}")

    # The real Postgres source and the already-ingested catalog agree. Only the
    # imported expression names a nonexistent column, not the catalog payload.
    schema = f"import_680_{uuid.uuid4().hex}"
    source.execute(f"CREATE SCHEMA {schema}")
    try:
        source.execute(
            f"CREATE TABLE {schema}.orders (id integer, customer_id integer)"
        )
        source.execute(f"INSERT INTO {schema}.orders VALUES (1, 9), (2, 20)")
        world = World(ontology, schema=schema)
        sql = (
            f"SELECT SUM(CASE WHEN {condition_column} >= 20 THEN customer_id END) "
            f"AS bulk_units FROM {schema}.orders"
        )
        # These are fixed fixture queries. The importer itself must not execute
        # user-provided SQL to determine whether it is valid.
        if should_publish:
            assert source.execute(sql).fetchone()[0] == 20
        else:
            with pytest.raises(psycopg.errors.UndefinedColumn, match="does not exist"):
                source.execute(sql)

        document = _document(world)
        name = f"{world.prefix}-bulk-units"
        document.semantic_layer.custom_analyses.append(
            ModelCustomAnalysis(
                id=f"{world.prefix}-analysis",
                name=name,
                sql=sql,
                sql_column_is=[world.customer_ref],
            )
        )
        app = FastAPI()
        app.include_router(router, prefix="/api")
        with (
            PostgresDatabase(source_url) as connector,
            TestClient(app) as client,
        ):
            # This catalog fixture has its own logical name, and its tables are
            # in a scratch schema of the fixture PostgreSQL database.
            monkeypatch.setattr(connector, "_database_name", world.prefix)
            monkeypatch.setattr(sql_utils, "get_connectors", lambda: [connector])
            assert sql_utils.get_dialects(world.prefix) == ["postgres"]
            response = client.post(
                "/api/model/import?replace=false&embed=false",
                content=yaml.safe_dump(document.model_dump()),
                headers={"Content-Type": "application/yaml"},
            )
        exported = [
            analysis.sql
            for analysis in _document(world).semantic_layer.custom_analyses
            if analysis.name == name
        ]
        if should_publish:
            assert response.status_code == 200
            assert exported == [sql]
        else:
            assert response.status_code == 422
            detail = response.json()["detail"]
            assert name in detail
            assert condition_column in detail
            assert exported == [], f"HTTP {response.status_code} published {exported}"
    finally:
        source.execute(f"DROP SCHEMA {schema} CASCADE")
        source.close()


# --------------------------------------------------------------------------
# Bug 3 — nullability
# --------------------------------------------------------------------------


def _columns_of(document, table_name: str) -> dict:
    return {
        column.name: column
        for database in document.data_layer.databases
        for schema in database.schemas
        for table in schema.tables
        if table.name == table_name
        for column in table.columns
    }


def test_nullability_survives_the_export(world) -> None:
    """Bug 3, asserted against both stored values.

    `bool('NO')` is `True`, so before this every column exported as nullable —
    and nothing failed, because a bool is exactly what the schema expects.
    """
    columns = _columns_of(_document(world), "orders")
    assert columns["id"].is_nullable is False
    assert columns["customer_id"].is_nullable is True


def test_an_undetermined_column_exports_as_nullable(world, ontology) -> None:
    """NULL means the connector could not tell, and absent has always meant
    nullable — the permissive reading for a constraint we cannot prove.

    The export schema types ``is_nullable`` as a plain ``bool``, so this is the
    one place the store's three states collapse into two.
    """
    notes = ontology.table(world.schema, "notes")
    ontology.column(notes, "unknown", ordinal_position=1)
    ontology.column(notes, "yes", ordinal_position=2, is_nullable=True)
    ontology.column(notes, "no", ordinal_position=3, is_nullable=False)

    columns = _columns_of(_document(world), "notes")

    assert columns["unknown"].is_nullable is True
    assert columns["yes"].is_nullable is True
    assert columns["no"].is_nullable is False


# --------------------------------------------------------------------------
# Export
# --------------------------------------------------------------------------


def test_export_carries_the_catalog(world) -> None:
    document = _document(world)
    database = document.data_layer.databases[0]

    assert database.id == world.database
    assert database.dialect == "postgres"
    tables = {table.name: table for table in database.schemas[0].tables}
    assert set(tables) == {"orders", "customers"}
    assert tables["orders"].description == "an order"
    assert tables["orders"].pk == ["id"]
    assert [c.name for c in tables["orders"].columns] == ["id", "customer_id"]


def test_export_carries_keys_joins_and_semantics(world) -> None:
    document = _document(world)

    assert [
        (fk.source_column_id, fk.target_column_id)
        for fk in document.data_layer.foreign_keys
    ] == [(world.customer_ref, world.customer_id)]
    assert [
        (j.source_table_id, j.target_table_id, j.join_columns)
        for j in document.data_layer.joins
    ] == [(world.orders, world.customers, [{"source": "customer_id", "target": "id"}])]

    term = document.semantic_layer.terms[0]
    assert term.id == world.term
    assert term.represents == [world.orders]
    assert [a.id for a in term.columns_attributes] == [world.attribute]
    assert [
        (fk.column_id, fk.column_attribute_id, fk.use_in_join_paths)
        for fk in document.semantic_layer.semantic_fks
    ] == [(world.customer_ref, world.attribute, True)]


def test_an_empty_id_list_exports_everything_not_nothing(world, ontology) -> None:
    """

    Reading it the other way would silently produce an empty document, which
    looks like a successful export of a catalog with nothing in it.
    """
    ids = {
        database.id
        for database in mi.assemble_export_document(
            mi.fetch_export_rows([]),
            dialect_by_db_name={},
            sql_column_resolver=lambda sql, database_name: [],
        ).data_layer.databases
    }
    assert world.database in ids
    # A *second* database, created here rather than assumed: the fixture builds
    # exactly one, so asserting `> 1` against whatever else happens to be in the
    # store passes only on a developer's dirty database and fails on a clean one.
    other = ontology.database(f"{world.prefix}-second")
    # Down to a column: the export walks the whole hierarchy and joins through
    # catalog_column, so a database with no columns does not appear at all.
    other_table = ontology.table(ontology.schema(other, "shop"), "elsewhere")
    ontology.column(other_table, "id", data_type="integer", ordinal_position=1)

    ids_again = {
        database.id
        for database in mi.assemble_export_document(
            mi.fetch_export_rows([]),
            dialect_by_db_name={},
            sql_column_resolver=lambda sql, database_name: [],
        ).data_layer.databases
    }
    assert {world.database, other} <= ids_again


def test_validate_database_ids_rejects_an_unknown_one(world) -> None:
    mi.validate_database_ids([world.database])
    with pytest.raises(mi.UnknownDatabaseIdsError) as raised:
        mi.validate_database_ids([world.database, "no-such-database"])
    assert raised.value.database_ids == ["no-such-database"]


def test_validate_accepts_an_empty_list() -> None:
    """Empty means everything, so there is nothing to validate."""
    mi.validate_database_ids([])


def test_a_join_leaving_the_scope_is_not_exported(world, ontology) -> None:
    """Otherwise the document carries a join the importer cannot resolve."""
    outside = world.other_table()
    ontology.table_join(world.orders, outside, [{"source": "x", "target": "y"}])

    document = _document(world)
    targets = {join.target_table_id for join in document.data_layer.joins}
    assert outside not in targets
    assert world.customers in targets


# --------------------------------------------------------------------------
# The round trip
# --------------------------------------------------------------------------


def _copy(world: World):
    """An export of *world* as another deployment's, for the copy database."""
    target = world.copy()
    document = _reid(_document(world), target)
    document.data_layer.databases[0].schemas[0].database_name = target
    return target, document


def test_importing_an_export_into_an_empty_store_recreates_it(world) -> None:
    target, document = _copy(world)
    document.semantic_layer.semantic_fks[0].use_in_join_paths = False

    summary = mi.apply_import_model(document, replace=False)

    assert summary["created"]["databases"] == 1
    assert summary["created"]["tables"] == 2
    assert summary["created"]["columns"] == 3
    assert summary["created"]["terms"] == 1
    assert summary["created"]["column_attributes"] == 1

    assert _database_id(target)
    copied_semantic_fk = [
        row["use_in_join_paths"] for row in fetch_semantic_fk_join_groups(target)
    ]
    assert copied_semantic_fk == [False]


def test_fallback_term_provenance_survives_the_round_trip(world) -> None:
    upsert_table_term(
        f"{world.prefix}-Order",
        "a purchase",
        world.orders,
        fallback_reason="the model returned no structured result",
    )
    target, document = _copy(world)
    exported_term = document.semantic_layer.terms[0]

    assert exported_term.generation_status == "fallback"
    assert exported_term.generation_note == "the model returned no structured result"

    mi.apply_import_model(document, replace=False)

    copied_id = _database_id(target)
    assert copied_id is not None
    imported = mi.assemble_export_document(
        mi.fetch_export_rows([copied_id]),
        dialect_by_db_name={},
        sql_column_resolver=lambda sql, database_name: [],
    ).semantic_layer.terms
    assert [(term.generation_status, term.generation_note) for term in imported] == [
        ("fallback", "the model returned no structured result")
    ]


def test_the_round_trip_is_idempotent(world) -> None:
    """Idempotence.

    A second import of the same document must create nothing. This is what
    `imported_id` buys, and it is the difference between a re-import being a
    no-op and a re-import doubling the catalog.
    """
    _, document = _copy(world)

    mi.apply_import_model(document, replace=False)
    second = mi.apply_import_model(document, replace=False)

    assert sum(second["created"].values()) == 0, second["created"]
    assert second["skipped"]["databases"] == 1
    assert second["skipped"]["tables"] == 2
    assert second["skipped"]["columns"] == 3
    assert second["skipped"]["terms"] == 1


def test_importing_onto_the_source_catalog_adopts_it(world) -> None:
    """The YAML ids *are* the live ids here, so nothing should be created.

    This is the `n.id = imported_id` half of the match, and the reason a first
    import onto an existing catalog does not duplicate every row.
    """
    summary = mi.apply_import_model(_document(world), replace=False)
    assert sum(summary["created"].values()) == 0, summary["created"]


def test_reimport_updates_semantic_fk_join_path_selection(world) -> None:
    document = _document(world)
    document.semantic_layer.semantic_fks[0].use_in_join_paths = False

    mi.apply_import_model(document, replace=False)

    selected = [
        row["use_in_join_paths"]
        for row in fetch_semantic_fk_join_groups(world.prefix)
        if row["source_column_id"] == world.customer_ref
        and row["target_attribute_id"] == world.attribute
    ]
    assert selected == [False]


def test_an_adopted_row_is_stamped_so_the_next_import_is_faster(world) -> None:
    # A column: the fixture's join, which only an import writes, adopted the
    # tables already.
    def stamp() -> str | None:
        column = fetch_node_properties_by_id(world.order_id, "Column")
        assert column is not None
        return column["imported_id"]

    assert stamp() is None

    mi.apply_import_model(_document(world), replace=False)

    assert stamp() == world.order_id


def test_nullability_survives_the_whole_round_trip(world) -> None:
    """Bug 3 again, end to end: export, import, re-export.

    The export path alone can look correct while the import path writes a value
    that reads back inverted; only a round trip catches that.
    """
    target, document = _copy(world)

    mi.apply_import_model(document, replace=False)
    copied_id = _database_id(target)
    assert copied_id is not None

    reexported = mi.assemble_export_document(
        mi.fetch_export_rows([copied_id]),
        dialect_by_db_name={},
        sql_column_resolver=lambda sql, database_name: [],
    )
    columns = _columns_of(reexported, "orders")
    assert columns["id"].is_nullable is False
    assert columns["customer_id"].is_nullable is True


def test_an_unresolvable_reference_is_rejected(world) -> None:
    """A payload naming an id it does not carry must fail, not half-apply."""
    document = _document(world)
    document.data_layer.foreign_keys[0].target_column_id = "no-such-column"

    with pytest.raises(mi.ModelImportValidationError, match="foreign-key"):
        mi.apply_import_model(document, replace=False)


def test_a_failed_import_leaves_nothing_behind(world) -> None:
    """A corrupt document is rejected before anything is written.

    The import commits in batches, so this is what keeps a document naming an
    id it does not carry from leaving a catalog with half its semantics on top.
    """
    target, document = _copy(world)
    # A structural reference, not a `represents` entry: an unresolvable foreign
    # key endpoint is a corrupt document and still raises, whereas a term
    # representing a table outside the export is expected and now skipped.
    document.data_layer.foreign_keys[0].target_column_id = "no-such-column"

    with pytest.raises(mi.ModelImportValidationError):
        mi.apply_import_model(document, replace=False)

    assert _database_id(target) is None


def test_a_sql_attribute_naming_a_missing_term_is_rejected_first(world) -> None:
    target, document = _copy(world)
    document.semantic_layer.sql_attributes.manual.append(
        ModelSqlAttribute(
            id=f"{target}-attr", name=f"{target}-attr", sql="SELECT 1", term_id="nope"
        )
    )

    with pytest.raises(mi.ModelImportValidationError, match="sql attribute term"):
        mi.apply_import_model(document, replace=False)
    assert _database_id(target) is None


def test_an_import_spanning_many_batches_lands_whole(
    world, ontology, monkeypatch
) -> None:
    """Every phase crosses a batch boundary, and the import is the same import."""
    # The batch each store writes and deletes in.
    if graph_mode():
        from auto_ontology.store import cypher

        monkeypatch.setattr(cypher, "BATCH", 2)
    else:
        monkeypatch.setattr(session, "IN_QUERY_BATCH", 2)
        monkeypatch.setattr(mi, "_DELETE_BATCH", 1)
    target, document = _copy(world)

    first = mi.apply_import_model(document, replace=True)
    copied_table = get_schema_tables(target, "public")["id"].iloc[0]
    stale = [
        ontology.term(f"{target}-Stale{i}", represents=[copied_table]) for i in range(3)
    ]

    second = mi.apply_import_model(document, replace=True)

    assert first["created"]["columns"] == 3
    assert first["created"]["column_attributes"] == 1
    assert sum(second["created"].values()) == 0
    assert fetch_terms_by_ids(stale) == []
    imported = document.semantic_layer.terms[0].name
    assert [row["name"] for row in fetch_all_terms(search=imported)] == [imported]


# --------------------------------------------------------------------------
# replace
# --------------------------------------------------------------------------


def test_replace_drops_a_term_the_payload_omits(world, ontology) -> None:
    document = _document(world)
    stale = ontology.term(f"{world.prefix}-Stale", represents=[world.orders])

    mi.apply_import_model(document, replace=True)

    assert not _term_exists(stale)
    assert _term_exists(world.term)


def test_a_cross_database_term_stays_importable(world, ontology) -> None:
    """A scoped export must be importable on its own.

    A Term can be represented by tables in more than one database. `_scoped_ids`
    drops the out-of-scope ones at export, so the document only references
    tables it carries; the importer is *also* tolerant of ids it cannot resolve
    (`_remap_optional`), so a document produced elsewhere still imports.

    Belt and braces, and deliberately so: the export half keeps documents
    self-contained, the import half stops one bad reference aborting a whole
    import. Either alone leaves a gap — before both, such an export raised
    ModelImportValidationError and could not be imported anywhere.
    """
    outside = world.other_table()
    shared = ontology.term(f"{world.prefix}-Shared", represents=[world.orders, outside])

    document = _document(world)
    represents = {term.id: term.represents for term in document.semantic_layer.terms}
    assert represents[shared] == [world.orders], (
        "the export carries only the table this document also carries"
    )
    assert outside not in represents[shared], (
        "the out-of-scope table is dropped, so the document imports anywhere"
    )

    mi.apply_import_model(document, replace=True)

    linked = {
        pair["table_id"]
        for pair in fetch_term_table_pairs(term_ids=[shared])
        if pair["path"] == "REPRESENTS"
    }
    assert world.orders in linked, "the in-scope table is represented"


def test_replace_keeps_a_term_that_left_this_databases_scope(world, ontology) -> None:
    """A term representing a table outside the import is not `replace`'s to drop.

    The same all-or-nothing rule the reads and the reset apply: it belongs to
    that other database too.
    """
    outside = world.other_table()

    document = _document(world)

    # Created *after* the export, so the payload does not mention it at all.
    shared = ontology.term(f"{world.prefix}-Shared", represents=[world.orders, outside])

    mi.apply_import_model(document, replace=True)

    assert _term_exists(shared)


def test_replace_leaves_the_catalog_alone(world, ontology) -> None:
    """`replace` is about semantics; a table the payload omits is not deleted."""
    extra = ontology.table(world.schema, "untouched")
    document = _document(world)
    document.data_layer.databases[0].schemas[0].tables = [
        table
        for table in document.data_layer.databases[0].schemas[0].tables
        if table.name != "untouched"
    ]

    mi.apply_import_model(document, replace=True)

    assert fetch_node_properties_by_id(extra, "Table") is not None


def test_an_import_cannot_duplicate_a_term_name(world) -> None:
    """A constraint the graph did not have, and a behaviour change.

    `term` is `UNIQUE(name, source)`, so importing a document whose term shares
    a name with an existing one raises rather than creating a duplicate.

    Left to surface: the constraint describes a genuine ambiguity between two
    terms, and swallowing it would leave a duplicate no read can choose
    between.
    """
    _, document = _copy(world)
    # Same name as the term already in the store, but a foreign id.
    document.semantic_layer.terms[0].name = f"{world.prefix}-Order"

    # RonDB names its index, relate its node key (test_interchange_named_cases).
    with pytest.raises(Exception, match="uq_term_name_source|already exists|term_key"):
        mi.apply_import_model(document, replace=False)
