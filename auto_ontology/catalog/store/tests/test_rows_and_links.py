# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The generic node/edge layer the rest of the catalog write path sits on.

Tested directly rather than through the ingest, because this is the
foundation, and it needs to be right before anything is built on it.

The cases that matter are the ones where the property-graph assumption and the
relational schema disagree: ``CONTAINS`` being a parent column rather than a
row, and the parser's id winning on match so ids stay stable across re-ingests.

Needs a store and skips without one; see :mod:`auto_ontology.conftest`.
"""

from __future__ import annotations

import uuid

import pytest

from auto_ontology.catalog.constants import Edges, Labels, Props
from auto_ontology.catalog.model.node import CatalogNode
from auto_ontology.catalog.store import queries as pg_queries
from auto_ontology.catalog.store import registry
from auto_ontology.catalog.store.rows import resolve_id, upsert_row
from auto_ontology.catalog.store.schemas import (
    get_schema_columns,
    get_schemas_ids_and_names,
)
from auto_ontology.dal.datasources import (
    fetch_columns_for_table,
    fetch_databases,
    fetch_table_by_id,
)
from auto_ontology.dal.reset import delete_data_layer
from auto_ontology.dal.tests.builders import Ontology


def _db_name(ontology: Ontology) -> str:
    """A database name of this test's, deleted with its ontology."""
    name = f"t-{uuid.uuid4().hex[:10]}"
    ontology.adopt_database(name)
    return name


def _node(label, props, match):
    return CatalogNode(
        name=props.get("name", ""), label=label, props=props, match_props=match
    )


def _databases_named(name: str) -> list[dict]:
    """The databases called *name* that hold a schema, the ones
    ``fetch_databases`` lists."""
    return [row for row in fetch_databases() if row["name"] == name]


def _statement_links(table_id: str) -> int:
    """How many statement-to-table links reach *table_id*."""
    frame = pg_queries.load_sqls_to_tables()
    return sum(list(tables).count(table_id) for tables in frame["tbls"])


# --------------------------------------------------------------------------
# Node upserts
# --------------------------------------------------------------------------


def test_insert_then_match_returns_the_same_row(ontology: Ontology) -> None:
    name = _db_name(ontology)
    first = upsert_row(Labels.DB, {"name": name}, {"name": name})
    second = upsert_row(Labels.DB, {"name": name}, {"name": name})
    assert first == second

    _schema(name, first, "shop")
    rows = _databases_named(name)
    assert len(rows) == 1, "the natural key did not dedupe"


def test_stored_id_survives_a_match_with_a_different_incoming_id(
    ontology: Ontology,
) -> None:
    """Deliberately never overwrites a stored id — see rows.upsert_row.

    An incoming id must not overwrite the matched
    node's id with the parser's. Harmless in a property graph, where
    relationships bind to internal nodes; here ``id`` is the primary key and
    other rows reference it, so overwriting violates their foreign keys.

    Nothing is lost: the parser resolves ids out of the store before writing,
    so for Table and Column the incoming id already *is* the stored one.
    """
    name = _db_name(ontology)
    original = upsert_row(Labels.DB, {"name": name}, {"name": name})

    returned = upsert_row(
        Labels.DB, {"name": name}, {"name": name, "id": str(uuid.uuid4())}
    )

    assert returned == original
    _schema(name, original, "shop")
    rows = _databases_named(name)
    assert len(rows) == 1
    assert rows[0]["id"] == original


def test_referencing_rows_survive_a_reingest(ontology: Ontology) -> None:
    """The reason the id is not overwritten, stated as a test."""
    name = _db_name(ontology)
    table_id, _ = _column(name, "customer", "customer_id")
    statement = "SELECT customer_id FROM customer"

    def write_sql_edge():
        sql_node = _node(
            Labels.SQL, {"sql_full_query": statement}, {"sql_full_query": statement}
        )
        table = _node(Labels.TABLE, {"id": table_id}, {"id": table_id})
        pg_queries.add_query([(sql_node, table, {Props.SQL_ID: "sql-1"})])

    write_sql_edge()
    write_sql_edge()

    assert _statement_links(table_id) == 1


def test_unknown_properties_are_dropped_not_rejected(ontology: Ontology) -> None:
    """Unknown keys are dropped; refusing them would fail live ingests."""
    name = _db_name(ontology)
    node_id = upsert_row(
        Labels.DB,
        {"name": name},
        {"name": name, "not_a_column": "ignored", "another": 5},
    )
    assert node_id


def test_unknown_label_raises_rather_than_silently_dropping() -> None:
    """A dropped node is a missing catalog entry discovered much later."""
    with pytest.raises(registry.UnknownLabel):
        upsert_row("NotALabel", {"name": "x"}, {"name": "x"})


def test_resolve_id_returns_none_for_absent_node(ontology: Ontology) -> None:
    assert resolve_id(Labels.DB, {"name": _db_name(ontology)}) is None


# --------------------------------------------------------------------------
# CONTAINS is a parent column, not a row
#
# Exercised through upsert_row's parent_id, which is the primitive the
# hierarchy writers use. The parent link never reaches add_query:
# add_schemas_edge_batch and merge_schema_edges write it directly, because it
# is the one relationship carried by a column rather than a row.
# --------------------------------------------------------------------------


def _database(name: str) -> str:
    return upsert_row(Labels.DB, {"name": name}, {"name": name})


def _schema(db_name: str, db_id: str, schema_name: str) -> str:
    return upsert_row(
        Labels.SCHEMA,
        {"database_name": db_name, "name": schema_name},
        {"name": schema_name},
        parent_id=db_id,
    )


def test_parent_id_lands_in_the_child_column(ontology: Ontology) -> None:
    name = _db_name(ontology)
    db_id = _database(name)
    schema_id = _schema(name, db_id, "shop")

    rows = get_schemas_ids_and_names(database_id=db_id)
    assert rows == [{"schema_name": "shop", "schema_id": schema_id}]


def test_same_schema_name_in_two_databases_stays_separate(ontology: Ontology) -> None:
    """``Schema`` is unique *within* a database, not globally.

    A natural key that forgot the parent would collapse ``public`` from every
    connected database into a single row.
    """
    names = [_db_name(ontology) for _ in range(2)]
    for name in names:
        _schema(name, _database(name), "public")

    # Scoped to this test's own databases: a real ingest into the same database
    # also creates a `public` schema, and a global count would pick it up.
    rows = {
        row["schema_id"]
        for name in names
        for row in get_schemas_ids_and_names(database_name=name)
        if row["schema_name"] == "public"
    }
    assert len(rows) == 2, "schemas from different databases were merged"


def test_parent_link_is_idempotent(ontology: Ontology) -> None:
    name = _db_name(ontology)
    db_id = _database(name)
    first = _schema(name, db_id, "shop")
    second = _schema(name, db_id, "shop")

    assert first == second
    rows = get_schemas_ids_and_names(database_id=db_id)
    assert len(rows) == 1


def _column(db_name: str, table_name: str, column_name: str) -> tuple[str, str]:
    db_id = _database(db_name)
    schema_id = _schema(db_name, db_id, "shop")
    table_id = str(uuid.uuid4())
    upsert_row(
        Labels.TABLE,
        {"id": table_id},
        {"name": table_name, "id": table_id},
        parent_id=schema_id,
    )
    column_id = str(uuid.uuid4())
    upsert_row(
        Labels.COLUMN,
        {"id": column_id},
        {"name": column_name, "id": column_id},
        parent_id=table_id,
    )
    return table_id, column_id


def test_full_hierarchy_hangs_together(ontology: Ontology) -> None:
    name = _db_name(ontology)
    _table_id, column_id = _column(name, "customer", "customer_id")

    rows = get_schema_columns(name, "shop")
    assert list(rows["id"]) == [column_id]


# --------------------------------------------------------------------------
# Real links, in the shape add_query actually receives
# --------------------------------------------------------------------------


def test_sql_edge_becomes_a_row(ontology: Ontology) -> None:
    """``Sql`` → ``Table``: the shape ``sql_parse`` hands to ``add_query``."""
    name = _db_name(ontology)
    table_id, _ = _column(name, "customer", "customer_id")

    statement = "SELECT customer_id FROM customer"
    sql_node = _node(
        Labels.SQL, {"sql_full_query": statement}, {"sql_full_query": statement}
    )
    table = _node(Labels.TABLE, {"id": table_id}, {"id": table_id})

    pg_queries.add_query([(sql_node, table, {Props.SQL_ID: "sql-1"})])

    assert _statement_links(table_id) == 1


def test_repeated_sql_link_does_not_duplicate(ontology: Ontology) -> None:
    name = _db_name(ontology)
    table_id, _ = _column(name, "customer", "customer_id")
    statement = "SELECT customer_id FROM customer"
    sql_node = _node(
        Labels.SQL, {"sql_full_query": statement}, {"sql_full_query": statement}
    )
    table = _node(Labels.TABLE, {"id": table_id}, {"id": table_id})
    link = (sql_node, table, {Props.SQL_ID: "sql-1"})

    pg_queries.add_query([link, link])

    assert _statement_links(table_id) == 1


def test_unknown_link_shape_raises() -> None:
    with pytest.raises(registry.UnknownLink):
        registry.link_spec(Edges.FOREIGN_KEY, Labels.DB, Labels.SCHEMA)


# --------------------------------------------------------------------------
# Deletes
# --------------------------------------------------------------------------


def test_delete_cascades_to_children(ontology: Ontology) -> None:
    """Deleting a database takes its tables and their columns with it."""
    name = _db_name(ontology)
    table_id, _column_id = _column(name, "customer", "customer_id")

    delete_data_layer(name)

    assert resolve_id(Labels.DB, {"name": name}) is None
    assert fetch_table_by_id(table_id) is None
    assert fetch_columns_for_table(table_id) is None
