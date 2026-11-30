# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Regressions for defects found in review of the Postgres migration.

Each of these was silent: nothing raised, nothing failed, and the wrong value
was a plausible one. They are pinned here because the code paths that produce
them are not otherwise exercised end to end.
"""

from __future__ import annotations

import uuid

import pytest

from auto_ontology.catalog.constants import Props
from auto_ontology.catalog.model.node import CatalogNode
from auto_ontology.catalog.store import registry
from auto_ontology.catalog.store.queries import add_query
from auto_ontology.catalog.store.rows import resolve_id, upsert_row
from auto_ontology.catalog.store.schemas import get_schema_tables
from auto_ontology.dal.datasources import fetch_columns_for_table
from auto_ontology.dal.reset import delete_data_layer
from auto_ontology.dal.term_families import fetch_family_edges
from auto_ontology.dal.tests.builders import Ontology


@pytest.fixture
def db_name(ontology: Ontology) -> str:
    """A database name of this test's, deleted with its ontology."""
    name = f"rg-{uuid.uuid4().hex[:8]}"
    ontology.adopt_database(name)
    return name


def test_a_conflicting_upsert_does_not_rewrite_the_primary_key(db_name) -> None:
    """The conflict's update set must never contain ``id``.

    It did. Two ingests racing on the same natural key re-keyed the existing
    row to the loser's UUID, so every id the winner was holding — already
    written into child rows and returned to callers — pointed at nothing.

    The loser is a Table matched on a fresh id the store has never seen, so
    ``resolve_id`` misses and the write goes to the insert, where it collides
    with the winner's ``(schema_id, name)``.
    """
    db = upsert_row("Database", {"name": db_name}, {"name": db_name})
    schema = upsert_row("Schema", {"name": "s"}, {"name": "s"}, parent_id=db)
    winner = upsert_row(
        "Table", {"name": "orders"}, {"name": "orders"}, parent_id=schema
    )
    loser_id = str(uuid.uuid4())

    returned = upsert_row(
        "Table",
        {"id": loser_id},
        {"id": loser_id, "name": "orders", "table_type": "base table"},
        parent_id=schema,
    )

    assert returned == winner
    assert list(get_schema_tables(db_name, "s")["id"]) == [winner]
    table = fetch_columns_for_table(winner)
    assert table is not None and table["table_type"] == "base table"


def test_a_statement_is_matched_by_its_hash(db_name) -> None:
    """``sql_query`` is unique on ``sql_hash``; a repeat must find the first row.

    The statement reads no table, so on the SQL leg it outlives the test: only
    a whole-store reset sweeps it, and its text is the test's own.
    """
    statement = f"SELECT 3 -- {db_name}"
    first = upsert_row(
        "Sql", {"sql_full_query": statement}, {"sql_full_query": statement}
    )
    again = upsert_row(
        "Sql",
        {"sql_full_query": statement},
        {"id": str(uuid.uuid4()), "sql_full_query": statement},
    )
    assert again == first
    assert resolve_id("Sql", {"sql_full_query": statement}) == first


def test_upsert_row_never_offers_id_for_update() -> None:
    """Guards the rule itself, not just one entity's behaviour."""
    for label in ("Database", "Schema", "Table", "Column", "Sql"):
        spec = registry.entity_spec(label)
        values = registry.projected(
            label, {"id": "x", "name": "n", "sql_full_query": "SELECT 1"}
        )
        skip = (
            set(spec.natural_key)
            | {spec.parent_column if p == "parent" else p for p in spec.natural_key}
            | {"id"}
        )
        assert "id" not in {k for k in values if k not in skip}, label


def _shop(ontology: Ontology, db_name: str) -> dict[str, str]:
    """``orders.customer_id`` and ``customers.id`` in *db_name*: the ids of
    both tables and both columns, by ``table`` and ``table.column``."""
    schema = ontology.schema(ontology.database(db_name), "s")
    orders = ontology.table(schema, "orders", columns=("customer_id",))
    customers = ontology.table(schema, "customers", columns=("id",))
    return {
        "orders": orders,
        "customers": customers,
        "orders.customer_id": ontology.column_of(orders, "customer_id"),
        "customers.id": ontology.column_of(customers, "id"),
    }


def _node(node_id: str, label: str = "Column") -> CatalogNode:
    return CatalogNode("c", label=label, props={"id": node_id}, existing_id=node_id)


def _read_by(statement: str, table_id: str) -> None:
    """Record that *statement* reads the table, as query ingestion does."""
    sql = CatalogNode(
        "q",
        label="Sql",
        props={"sql_full_query": statement},
        match_props={"sql_full_query": statement},
    )
    add_query([(sql, _node(table_id, "Table"), {Props.SQL_ID: sql.get_id()})])


def _sql_joins(db_name: str) -> set[tuple[str, str]]:
    """``(source column, target column)`` of the observed joins the family
    edges of *db_name* keep."""
    return {
        (edge["source_column"], edge["target_column"])
        for edge in fetch_family_edges(db_name)
        if edge["origin"] == "sql"
    }


def test_a_join_link_records_its_reference(db_name, ontology: Ontology) -> None:
    """``refs`` is the point of the table and was never written.

    ``sql_parse`` emitted ``join_refs`` while the link spec declared ``refs``,
    so the payload was always empty, every write kept the existing row, and
    the column stayed empty forever.
    """
    shop = _shop(ontology, db_name)
    left, right = shop["orders.customer_id"], shop["customers.id"]

    add_query(
        [(_node(left), _node(right), {Props.JOIN: True, "refs": ["sql-1|a = b"]})]
    )

    # An observed join with no reference is no join: the family edges, its
    # one reader, keep it only for a statement it names.
    assert _sql_joins(db_name) == {("customer_id", "id")}


def test_repeated_joins_accumulate(db_name, ontology: Ontology) -> None:
    """The whole reason ``refs`` is a list rather than a column.

    The first statement is a SqlAttribute's, which never vouches for a join
    (``fetch_family_edges``), so the join stays only while the second one's
    reference survives the third write. That the third write does not repeat
    the first reference is read by nothing public.
    """
    shop = _shop(ontology, db_name)
    left, right = shop["orders.customer_id"], shop["customers.id"]
    owned = f"SELECT customer_id FROM orders -- {db_name}"
    ontology.sql_attribute(f"{db_name}-attr", expression=owned, tables=[shop["orders"]])
    owned_id = resolve_id("Sql", {"sql_full_query": owned})

    for ref in (f"{owned_id}|a = b", "sql-2|a = b", f"{owned_id}|a = b"):
        add_query([(_node(left), _node(right), {Props.JOIN: True, "refs": [ref]})])

    assert _sql_joins(db_name) == {("customer_id", "id")}


def test_a_reset_takes_the_statements_with_it(db_name, ontology: Ontology) -> None:
    """``sql_query`` has no foreign key into the catalog, so nothing cascades.

    Left behind, the rows are invisible but not inert: dedup matches on
    ``sql_hash``, so the next ingest merges into the stale row and
    ``total_counter`` accumulates across resets.
    """
    statement = f"SELECT 1 -- {db_name}"
    _read_by(statement, _shop(ontology, db_name)["orders"])
    assert resolve_id("Sql", {"sql_full_query": statement})

    delete_data_layer(db_name)

    assert resolve_id("Sql", {"sql_full_query": statement}) is None


def test_a_statement_owned_by_an_attribute_survives_the_sweep(
    db_name, ontology: Ontology
) -> None:
    """The sweep must not reach the semantic tier.

    A SqlAttribute's statement loses its catalog links with the database, so a
    sweep keyed on the catalog links alone would delete it on every
    data-layer reset.
    """
    orders = _shop(ontology, db_name)["orders"]
    statement = f"SELECT 2 -- {db_name}"
    ontology.sql_attribute(f"{db_name}-attr", expression=statement, tables=[orders])
    sql_id = resolve_id("Sql", {"sql_full_query": statement})

    delete_data_layer(db_name)

    assert resolve_id("Sql", {"sql_full_query": statement}) == sql_id, (
        "a statement owned by a SqlAttribute must survive"
    )
