# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A composite primary key is stored in key order, whatever order its rows arrive in."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pandas as pd

from auto_ontology.catalog.write import populate_pks
from auto_ontology.connectors.sqlite import SQLiteDatabase
from auto_ontology.dal.datasources import fetch_table_by_id
from auto_ontology.dal.tests.builders import Ontology

_PK_COLUMNS = ["table_schema", "table_name", "column_name", "ordinal_position"]


def _tables(ontology: Ontology, schema: str, *names: str) -> tuple[str, dict[str, str]]:
    """The database's name, and the ids of its tables *names* in *schema*."""
    db_name = f"pk-{ontology.prefix}"
    schema_id = ontology.schema(ontology.database(db_name), schema)
    return db_name, {name: ontology.table(schema_id, name) for name in names}


def _stored_pk(table_id: str) -> list[str] | None:
    table = fetch_table_by_id(table_id)
    assert table is not None
    return table["pk"]


def test_a_key_listed_alphabetically_is_stored_in_key_order(ontology: Ontology) -> None:
    """Snowflake's ``SHOW PRIMARY KEYS`` lists a table's key columns by name.

    These are the rows it returned for TPC-H, whose ``LINEITEM`` is keyed
    ``(L_ORDERKEY, L_LINENUMBER)``. ``PARTSUPP``'s key happens to be in
    alphabetical order already.
    """
    db_name, ids = _tables(ontology, "TPCH_SF1", "LINEITEM", "PARTSUPP")
    pks = pd.DataFrame(
        [
            ("TPCH_SF1", "LINEITEM", "L_LINENUMBER", 2),
            ("TPCH_SF1", "LINEITEM", "L_ORDERKEY", 1),
            ("TPCH_SF1", "PARTSUPP", "PS_PARTKEY", 1),
            ("TPCH_SF1", "PARTSUPP", "PS_SUPPKEY", 2),
        ],
        columns=_PK_COLUMNS,
    )

    populate_pks(pks, db_name)

    assert _stored_pk(ids["LINEITEM"]) == ["L_ORDERKEY", "L_LINENUMBER"]
    assert _stored_pk(ids["PARTSUPP"]) == ["PS_PARTKEY", "PS_SUPPKEY"]


def test_a_sqlite_key_declared_out_of_column_order_is_stored_in_key_order(
    ontology: Ontology, tmp_path: Path
) -> None:
    """SQLite reports a table's key columns in the table's column order."""
    path = tmp_path / "shop.sqlite"
    conn = sqlite3.connect(path)
    conn.execute(
        "CREATE TABLE line (item_id INTEGER, order_id INTEGER, "
        "PRIMARY KEY (order_id, item_id))"
    )
    conn.commit()
    conn.close()
    db_name, ids = _tables(ontology, "main", "line")

    populate_pks(SQLiteDatabase(f"sqlite:///{path}").get_pks(), db_name)

    assert _stored_pk(ids["line"]) == ["order_id", "item_id"]


def test_rows_without_a_position_keep_the_order_they_arrived_in(
    ontology: Ontology,
) -> None:
    db_name, ids = _tables(ontology, "s", "orders")
    pks = pd.DataFrame(
        [("s", "orders", "region"), ("s", "orders", "id")],
        columns=_PK_COLUMNS[:3],
    )

    populate_pks(pks, db_name)

    assert _stored_pk(ids["orders"]) == ["region", "id"]
