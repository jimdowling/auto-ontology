# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read the catalog back, in the vocabulary of the catalog.

Ingestion tests assert on what the catalog *contains*, and this answers that in
terms of databases, schemas, tables and columns, through the public reads of
the data-access layer, so a test reads as a statement about the catalog and
runs on whichever store the layer is on.
"""

from __future__ import annotations

from typing import Any

from auto_ontology.dal import attributes, datasources, reset


def wipe(database_name: str) -> None:
    """Remove a database and everything under it."""
    reset.delete_data_layer(database_name)


def _tables_of(database_name: str) -> list[dict[str, Any]]:
    return [
        table
        for schema_id in datasources.fetch_schema_ids_for_database(database_name)
        for table in datasources.fetch_tables_for_schema(schema_id)
    ]


def tables(database_name: str) -> set[str]:
    return {table["name"] for table in _tables_of(database_name)}


def _columns_of(database_name: str, table: str | None = None) -> list[dict[str, Any]]:
    found = []
    for row in _tables_of(database_name):
        if table is not None and row["name"] != table:
            continue
        nested = datasources.fetch_columns_for_table(row["id"])
        found.extend(nested["columns"] if nested else [])
    return found


def columns(database_name: str, table: str) -> set[str]:
    return {column["column_name"] for column in _columns_of(database_name, table)}


def column_property(database_name: str, table: str, column: str, prop: str) -> Any:
    """One column property: ``id``, ``ordinal_position``, ``data_type``,
    ``description``, ``description_certified`` or ``sample_values``."""
    for row in _columns_of(database_name, table):
        if row["column_name"] == column:
            return row[prop]
    return None


def entity_counts(database_name: str) -> dict[str, int]:
    """How many of each catalog entity a database holds.

    A duplicate-creating bug preserves every *name*, so counts are what a no-op
    re-ingest has to be checked against.
    """
    return {
        "Schema": len(datasources.fetch_schema_ids_for_database(database_name)),
        "Table": len(_tables_of(database_name)),
        "Column": len(_columns_of(database_name)),
    }


def foreign_keys(database_name: str) -> set[tuple[str, str]]:
    """``(source column name, target column name)`` for each foreign key.

    Read from the work list of foreign-key resolution, which lists every
    declared key of a column that has no attribute yet: all of them, in a
    catalog compilation has not reached.
    """
    names = {row["id"]: row["column_name"] for row in _columns_of(database_name)}
    return {
        (row["name"], names[row["fk_target_col_id"]])
        for row in attributes.find_unlinked_fk_columns(database_name)
        if row["fk_target_col_id"] is not None
    }
