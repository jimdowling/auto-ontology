# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Write an extracted catalog into the store, diffing against what is there.

The storage-agnostic steps it calls (``parse_df``, ``add_schema``,
``populate_queries`` and the diff) import their store functions from
``auto_ontology.catalog.store`` and hand work to thread pools without the
graph binding. Until those imports are switched to this package and their
submissions wrapped in ``carry()``, this module only works where both have
been arranged from outside, as the tests of this package do.
"""

import logging
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from typing import Any

import pandas as pd

from auto_ontology.catalog.model.schema import Schema
from auto_ontology.catalog.parsers import schemas_parser
from auto_ontology.catalog.services.schema import add_schema
from auto_ontology.catalog.sql_parse import populate_queries
from auto_ontology.dal_graph.catalog.store.db import (
    db_exists,
    delete_schema,
    update_diff_from_existing_schema,
    update_node_property,
)
from auto_ontology.dal_graph.catalog.store.indexes import add_indices
from auto_ontology.dal_graph.catalog.store.schemas import (
    add_fks,
    add_pks,
    delete_old_fks,
    get_schemas_ids_and_names,
    reset_pks,
)
from auto_ontology.store.context import carry, graph_transaction

logger = logging.getLogger(__name__)


def populate_tabular_data(
    data: dict[str, Any], num_workers: int, dialect: str
) -> dict[str, Schema]:
    """Write one database's extracted catalog and return its schemas by
    lowered name; ``{}`` when the source has no table.

    *data* holds ``tables``, ``columns`` and ``database_name``, and optionally
    ``fks``, ``pks`` and ``queries``.
    """
    logger.info("Using Dialect: " + dialect)

    add_indices()

    tables_df = data["tables"]
    columns_df = data["columns"]

    if tables_df is None or tables_df.empty:
        logger.warning("No tables found in source database; skipping graph population.")
        return {}

    database = data["database_name"]
    logger.info(f"Started parsing db {database}.")

    all_schemas = populate_db(tables_df, columns_df, database, num_workers)

    if "fks" in data:
        populate_fks(fks=data["fks"], database_name=database)

    if "pks" in data:
        populate_pks(pks=data["pks"], database_name=database)

    if "queries" in data:
        populate_queries(all_schemas, data["queries"], num_workers, [dialect])

    return all_schemas


def populate_db(
    tables_df: pd.DataFrame, columns_df: pd.DataFrame, database: str, num_workers: int
) -> dict[str, Schema]:
    """Write the schemas, tables and columns of *database*.

    A database not stored yet, or stored without a schema, is loaded whole. A
    stored one is diffed schema by schema: new schemas added, schemas the
    source lost deleted, the rest updated. ``pulled`` is stamped at the end.
    """
    schemas, db_node = schemas_parser.parse_df(
        tables_df, columns_df, database_name=database
    )
    existing_db_id, loaded = db_exists(db_node)

    latest_timestamp = datetime.now(timezone.utc).replace(microsecond=0)

    if existing_db_id is None or not loaded:
        if existing_db_id is not None:
            db_node.replace_id(existing_db_id)

        before_adding_schemas = time.time()
        for schema_name, schema in schemas.items():
            add_schema(schema, latest_timestamp, num_workers)
            logger.info(f"Added schema {schema_name} to db.")

        update_node_property("db", str(db_node.get_id()), {"pulled": latest_timestamp})

        logger.info(f"Time took to add schemas:{time.time() - before_adding_schemas}")
        return schemas

    before_adding_schema = time.time()
    existing_schemas = get_schemas_ids_and_names(existing_db_id)
    existing_schema_names = [s["schema_name"].lower() for s in existing_schemas]
    new_schemas = schemas.keys()
    schemas_to_add = [
        schema[1]
        for schema in schemas.items()
        if schema[0] in (set(new_schemas) - set(existing_schema_names))
    ]
    for schema in schemas_to_add:
        schema.get_db_node().replace_id(existing_db_id)
        add_schema(schema, latest_timestamp, num_workers)
        logger.info(f"Added schema {schema.get_schema_name()} to db.")

    schemas_to_update = [
        schema[1]
        for schema in schemas.items()
        if schema[0]
        in (set(new_schemas) - (set(new_schemas) - set(existing_schema_names)))
    ]
    for schema in schemas_to_update:
        schema.get_db_node().replace_id(existing_db_id)
    with ThreadPoolExecutor(num_workers) as executor:
        # list() is load-bearing: an exception raised in a worker is re-raised
        # only when its result is consumed.
        list(
            executor.map(
                carry(lambda schema: _update_schema(schema, latest_timestamp)),
                schemas_to_update,
            )
        )

    schemas_to_delete = [
        schema_name.lower()
        for schema_name in existing_schema_names
        if schema_name.lower() in (set(existing_schema_names) - set(new_schemas))
    ]
    schemas_ids_to_delete = [
        s["schema_id"]
        for s in existing_schemas
        if s["schema_name"].lower() in schemas_to_delete
    ]
    schemas_props_to_delete = [
        {"id": s["schema_id"], "name": s["schema_name"]}
        for s in existing_schemas
        if s["schema_name"].lower() in schemas_to_delete
    ]
    logger.info(f"Deleting schemas: {[s['name'] for s in schemas_props_to_delete]}")
    for schema_id in schemas_ids_to_delete:
        delete_schema(schema_id)

    logger.info(f"Time took to update schemas:{time.time() - before_adding_schema}")

    update_node_property("db", existing_db_id, {"pulled": latest_timestamp})
    return schemas


def populate_fks(fks: pd.DataFrame | None, database_name: str) -> None:
    """Record the source's foreign keys and drop the ones it no longer has,
    as one unit."""
    logger.info("Adding FKs.")
    last_seen = datetime.now(timezone.utc)
    with graph_transaction():
        add_fks(fks, last_seen, database_name)
        delete_old_fks(last_seen, database_name)


def populate_pks(pks: pd.DataFrame | None, database_name: str) -> None:
    """Replace every table's primary key in *database_name*, as one unit: a
    failure in between would leave every table without one."""
    logger.info("Adding PKs.")
    with graph_transaction():
        reset_pks(database_name)
        add_pks(pks, database_name)


def _update_schema(schema: Schema, latest_timestamp: datetime) -> None:
    update_diff_from_existing_schema(schema, latest_timestamp)
    logger.info(f"Updated schema {schema.get_schema_name()} to db.")
