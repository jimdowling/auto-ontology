# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Adding and removing the ontology's sources.

A source is stored under the database name its connector reports, because
ingestion files the catalog under that name and chat routes SQL by it. Adding
one therefore connects to it once, which also proves the data source works
before anything is stored.

``ontology.yaml`` lists the sources a new system starts with. They are stored
only in a graph that never had a source: storing one records on the
``Ontology`` node, in the same write, that the store had one, so a source
removed on the Sources page stays removed.

Removing a source leaves its catalog for the reset job to delete, and marks
the ``Database`` node pending removal in the same write, so the removal is
recorded with the generation that accepts it and outlives the app's job
start, which is only a hint (plan D15). Attaching a source to the database
again clears the mark, and the reset job deletes only what is still marked.
"""

from __future__ import annotations

import logging
from typing import Any

from auto_ontology.connectors import hopsworks
from auto_ontology.connectors.registry import (
    create_connector,
    invalidate_connectors_cache,
)
from auto_ontology.dal import connections, settings
from auto_ontology.hopsworks.config import OntologyConfig
from auto_ontology.store import cypher, graph_schema

logger = logging.getLogger(__name__)

#: On a ``Database`` node whose source was removed and whose catalog is still
#: there: the operation that removed the source.
REMOVAL = "removal"


def as_api(source: dict[str, Any]) -> dict[str, Any]:
    """A stored source in the API's shape, keyed by data source ``name``."""
    return {
        "name": source["data_source"],
        "schemas": source.get("schemas") or [],
        "table_regex": source.get("table_regex"),
        "database_name": source.get("database_name"),
    }


def list_sources() -> list[dict[str, Any]]:
    return [as_api(source) for source in connections.list_connections()]


def find_source(name: str) -> dict[str, Any] | None:
    """The stored source reading data source ``name``, or ``None``."""
    return next((source for source in list_sources() if source["name"] == name), None)


def _source(
    name: str, schemas: list[str] | None, table_regex: str | None
) -> dict[str, Any]:
    return {"data_source": name, "schemas": schemas or [], "table_regex": table_regex}


def add_source(
    name: str, schemas: list[str] | None = None, table_regex: str | None = None
) -> dict[str, Any]:
    """Store data source ``name`` as a source, or update its filters.

    Raises ``ValueError`` for an invalid source or one of an unsupported type,
    and the connector's error when the data source cannot be reached.
    """
    database_name = probe_source(name, schemas, table_regex)
    stored = store_source(name, schemas, table_regex, database_name)
    invalidate_connectors_cache()
    return stored


def probe_source(
    name: str, schemas: list[str] | None = None, table_regex: str | None = None
) -> str:
    """Connect to data source ``name`` once; returns the database name its
    connector reports. Stores nothing and reads no store.

    Raises ``ValueError`` for an invalid source or one of an unsupported type,
    and the connector's error when the data source cannot be reached.
    """
    connector = create_connector(
        hopsworks.connection_string(_source(name, schemas, table_regex))
    )
    try:
        return connector.database_name
    finally:
        close = getattr(connector, "close", None)
        if close is not None:
            close()


def store_source(
    name: str,
    schemas: list[str] | None,
    table_regex: str | None,
    database_name: str,
) -> dict[str, Any]:
    """Store data source ``name``, whose connector reports ``database_name``
    (:func:`probe_source`), as a source, or update its filters, and record
    on the ``Ontology`` node that the store had a source. The caller drops
    the connector cache once that is visible.

    Raises ``ValueError`` when another source already reads that database.
    """
    source = _source(name, schemas, table_regex)
    clash = next(
        (
            stored
            for stored in list_sources()
            if stored["database_name"] == database_name and stored["name"] != name
        ),
        None,
    )
    if clash is not None:
        raise ValueError(
            f"data source {name!r} reads database {database_name!r}, which "
            f"source {clash['name']!r} already reads"
        )
    connections.insert_connection(connection=source, database_name=database_name)
    cypher.write(
        f"MATCH (d:Database {{name: $name}}) WHERE d.{REMOVAL} IS NOT NULL\n"
        + cypher.changing("d", f"REMOVE d.{REMOVAL}"),
        name=database_name,
    )
    cypher.write(
        f"MATCH (o:Ontology {{id: $id}}) SET o.{graph_schema.SOURCES_SEEDED} = true",
        id=graph_schema.ONTOLOGY_ID,
    )
    return as_api({**source, "database_name": database_name})


def remove_source(name: str) -> str | None:
    """Detach source ``name`` and mark its database pending removal; returns
    the database name, or ``None`` when no source reads that data source. The
    catalog stays until the reset job removes it (:func:`pending_removals`)."""
    source = find_source(name)
    if source is None:
        return None
    connections.clear_connection(database_name=source["database_name"])
    cypher.write(
        "MATCH (d:Database {name: $name})\n"
        + cypher.changing("d", f"SET d.{REMOVAL} = $prov.gen"),
        name=source["database_name"],
    )
    invalidate_connectors_cache()
    return source["database_name"]


def pending_removals() -> list[dict[str, str]]:
    """The databases whose catalog the reset job is to delete, as ``{name,
    removal}`` by name: the source was removed, by the operation
    ``removal``, and no source reads the database again. Read in the bound
    graph, so a job sees what its candidate holds."""
    return cypher.read(
        f"MATCH (d:Database) WHERE d.{REMOVAL} IS NOT NULL AND d.connection IS NULL\n"
        f"RETURN d.name AS name, d.{REMOVAL} AS removal\n"
        "ORDER BY name"
    )


#: The configuration key in RonDB that recorded the seeding before the graph
#: did; read for the systems seeded then.
SOURCES_SEEDED = "sources_seeded"


def _seeded() -> bool:
    found = cypher.read(
        f"MATCH (o:Ontology {{id: $id}}) RETURN o.{graph_schema.SOURCES_SEEDED} AS seeded",
        id=graph_schema.ONTOLOGY_ID,
    )
    if found and found[0]["seeded"]:
        return True
    return settings.get_configuration(SOURCES_SEEDED) is not None


def seed_sources(config: OntologyConfig) -> tuple[list[str], list[str]]:
    """Store ``ontology.yaml``'s sources in a store that has never had one;
    returns the names stored and the names that could not be added, each
    logged.

    Each source stored records in the bound graph that the store had one
    (:func:`store_source`), so the record is accepted with the publication
    that carries the sources, and a run whose publication fails seeds again.
    A run that adds none leaves the store unseeded, so a source that did not
    exist yet is tried again by the next ingest.
    """
    if _seeded():
        return [], []
    added: list[str] = []
    rejected: list[str] = []
    for source in config.sources:
        try:
            add_source(source.name, list(source.schemas), source.table_regex)
        except Exception:
            logger.exception("Could not add source %r from ontology.yaml", source.name)
            rejected.append(source.name)
            continue
        added.append(source.name)
    return added, rejected
