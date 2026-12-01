# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The ontology's sources on the relate store: the Hopsworks data sources its
catalog is read from.

A source is the ``connection`` property of its ``Database`` node, so the
source and the catalog database are one node and cannot drift apart; the
database name is the source's identity. ``connection`` holds, as JSON text::

    {"data_source": <Hopsworks data source name>,
     "schemas": [<schema to ingest>, ...],   # empty: every schema
     "table_regex": <regex a table name must match> | None}

and never credentials: a connector reads those from the data source with the
caller's Hopsworks identity when it is built.

A source is a fact a person establishes, on the Sources page, or that
``ontology.yaml`` lists for a new system. The writes here stamp what the
binding and its :func:`~auto_ontology.store.provenance.source` block say:
a person's request, or the seeding's block around them.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

from auto_ontology.catalog.table_filter import compile_pattern
from auto_ontology.store import cypher, graph_schema

SOURCE_KEYS = frozenset({"data_source", "schemas", "table_regex"})

_MODEL = graph_schema.node(graph_schema.DATABASE)
_connection = _MODEL.property("connection").decode


def _source(raw: Mapping[str, Any]) -> dict[str, Any]:
    """*raw* as a stored source. Raises ``ValueError`` on any other key, which
    is what keeps a host, user or password off the node."""
    unknown = set(raw) - SOURCE_KEYS
    if unknown:
        raise ValueError(
            f"a source holds only {sorted(SOURCE_KEYS)}, not {sorted(unknown)}: "
            "credentials come from the Hopsworks data source"
        )
    data_source = raw.get("data_source")
    if not isinstance(data_source, str) or not data_source.strip():
        raise ValueError("a source needs the name of a Hopsworks data source")
    schemas = raw.get("schemas") or []
    if not isinstance(schemas, list) or not all(
        isinstance(name, str) for name in schemas
    ):
        raise ValueError("a source's schemas are a list of schema names")
    table_regex = raw.get("table_regex") or None
    compile_pattern(table_regex, field="table_regex")
    return {
        "data_source": data_source.strip(),
        "schemas": [name.strip() for name in schemas if name.strip()],
        "table_regex": table_regex,
    }


def list_connections() -> list[dict[str, Any]]:
    """Every source, ordered by database name.

    Each is the stored ``{"data_source", "schemas", "table_regex"}`` plus
    ``database_name``. A database with no source, such as one a model import
    created, is skipped.
    """
    return [
        {**_connection(row["connection"]), "database_name": row["name"]}
        for row in cypher.read(
            "MATCH (d:Database) WHERE d.connection IS NOT NULL\n"
            "RETURN d.name AS name, d.connection AS connection\n"
            "ORDER BY name"
        )
    ]


def insert_connection(
    *,
    connection: str | Mapping[str, Any],
    database_name: str,
) -> dict[str, Any]:
    """Set the source of a catalog database, creating the ``Database`` node if
    needed, and return the node's row.

    Creating it matters: a source is normally configured *before* anything is
    ingested, so there is usually no database to attach to yet. *connection*
    is the source as a mapping or its JSON text. Raises ``ValueError`` when it
    is not a valid source (see the module docstring), before anything is
    written. Setting the source a database already has changes nothing, its
    provenance included.
    """
    raw = json.loads(connection) if isinstance(connection, str) else connection
    if not isinstance(raw, Mapping):
        raise ValueError("a source is a JSON object")
    source = _source(raw)
    database_id = cypher.merge_node(
        _MODEL,
        {"name": database_name, "connection": source},
        on_match={"connection": source},
    )
    rows = cypher.read(
        "MATCH (d:Database {id: $id}) RETURN properties(d) AS p", id=database_id
    )
    return _MODEL.row(rows[0]["p"])


def clear_connection(*, database_name: str) -> None:
    """Detach the source from the catalog database.

    The counterpart to :func:`insert_connection`, and the write that makes a
    database stop being a source. The ``Database`` node stays, with the
    catalog under it: tearing that down is a reset's job. A database that
    does not exist, or has no source, is left as it is.
    """
    cypher.write(
        "MATCH (d:Database {name: $name})\n"
        + cypher.changing("d", "REMOVE d.connection"),
        name=database_name,
    )


def verify_connectivity() -> None:
    """Probe the graph bound to the calling context with the cheapest read
    there is.

    Backs the health endpoint, so it fails rather than report healthy: raises
    :class:`~auto_ontology.store.context.GraphNotBoundError` when the caller
    bound no graph, and relate's error when the bound store does not answer.
    RonDB, which still holds the operational tables, is not probed here.
    """
    rows = cypher.read("RETURN 1 AS ok")
    if not rows or rows[0]["ok"] != 1:
        raise RuntimeError("the graph answered a probe with nothing")
