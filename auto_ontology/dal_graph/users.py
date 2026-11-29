# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Zone scoping: which catalog a set of zones lets you see.

This is the access-control boundary: a mistake shows up as one user seeing
another's data. A zone covers what it has a ``ZONE_OF`` relationship to: a
database, a schema or a table.

``resolve_table_filter`` of ``auto_ontology.dal.users`` returns a SQL
predicate and has no counterpart here. Nothing but its own tests calls it; a
read scoped to zones takes ``table_ids`` from
:func:`resolve_accessible_catalog_ids` and filters with ``IN $ids``, where
``None`` is no filter and an empty set denies.
"""

from __future__ import annotations

from auto_ontology.store import cypher


def get_accessible_catalog_ids_for_zones(
    zone_ids: list[str],
) -> dict[str, set[str]]:
    """``{db_ids, schema_ids, table_ids}`` reachable through *zone_ids*.

    A granted table admits its schema and database, so the tree to it can be
    drawn; a granted database or schema admits everything under it. Neither
    direction continues from what the other admitted: a granted table does
    not admit its schema's other tables. No zones, no ids.
    """
    found: dict[str, set[str]] = {
        "db_ids": set(),
        "schema_ids": set(),
        "table_ids": set(),
    }
    if not zone_ids:
        return found

    granted: dict[str, set[str]] = {"Database": set(), "Schema": set(), "Table": set()}
    for row in cypher.read_rows(
        "UNWIND $rows AS zone_id\n"
        "MATCH (z:Zone {id: zone_id})\n"
        "MATCH (z)-[:ZONE_OF]->(n)\n"
        "RETURN labels(n)[0] AS label, n.id AS id",
        list(zone_ids),
    ):
        if row["label"] in granted and row["id"]:
            granted[row["label"]].add(row["id"])

    found["db_ids"] |= granted["Database"]
    found["schema_ids"] |= granted["Schema"]
    found["table_ids"] |= granted["Table"]

    for row in cypher.read_rows(
        "UNWIND $rows AS id\n"
        "MATCH (d:Database {id: id})\n"
        "MATCH (d)-[:CONTAINS]->(s:Schema)\n"
        "OPTIONAL MATCH (s)-[:CONTAINS]->(t:Table)\n"
        "RETURN s.id AS schema_id, t.id AS table_id",
        sorted(granted["Database"]),
    ):
        found["schema_ids"].add(row["schema_id"])
        if row["table_id"]:
            found["table_ids"].add(row["table_id"])

    for row in cypher.read_rows(
        "UNWIND $rows AS id\n"
        "MATCH (s:Schema {id: id})\n"
        "OPTIONAL MATCH (s)-[:CONTAINS]->(t:Table)\n"
        "RETURN s.database_id AS database_id, t.id AS table_id",
        sorted(granted["Schema"]),
    ):
        found["db_ids"].add(row["database_id"])
        if row["table_id"]:
            found["table_ids"].add(row["table_id"])

    for row in cypher.read_rows(
        "UNWIND $rows AS id\n"
        "MATCH (t:Table {id: id})\n"
        "MATCH (s:Schema {id: t.schema_id})\n"
        "RETURN s.id AS schema_id, s.database_id AS database_id",
        sorted(granted["Table"]),
    ):
        found["schema_ids"].add(row["schema_id"])
        found["db_ids"].add(row["database_id"])
    return found


def resolve_accessible_catalog_ids(
    zone_ids: list[str] | None,
    data_ids_by_zone: dict[str, set[str]] | None = None,
) -> dict[str, set[str]] | None:
    """Resolve *zone_ids* to accessible catalog ids, reusing a prior result.

    ``None`` means no zone scoping at all: the whole catalog. An empty list
    grants nothing. *data_ids_by_zone*, when given, is returned as resolved
    earlier in the request.
    """
    if zone_ids is None:
        return None
    if data_ids_by_zone is not None:
        return data_ids_by_zone
    return get_accessible_catalog_ids_for_zones(zone_ids)
