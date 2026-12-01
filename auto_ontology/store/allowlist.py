# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What the project's copy of the graph may hold (plan D16).

Every member of the project can read every file of the copy, an Observer
included, so it holds only what the reader role reads through the app's
routes: 12 labels, 79 properties and 9 relationship types, and no property of
a relationship. They are the 80 properties traced route by route in
``HWORKS-3744_graph_schema.md`` section 4.6 less the four of Zone, which is
withheld, and the three that suggested analyses added to ``CustomAnalysis``
since, which ``GET /api/custom-analyses`` returns to a reader. Everything else
the graph stores is withheld here by name, with the reason, so that a label,
a property or a relationship type a group adds is neither copied nor left out
silently: a test fails until it is listed in one or the other. Of a label
whose rows a reader sees only some of, the copy takes those (:data:`_ROWS`),
by the condition the route reads them with.
"""

from __future__ import annotations

from types import MappingProxyType

from auto_ontology.dal.custom_analyses import listed
from auto_ontology.store.project_copy import Allowlist, Condition

#: The version of what a project copy holds, in each copy's name and
#: manifest: bump it with every change below, or to :data:`_ROWS`'
#: conditions, so that the copies built before are replaced. Copies named
#: without one were built under 1.
POLICY_VERSION = 2

_AUDIT = ("created", "modified", "created_by", "modified_by")

#: Label to the properties a reader may see, each with the route that shows
#: them.
_ALLOWED: dict[str, tuple[str, ...]] = {
    # /api/datasources/dbs; connection by /api/sources; description in a
    # search hit.
    "Database": ("id", "name", "owner_id", "connection", "description"),
    # /api/schemas/{db}; description in a search hit.
    "Schema": ("id", "name", "owner_id", "description"),
    # /api/tables/{schema}
    "Table": (
        "id",
        "name",
        "description",
        "description_certified",
        "owner_id",
        "table_type",
    ),
    # /api/columns/{table}
    "Column": (
        "id",
        "name",
        "description",
        "description_certified",
        "data_type",
        "ordinal_position",
    ),
    # /api/exploration/tables/{id}/details
    "Sql": ("id", "sql_full_query"),
    # /api/terms/{id}
    "Term": (
        "id",
        "name",
        "description",
        "synonyms",
        "name_certified",
        "description_certified",
        "owner_id",
        *_AUDIT,
    ),
    # /api/terms/{id}/column-attributes
    "ColumnAttribute": (
        "id",
        "name",
        "description",
        "datatype",
        "source_column",
        "term_name",
        "table_id",
        "certified",
        *_AUDIT,
    ),
    # /api/sql-attributes
    "SqlAttribute": (
        "id",
        "name",
        "description",
        "description_suggestion",
        "expression",
        "source",
        "certified",
        "owner_id",
        *_AUDIT,
    ),
    # /api/custom-analyses; the ones it lists (_ROWS).
    "CustomAnalysis": (
        "id",
        "name",
        "description",
        "origin",
        "state",
        "structured_query",
    ),
    # /api/pql-analyses
    "PqlAnalysis": ("id", "name", "description", "pql"),
    # /api/tags
    "Tag": ("id", "name", *_AUDIT),
    # /api/acronyms
    "Acronym": ("id", "name", "description", "created_at", "updated_at"),
}

#: The 9 relationship types a reader's routes walk.
_ALLOWED_RELATIONSHIPS = (
    "CONTAINS",
    "FOREIGN_KEY",
    "SQL",
    "REPRESENTS",
    "PROPERTY_OF",
    "HAS_ATTRIBUTE",
    "SEMANTIC_FK",
    "HAS_SQL",
    "TAGGED",
)

#: Label to the condition a node needs to be copied: the analyses that
#: ``GET /api/custom-analyses`` lists to a reader, so not a rejected
#: suggestion, which is kept only so that it is never suggested again.
_ROWS: dict[str, Condition] = {
    "CustomAnalysis": listed,
}

ALLOWLIST = Allowlist(
    nodes=MappingProxyType(
        {label: frozenset(names) for label, names in _ALLOWED.items()}
    ),
    relationships=frozenset(_ALLOWED_RELATIONSHIPS),
    version=POLICY_VERSION,
    where=MappingProxyType(_ROWS),
)

_NO_ROUTE = "no route returns it to a reader"

#: Every property of the allowed labels that the copy leaves out, with why.
WITHHELD_PROPERTIES: MappingProxyType[str, MappingProxyType[str, str]] = (
    MappingProxyType(
        {
            label: MappingProxyType(reasons)
            for label, reasons in {
                "Database": {
                    "removal": "pending work of the jobs, not a fact of the catalog",
                    "dialect": _NO_ROUTE,
                    "description_certified": _NO_ROUTE,
                    "imported_id": _NO_ROUTE,
                    "created": _NO_ROUTE,
                    "pulled": _NO_ROUTE,
                },
                "Schema": {
                    "database_id": "the CONTAINS relationship carries it",
                    "description_certified": _NO_ROUTE,
                    "imported_id": _NO_ROUTE,
                },
                "Table": {
                    "schema_id": "the CONTAINS relationship carries it",
                    "pk": _NO_ROUTE,
                    "is_junction_table": _NO_ROUTE,
                    "imported_id": _NO_ROUTE,
                    "name_lower": "an index key, derived from name",
                },
                "Column": {
                    "table_id": "the CONTAINS relationship carries it",
                    "sample_values": "redacted from a reader on every route",
                    "distinct_values": "read only by compile, and holds values",
                    "format": _NO_ROUTE,
                    "is_unique": _NO_ROUTE,
                    "distinct_ratio": _NO_ROUTE,
                    "is_nullable": _NO_ROUTE,
                    "pii_processed": _NO_ROUTE,
                    "imported_id": _NO_ROUTE,
                },
                "Sql": {
                    name: _NO_ROUTE
                    for name in (
                        "query_count",
                        "created",
                        "last_seen",
                        "total_counter",
                        "last_query_timestamp",
                        "nodes_count",
                        "join_count",
                        "union_count",
                        "sql_hash",
                    )
                },
                "Term": {
                    "source": _NO_ROUTE,
                    "generation_status": _NO_ROUTE,
                    "generation_note": _NO_ROUTE,
                    "imported_id": _NO_ROUTE,
                },
                "ColumnAttribute": {
                    "source": _NO_ROUTE,
                    "description_suggestion": "never read or written",
                    "pii_processed": _NO_ROUTE,
                    "imported_id": _NO_ROUTE,
                },
                "SqlAttribute": {
                    "pii_processed": _NO_ROUTE,
                    "imported_id": _NO_ROUTE,
                },
                "CustomAnalysis": {"imported_id": _NO_ROUTE},
                "PqlAnalysis": {"imported_id": _NO_ROUTE},
                "Tag": {"name_key": "a uniqueness key, derived from name"},
                "Acronym": {},
            }.items()
        }
    )
)

#: Labels the copy leaves out entirely, with why.
WITHHELD_LABELS: MappingProxyType[str, str] = MappingProxyType(
    {
        "Ontology": (
            "the store's own record of its schema steps and of whether its "
            "sources were seeded"
        ),
        "Rule": "rule definitions and search terms need tag:manage",
        "Group": "no route reads groups",
        "Account": "group members: no route reads groups",
        "TermFamily": "read only by compile",
        "Zone": (
            "zones are off on Hopsworks, and without ZONE_OF a zone says "
            "nothing a reader could use"
        ),
    }
)

#: Relationship types the copy leaves out, with why.
WITHHELD_RELATIONSHIPS: MappingProxyType[str, str] = MappingProxyType(
    {
        "JOIN": "no reader route walks the joins of columns or tables",
        "UNION": "no reader route walks it",
        "APPLIES": "which tags a rule applies needs tag:manage",
        "HAS_MEMBER": "no route reads groups",
        "MEMBER_OF": "term families are read only by compile",
        "NAMES": (
            "its state is a relationship property, which the copy does not "
            "hold, so a rejected link would read as a certified one"
        ),
        "ZONE_OF": (
            "a reader sees the zones that cover a table, not what each zone "
            "was granted on"
        ),
    }
)
