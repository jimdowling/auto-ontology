# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Auto Ontology model YAML export and import on the relate store.

CRUD over the catalog and semantic nodes, driven by a YAML document.

``imported_id`` is the mechanism the whole import turns on: nodes are matched
by the YAML ``id`` against ``imported_id`` *or* the live ``id``, two indexed
lookups, so re-importing a document is a no-op and importing onto an existing
catalog adopts it rather than duplicating it.

Everything an import writes is stamped as an import's
(:attr:`~auto_ontology.store.provenance.Source.IMPORT`), keeping the
``src_ref`` of an import block the caller opened (the job's file). New nodes
are written with their model's defaults (:meth:`NodeModel.created
<auto_ontology.store.graph_schema.NodeModel.created>`), and a relationship
that is already there keeps its stamp.

Outside a transaction block each statement commits by itself, as the SQL
import committed in batches, and :func:`apply_import_model` states what a
failure part-way leaves. In a writing request, or inside
:func:`~auto_ontology.store.context.graph_transaction`, the import is one
transaction and a failure leaves nothing; relate caps a commit's WAL record at
256 MiB.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterable
from typing import Any

from auto_ontology.catalog.constants import Edges, Props
from auto_ontology.catalog.model import CatalogNode
from auto_ontology.catalog.sql_parse import parse_query_single
from auto_ontology.dal.types import new_id
from auto_ontology.dal_graph.catalog.store.queries import add_query
from auto_ontology.dal_graph.sql_attributes import link_to_term
from auto_ontology.semantic.constants import (
    SEMANTIC_SOURCE,
    SQL_ATTR_SOURCE_BRIDGE,
    SQL_ATTR_SOURCE_MANUAL,
    SQL_ATTR_SOURCE_SQL,
    SQL_ATTR_SOURCE_TABLE,
)
from auto_ontology.server.model_interchange.embed import (
    ColumnCatalogMeta,
    ImportEmbedBuffer,
    build_column_attribute_semantic_rows,
    build_column_data_row,
    build_custom_analysis_semantic_row,
    build_sql_attribute_semantic_row,
    build_table_data_row,
    build_term_semantic_rows,
)
from auto_ontology.server.model_interchange.schemas import (
    AutoOntologyModelDocument,
    ModelColumn,
    ModelColumnAttribute,
    ModelCustomAnalysis,
    ModelDatabase,
    ModelDataLayer,
    ModelForeignKey,
    ModelJoin,
    ModelSchema,
    ModelSemanticFk,
    ModelSemanticLayer,
    ModelSqlAttribute,
    ModelSqlAttributesBySource,
    ModelTable,
    ModelTerm,
)
from auto_ontology.server.sql_utils import (
    SqlParseError,
    get_dialects,
    get_schemas,
    validate_sql,
)
from auto_ontology.store import cypher, graph_schema, provenance
from auto_ontology.store.context import graph_transaction
from auto_ontology.store.cypher import MissingNodeError
from auto_ontology.store.graph_schema import (
    COLUMN,
    COLUMN_ATTRIBUTE,
    CUSTOM_ANALYSIS,
    DATABASE,
    SCHEMA,
    SQL_ATTRIBUTE,
    TABLE,
    TERM,
)
from auto_ontology.store.provenance import Source
from auto_ontology.utils.sample_values import dump_sample_values, parse_sample_values

logger = logging.getLogger(__name__)

_SOURCE_TO_YAML_KEY: dict[str, str] = {
    SQL_ATTR_SOURCE_MANUAL: "manual",
    SQL_ATTR_SOURCE_TABLE: "table",
    SQL_ATTR_SOURCE_SQL: "sql",
    SQL_ATTR_SOURCE_BRIDGE: "bridge_table",
}

_YAML_KEY_TO_SOURCE: dict[str, str] = {v: k for k, v in _SOURCE_TO_YAML_KEY.items()}

_YAML_SOURCE_KEYS = ("manual", "table", "sql", "bridge_table")

Row = dict[str, Any]


class ModelInterchangeError(Exception):
    """Base error for model interchange operations."""


class UnknownDatabaseIdsError(ModelInterchangeError):
    """Raised when one or more requested database ids do not exist."""

    def __init__(self, database_ids: list[str]) -> None:
        self.database_ids = database_ids
        super().__init__(f"Unknown database id(s): {', '.join(database_ids)}")


class ModelImportValidationError(ModelInterchangeError):
    """Raised when an import payload references ids outside the export scope."""


# ---------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------


def _nullable_or_default(raw: Any) -> bool:
    """The stored boolean, defaulting an undetermined column to nullable.

    The catalog stores ``is_nullable`` as a boolean but leaves it out when
    the connector could not determine it; the export schema types it as a
    plain ``bool``. Absent has always meant nullable, the permissive reading
    for a constraint we cannot prove.
    """
    return True if raw is None else bool(raw)


def _databases(database_ids: list[str]) -> str:
    """The ``MATCH`` that binds ``d`` to the scoped databases: an empty id
    list means **every** database, not none, which read the other way would
    silently export an empty document."""
    if not database_ids:
        return "MATCH (d:Database)\n"
    return "UNWIND $database_ids AS database_id\nMATCH (d:Database) WHERE d.id = database_id\n"


#: The scoped databases' tables, bound as ``t``, with ``d`` and ``s``.
_TABLES = "MATCH (d)-[:CONTAINS]->(s:Schema)\nMATCH (s)-[:CONTAINS]->(t:Table)\n"


def _scoped(database_ids: list[str], statement: str, **parameters: Any) -> list[Row]:
    return cypher.read(
        _databases(database_ids) + statement,
        database_ids=list(dict.fromkeys(database_ids)),
        **parameters,
    )


def validate_database_ids(database_ids: list[str]) -> None:
    """Raise :class:`UnknownDatabaseIdsError` when any id is missing."""
    if not database_ids:
        return
    known = {
        row["id"]
        for row in cypher.read_rows(
            "UNWIND $rows AS id MATCH (d:Database) WHERE d.id = id RETURN d.id AS id",
            list(dict.fromkeys(database_ids)),
        )
    }
    unknown = [db_id for db_id in database_ids if db_id not in known]
    if unknown:
        raise UnknownDatabaseIdsError(unknown)


def _export_catalog(database_ids: list[str]) -> list[Row]:
    """Every column of the scoped databases with its table, schema and
    database, ordered by database, schema and table name and then position,
    a missing position first as MySQL sorted it. A table without columns does
    not appear."""
    return _scoped(
        database_ids,
        _TABLES + "MATCH (t)-[:CONTAINS]->(c:Column)\n"
        "RETURN d.id AS db_id, d.name AS db_name, s.id AS schema_id,\n"
        "  s.name AS schema_name, t.id AS table_id, t.name AS table_name,\n"
        "  t.description AS table_description, t.pk AS pk,\n"
        "  t.table_type AS table_type, c.id AS column_id,\n"
        # The same column twice: `column_id` is what the document is keyed
        # by, `column_live_id` what the SQL parser resolves to.
        "  c.id AS column_live_id, c.name AS column_name,\n"
        "  c.description AS column_description, c.data_type AS column_type,\n"
        "  c.sample_values AS sample_values, c.is_unique AS is_unique,\n"
        "  c.is_nullable AS is_nullable, c.ordinal_position AS ordinal_position\n"
        "ORDER BY d.name, s.name, t.name, "
        f"{cypher.nulls_first('c.ordinal_position')}, c.id",
    )


def _export_foreign_keys(database_ids: list[str]) -> list[Row]:
    return _scoped(
        database_ids,
        _TABLES + "MATCH (t)-[:CONTAINS]->(c:Column)\n"
        "MATCH (c)-[:FOREIGN_KEY]->(target:Column)\n"
        "RETURN DISTINCT c.id AS source_column_id, target.id AS target_column_id",
    )


def _table_ids_of(database_ids: list[str]) -> set[str]:
    return {row["id"] for row in _scoped(database_ids, _TABLES + "RETURN t.id AS id")}


def _export_joins(database_ids: list[str]) -> list[Row]:
    """Joins whose **both** ends are in scope: the target table has to belong
    to a scoped database too, or the export carries a join the importer
    cannot resolve."""
    rows = _scoped(
        database_ids,
        _TABLES + "MATCH (t)-[j:JOIN]->(target:Table)\n"
        "RETURN DISTINCT t.id AS source_table_id, target.id AS target_table_id,\n"
        "  j.join_columns AS join_columns",
    )
    if database_ids:
        scoped = _table_ids_of(database_ids)
        rows = [row for row in rows if row["target_table_id"] in scoped]
    return [
        {
            **row,
            "join_columns": graph_schema.decode_join_columns(row["join_columns"]),
        }
        for row in rows
    ]


def _export_terms(database_ids: list[str]) -> list[Row]:
    """Semantic Terms represented by an in-scope table, by name, with **all**
    their represents.

    A term reached through one scoped table exports every table representing
    it, scoped or not, which keeps a partial export honest about a term it
    only partly owns.
    """
    terms = _scoped(
        database_ids,
        _TABLES + "MATCH (t)-[:REPRESENTS]->(m:Term)\n"
        "WHERE m.source = $semantic\n"
        "WITH DISTINCT m\n"
        "RETURN m.id AS id, m.name AS name, m.description AS description,\n"
        "  m.generation_status AS generation_status,\n"
        "  m.generation_note AS generation_note\n"
        "ORDER BY m.name, m.id",
        semantic=SEMANTIC_SOURCE,
    )
    term_ids = [row["id"] for row in terms]
    if not term_ids:
        return []

    represents: dict[str, list[str]] = {}
    for row in cypher.read_rows(
        "UNWIND $rows AS id\n"
        "MATCH (m:Term) WHERE m.id = id\n"
        "MATCH (t:Table)-[:REPRESENTS]->(m)\n"
        "RETURN m.id AS term_id, t.id AS table_id",
        term_ids,
    ):
        represents.setdefault(row["term_id"], []).append(row["table_id"])

    attributes: dict[str, list[Row]] = {}
    for row in sorted(
        cypher.read_rows(
            "UNWIND $rows AS id\n"
            "MATCH (m:Term) WHERE m.id = id\n"
            "MATCH (a:ColumnAttribute)-[:PROPERTY_OF]->(m)\n"
            "MATCH (c:Column)-[:HAS_ATTRIBUTE]->(a)\n"
            "RETURN DISTINCT m.id AS term_id, a.id AS id, a.name AS name,\n"
            "  a.description AS description, c.id AS column_id",
            term_ids,
        ),
        key=lambda row: (row["id"], row["column_id"]),
    ):
        attributes.setdefault(row["term_id"], []).append(
            {
                "id": row["id"],
                "name": row["name"],
                "description": row["description"] or "",
                "column_id": row["column_id"],
            }
        )

    return [
        {
            "id": row["id"],
            "name": row["name"],
            "description": row["description"] or "",
            "generation_status": row["generation_status"],
            "generation_note": row["generation_note"],
            "represents": sorted(represents.get(row["id"], [])),
            "columns_attributes": attributes.get(row["id"], []),
        }
        for row in terms
    ]


def _export_semantic_fks(database_ids: list[str]) -> list[Row]:
    return _scoped(
        database_ids,
        _TABLES + "MATCH (t)-[:CONTAINS]->(c:Column)\n"
        "MATCH (c)-[r:SEMANTIC_FK]->(a:ColumnAttribute)\n"
        "RETURN DISTINCT c.id AS column_id, a.id AS column_attribute_id,\n"
        "  coalesce(r.use_in_join_paths, true) AS use_in_join_paths",
    )


def _export_sql_owners(
    database_ids: list[str], label: str, returned: str, term: str = ""
) -> list[Row]:
    """The statement and database behind each SqlAttribute or CustomAnalysis
    whose statement reads a scoped table: a row per owner, statement and
    database, by owner name. *term* binds what *returned* reads besides."""
    return _scoped(
        database_ids,
        _TABLES
        + "MATCH (q:Sql)-[:SQL]->(t)\n"
        + f"MATCH (o:{label})-[:HAS_SQL]->(q)\n"
        + term
        + "RETURN DISTINCT o.id AS id, o.name AS name,\n"
        + "  o.description AS description, q.sql_full_query AS sql,\n"
        + f"  d.name AS database_name{returned}\n"
        + "ORDER BY name, database_name, sql, id",
    )


def _export_sql_attributes(database_ids: list[str]) -> list[Row]:
    return [
        {
            **row,
            "description": row["description"] or "",
            "expression": row["expression"] or "",
            "source": row["source"] or SQL_ATTR_SOURCE_MANUAL,
        }
        for row in _export_sql_owners(
            database_ids,
            SQL_ATTRIBUTE,
            ", o.expression AS expression, o.source AS source, m.id AS term_id",
            "MATCH (o)-[:PROPERTY_OF]->(m:Term)\n",
        )
    ]


def _export_custom_analyses(database_ids: list[str]) -> list[Row]:
    return [
        {**row, "description": row["description"] or ""}
        for row in _export_sql_owners(database_ids, CUSTOM_ANALYSIS, "")
    ]


def fetch_export_rows(database_ids: list[str]) -> dict[str, Any]:
    """The raw rows :func:`assemble_export_document` turns into a document."""
    return {
        "catalog": _export_catalog(database_ids),
        "foreign_keys": _export_foreign_keys(database_ids),
        "joins": _export_joins(database_ids),
        "terms": _export_terms(database_ids),
        "semantic_fks": _export_semantic_fks(database_ids),
        "sql_attributes": _export_sql_attributes(database_ids),
        "custom_analyses": _export_custom_analyses(database_ids),
    }


def _catalog_ids(databases: list[ModelDatabase]) -> tuple[set[str], set[str]]:
    """Return the table and column ids the exported catalog actually carries."""
    tables = [
        table
        for database in databases
        for schema in database.schemas
        for table in schema.tables
    ]
    return (
        {table.id for table in tables},
        {column.id for table in tables for column in table.columns},
    )


def _scoped_ids(values: Iterable[Any], known: set[str]) -> list[str]:
    """Keep the ids present in the exported catalog, in their original order.

    A scoped export must be importable on its own: a reference to a table the
    document does not carry (a Term also represented in another database)
    would make it unimportable anywhere. The importer is tolerant of
    unresolvable references too (``_remap_optional``).
    """
    return [str(value) for value in values if str(value) in known]


def assemble_export_document(
    rows: dict[str, Any],
    *,
    dialect_by_db_name: dict[str, str],
    sql_column_resolver: Any,
) -> AutoOntologyModelDocument:
    """Build a validated document from raw export rows."""
    databases = _assemble_databases(rows["catalog"], dialect_by_db_name)
    table_ids, column_ids = _catalog_ids(databases)
    live_to_catalog_column_id = _column_live_id_map(rows["catalog"])
    foreign_keys = [
        ModelForeignKey(
            source_column_id=str(row["source_column_id"]),
            target_column_id=str(row["target_column_id"]),
        )
        for row in rows["foreign_keys"]
        if str(row.get("source_column_id") or "") in column_ids
        and str(row.get("target_column_id") or "") in column_ids
    ]
    joins = [
        ModelJoin(
            source_table_id=str(row["source_table_id"]),
            target_table_id=str(row["target_table_id"]),
            join_columns=row.get("join_columns") or [],
        )
        for row in rows["joins"]
        if str(row.get("source_table_id") or "") in table_ids
        and str(row.get("target_table_id") or "") in table_ids
    ]
    terms = [
        ModelTerm(
            id=str(row["id"]),
            name=row.get("name") or "",
            description=row.get("description") or "",
            generation_status=row.get("generation_status") or "generated",
            generation_note=row.get("generation_note"),
            represents=_scoped_ids(row.get("represents") or [], table_ids),
            columns_attributes=[
                ModelColumnAttribute(
                    id=str(attr["id"]),
                    name=attr.get("name") or "",
                    description=attr.get("description") or "",
                    column_id=str(attr.get("column_id") or ""),
                )
                for attr in (row.get("columns_attributes") or [])
                if attr.get("id") and str(attr.get("column_id") or "") in column_ids
            ],
        )
        for row in rows["terms"]
        if row.get("id")
    ]
    _term_ids = {term.id for term in terms}
    _attribute_ids = {attr.id for term in terms for attr in term.columns_attributes}
    semantic_fks = [
        ModelSemanticFk(
            column_attribute_id=str(row["column_attribute_id"]),
            column_id=str(row["column_id"]),
            use_in_join_paths=bool(row.get("use_in_join_paths", True)),
        )
        for row in rows["semantic_fks"]
        if str(row.get("column_attribute_id") or "") in _attribute_ids
        and str(row.get("column_id") or "") in column_ids
    ]
    sql_attributes = _assemble_sql_attributes(
        rows["sql_attributes"],
        sql_column_resolver,
        column_ids=column_ids,
        term_ids=_term_ids,
        live_to_catalog_column_id=live_to_catalog_column_id,
    )
    custom_analyses = [
        ModelCustomAnalysis(
            id=str(row["id"]),
            name=row.get("name") or "",
            description=row.get("description") or "",
            sql=row.get("sql") or "",
            sql_column_is=_scoped_column_ids(
                sql_column_resolver(row.get("sql") or "", row.get("database_name")),
                live_to_catalog_column_id,
                column_ids,
            ),
        )
        for row in rows["custom_analyses"]
        if row.get("id")
    ]
    return AutoOntologyModelDocument(
        data_layer=ModelDataLayer(
            databases=databases, foreign_keys=foreign_keys, joins=joins
        ),
        semantic_layer=ModelSemanticLayer(
            terms=terms,
            semantic_fks=semantic_fks,
            sql_attributes=sql_attributes,
            custom_analyses=custom_analyses,
        ),
        zones=[],
    )


def _column_live_id_map(catalog_rows: list[Row]) -> dict[str, str]:
    """Map live column ids to the id used in the exported catalog.

    The SQL parser behind ``sql_column_resolver`` resolves columns by their
    live ``id`` only, which an exported catalog id need not be. See
    :func:`_scoped_column_ids`.
    """
    return {
        str(row["column_live_id"]): str(row["column_id"])
        for row in catalog_rows
        if row.get("column_id") and row.get("column_live_id")
    }


def _scoped_column_ids(
    values: Iterable[Any],
    live_to_catalog_column_id: dict[str, str],
    known: set[str],
) -> list[str]:
    """Translate SQL-resolver column ids into catalog ids, then scope them."""
    translated = (
        live_to_catalog_column_id.get(str(value), str(value)) for value in values
    )
    return _scoped_ids(translated, known)


def _assemble_databases(
    catalog_rows: list[Row],
    dialect_by_db_name: dict[str, str],
) -> list[ModelDatabase]:
    db_map: dict[str, dict[str, Any]] = {}
    for row in catalog_rows:
        db_id = str(row["db_id"])
        db_entry = db_map.setdefault(
            db_id,
            {
                "id": db_id,
                "dialect": dialect_by_db_name.get(row.get("db_name") or "", ""),
                "schemas": {},
            },
        )
        schema_id = str(row["schema_id"])
        schema_entry = db_entry["schemas"].setdefault(
            schema_id,
            {
                "id": schema_id,
                "name": row.get("schema_name") or "",
                "database_name": row.get("db_name") or "",
                "tables": {},
            },
        )
        table_id = str(row["table_id"])
        table_entry = schema_entry["tables"].setdefault(
            table_id,
            {
                "id": table_id,
                "name": row.get("table_name") or "",
                "description": row.get("table_description") or "",
                "pk": row.get("pk") or [],
                "type": row.get("table_type") or "",
                "columns": [],
            },
        )
        if row.get("column_id"):
            table_entry["columns"].append(
                ModelColumn(
                    id=str(row["column_id"]),
                    name=row.get("column_name") or "",
                    description=row.get("column_description") or "",
                    type=row.get("column_type") or "",
                    # Decoded, not rendered: the exported document is
                    # re-importable, so an integer column has to leave as
                    # numbers to come back as numbers.
                    sample_values=parse_sample_values(row.get("sample_values")) or [],
                    is_nullable=_nullable_or_default(row.get("is_nullable")),
                    is_unique=bool(row.get("is_unique") or False),
                ),
            )

    databases: list[ModelDatabase] = []
    for db_entry in db_map.values():
        schemas = [
            ModelSchema(
                id=schema_entry["id"],
                name=schema_entry["name"],
                database_name=schema_entry["database_name"],
                tables=[
                    ModelTable(**table_entry)
                    for table_entry in schema_entry["tables"].values()
                ],
            )
            for schema_entry in db_entry["schemas"].values()
        ]
        databases.append(
            ModelDatabase(
                id=db_entry["id"], dialect=db_entry["dialect"], schemas=schemas
            )
        )
    databases.sort(key=lambda db: db.id)
    return databases


def _assemble_sql_attributes(
    rows: list[Row],
    sql_column_resolver: Any,
    *,
    term_ids: set[str],
    column_ids: set[str],
    live_to_catalog_column_id: dict[str, str],
) -> ModelSqlAttributesBySource:
    grouped: dict[str, list[ModelSqlAttribute]] = {key: [] for key in _YAML_SOURCE_KEYS}
    for row in rows:
        # An attribute whose Term did not make the document references an id
        # the importer cannot resolve, so it is dropped rather than emitted
        # dangling.
        if term_ids is not None and str(row.get("term_id") or "") not in term_ids:
            continue
        yaml_key = _SOURCE_TO_YAML_KEY.get(row.get("source") or "", "manual")
        sql_text = row.get("sql") or row.get("expression") or ""
        grouped[yaml_key].append(
            ModelSqlAttribute(
                id=str(row["id"]),
                name=row.get("name") or "",
                description=row.get("description") or "",
                sql=sql_text,
                sql_column_is=_scoped_column_ids(
                    sql_column_resolver(sql_text, row.get("database_name")),
                    live_to_catalog_column_id,
                    column_ids,
                ),
                term_id=str(row.get("term_id") or ""),
            ),
        )
    return ModelSqlAttributesBySource(**grouped)


def _column_ids_from_sql(
    sql: str, dialects: list[str], schemas: dict[str, Any]
) -> list[str]:
    try:
        query_obj = parse_query_single(sql=sql, dialects=dialects, schemas=schemas)
    except Exception:
        logger.debug("Could not resolve sql_column_is for SQL snippet", exc_info=True)
        return []
    if query_obj is None:
        return []
    return [str(col_id) for col_id in query_obj.get_column_ids() if col_id]


def resolve_sql_column_ids(sql: str, database_name: str | None) -> list[str]:
    """Parse SQL against the scoped catalog and return referenced column ids.

    ``sql_column_is`` is a best-effort enrichment: a broken connector or a
    failed catalog lookup for *database_name* returns ``[]`` instead of
    failing the export or import document around it.
    """
    if not sql.strip():
        return []
    try:
        dialects = get_dialects(database_name)
        schemas = get_schemas(database_name)
    except Exception:
        logger.debug(
            "Could not build dialects/schemas for database %r; skipping "
            "sql_column_is for this SQL snippet",
            database_name,
            exc_info=True,
        )
        return []
    return _column_ids_from_sql(sql, dialects, schemas)


def make_cached_sql_column_resolver() -> Callable[[str, str | None], list[str]]:
    """Build a ``sql_column_resolver`` that reuses ``(dialects, schemas)`` per
    database for the lifetime of one export, where
    :func:`resolve_sql_column_ids` rebuilds the catalog snapshot per call."""
    cache: dict[str | None, tuple[list[str], dict[str, Any]]] = {}

    def _resolve(sql: str, database_name: str | None) -> list[str]:
        if not sql.strip():
            return []
        dialects, schemas = _safe_cached_dialects_and_schemas(cache, database_name)
        return _column_ids_from_sql(sql, dialects, schemas)

    return _resolve


# ---------------------------------------------------------------------------
# Import
# ---------------------------------------------------------------------------


def _find_entities(label: str, yaml_ids: Iterable[str]) -> dict[str, str]:
    """``{yaml_id: live_id}`` for the ids the store already holds as *label*.

    Matches on ``imported_id`` **or** the live ``id``; the second is what
    makes the first import onto an existing catalog adopt it. A node claimed
    by ``imported_id`` wins over one whose own id is the YAML id, and of two
    claiming one YAML id, the one with the lower id. A node matched by its own
    id has its ``imported_id`` set when it had none, so the next import
    matches it the fast way; it is never overwritten, which would relabel a
    node another payload owns.
    """
    wanted = sorted(set(yaml_ids))
    by_id = cypher.read_rows(
        f"UNWIND $rows AS yaml MATCH (n:{label}) WHERE n.id = yaml\n"
        "RETURN n.id AS id, n.imported_id AS imported_id",
        wanted,
    )
    by_imported = cypher.read_rows(
        f"UNWIND $rows AS yaml MATCH (n:{label}) WHERE n.imported_id = yaml\n"
        "RETURN n.id AS id, n.imported_id AS imported_id",
        wanted,
    )
    claimed = set(wanted)
    found: dict[str, str] = {
        row["id"]: row["id"] for row in by_id if row["imported_id"] not in claimed
    }
    for row in sorted(by_imported, key=lambda row: row["id"], reverse=True):
        found[row["imported_id"]] = row["id"]

    adopted = [live_id for yaml_id, live_id in found.items() if live_id == yaml_id]
    cypher.write_rows(
        f"UNWIND $rows AS id MATCH (n:{label}) WHERE n.id = id\n"
        "WITH n WHERE n.imported_id IS NULL\n"
        + cypher.changing("n", "SET n.imported_id = n.id"),
        adopted,
    )
    return found


def _create_entities(label: str, items: list[tuple[str, Row]]) -> dict[str, str]:
    """Create each ``(yaml_id, props)`` as a *label* node with a fresh id,
    ``imported_id = yaml_id`` and the model's defaults, contained in the
    parent its props name; return ``{yaml_id: live_id}``.

    Raises ``relate.IntegrityError`` when a node would take a natural key
    another node has, as the SQL unique keys refused the row, and
    :class:`~auto_ontology.store.cypher.MissingNodeError` when a parent is
    missing.
    """
    model = graph_schema.node(label)
    rows = [
        {
            "yaml": yaml_id,
            "props": model.created({**props, "id": new_id(), "imported_id": yaml_id}),
        }
        for yaml_id, props in items
    ]
    statement = "UNWIND $rows AS row\n"
    if model.parent is not None:
        parent_label, parent_property = model.parent
        statement += (
            f"MATCH (p:{parent_label}) WHERE p.id = row.props.{parent_property}\n"
        )
    statement += f"CREATE (n:{label}) SET n = row.props SET n += $prov\n"
    if model.parent is not None:
        statement += f"CREATE (p)-[c:{graph_schema.CONTAINS}]->(n) SET c += $prov\n"
    statement += "RETURN row.yaml AS yaml, n.id AS id"
    created = {row["yaml"]: row["id"] for row in cypher.write_rows(statement, rows)}
    if len(created) != len(rows):
        missing = [row["yaml"] for row in rows if row["yaml"] not in created]
        raise MissingNodeError(f"no parent to hold {label} {missing}")
    return created


def _resolve_entities_batch(
    label: str,
    items: list[tuple[str, Row]],
) -> dict[str, tuple[str, bool]]:
    """``{yaml_id: (live_id, created)}``: :func:`_find_entities`, then create
    the rest."""
    # Duplicate YAML ids: the first's props, as when the first created and
    # the rest found.
    deduped: dict[str, Row] = {}
    for imported_id, create_props in items:
        deduped.setdefault(imported_id, create_props)

    found = _find_entities(label, deduped)
    created = _create_entities(
        label,
        [
            (yaml_id, props)
            for yaml_id, props in deduped.items()
            if yaml_id not in found
        ],
    )
    return {
        **{yaml_id: (live_id, False) for yaml_id, live_id in found.items()},
        **{yaml_id: (live_id, True) for yaml_id, live_id in created.items()},
    }


def _link(kind: str, source: str, target: str, rows: list[Row]) -> None:
    """Create each ``{source, target}`` *kind* relationship that is not there;
    one that is keeps its properties and its stamp."""
    cypher.write_rows(
        "UNWIND $rows AS row\n"
        f"MATCH (a:{source}) WHERE a.id = row.source\n"
        f"MATCH (b:{target}) WHERE b.id = row.target\n"
        f"MERGE (a)-[r:{kind}]->(b) ON CREATE SET r += $prov",
        rows,
    )


def _upsert_link(
    kind: str, source: str, target: str, name: str, rows: list[Row]
) -> None:
    """:func:`_link` that also sets property *name* to each row's ``value``."""
    cypher.write_rows(
        "UNWIND $rows AS row\n"
        f"MATCH (a:{source}) WHERE a.id = row.source\n"
        f"MATCH (b:{target}) WHERE b.id = row.target\n"
        f"MERGE (a)-[r:{kind}]->(b) ON CREATE SET r.{name} = row.value, r += $prov\n"
        + cypher.changing("r", f"SET r.{name} = row.value"),
        rows,
    )


def _validate_references(document: AutoOntologyModelDocument) -> None:
    """Raise :class:`ModelImportValidationError` for a structural reference to
    an id the document does not carry.

    Run before anything is written, so a corrupt document changes nothing. A
    foreign key's endpoints, a join's tables, the column a column attribute
    sits on and the term a SQL attribute belongs to are structural. The ids
    :func:`_remap_optional` resolves are not.
    """
    table_ids, column_ids = _catalog_ids(document.data_layer.databases)
    term_ids = {term.id for term in document.semantic_layer.terms}
    references = [
        *(
            (yaml_id, column_ids, kind)
            for fk in document.data_layer.foreign_keys
            for yaml_id, kind in (
                (fk.source_column_id, "foreign-key source column"),
                (fk.target_column_id, "foreign-key target column"),
            )
        ),
        *(
            (yaml_id, table_ids, kind)
            for join in document.data_layer.joins
            for yaml_id, kind in (
                (join.source_table_id, "join source table"),
                (join.target_table_id, "join target table"),
            )
        ),
        *(
            (attr.column_id, column_ids, "column attribute column")
            for term in document.semantic_layer.terms
            for attr in term.columns_attributes
        ),
        *(
            (attr.term_id, term_ids, "sql attribute term")
            for key in _YAML_SOURCE_KEYS
            for attr in getattr(document.semantic_layer.sql_attributes, key)
        ),
    ]
    for yaml_id, known, kind in references:
        if yaml_id not in known:
            raise ModelImportValidationError(
                f"Cannot resolve {kind} id {yaml_id!r} — missing from catalog/semantic import",
            )


def _remap_optional(id_map: dict[str, str], yaml_id: str) -> str | None:
    """Resolve an id that a scoped export may legitimately not carry.

    A scoped export emits *every* table representing a term and every
    semantic FK touching an in-scope column, so these ids can point outside
    the document by design. Structural references are checked by
    :func:`_validate_references` instead.
    """
    return id_map.get(yaml_id)


def _database_names(label: str, ids: list[str], walk: str) -> dict[str, str]:
    """``{id: database name}`` of *label* nodes, through *walk* to ``t``, a
    Table: the lowest-id database's when there are several."""
    found: dict[str, tuple[str, str]] = {}
    for row in cypher.read_rows(
        "UNWIND $rows AS id\n"
        f"MATCH (n:{label}) WHERE n.id = id\n"
        f"{walk}"
        "MATCH (s:Schema)-[:CONTAINS]->(t)\n"
        "MATCH (d:Database)-[:CONTAINS]->(s)\n"
        "RETURN n.id AS id, d.id AS database_id, d.name AS database_name",
        ids,
    ):
        held = found.get(row["id"])
        if held is None or row["database_id"] < held[0]:
            found[row["id"]] = (row["database_id"], row["database_name"])
    return {node_id: name for node_id, (_, name) in found.items()}


def _database_names_for_terms(term_ids: list[str]) -> dict[str, str]:
    return _database_names(TERM, term_ids, "MATCH (t:Table)-[:REPRESENTS]->(n)\n")


def _database_names_for_columns(column_ids: list[str]) -> dict[str, str]:
    return _database_names(COLUMN, column_ids, "MATCH (t:Table)-[:CONTAINS]->(n)\n")


def _import_source() -> Any:
    """An :attr:`Source.IMPORT` block, keeping the ``src_ref`` of one the
    caller opened."""
    current = provenance.current()
    src_ref = current[1] if current and current[0] is Source.IMPORT else None
    return provenance.source(Source.IMPORT, src_ref)


def apply_import_model(
    document: AutoOntologyModelDocument,
    *,
    replace: bool,
    embed_buffer: ImportEmbedBuffer | None = None,
) -> dict[str, Any]:
    """Apply a validated model document.

    Nodes are matched by ``imported_id`` (the YAML ``id``) or by a live ``id``
    equal to it, so a second import of the same document creates nothing.
    Catalog nodes are created when missing, so an import works against an
    empty store. With *replace*, the semantic nodes of the imported databases
    the document does not name are deleted first.

    Raises :class:`ModelImportValidationError` before writing anything when a
    structural reference names an id the document does not carry, and when a
    SQL attribute's or an analysis's statement no longer parses against the
    catalog; ``relate.IntegrityError`` when a new node would take another's
    natural key (a Term's name).

    Outside a transaction block each statement commits by itself, and each
    SQL attribute and custom analysis is one transaction with its statement
    and links. A failure part-way keeps what was already written;
    re-importing the same document completes it, but does not re-buffer
    embeddings for the nodes the failed run created. Inside one, the import
    is one transaction.
    """
    id_map: dict[str, str] = {}
    column_meta: dict[str, ColumnCatalogMeta] = {}
    created: dict[str, int] = {
        "databases": 0,
        "schemas": 0,
        "tables": 0,
        "columns": 0,
        "terms": 0,
        "column_attributes": 0,
        "sql_attributes": 0,
        "custom_analyses": 0,
    }
    skipped: dict[str, int] = {key: 0 for key in created}
    term_names = {term.id: term.name for term in document.semantic_layer.terms}
    schema_cache: dict[str | None, tuple[list[str], dict[str, Any]]] = {}

    _validate_references(document)
    with _import_source():
        live_db_ids = _import_catalog(
            document, id_map, created, skipped, embed_buffer, column_meta
        )
        if replace:
            _delete_scoped_semantics_not_in_payload(document, live_db_ids)
        _import_foreign_keys(document, id_map)
        _import_joins(document, id_map)
        _import_terms(document, id_map, created, skipped, embed_buffer)
        _import_column_attributes(
            document, id_map, created, skipped, embed_buffer, column_meta
        )
        _import_semantic_fks(document, id_map)
        _import_sql_attributes(
            document, id_map, created, skipped, embed_buffer, term_names, schema_cache
        )
        _import_custom_analyses(
            document, id_map, created, skipped, embed_buffer, schema_cache
        )

    summary: dict[str, Any] = {
        "database_ids": live_db_ids,
        "created": created,
        "skipped": skipped,
        "replace": replace,
        "terms": len(document.semantic_layer.terms),
        "column_attributes": sum(
            len(term.columns_attributes) for term in document.semantic_layer.terms
        ),
        "semantic_fks": len(document.semantic_layer.semantic_fks),
        "sql_attributes": sum(
            len(getattr(document.semantic_layer.sql_attributes, key))
            for key in _YAML_SOURCE_KEYS
        ),
        "custom_analyses": len(document.semantic_layer.custom_analyses),
    }
    if embed_buffer is not None:
        summary["pending_embed"] = {
            "data_rows": len(embed_buffer.data_rows),
            "semantic_rows": len(embed_buffer.semantic_rows),
        }
    return summary


def _import_catalog(
    document: AutoOntologyModelDocument,
    id_map: dict[str, str],
    created: dict[str, int],
    skipped: dict[str, int],
    embed_buffer: ImportEmbedBuffer | None,
    column_meta: dict[str, ColumnCatalogMeta],
) -> list[str]:
    """Import databases, schemas, tables and columns, a level at a time, each
    created in its parent."""
    databases = document.data_layer.databases

    db_names = {
        db.id: (
            db.schemas[0].database_name or db.schemas[0].name or ""
            if db.schemas
            else ""
        )
        for db in databases
    }
    db_results = _resolve_entities_batch(
        DATABASE,
        [(db.id, {"name": db_names[db.id] or db.id}) for db in databases],
    )
    live_db_ids: list[str] = []
    for db in databases:
        live_db_id, was_created = db_results[db.id]
        id_map[db.id] = live_db_id
        live_db_ids.append(live_db_id)
        (created if was_created else skipped)["databases"] += 1

    schema_db_names: dict[str, str] = {}
    schema_items: list[tuple[str, Row]] = []
    for db in databases:
        for schema in db.schemas:
            schema_db_names[schema.id] = schema.database_name or db_names[db.id]
            schema_items.append(
                (schema.id, {"name": schema.name, "database_id": id_map[db.id]})
            )
    schema_results = _resolve_entities_batch(SCHEMA, schema_items)
    for schema_id, (live_id, was_created) in schema_results.items():
        id_map[schema_id] = live_id
        (created if was_created else skipped)["schemas"] += 1

    table_items: list[tuple[str, Row]] = []
    for db in databases:
        for schema in db.schemas:
            for table in schema.tables:
                table_items.append(
                    (
                        table.id,
                        {
                            "name": table.name,
                            "description": table.description,
                            "pk": table.pk,
                            "table_type": table.type,
                            "schema_id": id_map[schema.id],
                        },
                    )
                )
    table_results = _resolve_entities_batch(TABLE, table_items)
    for table_id, (live_id, was_created) in table_results.items():
        id_map[table_id] = live_id
        (created if was_created else skipped)["tables"] += 1

    column_items: list[tuple[str, Row]] = []
    for db in databases:
        for schema in db.schemas:
            schema_db_name = schema_db_names.get(schema.id, "")
            for table in schema.tables:
                for ordinal, column in enumerate(table.columns, start=1):
                    column_meta[column.id] = ColumnCatalogMeta(
                        name=column.name,
                        description=column.description,
                        data_type=column.type,
                        sample_values=column.sample_values,
                        is_unique=column.is_unique,
                        table_yaml_id=table.id,
                        table_name=table.name,
                        schema_name=schema.name,
                        database_name=schema_db_name,
                    )
                    column_items.append(
                        (
                            column.id,
                            {
                                "name": column.name,
                                "description": column.description,
                                "data_type": column.type,
                                # Encoded as a profiled column's are, so an
                                # imported document round-trips its types.
                                "sample_values": dump_sample_values(
                                    column.sample_values
                                ),
                                "is_unique": column.is_unique,
                                "is_nullable": column.is_nullable,
                                "ordinal_position": ordinal,
                                "table_id": id_map[table.id],
                            },
                        ),
                    )
    column_results = _resolve_entities_batch(COLUMN, column_items)
    for column_id, (live_id, was_created) in column_results.items():
        id_map[column_id] = live_id
        (created if was_created else skipped)["columns"] += 1

    if embed_buffer is not None:
        for db in databases:
            for schema in db.schemas:
                schema_db_name = schema_db_names.get(schema.id, "")
                for table in schema.tables:
                    live_table_id, tbl_created = table_results[table.id]
                    specs: list[Row] = []
                    for column in table.columns:
                        live_col_id, col_created = column_results[column.id]
                        if col_created:
                            embed_buffer.data_rows.append(
                                build_column_data_row(
                                    live_id=live_col_id,
                                    column_name=column.name,
                                    column_description=column.description,
                                    data_type=column.type,
                                    sample_values=column.sample_values,
                                    table_name=table.name,
                                    schema_name=schema.name,
                                    database_name=schema_db_name,
                                ),
                            )
                        specs.append(
                            {
                                "column_name": column.name,
                                "data_type": column.type,
                                "description": column.description,
                            }
                        )
                    if tbl_created:
                        embed_buffer.data_rows.append(
                            build_table_data_row(
                                live_id=live_table_id,
                                table_name=table.name,
                                table_description=table.description,
                                schema_name=schema.name,
                                database_name=schema_db_name,
                                columns=specs,
                            ),
                        )

    return live_db_ids


def _import_foreign_keys(
    document: AutoOntologyModelDocument, id_map: dict[str, str]
) -> None:
    _link(
        graph_schema.FOREIGN_KEY,
        COLUMN,
        COLUMN,
        [
            {
                "source": id_map[fk.source_column_id],
                "target": id_map[fk.target_column_id],
            }
            for fk in document.data_layer.foreign_keys
        ],
    )


def _import_joins(document: AutoOntologyModelDocument, id_map: dict[str, str]) -> None:
    _upsert_link(
        Edges.JOIN,
        TABLE,
        TABLE,
        "join_columns",
        [
            {
                "source": id_map[join.source_table_id],
                "target": id_map[join.target_table_id],
                "value": graph_schema.encode_join_columns(join.join_columns),
            }
            for join in document.data_layer.joins
        ],
    )


def _scoped_table_ids(live_db_ids: list[str]) -> list[str]:
    return [
        row["id"]
        for row in cypher.read_rows(
            "UNWIND $rows AS id\n"
            "MATCH (d:Database) WHERE d.id = id\n"
            "MATCH (d)-[:CONTAINS]->(s:Schema)\n"
            "MATCH (s)-[:CONTAINS]->(t:Table)\n"
            "RETURN t.id AS id",
            list(dict.fromkeys(live_db_ids)),
        )
    ]


def _stale(rows: Iterable[Row], keep: Iterable[str]) -> list[str]:
    """The ids of *rows* (``id``, ``imported_id``) whose payload identity,
    ``imported_id`` or else ``id``, is not in *keep*: a node created by an
    earlier import is named by its ``imported_id``, one that predates any
    import by its own id."""
    kept = set(keep)
    return sorted(
        {
            row["id"]
            for row in rows
            if (row["imported_id"] if row["imported_id"] is not None else row["id"])
            not in kept
        }
    )


def _delete_scoped_semantics_not_in_payload(
    document: AutoOntologyModelDocument,
    live_db_ids: list[str],
) -> None:
    """Delete the semantic nodes of the imported databases that the payload
    does not name.

    A SqlAttribute or a CustomAnalysis is in scope when a statement it has
    reads an imported database's table, a ColumnAttribute when its
    ``table_id`` is one; both go with
    :func:`~auto_ontology.store.cypher.delete_nodes`, keeping their Sql. A
    Term is only deleted when **every** table representing it is inside the
    imported databases, the all-or-nothing rule the reads use: a term shared
    with a database outside this import is that database's too.
    """
    keep_terms = [term.id for term in document.semantic_layer.terms]
    keep_attrs = [
        attr.id
        for term in document.semantic_layer.terms
        for attr in term.columns_attributes
    ]
    keep_sql_attrs = [
        attr.id
        for key in _YAML_SOURCE_KEYS
        for attr in getattr(document.semantic_layer.sql_attributes, key)
    ]
    keep_analyses = [ca.id for ca in document.semantic_layer.custom_analyses]

    tables = _scoped_table_ids(live_db_ids)
    scoped = set(tables)

    for label, keep in (
        (SQL_ATTRIBUTE, keep_sql_attrs),
        (CUSTOM_ANALYSIS, keep_analyses),
    ):
        in_scope = cypher.read_rows(
            "UNWIND $rows AS id\n"
            "MATCH (t:Table) WHERE t.id = id\n"
            "MATCH (q:Sql)-[:SQL]->(t)\n"
            f"MATCH (o:{label})-[:HAS_SQL]->(q)\n"
            "RETURN DISTINCT o.id AS id, o.imported_id AS imported_id",
            tables,
        )
        cypher.delete_nodes(label, _stale(in_scope, keep))

    cypher.delete_nodes(
        COLUMN_ATTRIBUTE,
        _stale(
            cypher.read_rows(
                "UNWIND $rows AS id\n"
                "MATCH (a:ColumnAttribute) WHERE a.table_id = id\n"
                "RETURN a.id AS id, a.imported_id AS imported_id",
                tables,
            ),
            keep_attrs,
        ),
    )

    candidates = {
        row["id"]: row
        for row in cypher.read_rows(
            "UNWIND $rows AS id\n"
            "MATCH (t:Table) WHERE t.id = id\n"
            "MATCH (t)-[:REPRESENTS]->(m:Term)\n"
            "WHERE m.source = $semantic\n"
            "RETURN DISTINCT m.id AS id, m.imported_id AS imported_id",
            tables,
            semantic=SEMANTIC_SOURCE,
        )
    }
    outside = {
        row["id"]
        for row in cypher.read_rows(
            "UNWIND $rows AS id\n"
            "MATCH (m:Term) WHERE m.id = id\n"
            "MATCH (t:Table)-[:REPRESENTS]->(m)\n"
            "RETURN m.id AS id, t.id AS table",
            sorted(candidates),
        )
        if row["table"] not in scoped
    }
    cypher.delete_nodes(
        TERM,
        _stale(
            (row for term_id, row in candidates.items() if term_id not in outside),
            keep_terms,
        ),
    )


def _import_terms(
    document: AutoOntologyModelDocument,
    id_map: dict[str, str],
    created: dict[str, int],
    skipped: dict[str, int],
    embed_buffer: ImportEmbedBuffer | None,
) -> None:
    terms = document.semantic_layer.terms
    term_results = _resolve_entities_batch(
        TERM,
        [
            (
                term.id,
                {
                    "name": term.name,
                    "description": term.description,
                    "source": SEMANTIC_SOURCE,
                    "generation_status": term.generation_status,
                    "generation_note": term.generation_note,
                },
            )
            for term in terms
        ],
    )

    wanted: set[tuple[str, str]] = set()
    newly_created: list[str] = []
    for term in terms:
        live_term_id, was_created = term_results[term.id]
        id_map[term.id] = live_term_id
        if was_created:
            created["terms"] += 1
            newly_created.append(live_term_id)
        else:
            skipped["terms"] += 1
        for table_id in term.represents:
            live_table_id = _remap_optional(id_map, table_id)
            if live_table_id is None:
                # A table from another database this term also represents. The
                # export records it on purpose; this document cannot create it.
                logger.debug(
                    "import: term %s represents out-of-scope table %s; skipping",
                    term.id,
                    table_id,
                )
                continue
            wanted.add((live_term_id, live_table_id))

    # The payload is authoritative about which tables represent a term, but
    # only for the tables it carries: a link to a table outside the document
    # stays. Only what differs is written, so a link that stays keeps its
    # stamp.
    yaml_table_ids, _ = _catalog_ids(document.data_layer.databases)
    document_tables = {id_map[table_id] for table_id in yaml_table_ids}
    live_terms = sorted({term_results[term.id][0] for term in terms})
    existing = {
        (row["term"], row["table"])
        for row in cypher.read_rows(
            "UNWIND $rows AS id\n"
            "MATCH (m:Term) WHERE m.id = id\n"
            "MATCH (t:Table)-[:REPRESENTS]->(m)\n"
            "RETURN m.id AS term, t.id AS table",
            live_terms,
        )
    }
    cypher.write_rows(
        "UNWIND $rows AS row\n"
        "MATCH (m:Term) WHERE m.id = row.term\n"
        "MATCH (t:Table)-[r:REPRESENTS]->(m)\n"
        "WHERE t.id = row.table\n"
        "DELETE r",
        [
            {"term": term_id, "table": table_id}
            for term_id, table_id in sorted(existing - wanted)
            if table_id in document_tables
        ],
    )
    _link(
        graph_schema.REPRESENTS,
        TABLE,
        TERM,
        [
            {"source": table_id, "target": term_id}
            for term_id, table_id in sorted(wanted - existing)
        ],
    )

    if embed_buffer is not None and newly_created:
        db_names = _database_names_for_terms(newly_created)
        for term in terms:
            live_term_id, was_created = term_results[term.id]
            if not was_created:
                continue
            embed_buffer.semantic_rows.extend(
                build_term_semantic_rows(
                    database_name=db_names.get(live_term_id, ""),
                    live_id=live_term_id,
                    name=term.name,
                    description=term.description,
                ),
            )


def _import_column_attributes(
    document: AutoOntologyModelDocument,
    id_map: dict[str, str],
    created: dict[str, int],
    skipped: dict[str, int],
    embed_buffer: ImportEmbedBuffer | None,
    column_meta: dict[str, ColumnCatalogMeta],
) -> None:
    attr_items: list[tuple[str, Row]] = []
    context: dict[str, Row] = {}

    for term in document.semantic_layer.terms:
        live_term_id = id_map[term.id]
        for attr in term.columns_attributes:
            col_ctx = column_meta.get(attr.column_id)
            # '' when the column is unknown: `table_id` is a plain property,
            # not a relationship. Bound once because the embedding context
            # needs the same value.
            live_table_id = id_map[col_ctx.table_yaml_id] if col_ctx else ""
            attr_items.append(
                (
                    attr.id,
                    {
                        "name": attr.name,
                        "description": attr.description,
                        "source": SEMANTIC_SOURCE,
                        "term_name": term.name,
                        "source_column": col_ctx.name if col_ctx else "",
                        "table_id": live_table_id,
                    },
                ),
            )
            context[attr.id] = {
                "attr": attr,
                "term": term,
                "col_ctx": col_ctx,
                "live_term_id": live_term_id,
                "live_table_id": live_table_id,
            }

    attr_results = _resolve_entities_batch(COLUMN_ATTRIBUTE, attr_items)

    has_attribute_rows: list[Row] = []
    property_of_rows: list[Row] = []
    for attr_id, (live_attr_id, was_created) in attr_results.items():
        ctx = context[attr_id]
        attr, term, col_ctx = ctx["attr"], ctx["term"], ctx["col_ctx"]
        id_map[attr_id] = live_attr_id
        (created if was_created else skipped)["column_attributes"] += 1

        has_attribute_rows.append(
            {"source": id_map[attr.column_id], "target": live_attr_id}
        )
        property_of_rows.append({"source": live_attr_id, "target": ctx["live_term_id"]})
        if was_created and embed_buffer is not None and col_ctx is not None:
            embed_buffer.semantic_rows.extend(
                build_column_attribute_semantic_rows(
                    database_name=col_ctx.database_name,
                    live_id=live_attr_id,
                    name=attr.name,
                    description=attr.description,
                    column_description=col_ctx.description,
                    term_name=term.name,
                    source_column=col_ctx.name,
                    table_id=ctx["live_table_id"],
                    table_name=col_ctx.table_name,
                    is_unique=col_ctx.is_unique,
                    sample_values=col_ctx.sample_values,
                    schema_name=col_ctx.schema_name,
                ),
            )

    _link(graph_schema.HAS_ATTRIBUTE, COLUMN, COLUMN_ATTRIBUTE, has_attribute_rows)
    # One Term per attribute: an attribute that has one keeps it, as the link
    # table's UNIQUE(attribute_id) left the existing row.
    cypher.write_rows(
        "UNWIND $rows AS row\n"
        "MATCH (a:ColumnAttribute) WHERE a.id = row.source\n"
        "MATCH (m:Term) WHERE m.id = row.target\n"
        "WITH a, m WHERE NOT EXISTS { MATCH (a)-[:PROPERTY_OF]->(:Term) }\n"
        "CREATE (a)-[r:PROPERTY_OF]->(m) SET r += $prov",
        property_of_rows,
    )


def _import_semantic_fks(
    document: AutoOntologyModelDocument, id_map: dict[str, str]
) -> None:
    rows = []
    for fk in document.semantic_layer.semantic_fks:
        column_id = _remap_optional(id_map, fk.column_id)
        attribute_id = _remap_optional(id_map, fk.column_attribute_id)
        if column_id is None or attribute_id is None:
            # The pair reaches an attribute whose term fell outside this export.
            logger.debug(
                "import: semantic fk %s -> %s is out of scope; skipping",
                fk.column_id,
                fk.column_attribute_id,
            )
            continue
        rows.append(
            {
                "source": column_id,
                "target": attribute_id,
                "value": fk.use_in_join_paths,
            }
        )
    _upsert_link(
        graph_schema.SEMANTIC_FK, COLUMN, COLUMN_ATTRIBUTE, "use_in_join_paths", rows
    )


def _cached_dialects_and_schemas(
    cache: dict[str | None, tuple[list[str], dict[str, Any]]],
    database_name: str | None,
) -> tuple[list[str], dict[str, Any]]:
    """Memoised ``(dialects, schemas)`` for the life of one import: building
    a database's catalog snapshot once is fine, hundreds of times is not."""
    if database_name not in cache:
        cache[database_name] = (get_dialects(database_name), get_schemas(database_name))
    return cache[database_name]


def _safe_cached_dialects_and_schemas(
    cache: dict[str | None, tuple[list[str], dict[str, Any]]],
    database_name: str | None,
) -> tuple[list[str], dict[str, Any]]:
    """Like :func:`_cached_dialects_and_schemas`, but never raises: the
    export's ``sql_column_is`` is best-effort. A failure is cached as empty
    dialects and schemas, so a broken database does not raise again for
    every statement that names it."""
    if database_name not in cache:
        try:
            cache[database_name] = (
                get_dialects(database_name),
                get_schemas(database_name),
            )
        except Exception:
            logger.debug(
                "Could not build dialects/schemas for database %r; "
                "sql_column_is will be empty for SQL referencing it",
                database_name,
                exc_info=True,
            )
            cache[database_name] = ([], {})
    return cache[database_name]


def _parsed(
    node_label: str,
    name: str,
    sql: str,
    database_name: str | None,
    schema_cache: dict[str | None, tuple[list[str], dict[str, Any]]],
) -> Any:
    """*sql* parsed against *database_name*'s catalog. Raises
    :class:`ModelImportValidationError` when it does not parse or names what
    the catalog does not have."""
    dialects, schemas = _cached_dialects_and_schemas(schema_cache, database_name)
    try:
        return validate_sql(sql, dialects, schemas)
    except SqlParseError as exc:
        raise ModelImportValidationError(f"{node_label} {name!r}: {exc}") from exc


def _persist_sql_object(
    *,
    query_obj: Any,
    node_label: str,
    node_id: str,
    name: str,
    description: str,
    sql: str,
    extra_props: Row | None = None,
) -> None:
    """Link the owner to its parsed statement through the catalog write path.

    Reuses ``add_query`` rather than writing the statement here, so an
    imported statement lands with the same table and column links an
    ingested one gets, which is what makes the SQL attribute show up in the
    exploration graph and the zone checks afterwards. The owner exists: it is
    found by id and left as it is.
    """
    props: Row = {"name": name, "description": description}
    if extra_props:
        props.update(extra_props)
    node = CatalogNode(
        name=name,
        label=node_label,
        props=props,
        existing_id=node_id,
        match_props={"id": node_id},
    )
    query_obj.sql_node.match_props = {"sql_full_query": sql}
    query_obj.edges.append((node, query_obj.sql_node, {Props.ANALYSIS_ID: node_id}))
    add_query(query_obj.get_edges())


def _import_sql_attributes(
    document: AutoOntologyModelDocument,
    id_map: dict[str, str],
    created: dict[str, int],
    skipped: dict[str, int],
    embed_buffer: ImportEmbedBuffer | None,
    term_names: dict[str, str],
    schema_cache: dict[str | None, tuple[list[str], dict[str, Any]]],
) -> None:
    grouped: list[tuple[str, ModelSqlAttribute]] = [
        (_YAML_KEY_TO_SOURCE[key], attr)
        for key in _YAML_SOURCE_KEYS
        for attr in getattr(document.semantic_layer.sql_attributes, key)
    ]
    found = _find_entities(SQL_ATTRIBUTE, (attr.id for _source, attr in grouped))
    id_map.update(found)
    pending: dict[str, tuple[str, ModelSqlAttribute]] = {}
    for source, attr in grouped:
        if attr.id in found or attr.id in pending:
            skipped["sql_attributes"] += 1
        else:
            pending[attr.id] = (source, attr)
    db_names = _database_names_for_terms(
        sorted({id_map[attr.term_id] for _source, attr in pending.values()})
    )

    for source, attr in pending.values():
        live_term_id = id_map[attr.term_id]
        database_name = db_names.get(live_term_id)
        query_obj = _parsed(
            SQL_ATTRIBUTE, attr.name, attr.sql, database_name, schema_cache
        )
        props = {
            "name": attr.name,
            "description": attr.description,
            "expression": attr.sql,
            "source": source,
        }
        # One transaction per attribute: committed without its statement, a
        # re-import would find it and never parse the SQL again.
        with graph_transaction():
            live_attr_id = _create_entities(SQL_ATTRIBUTE, [(attr.id, props)])[attr.id]
            _persist_sql_object(
                query_obj=query_obj,
                node_label=SQL_ATTRIBUTE,
                node_id=live_attr_id,
                name=attr.name,
                description=attr.description,
                sql=attr.sql,
                extra_props={"expression": attr.sql, "source": source},
            )
            link_to_term(live_attr_id, live_term_id)
        id_map[attr.id] = live_attr_id
        created["sql_attributes"] += 1
        if embed_buffer is not None:
            embed_buffer.semantic_rows.append(
                build_sql_attribute_semantic_row(
                    live_id=live_attr_id,
                    name=attr.name,
                    description=attr.description,
                    term_name=term_names.get(attr.term_id, ""),
                    sql=attr.sql,
                    database_name=database_name,
                ),
            )


def _import_custom_analyses(
    document: AutoOntologyModelDocument,
    id_map: dict[str, str],
    created: dict[str, int],
    skipped: dict[str, int],
    embed_buffer: ImportEmbedBuffer | None,
    schema_cache: dict[str | None, tuple[list[str], dict[str, Any]]],
) -> None:
    analyses = document.semantic_layer.custom_analyses
    found = _find_entities(CUSTOM_ANALYSIS, (analysis.id for analysis in analyses))
    id_map.update(found)
    pending: dict[str, ModelCustomAnalysis] = {}
    for analysis in analyses:
        if analysis.id in found or analysis.id in pending:
            skipped["custom_analyses"] += 1
        else:
            pending[analysis.id] = analysis
    live_column = {
        analysis.id: _remap_optional(id_map, analysis.sql_column_is[0])
        if analysis.sql_column_is
        else None
        for analysis in pending.values()
    }
    db_names = _database_names_for_columns(
        sorted({column_id for column_id in live_column.values() if column_id})
    )

    for analysis in pending.values():
        column_id = live_column[analysis.id]
        database_name = db_names.get(column_id) if column_id else None
        query_obj = _parsed(
            CUSTOM_ANALYSIS, analysis.name, analysis.sql, database_name, schema_cache
        )
        props = {"name": analysis.name, "description": analysis.description}
        # One transaction per analysis, for the reason given on SQL attributes.
        with graph_transaction():
            live_ca_id = _create_entities(CUSTOM_ANALYSIS, [(analysis.id, props)])[
                analysis.id
            ]
            _persist_sql_object(
                query_obj=query_obj,
                node_label=CUSTOM_ANALYSIS,
                node_id=live_ca_id,
                name=analysis.name,
                description=analysis.description,
                sql=analysis.sql,
            )
        id_map[analysis.id] = live_ca_id
        created["custom_analyses"] += 1
        if embed_buffer is not None:
            embed_buffer.semantic_rows.append(
                build_custom_analysis_semantic_row(
                    live_id=live_ca_id,
                    name=analysis.name,
                    description=analysis.description,
                    sql=analysis.sql,
                    database_name=database_name,
                ),
            )
