# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""One renderer per kind: the document of each object, from the graph alone.

Every renderer reads only the graph bound to the calling context
(:func:`auto_ontology.store.context.graph`), never a source, a request or a
data frame, so the same graph gives the same documents: the writer's candidate
while it writes, an accepted checkpoint at a rebuild, the caller's snapshot at
a search. Where an object has several links of a kind, the choice is fixed:

  Term             database: the lowest-id database among its tables; the
                   schema names: those of its tables in that database, sorted
  ColumnAttribute  its column: the lowest-id one that has it; its Term: the
                   one it is a property of; the family: the smallest prefix
  Table, Column    the columns of a table by ordinal position, name, id; a
                   column's description is its own, else that of the
                   lowest-id attribute it has, else of one it references
  SqlAttribute     its Term: the lowest-id one; its statement: the lowest-id
                   one; database: the first by name among the databases its
                   statements read, else the lowest-id database of its Term's
                   tables
  CustomAnalysis   its statement: the lowest-id one; database: the first by
                   name among the databases its statements read, else the
                   database of its semantic-layer query
  PqlAnalysis      no database: retrieved for PQL generation, unscoped

The text templates are those of the builders the renderers replaced. A change
of a kind's text or metadata bumps its renderer's version, which changes every
fingerprint of the kind, so the next reconciliation embeds them again.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from auto_ontology.dal.schema import ANALYSIS_STATE_CERTIFIED
from auto_ontology.dal.custom_analyses import _semantic_query_text
from auto_ontology.store import cypher, graph_schema
from auto_ontology.utils.embedding_rows import (
    build_column_text,
    build_embed_row,
    build_table_text,
)
from auto_ontology.utils.sample_values import stringify_sample_values
from auto_ontology.vectors.documents import (
    DATA,
    SEMANTIC,
    Document,
    EmbeddingSpace,
    document,
)

Row = dict[str, Any]

TERM = graph_schema.TERM
COLUMN_ATTRIBUTE = graph_schema.COLUMN_ATTRIBUTE
TABLE = graph_schema.TABLE
COLUMN = graph_schema.COLUMN
SQL_ATTRIBUTE = graph_schema.SQL_ATTRIBUTE
CUSTOM_ANALYSIS = graph_schema.CUSTOM_ANALYSIS
PQL_ANALYSIS = graph_schema.PQL_ANALYSIS

#: Every kind that has vectors, in the order a full pass renders them.
KINDS = (
    TERM,
    COLUMN_ATTRIBUTE,
    TABLE,
    COLUMN,
    SQL_ATTRIBUTE,
    CUSTOM_ANALYSIS,
    PQL_ANALYSIS,
)

#: Opens the sample values in a ColumnAttribute's text.
SAMPLE_VALUES_MARKER = "Sample values:"

# Longest sample value kept in an attribute's text: an ordinary column's, and
# a JSON column's, whose samples are ``key [e.g. 'value']`` strings.
_MAX_SAMPLE_LEN = 30
MAX_JSON_SAMPLE_LEN = 60

_decode_query = graph_schema.node(CUSTOM_ANALYSIS).property("structured_query").decode

HAS_ATTRIBUTE = graph_schema.HAS_ATTRIBUTE
HAS_SQL = graph_schema.HAS_SQL
MEMBER_OF = graph_schema.MEMBER_OF
PROPERTY_OF = graph_schema.PROPERTY_OF
REPRESENTS = graph_schema.REPRESENTS
SEMANTIC_FK = graph_schema.SEMANTIC_FK
#: A statement to a table it reads.
SQL_READS = "SQL"

#: The database ``d`` and schema ``s`` of a bound table ``x``.
_PARENTS = "MATCH (s:Schema)-[:CONTAINS]->(x)\nMATCH (d:Database)-[:CONTAINS]->(s)\n"


def _match(
    variable: str, label: str, ids: Collection[str] | None, *conditions: str
) -> tuple[str, Row]:
    """``MATCH`` of every node of ``label``, or of those in ``ids``, as
    ``variable``, with ``conditions``; and its parameters."""
    where = list(conditions)
    parameters: Row = {}
    if ids is not None:
        where.insert(0, f"{variable}.id IN $ids")
        parameters["ids"] = sorted(set(ids))
    clause = f"MATCH ({variable}:{label})\n"
    if where:
        clause += "WHERE " + " AND ".join(where) + "\n"
    return clause, parameters


def _present() -> frozenset[str]:
    """The relationship types the bound graph has at least one of."""
    return frozenset(
        row["type"]
        for row in cypher.read(
            "CALL db.relationshipTypes() YIELD relationshipType "
            "RETURN relationshipType AS type"
        )
    )


def _read(
    present: frozenset[str], kinds: Iterable[str], statement: str, **parameters: Any
) -> list[Row]:
    """:func:`cypher.read`, or no rows without a statement when the graph has
    no relationship of one of ``kinds``: relate 1.4.0 expands a bound node
    over a type the store has none of by a scan, about 2 ms a row."""
    if not set(kinds) <= present:
        return []
    return cypher.read(statement, **parameters)


def _by_id(rows: Iterable[Row]) -> dict[str, list[Row]]:
    grouped: dict[str, list[Row]] = defaultdict(list)
    for row in rows:
        grouped[row["id"]].append(row)
    return grouped


def _non_blank(text: str | None) -> str | None:
    stripped = (text or "").strip(" ")
    return stripped or None


def _first_description(pairs: Iterable[Sequence[Any]]) -> str | None:
    described = [pair for pair in pairs if _non_blank(pair[1]) is not None]
    return min(described, key=lambda pair: pair[0])[1] if described else None


def _lowest_statement(statements: Iterable[Sequence[Any]]) -> str | None:
    pairs = list(statements)
    return min(pairs, key=lambda pair: pair[0])[1] if pairs else None


def _row(text: str, path: str, fields: Row) -> Row:
    return {
        "text": text.strip(),
        "path": path,
        "page_number": -1,
        "metadata": {**fields, "content_metadata": dict(fields)},
    }


def _format_sample_values(raw: Any, data_type: str | None) -> str:
    max_len = (
        MAX_JSON_SAMPLE_LEN if "json" in (data_type or "").lower() else _MAX_SAMPLE_LEN
    )
    values = stringify_sample_values(raw, max_len=max_len)
    if not values:
        return ""
    return f" {SAMPLE_VALUES_MARKER} " + ", ".join(values) + "."


# ---------------------------------------------------------------------------
# Semantic layer: Term and ColumnAttribute
# ---------------------------------------------------------------------------


def _terms(ids: Collection[str] | None) -> list[Row]:
    match, parameters = _match("t", TERM, ids)
    terms = cypher.read(
        f"{match}RETURN t.id AS id, t.name AS name, t.description AS description\n"
        "ORDER BY id",
        **parameters,
    )
    homes = _by_id(
        _read(
            _present(),
            [REPRESENTS],
            f"{match}MATCH (x:Table)-[:REPRESENTS]->(t)\n{_PARENTS}"
            "RETURN t.id AS id, d.id AS database_id, d.name AS database_name,\n"
            "  s.name AS schema_name",
            **parameters,
        )
    )
    rows: list[Row] = []
    for term in terms:
        name = term["name"]
        if not name:
            continue
        places = homes.get(term["id"], [])
        home = min(places, key=lambda place: place["database_id"]) if places else None
        path = f"semantic:term:{name}"
        fields: Row = {
            "label": TERM,
            "name": name,
            "database_name": home["database_name"] if home else None,
            "source_path": path,
            "id": term["id"],
        }
        schema_names = sorted(
            {
                place["schema_name"]
                for place in places
                if home
                and place["database_id"] == home["database_id"]
                and place["schema_name"]
            }
        )
        if schema_names:
            fields["schema_names"] = schema_names
        rows.append(_row(f"Term: {name}. {term['description'] or ''}", path, fields))
    return rows


def _column_attributes(ids: Collection[str] | None) -> list[Row]:
    match, parameters = _match("a", COLUMN_ATTRIBUTE, ids)
    attributes = cypher.read(
        f"{match}RETURN a.id AS id, a.name AS name, a.term_name AS term_name,\n"
        "  a.source_column AS source_column, a.datatype AS datatype\n"
        "ORDER BY id",
        **parameters,
    )
    present = _present()
    owners = {
        row["id"]: row
        for row in _read(
            present,
            [PROPERTY_OF],
            f"{match}MATCH (a)-[:PROPERTY_OF]->(t:Term)\n"
            "RETURN a.id AS id, t.id AS term_id, t.name AS term_name,\n"
            "  t.synonyms AS synonyms",
            **parameters,
        )
    }
    families = _by_id(
        _read(
            present,
            [MEMBER_OF],
            "MATCH (t:Term) WHERE t.id IN $terms\n"
            "MATCH (t)-[:MEMBER_OF]->(f:TermFamily)\n"
            "RETURN t.id AS id, f.prefix AS prefix",
            terms=sorted({owner["term_id"] for owner in owners.values()}),
        )
    )
    columns = _by_id(
        _read(
            present,
            [HAS_ATTRIBUTE],
            f"{match}MATCH (c:Column)-[:HAS_ATTRIBUTE]->(a)\n"
            f"MATCH (x:Table)-[:CONTAINS]->(c)\n{_PARENTS}"
            "RETURN a.id AS id, c.id AS column_id,\n"
            "  c.description AS column_description,\n"
            "  c.sample_values AS sample_values, c.is_unique AS is_unique,\n"
            "  x.id AS table_id, x.name AS table_name, s.name AS schema_name,\n"
            "  d.name AS database_name",
            **parameters,
        )
    )
    rows: list[Row] = []
    for attribute in attributes:
        name = attribute["name"]
        if not name:
            continue
        owner = owners.get(attribute["id"], {})
        found = columns.get(attribute["id"], [])
        column = min(found, key=lambda row: row["column_id"]) if found else {}
        term_name = attribute["term_name"] or owner.get("term_name") or ""
        synonyms = owner.get("synonyms") or []
        synonym_suffix = f" ({', '.join(synonyms)})" if synonyms else ""
        family = min(
            (
                row["prefix"]
                for row in families.get(owner.get("term_id"), [])
                if row["prefix"] is not None
            ),
            default=None,
        )
        family_suffix = f", family {family}" if family else ""
        samples = _format_sample_values(
            column.get("sample_values"), attribute["datatype"]
        )
        text = (
            f"ColumnAttribute: {name} of Term {term_name}{synonym_suffix}"
            f"{family_suffix}. {column.get('column_description') or ''}{samples}"
        )
        path = f"semantic:attr:{attribute['id']}"
        fields: Row = {
            "label": COLUMN_ATTRIBUTE,
            "name": name,
            "term_name": term_name,
            "source_column": attribute["source_column"],
            "table_id": column.get("table_id"),
            "table_name": column.get("table_name"),
            "is_unique": column.get("is_unique"),
            "database_name": column.get("database_name"),
            "source_path": path,
        }
        if column.get("schema_name"):
            fields["schema_name"] = column["schema_name"]
        if attribute["datatype"]:
            fields["data_type"] = attribute["datatype"]
        fields["id"] = attribute["id"]
        rows.append(_row(text, path, fields))
    return rows


# ---------------------------------------------------------------------------
# Data layer: Table and Column
# ---------------------------------------------------------------------------

_CATALOG_COLUMN = (
    "RETURN c.id AS id, c.name AS name, c.data_type AS data_type,\n"
    "  c.description AS description, c.sample_values AS sample_values,\n"
    "  c.ordinal_position AS position,\n"
    "  x.id AS table_id, x.name AS table_name, s.name AS schema_name,\n"
    "  d.name AS database_name"
)


def _attribute_descriptions(
    present: frozenset[str], kind: str, column_ids: list[str] | None
) -> dict[str, list[Row]]:
    """``[id, description]`` of the attributes each column has (``kind``
    ``HAS_ATTRIBUTE``) or references (``SEMANTIC_FK``), of every column or of
    ``column_ids``."""
    match = (
        f"MATCH (c:Column)-[:{kind}]->(a:ColumnAttribute)\n"
        if column_ids is None
        else f"MATCH (c:Column) WHERE c.id IN $ids\nMATCH (c)-[:{kind}]->(a:ColumnAttribute)\n"
    )
    found: dict[str, list[Row]] = defaultdict(list)
    for row in _read(
        present,
        [kind],
        f"{match}RETURN c.id AS id, a.id AS attribute_id, a.description AS description",
        ids=column_ids,
    ):
        found[row["id"]].append([row["attribute_id"], row["description"]])
    return found


def _catalog_columns(anchor: str, parameters: Row, every: bool) -> list[Row]:
    """The columns ``anchor`` binds as ``c`` with their table ``x``, each with
    its description: its own, else that of the lowest-id attribute it has,
    else of one it references. ``every`` says that ``anchor`` binds every
    column."""
    found = cypher.read(f"{anchor}{_PARENTS}{_CATALOG_COLUMN}", **parameters)
    present = _present()
    column_ids = None if every else [row["id"] for row in found]
    own = _attribute_descriptions(present, HAS_ATTRIBUTE, column_ids)
    referenced = _attribute_descriptions(present, SEMANTIC_FK, column_ids)
    return [
        {
            **row,
            "description": _non_blank(row["description"])
            or _first_description(own.get(row["id"], []))
            or _first_description(referenced.get(row["id"], [])),
        }
        for row in found
    ]


def _column_order(column: Row) -> tuple[Any, ...]:
    position = column["position"]
    return (position is None, position or 0, column["name"] or "", column["id"])


def _columns(ids: Collection[str] | None) -> list[Row]:
    match, parameters = _match("c", COLUMN, ids)
    found = _catalog_columns(
        f"{match}MATCH (x:Table)-[:CONTAINS]->(c)\n", parameters, ids is None
    )
    rows: list[Row] = []
    for column in sorted(found, key=lambda row: row["id"]):
        name = str(column["name"])
        schema_name = str(column["schema_name"])
        description = column["description"]
        text = build_column_text(
            column_name=name,
            column_description="" if description is None else description.strip(),
            data_type=(
                "" if column["data_type"] is None else str(column["data_type"]).strip()
            ),
            sample_values=(stringify_sample_values(column["sample_values"]) or [])[:5],
            table_name=str(column["table_name"]),
            schema_name=schema_name,
            database_name=column["database_name"],
        )
        rows.append(
            build_embed_row(
                text=text,
                node_id=column["id"],
                label=COLUMN,
                name=name,
                schema_name=schema_name,
                database_name=column["database_name"],
            )
        )
    return rows


def _tables(ids: Collection[str] | None) -> list[Row]:
    match, parameters = _match("x", TABLE, ids)
    tables = cypher.read(
        f"{match}{_PARENTS}"
        "RETURN x.id AS id, x.name AS name, x.description AS description,\n"
        "  s.name AS schema_name, d.name AS database_name\n"
        "ORDER BY id",
        **parameters,
    )
    columns = defaultdict(list)
    for column in _catalog_columns(
        f"{match}MATCH (x)-[:CONTAINS]->(c:Column)\n", parameters, ids is None
    ):
        columns[column["table_id"]].append(column)
    rows: list[Row] = []
    for table in tables:
        name = str(table["name"])
        schema_name = str(table["schema_name"])
        text = build_table_text(
            table_name=name,
            table_description=(
                "" if table["description"] is None else table["description"].strip()
            ),
            columns=[
                {
                    "column_name": column["name"],
                    "data_type": column["data_type"],
                    "description": column["description"],
                }
                for column in sorted(columns[table["id"]], key=_column_order)
            ],
            schema_name=schema_name,
            database_name=table["database_name"],
        )
        rows.append(
            build_embed_row(
                text=text,
                node_id=table["id"],
                label=TABLE,
                name=name,
                schema_name=schema_name,
                database_name=table["database_name"],
            )
        )
    return rows


# ---------------------------------------------------------------------------
# Analyses: SqlAttribute, CustomAnalysis, PqlAnalysis
# ---------------------------------------------------------------------------


def _statements(
    present: frozenset[str], match: str, variable: str, parameters: Row
) -> dict[str, list[Row]]:
    """``[id, text]`` of the statements of each bound ``variable``, by its id."""
    found: dict[str, list[Row]] = defaultdict(list)
    for row in _read(
        present,
        [HAS_SQL],
        f"{match}MATCH ({variable})-[:HAS_SQL]->(s:Sql)\n"
        f"RETURN {variable}.id AS id, s.id AS sql_id, s.sql_full_query AS text",
        **parameters,
    ):
        found[row["id"]].append([row["sql_id"], row["text"]])
    return found


def _databases_read(
    present: frozenset[str], match: str, variable: str, parameters: Row
) -> dict[str, str]:
    """The first database by name among those the statements of each bound
    ``variable`` read, by its id."""
    first: dict[str, str] = {}
    for row in _read(
        present,
        [HAS_SQL, SQL_READS],
        f"{match}MATCH ({variable})-[:HAS_SQL]->(sql:Sql)\n"
        f"MATCH (sql)-[:SQL]->(x:Table)\n{_PARENTS}"
        f"RETURN DISTINCT {variable}.id AS id, d.name AS database_name",
        **parameters,
    ):
        held = first.get(row["id"])
        if held is None or row["database_name"] < held:
            first[row["id"]] = row["database_name"]
    return first


def _analysis_fields(node_id: str, label: str, name: str, database: str | None) -> Row:
    return {
        "id": node_id,
        "label": label,
        "name": name,
        "source_path": f"auto_ontology:{node_id}",
        "database_name": database,
    }


def _sql_attributes(ids: Collection[str] | None) -> list[Row]:
    match, parameters = _match("q", SQL_ATTRIBUTE, ids)
    present = _present()
    statements = _statements(present, match, "q", parameters)
    found = _by_id(
        row
        for row in _read(
            present,
            [PROPERTY_OF],
            f"{match}MATCH (q)-[:PROPERTY_OF]->(t:Term)\n"
            "RETURN q.id AS id, q.name AS name, q.description AS description,\n"
            "  q.source AS source, t.id AS term_id, t.name AS term_name",
            **parameters,
        )
        if row["id"] in statements
    )
    read = _databases_read(present, match, "q", parameters)
    homes = _by_id(
        _read(
            present,
            [PROPERTY_OF, REPRESENTS],
            f"{match}MATCH (q)-[:PROPERTY_OF]->(t:Term)\n"
            f"MATCH (x:Table)-[:REPRESENTS]->(t)\n{_PARENTS}"
            "RETURN q.id AS id, t.id AS term_id, d.id AS database_id,\n"
            "  d.name AS database_name",
            **parameters,
        )
    )
    rows: list[Row] = []
    for node_id in sorted(found):
        attribute = min(found[node_id], key=lambda row: row["term_id"])
        database = read.get(node_id)
        if database is None:
            places = [
                place
                for place in homes.get(node_id, [])
                if place["term_id"] == attribute["term_id"]
            ]
            if places:
                database = min(places, key=lambda p: p["database_id"])["database_name"]
        description = attribute["description"]
        text = f"sql_attribute: {attribute['name']}"
        if description is not None and str(description).strip():
            text += f", description: {description}"
        text += f", term: {attribute['term_name']}"
        text += f", sql: {_lowest_statement(statements[node_id])}"
        fields = _analysis_fields(node_id, SQL_ATTRIBUTE, attribute["name"], database)
        fields["source"] = attribute["source"] or ""
        rows.append(_row(text, fields["source_path"], fields))
    return rows


def _custom_analyses(ids: Collection[str] | None) -> list[Row]:
    match, parameters = _match("ca", CUSTOM_ANALYSIS, ids)
    present = _present()
    statements = _statements(present, match, "ca", parameters)
    analyses = [
        analysis
        for analysis in cypher.read(
            f"{match}RETURN ca.id AS id, ca.name AS name,\n"
            "  ca.description AS description, ca.state AS state,\n"
            "  ca.structured_query AS structured_query\n"
            "ORDER BY id",
            **parameters,
        )
        if analysis["id"] in statements
        or (
            analysis["structured_query"] is not None
            and analysis["state"] == ANALYSIS_STATE_CERTIFIED
        )
    ]
    read = _databases_read(present, match, "ca", parameters)
    rows: list[Row] = []
    for analysis in analyses:
        sql = _lowest_statement(statements.get(analysis["id"], []))
        query = _decode_query(analysis["structured_query"]) or {}
        description = analysis["description"]
        text = f"custom_analysis: {analysis['name']}"
        if description is not None and str(description).strip():
            text += f", description: {description}"
        if sql is not None:
            text += f", sql: {sql}"
        elif query:
            text += f", semantic_query: {_semantic_query_text(query)}"
        database = read.get(analysis["id"]) or query.get("database")
        fields = _analysis_fields(
            analysis["id"], CUSTOM_ANALYSIS, analysis["name"], database
        )
        rows.append(_row(text, fields["source_path"], fields))
    return rows


def _pql_analyses(ids: Collection[str] | None) -> list[Row]:
    match, parameters = _match("p", PQL_ANALYSIS, ids)
    rows: list[Row] = []
    for analysis in cypher.read(
        f"{match}RETURN p.id AS id, p.name AS name, p.description AS description\n"
        "ORDER BY id",
        **parameters,
    ):
        text = analysis["name"]
        description = analysis["description"]
        if description is not None and str(description).strip():
            text += f": {description}"
        fields = _analysis_fields(analysis["id"], PQL_ANALYSIS, analysis["name"], None)
        rows.append(_row(text, fields["source_path"], fields))
    return rows


# ---------------------------------------------------------------------------
# All kinds
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Renderer:
    kind: str
    collection: str
    #: Bumped when the kind's text or metadata changes.
    version: int
    #: The embedding rows of every object of the kind, or of those of the ids
    #: given that exist and have a document, by id.
    rows: Callable[[Collection[str] | None], list[Row]]


RENDERERS: dict[str, Renderer] = {
    renderer.kind: renderer
    for renderer in (
        Renderer(TERM, SEMANTIC, 1, _terms),
        Renderer(COLUMN_ATTRIBUTE, SEMANTIC, 1, _column_attributes),
        Renderer(TABLE, DATA, 1, _tables),
        Renderer(COLUMN, DATA, 1, _columns),
        Renderer(SQL_ATTRIBUTE, SEMANTIC, 1, _sql_attributes),
        Renderer(CUSTOM_ANALYSIS, SEMANTIC, 1, _custom_analyses),
        Renderer(PQL_ANALYSIS, SEMANTIC, 1, _pql_analyses),
    )
}


def version(kind: str) -> int:
    """The renderer version of ``kind``; 0 for a kind no renderer makes."""
    renderer = RENDERERS.get(kind)
    return renderer.version if renderer else 0


def rows(kind: str, ids: Collection[str] | None = None) -> list[Row]:
    """The embedding rows of ``kind`` (every object, or those of ``ids``), as
    today's builders shape them, from the bound graph. Raises ``KeyError``
    for a kind without a renderer, and what the graph raises."""
    return RENDERERS[kind].rows(ids)


def documents(
    kinds: Sequence[str] = KINDS, ids: Mapping[str, Collection[str]] | None = None
) -> list[Document]:
    """The documents of ``kinds``, from the bound graph: of every object, or
    with ``ids`` of the objects listed per kind. An object that is gone, or
    that has no document (a SqlAttribute without a statement or a Term, a
    CustomAnalysis without a statement or a certified query), is left out."""
    found: list[Document] = []
    for kind in kinds:
        wanted = None if ids is None else ids.get(kind)
        if ids is not None and not wanted:
            continue
        renderer = RENDERERS[kind]
        for row in renderer.rows(wanted):
            made = document(
                row, collection=renderer.collection, renderer=renderer.version
            )
            if made is not None:
                found.append(made)
    return found


def _ids(
    present: frozenset[str], kinds: Iterable[str], statement: str, **parameters: Any
) -> set[str]:
    return {row["id"] for row in _read(present, kinds, statement, **parameters)}


def database_ids(database_name: str) -> dict[str, set[str]]:
    """The objects of each kind whose document belongs to ``database_name``
    in the bound graph: its Tables and Columns, the Terms its tables
    represent, the ColumnAttributes of its columns, and the SqlAttributes and
    CustomAnalyses whose statements read its tables or, for a SqlAttribute,
    whose Term it is. A PqlAnalysis has no database."""
    tables = (
        "MATCH (d:Database) WHERE d.name = $name\n"
        "MATCH (d)-[:CONTAINS]->(s:Schema)\n"
        "MATCH (s)-[:CONTAINS]->(x:Table)\n"
    )
    columns = f"{tables}MATCH (x)-[:CONTAINS]->(c:Column)\n"
    present = _present()
    found = {
        TABLE: _ids(
            present, ["CONTAINS"], f"{tables}RETURN x.id AS id", name=database_name
        ),
        COLUMN: _ids(
            present, ["CONTAINS"], f"{columns}RETURN c.id AS id", name=database_name
        ),
        TERM: _ids(
            present,
            [REPRESENTS],
            f"{tables}MATCH (x)-[:REPRESENTS]->(t:Term)\nRETURN DISTINCT t.id AS id",
            name=database_name,
        ),
        COLUMN_ATTRIBUTE: _ids(
            present,
            [HAS_ATTRIBUTE],
            f"{columns}MATCH (c)-[:HAS_ATTRIBUTE]->(a:ColumnAttribute)\n"
            "RETURN DISTINCT a.id AS id",
            name=database_name,
        ),
    }
    reading = f"{tables}MATCH (sql:Sql)-[:{SQL_READS}]->(x)\n"
    found[SQL_ATTRIBUTE] = _ids(
        present,
        [SQL_READS, HAS_SQL],
        f"{reading}MATCH (q:SqlAttribute)-[:HAS_SQL]->(sql)\nRETURN DISTINCT q.id AS id",
        name=database_name,
    ) | _ids(
        present,
        [REPRESENTS, PROPERTY_OF],
        f"{tables}MATCH (x)-[:REPRESENTS]->(t:Term)\n"
        "MATCH (q:SqlAttribute)-[:PROPERTY_OF]->(t)\nRETURN DISTINCT q.id AS id",
        name=database_name,
    )
    found[CUSTOM_ANALYSIS] = _ids(
        present,
        [SQL_READS, HAS_SQL],
        f"{reading}MATCH (ca:CustomAnalysis)-[:HAS_SQL]->(sql)\n"
        "RETURN DISTINCT ca.id AS id",
        name=database_name,
    )
    return found


def dependents(ids: Mapping[str, Collection[str]]) -> dict[str, set[str]]:
    """``ids`` with the objects whose documents read what an edit of them
    changes, in the bound graph: a Term's ColumnAttributes and SqlAttributes
    (its name and synonyms), a Column's Table and ColumnAttributes (its
    description and samples), and a ColumnAttribute's Columns and their
    Tables (its description stands in for a column's that has none). One
    step from the objects listed, never two."""
    listed = {kind: sorted(set(found)) for kind, found in ids.items() if found}
    found = {kind: set(ids) for kind, ids in listed.items()}
    present = _present()

    def add(kind: str, more: set[str]) -> None:
        if more:
            found.setdefault(kind, set()).update(more)

    if terms := listed.get(TERM):
        owned = "MATCH (t:Term) WHERE t.id IN $ids\n"
        add(
            COLUMN_ATTRIBUTE,
            _ids(
                present,
                [PROPERTY_OF],
                f"{owned}MATCH (a:ColumnAttribute)-[:PROPERTY_OF]->(t)\nRETURN a.id AS id",
                ids=terms,
            ),
        )
        add(
            SQL_ATTRIBUTE,
            _ids(
                present,
                [PROPERTY_OF],
                f"{owned}MATCH (q:SqlAttribute)-[:PROPERTY_OF]->(t)\nRETURN q.id AS id",
                ids=terms,
            ),
        )

    def tables_of(columns: list[str]) -> set[str]:
        return _ids(
            present,
            ["CONTAINS"],
            "MATCH (c:Column) WHERE c.id IN $ids\n"
            "MATCH (x:Table)-[:CONTAINS]->(c)\nRETURN x.id AS id",
            ids=columns,
        )

    if attributes := listed.get(COLUMN_ATTRIBUTE):
        reading: set[str] = set()
        for kind in (HAS_ATTRIBUTE, SEMANTIC_FK):
            reading |= _ids(
                present,
                [kind],
                "MATCH (a:ColumnAttribute) WHERE a.id IN $ids\n"
                f"MATCH (c:Column)-[:{kind}]->(a)\nRETURN c.id AS id",
                ids=attributes,
            )
        add(COLUMN, reading)
        add(TABLE, tables_of(sorted(reading)))
    if columns := listed.get(COLUMN):
        owned = "MATCH (c:Column) WHERE c.id IN $ids\n"
        add(TABLE, tables_of(columns))
        add(
            COLUMN_ATTRIBUTE,
            _ids(
                present,
                [HAS_ATTRIBUTE],
                f"{owned}MATCH (c)-[:HAS_ATTRIBUTE]->(a:ColumnAttribute)\n"
                "RETURN a.id AS id",
                ids=columns,
            ),
        )
    return found


def fingerprints(
    ids: Mapping[str, Collection[str]], space: EmbeddingSpace
) -> dict[str, str]:
    """The fingerprint each listed object has in the bound graph, by id; an
    object without a document is absent."""
    return {made.id: made.fingerprint(space) for made in documents(list(ids), ids)}
