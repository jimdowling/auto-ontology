# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Reads the store's logical state after a step, without the step's help.

Two independent views, captured together and compared separately:

* **The graph** (:func:`read_graph`): every object by kind with its properties,
  and every relationship by kind. On RonDB this is a **direct table read**, the
  only one in the write golden, and it is confined to :func:`_rows`. It exists
  because joins hide exactly what a broken write leaves behind: an attribute
  with no term, a statement nothing links to, a label on an object no list
  shows. With ``AUTO_ONTOLOGY_DAL=graph`` it reads every node and relationship
  of the bound graph instead (:func:`_relate_graph`) and returns the same
  :class:`Graph`: the kinds and property names are the contract, the tables
  are not.
* **The public reads** (:func:`read_public`): what the application's own read
  functions answer afterwards, each under the order it promises.

Neither view takes anything from the write's return value. Ids are bound from
the graph, so an id a write returns that no object carries is an error.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass, field
from typing import Any

from sqlalchemy import Table, select

from dev_tools.fixtures.write_golden.normalise import (
    Binder,
    Normaliser,
    OracleError,
    OrderError,
    exact,
    graph_slot,
    ordered,
)

Row = dict[str, Any]


@dataclass
class Graph:
    """The store as objects and relationships, ids and timestamps still raw."""

    #: ``{kind: {id: properties}}``.
    nodes: dict[str, dict[str, Row]] = field(default_factory=dict)
    #: ``{kind: [(source id, target id, properties)]}``.
    links: dict[str, list[tuple[str, str, Row]]] = field(default_factory=dict)
    #: ``(kind, natural key, id)`` of every node, which is what an id is bound by.
    identities: list[tuple[str, str, str]] = field(default_factory=list)


# ---------------------------------------------------------------------------
# The graph, read directly from the tables
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _NodeTable:
    kind: str
    attribute: str
    #: ``(foreign key column, parent kind)`` for a contained object.
    parent: tuple[str, str] | None = None
    key: Callable[[Row], str] = lambda row: str(row["name"])


@dataclass(frozen=True)
class _LinkTable:
    kind: str
    attribute: str
    source: str
    target: str


def _statement_key(row: Row) -> str:
    text = " ".join(str(row["sql_full_query"]).split())
    return f"{text[:48]}~{hashlib.md5(text.encode()).hexdigest()[:6]}"


_NODE_TABLES = (
    _NodeTable("Database", "catalog_database"),
    _NodeTable("Schema", "catalog_schema", ("database_id", "Database")),
    _NodeTable("Table", "catalog_table", ("schema_id", "Schema")),
    _NodeTable("Column", "catalog_column", ("table_id", "Table")),
    _NodeTable("Sql", "sql_query", key=_statement_key),
    _NodeTable("Term", "term"),
    _NodeTable(
        "ColumnAttribute",
        "column_attribute",
        key=lambda row: f"{row['term_name']}/{row['name']}@{row['source_column']}",
    ),
    _NodeTable("SqlAttribute", "sql_attribute"),
    _NodeTable("CustomAnalysis", "custom_analysis"),
    _NodeTable("PqlAnalysis", "pql_analysis"),
    _NodeTable("TextAttribute", "text_attribute"),
    _NodeTable("Analysis", "analysis"),
    _NodeTable("Zone", "zone"),
    _NodeTable("Tag", "tag"),
    _NodeTable("Rule", "rule"),
    _NodeTable("Group", "user_group"),
    _NodeTable("Acronym", "acronyms"),
)

_LINK_TABLES = (
    _LinkTable(
        "FOREIGN_KEY", "column__foreign_key", "source_column_id", "target_column_id"
    ),
    _LinkTable("COLUMN_JOIN", "column__join", "source_column_id", "target_column_id"),
    _LinkTable("COLUMN_UNION", "column__union", "source_column_id", "target_column_id"),
    _LinkTable("TABLE_JOIN", "table__join", "source_table_id", "target_table_id"),
    _LinkTable("SQL_READS_TABLE", "sql_query__table", "sql_query_id", "table_id"),
    _LinkTable("SQL_READS_COLUMN", "sql_query__column", "sql_query_id", "column_id"),
    _LinkTable("REPRESENTS", "table__term", "table_id", "term_id"),
    _LinkTable("PROPERTY_OF", "column_attribute__term", "attribute_id", "term_id"),
    _LinkTable("HAS_ATTRIBUTE", "column__has_attribute", "column_id", "attribute_id"),
    _LinkTable("SEMANTIC_FK", "column__semantic_fk", "column_id", "attribute_id"),
    _LinkTable("SQL_PROPERTY_OF", "sql_attribute__term", "attribute_id", "term_id"),
    _LinkTable(
        "ATTRIBUTE_HAS_SQL", "sql_attribute__sql", "attribute_id", "sql_query_id"
    ),
    _LinkTable(
        "ANALYSIS_HAS_SQL", "custom_analysis__sql", "analysis_id", "sql_query_id"
    ),
    _LinkTable("APPLIES", "rule__tag", "rule_id", "tag_id"),
    _LinkTable("MEMBER", "user_group__member", "group_id", "user_id"),
)

#: The two polymorphic tables: one source, and whichever target column is set.
_TARGET_TABLES = (
    (
        "TAGGED",
        "tag_target",
        "tag_id",
        (
            "term_id",
            "table_id",
            "column_id",
            "column_attribute_id",
            "sql_attribute_id",
        ),
    ),
    ("ZONE_OF", "zone_target", "zone_id", ("database_id", "schema_id", "table_id")),
)

#: Columns the store derives from another column, which a property graph would
#: compute on write and which therefore say nothing a second time.
_DERIVED_COLUMNS = frozenset({"sql_hash", "name_key"})


def _rows(attribute: str) -> list[Row]:
    """DIRECT TABLE READ: every row of one ontology table, types decoded."""
    from auto_ontology.dal import schema as s
    from auto_ontology.dal.session import store

    table: Table = getattr(s, attribute)
    return [dict(row) for row in store().query_read(select(table))]


def read_graph() -> Graph:
    """The whole ontology as a :class:`Graph`: from the tables themselves, or
    with ``AUTO_ONTOLOGY_DAL=graph`` from the bound graph.

    A containment foreign key becomes a ``CONTAINS`` link and leaves the
    child's properties, so the shape is the one a property graph has. Soft
    references that are plain columns today (``column_attribute.table_id``,
    ``imported_id``) stay properties.
    """
    from auto_ontology._dal_switch import graph_mode

    return _relate_graph() if graph_mode() else _rondb_graph()


def _rondb_graph() -> Graph:
    graph = Graph()
    keys: dict[str, dict[str, str]] = {}
    contains: list[tuple[str, str, Row]] = []
    for spec in _NODE_TABLES:
        nodes: dict[str, Row] = {}
        keys[spec.kind] = {}
        for row in _rows(spec.attribute):
            node_id = row.pop("id")
            key = spec.key(row)
            if spec.parent is not None:
                parent_id = row.pop(spec.parent[0])
                contains.append((parent_id, node_id, {}))
                key = f"{keys[spec.parent[1]].get(parent_id, '?')}.{key}"
            keys[spec.kind][node_id] = key
            nodes[node_id] = {
                name: value
                for name, value in row.items()
                if name not in _DERIVED_COLUMNS
            }
            graph.identities.append((spec.kind, key, node_id))
        graph.nodes[spec.kind] = nodes
    graph.links["CONTAINS"] = contains

    for link in _LINK_TABLES:
        graph.links[link.kind] = [
            (row.pop(link.source), row.pop(link.target), row)
            for row in _rows(link.attribute)
        ]
    for kind, attribute, source, targets in _TARGET_TABLES:
        links = []
        for row in _rows(attribute):
            row.pop("id")
            source_id = row.pop(source)
            aimed = [row.pop(column) for column in targets]
            # Exactly one is set by every write in the DAL; anything else is
            # kept visible in the key rather than normalised away.
            target = "+".join(value for value in aimed if value) or "nothing"
            links.append((source_id, target, row))
        graph.links[kind] = links
    return graph


# ---------------------------------------------------------------------------
# The graph, read from relate
# ---------------------------------------------------------------------------

#: Labels with no kind of their own: the store's root node, and the ends of
#: ``MEMBER``, which RonDB holds as the user id of a membership row.
_UNVIEWED_LABELS = frozenset({"Ontology", "Account"})

#: ``(relationship type, source label, target label)`` to the link kind, and
#: whether the kind's source is the relationship's target: a label points at
#: its tag, as the kind's source is the tag.
_LINK_KINDS: dict[tuple[str, str, str], tuple[str, bool]] = {
    ("CONTAINS", "Database", "Schema"): ("CONTAINS", False),
    ("CONTAINS", "Schema", "Table"): ("CONTAINS", False),
    ("CONTAINS", "Table", "Column"): ("CONTAINS", False),
    ("FOREIGN_KEY", "Column", "Column"): ("FOREIGN_KEY", False),
    ("JOIN", "Column", "Column"): ("COLUMN_JOIN", False),
    ("UNION", "Column", "Column"): ("COLUMN_UNION", False),
    ("JOIN", "Table", "Table"): ("TABLE_JOIN", False),
    ("SQL", "Sql", "Table"): ("SQL_READS_TABLE", False),
    ("SQL", "Sql", "Column"): ("SQL_READS_COLUMN", False),
    ("REPRESENTS", "Table", "Term"): ("REPRESENTS", False),
    ("PROPERTY_OF", "ColumnAttribute", "Term"): ("PROPERTY_OF", False),
    ("HAS_ATTRIBUTE", "Column", "ColumnAttribute"): ("HAS_ATTRIBUTE", False),
    ("SEMANTIC_FK", "Column", "ColumnAttribute"): ("SEMANTIC_FK", False),
    ("PROPERTY_OF", "SqlAttribute", "Term"): ("SQL_PROPERTY_OF", False),
    ("HAS_SQL", "SqlAttribute", "Sql"): ("ATTRIBUTE_HAS_SQL", False),
    ("HAS_SQL", "CustomAnalysis", "Sql"): ("ANALYSIS_HAS_SQL", False),
    ("APPLIES", "Rule", "Tag"): ("APPLIES", False),
    ("HAS_MEMBER", "Group", "Account"): ("MEMBER", False),
    **{
        ("TAGGED", label, "Tag"): ("TAGGED", True)
        for label in ("Term", "Table", "Column", "ColumnAttribute", "SqlAttribute")
    },
    **{
        ("ZONE_OF", "Zone", label): ("ZONE_OF", False)
        for label in ("Database", "Schema", "Table")
    },
}

#: A link kind's properties: its table's columns other than the ends and the
#: id, every one present as on RonDB, ``None`` when the relationship lacks it.
_LINK_PROPERTIES: dict[str, tuple[str, ...]] = {
    "FOREIGN_KEY": ("last_seen",),
    "COLUMN_JOIN": ("refs",),
    "COLUMN_UNION": ("refs",),
    "TABLE_JOIN": ("join_columns",),
    "SEMANTIC_FK": ("use_in_join_paths",),
    "APPLIES": ("position",),
    "TAGGED": ("tagged", "tagged_by", "rule_id"),
}


def _relate_graph() -> Graph:
    """The bound graph as :func:`_rondb_graph` reads RonDB.

    A node's properties are its model's row (``graph_schema.node(label).row``)
    without its id and its parent's id, which ``CONTAINS`` carries; the
    provenance properties, which RonDB does not have, are left out. A SQL
    attribute's description suggestion is merged in from RonDB's cache
    (:func:`_with_cached_suggestions`). A relationship property the view does
    not name is kept, so it differs from the oracle.

    Raises :class:`OracleError` for a node or a relationship the view has no
    kind for, which RonDB's tables could not have held.
    """
    from auto_ontology.store import cypher, graph_schema, provenance

    # TextAttribute and Analysis have no label: their kinds stay empty.
    viewed = {spec.kind for spec in _NODE_TABLES} & set(graph_schema.MODELS)
    by_label: dict[str, list[Row]] = {}
    unexpected: list[str] = []
    for found in cypher.read(
        "MATCH (n) RETURN labels(n)[0] AS label, properties(n) AS p"
    ):
        label, props = found["label"], found["p"]
        if label in viewed:
            by_label.setdefault(label, []).append(props)
        elif label not in _UNVIEWED_LABELS:
            unexpected.append(f"({label} {props.get('id')})")

    graph = Graph()
    keys: dict[str, dict[str, str]] = {}
    for spec in _NODE_TABLES:
        nodes: dict[str, Row] = {}
        keys[spec.kind] = {}
        for props in by_label.get(spec.kind, []):
            row = graph_schema.node(spec.kind).row(props)
            node_id = row.pop("id")
            key = spec.key(row)
            if spec.parent is not None:
                parent_id = row.pop(spec.parent[0])
                key = f"{keys[spec.parent[1]].get(parent_id, '?')}.{key}"
            keys[spec.kind][node_id] = key
            nodes[node_id] = row
            graph.identities.append((spec.kind, key, node_id))
        graph.nodes[spec.kind] = nodes
    _with_cached_suggestions(graph.nodes["SqlAttribute"])

    graph.links = {kind: [] for kind, _ in _LINK_KINDS.values()}
    for found in cypher.read(
        "MATCH (a)-[r]->(b)\n"
        "RETURN type(r) AS type, labels(a)[0] AS a, labels(b)[0] AS b,\n"
        "  a.id AS source, b.id AS target, properties(r) AS p"
    ):
        kind = _LINK_KINDS.get((found["type"], found["a"], found["b"]))
        if kind is None:
            unexpected.append(
                f"({found['a']} {found['source']})-[{found['type']}]->"
                f"({found['b']} {found['target']})"
            )
            continue
        name, reversed_ = kind
        stored = {
            key: value
            for key, value in found["p"].items()
            if key not in provenance.PROPERTIES
        }
        props = {key: stored.pop(key, None) for key in _LINK_PROPERTIES.get(name, ())}
        if name == "TABLE_JOIN":
            props["join_columns"] = graph_schema.decode_join_columns(
                props["join_columns"]
            )
        props.update(stored)
        source, target = found["source"], found["target"]
        if reversed_:
            source, target = target, source
        graph.links[name].append((source, target, props))

    if unexpected:
        raise OracleError(
            f"the graph holds what the view has no kind for: {unexpected}"
        )
    return graph


def _with_cached_suggestions(attributes: dict[str, Row]) -> None:
    """Give each SQL attribute in *attributes* (``{id: row}``) that has no
    ``description_suggestion`` of its own the one the app serves from RonDB's
    cache (``sql_attribute_suggestion``, plan D14), as RonDB kept it on the
    attribute's row.

    A cached suggestion counts only while it is the one the app would serve,
    for the attribute's present name and Term: the cache is never cleared, and
    a suggestion made for an earlier input is stale, where RonDB cleared the
    column. Asks no model.
    """
    from unittest import mock

    from auto_ontology.dal import schema as s
    from auto_ontology.dal.session import store
    from auto_ontology.server.sql_attributes import description_suggester

    waiting = [
        attribute_id
        for attribute_id, row in attributes.items()
        if row.get("description_suggestion") is None
    ]
    if not waiting:
        return
    table = s.sql_attribute_suggestion
    cached = {
        row["attribute_id"]
        for row in store().query_read(
            select(table.c.attribute_id).where(table.c.attribute_id.in_(waiting))
        )
    }
    if not cached:
        return
    with (
        mock.patch.object(
            description_suggester, "invoke_with_structured_output", lambda *a, **k: None
        ),
        mock.patch.object(description_suggester, "get_llm_client", lambda **k: None),
    ):
        for attribute_id in sorted(cached):
            attributes[attribute_id]["description_suggestion"] = (
                description_suggester.suggest_sql_attribute_description(attribute_id)
            )


def _stored(value: Any) -> Any:
    """A stored list keeps its order: it is a value, not a query result."""
    if isinstance(value, list):
        return exact([_stored(item) for item in value])
    if isinstance(value, dict):
        return {key: _stored(item) for key, item in value.items()}
    return value


def _reference(ref: Any, binder: Binder) -> Any:
    """One ``refs`` entry of a column join, ``"<statement id>|<condition>"``.

    The id is the parser's, which is the stored statement's only when this
    parse created the row; a statement matched by its text keeps the id it
    had. Such a reference names nothing in the store, so it is recorded as
    that instead of failing as an unbound id.
    """
    if not isinstance(ref, str) or "|" not in ref:
        return ref
    statement_id, condition = ref.split("|", 1)
    try:
        return f"{binder.token(statement_id)}|{condition}"
    except OracleError:
        return f"<statement never stored>|{condition}"


def normalise_graph(graph: Graph, normaliser: Normaliser) -> dict[str, Any]:
    """*graph* as ``{"nodes": {kind: {token: props}}, "links": {kind: {key: props}}}``."""
    binder = normaliser.binder
    nodes = {
        kind: {
            binder.token(node_id): normaliser.value(
                _stored(props), graph_slot(kind, binder.token(node_id))
            )
            for node_id, props in found.items()
        }
        for kind, found in graph.nodes.items()
    }
    links: dict[str, dict[str, Any]] = {}
    for kind, found in graph.links.items():
        links[kind] = {}
        for source, target, props in found:
            key = f"{binder.text(source)} -> {binder.text(target)}"
            if key in links[kind]:
                raise OracleError(f"{kind} holds {key} twice")
            if "refs" in props:
                props = {
                    **props,
                    "refs": [_reference(ref, binder) for ref in props["refs"] or []],
                }
            links[kind][key] = normaliser.value(_stored(props), graph_slot(kind, key))
    return {"nodes": nodes, "links": links}


# ---------------------------------------------------------------------------
# The public reads
# ---------------------------------------------------------------------------

#: How each public read's result is compared, by the key it is recorded under.
#: ``exact`` is a reproducible total order, ``by key then id`` a total order
#: whose tie-break is the random id (checked on the raw rows, grouped in the
#: oracle), ``by key`` an order that is not total, ``multiset`` no order at all.
#: A read recorded without an entry here is refused.
ORDER_RULES: dict[str, str] = {
    "datasources.fetch_databases": "exact: name, unique",
    "datasources.fetch_schemas_for_database": "exact: name, unique in a database",
    "datasources.fetch_tables_for_schema": (
        "exact: name, unique in a schema; a description taken from a term is "
        "the lowest-id term's"
    ),
    "datasources.fetch_columns_for_table": (
        "by key then id: ordinal position; a description taken from an "
        "attribute is the lowest-id attribute's"
    ),
    "datasources.fetch_join_edges": "multiset",
    "attributes.find_unlinked_fk_columns": "multiset",
    "attributes.fetch_semantic_fk_join_groups": "multiset: leading keys are ids",
    "terms.fetch_all_terms": "by key then id: lower(name)",
    "terms.get_full_term_by_id": "tables multiset (ordered by id), tags exact",
    "terms.fetch_column_attributes_by_term_id": "by key then id: name",
    "sql_attributes.fetch_sql_attributes_by_term_id": "by key then id: name",
    "sql_attributes.list_sql_attributes": "exact: name, unique",
    "sql_attributes.get_full_sql_attribute_by_id": "zones multiset, tags exact",
    "custom_analyses.list_custom_analyses": "by key then id: lower(name)",
    "custom_analyses.fetch_custom_analyses_with_sql": "multiset",
    "pql_analyses.list_pql_analyses": "by key then id: lower(name)",
    "tags.list_tags": "by key then id: lower(name)",
    "tags.list_tag_targets": "by key then id: lower(name)",
    "rules.list_rules": "by key then id: lower(name); tags exact, by position",
    "settings.list_acronyms": "by key: created_at, no tie-break",
    "groups.list_groups": "exact: lower(name), unique; users exact",
    "connections.list_connections": "exact: database name, unique",
    "zones.list_zones": "by key: name, not unique",
    "zones.get_zone_by_id": "items multiset",
    "model_interchange.fetch_export_rows.catalog": "by key: names and ordinal",
    "model_interchange.fetch_export_rows.terms": "exact: name; nested multisets",
    "model_interchange.fetch_export_rows.sql_attributes": "by key: name",
    "model_interchange.fetch_export_rows.custom_analyses": "by key: name",
    "model_interchange.fetch_export_rows.foreign_keys": "multiset",
    "model_interchange.fetch_export_rows.joins": "multiset",
    "model_interchange.fetch_export_rows.semantic_fks": "multiset",
    "catalog.store.queries.load_sqls_to_tables": "multiset",
    "exploration.fetch_sql_exploration_details": (
        "custom_analyses and sql_attributes exact (name, unique); "
        "columns and tables by key then id"
    ),
}


def _picked(value: Any, candidates: list[tuple[str, str]], what: str) -> Any:
    """A value the store picks among *candidates* by lowest id.

    Which candidate has the lowest id differs from run to run, so with more
    than one distinct candidate the pick is held to that rule on the raw ids
    and recorded as the set it was taken from.

    Raises :class:`OracleError` when *value* is not the lowest-id candidate.
    """
    texts = sorted({text for _, text in candidates})
    if len(texts) < 2:
        return value
    if value != min(candidates)[1]:
        raise OracleError(f"{what}: {value!r} is not the lowest-id one of {texts}")
    return {"lowest id of": texts}


def _fallback_descriptions(
    graph: Graph,
) -> tuple[dict[str, list[tuple[str, str]]], dict[str, list[tuple[str, str]]]]:
    """``(id, description)`` candidates a blank description falls back to.

    Per column: its own attributes' descriptions, or failing those the ones it
    references. Per table: the descriptions of the terms it represents. An
    object with a description of its own has no entry.
    """

    def blank(text: Any) -> bool:
        return not (text and str(text).strip())

    def through(link: str, described: dict[str, Row]) -> dict[str, list[Any]]:
        found: dict[str, list[tuple[str, str]]] = {}
        for source, target, _ in graph.links[link]:
            text = described.get(target, {}).get("description")
            if not blank(text):
                found.setdefault(source, []).append((target, text))
        return found

    owned = through("HAS_ATTRIBUTE", graph.nodes["ColumnAttribute"])
    referenced = through("SEMANTIC_FK", graph.nodes["ColumnAttribute"])
    represented = through("REPRESENTS", graph.nodes["Term"])
    columns = {
        column_id: owned.get(column_id) or referenced.get(column_id) or []
        for column_id, props in graph.nodes["Column"].items()
        if blank(props["description"])
    }
    tables = {
        table_id: represented.get(table_id, [])
        for table_id, props in graph.nodes["Table"].items()
        if blank(props["description"])
    }
    return columns, tables


def _chips(row: Row) -> Row:
    """*row* with its tag chips in order: they come sorted on a unique key."""
    return {**row, "tags": exact(row.get("tags") or [])}


def _lower_name(row: Row) -> str:
    return str(row["name"]).lower()


def _row_id(row: Row) -> str:
    return str(row["id"])


def _check_count(what: str, rows: Sequence[Row], count: int) -> None:
    if count != len(rows):
        raise OracleError(f"{what}: counts {count} rows and lists {len(rows)}")


def _check_window(
    what: str, rows: Sequence[Row], fetch: Callable[[int, int], Sequence[Row]]
) -> None:
    """A page must be the same slice of the list the unpaged read returned.

    Not asked of a list too short to have a second row.
    """
    if len(rows) < 2:
        return
    window = [_row_id(row) for row in fetch(1, 2)]
    if window != [_row_id(row) for row in rows[1:3]]:
        raise OrderError(f"{what}: skip=1 limit=2 is not rows 1 to 2 of the list")


def read_public(
    graph: Graph, binder: Binder, column_tables: Collection[str]
) -> dict[str, Any]:
    """What the application's read functions answer, keyed by read and subject.

    Per-object reads are asked for every object in *graph*, listed or not, so
    an object the lists hide is still read by id. The one exception is the
    column listing, read only for the tables in *column_tables*: it is four
    queries a table, and every column is in the graph and in the export rows
    at every step anyway. Lists are wrapped in the order their read promises
    (:data:`ORDER_RULES`); a count or a page that disagrees with its list
    raises :class:`OracleError`.
    """
    from auto_ontology.catalog.store.queries import load_sqls_to_tables
    from auto_ontology.dal import (
        attributes,
        connections,
        custom_analyses,
        datasources,
        exploration,
        groups,
        model_interchange,
        pql_analyses,
        rules,
        settings,
        sql_attributes,
        tags,
        terms,
        zones,
    )

    token = binder.token
    out: dict[str, Any] = {}

    databases = datasources.fetch_databases()
    out["datasources.fetch_databases"] = exact(databases)
    for database_id, database in graph.nodes["Database"].items():
        found = datasources.fetch_schemas_for_database(database_id)
        out[f"datasources.fetch_schemas_for_database[{token(database_id)}]"] = (
            None if found is None else {**found, "schemas": exact(found["schemas"])}
        )
        out[f"attributes.fetch_semantic_fk_join_groups[{token(database_id)}]"] = (
            attributes.fetch_semantic_fk_join_groups(database["name"])
        )
    column_fallbacks, table_fallbacks = _fallback_descriptions(graph)
    for schema_id in graph.nodes["Schema"]:
        what = f"datasources.fetch_tables_for_schema[{token(schema_id)}]"
        listed = datasources.fetch_tables_for_schema(schema_id)
        out[what] = exact(
            [
                {
                    **_chips(row),
                    "description": _picked(
                        row["description"], table_fallbacks.get(row["id"], []), what
                    ),
                }
                for row in listed
            ]
        )
    for table_id in graph.nodes["Table"]:
        if table_id not in column_tables:
            continue
        what = f"datasources.fetch_columns_for_table[{token(table_id)}]"
        table = datasources.fetch_columns_for_table(table_id)
        if table is None:
            out[what] = None
            continue
        _check_count(
            what, table["columns"], datasources.count_columns_for_table(table_id)
        )
        out[what] = {
            **table,
            "columns": ordered(
                [
                    {
                        **_chips(row),
                        "description": _picked(
                            row["description"],
                            column_fallbacks.get(row["id"], []),
                            what,
                        ),
                    }
                    for row in table["columns"]
                ],
                key=lambda row: (
                    row["ordinal_position"] is None,
                    row["ordinal_position"] or 0,
                ),
                tie=_row_id,
                what=what,
            ),
        }
    out["datasources.fetch_join_edges"] = datasources.fetch_join_edges()
    out["attributes.find_unlinked_fk_columns"] = attributes.find_unlinked_fk_columns()

    what = "terms.fetch_all_terms"
    listed = terms.fetch_all_terms()
    _check_count(what, listed, terms.count_terms())
    _check_window(
        what, listed, lambda skip, limit: terms.fetch_all_terms(skip=skip, limit=limit)
    )
    out[what] = ordered(
        [_chips(row) for row in listed], key=_lower_name, tie=_row_id, what=what
    )
    for term_id in graph.nodes["Term"]:
        subject = token(term_id)
        full = terms.get_full_term_by_id(term_id)
        out[f"terms.get_full_term_by_id[{subject}]"] = (
            None if full is None else _chips(full)
        )
        what = f"terms.fetch_column_attributes_by_term_id[{subject}]"
        listed = terms.fetch_column_attributes_by_term_id(term_id)
        _check_count(what, listed, terms.count_column_attributes_by_term_id(term_id))
        _check_window(
            what,
            listed,
            lambda skip, limit, term_id=term_id: (
                terms.fetch_column_attributes_by_term_id(
                    term_id, skip=skip, limit=limit
                )
            ),
        )
        out[what] = ordered(
            [
                {
                    **_chips(row),
                    "referenced_columns": ordered(
                        row["referenced_columns"],
                        key=lambda ref: (ref["table_name"], ref["column_name"]),
                        what=f"{what}.referenced_columns",
                    ),
                }
                for row in listed
            ],
            key=lambda row: str(row["name"]),
            tie=_row_id,
            what=what,
        )
        what = f"sql_attributes.fetch_sql_attributes_by_term_id[{subject}]"
        listed = sql_attributes.fetch_sql_attributes_by_term_id(term_id)
        _check_count(
            what, listed, sql_attributes.count_sql_attributes_by_term_id(term_id)
        )
        _check_window(
            what,
            listed,
            lambda skip, limit, term_id=term_id: (
                sql_attributes.fetch_sql_attributes_by_term_id(
                    term_id, skip=skip, limit=limit
                )
            ),
        )
        out[what] = ordered(
            [_chips(row) for row in listed],
            key=lambda row: str(row["name"]),
            tie=_row_id,
            what=what,
        )

    what = "sql_attributes.list_sql_attributes"
    out[what] = ordered(
        sql_attributes.list_sql_attributes(),
        key=lambda row: str(row["name"]),
        what=what,
    )
    for attribute_id in graph.nodes["SqlAttribute"]:
        full = sql_attributes.get_full_sql_attribute_by_id(attribute_id)
        out[f"sql_attributes.get_full_sql_attribute_by_id[{token(attribute_id)}]"] = (
            None if full is None else _chips(full)
        )

    what = "custom_analyses.list_custom_analyses"
    listed = custom_analyses.list_custom_analyses()
    _check_count(what, listed, custom_analyses.count_custom_analyses())
    _check_window(
        what,
        listed,
        lambda skip, limit: custom_analyses.list_custom_analyses(
            skip=skip, limit=limit
        ),
    )
    out[what] = ordered(listed, key=_lower_name, tie=_row_id, what=what)
    out["custom_analyses.fetch_custom_analyses_with_sql"] = (
        custom_analyses.fetch_custom_analyses_with_sql(
            list(graph.nodes["CustomAnalysis"])
        )
    )

    what = "pql_analyses.list_pql_analyses"
    listed = pql_analyses.list_pql_analyses()
    _check_count(what, listed, pql_analyses.count_pql_analyses())
    _check_window(
        what,
        listed,
        lambda skip, limit: pql_analyses.list_pql_analyses(skip=skip, limit=limit),
    )
    out[what] = ordered(listed, key=_lower_name, tie=_row_id, what=what)

    what = "tags.list_tags"
    listed = tags.list_tags()
    _check_count(what, listed, tags.count_tags())
    _check_window(
        what, listed, lambda skip, limit: tags.list_tags(skip=skip, limit=limit)
    )
    out[what] = ordered(listed, key=_lower_name, tie=_row_id, what=what)
    for tag_id in graph.nodes["Tag"]:
        what = f"tags.list_tag_targets[{token(tag_id)}]"
        listed = tags.list_tag_targets(tag_id)
        _check_count(what, listed, tags.count_tag_targets(tag_id))
        _check_window(
            what,
            listed,
            lambda skip, limit, tag_id=tag_id: tags.list_tag_targets(
                tag_id, skip=skip, limit=limit
            ),
        )
        out[what] = ordered(listed, key=_lower_name, tie=_row_id, what=what)

    what = "rules.list_rules"
    listed = rules.list_rules()
    _check_count(what, listed, rules.count_rules())
    _check_window(
        what, listed, lambda skip, limit: rules.list_rules(skip=skip, limit=limit)
    )
    out[what] = ordered(
        [_chips(row) for row in listed], key=_lower_name, tie=_row_id, what=what
    )

    what = "settings.list_acronyms"
    out[what] = ordered(
        settings.list_acronyms(), key=lambda row: row["created_at"], what=what
    )
    out["connections.list_connections"] = exact(connections.list_connections())

    out["groups.list_groups"] = exact(
        [{**row, "users": exact(row["users"])} for row in groups.list_groups()]
    )

    what = "zones.list_zones"
    out[what] = ordered(zones.list_zones(), key=lambda row: str(row["name"]), what=what)
    for zone_id in graph.nodes["Zone"]:
        out[f"zones.get_zone_by_id[{token(zone_id)}]"] = zones.get_zone_by_id(zone_id)

    export = model_interchange.fetch_export_rows([])
    prefix = "model_interchange.fetch_export_rows"
    out[f"{prefix}.catalog"] = ordered(
        export["catalog"],
        key=lambda row: (
            row["db_name"],
            row["schema_name"],
            row["table_name"],
            row["ordinal_position"] is not None,
            row["ordinal_position"] or 0,
        ),
        what=f"{prefix}.catalog",
    )
    out[f"{prefix}.terms"] = ordered(
        export["terms"], key=lambda row: str(row["name"]), what=f"{prefix}.terms"
    )
    for part in ("sql_attributes", "custom_analyses"):
        out[f"{prefix}.{part}"] = ordered(
            export[part], key=lambda row: str(row["name"]), what=f"{prefix}.{part}"
        )
    for part in ("foreign_keys", "joins", "semantic_fks"):
        out[f"{prefix}.{part}"] = export[part]

    out["catalog.store.queries.load_sqls_to_tables"] = load_sqls_to_tables()
    for statement_id in graph.nodes["Sql"]:
        what = f"exploration.fetch_sql_exploration_details[{token(statement_id)}]"
        details = exploration.fetch_sql_exploration_details(statement_id)
        out[what] = {
            "custom_analyses": exact(details["custom_analyses"]),
            "sql_attributes": exact(details["sql_attributes"]),
            "columns": ordered(
                details["columns"],
                key=lambda row: (row["table_name"], row["name"]),
                tie=_row_id,
                what=f"{what}.columns",
            ),
            "tables": ordered(
                details["tables"],
                key=lambda row: str(row["name"]),
                tie=_row_id,
                what=f"{what}.tables",
            ),
        }

    undeclared = sorted({key.split("[")[0] for key in out} - ORDER_RULES.keys())
    if undeclared:
        raise OracleError(f"no order rule is declared for {undeclared}")
    return out
