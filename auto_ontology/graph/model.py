# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The ontology graph: which store rows become which nodes and relationships.

Labels and relationship types are the ones the store's tables were ported from
(:mod:`auto_ontology.catalog.constants`, :mod:`auto_ontology.semantic.constants`).
Every node carries its store ``id``. Columns leave out ``sample_values``: the
graph is a file that every member who can read the system directory can open,
and the app withholds those values from Observers.
"""

from __future__ import annotations

from dataclasses import dataclass

from sqlalchemy import Select, select
from sqlalchemy.sql import ColumnElement

from auto_ontology.catalog.constants import Edges, Labels
from auto_ontology.dal import schema as s
from auto_ontology.semantic.constants import (
    LABEL_COLUMN_ATTRIBUTE,
    LABEL_PQL_ANALYSIS,
    LABEL_SQL_ATTRIBUTE,
    LABEL_TERM,
    REL_HAS_ATTRIBUTE,
    REL_NAMES,
    REL_PROPERTY_OF,
    REL_REPRESENTS,
    REL_SEMANTIC_FK,
)

#: Version of this mapping, stored on the ``Ontology`` node. Readers check it
#: before relying on a label or property.
GRAPH_MODEL = 1

#: The published directory holds one ``checkpoint-<UTC time>-<id>`` store;
#: names sort by publish time.
CHECKPOINT_PREFIX = "checkpoint-"

ONTOLOGY = "Ontology"
TAG = "Tag"
ACRONYM = "Acronym"
TAGGED = "TAGGED"


@dataclass(frozen=True)
class NodeSet:
    label: str
    query: Select


@dataclass(frozen=True)
class EdgeSet:
    """Rows of ``query`` with ``source`` and ``target`` ids, plus any properties."""

    type: str
    source_label: str
    target_label: str
    query: Select


def _nodes(label: str, *columns: ColumnElement) -> NodeSet:
    return NodeSet(label, select(*columns))


def _edges(
    type_: str,
    source: tuple[str, ColumnElement],
    target: tuple[str, ColumnElement],
    *properties: ColumnElement,
) -> EdgeSet:
    return EdgeSet(
        type_,
        source[0],
        target[0],
        select(source[1].label("source"), target[1].label("target"), *properties),
    )


NODES: tuple[NodeSet, ...] = (
    _nodes(
        Labels.DB,
        s.catalog_database.c.id,
        s.catalog_database.c.name,
        s.catalog_database.c.dialect,
        s.catalog_database.c.description,
        s.catalog_database.c.description_certified,
        s.catalog_database.c.owner_id,
        s.catalog_database.c.connection,
    ),
    _nodes(
        Labels.SCHEMA,
        s.catalog_schema.c.id,
        s.catalog_schema.c.name,
        s.catalog_schema.c.description,
        s.catalog_schema.c.description_certified,
    ),
    _nodes(
        Labels.TABLE,
        s.catalog_table.c.id,
        s.catalog_table.c.name,
        s.catalog_table.c.description,
        s.catalog_table.c.description_certified,
        s.catalog_table.c.owner_id,
        s.catalog_table.c.pk,
        s.catalog_table.c.table_type,
        s.catalog_table.c.is_junction_table,
    ),
    _nodes(
        Labels.COLUMN,
        s.catalog_column.c.id,
        s.catalog_column.c.name,
        s.catalog_column.c.description,
        s.catalog_column.c.description_certified,
        s.catalog_column.c.data_type,
        s.catalog_column.c.format,
        s.catalog_column.c.is_unique,
        s.catalog_column.c.is_nullable,
        s.catalog_column.c.ordinal_position,
    ),
    _nodes(
        Labels.SQL,
        s.sql_query.c.id,
        s.sql_query.c.sql_full_query,
        s.sql_query.c.total_counter,
        s.sql_query.c.last_seen,
        s.sql_query.c.join_count,
        s.sql_query.c.union_count,
    ),
    _nodes(
        LABEL_TERM,
        s.term.c.id,
        s.term.c.name,
        s.term.c.description,
        s.term.c.source,
        s.term.c.synonyms,
        s.term.c.name_certified,
        s.term.c.description_certified,
        s.term.c.owner_id,
    ),
    _nodes(
        LABEL_COLUMN_ATTRIBUTE,
        s.column_attribute.c.id,
        s.column_attribute.c.name,
        s.column_attribute.c.description,
        s.column_attribute.c.datatype,
        s.column_attribute.c.source,
        s.column_attribute.c.source_column,
        s.column_attribute.c.term_name,
        s.column_attribute.c.certified,
    ),
    _nodes(
        LABEL_SQL_ATTRIBUTE,
        s.sql_attribute.c.id,
        s.sql_attribute.c.name,
        s.sql_attribute.c.description,
        s.sql_attribute.c.expression,
        s.sql_attribute.c.source,
        s.sql_attribute.c.certified,
        s.sql_attribute.c.owner_id,
    ),
    _nodes(
        Labels.CUSTOM_ANALYSIS,
        s.custom_analysis.c.id,
        s.custom_analysis.c.name,
        s.custom_analysis.c.description,
        s.custom_analysis.c.origin,
        s.custom_analysis.c.state,
    ),
    _nodes(
        LABEL_PQL_ANALYSIS,
        s.pql_analysis.c.id,
        s.pql_analysis.c.name,
        s.pql_analysis.c.description,
        s.pql_analysis.c.pql,
    ),
    _nodes(TAG, s.tag.c.id, s.tag.c.name),
    _nodes(ACRONYM, s.acronyms.c.id, s.acronyms.c.name, s.acronyms.c.description),
)


def _names() -> EdgeSet:
    """``NAMES`` from a column to the Term whose entities it names, while the
    link is proposed or certified; a rejected link only stops the model from
    proposing it again."""
    edges = _edges(
        REL_NAMES,
        (Labels.COLUMN, s.column__names.c.column_id),
        (LABEL_TERM, s.column__names.c.term_id),
        s.column__names.c.state,
        s.column__names.c.proposed_by,
        s.column__names.c.proposed_at,
        s.column__names.c.decided_by,
        s.column__names.c.decided_at,
    )
    query = edges.query.where(s.column__names.c.state != s.NAMES_REJECTED)
    return EdgeSet(edges.type, edges.source_label, edges.target_label, query)


def _tagged(label: str, target: ColumnElement) -> EdgeSet:
    """``TAGGED`` from a tagged object to its tag, naming the rule that applied it."""
    edges = _edges(
        TAGGED,
        (label, target),
        (TAG, s.tag_target.c.tag_id),
        s.tag_target.c.tagged_by,
        s.rule.c.name.label("rule"),
    )
    query = edges.query.select_from(
        s.tag_target.outerjoin(s.rule, s.rule.c.id == s.tag_target.c.rule_id)
    ).where(target.is_not(None))
    return EdgeSet(edges.type, edges.source_label, edges.target_label, query)


EDGES: tuple[EdgeSet, ...] = (
    _edges(
        Edges.CONTAINS,
        (Labels.DB, s.catalog_schema.c.database_id),
        (Labels.SCHEMA, s.catalog_schema.c.id),
    ),
    _edges(
        Edges.CONTAINS,
        (Labels.SCHEMA, s.catalog_table.c.schema_id),
        (Labels.TABLE, s.catalog_table.c.id),
    ),
    _edges(
        Edges.CONTAINS,
        (Labels.TABLE, s.catalog_column.c.table_id),
        (Labels.COLUMN, s.catalog_column.c.id),
    ),
    _edges(
        Edges.FOREIGN_KEY,
        (Labels.COLUMN, s.column__foreign_key.c.source_column_id),
        (Labels.COLUMN, s.column__foreign_key.c.target_column_id),
    ),
    _edges(
        Edges.JOIN,
        (Labels.COLUMN, s.column__join.c.source_column_id),
        (Labels.COLUMN, s.column__join.c.target_column_id),
        s.column__join.c.refs,
    ),
    _edges(
        Edges.UNION,
        (Labels.COLUMN, s.column__union.c.source_column_id),
        (Labels.COLUMN, s.column__union.c.target_column_id),
        s.column__union.c.refs,
    ),
    _edges(
        Edges.JOIN,
        (Labels.TABLE, s.table__join.c.source_table_id),
        (Labels.TABLE, s.table__join.c.target_table_id),
        s.table__join.c.join_columns,
    ),
    _edges(
        Edges.SQL,
        (Labels.SQL, s.sql_query__table.c.sql_query_id),
        (Labels.TABLE, s.sql_query__table.c.table_id),
    ),
    _edges(
        Edges.SQL,
        (Labels.SQL, s.sql_query__column.c.sql_query_id),
        (Labels.COLUMN, s.sql_query__column.c.column_id),
    ),
    _edges(
        REL_REPRESENTS,
        (Labels.TABLE, s.table__term.c.table_id),
        (LABEL_TERM, s.table__term.c.term_id),
    ),
    _edges(
        REL_PROPERTY_OF,
        (LABEL_COLUMN_ATTRIBUTE, s.column_attribute__term.c.attribute_id),
        (LABEL_TERM, s.column_attribute__term.c.term_id),
    ),
    _edges(
        REL_HAS_ATTRIBUTE,
        (Labels.COLUMN, s.column__has_attribute.c.column_id),
        (LABEL_COLUMN_ATTRIBUTE, s.column__has_attribute.c.attribute_id),
    ),
    _edges(
        REL_SEMANTIC_FK,
        (Labels.COLUMN, s.column__semantic_fk.c.column_id),
        (LABEL_COLUMN_ATTRIBUTE, s.column__semantic_fk.c.attribute_id),
        s.column__semantic_fk.c.use_in_join_paths,
    ),
    _edges(
        REL_PROPERTY_OF,
        (LABEL_SQL_ATTRIBUTE, s.sql_attribute__term.c.attribute_id),
        (LABEL_TERM, s.sql_attribute__term.c.term_id),
    ),
    _edges(
        Edges.HAS_SQL,
        (LABEL_SQL_ATTRIBUTE, s.sql_attribute__sql.c.attribute_id),
        (Labels.SQL, s.sql_attribute__sql.c.sql_query_id),
    ),
    _edges(
        Edges.HAS_SQL,
        (Labels.CUSTOM_ANALYSIS, s.custom_analysis__sql.c.analysis_id),
        (Labels.SQL, s.custom_analysis__sql.c.sql_query_id),
    ),
    _names(),
    _tagged(LABEL_TERM, s.tag_target.c.term_id),
    _tagged(Labels.TABLE, s.tag_target.c.table_id),
    _tagged(Labels.COLUMN, s.tag_target.c.column_id),
    _tagged(LABEL_COLUMN_ATTRIBUTE, s.tag_target.c.column_attribute_id),
    _tagged(LABEL_SQL_ATTRIBUTE, s.tag_target.c.sql_attribute_id),
)
