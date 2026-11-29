# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""PII labels on attributes: the part a catalog delete calls.

Ingest deletes tables and columns without going through the tags API, and
their attributes must not keep a PII label the column gave them. The rest of
``auto_ontology.dal.pii`` is ported with the tags group.
"""

from __future__ import annotations

from auto_ontology.dal_graph.tags import (
    TARGET_COLUMN,
    TARGET_COLUMN_ATTRIBUTE,
    TARGET_SQL_ATTRIBUTE,
    detach_tag,
    get_tag_by_name,
)
from auto_ontology.store import cypher
from auto_ontology.store.context import graph_transaction

PII_TAG_NAME = "PII"


def _sql_attribute_reads_tagged_column(attr_id: str, tag_id: str) -> bool:
    return bool(
        cypher.read(
            "MATCH (a:SqlAttribute {id: $attr_id})\n"
            "MATCH (a)-[:HAS_SQL]->(:Sql)-[:SQL]->(c:Column)\n"
            "MATCH (c)-[:TAGGED]->(:Tag {id: $tag_id})\n"
            "RETURN a.id AS id LIMIT 1",
            attr_id=attr_id,
            tag_id=tag_id,
        )
    )


def realign_sql_attribute_pii(attr_id: str, tag_id: str | None) -> bool:
    """Drop *tag_id* from a SQL attribute whose SQL no longer reads a column
    carrying it.

    Returns ``True`` when the SQL reads no such column: the label is taken off
    if present and ``pii_processed`` is cleared, so a later tag on one of its
    columns can still propagate. Returns ``False``, changing nothing, when it
    still reads one. *tag_id* ``None`` means there is no such tag.
    """
    if tag_id is not None and _sql_attribute_reads_tagged_column(attr_id, tag_id):
        return False
    with graph_transaction():
        if tag_id is not None:
            detach_tag(tag_id=tag_id, kind=TARGET_SQL_ATTRIBUTE, item_id=attr_id)
        cypher.write(
            "MATCH (a:SqlAttribute {id: $attr_id})\n"
            + cypher.changing("a", "SET a.pii_processed = false"),
            attr_id=attr_id,
        )
    return True


def untag_attributes_of_column(column_id: str, tag_id: str) -> None:
    """Drop *tag_id* from the attributes of *column_id* after the column lost it.

    Call this after the column's own label is gone. Every ColumnAttribute the
    column has by ``HAS_ATTRIBUTE`` loses the label and its ``pii_processed``;
    a SQL attribute whose statement reads the column keeps the label only
    while it still reads another tagged column. One unit.
    """
    with graph_transaction():
        column_attr_ids = [
            row["id"]
            for row in cypher.read(
                "MATCH (c:Column {id: $column_id})\n"
                "MATCH (c)-[:HAS_ATTRIBUTE]->(a:ColumnAttribute)\n"
                "RETURN a.id AS id",
                column_id=column_id,
            )
        ]
        sql_attr_ids = [
            row["id"]
            for row in cypher.read(
                "MATCH (c:Column {id: $column_id})\n"
                "MATCH (a:SqlAttribute)-[:HAS_SQL]->(:Sql)-[:SQL]->(c)\n"
                "RETURN DISTINCT a.id AS id",
                column_id=column_id,
            )
        ]
        for attr_id in column_attr_ids:
            detach_tag(tag_id=tag_id, kind=TARGET_COLUMN_ATTRIBUTE, item_id=attr_id)
        cypher.write_rows(
            "UNWIND $rows AS id\n"
            "MATCH (a:ColumnAttribute {id: id})\n"
            + cypher.changing("a", "SET a.pii_processed = false"),
            column_attr_ids,
        )
        for attr_id in sql_attr_ids:
            realign_sql_attribute_pii(attr_id, tag_id)


def untag_attributes_of_columns_being_deleted(column_ids: list[str]) -> None:
    """Drop PII from attributes before *column_ids* leave the catalog.

    PII comes off the columns first, so a SQL attribute is not kept labelled
    by a column that is about to go. One unit. Nothing happens when there is
    no ``PII`` tag.
    """
    ids = list(dict.fromkeys(column_id for column_id in column_ids if column_id))
    if not ids:
        return
    pii_tag = get_tag_by_name(PII_TAG_NAME)
    if pii_tag is None:
        return
    pii_id = str(pii_tag["id"])
    with graph_transaction():
        for column_id in ids:
            detach_tag(tag_id=pii_id, kind=TARGET_COLUMN, item_id=column_id)
        for column_id in ids:
            untag_attributes_of_column(column_id, pii_id)
