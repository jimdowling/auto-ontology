# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Database-level writes and the primitives of the incremental re-ingest diff.

The diff itself (``update_diff_from_existing_schema`` and the two
``accumulate_*`` helpers) is pandas over two frames plus calls back into the
store. It lives in :mod:`auto_ontology.catalog.diff` and is re-exported here.

Deleting a table deletes its columns, and deleting a schema its tables: what
the cascading foreign keys did is
:func:`auto_ontology.store.cypher.delete_nodes` here. A term, a column
attribute or a statement that a deleted table or column was related to stays,
without the relationship.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from auto_ontology.catalog.constants import Labels

# Re-exported: the diff is shared, only the storage primitives below differ.
from auto_ontology.catalog.diff import (  # noqa: F401
    accumulate_added_column_props,
    accumulate_updated_column,
    update_diff_from_existing_schema,
)
from auto_ontology.catalog.model.node import CatalogNode
from auto_ontology.dal_graph.catalog.store.registry import EntitySpec, entity_spec
from auto_ontology.dal_graph.catalog.store.rows import upsert_row
from auto_ontology.dal_graph.pii import untag_attributes_of_columns_being_deleted
from auto_ontology.store import cypher
from auto_ontology.store.context import graph_transaction


def db_exists(db_node: CatalogNode) -> tuple[str | None, bool | None]:
    """``(id, loaded)`` for the database named as *db_node*, or
    ``(None, None)``. ``loaded`` is whether it has any schema."""
    rows = cypher.read(
        "MATCH (d:Database {name: $name})\n"
        "RETURN d.id AS id, COUNT { (d)-[:CONTAINS]->(:Schema) } AS children",
        name=db_node.get_name(),
    )
    if not rows:
        return None, None
    return rows[0]["id"], rows[0]["children"] > 0


def update_node_property(
    label: str, node_id: str, update_properties: dict[str, Any]
) -> None:
    """Set properties on one node. Properties the label does not have are
    dropped, and nothing is written when none is left.

    *label* is matched case-insensitively, and ``"db"`` means ``Database``:
    ``write.py`` passes that literal.
    """
    spec = _spec_for(label)
    values = {k: v for k, v in update_properties.items() if k in spec.columns}
    if not values:
        return
    cypher.write(
        f"MATCH (n:{spec.label} {{id: $id}})\n"
        + cypher.changing("n", "SET n += $values"),
        id=node_id,
        values=spec.model.stored(values),
    )


def _spec_for(label: str) -> EntitySpec:
    for candidate in (label, str(label).capitalize(), str(label).upper()):
        try:
            return entity_spec(candidate)
        except KeyError:
            continue
    aliases = {"db": Labels.DB, "database": Labels.DB}
    return entity_spec(aliases.get(str(label).lower(), label))


def _column_ids_of_table(table_id: str) -> list[str]:
    return [
        row["id"]
        for row in cypher.read(
            "MATCH (t:Table {id: $table_id})\n"
            "MATCH (t)-[:CONTAINS]->(c:Column)\n"
            "RETURN c.id AS id",
            table_id=table_id,
        )
    ]


def delete_schema(schema_node_id: str) -> None:
    """Delete a schema: each table as :func:`delete_table` deletes it, then
    the schema node with its relationships.

    Outside a transaction block each table is a unit of its own, so a failure
    part-way leaves every table either gone with its PII realigned or intact
    with its labels; a re-ingest deletes the rest.
    """
    table_ids = cypher.read(
        "MATCH (s:Schema {id: $schema_id})\n"
        "MATCH (s)-[:CONTAINS]->(t:Table)\n"
        "RETURN t.id AS id",
        schema_id=schema_node_id,
    )
    for row in table_ids:
        delete_table(row["id"])
    cypher.delete_nodes(Labels.SCHEMA, [schema_node_id])


def delete_table(table_id: str) -> None:
    """Delete a table with its columns and every relationship of both.

    PII on attributes of those columns is realigned first, in the same unit:
    both happen or neither.
    """
    with graph_transaction():
        untag_attributes_of_columns_being_deleted(_column_ids_of_table(table_id))
        cypher.delete_nodes(Labels.TABLE, [table_id])


def delete_columns_batch(column_ids: Iterable[str]) -> None:
    """Delete catalog columns, realigning PII on their attributes first.

    Each :data:`~auto_ontology.store.cypher.BATCH` columns are a unit as in
    :func:`delete_table`: untag, then delete, or neither.
    """
    for batch in cypher.batches(column_ids):
        with graph_transaction():
            untag_attributes_of_columns_being_deleted(batch)
            cypher.delete_nodes(Labels.COLUMN, batch)


def add_schemas_edge_batch(edges: list[dict], created: Any) -> None:
    """Upsert parent and child pairs, each child under its parent, as one
    unit. *created* is ignored: a new node is stamped by its model's default."""
    with graph_transaction():
        for edge in edges:
            try:
                parent_id = upsert_row(
                    edge["from_label"], edge["from_identProps"], edge["v_props"]
                )
                upsert_row(
                    edge["to_label"],
                    edge["to_identProps"],
                    edge["u_props"],
                    parent_id=parent_id,
                )
            except Exception as err:
                raise Exception(f'Error in "add_schemas_edge_batch": {err}') from err


def update_properties_in_graph_batch(items: list[dict]) -> None:
    """Update nodes by id, **preserving any description already stored**.

    Each item is ``{id, label, props}``. A description in ``props`` only fills
    an absent one: a curated description survives a re-ingest. ``id`` and
    properties the label does not have are dropped.
    """
    by_label: dict[str, list[dict[str, Any]]] = {}
    for item in items:
        spec = _spec_for(item["label"])
        props = {k: v for k, v in item["props"].items() if k in spec.columns}
        description = props.pop("description", None)
        props.pop("id", None)
        if not props and description is None:
            continue
        stored = spec.model.stored({**props, "description": description})
        description = stored.pop("description")
        by_label.setdefault(spec.label, []).append(
            {"id": item["id"], "props": stored, "description": description}
        )

    for label, rows in by_label.items():
        cypher.write_rows(
            "UNWIND $rows AS row\n"
            f"MATCH (n:{label} {{id: row.id}})\n"
            + cypher.changing(
                "n",
                "SET n += row.props\n"
                "SET n.description = coalesce(n.description, row.description)",
            ),
            rows,
        )
