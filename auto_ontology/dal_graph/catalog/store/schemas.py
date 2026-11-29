# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Reading and writing one schema's tables and columns.

The frames returned by the readers are consumed by
``update_diff_from_existing_schema``, which merges them against freshly parsed
ones, so their **column names have to match exactly**, including the
``database`` column that only the stored side carries.
"""

from __future__ import annotations

import logging
from datetime import datetime
from threading import Lock
from typing import Any

import pandas as pd

from auto_ontology.catalog.constants import Labels
from auto_ontology.catalog.model.node import CatalogNode
from auto_ontology.catalog.model.schema import Schema
from auto_ontology.catalog.normalize import normalize_columns, normalize_tables
from auto_ontology.dal_graph.catalog.store.registry import entity_spec
from auto_ontology.dal_graph.catalog.store.rows import upsert_row
from auto_ontology.store import cypher, graph_schema
from auto_ontology.store.context import graph_transaction

logger = logging.getLogger(__name__)

# A MATCH clause per hop, not one path: relate can plan a single long pattern
# from its far end (measured: 171 ms against 0.35 ms for the same lookup).
_SCHEMAS_OF_DATABASE = (
    "MATCH (d:Database {name: $database_name})\nMATCH (d)-[:CONTAINS]->(s:Schema)\n"
)
_TABLES_OF_DATABASE = _SCHEMAS_OF_DATABASE + "MATCH (s)-[:CONTAINS]->(t:Table)\n"
_COLUMNS_OF_DATABASE = _TABLES_OF_DATABASE + "MATCH (t)-[:CONTAINS]->(c:Column)\n"


def get_schema_columns(database_name: str, schema_name: str) -> pd.DataFrame:
    """The stored columns of one schema as the diff's normalised frame; an
    empty frame when the schema holds none."""
    rows = cypher.read(
        "MATCH (d:Database {name: $database_name})\n"
        "MATCH (s:Schema {database_id: d.id, name: $schema_name})\n"
        "MATCH (s)-[:CONTAINS]->(t:Table)\n"
        "MATCH (t)-[:CONTAINS]->(c:Column)\n"
        "RETURN d.name AS database, s.name AS table_schema, t.name AS table_name,\n"
        "  c.name AS column_name, c.id AS id, c.data_type AS data_type,\n"
        "  c.is_nullable AS is_nullable, c.ordinal_position AS ordinal_position",
        database_name=database_name,
        schema_name=schema_name,
    )
    return normalize_columns(pd.DataFrame(rows))


def get_schema_tables(database_name: str, schema_name: str) -> pd.DataFrame:
    """The stored tables of one schema as the diff's normalised frame; an
    empty frame when the schema holds none."""
    rows = cypher.read(
        "MATCH (d:Database {name: $database_name})\n"
        "MATCH (s:Schema {database_id: d.id, name: $schema_name})\n"
        "MATCH (s)-[:CONTAINS]->(t:Table)\n"
        "RETURN d.name AS database, s.name AS table_schema, t.name AS table_name,\n"
        "  t.id AS id, t.description AS description, t.table_type AS table_type",
        database_name=database_name,
        schema_name=schema_name,
    )
    frame = pd.DataFrame(rows)
    # Nothing reads this, but the column has to exist or normalize_tables sees
    # a different frame shape.
    if not frame.empty and "created" not in frame.columns:
        frame["created"] = None
    return normalize_tables(frame)


def load_schema_from_graph(
    database_name: str, schema_name: str, database_node: CatalogNode | None = None
) -> Schema | None:
    """Rebuild a stored schema, or ``None`` when it has no table or no column."""
    tables_df = get_schema_tables(database_name, schema_name)
    columns_df = get_schema_columns(database_name, schema_name)
    if tables_df.empty or columns_df.empty:
        return None

    if database_node is None:
        database_node = CatalogNode(
            name=database_name, label=Labels.DB, props={"name": database_name}
        )

    schema = Schema(database_node, tables_df, columns_df)
    schema.create_schema_node(schema_name)
    return schema


def get_schemas_ids_and_names(
    database_id: str = None, database_name: str = None
) -> list[dict[str, str]]:
    """``{schema_name, schema_id}`` of one database's schemas, by its id or
    else its name; of every database's when neither is given."""
    returned = "RETURN s.name AS schema_name, s.id AS schema_id"
    if database_id:
        return cypher.read(
            "MATCH (d:Database {id: $database_id})\n"
            f"MATCH (d)-[:CONTAINS]->(s:Schema)\n{returned}",
            database_id=database_id,
        )
    if database_name:
        return cypher.read(_SCHEMAS_OF_DATABASE + returned, database_name=database_name)
    return cypher.read(f"MATCH (:Database)-[:CONTAINS]->(s:Schema)\n{returned}")


def get_table_ids(tables_df: pd.DataFrame, database_name: str) -> pd.DataFrame:
    """Add an ``id`` column carrying each table's stored id, or None.

    This is what makes ids stable across re-ingests. The frame comes back
    unchanged when it is empty or the database holds no table.
    """
    if tables_df is None or tables_df.empty:
        return tables_df

    rows = cypher.read(
        _TABLES_OF_DATABASE
        + "RETURN s.name AS table_schema, t.name AS table_name, t.id AS id",
        database_name=database_name,
    )
    if not rows:
        return tables_df
    return tables_df.merge(
        pd.DataFrame(rows), on=["table_name", "table_schema"], how="left"
    )


def get_column_ids(columns_df: pd.DataFrame, database_name: str) -> pd.DataFrame:
    """Add ``id`` and ``pii_processed`` columns carrying each column's stored
    values, or None. Unchanged when empty or the database holds no column."""
    if columns_df is None or columns_df.empty:
        return columns_df

    rows = cypher.read(
        _COLUMNS_OF_DATABASE + "RETURN s.name AS table_schema, t.name AS table_name,\n"
        "  c.name AS column_name, c.id AS id, c.pii_processed AS pii_processed",
        database_name=database_name,
    )
    if not rows:
        return columns_df
    return columns_df.merge(
        pd.DataFrame(rows),
        on=["table_name", "table_schema", "column_name"],
        how="left",
    )


def add_schemas_edge(edge: list, created: datetime) -> None:
    """Upsert a parent and its child as one unit. *created* is ignored: a new
    node is stamped by its model's default."""
    node_from, node_to = edge[0], edge[1]
    try:
        # One unit: committed separately, a failure on the child leaves a
        # parent nothing hangs off, and the next ingest matches it and carries
        # on as though the edge had been written.
        with graph_transaction():
            parent_id = upsert_row(
                node_from.get_label(),
                node_from.get_match_props(),
                node_from.get_properties(),
            )
            upsert_row(
                node_to.get_label(),
                node_to.get_match_props(),
                node_to.get_properties(),
                parent_id=parent_id,
            )
    except Exception as err:
        logger.exception(err)
        raise Exception(f'Error in "add_schemas_edge" when adding edge: {edge}')


class PendingRows:
    """Nodes held between :func:`merge_schema_nodes` and :func:`merge_schema_edges`.

    One of these belongs to one ``add_schema`` call, so a node no edge ever
    claims dies with that call and two ingests cannot claim each other's.
    Safe to share between the threads of one ingest's edge pass.
    """

    def __init__(self) -> None:
        self._rows: dict[str, dict] = {}
        self._lock = Lock()

    def hold(self, node_id: str, node: dict) -> None:
        with self._lock:
            self._rows[node_id] = node

    def claim(self, node_id: str) -> dict | None:
        """Take the node, if it is still waiting. Each node is claimed once."""
        with self._lock:
            return self._rows.pop(node_id, None)


def merge_schema_nodes(nodes: list[dict], created: datetime, pending: PendingRows):
    """Hold each node's properties until its parent is known.

    ``add_schema`` hands over all Table and Column nodes first and links them
    afterwards. A child's node key includes its parent's id, so a child cannot
    be written before its edge names the parent:
    :func:`merge_schema_edges` does the write. A node with no ``id`` cannot be
    claimed by an edge and is written at once, which raises for a label that
    needs a parent. *created* is ignored.
    """
    for node in nodes:
        node_id = node["props"].get("id") or node["match_props"].get("id")
        if node_id is None:
            upsert_row(
                node["label"],
                node["match_props"],
                node["props"],
                on_match=_source_owned(node),
            )
            continue
        pending.hold(node_id, node)


#: Fields the *source database* owns, refreshed on every re-ingest.
#: ``description`` is deliberately absent: it is curated in the UI and must
#: survive a re-ingest.
_SOURCE_OWNED = {
    Labels.TABLE: ("table_type", "pk"),
    Labels.COLUMN: ("data_type", "is_nullable", "ordinal_position", "sample_values"),
}


def _source_owned(node: dict) -> dict:
    label = node["label"]
    if isinstance(label, list | tuple):
        label = label[0] if label else None
    fields = _SOURCE_OWNED.get(label, ())
    return {k: node["props"][k] for k in fields if k in node["props"]}


def merge_schema_edges(
    edges: list[dict], from_label: str, to_label: str, pending: PendingRows
) -> None:
    """Write each child node, now that its parent id is known.

    A child still pending is upserted under the parent; one written by an
    earlier pass is moved under it, and one that is neither is skipped. The
    call is one unit: all of *edges* or none.

    Raises ``ValueError`` when *to_label* has no parent, and
    :class:`~auto_ontology.store.cypher.MissingNodeError` when an edge names a
    parent that does not exist.
    """
    child = entity_spec(to_label)
    if child.parent_column is None:
        raise ValueError(f"{to_label} has no parent column")

    # One transaction for the batch: a commit is a sync to disk, and an
    # ingest writes tens of thousands of nodes.
    with graph_transaction():
        for edge in edges:
            child_id, parent_id = edge["uid"], edge["vid"]
            node = pending.claim(child_id)

            if node is not None:
                upsert_row(
                    node["label"],
                    node["match_props"],
                    node["props"],
                    parent_id=parent_id,
                    on_match=_source_owned(node),
                )
                continue

            cypher.move_node(child.model, child_id, parent_id)


def add_fks(
    fks_df: pd.DataFrame | None, last_seen: datetime, database_name: str
) -> None:
    """Record each foreign key, stamping *last_seen* so stale ones can be found.

    A key either of whose columns is not in *database_name*'s catalog is
    skipped: a foreign key onto a table outside the ingested set is normal.
    """
    if fks_df is None or fks_df.empty:
        return

    ids = _column_ids_by_name(database_name)

    rows = []
    for row in fks_df.to_dict(orient="records"):
        source = ids.get((row["table_schema"], row["table_name"], row["column_name"]))
        target = ids.get(
            (
                row["referenced_schema"],
                row["referenced_table"],
                row["referenced_column"],
            )
        )
        if source is None or target is None:
            continue
        rows.append({"source": source, "target": target})

    cypher.write_rows(
        "UNWIND $rows AS row\n"
        "MATCH (a:Column {id: row.source})\n"
        "MATCH (b:Column {id: row.target})\n"
        f"MERGE (a)-[r:{graph_schema.FOREIGN_KEY}]->(b) ON CREATE SET r += $prov\n"
        + cypher.changing("r", "SET r.last_seen = $last_seen"),
        rows,
        last_seen=last_seen,
    )


def delete_old_fks(last_seen: datetime, database_name: str) -> None:
    """Remove the foreign keys of *database_name*'s columns that carry a
    ``last_seen`` other than this one.

    A key with no ``last_seen`` is an imported one and stays.
    """
    cypher.write(
        _COLUMNS_OF_DATABASE + f"MATCH (c)-[r:{graph_schema.FOREIGN_KEY}]->(:Column)\n"
        "WHERE r.last_seen IS NOT NULL AND r.last_seen <> $last_seen\n"
        "DELETE r",
        database_name=database_name,
        last_seen=last_seen,
    )


def reset_pks(database_name: str) -> None:
    """Clear the primary key of every table in *database_name*."""
    cypher.write(
        _TABLES_OF_DATABASE + cypher.changing("t", "SET t.pk = null"),
        database_name=database_name,
    )


def add_pks(pks_df: pd.DataFrame | None, database_name: str) -> None:
    """Set each named table's ``pk`` to its primary-key column names, in key order.

    A composite key arrives as several rows. They are put in key order by
    ``ordinal_position``, each column's place in its key, before they are
    grouped; rows from a connector that reports no position keep the order
    they arrived in. Tables the frame does not name keep their ``pk``.
    """
    if pks_df is None or pks_df.empty:
        return
    keys = _keys(pks_df, _table_ids_by_name(database_name))
    _write_pks([{"id": table_id, "pk": pk} for table_id, pk in keys.items()])


def _replace_pks(pks_df: pd.DataFrame | None, database_name: str) -> None:
    """What :func:`reset_pks` and then :func:`add_pks` leave, written once per
    table: a table whose key is what it was keeps its provenance, which the
    two would restamp."""
    ids = _table_ids_by_name(database_name)
    keys = {} if pks_df is None or pks_df.empty else _keys(pks_df, ids)
    _write_pks(
        [{"id": table_id, "pk": keys.get(table_id)} for table_id in ids.values()]
    )


def _write_pks(rows: list[dict[str, Any]]) -> None:
    cypher.write_rows(
        "UNWIND $rows AS row\nMATCH (t:Table {id: row.id})\n"
        + cypher.changing("t", "SET t.pk = row.pk"),
        rows,
    )


def _keys(
    pks_df: pd.DataFrame, ids: dict[tuple[str, str], str]
) -> dict[str, list[str]]:
    """Each named table's stored ``pk``, by table id."""
    if "ordinal_position" in pks_df.columns:
        pks_df = pks_df.assign(
            _key_position=pd.to_numeric(pks_df["ordinal_position"], errors="coerce")
        ).sort_values("_key_position", kind="stable")

    parts: dict[str, list[str]] = {}
    for row in pks_df.to_dict(orient="records"):
        table_id = ids.get((row["table_schema"], row["table_name"]))
        if table_id is None:
            continue
        parts.setdefault(table_id, []).append(row["column_name"])

    encode = graph_schema.node(graph_schema.TABLE).property("pk").encode
    return {table_id: encode(key_columns) for table_id, key_columns in parts.items()}


def _table_ids_by_name(database_name: str) -> dict[tuple[str, str], str]:
    rows = cypher.read(
        _TABLES_OF_DATABASE
        + "RETURN s.name AS schema_name, t.name AS table_name, t.id AS id",
        database_name=database_name,
    )
    return {(r["schema_name"], r["table_name"]): r["id"] for r in rows}


def _column_ids_by_name(database_name: str) -> dict[tuple[str, str, str], str]:
    rows = cypher.read(
        _COLUMNS_OF_DATABASE + "RETURN s.name AS schema_name, t.name AS table_name,\n"
        "  c.name AS column_name, c.id AS id",
        database_name=database_name,
    )
    return {
        (r["schema_name"], r["table_name"], r["column_name"]): r["id"] for r in rows
    }
