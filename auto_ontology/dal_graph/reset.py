# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Per-database reset on the relate store: a database's catalog, its semantic
layer, or both, and their embeddings.

What a delete takes with it is :data:`auto_ontology.store.graph_schema.OWNED`,
through :func:`~auto_ontology.store.cypher.delete_nodes`: a Database owns its
Schemas, a Schema its Tables and TermFamilies, a Table its Columns, and every
relationship of a deleted node goes with it. Nothing owns a Term, a
ColumnAttribute, a SqlAttribute, a CustomAnalysis or a Sql: a catalog reset
leaves them without their links, as the SQL cascade left their rows.

**The graph and the vectors are deleted apart.** The vector store is outside
the graph's transactions, and a job publishes the graph before it deletes
vectors (plan D15): a vector whose node is gone is dead weight the next embed
pass overwrites, a node whose vector is gone is a hit retrieval cannot
explain. So each layer has a function for its nodes
(:func:`delete_semantic_graph`, :func:`delete_data_graph`,
:func:`delete_all_graph`) and one for its vectors
(:func:`delete_semantic_vectors`, :func:`delete_data_vectors`,
:func:`delete_all_vectors`); :func:`delete_semantic_layer`,
:func:`delete_data_layer` and :func:`delete_all_data` run both, nodes first,
with no publish between.

**Run outside** :func:`~auto_ontology.store.context.graph_transaction`. The
deletes go in batches of :data:`~auto_ontology.store.cypher.BATCH` nodes, each
committing by itself, so an interrupted reset leaves a smaller graph and
running it again finishes it. Inside a transaction the whole reset is one
commit, and of a large store that can pass relate's 256 MiB WAL record cap;
``CALL { } IN TRANSACTIONS``, the in-statement form of the same batching, is
refused inside one, and is not used here.

Deletes never cross a database: a Term, a SqlAttribute or a CustomAnalysis
that another database's tables also reach survives a scoped reset. A scoped
semantic reset does not reach a PqlAnalysis, which nothing connects to a
database.

The transcript tier (``conversation``, ``conversation_node``,
``conversation_edge``) stays in RonDB and is not ported (plan D30): a reset
here leaves its rows, which the SQL reset deleted with their database.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable
from dataclasses import dataclass

from auto_ontology.store import cypher
from auto_ontology.store.graph_schema import (
    COLUMN_ATTRIBUTE,
    CUSTOM_ANALYSIS,
    DATABASE,
    PQL_ANALYSIS,
    SQL,
    SQL_ATTRIBUTE,
    TERM,
    TERM_FAMILY,
)
from auto_ontology.vdb import (
    get_conversation_semantic_vdb,
    get_conversation_vdb,
    get_data_vdb,
    get_one_hop_path_vdb,
    get_semantic_vdb,
)

logger = logging.getLogger(__name__)

# P1f: entity resolution's NAMES (Column -> Term), the column__names table,
# goes here with no code and no OWNED entry. A Column's or a Term's DETACH
# DELETE takes the relationship and leaves the node at its other end, as the
# column__names cascade from either row did; neither end owns the other. A
# Term that only NAMES reaches, and no table REPRESENTS, belongs to no
# database here: a scoped semantic reset leaves it, an unscoped one deletes it.

#: The labels of the semantic layer an unscoped reset deletes, in the SQL
#: reset's order. ``TextAttribute`` and ``Analysis``, tables nothing wrote,
#: have no label. An ``Acronym`` is a setting and stays.
_SEMANTIC_LABELS = (
    TERM_FAMILY,
    TERM,
    COLUMN_ATTRIBUTE,
    SQL_ATTRIBUTE,
    PQL_ANALYSIS,
    CUSTOM_ANALYSIS,
)


@dataclass
class ResetResult:
    """Summary of what a :func:`delete_all_data` call removed."""

    #: ``None`` when the reset covered every database, matching
    #: ``delete_all_data``'s own optional argument.
    database_name: str | None
    data_rows: int
    semantic_rows: int


def _ids(statement: str, **parameters: object) -> list[str]:
    return [row["id"] for row in cypher.read(statement, **parameters)]


def _table_ids(database_name: str) -> list[str]:
    """The tables of one database."""
    return _ids(
        "MATCH (d:Database {name: $name})\n"
        "MATCH (d)-[:CONTAINS]->(s:Schema)\n"
        "MATCH (s)-[:CONTAINS]->(t:Table)\n"
        "RETURN t.id AS id",
        name=database_name,
    )


def _only_ours(owners: Iterable[str], touched: str, tables: set[str]) -> list[str]:
    """The *owners* every table of which is in *tables*.

    *touched* reads, for ``UNWIND $rows AS id`` owner ids, ``owner`` and
    ``table``: every table each one reaches. An owner reached from *tables*
    has at least one.
    """
    reached: dict[str, set[str]] = {owner: set() for owner in owners}
    for row in cypher.read_rows(touched, sorted(reached)):
        reached[row["owner"]].add(row["table"])
    return sorted(owner for owner, found in reached.items() if found <= tables)


def _scoped_semantic_ids(database_name: str) -> list[tuple[str, list[str]]]:
    """``(label, ids)`` of the semantic nodes belonging to one database.

    Each reaches a database by its own path: a TermFamily through its Schema,
    a Term through the tables that represent it, a ColumnAttribute through its
    ``table_id``, a SqlAttribute and a CustomAnalysis through the tables their
    statements read. A Term, a SqlAttribute and a CustomAnalysis belong to it
    only when every table they reach is this database's: one another database
    reaches is that database's too.
    """
    tables = _table_ids(database_name)
    ours = set(tables)
    doomed = [
        (
            TERM_FAMILY,
            _ids(
                "MATCH (d:Database {name: $name})\n"
                "MATCH (d)-[:CONTAINS]->(s:Schema)\n"
                "MATCH (s)-[:CONTAINS]->(f:TermFamily)\n"
                "RETURN f.id AS id",
                name=database_name,
            ),
        ),
        (
            TERM,
            _only_ours(
                (
                    row["id"]
                    for row in cypher.read_rows(
                        "UNWIND $rows AS id\n"
                        "MATCH (t:Table) WHERE t.id = id\n"
                        "MATCH (t)-[:REPRESENTS]->(m:Term)\n"
                        "RETURN DISTINCT m.id AS id",
                        tables,
                    )
                ),
                "UNWIND $rows AS id\n"
                "MATCH (m:Term) WHERE m.id = id\n"
                "MATCH (t:Table)-[:REPRESENTS]->(m)\n"
                "RETURN m.id AS owner, t.id AS table",
                ours,
            ),
        ),
        (
            COLUMN_ATTRIBUTE,
            [
                row["id"]
                for row in cypher.read_rows(
                    "UNWIND $rows AS id\n"
                    "MATCH (a:ColumnAttribute) WHERE a.table_id = id\n"
                    "RETURN a.id AS id",
                    tables,
                )
            ],
        ),
    ]
    for label in (SQL_ATTRIBUTE, CUSTOM_ANALYSIS):
        owners = (
            row["id"]
            for row in cypher.read_rows(
                "UNWIND $rows AS id\n"
                "MATCH (t:Table) WHERE t.id = id\n"
                "MATCH (q:Sql)-[:SQL]->(t)\n"
                f"MATCH (o:{label})-[:HAS_SQL]->(q)\n"
                "RETURN DISTINCT o.id AS id",
                tables,
            )
        )
        touched = (
            "UNWIND $rows AS id\n"
            f"MATCH (o:{label}) WHERE o.id = id\n"
            "MATCH (o)-[:HAS_SQL]->(q:Sql)\n"
            "MATCH (q)-[:SQL]->(t:Table)\n"
            "RETURN o.id AS owner, t.id AS table"
        )
        doomed.append((label, _only_ours(owners, touched, ours)))
    return doomed


def delete_semantic_graph(database_name: str | None = None) -> int:
    """Delete the semantic nodes of one database, or of every database, and
    return how many went. The catalog stays, and so do the Sql nodes: a
    statement is the query history's too.

    Scoped, it deletes the database's TermFamilies, ColumnAttributes, and the
    Terms, SqlAttributes and CustomAnalyses only it reaches (see
    :func:`_scoped_semantic_ids`); every id is read before anything is
    deleted, since deleting a Term takes the ``REPRESENTS`` that scoped it.
    Unscoped, it deletes every node of those labels and every PqlAnalysis.
    SqlAttributes and CustomAnalyses go with
    :func:`~auto_ontology.store.cypher.delete_nodes`, which keeps their Sql,
    not ``delete_custom_analysis_node``, which deletes it.

    Run outside ``graph_transaction()``: see the module.
    """
    if database_name is None:
        doomed = [
            (label, _ids(f"MATCH (n:{label}) RETURN n.id AS id"))
            for label in _SEMANTIC_LABELS
        ]
    else:
        doomed = _scoped_semantic_ids(database_name)
    deleted = sum(cypher.delete_nodes(label, ids) for label, ids in doomed)
    logger.info(
        "delete_semantic_layer: removed %d semantic nodes for database %s",
        deleted,
        database_name or "<all>",
    )
    return deleted


def delete_semantic_vectors(database_name: str | None = None) -> int:
    """Delete the semantic layer's embeddings of one database, or of all, and
    return how many vector rows went. Call it after the graph delete has been
    published (see the module)."""
    semantic_vdb = get_semantic_vdb()
    if database_name is None:
        deleted = semantic_vdb.delete_all()
    else:
        deleted = len(semantic_vdb.delete_by_database(database_name))
    logger.info(
        "delete_semantic_layer: removed %d semantic vector rows for database %s",
        deleted,
        database_name or "<all>",
    )
    return deleted


def delete_semantic_layer(database_name: str | None = None) -> int:
    """Delete semantic nodes and their embeddings. The catalog survives.

    Custom analyses, SQL and predictive alike, are part of what goes: they are
    user-authored, so nothing recompiles them afterwards.

    Returns the number of **vector rows** deleted, not nodes: the caller
    reports it as "embeddings removed". The node count is logged. Runs
    :func:`delete_semantic_graph` and then :func:`delete_semantic_vectors`
    with no publish between; a job that publishes calls the two itself.
    """
    delete_semantic_graph(database_name)
    return delete_semantic_vectors(database_name)


def _delete_orphaned_statements(candidate_ids: list[str] | None = None) -> int:
    """Delete the Sql nodes nothing references any more, and return how many.

    An orphan reads no Table or Column (``SQL``) and no SqlAttribute or
    CustomAnalysis has it (``HAS_SQL``): the semantic tier's statements
    survive a catalog reset. *candidate_ids* narrows the sweep to the
    statements a scoped reset unlinked; ``None`` sweeps every statement, which
    is what a whole-store reset wants. One writer holds the store, so no
    ingest links a statement between the read and the delete.
    """
    orphan = (
        "NOT EXISTS { MATCH (q)-[:SQL]->() }\n"
        "AND NOT EXISTS { MATCH (:SqlAttribute)-[:HAS_SQL]->(q) }\n"
        "AND NOT EXISTS { MATCH (:CustomAnalysis)-[:HAS_SQL]->(q) }\n"
    )
    if candidate_ids is None:
        ids = _ids(f"MATCH (q:Sql) WHERE {orphan}RETURN q.id AS id")
    else:
        ids = [
            row["id"]
            for row in cypher.read_rows(
                "UNWIND $rows AS id\n"
                "MATCH (q:Sql) WHERE q.id = id\n"
                f"WITH q WHERE {orphan}RETURN q.id AS id",
                candidate_ids,
            )
        ]
    removed = cypher.delete_nodes(SQL, ids)
    if removed:
        logger.info("delete_data_layer: removed %d orphaned statements", removed)
    return removed


def delete_data_graph(database_name: str | None = None) -> int:
    """Delete one database's catalog, or every database's, and the statements
    it leaves unreferenced; return how many Database nodes went.

    The Database takes its Schemas, Tables, Columns and TermFamilies, and
    every relationship of them: keys, joins, the ``SQL`` links of statements,
    ``REPRESENTS``, ``HAS_ATTRIBUTE``, ``SEMANTIC_FK``, ``MEMBER_OF``, tags
    and zones. Terms and attributes stay, unlinked. A Sql node is owned by
    nothing, so the statements the database's tables were read by are swept
    afterwards, when nothing else references them: left behind, the next
    ingest would merge into them and their counters would carry over.

    Run outside ``graph_transaction()``: see the module.
    """
    if database_name is None:
        candidates = None
        databases = _ids("MATCH (d:Database) RETURN d.id AS id")
    else:
        # Read before the delete takes the links that name them.
        candidates = [
            row["id"]
            for row in cypher.read_rows(
                "UNWIND $rows AS id\n"
                "MATCH (t:Table) WHERE t.id = id\n"
                "MATCH (q:Sql)-[:SQL]->(t)\n"
                "RETURN DISTINCT q.id AS id",
                _table_ids(database_name),
            )
        ]
        databases = _ids(
            "MATCH (d:Database {name: $name}) RETURN d.id AS id", name=database_name
        )
    deleted = cypher.delete_nodes(DATABASE, databases)
    logger.info(
        "delete_data_layer: removed %d databases for database %s",
        deleted,
        database_name or "<all>",
    )
    _delete_orphaned_statements(candidates)
    return deleted


def delete_data_vectors(database_name: str | None = None) -> int:
    """Delete the data tier's embeddings of one database, or of all, and
    return how many vector rows went: the catalog's collection and the three
    conversation ones. Call it after the graph delete has been published."""
    deleted = 0
    for vdb in (
        get_data_vdb(),
        get_conversation_vdb(),
        get_conversation_semantic_vdb(),
        get_one_hop_path_vdb(),
    ):
        if database_name is None:
            deleted += vdb.delete_all()
        else:
            deleted += len(vdb.delete_by_database(database_name))
    logger.info(
        "delete_data_layer: removed %d data vector rows for database %s",
        deleted,
        database_name or "<all>",
    )
    return deleted


def delete_data_layer(database_name: str | None = None) -> int:
    """Delete a database's catalog and its embeddings, and return the number
    of vector rows deleted. Runs :func:`delete_data_graph` and then
    :func:`delete_data_vectors` with no publish between."""
    delete_data_graph(database_name)
    return delete_data_vectors(database_name)


def delete_all_graph(database_name: str | None = None) -> None:
    """Delete every node of a database, both layers: the semantic layer
    first, since it is scoped through the catalog's ``REPRESENTS`` and
    ``SQL``, which the catalog delete takes. Run again after an interruption,
    it finishes the job.

    Run outside ``graph_transaction()``: see the module.
    """
    delete_semantic_graph(database_name)
    delete_data_graph(database_name)


def delete_all_vectors(database_name: str | None = None) -> ResetResult:
    """Delete every embedding of a database, both layers, and say how many
    went. Call it after :func:`delete_all_graph` has been published."""
    result = ResetResult(
        database_name=database_name,
        semantic_rows=delete_semantic_vectors(database_name),
        data_rows=delete_data_vectors(database_name),
    )
    logger.info(
        "delete_all_data: removed %d vector rows for database %s "
        "(%d data, %d semantic)",
        result.data_rows + result.semantic_rows,
        database_name,
        result.data_rows,
        result.semantic_rows,
    )
    return result


def delete_all_data(database_name: str | None = None) -> ResetResult:
    """Delete every trace of a database, both layers and their embeddings:
    :func:`delete_all_graph`, then :func:`delete_all_vectors`, with no
    publish between.

    The semantic layer is user-authored, so nothing recompiles it; a reset
    that stopped after the semantic pass has still lost it.
    """
    delete_all_graph(database_name)
    return delete_all_vectors(database_name)
