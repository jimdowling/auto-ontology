# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What the SQL reset did without being asked, held on relate.

Each test names one guarantee, and asserts what survives as well as what
goes: a delete that removes too much passes any "is it gone?" assertion. The
cascade that took a database's catalog, a reset scoped all-or-nothing, the
statements it leaves and the ones it sweeps, the order of the graph and the
vectors, batches that commit one by one outside a transaction and as one
inside, and lookups that seek. They run in a job's binding on a new store of
their own.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any
from unittest import mock

import pytest

from auto_ontology.catalog.model import CatalogNode
from auto_ontology.dal import custom_analyses, pql_analyses, reset
from auto_ontology.catalog.store import queries
from auto_ontology.dal.tests import support
from auto_ontology.store import context, cypher, graph_schema
from auto_ontology.store.context import graph, graph_transaction
from auto_ontology.store.writer import Writer
from auto_ontology.vectors import render
from auto_ontology.vectors.bound import LocalVectors
from auto_ontology.vectors.store import VectorsStore
from auto_ontology.vectors.tests.support import SPACE, FakeEmbedder, LocalStore


@pytest.fixture
def job(tmp_path: Path) -> Iterator[Writer]:
    from auto_ontology.infra.mysql import store_configured

    if not store_configured():
        pytest.skip("MYSQL_* not set: the history and the lease are in RonDB")
    with support.graph_job(tmp_path) as writer:
        yield writer


class _Vectors(LocalVectors):
    """Vectors on local disk that record each reconciliation: its kinds and
    the number of nodes the graph held when it was asked."""

    def __init__(self, store: LocalStore) -> None:
        super().__init__(VectorsStore.on(store), FakeEmbedder(), SPACE)
        self.calls: list[tuple[tuple[str, ...], int]] = []

    def reconcile(self, kinds: Sequence[str] = (), **options: Any) -> Any:
        self.calls.append((tuple(kinds), _nodes()))
        return super().reconcile(kinds, **options)


@pytest.fixture
def vectors(job: Writer, tmp_path: Path) -> Iterator[_Vectors]:
    store = LocalStore(tmp_path / "vectors")
    found = _Vectors(store)
    try:
        with context.with_vectors(found):
            yield found
    finally:
        store.close()


def _nodes() -> int:
    return graph().read("MATCH (n) WHERE NOT n:Ontology RETURN count(n) AS n")[0]["n"]


def _node(label: str, **values: object) -> str:
    return cypher.merge_node(graph_schema.node(label), values)


def _exists(label: str, node_id: str) -> bool:
    return bool(
        graph().read(
            f"MATCH (n:{label} {{id: $id}}) RETURN n.id AS id", {"id": node_id}
        )
    )


def _link(source: tuple[str, str], kind: str, target: tuple[str, str]) -> None:
    cypher.write(
        f"MATCH (a:{source[0]} {{id: $a}}) MATCH (b:{target[0]} {{id: $b}})\n"
        f"CREATE (a)-[r:{kind}]->(b) SET r += $prov",
        a=source[1],
        b=target[1],
    )


def _world() -> dict[str, str]:
    """``shop`` and ``warehouse``, each a schema ``public`` with a table
    ``orders(id)``, a Term only it represents and a term family; a Term both
    represent."""
    ids: dict[str, str] = {}
    for database in ("shop", "warehouse"):
        ids[database] = _node("Database", name=database)
        schema = ids[f"{database}.public"] = _node(
            "Schema", database_id=ids[database], name="public"
        )
        table = ids[f"{database}.orders"] = _node(
            "Table", schema_id=schema, name="orders"
        )
        ids[f"{database}.orders.id"] = _node("Column", table_id=table, name="id")
        term = ids[f"{database} Order"] = _node(
            "Term", name=f"{database} Order", source="semantic"
        )
        _link(("Table", table), "REPRESENTS", ("Term", term))
        family = ids[f"{database} family"] = _node(
            "TermFamily", schema_id=schema, prefix="OLD"
        )
        cypher.write(
            "MATCH (m:Term {id: $term}) MATCH (f:TermFamily {id: $family})\n"
            "CREATE (m)-[r:MEMBER_OF {base_name: 'orders'}]->(f) SET r += $prov",
            term=term,
            family=family,
        )
    ids["Product"] = _node("Term", name="Product", source="semantic")
    for database in ("shop", "warehouse"):
        _link(
            ("Table", ids[f"{database}.orders"]), "REPRESENTS", ("Term", ids["Product"])
        )
    return ids


def _owner(
    ids: dict[str, str], label: str, name: str, statements: dict[str, list[str]]
) -> str:
    """A SqlAttribute or a CustomAnalysis with *statements*, each reading the
    tables named, as ``add_query`` writes them."""
    owner = CatalogNode(
        name=name,
        label=label,
        props={"name": name, "expression": "x", "source": "manual"},
        match_props={"name": name},
    )
    for text, tables in statements.items():
        sql = CatalogNode(
            name="sql",
            label="Sql",
            props={"sql_full_query": text},
            match_props={"sql_full_query": text},
        )
        edges: list[tuple] = [
            (
                sql,
                CatalogNode(name="t", label="Table", props={}, existing_id=ids[table]),
                {"sql_id": sql.get_id()},
            )
            for table in tables
        ]
        edges.append((owner, sql, {"analysis_id": owner.get_id()}))
        queries.add_query(edges)
    ids[name] = owner.get_id()
    return owner.get_id()


def _statement(ids: dict[str, str], text: str, tables: list[str]) -> str:
    """A statement of the query history reading *tables*."""
    sql = CatalogNode(
        name="sql",
        label="Sql",
        props={"sql_full_query": text},
        match_props={"sql_full_query": text},
    )
    queries.add_query(
        [
            (
                sql,
                CatalogNode(name="t", label="Table", props={}, existing_id=ids[table]),
                {"sql_id": sql.get_id()},
            )
            for table in tables
        ]
    )
    return queries.get_sql_by_full_query(text)


def _sql_of(label: str, owner: str) -> list[str]:
    return [
        row["id"]
        for row in graph().read(
            f"MATCH (o:{label} {{id: $id}}) MATCH (o)-[:HAS_SQL]->(q:Sql) "
            "RETURN q.id AS id",
            {"id": owner},
        )
    ]


# ---------------------------------------------------------------------------
# What a scoped semantic reset takes
# ---------------------------------------------------------------------------


def test_a_term_another_database_represents_survives_and_one_only_ours_goes(
    job: Writer, vectors: _Vectors
) -> None:
    ids = _world()

    reset.delete_semantic_layer("shop")

    assert _exists("Term", ids["Product"]), "a Term warehouse represents too stays"
    assert not _exists("Term", ids["shop Order"])
    assert _exists("Term", ids["warehouse Order"])
    assert (
        graph().read(
            "MATCH (:Table {id: $t})-[r:REPRESENTS]->(:Term {id: $m}) RETURN count(r) AS n",
            {"t": ids["shop.orders"], "m": ids["Product"]},
        )[0]["n"]
        == 1
    ), "the catalog's links stay: only semantic nodes went"


def test_an_owner_reading_another_database_survives_and_a_local_one_goes(
    job: Writer, vectors: _Vectors
) -> None:
    ids = _world()
    for label in ("SqlAttribute", "CustomAnalysis"):
        _owner(ids, label, f"{label} local", {f"SELECT 1 -- {label}": ["shop.orders"]})
        _owner(
            ids,
            label,
            f"{label} crossing",
            {
                f"SELECT 2 -- {label}": ["shop.orders"],
                f"SELECT 3 -- {label}": ["warehouse.orders"],
            },
        )

    reset.delete_semantic_layer("shop")

    for label in ("SqlAttribute", "CustomAnalysis"):
        assert not _exists(label, ids[f"{label} local"]), label
        assert _exists(label, ids[f"{label} crossing"]), label


def test_a_reset_deletes_an_analysis_and_keeps_its_statement(
    job: Writer, vectors: _Vectors
) -> None:
    """``delete_custom_analysis_node`` takes the statement; a reset does not:
    the statement is the query history's too."""
    ids = _world()
    analysis = _owner(ids, "CustomAnalysis", "local", {"SELECT 1": ["shop.orders"]})
    attribute = _owner(ids, "SqlAttribute", "local attr", {"SELECT 2": ["shop.orders"]})
    statements = [
        *_sql_of("CustomAnalysis", analysis),
        *_sql_of("SqlAttribute", attribute),
    ]

    reset.delete_semantic_graph("shop")

    assert not _exists("CustomAnalysis", analysis)
    assert not _exists("SqlAttribute", attribute)
    assert all(_exists("Sql", sql) for sql in statements)
    assert (
        graph().read(
            "UNWIND $ids AS id MATCH (q:Sql {id: id})-[r:SQL]->(:Table) "
            "RETURN count(r) AS n",
            {"ids": statements},
        )[0]["n"]
        == 2
    )


def test_a_column_attribute_goes_by_the_table_it_names(
    job: Writer, vectors: _Vectors
) -> None:
    """By its ``table_id`` property, as the SQL reset did: one no column has
    goes too, and one naming the other database's table stays."""
    ids = _world()
    unlinked = _node(
        "ColumnAttribute",
        name="a",
        source_column="id",
        term_name="Product",
        table_id=ids["shop.orders"],
    )
    theirs = _node(
        "ColumnAttribute",
        name="b",
        source_column="id",
        term_name="Product",
        table_id=ids["warehouse.orders"],
    )
    nowhere = _node(
        "ColumnAttribute", name="c", source_column="", term_name="Product", table_id=""
    )

    reset.delete_semantic_layer("shop")

    assert not _exists("ColumnAttribute", unlinked)
    assert _exists("ColumnAttribute", theirs)
    assert _exists("ColumnAttribute", nowhere)


def test_a_term_family_goes_with_its_databases_schema(
    job: Writer, vectors: _Vectors
) -> None:
    ids = _world()

    reset.delete_semantic_layer("shop")

    assert not _exists("TermFamily", ids["shop family"])
    assert _exists("TermFamily", ids["warehouse family"])


def test_a_scoped_reset_misses_pql_analyses_an_unscoped_one_takes_them(
    job: Writer, vectors: _Vectors
) -> None:
    """Nothing connects a PqlAnalysis to a database. An Acronym is a setting:
    no reset takes it."""
    from auto_ontology.dal import settings as acronyms

    _world()
    pql_analyses.upsert_pql_analysis_node("p", "churn", None, "PREDICT x")
    acronym = acronyms.create_acronym("ARR")

    reset.delete_semantic_layer("shop")
    assert _exists("PqlAnalysis", "p")

    reset.delete_semantic_layer(None)
    assert not _exists("PqlAnalysis", "p")
    assert _exists("Acronym", acronym["id"])
    assert (
        graph().read(
            "MATCH (n) WHERE n:Term OR n:ColumnAttribute OR n:TermFamily "
            "OR n:SqlAttribute OR n:CustomAnalysis RETURN count(n) AS n"
        )[0]["n"]
        == 0
    )
    assert graph().read("MATCH (n:Table) RETURN count(n) AS n")[0]["n"] == 2


# ---------------------------------------------------------------------------
# What a catalog reset takes
# ---------------------------------------------------------------------------


def test_a_database_takes_its_catalog_and_leaves_the_semantic_nodes_unlinked(
    job: Writer, vectors: _Vectors
) -> None:
    ids = _world()
    _node(
        "ColumnAttribute",
        name="a",
        source_column="id",
        term_name="Product",
        table_id=ids["shop.orders"],
    )

    assert reset.delete_data_graph("shop") == 1

    for key in ("shop", "shop.public", "shop.orders", "shop.orders.id", "shop family"):
        assert not any(
            _exists(label, ids[key])
            for label in ("Database", "Schema", "Table", "Column", "TermFamily")
        ), key
    assert _exists("Term", ids["shop Order"]), "a Term is nobody's to take"
    assert _exists("Column", ids["warehouse.orders.id"])


def test_the_sweep_takes_only_statements_nothing_references(
    job: Writer, vectors: _Vectors
) -> None:
    ids = _world()
    attribute = _owner(ids, "SqlAttribute", "attr", {"SELECT a": ["shop.orders"]})
    analysis = _owner(ids, "CustomAnalysis", "analysis", {"SELECT b": ["shop.orders"]})
    history = _statement(ids, "SELECT c", ["shop.orders"])
    shared = _statement(ids, "SELECT d", ["shop.orders", "warehouse.orders"])
    theirs = _statement(ids, "SELECT e", ["warehouse.orders"])
    stray = cypher.merge_node(graph_schema.node("Sql"), {"sql_full_query": "SELECT f"})

    reset.delete_data_graph("shop")

    assert _sql_of("SqlAttribute", attribute), "an attribute's statement stays"
    assert _sql_of("CustomAnalysis", analysis), "an analysis's statement stays"
    assert not _exists("Sql", history), "unreferenced once the catalog went"
    assert _exists("Sql", shared), "still reads the warehouse"
    assert _exists("Sql", theirs)
    assert _exists("Sql", stray), "scoped: only what this reset unlinked"

    reset.delete_data_graph(None)
    assert not _exists("Sql", stray)
    assert not _exists("Sql", theirs)
    assert _sql_of("SqlAttribute", attribute)


def test_a_database_that_does_not_exist_changes_nothing(
    job: Writer, vectors: _Vectors
) -> None:
    _world()
    before = support.graph_counts()

    result = reset.delete_all_data("nowhere")

    assert support.graph_counts() == before
    assert (result.data_rows, result.semantic_rows) == (0, 0)


# ---------------------------------------------------------------------------
# The graph, then the vectors
# ---------------------------------------------------------------------------


def test_the_graph_halves_touch_no_vector_and_the_vector_halves_no_node(
    job: Writer, vectors: _Vectors
) -> None:
    _world()
    super(_Vectors, vectors).reconcile(render.KINDS)
    held = set(vectors.store.fingerprints())
    reset.delete_all_graph("shop")
    assert vectors.calls == []
    assert set(vectors.store.fingerprints()) == held

    before = support.graph_counts()
    result = reset.delete_all_vectors("shop")
    assert support.graph_counts() == before
    assert [kinds for kinds, _ in vectors.calls] == [
        reset.SEMANTIC_KINDS,
        reset.DATA_KINDS,
    ]
    gone = held - set(vectors.store.fingerprints())
    assert result.database_name == "shop" and result.data_rows > 0
    assert result.semantic_rows + result.data_rows == len(gone)


def test_delete_all_data_deletes_the_vectors_after_the_whole_graph(
    job: Writer, vectors: _Vectors
) -> None:
    """A vector whose node is gone is dead weight the next embed pass
    overwrites; a node whose vector is gone is a hit retrieval cannot
    explain."""
    _world()

    reset.delete_all_data(None)

    assert _nodes() == 0
    assert {count for _, count in vectors.calls} == {0}
    assert [kinds for kinds, _ in vectors.calls] == [
        reset.SEMANTIC_KINDS,
        reset.DATA_KINDS,
    ]
    assert vectors.store.fingerprints() == {}


# ---------------------------------------------------------------------------
# Batches
# ---------------------------------------------------------------------------


def _failing_after(statements: int) -> Any:
    """``cypher.write`` that fails the DETACH DELETE after the first
    *statements* of them."""
    real = cypher.write
    seen = {"n": 0}

    def write(statement: str, **parameters: Any) -> list[dict[str, Any]]:
        if "DETACH DELETE" in statement:
            seen["n"] += 1
            if seen["n"] > statements:
                raise RuntimeError("the store went away")
        return real(statement, **parameters)

    return write


def test_outside_a_transaction_each_batch_commits_and_a_rerun_finishes(
    job: Writer, vectors: _Vectors
) -> None:
    ids = _world()
    for n in range(5):
        _node("Column", table_id=ids["shop.orders"], name=f"c{n}")
    with (
        mock.patch.object(cypher, "BATCH", 2),
        mock.patch.object(cypher, "write", _failing_after(2)),
        pytest.raises(RuntimeError),
    ):
        reset.delete_data_graph("shop")

    columns = graph().read(
        "MATCH (t:Table {id: $t})-[:CONTAINS]->(c:Column) RETURN count(c) AS n",
        {"t": ids["shop.orders"]},
    )[0]["n"]
    assert columns == 2, "two batches of two committed before the failure"
    assert _exists("Database", ids["shop"])

    reset.delete_data_graph("shop")
    assert not _exists("Database", ids["shop"])
    assert not _exists("Table", ids["shop.orders"])


def test_inside_a_transaction_the_reset_is_one_unit(
    job: Writer, vectors: _Vectors
) -> None:
    ids = _world()
    before = support.graph_counts()
    with (
        mock.patch.object(cypher, "BATCH", 1),
        mock.patch.object(cypher, "write", _failing_after(3)),
        pytest.raises(RuntimeError),
        graph_transaction(),
    ):
        reset.delete_all_graph("shop")

    assert support.graph_counts() == before
    assert _exists("Term", ids["shop Order"])


def test_a_reset_in_one_transaction_of_many_batches_still_deletes_everything(
    job: Writer, vectors: _Vectors
) -> None:
    """The deletes are statements of their own, batched in Python: no
    ``CALL { } IN TRANSACTIONS``, which relate refuses inside a transaction."""
    ids = _world()
    with mock.patch.object(cypher, "BATCH", 1), graph_transaction():
        reset.delete_all_graph("shop")
    assert not _exists("Database", ids["shop"])
    assert _exists("Database", ids["warehouse"])


# ---------------------------------------------------------------------------
# Lookups
# ---------------------------------------------------------------------------


def test_a_scoped_reset_seeks_and_scans_no_label(
    job: Writer, vectors: _Vectors
) -> None:
    ids = _world()
    _owner(ids, "SqlAttribute", "attr", {"SELECT a": ["shop.orders"]})
    _owner(ids, "CustomAnalysis", "analysis", {"SELECT b": ["shop.orders"]})
    _statement(ids, "SELECT c", ["shop.orders"])
    support.index_foreign_lookups()

    found = {
        "delete_semantic_graph": support.scans(
            job, lambda: reset.delete_semantic_graph("shop")
        ),
        "delete_data_graph": support.scans(
            job, lambda: reset.delete_data_graph("shop")
        ),
    }
    assert {name: scans for name, scans in found.items() if scans} == {}


def test_the_analyses_groups_delete_is_not_what_a_reset_calls(
    job: Writer, vectors: _Vectors
) -> None:
    """The control for the statement kept above: the delete route takes it."""
    ids = _world()
    analysis = _owner(ids, "CustomAnalysis", "local", {"SELECT 1": ["shop.orders"]})
    statements = _sql_of("CustomAnalysis", analysis)

    custom_analyses.delete_custom_analysis_node(analysis)

    assert not any(_exists("Sql", sql) for sql in statements)
