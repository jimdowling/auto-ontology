# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The catalog group's writes stamp their provenance (plan D29).

What the provenance gate (:class:`.support.ProvenanceGate`) cannot tell
from the graph alone: which source a write path claims, and that a re-ingest
of what did not change leaves the stamps as they were. Each test runs in an
ingest job's binding on a new store of its own; a new operation is started by
naming it on the writer, as a publish would.
"""

from __future__ import annotations

from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from auto_ontology.catalog.model.node import CatalogNode
from auto_ontology.dal import datasources as ds
from auto_ontology.catalog import write
from auto_ontology.catalog.store import queries
from auto_ontology.dal_graph.tests import support
from auto_ontology.store import cypher, graph_schema, provenance
from auto_ontology.store.context import graph
from auto_ontology.store.writer import Writer


@pytest.fixture
def job(tmp_path: Path) -> Iterator[Writer]:
    from auto_ontology.infra.mysql import store_configured

    if not store_configured():
        pytest.skip("MYSQL_* not set: the history and the lease are in RonDB")
    with support.graph_job(tmp_path) as writer:
        writer.operation_id = "op-1"
        yield writer


def _node(label: str, **values: object) -> str:
    return cypher.merge_node(graph_schema.node(label), values)


def _stamp(label: str, node_id: str) -> dict[str, Any]:
    props = graph().read(
        f"MATCH (n:{label} {{id: $id}}) RETURN properties(n) AS p", {"id": node_id}
    )[0]["p"]
    return {name: props.get(name) for name in provenance.PROPERTIES}


def _relationships(kind: str) -> list[dict[str, Any]]:
    return [
        {name: row["p"].get(name) for name in ("src", "src_ref", "gen", "at", "refs")}
        for row in graph().read(
            f"MATCH ()-[r:{kind}]->() RETURN properties(r) AS p ORDER BY r.gen"
        )
    ]


def _shop() -> dict[str, str]:
    ids = {"shop": _node("Database", name="shop")}
    ids["public"] = _node("Schema", database_id=ids["shop"], name="public")
    for table, columns in (("orders", ("id", "customer_id")), ("customers", ("id",))):
        ids[table] = _node("Table", schema_id=ids["public"], name=table)
        for column in columns:
            ids[f"{table}.{column}"] = _node("Column", table_id=ids[table], name=column)
    return ids


def _pks(*tables: str) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "table_schema": "public",
                "table_name": table,
                "column_name": "id",
                "ordinal_position": 1,
            }
            for table in tables
        ]
    )


def test_the_catalog_is_stamped_as_the_source_catalog_and_a_patch_by_its_block(
    job: Writer,
) -> None:
    ids = _shop()
    created = _stamp("Table", ids["orders"])
    assert (created["src"], created["gen"], created["by"]) == (
        "source_catalog",
        "op-1",
        job.lease.holder,
    )
    job.operation_id = "op-2"
    with provenance.source(provenance.Source.PERSON, "alice"):
        ds.patch_catalog_node(ids["orders"], {"description": "Every order."})
    patched = _stamp("Table", ids["orders"])
    assert (patched["src"], patched["src_ref"], patched["gen"]) == (
        "person",
        "alice",
        "op-1",
    )
    assert patched["at"] > created["at"]


def test_the_query_history_stamps_its_statements_and_links_as_its_own(
    job: Writer,
) -> None:
    ids = _shop()
    text = "SELECT o.id FROM orders o JOIN customers c ON o.customer_id = c.id"
    statement = CatalogNode(
        name="q",
        label="Sql",
        props={"sql_full_query": text},
        match_props={"sql_full_query": text},
    )
    orders = CatalogNode(
        name="orders", label="Table", props={}, existing_id=ids["orders"]
    )
    queries.add_query([(statement, orders, {"sql_id": statement.id})])
    sql_id = queries.get_sql_by_full_query(text)
    assert _stamp("Sql", sql_id)["src"] == "query_history"
    [reads] = _relationships("SQL")
    assert (reads["src"], reads["gen"]) == ("query_history", "op-1")
    # The table it reads was there already, and is left as it was.
    assert _stamp("Table", ids["orders"])["src"] == "source_catalog"

    def join(ref: str) -> None:
        source, target = (
            CatalogNode(name=name, label="Column", props={}, existing_id=ids[name])
            for name in ("orders.customer_id", "customers.id")
        )
        queries.add_query([(source, target, {"join": True, "refs": [ref]})])

    join("first")
    job.operation_id = "op-2"
    join("second")
    [joined] = _relationships("JOIN")
    assert (joined["src"], joined["gen"], joined["refs"]) == (
        "query_history",
        "op-1",
        ["first", "second"],
    )

    job.operation_id = "op-3"
    seen = CatalogNode(
        name="q",
        label="Sql",
        props={"total_counter": 2, "last_query_timestamp": datetime.now(UTC)},
    )
    queries.update_counters_and_timestamps_for_query_and_affected_data(sql_id, seen)
    counted = _stamp("Sql", sql_id)
    assert (counted["src"], counted["gen"]) == ("query_history", "op-1")


def test_a_reingest_of_the_same_keys_leaves_the_stamps_and_a_new_key_restamps(
    job: Writer,
) -> None:
    ids = _shop()
    write.populate_pks(_pks("orders", "customers"), "shop")
    keyed = {table: _stamp("Table", ids[table]) for table in ("orders", "customers")}

    job.operation_id = "op-2"
    write.populate_pks(_pks("orders", "customers"), "shop")
    assert {table: _stamp("Table", ids[table]) for table in keyed} == keyed

    job.operation_id = "op-3"
    write.populate_pks(_pks("orders"), "shop")
    assert _stamp("Table", ids["orders"]) == keyed["orders"]
    lost = _stamp("Table", ids["customers"])
    assert lost["gen"] == "op-1" and lost["at"] > keyed["customers"]["at"]


def test_a_foreign_key_is_stamped_and_seeing_it_again_restamps_it(
    job: Writer,
) -> None:
    _shop()
    fks = pd.DataFrame(
        [
            {
                "table_schema": "public",
                "table_name": "orders",
                "column_name": "customer_id",
                "referenced_schema": "public",
                "referenced_table": "customers",
                "referenced_column": "id",
            }
        ]
    )
    write.populate_fks(fks, "shop")
    [first] = _relationships("FOREIGN_KEY")
    assert (first["src"], first["gen"]) == ("source_catalog", "op-1")

    # last_seen moves on every ingest that sees the key, and the key takes
    # that ingest's stamp: its at is when an ingest last confirmed it.
    job.operation_id = "op-2"
    write.populate_fks(fks, "shop")
    [again] = _relationships("FOREIGN_KEY")
    assert again["gen"] == "op-1" and again["at"] > first["at"]
