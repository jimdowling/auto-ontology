# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The ontology's sources on relate: the ``connection`` of a ``Database``.

What the SQL did without being asked: an upsert on the database name that
created the row before anything was ingested, a JSON column, ``NULL`` for a
database that is no source, and a probe of the store for the health check.
They run in a job's binding on a new store of their own.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest

from auto_ontology.dal_graph import connections
from auto_ontology.dal_graph.tests import support
from auto_ontology.store import cypher, graph_schema, provenance
from auto_ontology.store.context import GraphNotBoundError, graph
from auto_ontology.store.provenance import Source
from auto_ontology.store.writer import Writer


@pytest.fixture
def job(tmp_path: Path) -> Iterator[Writer]:
    from auto_ontology.infra.mysql import store_configured

    if not store_configured():
        pytest.skip("MYSQL_* not set: the history and the lease are in RonDB")
    with support.graph_job(tmp_path) as writer:
        yield writer


def _props(name: str) -> dict:
    return graph().read(
        "MATCH (d:Database {name: $name}) RETURN properties(d) AS p", {"name": name}
    )[0]["p"]


def test_a_source_creates_its_database_before_anything_is_ingested(
    job: Writer,
) -> None:
    job.operation_id = "add"
    with provenance.source(Source.PERSON):
        row = connections.insert_connection(
            connection='{"data_source": " sales ", "schemas": ["public", " "]}',
            database_name="sales_db",
        )
    assert row["name"] == "sales_db"
    assert row["connection"] == {
        "data_source": "sales",
        "schemas": ["public"],
        "table_regex": None,
    }
    assert row["description_certified"] is False
    assert row["created"] is not None and row["id"]
    stored = _props("sales_db")
    # A map is not a property: the source is JSON text.
    assert isinstance(stored["connection"], str)
    assert (stored["src"], stored["gen"]) == ("person", "add")


def test_the_same_source_again_changes_nothing_and_another_restamps(
    job: Writer,
) -> None:
    job.operation_id = "first"
    with provenance.source(Source.IMPORT, "ontology.yaml"):
        connections.insert_connection(
            connection={"data_source": "first"}, database_name="db"
        )
    before = _props("db")
    job.operation_id = "again"
    connections.insert_connection(
        connection={"data_source": "first"}, database_name="db"
    )
    assert _props("db") == before
    assert (before["src"], before["src_ref"]) == ("import", "ontology.yaml")

    job.operation_id = "edit"
    with provenance.source(Source.PERSON):
        row = connections.insert_connection(
            connection={"data_source": "second", "table_regex": "^f"},
            database_name="db",
        )
    after = _props("db")
    assert row["connection"]["data_source"] == "second"
    assert row["id"] == before["id"]
    assert (after["src"], after.get("src_ref"), after["gen"]) == (
        "person",
        None,
        "first",
    )


def test_a_source_refuses_credentials_and_writes_nothing(job: Writer) -> None:
    for bad, message in (
        ({"data_source": "sales", "password": "secret"}, "credentials"),
        ({"schemas": ["x"]}, "Hopsworks data source"),
        ({"data_source": "s", "schemas": "public"}, "list of schema names"),
        ("[1]", "JSON object"),
    ):
        with pytest.raises(ValueError, match=message):
            connections.insert_connection(connection=bad, database_name="db")
    assert graph().read("MATCH (d:Database) RETURN count(d) AS n")[0]["n"] == 0


def test_only_databases_with_a_source_are_listed_by_name(job: Writer) -> None:
    cypher.merge_node(graph_schema.node("Database"), {"name": "imported"})
    for name in ("zeta", "alpha"):
        connections.insert_connection(
            connection={"data_source": f"ds_{name}"}, database_name=name
        )
    assert connections.list_connections() == [
        {
            "data_source": "ds_alpha",
            "schemas": [],
            "table_regex": None,
            "database_name": "alpha",
        },
        {
            "data_source": "ds_zeta",
            "schemas": [],
            "table_regex": None,
            "database_name": "zeta",
        },
    ]


def test_clearing_a_source_keeps_the_database_and_its_catalog(job: Writer) -> None:
    connections.insert_connection(connection={"data_source": "s"}, database_name="db")
    database = _props("db")["id"]
    cypher.merge_node(
        graph_schema.node("Schema"), {"database_id": database, "name": "public"}
    )
    job.operation_id = "clear"
    connections.clear_connection(database_name="db")
    connections.clear_connection(database_name="nowhere")

    stored = _props("db")
    assert "connection" not in stored
    assert stored["gen"] != "clear" and stored["at"] is not None
    assert connections.list_connections() == []
    schemas = graph().read("MATCH (:Database)-[:CONTAINS]->(s) RETURN count(s) AS n")
    assert schemas[0]["n"] == 1

    job.operation_id = "clear again"
    connections.clear_connection(database_name="db")
    assert _props("db") == stored


def test_the_probe_needs_a_graph_and_passes_on_one(job: Writer) -> None:
    connections.verify_connectivity()


def test_the_probe_raises_without_a_graph() -> None:
    with pytest.raises(GraphNotBoundError):
        connections.verify_connectivity()
