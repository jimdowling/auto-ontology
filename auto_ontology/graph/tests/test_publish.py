# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The graph the graph job publishes, built from a small catalog on the test store.

Needs a migrated database, and the ``relate`` CLI on PATH at the version of the
``relate-db`` package (``make relate-cli``).
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(
    not os.environ.get("MYSQL_USER"), reason="MYSQL_* not set"
)


def _rows(db, query: str) -> list[dict]:
    return [dict(row) for row in db.execute(query)]


@pytest.fixture
def catalog() -> None:
    from auto_ontology.dal import schema as s
    from auto_ontology.dal.session import store

    # The graph is the whole store, so other tests' rows would be in it too.
    for table in reversed(s.METADATA.sorted_tables):
        if table is not s.schema_version:
            store().query_write(table.delete())

    def insert(table, **values) -> None:
        store().query_write(table.insert().values(**values))

    insert(
        s.catalog_database,
        id="db",
        name="sales",
        dialect="mysql",
        connection={"data_source": "sales_mysql", "schemas": [], "table_regex": None},
    )
    insert(s.catalog_schema, id="sch", database_id="db", name="sales")
    insert(s.catalog_table, id="orders", schema_id="sch", name="orders", pk=["id"])
    insert(s.catalog_table, id="customers", schema_id="sch", name="customers")
    for table_id, name, samples in [
        ("orders", "id", None),
        ("orders", "customer_id", '["7", "8"]'),
        ("customers", "id", None),
        ("customers", "email", '["a@example.com"]'),
    ]:
        insert(
            s.catalog_column,
            id=f"{table_id}.{name}",
            table_id=table_id,
            name=name,
            sample_values=samples,
        )
    insert(
        s.column__foreign_key,
        source_column_id="orders.customer_id",
        target_column_id="customers.id",
    )
    insert(s.term, id="customer", name="Customer", synonyms=["client", "buyer"])
    insert(s.table__term, table_id="customers", term_id="customer")
    insert(
        s.column_attribute,
        id="email-attr",
        name="email",
        source_column="email",
        term_name="Customer",
        table_id="customers",
    )
    insert(s.column_attribute__term, attribute_id="email-attr", term_id="customer")
    insert(
        s.column__has_attribute, column_id="customers.email", attribute_id="email-attr"
    )
    insert(s.tag, id="pii", name="PII")
    insert(s.rule, id="emails", name="emails", search_term="email", created_by="owner")
    insert(
        s.tag_target,
        id="tt",
        tag_id="pii",
        column_id="customers.email",
        rule_id="emails",
    )
    insert(s.sql_query, id="q1", sql_full_query="SELECT count(*) FROM orders")
    insert(s.sql_query__table, sql_query_id="q1", table_id="orders")
    insert(
        s.column__names,
        column_id="orders.customer_id",
        term_id="customer",
        state="certified",
        proposed_by="person",
        decided_by="ada",
    )
    insert(
        s.column__names,
        column_id="customers.email",
        term_id="customer",
        state="rejected",
        proposed_by="model",
    )


def test_the_published_graph_holds_the_ontology(catalog: None, tmp_path: Path) -> None:
    from auto_ontology.graph.publish import publish
    from auto_ontology.graph.reader import describe, open_projection

    target = tmp_path / "relate.db"
    counts = publish("sales-ontology", target)
    assert counts["Table"] == 2
    assert counts["Column"] == 4
    assert counts["CONTAINS"] == 1 + 2 + 4

    [checkpoint] = list(target.iterdir())
    assert checkpoint.name.startswith("checkpoint-")

    db = open_projection(target)
    try:
        facts = describe(db)
        assert facts["name"] == "sales-ontology"
        assert facts["checkpoint"] == checkpoint.name
        assert facts["graph_model"] == 1
        assert facts["nodes"]["Term"] == 1
        assert facts["relationships"]["FOREIGN_KEY"] == 1

        assert _rows(
            db,
            "MATCH (:Database {name: 'sales'})-[:CONTAINS]->(:Schema)"
            "-[:CONTAINS]->(t:Table)-[:REPRESENTS]->(term:Term) "
            "RETURN t.name AS table, term.name AS term, term.synonyms AS synonyms",
        ) == [
            {"table": "customers", "term": "Customer", "synonyms": ["client", "buyer"]}
        ]
        assert _rows(
            db,
            "MATCH (:Table {name: 'orders'})-[:CONTAINS]->(c:Column)"
            "-[:FOREIGN_KEY]->(k:Column)<-[:CONTAINS]-(t:Table) "
            "RETURN c.name AS column, t.name AS references",
        ) == [{"column": "customer_id", "references": "customers"}]
        assert _rows(
            db,
            "MATCH (c:Column)-[:HAS_ATTRIBUTE]->(:ColumnAttribute)"
            "-[:PROPERTY_OF]->(t:Term) RETURN c.name AS column, t.name AS term",
        ) == [{"column": "email", "term": "Customer"}]
        assert _rows(
            db,
            "MATCH (c:Column)-[r:TAGGED]->(t:Tag) "
            "RETURN c.name AS column, t.name AS tag, r.rule AS rule",
        ) == [{"column": "email", "tag": "PII", "rule": "emails"}]
        assert _rows(
            db,
            "MATCH (c:Column)-[r:NAMES]->(t:Term) "
            "RETURN c.name AS column, t.name AS term, r.state AS state, "
            "r.decided_by AS decided_by",
        ) == [
            {
                "column": "customer_id",
                "term": "Customer",
                "state": "certified",
                "decided_by": "ada",
            }
        ]
        assert _rows(db, "MATCH (:Sql)-[:SQL]->(t:Table) RETURN t.name AS table") == [
            {"table": "orders"}
        ]
        assert _rows(
            db,
            "MATCH (c:Column) WHERE c.sample_values IS NOT NULL RETURN count(c) AS n",
        ) == [{"n": 0}]
        connection = _rows(db, "MATCH (d:Database) RETURN d.connection AS c")[0]["c"]
        assert json.loads(connection)["data_source"] == "sales_mysql"
    finally:
        db.close()

    # An empty log: each segment is its 8-byte header alone.
    wal = (checkpoint / "wal").glob("*.log")
    assert [segment.stat().st_size for segment in wal] == [8]


def test_a_new_publish_replaces_the_graph_and_open_readers_keep_theirs(
    catalog: None, tmp_path: Path
) -> None:
    from auto_ontology.dal import schema as s
    from auto_ontology.dal.session import store
    from auto_ontology.graph.publish import publish
    from auto_ontology.graph.reader import open_projection

    target = tmp_path / "relate.db"
    publish("sales-ontology", target)
    [first] = list(target.iterdir())
    before = open_projection(target)
    try:
        store().query_write(
            s.term.update().where(s.term.c.id == "customer").values(name="Client")
        )
        publish("sales-ontology", target)
        after = open_projection(target)
        try:
            query = "MATCH (t:Term) RETURN t.name AS name"
            assert _rows(before, query) == [{"name": "Customer"}]
            assert _rows(after, query) == [{"name": "Client"}]
        finally:
            after.close()
    finally:
        before.close()
    # A new name, never the old path: a HopsFS mount keeps the old files' sizes.
    [second] = list(target.iterdir())
    assert second.name > first.name
