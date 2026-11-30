# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What the SQL model import and export did without being asked, held on
relate.

Each test names one guarantee: a match on ``imported_id`` or ``id``, the
column defaults a new row got, a unique key that refuses a duplicate, a link
table that keeps the link it has, an order MySQL gave, a failure that keeps
or loses what was written before it, and the provenance of what an import
writes. They run in a job's binding on a new store of their own.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import relate

from auto_ontology.dal_graph import model_interchange as mi
from auto_ontology.dal_graph.tests import layers, support
from auto_ontology.server.model_interchange import schemas as m
from auto_ontology.server.model_interchange.embed import ImportEmbedBuffer
from auto_ontology.store import cypher, graph_schema, provenance
from auto_ontology.store.context import graph, graph_transaction
from auto_ontology.store.provenance import Source
from auto_ontology.store.writer import Writer

ORDERS = "SELECT count(id) AS n FROM orders"


@pytest.fixture
def job(tmp_path: Path) -> Iterator[Writer]:
    from auto_ontology.infra.mysql import store_configured

    if not store_configured():
        pytest.skip("MYSQL_* not set: the history and the lease are in RonDB")
    with support.graph_job(tmp_path) as writer, layers._routed_to_relate():
        yield writer


def _document(prefix: str = "doc") -> m.AutoOntologyModelDocument:
    """A database ``shop`` with ``public.orders(id, customer_id)`` and
    ``public.customers(id)``, a key and a join, a Term with an attribute and a
    semantic key, a SQL attribute and an analysis, all under foreign ids."""

    def i(name: str) -> str:
        return f"{prefix}-{name}"

    return m.AutoOntologyModelDocument(
        data_layer=m.ModelDataLayer(
            databases=[
                m.ModelDatabase(
                    id=i("shop"),
                    schemas=[
                        m.ModelSchema(
                            id=i("public"),
                            name="public",
                            database_name="shop",
                            tables=[
                                m.ModelTable(
                                    id=i("orders"),
                                    name="orders",
                                    pk=["id"],
                                    type="base table",
                                    columns=[
                                        m.ModelColumn(
                                            id=i("orders.id"),
                                            name="id",
                                            type="integer",
                                            is_nullable=False,
                                        ),
                                        m.ModelColumn(
                                            id=i("orders.customer_id"),
                                            name="customer_id",
                                            type="integer",
                                            sample_values=[1, 2],
                                        ),
                                    ],
                                ),
                                m.ModelTable(
                                    id=i("customers"),
                                    name="customers",
                                    columns=[
                                        m.ModelColumn(id=i("customers.id"), name="id")
                                    ],
                                ),
                            ],
                        )
                    ],
                )
            ],
            foreign_keys=[
                m.ModelForeignKey(
                    source_column_id=i("orders.customer_id"),
                    target_column_id=i("customers.id"),
                )
            ],
            joins=[
                m.ModelJoin(
                    source_table_id=i("orders"),
                    target_table_id=i("customers"),
                    join_columns=[{"source": "customer_id", "target": "id"}],
                )
            ],
        ),
        semantic_layer=m.ModelSemanticLayer(
            terms=[
                m.ModelTerm(
                    id=i("Order"),
                    name=f"{prefix} Order",
                    represents=[i("orders"), "elsewhere"],
                    columns_attributes=[
                        m.ModelColumnAttribute(
                            id=i("order id"),
                            name=f"{prefix} order id",
                            column_id=i("orders.id"),
                        )
                    ],
                )
            ],
            semantic_fks=[
                m.ModelSemanticFk(
                    column_attribute_id=i("order id"),
                    column_id=i("orders.customer_id"),
                    use_in_join_paths=False,
                )
            ],
            sql_attributes=m.ModelSqlAttributesBySource(
                manual=[
                    m.ModelSqlAttribute(
                        id=i("orders count"),
                        name=f"{prefix} orders count",
                        sql=ORDERS,
                        term_id=i("Order"),
                    )
                ]
            ),
            custom_analyses=[
                m.ModelCustomAnalysis(
                    id=i("analysis"),
                    name=f"{prefix} analysis",
                    sql="SELECT customer_id, count(id) AS n FROM orders GROUP BY customer_id",
                    sql_column_is=[i("orders.customer_id")],
                )
            ],
        ),
    )


def _props(label: str, **match: Any) -> dict[str, Any]:
    where = " AND ".join(f"n.{name} = ${name}" for name in match)
    rows = graph().read(
        f"MATCH (n:{label}) WHERE {where} RETURN properties(n) AS p", match
    )
    assert len(rows) == 1, (label, match, rows)
    return rows[0]["p"]


def _has(props: dict[str, Any], expected: dict[str, Any]) -> None:
    assert {name: props.get(name) for name in expected} == expected


def _count(statement: str, **parameters: Any) -> int:
    return graph().read(statement, parameters)[0]["n"]


def _export(database: str = "shop") -> m.AutoOntologyModelDocument:
    database_id = _props("Database", name=database)["id"]
    return mi.assemble_export_document(
        mi.fetch_export_rows([database_id]),
        dialect_by_db_name={},
        sql_column_resolver=mi.make_cached_sql_column_resolver(),
    )


# ---------------------------------------------------------------------------
# Matching
# ---------------------------------------------------------------------------


def test_a_second_import_of_the_same_document_creates_nothing(job: Writer) -> None:
    first = mi.apply_import_model(_document(), replace=False)
    counts = support.graph_counts()

    second = mi.apply_import_model(_document(), replace=False)

    assert first["created"] == {
        "databases": 1,
        "schemas": 1,
        "tables": 2,
        "columns": 3,
        "terms": 1,
        "column_attributes": 1,
        "sql_attributes": 1,
        "custom_analyses": 1,
    }
    assert sum(second["created"].values()) == 0
    assert second["skipped"]["columns"] == 3
    assert support.graph_counts() == counts


def test_an_import_of_the_export_adopts_the_catalog_and_names_it_for_next_time(
    job: Writer,
) -> None:
    """The export names nodes by their live ids: they are found by ``id``,
    and a node with no ``imported_id`` takes its own, so the next import
    matches it the fast way. A node that has one keeps it."""
    mi.apply_import_model(_document(), replace=False)
    cypher.write("MATCH (t:Table {name: 'customers'}) REMOVE t.imported_id")

    summary = mi.apply_import_model(_export(), replace=False)

    assert sum(summary["created"].values()) == 0
    customers = _props("Table", name="customers")
    assert customers["imported_id"] == customers["id"]
    assert _props("Table", name="orders")["imported_id"] == "doc-orders"


def test_a_claim_by_imported_id_wins_over_a_node_whose_id_is_the_yaml_id(
    job: Writer,
) -> None:
    claimed = cypher.merge_node(
        graph_schema.node("Database"), {"name": "claimed", "imported_id": "x"}
    )
    cypher.write(
        "CREATE (d:Database {id: 'x', name: 'squatter'}) SET d += $prov",
    )

    assert mi._find_entities("Database", ["x"]) == {"x": claimed}


# ---------------------------------------------------------------------------
# What a new node gets
# ---------------------------------------------------------------------------


def test_imported_nodes_get_the_defaults_their_columns_had(job: Writer) -> None:
    mi.apply_import_model(_document(), replace=False)

    _has(
        _props("SqlAttribute", name="doc orders count"),
        {
            "certified": False,
            "pii_processed": False,
            "imported_id": "doc-orders count",
            "expression": ORDERS,
            "source": "manual",
        },
    )
    assert "created" in _props("SqlAttribute", name="doc orders count")
    _has(
        _props("CustomAnalysis", name="doc analysis"),
        {
            "origin": "person",
            "state": "certified",
        },
    )
    _has(
        _props("Term", name="doc Order"),
        {
            "name_certified": False,
            "description_certified": False,
            "generation_status": "generated",
            "source": "semantic",
        },
    )
    _has(
        _props("ColumnAttribute", name="doc order id"),
        {
            "certified": False,
            "pii_processed": False,
            "table_id": _props("Table", name="orders")["id"],
        },
    )
    _has(
        _props("Column", name="customer_id"),
        {
            "pii_processed": False,
            "description_certified": False,
            "ordinal_position": 2,
            "sample_values": "[1, 2]",
        },
    )
    _has(
        _props("Table", name="orders"),
        {
            "is_junction_table": False,
            "name_lower": "orders",
            "pk": ["id"],
        },
    )
    assert "created" in _props("Database", name="shop")


def test_an_imported_attribute_and_analysis_read_their_tables(job: Writer) -> None:
    """Through ``add_query``, as an ingested statement does, and the
    attribute is its Term's through ``link_to_term``."""
    mi.apply_import_model(_document(), replace=False)

    for label, name in (
        ("SqlAttribute", "doc orders count"),
        ("CustomAnalysis", "doc analysis"),
    ):
        assert (
            _count(
                f"MATCH (o:{label} {{name: $name}})-[:HAS_SQL]->(:Sql)-[:SQL]->"
                "(:Table {name: 'orders'}) RETURN count(*) AS n",
                name=name,
            )
            == 1
        ), label
    assert (
        _count(
            "MATCH (:SqlAttribute {name: 'doc orders count'})-[:PROPERTY_OF]->"
            "(:Term {name: 'doc Order'}) RETURN count(*) AS n"
        )
        == 1
    )


# ---------------------------------------------------------------------------
# Provenance
# ---------------------------------------------------------------------------


def test_an_import_is_stamped_as_an_import_with_the_callers_file(job: Writer) -> None:
    with provenance.source(Source.IMPORT, "models/shop.yaml"):
        mi.apply_import_model(_document(), replace=False)

    stamps = graph().read(
        "MATCH (n) WHERE NOT n:Ontology RETURN DISTINCT n.src AS src, n.src_ref AS ref"
    ) + graph().read("MATCH ()-[r]->() RETURN DISTINCT r.src AS src, r.src_ref AS ref")
    assert {(row["src"], row["ref"]) for row in stamps} == {
        ("import", "models/shop.yaml")
    }


def test_an_import_in_a_persons_request_is_still_an_import(job: Writer) -> None:
    with provenance.source(Source.PERSON):
        mi.apply_import_model(_document(), replace=False)

    assert {
        row["src"]
        for row in graph().read("MATCH (n) WHERE NOT n:Ontology RETURN n.src AS src")
    } == {"import"}


def test_a_link_the_import_finds_keeps_its_stamp_and_a_changed_one_is_restamped(
    job: Writer,
) -> None:
    mi.apply_import_model(_document(), replace=False)

    def stamps() -> dict[str, Any]:
        return {
            row["type"]: (row["gen"], row["at"], row["use"])
            for row in graph().read(
                "MATCH (:Column)-[r]->(:ColumnAttribute)\n"
                "RETURN type(r) AS type, r.gen AS gen, r.at AS at,\n"
                "  r.use_in_join_paths AS use"
            )
        }

    before = stamps()
    job.operation_id = "second"
    document = _document()
    document.semantic_layer.semantic_fks[0].use_in_join_paths = True
    mi.apply_import_model(document, replace=False)
    after = stamps()

    assert after["HAS_ATTRIBUTE"] == before["HAS_ATTRIBUTE"]
    assert after["SEMANTIC_FK"][0] == before["SEMANTIC_FK"][0], "gen is kept"
    assert after["SEMANTIC_FK"][1] > before["SEMANTIC_FK"][1]
    assert (before["SEMANTIC_FK"][2], after["SEMANTIC_FK"][2]) == (False, True)


# ---------------------------------------------------------------------------
# Keys and links
# ---------------------------------------------------------------------------


def test_a_term_whose_name_is_taken_is_refused(job: Writer) -> None:
    mi.apply_import_model(_document(), replace=False)
    document = _document("other")
    document.data_layer.databases[0].schemas[0].database_name = "other shop"
    document.semantic_layer.terms[0].name = "doc Order"
    document.semantic_layer.terms[0].columns_attributes = []
    document.semantic_layer.semantic_fks = []

    with pytest.raises(relate.IntegrityError, match="term_key"):
        mi.apply_import_model(document, replace=False)

    assert (
        _count("MATCH (d:Database {name: 'other shop'}) RETURN count(d) AS n") == 1
    ), "outside a transaction the catalog written before the Term stays"


def test_inside_a_transaction_a_failed_import_leaves_nothing(job: Writer) -> None:
    before = support.graph_counts()
    document = _document()
    document.semantic_layer.sql_attributes.manual.append(
        m.ModelSqlAttribute(
            id="broken",
            name="broken",
            sql="SELECT nope FROM orders",
            term_id="doc-Order",
        )
    )

    with pytest.raises(mi.ModelImportValidationError), graph_transaction():
        mi.apply_import_model(document, replace=False)

    assert support.graph_counts() == before


def test_a_statement_that_does_not_parse_leaves_its_attribute_unwritten(
    job: Writer,
) -> None:
    document = _document()
    document.semantic_layer.sql_attributes.manual.append(
        m.ModelSqlAttribute(
            id="broken",
            name="broken",
            sql="SELECT nope FROM orders",
            term_id="doc-Order",
        )
    )

    with pytest.raises(mi.ModelImportValidationError, match="'broken'"):
        mi.apply_import_model(document, replace=False)

    assert (
        _count("MATCH (q:SqlAttribute {name: 'doc orders count'}) RETURN count(q) AS n")
        == 1
    )
    assert _count("MATCH (q:SqlAttribute {name: 'broken'}) RETURN count(q) AS n") == 0


def test_a_document_naming_an_id_it_does_not_carry_writes_nothing(job: Writer) -> None:
    document = _document()
    document.data_layer.foreign_keys[0].target_column_id = "no-such-column"

    with pytest.raises(mi.ModelImportValidationError, match="foreign-key"):
        mi.apply_import_model(document, replace=False)

    assert support.graph_counts() == (0, 0)


def test_an_attribute_keeps_the_term_it_has(job: Writer) -> None:
    """``column_attribute__term``'s UNIQUE(attribute_id) left the row there."""
    mi.apply_import_model(_document(), replace=False)
    other = cypher.merge_node(
        graph_schema.node("Term"), {"name": "Other", "source": "semantic"}
    )
    cypher.write(
        "MATCH (a:ColumnAttribute)-[r:PROPERTY_OF]->() DELETE r WITH DISTINCT a\n"
        "MATCH (m:Term {id: $other}) CREATE (a)-[r:PROPERTY_OF]->(m) SET r += $prov",
        other=other,
    )

    mi.apply_import_model(_document(), replace=False)

    assert [
        row["term"]
        for row in graph().read(
            "MATCH (:ColumnAttribute)-[:PROPERTY_OF]->(m:Term) RETURN m.name AS term"
        )
    ] == ["Other"]


def test_represents_follows_the_document_for_its_tables_only(job: Writer) -> None:
    mi.apply_import_model(_document(), replace=False)
    outside = cypher.merge_node(graph_schema.node("Database"), {"name": "outside"})
    schema = cypher.merge_node(
        graph_schema.node("Schema"), {"database_id": outside, "name": "public"}
    )
    elsewhere = cypher.merge_node(
        graph_schema.node("Table"), {"schema_id": schema, "name": "elsewhere"}
    )
    cypher.write(
        "MATCH (t:Table {id: $t}) MATCH (m:Term {name: 'doc Order'})\n"
        "CREATE (t)-[r:REPRESENTS]->(m) SET r += $prov",
        t=elsewhere,
    )
    document = _document()
    document.semantic_layer.terms[0].represents = ["doc-customers"]

    mi.apply_import_model(document, replace=False)

    assert sorted(
        row["name"]
        for row in graph().read(
            "MATCH (t:Table)-[:REPRESENTS]->(:Term {name: 'doc Order'}) "
            "RETURN t.name AS name"
        )
    ) == ["customers", "elsewhere"]


# ---------------------------------------------------------------------------
# replace
# ---------------------------------------------------------------------------


def test_replace_drops_what_the_payload_omits_and_keeps_a_shared_term(
    job: Writer,
) -> None:
    mi.apply_import_model(_document(), replace=False)
    shared = cypher.merge_node(
        graph_schema.node("Term"), {"name": "Shared", "source": "semantic"}
    )
    stale = cypher.merge_node(
        graph_schema.node("Term"), {"name": "Stale", "source": "semantic"}
    )
    outside = cypher.merge_node(graph_schema.node("Database"), {"name": "outside"})
    schema = cypher.merge_node(
        graph_schema.node("Schema"), {"database_id": outside, "name": "public"}
    )
    cypher.merge_node(
        graph_schema.node("Table"), {"schema_id": schema, "name": "elsewhere"}
    )
    for table, term in (
        ("orders", shared),
        ("orders", stale),
        ("elsewhere", shared),
    ):
        cypher.write(
            "MATCH (t:Table {name: $table}) MATCH (m:Term {id: $term})\n"
            "CREATE (t)-[r:REPRESENTS]->(m) SET r += $prov",
            table=table,
            term=term,
        )
    document = _document()
    document.semantic_layer.custom_analyses = []

    mi.apply_import_model(document, replace=True)

    assert _count("MATCH (m:Term {id: $id}) RETURN count(m) AS n", id=stale) == 0
    assert _count("MATCH (m:Term {id: $id}) RETURN count(m) AS n", id=shared) == 1
    assert _count("MATCH (a:CustomAnalysis) RETURN count(a) AS n") == 0
    assert _count("MATCH (q:Sql) RETURN count(q) AS n") == 2, (
        "the analysis goes, its statement stays"
    )
    assert _count("MATCH (t:Table) RETURN count(t) AS n") == 3, "the catalog stays"


def test_replace_of_a_fresh_export_recreates_what_an_earlier_import_created(
    job: Writer,
) -> None:
    """Inherited from the SQL import, not chosen: an export names a node by
    its live id, and ``replace`` keeps a node whose ``imported_id``, or else
    ``id``, the payload names. A node an earlier import created has an
    ``imported_id`` the export does not carry, so it is deleted and created
    again under a new id."""
    mi.apply_import_model(_document(), replace=False)
    before = _props("Term", name="doc Order")["id"]

    summary = mi.apply_import_model(_export(), replace=True)

    after = _props("Term", name="doc Order")
    assert after["id"] != before
    assert after["imported_id"] == before
    assert summary["created"]["terms"] == 1
    assert summary["created"]["column_attributes"] == 1
    assert summary["created"]["sql_attributes"] == 1


# ---------------------------------------------------------------------------
# The export
# ---------------------------------------------------------------------------


def test_a_column_without_a_position_exports_first_as_mysql_sorted_it(
    job: Writer,
) -> None:
    mi.apply_import_model(_document(), replace=False)
    cypher.write("MATCH (c:Column {name: 'customer_id'}) REMOVE c.ordinal_position")

    rows = [
        row["column_name"]
        for row in mi.fetch_export_rows([])["catalog"]
        if row["table_name"] == "orders"
    ]

    assert rows == ["customer_id", "id"]


def test_an_undetermined_nullability_exports_as_nullable(job: Writer) -> None:
    mi.apply_import_model(_document(), replace=False)
    cypher.write("MATCH (c:Column {name: 'customer_id'}) REMOVE c.is_nullable")

    columns = {
        column.name: column.is_nullable
        for table in _export().data_layer.databases[0].schemas[0].tables
        if table.name == "orders"
        for column in table.columns
    }

    assert columns == {"id": False, "customer_id": True}


def test_an_export_round_trips_through_an_import(job: Writer) -> None:
    from auto_ontology.dal_graph.tests.interchange_scenario import reid

    mi.apply_import_model(_document(), replace=False)
    exported = _export()
    summary = mi.apply_import_model(reid(_export(), "copy", "copy"), replace=False)

    assert summary["created"]["columns"] == 3
    copied = _export("copy")
    assert [t.name for t in copied.data_layer.databases[0].schemas[0].tables] == [
        t.name for t in exported.data_layer.databases[0].schemas[0].tables
    ]
    assert [(fk.use_in_join_paths,) for fk in copied.semantic_layer.semantic_fks] == [
        (False,)
    ]


def test_an_import_buffers_embeddings_only_for_what_it_created(job: Writer) -> None:
    buffer = ImportEmbedBuffer()
    mi.apply_import_model(_document(), replace=False, embed_buffer=buffer)
    again = ImportEmbedBuffer()
    mi.apply_import_model(_document(), replace=False, embed_buffer=again)

    assert len(buffer.data_rows) == 5, "two tables and three columns"
    assert len(buffer.semantic_rows) >= 4
    assert (again.data_rows, again.semantic_rows) == ([], [])


# ---------------------------------------------------------------------------
# Lookups
# ---------------------------------------------------------------------------


def test_an_import_and_a_scoped_export_seek_and_scan_no_label(job: Writer) -> None:
    mi.apply_import_model(_document(), replace=False)
    support.index_foreign_lookups()
    shop = _props("Database", name="shop")["id"]

    found = {
        "import": support.scans(
            job, lambda: mi.apply_import_model(_document(), replace=True)
        ),
        "fetch_export_rows": support.scans(job, lambda: mi.fetch_export_rows([shop])),
        "validate_database_ids": support.scans(
            job, lambda: mi.validate_database_ids([shop])
        ),
    }
    assert {name: scans for name, scans in found.items() if scans} == {}
