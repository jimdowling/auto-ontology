# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What SQL gave the catalog group without being asked, held on relate.

Each test names one guarantee: a column default, a unique key and its
collation, a total order, a timestamp rule, a transaction rule, a cascade.
They run in a job's binding on a new store of their own.
"""

from __future__ import annotations

from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path

import pytest
import relate

from auto_ontology.dal_graph import datasources as ds
from auto_ontology.dal_graph.catalog.store import db as catalog_db
from auto_ontology.dal_graph.catalog.store import queries, schemas
from auto_ontology.dal_graph.tests import support
from auto_ontology.store import cypher, graph_schema, provenance
from auto_ontology.store.context import graph, graph_transaction
from auto_ontology.store.errors import UnknownCheckpointError
from auto_ontology.store.writer import Writer


@pytest.fixture
def job(tmp_path: Path) -> Iterator[Writer]:
    from auto_ontology.infra.mysql import store_configured

    if not store_configured():
        pytest.skip("MYSQL_* not set: the history and the lease are in RonDB")
    with support.graph_job(tmp_path) as writer:
        yield writer


def _node(label: str, **values: object) -> str:
    return cypher.merge_node(graph_schema.node(label), values)


def _shop() -> dict[str, str]:
    """A database ``shop`` with schemas ``public`` and ``archive``, each with
    ``orders(id, customer_id, note)`` and ``customers(id, name)``, and a
    foreign key from each ``orders.customer_id`` to its ``customers.id``."""
    ids = {"shop": _node("Database", name="shop")}
    for schema in ("public", "archive"):
        schema_id = _node("Schema", database_id=ids["shop"], name=schema)
        ids[schema] = schema_id
        for table, columns in (
            ("orders", ("id", "customer_id", "note")),
            ("customers", ("id", "name")),
        ):
            table_id = _node("Table", schema_id=schema_id, name=table)
            ids[f"{schema}.{table}"] = table_id
            for position, column in enumerate(columns, start=1):
                ids[f"{schema}.{table}.{column}"] = _node(
                    "Column", table_id=table_id, name=column, ordinal_position=position
                )
        cypher.write(
            "MATCH (a:Column {id: $a}) MATCH (b:Column {id: $b})\n"
            "CREATE (a)-[r:FOREIGN_KEY {last_seen: $at}]->(b) SET r += $prov",
            a=ids[f"{schema}.orders.customer_id"],
            b=ids[f"{schema}.customers.id"],
            at=datetime(2026, 1, 1, tzinfo=UTC),
        )
    return ids


def _props(label: str, node_id: str) -> dict:
    return graph().read(
        f"MATCH (n:{label} {{id: $id}}) RETURN properties(n) AS p", {"id": node_id}
    )[0]["p"]


# ---------------------------------------------------------------------------
# NULL, absent and default values
# ---------------------------------------------------------------------------


def test_a_new_node_gets_the_defaults_its_sql_columns_had(job: Writer) -> None:
    ids = _shop()
    table = ds.fetch_node_properties_by_id(ids["public.orders"], "Table")
    assert table["description_certified"] is False
    assert table["is_junction_table"] is False
    assert table["pk"] is None and table["description"] is None
    column = ds.fetch_node_properties_by_id(ids["public.orders.note"], "Column")
    assert column["pii_processed"] is False
    assert column["is_unique"] is None
    database = ds.fetch_node_properties_by_id(ids["shop"], "Database")
    assert isinstance(database["created"], datetime)
    assert database["pulled"] is None

    sql_id = _node("Sql", sql_full_query="SELECT 1")
    sql = _props("Sql", sql_id)
    assert (sql["total_counter"], sql["query_count"], sql["join_count"]) == (0, 0, 0)
    assert sql["sql_hash"] == graph_schema.md5_hex("SELECT 1")


def test_none_removes_a_property_and_an_absent_one_reads_as_none(job: Writer) -> None:
    ids = _shop()
    note = ids["public.orders.note"]
    ds.patch_catalog_node(note, {"description": "Free text."})
    patched = ds.patch_catalog_node(note, {"description": None})
    assert patched["props"]["description"] is None
    assert "description" not in _props("Column", note)
    # A key in the row for every property, as the SQL row had a column.
    assert set(patched["props"]) == set(graph_schema.node("Column").names)


def test_an_empty_sample_list_clears_the_samples(job: Writer) -> None:
    ids = _shop()
    note = ids["public.orders.note"]
    ds.patch_catalog_node(note, {"sample_values": ["a", "b"]})
    assert _props("Column", note)["sample_values"] == '["a", "b"]'
    ds.patch_catalog_node(note, {"sample_values": []})
    assert "sample_values" not in _props("Column", note)


# ---------------------------------------------------------------------------
# Uniqueness on the natural key
# ---------------------------------------------------------------------------


def test_a_natural_key_is_exact_as_the_binary_collation_made_it(job: Writer) -> None:
    """utf8mb4_bin made ``orders`` and ``Orders`` two tables; so do the node
    keys. A merge on an existing key finds the node instead of adding one."""
    ids = _shop()
    upper = _node("Table", schema_id=ids["public"], name="Orders")
    assert upper != ids["public.orders"]
    assert (
        _node("Table", schema_id=ids["public"], name="orders") == ids["public.orders"]
    )
    # The case-insensitive lookups see both, so the bare name is ambiguous.
    assert ds.find_table_id_by_name("ORDERS") is None
    assert ds.fetch_table_by_name("Orders")["id"] == upper


def test_a_name_several_tables_share_resolves_to_the_lowest_id_in_a_database(
    job: Writer,
) -> None:
    """SQL took whichever row came first; the port takes the same one every
    time. Without a database the shared name stays unresolved."""
    ids = _shop()
    assert ds.find_table_id_by_name("ORDERS", "shop") == min(
        ids["public.orders"], ids["archive.orders"]
    )
    assert ds.find_table_id_by_name("ORDERS") is None
    assert ds.find_column_id_by_table_and_name("orders", "NOTE", "shop") == min(
        ids["public.orders.note"], ids["archive.orders.note"]
    )
    assert ds.find_column_id_by_table_and_name("orders", "NOTE") is None
    assert ds.find_table_key_columns("nope", "shop") == {"pk": [], "unique": []}


def test_the_node_key_refuses_a_duplicate_and_a_missing_part(job: Writer) -> None:
    ids = _shop()
    with pytest.raises(relate.IntegrityError):
        graph().write(
            "CREATE (:Table {id: 'x', schema_id: $s, name: 'orders'})",
            {"s": ids["public"]},
        )
    with pytest.raises(relate.IntegrityError):
        graph().write("CREATE (:Table {id: 'y', name: 'loose'})")
    with pytest.raises(relate.IntegrityError):
        graph().write(
            "CREATE (:Table {id: $id, schema_id: 's', name: 'n'})",
            {"id": ids["public.orders"]},
        )


def test_a_statement_is_one_node_per_text_whatever_id_it_arrives_with(
    job: Writer,
) -> None:
    from auto_ontology.dal_graph.catalog.store.rows import upsert_row

    first = upsert_row(
        "Sql", {"id": "parse-1"}, {"id": "parse-1", "sql_full_query": "SELECT 2"}
    )
    second = upsert_row(
        "Sql", {"id": "parse-2"}, {"id": "parse-2", "sql_full_query": "SELECT 2"}
    )
    assert first == second == "parse-1"
    assert queries.get_sql_by_full_query("SELECT 2") == "parse-1"
    assert queries.get_sql_by_full_query("SELECT 2 ") is None


def test_a_node_matched_by_its_key_takes_the_new_values_and_keeps_its_id(
    job: Writer,
) -> None:
    """What ``ON DUPLICATE KEY UPDATE`` did for a parser id the store does
    not know while the name is already there."""
    from auto_ontology.dal_graph.catalog.store.rows import upsert_row

    ids = _shop()
    found = upsert_row(
        "Table",
        {"id": "fresh"},
        {"id": "fresh", "name": "orders", "table_type": "view"},
        parent_id=ids["public"],
    )
    assert found == ids["public.orders"]
    assert _props("Table", found)["table_type"] == "view"
    assert ds.count_columns_for_table(found) == 3


def test_a_merge_under_a_missing_parent_raises(job: Writer) -> None:
    with pytest.raises(cypher.MissingNodeError):
        _node("Schema", database_id="nowhere", name="public")


# ---------------------------------------------------------------------------
# A total order for every paged list
# ---------------------------------------------------------------------------


def test_a_column_page_is_a_slice_of_one_total_order_ties_included(job: Writer) -> None:
    ids = _shop()
    table = ids["public.orders"]
    for name, position in (("b", 2), ("a", 2), ("x", None), ("y", None)):
        _node("Column", table_id=table, name=name, ordinal_position=position)
    whole = ds.fetch_columns_for_table(table)["columns"]
    keys = [
        (c["ordinal_position"] is None, c["ordinal_position"] or 0, c["id"])
        for c in whole
    ]
    assert keys == sorted(keys)
    for size in (1, 2, 3):
        pages = [
            column["id"]
            for skip in range(0, len(whole), size)
            for column in ds.fetch_columns_for_table(table, skip=skip, limit=size)[
                "columns"
            ]
        ]
        assert pages == [column["id"] for column in whole]
    past = ds.fetch_columns_for_table(table, skip=50)
    assert past is not None and past["columns"] == []


def test_the_busiest_tables_tie_on_name_and_count_and_break_on_id(job: Writer) -> None:
    ids = _shop()
    rows = ds.fetch_sorted_tables()
    keys = [(-r["query_count"], r["name"], r["id"]) for r in rows]
    assert keys == sorted(keys)
    assert {r["id"] for r in rows if r["name"] == "orders"} == {
        ids["public.orders"],
        ids["archive.orders"],
    }


def test_tables_without_a_term_tie_on_name_and_break_on_id(job: Writer) -> None:
    _shop()
    rows = ds.fetch_all_tables_without_term("shop")
    assert [(r["name"], r["id"]) for r in rows] == sorted(
        (r["name"], r["id"]) for r in rows
    )
    assert len(rows) == 4


# ---------------------------------------------------------------------------
# Update timestamps
# ---------------------------------------------------------------------------


def test_a_seen_foreign_key_is_restamped_and_an_unseen_one_goes(job: Writer) -> None:
    import pandas as pd

    _shop()
    seen = datetime(2026, 2, 1, tzinfo=UTC)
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
    with graph_transaction():
        schemas.add_fks(fks, seen, "shop")
        schemas.delete_old_fks(seen, "shop")
    stamps = graph().read(
        "MATCH (:Column)-[r:FOREIGN_KEY]->(:Column) RETURN r.last_seen AS at"
    )
    assert [row["at"] for row in stamps] == [seen]


def test_an_imported_foreign_key_without_a_stamp_survives_the_sweep(
    job: Writer,
) -> None:
    ids = _shop()
    with provenance.source(provenance.Source.IMPORT, "model.yaml"):
        cypher.write(
            "MATCH (a:Column {id: $a}) MATCH (b:Column {id: $b})\n"
            "CREATE (a)-[r:FOREIGN_KEY]->(b) SET r += $prov",
            a=ids["public.orders.note"],
            b=ids["public.customers.name"],
        )
    schemas.delete_old_fks(datetime(2026, 3, 1, tzinfo=UTC), "shop")
    left = graph().read("MATCH ()-[r:FOREIGN_KEY]->() RETURN r.last_seen AS at")
    assert [row["at"] for row in left] == [None]


def test_a_statement_seen_again_adds_its_count_and_takes_the_new_time(
    job: Writer,
) -> None:
    from auto_ontology.catalog.model.node import CatalogNode

    sql_id = _node("Sql", sql_full_query="SELECT 3", total_counter=2)
    later = datetime(2026, 4, 1, tzinfo=UTC)
    node = CatalogNode(
        name="q", label="Sql", props={"total_counter": 5, "last_query_timestamp": later}
    )
    queries.update_counters_and_timestamps_for_query_and_affected_data(sql_id, node)
    stored = _props("Sql", sql_id)
    assert (stored["total_counter"], stored["last_query_timestamp"]) == (7, later)


# ---------------------------------------------------------------------------
# Transactions
# ---------------------------------------------------------------------------


class _Abort(RuntimeError):
    pass


def test_nested_blocks_are_one_transaction_and_roll_back_together(job: Writer) -> None:
    ids = _shop()
    before = support.graph_counts()
    with pytest.raises(_Abort):
        with graph_transaction():
            # delete_table opens a block of its own, which joins this one.
            catalog_db.delete_table(ids["public.orders"])
            assert ds.fetch_table_by_id(ids["public.orders"]) is None
            ds.mark_table_as_junction(ids["public.customers"])
            raise _Abort
    assert support.graph_counts() == before
    assert ds.fetch_table_by_id(ids["public.orders"]) is not None
    assert _props("Table", ids["public.customers"])["is_junction_table"] is False


def test_a_failed_statement_leaves_its_transaction_good_only_for_rollback(
    job: Writer,
) -> None:
    """Why a duplicate is checked for before the write: catching relate's
    error and going on, as SQL's catch-and-continue did, cannot work."""
    ids = _shop()
    with pytest.raises(relate.OperationalError, match="rollback required"):
        with graph_transaction():
            ds.mark_table_as_junction(ids["public.orders"])
            with pytest.raises(relate.IntegrityError):
                graph().write("CREATE (:Database {id: 'dup', name: 'shop'})")
            ds.mark_table_as_junction(ids["public.customers"])
    assert _props("Table", ids["public.orders"])["is_junction_table"] is False
    # The writer goes on with the next unit.
    ds.mark_table_as_junction(ids["public.orders"])
    assert _props("Table", ids["public.orders"])["is_junction_table"] is True


# ---------------------------------------------------------------------------
# A re-ingest keeps what people wrote
# ---------------------------------------------------------------------------


def test_a_reingest_keeps_a_curated_description_and_fills_an_empty_one(
    job: Writer,
) -> None:
    ids = _shop()
    ds.patch_catalog_node(ids["public.orders"], {"description": "Curated."})
    catalog_db.update_properties_in_graph_batch(
        [
            {
                "id": ids["public.orders"],
                "label": "Table",
                "props": {"description": "From the source.", "table_type": "view"},
            },
            {
                "id": ids["public.customers"],
                "label": "Table",
                "props": {"description": "From the source."},
            },
        ]
    )
    orders = _props("Table", ids["public.orders"])
    assert (orders["description"], orders["table_type"]) == ("Curated.", "view")
    assert _props("Table", ids["public.customers"])["description"] == "From the source."
    ds.apply_metadata_batch(
        "shop",
        [{"table_name": "orders", "description": None}],
        [
            {
                "table_name": "orders",
                "column_name": "note",
                "description": None,
                "sample_values": None,
            }
        ],
    )
    assert _props("Table", ids["public.orders"])["description"] == "Curated."


def test_a_generated_description_never_replaces_a_written_one(job: Writer) -> None:
    ids = _shop()
    table = ids["public.orders"]
    ds.patch_catalog_node(ids["public.orders.id"], {"description": "  ID "})
    ds.patch_catalog_node(ids["public.orders.note"], {"description": "Written."})
    ds.patch_catalog_node(
        ids["public.orders.customer_id"], {"description_certified": True}
    )
    written = ds.store_column_descriptions(
        table, {"id": "Generated.", "note": "Generated.", "customer_id": "Generated."}
    )
    assert written == [ids["public.orders.id"]]
    assert _props("Column", ids["public.orders.note"])["description"] == "Written."


# ---------------------------------------------------------------------------
# Cascades
# ---------------------------------------------------------------------------


def _hang_everything_on(ids: dict[str, str]) -> None:
    """A relationship of every kind the catalog has into ``public``, and nodes
    of other groups that must survive its delete."""
    graph().write(
        "MATCH (o:Column {id: $order}) MATCH (c:Column {id: $customer})\n"
        "MATCH (t:Table {id: $table}) MATCH (k:Table {id: $other})\n"
        "MATCH (s:Schema {id: $schema})\n"
        "CREATE (q:Sql {id: 'q', sql_full_query: 'SELECT', sql_hash: 'h'})\n"
        "CREATE (q)-[:SQL]->(t), (q)-[:SQL]->(o)\n"
        "CREATE (o)-[:JOIN {refs: ['q|x']}]->(c), (o)-[:UNION {refs: []}]->(c)\n"
        "CREATE (t)-[:JOIN {join_columns: '[]'}]->(k)\n"
        "CREATE (m:Term {id: 'm', name: 'Order', source: 'semantic'})\n"
        "CREATE (t)-[:REPRESENTS]->(m)\n"
        "CREATE (a:ColumnAttribute {id: 'a', name: 'order id', source: 'semantic',\n"
        "  source_column: 'customer_id', term_name: 'Order', table_id: ''})\n"
        "CREATE (o)-[:HAS_ATTRIBUTE]->(a), (a)-[:PROPERTY_OF]->(m)\n"
        "CREATE (g:Tag {id: 'g', name: 'finance', name_key: 'finance'})\n"
        "CREATE (t)-[:TAGGED]->(g), (o)-[:TAGGED]->(g)\n"
        "CREATE (z:Zone {id: 'z', name: 'z', enabled: true}), (z)-[:ZONE_OF]->(s), (z)-[:ZONE_OF]->(t)",
        {
            "order": ids["public.orders.customer_id"],
            "customer": ids["archive.customers.id"],
            "table": ids["public.orders"],
            "other": ids["archive.customers"],
            "schema": ids["public"],
        },
    )


def test_deleting_a_schema_leaves_no_orphan_node_or_relationship(job: Writer) -> None:
    ids = _shop()
    _hang_everything_on(ids)
    catalog_db.delete_schema(ids["public"])

    # Left: the database, the archive schema with its 2 tables and 5 columns,
    # and the Sql, Term, ColumnAttribute, Tag and Zone.
    assert support.graph_counts() == (1 + 1 + 2 + 5 + 5, 1 + 2 + 5 + 1 + 1)
    kinds = graph().read(
        "MATCH (a)-[r]->(b) RETURN type(r) AS type, labels(a)[0] AS a, labels(b)[0] AS b"
    )
    assert sorted((r["a"], r["type"], r["b"]) for r in kinds) == sorted(
        [
            ("Database", "CONTAINS", "Schema"),
            *[("Schema", "CONTAINS", "Table")] * 2,
            *[("Table", "CONTAINS", "Column")] * 5,
            ("Column", "FOREIGN_KEY", "Column"),
            ("ColumnAttribute", "PROPERTY_OF", "Term"),
        ]
    )
    assert (
        graph().read(
            "MATCH (c:Column) WHERE NOT EXISTS { (:Table)-[:CONTAINS]->(c) } RETURN c.id AS id"
        )
        == []
    )


def test_deleting_columns_takes_their_relationships_and_keeps_their_attribute(
    job: Writer,
) -> None:
    ids = _shop()
    _hang_everything_on(ids)
    catalog_db.delete_columns_batch([ids["public.orders.customer_id"]])
    assert graph().read(
        "MATCH (a:ColumnAttribute {id: 'a'}) RETURN COUNT { (a)--() } AS degree"
    ) == [{"degree": 1}]
    assert ds.count_columns_for_table(ids["public.orders"]) == 2


def test_deleting_a_database_takes_everything_under_it(job: Writer) -> None:
    ids = _shop()
    _hang_everything_on(ids)
    assert cypher.delete_nodes("Database", [ids["shop"]]) == 1
    left = graph().read("MATCH (n) WHERE NOT n:Ontology RETURN labels(n)[0] AS label")
    assert sorted(row["label"] for row in left) == [
        "ColumnAttribute",
        "Sql",
        "Tag",
        "Term",
        "Zone",
    ]
    assert support.graph_counts()[1] == 1


def test_a_delete_in_small_batches_is_the_same_delete(
    job: Writer, monkeypatch: pytest.MonkeyPatch
) -> None:
    ids = _shop()
    monkeypatch.setattr(cypher, "BATCH", 1)
    catalog_db.delete_schema(ids["public"])
    assert support.graph_counts() == (1 + 1 + 2 + 5, 1 + 2 + 5 + 1)


# ---------------------------------------------------------------------------
# What relate does not forgive
# ---------------------------------------------------------------------------


def test_a_property_above_16_mb_is_refused_before_anything_is_written(
    job: Writer,
) -> None:
    ids = _shop()
    before = _props("Database", ids["shop"])
    # A database's description is the one catalog text without a bound.
    huge = "x" * (cypher.MAX_PROPERTY_BYTES + 1)
    with pytest.raises(cypher.PropertyTooLargeError, match=r"\$\.values\.description"):
        catalog_db.update_node_property("db", ids["shop"], {"description": huge})
    with pytest.raises(cypher.PropertyTooLargeError):
        cypher.write(
            "RETURN 1", rows=[{"refs": ["y" * (cypher.MAX_PROPERTY_BYTES // 2)] * 3}]
        )
    assert _props("Database", ids["shop"]) == before
    # A table's is cut to the 1,500 characters its SQL column held.
    catalog_db.update_node_property(
        "Table", ids["public.orders"], {"description": huge}
    )
    assert len(_props("Table", ids["public.orders"])["description"]) == 1500


def test_an_id_that_names_a_table_or_a_column_is_looked_up_on_both_keys(
    job: Writer,
) -> None:
    ids = _shop()
    tables, columns, database = ds.fetch_tables_and_columns_by_node_ids(
        [ids["public.customers"], ids["archive.orders.note"]]
    )
    assert list(tables["id"]) == [ids["public.customers"]]
    assert set(columns["id"]) == {
        ids["public.customers.id"],
        ids["public.customers.name"],
        ids["archive.orders.note"],
    }
    assert database == "shop"


# ---------------------------------------------------------------------------
# A read that names what it wants seeks an index
# ---------------------------------------------------------------------------


def test_a_read_by_id_name_or_key_scans_no_label(job: Writer) -> None:
    from auto_ontology.catalog.model.node import CatalogNode
    from auto_ontology.dal_graph.catalog.store import rows

    ids = _shop()
    _hang_everything_on(ids)
    support.index_foreign_lookups()
    table, column = ids["public.orders"], ids["public.orders.customer_id"]
    named = CatalogNode(name="shop", label="Database", props={})
    point_reads = {
        "fetch_schemas_for_database": lambda: ds.fetch_schemas_for_database(
            ids["shop"]
        ),
        "fetch_schema_ids_for_database": lambda: ds.fetch_schema_ids_for_database(
            "shop"
        ),
        "fetch_schemas_by_ids": lambda: ds.fetch_schemas_by_ids([ids["public"]]),
        "fetch_table_by_id": lambda: ds.fetch_table_by_id(table),
        "fetch_table_by_name": lambda: ds.fetch_table_by_name("orders"),
        "fetch_join_neighbors": lambda: ds.fetch_join_neighbors(table),
        "count_columns_for_table": lambda: ds.count_columns_for_table(table),
        "fetch_parent_table_id_for_column": lambda: ds.fetch_parent_table_id_for_column(
            column
        ),
        "fetch_col_table_contexts": lambda: ds.fetch_col_table_contexts([column]),
        "fetch_tables_for_schema": lambda: ds.fetch_tables_for_schema(ids["public"]),
        "fetch_all_tables_without_term": lambda: ds.fetch_all_tables_without_term(
            "shop"
        ),
        "fetch_columns_for_table": lambda: ds.fetch_columns_for_table(
            table, skip=1, limit=1
        ),
        "fetch_tables_by_ids": lambda: ds.fetch_tables_by_ids([table]),
        "fetch_table_column_names": lambda: ds.fetch_table_column_names("shop"),
        "fetch_table_context": lambda: ds.fetch_table_context(table),
        "fetch_tables_and_columns_by_node_ids": lambda: (
            ds.fetch_tables_and_columns_by_node_ids([table, column])
        ),
        "fetch_bridge_table_candidates": lambda: ds.fetch_bridge_table_candidates(
            "shop"
        ),
        "find_column_id_by_table_and_name": lambda: ds.find_column_id_by_table_and_name(
            "ORDERS", "NOTE", "shop"
        ),
        "find_table_id_by_name": lambda: ds.find_table_id_by_name("ORDERS"),
        "find_table_key_columns": lambda: ds.find_table_key_columns("orders", "shop"),
        "fetch_table_key_profile": lambda: ds.fetch_table_key_profile(table),
        "fetch_node_properties_by_id": lambda: ds.fetch_node_properties_by_id(
            column, ["Table", "Column"]
        ),
        "get_schema_tables": lambda: schemas.get_schema_tables("shop", "public"),
        "get_schema_columns": lambda: schemas.get_schema_columns("shop", "public"),
        "get_schemas_ids_and_names": lambda: schemas.get_schemas_ids_and_names(
            database_name="shop"
        ),
        "db_exists": lambda: catalog_db.db_exists(named),
        "resolve_id by id": lambda: rows.resolve_id("Column", {"id": column}),
        "resolve_id by key": lambda: rows.resolve_id(
            "Schema", {"database_name": "shop", "name": "public"}
        ),
        "get_sql_by_full_query": lambda: queries.get_sql_by_full_query("SELECT"),
        "delete_table": lambda: catalog_db.delete_table(ids["archive.orders"]),
        "patch_catalog_node": lambda: ds.patch_catalog_node(
            column, {"description": "x"}
        ),
        "store_column_descriptions": lambda: ds.store_column_descriptions(
            table, {"note": "x"}
        ),
        "apply_metadata_batch": lambda: ds.apply_metadata_batch(
            "shop",
            [{"table_name": "orders", "description": "x"}],
            [{"table_name": "orders", "column_name": "note", "description": "y"}],
        ),
    }
    found = {name: support.scans(job, read) for name, read in point_reads.items()}
    assert {name: scans for name, scans in found.items() if scans} == {}


def test_a_read_of_everything_is_the_only_one_that_scans(job: Writer) -> None:
    """The check above can see a scan: these read a whole label by contract."""
    _shop()
    assert support.scans(job, ds.fetch_all_schema_ids)
    assert support.scans(job, ds.fetch_sorted_tables)


# ---------------------------------------------------------------------------
# The schema steps
# ---------------------------------------------------------------------------


def test_the_schema_steps_ran_once_and_are_recorded(job: Writer) -> None:
    assert graph_schema.migrate() == []
    ontology = graph().read(
        "MATCH (o:Ontology {id: $id}) RETURN o.graph_model AS model, o.schema_steps AS steps",
        {"id": graph_schema.ONTOLOGY_ID},
    )
    assert ontology == [
        {"model": graph_schema.GRAPH_MODEL, "steps": [s.id for s in graph_schema.STEPS]}
    ]
    names = {row["name"] for row in graph().read("SHOW CONSTRAINTS")}
    assert {"table_key", "column_key", "sql_key", "database_key"} <= names


def test_a_store_of_a_newer_graph_model_is_refused(job: Writer) -> None:
    graph().write(
        "MATCH (o:Ontology {id: $id}) SET o.graph_model = $model",
        {"id": graph_schema.ONTOLOGY_ID, "model": graph_schema.GRAPH_MODEL + 1},
    )
    with pytest.raises(UnknownCheckpointError):
        graph_schema.migrate()
