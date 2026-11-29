# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What SQL gave the terms group without being asked, held on relate.

Each test names one guarantee: a column default, a unique key and its
collation, a one-to-one link, a total order, a string rule, a transaction, a
cascade, a provenance stamp, an index. They run in a job's binding on a new
store of their own.
"""

from __future__ import annotations

from collections.abc import Iterator
from datetime import datetime
from pathlib import Path

import pytest
import relate

from auto_ontology.dal_graph import attributes, candidates, term_families, terms
from auto_ontology.dal_graph.catalog.store import db as catalog_db
from auto_ontology.dal_graph.tests import support
from auto_ontology.store import cypher, graph_schema, provenance
from auto_ontology.store.context import graph, graph_transaction
from auto_ontology.store.provenance import Source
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
    """A database ``shop``, schema ``public``, tables ``orders(id,
    customer_id, note)`` and ``customers(id, name)`` with primary key ``id``,
    and a Term for each table with an attribute on each ``id`` column."""
    ids = {"shop": _node("Database", name="shop")}
    ids["public"] = _node("Schema", database_id=ids["shop"], name="public")
    for table, columns in (
        ("orders", ("id", "customer_id", "note")),
        ("customers", ("id", "name")),
    ):
        ids[table] = _node("Table", schema_id=ids["public"], name=table, pk=["id"])
        for position, column in enumerate(columns, start=1):
            ids[f"{table}.{column}"] = _node(
                "Column", table_id=ids[table], name=column, ordinal_position=position
            )
    for table, term in (("orders", "Order"), ("customers", "Customer")):
        ids[term] = terms.upsert_table_term(term, f"A {term}.", ids[table])[0]
        ids[f"{term} id"] = attributes.merge_column_attribute(
            term_name=term,
            table_id=ids[table],
            source_column="id",
            attr_name=f"{term} id",
            datatype="integer",
        )
    return ids


def _props(label: str, node_id: str) -> dict:
    return graph().read(
        f"MATCH (n:{label} {{id: $id}}) RETURN properties(n) AS p", {"id": node_id}
    )[0]["p"]


def _count(statement: str, **parameters: object) -> int:
    return graph().read(statement, parameters)[0]["n"]


# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------


def test_a_new_term_and_attribute_get_the_defaults_their_columns_had(
    job: Writer,
) -> None:
    ids = _shop()
    term = _props("Term", ids["Order"])
    assert term["source"] == "semantic"
    assert term["generation_status"] == "generated"
    assert term["name_certified"] is False and term["description_certified"] is False
    assert term["synonyms"] == []
    assert isinstance(term["created"], datetime)
    assert "modified" not in term and "generation_note" not in term
    attribute = _props("ColumnAttribute", ids["Order id"])
    assert attribute["certified"] is False and attribute["pii_processed"] is False
    assert attribute["source"] == "semantic"
    assert "description" not in attribute


# ---------------------------------------------------------------------------
# Keys and one-to-one links
# ---------------------------------------------------------------------------


def test_a_term_name_is_exact_and_case_sensitive_as_utf8mb4_bin_made_it(
    job: Writer,
) -> None:
    ids = _shop()
    other = terms.upsert_table_term("order", "Lower case.", ids["customers"])
    assert other is not None and other[0] != ids["Order"] and other[1] == "order"
    with pytest.raises(relate.IntegrityError), graph_transaction():
        terms.update_term(ids["Customer"], name="Order")


def test_a_name_another_table_owns_is_qualified_then_by_the_table_id(
    job: Writer,
) -> None:
    ids = _shop()
    first = terms.upsert_table_term("Order", "Again.", ids["customers"])
    assert first is not None and first[1] == "Order (shop.public.customers)"
    archive = _node("Schema", database_id=ids["shop"], name="archive")
    twin = _node("Table", schema_id=archive, name="customers")
    assert terms.upsert_table_term("Order", "x", twin)[1] == (
        "Order (shop.archive.customers)"
    )
    # A Term no table represents holds its name for nobody.
    _node("Term", name="Orphan", source="semantic")
    assert terms.upsert_table_term("Orphan", "x", ids["orders"])[1] == (
        "Orphan (shop.public.orders)"
    )


def test_an_attribute_key_has_five_parts_and_a_merge_on_it_finds_the_node(
    job: Writer,
) -> None:
    ids = _shop()
    again = attributes.merge_column_attribute(
        term_name="Order",
        table_id=ids["orders"],
        source_column="id",
        attr_name="Order id",
        datatype="bigint",
        description="The key.",
    )
    assert again == ids["Order id"]
    other = attributes.merge_column_attribute(
        term_name="Order",
        table_id=ids["orders"],
        source_column="id",
        attr_name="order id",
        datatype="bigint",
    )
    assert other != ids["Order id"]
    # Nothing to say about the description: the stored one stays.
    attributes.merge_column_attribute(
        term_name="Order",
        table_id=ids["orders"],
        source_column="id",
        attr_name="Order id",
        datatype=None,  # type: ignore[arg-type]
    )
    stored = _props("ColumnAttribute", ids["Order id"])
    assert stored["description"] == "The key."
    assert "datatype" not in stored


def test_an_attribute_keeps_the_one_term_it_is_a_property_of(job: Writer) -> None:
    """``UNIQUE(attribute_id)`` on the link: the insert of a second Term was
    a no-op."""
    ids = _shop()
    cypher.write(
        "MATCH (a:ColumnAttribute {id: $a}) MATCH (t:Term {id: $t})\n"
        "MATCH (a)-[r:PROPERTY_OF]->() DELETE r\n"
        "CREATE (a)-[s:PROPERTY_OF]->(t) SET s += $prov",
        a=ids["Order id"],
        t=ids["Customer"],
    )
    attributes.merge_column_attribute(
        term_name="Order",
        table_id=ids["orders"],
        source_column="id",
        attr_name="Order id",
        datatype="integer",
    )
    linked = graph().read(
        "MATCH (:ColumnAttribute {id: $a})-[:PROPERTY_OF]->(t:Term) RETURN t.id AS id",
        {"a": ids["Order id"]},
    )
    assert linked == [{"id": ids["Customer"]}]


def test_a_term_is_in_one_family_and_a_failed_replace_keeps_the_old_set(
    job: Writer,
) -> None:
    ids = _shop()
    assert (
        term_families.replace_term_families(
            "shop", [(ids["public"], "a", {ids["Order"]: "orders"})]
        )
        == 1
    )
    for families in (
        [
            (ids["public"], "b", {ids["Order"]: "orders"}),
            (ids["public"], "c", {ids["Order"]: "orders"}),
        ],
        [
            (ids["public"], "d", {ids["Order"]: "orders"}),
            (ids["public"], "d", {ids["Customer"]: "customers"}),
        ],
        [("00000000-0000-4000-8000-00000000dead", "e", {ids["Order"]: "x"})],
        [(ids["public"], "f", {"00000000-0000-4000-8000-00000000dead": "x"})],
    ):
        with pytest.raises(relate.IntegrityError):
            term_families.replace_term_families("shop", families)
        assert term_families.fetch_table_families("shop") == [
            {
                "table_id": ids["orders"],
                "family_id": term_families.fetch_table_families("shop")[0]["family_id"],
                "prefix": "a",
                "base_name": "orders",
            }
        ]


# ---------------------------------------------------------------------------
# Ownership and deletes
# ---------------------------------------------------------------------------


def test_deleting_a_schema_takes_its_families_and_keeps_their_terms(
    job: Writer,
) -> None:
    ids = _shop()
    term_families.replace_term_families(
        "shop", [(ids["public"], "a", {ids["Order"]: "orders"})]
    )
    catalog_db.delete_schema(ids["public"])
    assert _count("MATCH (f:TermFamily) RETURN count(f) AS n") == 0
    assert _count("MATCH ()-[m:MEMBER_OF]->() RETURN count(m) AS n") == 0
    assert _count("MATCH (t:Term) RETURN count(t) AS n") == 2
    assert _count("MATCH (a:ColumnAttribute) RETURN count(a) AS n") == 2


def test_deleting_a_table_keeps_its_term_and_attributes_without_the_links(
    job: Writer,
) -> None:
    ids = _shop()
    attributes.merge_semantic_fk(ids["orders.customer_id"], ids["Customer id"])
    catalog_db.delete_table(ids["customers"])
    assert terms.get_slim_term_by_id(ids["Customer"])["name"] == "Customer"
    assert attributes.fetch_column_attribute_column(ids["Customer id"]) is None
    assert attributes.fetch_column_attribute_columns_map([ids["Customer id"]]) == {
        ids["Customer id"]: {
            "primary_column": None,
            "referenced_columns": [
                {
                    "id": ids["orders.customer_id"],
                    "column_name": "customer_id",
                    "table_id": ids["orders"],
                    "table_name": "orders",
                    "schema_id": ids["public"],
                    "db_id": ids["shop"],
                }
            ],
        }
    }
    # Represented by no table: no longer in the glossary.
    assert [t["name"] for t in terms.fetch_all_terms()] == ["Order"]


# ---------------------------------------------------------------------------
# Transactions
# ---------------------------------------------------------------------------


def test_a_rename_rewrites_every_attribute_copy_or_nothing(job: Writer) -> None:
    ids = _shop()
    terms.update_term(ids["Order"], name="Purchase")
    assert _props("ColumnAttribute", ids["Order id"])["term_name"] == "Purchase"
    # The attribute's new key is taken: the Term keeps its name too.
    attributes.merge_column_attribute(
        term_name="Customer",
        table_id=ids["orders"],
        source_column="id",
        attr_name="Order id",
        datatype="integer",
    )
    with pytest.raises(relate.IntegrityError), graph_transaction():
        terms.update_term(ids["Order"], name="Customer2")
        cypher.write(
            "MATCH (a:ColumnAttribute {id: $a}) SET a.term_name = 'Customer'",
            a=ids["Order id"],
        )
    assert terms.get_slim_term_by_id(ids["Order"])["name"] == "Purchase"


def test_an_invalid_join_default_changes_nothing(job: Writer) -> None:
    ids = _shop()
    attributes.merge_semantic_fk(ids["orders.customer_id"], ids["Customer id"])
    attributes.merge_semantic_fk(ids["orders.note"], ids["Customer id"])
    with pytest.raises(ValueError), graph_transaction():
        attributes.set_semantic_fk_join_default(
            ids["orders"], ids["Customer id"], ids["orders.id"]
        )
    flags = graph().read(
        "MATCH (c:Column)-[r:SEMANTIC_FK]->() RETURN c.name AS c,"
        " r.use_in_join_paths AS used ORDER BY c"
    )
    assert flags == [{"c": "customer_id", "used": True}, {"c": "note", "used": True}]


# ---------------------------------------------------------------------------
# Orders and string rules
# ---------------------------------------------------------------------------


def test_the_glossary_pages_one_total_order_ties_on_lowered_name_included(
    job: Writer,
) -> None:
    ids = _shop()
    for name in ("b", "B", "a", "A", "c"):
        table = _node("Table", schema_id=ids["public"], name=f"t_{name}_{len(ids)}")
        ids[name] = table
        terms.upsert_table_term(name, "x", table)
    whole = terms.fetch_all_terms()
    paged = [
        row
        for skip in range(0, len(whole), 2)
        for row in terms.fetch_all_terms(skip=skip, limit=2)
    ]
    assert [r["id"] for r in paged] == [r["id"] for r in whole]
    keys = [(r["name"].lower(), r["id"]) for r in whole]
    assert keys == sorted(keys)
    assert terms.count_terms() == len(whole) == 7


def test_a_search_is_a_literal_substring_ignoring_case(job: Writer) -> None:
    ids = _shop()
    for name in ("100% Pure", "with_under", "withXunder"):
        table = _node("Table", schema_id=ids["public"], name=name)
        terms.upsert_table_term(name, "x", table)
    assert [t["name"] for t in terms.fetch_all_terms(search=" % ")] == ["100% Pure"]
    assert [t["name"] for t in terms.fetch_all_terms(search="H_U")] == ["with_under"]
    assert terms.count_terms(search="h_u") == 1


def test_only_spaces_are_trimmed_when_a_description_is_blank(job: Writer) -> None:
    """MySQL's TRIM strips spaces: a description of a newline is one."""
    ids = _shop()
    attributes.update_column_attribute(ids["Order id"], ids["Order"], description="\n")
    attributes.update_column_attribute(
        ids["Customer id"], ids["Customer"], description="   "
    )
    assert [
        r["attribute_id"] for r in attributes.fetch_attributes_to_describe("shop")
    ] == [ids["Customer id"]]
    assert (
        attributes.store_attribute_descriptions(
            {ids["Order id"]: "x", ids["Customer id"]: "y", "nope": "z"}
        )
        == 1
    )
    assert _props("ColumnAttribute", ids["Order id"])["description"] == "\n"


def test_a_column_without_a_position_is_described_first(job: Writer) -> None:
    ids = _shop()
    loose = _node("Column", table_id=ids["orders"], name="loose")
    attributes.merge_column_attribute(
        term_name="Order",
        table_id=ids["orders"],
        source_column="loose",
        attr_name="Loose",
        datatype="text",
    )
    rows = attributes.fetch_attributes_to_describe("shop")
    assert [r["column_id"] for r in rows if r["table_name"] == "orders"] == [
        loose,
        ids["orders.id"],
    ]


def test_an_omitted_value_is_kept_and_a_cleared_owner_is_removed(job: Writer) -> None:
    ids = _shop()
    terms.update_term(ids["Order"], owner_id="alice", set_owner=True)
    kept = terms.update_term(ids["Order"], description="New.")
    assert kept["owner_id"] == "alice" and kept["description"] == "New."
    cleared = terms.update_term(ids["Order"], owner_id=None, set_owner=True)
    assert cleared["owner_id"] is None
    assert "owner_id" not in _props("Term", ids["Order"])


def test_a_placeholder_is_cleared_by_a_written_description_only(job: Writer) -> None:
    ids = _shop()
    table = _node("Table", schema_id=ids["public"], name="payments")
    term_id, _ = terms.upsert_table_term("Payment", "x", table, fallback_reason="t/o")
    assert terms.fetch_fallback_term_names([table]) == ["Payment"]
    terms.update_term(term_id, name="Payment2", touch=True)
    assert terms.fetch_fallback_term_names_for_database("shop") == ["Payment2"]
    terms.update_term(term_id, description="Real.", touch=True, modified_by="ann")
    stored = _props("Term", term_id)
    assert stored["generation_status"] == "generated"
    assert "generation_note" not in stored and stored["modified_by"] == "ann"


# ---------------------------------------------------------------------------
# Provenance
# ---------------------------------------------------------------------------


def test_compilation_stamps_as_its_model_and_an_edit_restamps_what_changed(
    job: Writer,
) -> None:
    ids = _shop()
    with provenance.source(Source.MODEL, "qwen-3"):
        term_id, _ = terms.upsert_table_term(
            "Note", "Free text.", ids["orders"], synonyms=["memo"]
        )
    term = _props("Term", term_id)
    assert (term["src"], term["src_ref"]) == ("model", "qwen-3")
    represents = graph().read(
        "MATCH (:Table)-[r:REPRESENTS]->(:Term {id: $id}) RETURN properties(r) AS p",
        {"id": term_id},
    )[0]["p"]
    assert (represents["src"], represents["src_ref"]) == ("model", "qwen-3")

    attribute_before = _props("ColumnAttribute", ids["Order id"])
    with provenance.source(Source.PERSON):
        terms.update_term(term_id, description="Edited.")
    edited = _props("Term", term_id)
    assert edited["src"] == "person" and "src_ref" not in edited
    assert edited["gen"] == term["gen"] and edited["at"] > term["at"]
    # Not one of the Term's attributes: untouched, stamp and all.
    assert _props("ColumnAttribute", ids["Order id"]) == attribute_before

    with provenance.source(Source.PERSON):
        terms.update_term(term_id, description="Edited.")
    assert _props("Term", term_id) == edited


def test_choosing_a_join_default_restamps_only_the_links_it_changed(
    job: Writer,
) -> None:
    ids = _shop()
    attributes.merge_semantic_fk(ids["orders.customer_id"], ids["Customer id"])
    attributes.merge_semantic_fk(ids["orders.note"], ids["Customer id"])

    def stamps() -> dict[str, dict]:
        return {
            row["c"]: row["p"]
            for row in graph().read(
                "MATCH (c:Column)-[r:SEMANTIC_FK]->() RETURN c.name AS c,"
                " properties(r) AS p"
            )
        }

    before = stamps()
    with provenance.source(Source.PERSON):
        attributes.set_semantic_fk_join_default(
            ids["orders"], ids["Customer id"], ids["orders.customer_id"]
        )
    after = stamps()
    assert after["customer_id"] == before["customer_id"]
    assert after["note"]["use_in_join_paths"] is False
    assert (
        after["note"]["src"] == "person" and after["note"]["at"] > before["note"]["at"]
    )


# ---------------------------------------------------------------------------
# A read that names what it wants seeks an index
# ---------------------------------------------------------------------------


def _hub_world() -> dict[str, str]:
    ids = _shop()
    attributes.merge_semantic_fk(ids["orders.customer_id"], ids["Customer id"])
    term_families.replace_term_families(
        "shop", [(ids["public"], "o", {ids["Order"]: "orders"})]
    )
    cypher.write(
        "CREATE (q:SqlAttribute {id: 'sa', name: 'n', certified: false,"
        " pii_processed: false}) SET q += $prov\n"
        "CREATE (z:Zone {id: 'z', name: 'z', enabled: true}) SET z += $prov\n"
        "CREATE (k:CustomAnalysis {id: 'ca', name: 'k', origin: 'person',"
        " state: 'certified'}) SET k += $prov"
    )
    support.index_foreign_lookups()
    graph().write(
        "CREATE CONSTRAINT port_customanalysis_id IF NOT EXISTS "
        "FOR (n:CustomAnalysis) REQUIRE n.id IS UNIQUE"
    )
    return ids


def test_a_read_or_write_by_id_name_or_key_scans_no_label(job: Writer) -> None:
    ids = _hub_world()
    table, column = ids["orders"], ids["orders.customer_id"]
    term, attribute = ids["Order"], ids["Customer id"]
    point = {
        "get_slim_term_by_id": lambda: terms.get_slim_term_by_id(term),
        "get_term_record_for_table": lambda: terms.get_term_record_for_table(table),
        "get_term_certification": lambda: terms.get_term_certification(term, ["z"]),
        "term_is_in_scope": lambda: terms.term_is_in_scope(term, ["z"]),
        "get_full_term_by_id": lambda: terms.get_full_term_by_id(term, ["z"]),
        "semantic_layer_calculated": terms.semantic_layer_calculated,
        "fetch_fallback_term_names": lambda: terms.fetch_fallback_term_names([table]),
        "fetch_fallback_term_names_for_database": lambda: (
            terms.fetch_fallback_term_names_for_database("shop")
        ),
        "fetch_term_synonyms": lambda: terms.fetch_term_synonyms([attribute]),
        "fetch_term_zones_map(ids)": lambda: terms.fetch_term_zones_map(
            ["z"], term_ids=[term]
        ),
        "fetch_table_schema_map": lambda: terms.fetch_table_schema_map("shop"),
        "fetch_terms_and_attributes_for_table": lambda: (
            terms.fetch_terms_and_attributes_for_table(table)
        ),
        "fetch_term_and_column_attributes_for_embedding": lambda: (
            terms.fetch_term_and_column_attributes_for_embedding(term)
        ),
        "fetch_column_attribute_embedding_contexts_by_column_id": lambda: (
            terms.fetch_column_attribute_embedding_contexts_by_column_id(
                ids["customers.id"]
            )
        ),
        "fetch_column_attribute_counts(ids)": lambda: (
            terms.fetch_column_attribute_counts(term_ids=[term])
        ),
        "fetch_column_attributes_by_term_id": lambda: (
            terms.fetch_column_attributes_by_term_id(term, ["z"], skip=0, limit=5)
        ),
        "count_column_attributes_by_term_id": lambda: (
            terms.count_column_attributes_by_term_id(term)
        ),
        "fetch_semantic_coverage": lambda: terms.fetch_semantic_coverage(
            [column], [table]
        ),
        "fetch_term_table_pairs(terms)": lambda: terms.fetch_term_table_pairs(
            term_ids=[term]
        ),
        "fetch_term_table_pairs(database)": lambda: terms.fetch_term_table_pairs(
            database_name="shop"
        ),
        "fetch_related_terms_counts(ids)": lambda: terms.fetch_related_terms_counts(
            term_ids=[term]
        ),
        "fetch_related_terms": lambda: terms.fetch_related_terms(term),
        "find_term_link_path": lambda: terms.find_term_link_path(term, ids["Customer"]),
        "update_term": lambda: terms.update_term(term, description="x"),
        "upsert_table_term": lambda: terms.upsert_table_term("Order", "y", table),
        "merge_column_attribute": lambda: attributes.merge_column_attribute(
            term_name="Order",
            table_id=table,
            source_column="note",
            attr_name="Note",
            datatype="text",
        ),
        "update_column_attribute": lambda: attributes.update_column_attribute(
            ids["Order id"], term, certified=True
        ),
        "fetch_column_attribute_column": lambda: (
            attributes.fetch_column_attribute_column(attribute)
        ),
        "fetch_attr_column_contexts": lambda: attributes.fetch_attr_column_contexts(
            [attribute], database_name="shop"
        ),
        "column_participates_in_semantic_fk": lambda: (
            attributes.column_participates_in_semantic_fk(column)
        ),
        "find_unlinked_fk_columns": lambda: attributes.find_unlinked_fk_columns("shop"),
        "fetch_attributes_to_describe": lambda: attributes.fetch_attributes_to_describe(
            "shop"
        ),
        "store_attribute_descriptions": lambda: attributes.store_attribute_descriptions(
            {attribute: "x"}
        ),
        "merge_semantic_fk": lambda: attributes.merge_semantic_fk(column, attribute),
        "set_semantic_fk_join_default": lambda: attributes.set_semantic_fk_join_default(
            table, attribute, column
        ),
        "fetch_column_attribute_columns_map": lambda: (
            attributes.fetch_column_attribute_columns_map([attribute])
        ),
        "find_connected_junction_tables": lambda: (
            attributes.find_connected_junction_tables([table])
        ),
        "find_shared_hub_bridge": lambda: attributes.find_shared_hub_bridge(
            column, ids["orders.note"]
        ),
        "find_anchor_hub_siblings": lambda: attributes.find_anchor_hub_siblings(table),
        "fetch_family_candidates": lambda: term_families.fetch_family_candidates(
            "shop"
        ),
        "fetch_family_edges": lambda: term_families.fetch_family_edges("shop"),
        "fetch_table_families": lambda: term_families.fetch_table_families("shop"),
        "replace_term_families": lambda: term_families.replace_term_families(
            "shop", [(ids["public"], "o", {term: "orders"})]
        ),
        "expand_info": lambda: candidates.expand_info(
            [
                {"id": column, "label": "Column"},
                {"id": table, "label": "Table"},
                {"id": "sa", "label": "SqlAttribute"},
                {"id": "ca", "label": "CustomAnalysis"},
            ]
        ),
    }
    found = {name: support.scans(job, read) for name, read in point.items()}
    assert {name: scans for name, scans in found.items() if scans} == {}


def test_the_reads_of_everything_are_the_ones_that_scan(job: Writer) -> None:
    """The check above can see a scan: these read a whole label by contract.
    The semantic foreign key reads of a database start from every
    ColumnAttribute: they are few beside the columns a walk down from the
    database would visit, 300 against 11,500 at the reference size."""
    ids = _hub_world()
    column = ids["orders.customer_id"]
    assert support.scans(job, lambda: terms.fetch_term_zones_map(None))
    assert support.scans(job, terms.fetch_column_attribute_counts)
    for read in (
        lambda: attributes.fetch_value_key_candidates("shop"),
        lambda: attributes.fetch_semantic_fk_ends("shop"),
        lambda: attributes.fetch_semantic_fk_join_groups("shop"),
        lambda: attributes.find_join_path(column, ids["customers.name"]),
        lambda: attributes.find_table_bridge(ids["orders"], ids["customers"]),
    ):
        found = support.scans(job, read)
        assert found and all(
            scan.startswith("NodeByLabelScan (a:ColumnAttribute)") for scan in found
        ), found


def test_a_term_link_path_is_the_shortest_chain_of_real_relationships(
    job: Writer,
) -> None:
    ids = _shop()
    attributes.merge_semantic_fk(ids["orders.customer_id"], ids["Customer id"])
    path = terms.find_term_link_path(ids["Order"], ids["Customer"])
    assert [hop["relationship"] for hop in path] == [
        "REPRESENTS",
        "CONTAINS",
        "SEMANTIC_FK",
        "PROPERTY_OF",
    ]
    assert [hop["target"]["id"] for hop in path] == [
        ids["orders"],
        ids["orders.customer_id"],
        ids["Customer id"],
        ids["Customer"],
    ]
    assert path[1]["source"]["schema_name"] == "public"
    assert path[1]["target"]["table_name"] == "orders"
    assert terms.find_term_link_path(ids["Order"], ids["Order"]) == []
