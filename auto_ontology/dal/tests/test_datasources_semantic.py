# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The seven `datasources` functions that reach the semantic tier.

These need terms and attributes to join to, so they get a hand-built fixture
rather than the Pagila ingest: a catalog with exactly the
semantic shapes that make each join distinguishable from a wrong one.

Pagila is not enough on its own for the case that matters most.
``fetch_bridge_table_candidates`` returns **nothing** on Pagila — its junction
tables (``film_actor``, ``film_category``) each carry a ``last_update`` column,
so no table has an FK on every column -- the query returns nothing, which tells
you nothing about whether it works. Hence the hand-built bridge fixture below.

The fixture is built through the public writers
(:mod:`auto_ontology.dal.tests.builders`), so it runs on both stores.
"""

from __future__ import annotations

import pytest

from auto_ontology.catalog.store.db import delete_columns_batch
from auto_ontology.dal import attributes as a
from auto_ontology.dal import datasources as d
from auto_ontology.dal.tags import TARGET_COLUMN, TARGET_TABLE
from auto_ontology.dal.tests.builders import Ontology
from auto_ontology.semantic.constants import (
    SQL_ATTR_SOURCE_BRIDGE,
    SQL_ATTR_SOURCE_MANUAL,
)


class World:
    """A tiny catalog, built so each join has something to get wrong.

    ``orders`` and ``customers`` are ordinary tables. ``order_tag`` is a pure
    junction: two columns, both foreign keys, nothing else — the shape
    ``fetch_bridge_table_candidates`` is looking for.
    """

    def __init__(self, ontology: Ontology) -> None:
        self.ontology = ontology
        self.prefix = ontology.prefix
        self.db = ontology.database(self.prefix)
        self.schema = ontology.schema(self.db, "shop")
        self.tables: dict[str, str] = {}
        self.columns: dict[str, str] = {}

    def table(self, name: str, **properties) -> str:
        tid = self.ontology.table(self.schema, name, **properties)
        self.tables[name] = tid
        return tid

    def column(self, table: str, name: str, position: int = 1, **properties) -> str:
        cid = self.ontology.column(
            self.tables[table], name, ordinal_position=position, **properties
        )
        self.columns[f"{table}.{name}"] = cid
        return cid

    def foreign_key(self, source: str, target: str) -> None:
        self.ontology.foreign_key(self.columns[source], self.columns[target])

    def term(
        self,
        name: str,
        description: str | None = None,
        *,
        represents: tuple[str, ...] = (),
    ) -> str:
        return self.ontology.term(
            f"{self.prefix}-{name}",
            represents=[self.tables[table] for table in represents],
            description=description,
        )

    def attribute(
        self, name: str, term: str, *, column: str, description: str | None = None
    ) -> str:
        """An attribute of *term* that the column *column* has."""
        return self.ontology.attribute(
            f"{self.prefix}-{name}",
            term_id=term,
            column_id=self.columns[column],
            description=description,
        )

    def tag(self, name: str) -> str:
        return self.ontology.tag(f"{self.prefix}-{name}")


@pytest.fixture
def world(ontology: Ontology) -> World:
    w = World(ontology)

    w.table("customers", table_type="base table", description="People who buy")
    w.column("customers", "customer_id", 1)
    w.column("customers", "name", 2)

    w.table("orders", table_type="base table")
    w.column("orders", "order_id", 1)
    w.column("orders", "customer_id", 2)
    w.column("orders", "total", 3)

    # A pure junction: every column is a foreign key, and nothing else.
    w.table("order_tag", table_type="base table")
    w.column("order_tag", "order_id", 1)
    w.column("order_tag", "tag_id", 2)

    w.table("tags", table_type="base table")
    w.column("tags", "tag_id", 1)

    w.foreign_key("orders.customer_id", "customers.customer_id")
    w.foreign_key("order_tag.order_id", "orders.order_id")
    w.foreign_key("order_tag.tag_id", "tags.tag_id")
    return w


def _by_name(rows: list[dict]) -> dict[str, dict]:
    return {r["name"]: r for r in rows}


# --------------------------------------------------------------------------
# fetch_tables_for_schema
# --------------------------------------------------------------------------


def test_tables_for_schema_counts_columns_and_terms(world) -> None:
    """The Term count is a union of two routes, deduplicated.

    A table reaches a Term directly (`REPRESENTS`) and through its columns'
    attributes. Counting only one route, or counting the union with duplicates,
    both produce a plausible-looking number — so the fixture makes one Term
    reachable *both* ways and asserts it is counted once.
    """
    shared = world.term("Customer", "a buyer", represents=("customers",))
    other = world.term("Contact", represents=("tags",))

    # Same Term as the direct link -> must not count twice.
    world.attribute("customer-name", shared, column="customers.name")
    # A second, distinct Term via the SEMANTIC_FK route.
    fk_attribute = world.attribute("customer-ref", other, column="tags.tag_id")
    world.ontology.semantic_fk(world.columns["customers.customer_id"], fk_attribute)

    rows = _by_name(d.fetch_tables_for_schema(world.schema))
    assert rows["customers"]["terms_count"] == 2
    assert rows["customers"]["columns_count"] == 2
    assert rows["orders"]["terms_count"] == 0
    assert rows["orders"]["columns_count"] == 3


def test_tables_for_schema_counts_sql(world) -> None:
    world.ontology.statement(
        f"SELECT 1 -- {world.prefix}", tables=[world.tables["orders"]]
    )

    rows = _by_name(d.fetch_tables_for_schema(world.schema))
    assert rows["orders"]["sql_count"] == 1
    assert rows["customers"]["sql_count"] == 0


def test_tables_for_schema_uses_the_description_fallback(world) -> None:
    """`orders` has no description of its own; its Term supplies one."""
    world.term("Order", "a purchase", represents=("orders",))

    rows = _by_name(d.fetch_tables_for_schema(world.schema))
    assert rows["orders"]["description"] == "a purchase"
    # `customers` has its own, which outranks any Term.
    assert rows["customers"]["description"] == "People who buy"


def test_tables_for_schema_is_ordered_by_name(world) -> None:
    """By code point, which is how the catalog's binary collation orders names.

    A locale collation would disagree: it ignores punctuation at the first
    level, so it puts `order_tag` after `orders`, where code points put it
    before.
    """
    names = [r["name"] for r in d.fetch_tables_for_schema(world.schema)]
    assert names == ["customers", "order_tag", "orders", "tags"]


def test_tables_for_schema_ignores_database_name(world) -> None:
    """Accepted for call compatibility; schema ids are globally unique.

    Pinned because the argument is silently unused — a future reader would
    otherwise be right to assume it filters, and wrong.
    """
    assert d.fetch_tables_for_schema(
        world.schema, database_name="not-this-database"
    ) == d.fetch_tables_for_schema(world.schema)


def test_tables_for_schema_carries_each_tables_tags(world) -> None:
    """Where a table's chips come from, there being no table detail read."""
    tag = world.tag("pii")
    world.ontology.label(tag, TARGET_TABLE, world.tables["orders"])

    rows = _by_name(d.fetch_tables_for_schema(world.schema))
    assert [t["name"] for t in rows["orders"]["tags"]] == [f"{world.prefix}-pii"]
    assert rows["customers"]["tags"] == []


# --------------------------------------------------------------------------
# fetch_all_tables_without_term
# --------------------------------------------------------------------------


def test_tables_without_term_excludes_termed_tables(world) -> None:
    before = {r["name"] for r in d.fetch_all_tables_without_term(world.prefix)}
    assert before == {"customers", "orders", "order_tag", "tags"}

    world.term("Order", represents=("orders",))

    after = {r["name"] for r in d.fetch_all_tables_without_term(world.prefix)}
    assert after == before - {"orders"}


def test_tables_without_term_scopes_to_one_database(world) -> None:
    """Unscoped means every database, not the default one.

    Several databases share a store, and each compile pass tags its embeddings
    with a database name — so an unscoped pass would file one database's tables
    under another's.
    """
    # The second database is created here rather than assumed. The fixture
    # builds exactly one, so comparing against whatever else happens to be in
    # the store passes only on a dirty database and fails on a clean one.
    other_db = world.ontology.database(f"{world.prefix}-other")
    other_schema = world.ontology.schema(other_db, "shop")
    world.ontology.table(other_schema, "elsewhere")

    scoped = d.fetch_all_tables_without_term(world.prefix)
    everything = d.fetch_all_tables_without_term()

    scoped_names = {r["name"] for r in scoped}
    all_names = {r["name"] for r in everything}
    assert scoped_names <= all_names
    assert "elsewhere" in all_names, "unscoped must reach the other database"
    assert "elsewhere" not in scoped_names, "scoped must not leak across databases"
    assert len(everything) > len(scoped)


def test_tables_without_term_reads_the_tables_own_description(world) -> None:
    """No Term means no Term description to fall back to, by construction."""
    rows = _by_name(d.fetch_all_tables_without_term(world.prefix))
    assert rows["customers"]["description"] == "People who buy"
    assert rows["orders"]["description"] is None


# --------------------------------------------------------------------------
# fetch_columns_for_table
# --------------------------------------------------------------------------


def test_columns_for_table_returns_every_column_by_default(world) -> None:
    table = d.fetch_columns_for_table(world.tables["orders"])
    assert table["table_name"] == "orders"
    assert table["schema_name"] == "shop"
    assert table["database_name"] == world.prefix
    assert [c["column_name"] for c in table["columns"]] == [
        "order_id",
        "customer_id",
        "total",
    ]


def test_columns_for_table_pages_in_ordinal_order(world) -> None:
    first = d.fetch_columns_for_table(world.tables["orders"], limit=2)
    second = d.fetch_columns_for_table(world.tables["orders"], skip=2, limit=2)
    assert [c["column_name"] for c in first["columns"]] == ["order_id", "customer_id"]
    assert [c["column_name"] for c in second["columns"]] == ["total"]


def test_a_page_past_the_end_is_not_a_missing_table(world) -> None:
    """The distinction the two-query split exists to preserve.

    A single join with OFFSET would return no rows here, and the caller would
    read "page 3 of a 2-page table" as "no such table".
    """
    table = d.fetch_columns_for_table(world.tables["orders"], skip=99)
    assert table is not None
    assert table["table_name"] == "orders"
    assert table["columns"] == []


def test_columns_for_table_returns_none_for_a_missing_table() -> None:
    assert d.fetch_columns_for_table("no-such-table") is None


def test_columns_for_table_uses_the_description_fallback(world) -> None:
    term = world.term("Order", represents=("orders",))
    world.attribute(
        "order-total", term, column="orders.total", description="money, in cents"
    )
    columns = {
        c["column_name"]: c
        for c in d.fetch_columns_for_table(world.tables["orders"])["columns"]
    }
    assert columns["total"]["description"] == "money, in cents"
    assert columns["order_id"]["description"] is None


def test_columns_for_table_parses_sample_values(world) -> None:
    """Stored as a JSON string; callers expect a list."""
    d.store_column_sample_values(world.tables["orders"], {"total": ["1", "2"]})
    columns = {
        c["column_name"]: c
        for c in d.fetch_columns_for_table(world.tables["orders"])["columns"]
    }
    assert columns["total"]["sample_values"] == ["1", "2"]


def test_columns_for_table_carries_each_columns_tags(world) -> None:
    """Read for the whole page at once, so an untagged column is an empty list."""
    tag = world.tag("pii")
    world.ontology.label(tag, TARGET_COLUMN, world.columns["orders.total"])

    columns = {
        c["column_name"]: c
        for c in d.fetch_columns_for_table(world.tables["orders"])["columns"]
    }
    assert [t["name"] for t in columns["total"]["tags"]] == [f"{world.prefix}-pii"]
    assert columns["order_id"]["tags"] == []


# --------------------------------------------------------------------------
# fetch_tables_by_ids
# --------------------------------------------------------------------------


def test_tables_by_ids_nests_column_summaries(world) -> None:
    d.patch_catalog_node(world.columns["orders.order_id"], {"is_nullable": False})
    d.patch_catalog_node(world.columns["orders.customer_id"], {"is_nullable": True})
    customer = world.term("Customer", represents=("customers",))
    customer_ref = world.attribute(
        "customer-ref", customer, column="customers.customer_id"
    )
    world.ontology.semantic_fk(world.columns["orders.customer_id"], customer_ref)
    rows = {
        r["name"]: r
        for r in d.fetch_tables_by_ids(
            [world.tables["orders"], world.tables["customers"]]
        )
    }
    assert set(rows) == {"orders", "customers"}
    assert rows["orders"]["label"] == "Table"
    assert [c["name"] for c in rows["orders"]["columns"]] == [
        "order_id",
        "customer_id",
        "total",
    ]
    columns = {column["name"]: column for column in rows["orders"]["columns"]}
    assert columns["order_id"]["is_nullable"] is False
    assert columns["customer_id"]["is_nullable"] is True
    assert columns["total"]["is_nullable"] is None
    assert columns["order_id"]["semantic_fk"] is None
    assert columns["customer_id"]["semantic_fk"] == "shop.customers.customer_id"
    assert columns["total"]["semantic_fk"] is None


def test_tables_by_ids_is_empty_for_an_empty_list() -> None:
    assert d.fetch_tables_by_ids([]) == []


def test_tables_by_ids_drops_a_table_with_no_columns(world) -> None:
    """The column join is inner, deliberately.

    Not fixed here: a column-less table in the catalog is a symptom worth seeing
    where it originates, not something to paper over in a read.
    """
    empty = world.table("empty_table")
    assert d.fetch_tables_by_ids([empty]) == []


def test_tables_by_ids_normalises_absent_strings_to_empty(world) -> None:
    """Callers concatenate these into prompts; None would render as "None"."""
    row = d.fetch_tables_by_ids([world.tables["orders"]])[0]
    assert row["description"] == ""


# --------------------------------------------------------------------------
# fetch_table_context
# --------------------------------------------------------------------------


def test_table_context_returns_columns_and_outgoing_fks(world) -> None:
    context = d.fetch_table_context(world.tables["orders"])
    assert [c["name"] for c in context["columns"]] == [
        "order_id",
        "customer_id",
        "total",
    ]
    assert context["fks"] == [
        {
            "source_column": "customer_id",
            "target_column": "customer_id",
            "target_table": "customers",
            "target_table_id": world.tables["customers"],
        }
    ]


def test_table_context_fks_are_outgoing_only(world) -> None:
    """`customers` is *pointed at* by orders, and has no FKs of its own.

    Reversing the direction would look correct on any self-referential table
    and wrong everywhere else, so it is worth one explicit assertion.
    """
    assert d.fetch_table_context(world.tables["customers"])["fks"] == []


def test_table_context_of_a_missing_table_is_empty_not_an_error() -> None:
    assert d.fetch_table_context("no-such-table") == {"columns": [], "fks": []}


def test_table_context_keeps_the_columns_own_description_apart(world) -> None:
    world.table("notes")
    world.column("notes", "body")
    note = world.term("Note", represents=("notes",))
    world.attribute("body", note, column="notes.body", description="Borrowed")

    (column,) = d.fetch_table_context(world.tables["notes"])["columns"]

    assert column["description"] == "Borrowed"
    assert column["own_description"] is None


# --------------------------------------------------------------------------
# store_column_descriptions
# --------------------------------------------------------------------------


def test_column_descriptions_fill_only_missing_or_name_only_ones(world) -> None:
    world.table("ledger")
    world.column("ledger", "blank", 1)
    world.column("ledger", "echo", 2, description="ECHO")
    world.column("ledger", "real", 3, description="Curated")

    written = d.store_column_descriptions(
        world.tables["ledger"],
        {"blank": "Filled", "echo": "Replaced", "real": "Overwritten"},
    )

    assert sorted(written) == sorted(
        [world.columns["ledger.blank"], world.columns["ledger.echo"]]
    )
    rows = d.fetch_columns_for_table(world.tables["ledger"])["columns"]
    assert {r["column_name"]: r["description"] for r in rows} == {
        "blank": "Filled",
        "echo": "Replaced",
        "real": "Curated",
    }


def test_column_descriptions_never_replace_a_certified_one(world: World) -> None:
    world.table("ledger")
    world.column("ledger", "blank", 1)
    world.column("ledger", "echo", 2, description="ECHO")
    for column in ("ledger.blank", "ledger.echo"):
        d.patch_catalog_node(world.columns[column], {"description_certified": True})

    written = d.store_column_descriptions(
        world.tables["ledger"], {"blank": "Filled", "echo": "Replaced"}
    )

    assert written == []
    rows = d.fetch_columns_for_table(world.tables["ledger"])["columns"]
    assert {
        r["column_name"]: (r["description"], r["description_certified"]) for r in rows
    } == {"blank": (None, True), "echo": ("ECHO", True)}


# --------------------------------------------------------------------------
# fetch_tables_and_columns_by_node_ids
# --------------------------------------------------------------------------


def test_a_table_id_pulls_in_all_of_its_columns(world) -> None:
    tables, columns, database = d.fetch_tables_and_columns_by_node_ids(
        [world.tables["orders"]]
    )
    assert list(tables["table_name"]) == ["orders"]
    assert sorted(columns["column_name"]) == ["customer_id", "order_id", "total"]
    assert database == world.prefix


def test_a_column_id_pulls_in_only_itself(world) -> None:
    tables, columns, database = d.fetch_tables_and_columns_by_node_ids(
        [world.columns["orders.total"]]
    )
    assert tables.empty
    assert list(columns["column_name"]) == ["total"]
    # The database name still resolves, from the column frame.
    assert database == world.prefix


def test_no_ids_yields_empty_frames_and_no_database() -> None:
    tables, columns, database = d.fetch_tables_and_columns_by_node_ids([])
    assert tables.empty and columns.empty
    assert database == ""


def test_node_ids_uses_the_fallback_for_columns_but_not_tables(world) -> None:
    """Asymmetric, deliberately.

    These frames feed embeddings. Widening what gets embedded — by applying the
    table fallback here too — would shift retrieval results with no test
    anywhere failing.
    """
    order = world.term("Order", "a purchase", represents=("orders",))
    world.attribute(
        "order-total", order, column="orders.total", description="money, in cents"
    )

    tables, columns, _ = d.fetch_tables_and_columns_by_node_ids(
        [world.tables["orders"]]
    )
    assert tables.iloc[0]["description"] is None
    by_name = columns.set_index("column_name")["description"].to_dict()
    assert by_name["total"] == "money, in cents"


# --------------------------------------------------------------------------
# fetch_bridge_table_candidates
# --------------------------------------------------------------------------


def test_mark_table_as_junction_is_idempotent_and_promote_only(world) -> None:
    """Read back as the join-path expansion reads it: a table it connects
    through is a junction only once marked."""
    table_id = world.tables["order_tag"]
    ends = [world.tables["orders"], world.tables["tags"]]
    assert a.find_connected_junction_tables(ends)[0] == []

    d.mark_table_as_junction(table_id)
    d.mark_table_as_junction(table_id)

    junctions, _ = a.find_connected_junction_tables(ends)
    assert junctions == [{"id": table_id, "name": "order_tag"}]


def test_a_pure_junction_table_is_a_candidate(world) -> None:
    rows = d.fetch_bridge_table_candidates(world.prefix)
    assert [r["table_name"] for r in rows] == ["order_tag"]

    pairs = sorted(rows[0]["fk_pairs"], key=lambda p: p["source_column"])
    assert pairs == [
        {
            "source_column": "order_id",
            "target_table": "orders",
            "target_schema": "shop",
            "target_column": "order_id",
            "target_table_id": world.tables["orders"],
        },
        {
            "source_column": "tag_id",
            "target_table": "tags",
            "target_schema": "shop",
            "target_column": "tag_id",
            "target_table_id": world.tables["tags"],
        },
    ]


def test_one_non_fk_column_disqualifies_the_table(world) -> None:
    """Exactly what rules out Pagila's `film_actor`: a `last_update` column."""
    world.column("order_tag", "last_update", 3)
    assert d.fetch_bridge_table_candidates(world.prefix) == []


def test_an_existing_attribute_disqualifies_the_table(world) -> None:
    """A column already carrying meaning is not raw join plumbing."""
    tag = world.term("Tag", represents=("tags",))
    world.attribute("tag-ref", tag, column="order_tag.tag_id")
    assert d.fetch_bridge_table_candidates(world.prefix) == []


def test_an_existing_bridge_disqualifies_the_table(world) -> None:
    """Without this the suggester re-proposes a bridge it already created."""
    world.ontology.sql_attribute(
        f"{world.prefix}-bridge",
        tables=[world.tables["order_tag"]],
        source=SQL_ATTR_SOURCE_BRIDGE,
    )

    assert d.fetch_bridge_table_candidates(world.prefix) == []


def test_a_bridge_from_some_other_source_does_not_disqualify(world) -> None:
    """The source filter is load-bearing; any SqlAttribute would over-exclude."""
    world.ontology.sql_attribute(
        f"{world.prefix}-manual",
        tables=[world.tables["order_tag"]],
        source=SQL_ATTR_SOURCE_MANUAL,
    )

    assert [r["table_name"] for r in d.fetch_bridge_table_candidates(world.prefix)] == [
        "order_tag"
    ]


def test_a_semantic_fk_counts_as_a_foreign_key(world) -> None:
    """SEMANTIC_FK stands in for a constraint the source database never declared.

    Its direction is the subtle part: the column points at a ColumnAttribute
    that some *other* column owns, and that other column is the join target.
    Read backwards, every bridge would point at itself — which this asserts is
    not what happens.
    """
    world.table("order_note", table_type="base table")
    world.column("order_note", "order_ref", 1)
    world.column("order_note", "tag_ref", 2)

    world.foreign_key("order_note.order_ref", "orders.order_id")
    # No real constraint for tag_ref -- only a semantic one, owned by tags.tag_id.
    tag = world.term("Tag", represents=("tags",))
    attribute = world.attribute("tag-identity", tag, column="tags.tag_id")
    world.ontology.semantic_fk(world.columns["order_note.tag_ref"], attribute)

    rows = {r["table_name"]: r for r in d.fetch_bridge_table_candidates(world.prefix)}
    assert "order_note" in rows
    semantic = next(
        p for p in rows["order_note"]["fk_pairs"] if p["source_column"] == "tag_ref"
    )
    assert semantic["target_table"] == "tags"
    assert semantic["target_column"] == "tag_id"


def test_a_self_referential_bridge_is_allowed(world) -> None:
    """`also_buy(product_id, also_buy_product_id)` — both ends the same table."""
    world.table("also_order", table_type="base table")
    world.column("also_order", "order_id", 1)
    world.column("also_order", "also_order_id", 2)
    for column in ("order_id", "also_order_id"):
        world.foreign_key(f"also_order.{column}", "orders.order_id")

    rows = {r["table_name"]: r for r in d.fetch_bridge_table_candidates(world.prefix)}
    assert "also_order" in rows
    assert {p["target_table"] for p in rows["also_order"]["fk_pairs"]} == {"orders"}
    assert len(rows["also_order"]["fk_pairs"]) == 2


def test_a_single_column_table_is_not_a_bridge(world) -> None:
    """`tags` is all-FK-free but more to the point has one column."""
    world.table("solo", table_type="base table")
    world.column("solo", "order_id", 1)
    world.foreign_key("solo.order_id", "orders.order_id")
    names = [r["table_name"] for r in d.fetch_bridge_table_candidates(world.prefix)]
    assert "solo" not in names


def test_an_fk_pointing_outside_the_catalog_disqualifies(world) -> None:
    """The second of the two size checks, and the reason both exist.

    A column with a foreign key whose target column is gone passes
    "every column has an outgoing edge" and fails "every edge lands somewhere".
    Here the target column is deleted after the fact, which is what a partial
    ingest leaves behind.
    """
    orphan = world.column("tags", "external_id", 2)
    world.table("tag_link", table_type="base table")
    world.column("tag_link", "tag_id", 1)
    world.column("tag_link", "other_id", 2)
    world.foreign_key("tag_link.tag_id", "tags.tag_id")
    world.foreign_key("tag_link.other_id", "tags.external_id")
    assert "tag_link" in [
        r["table_name"] for r in d.fetch_bridge_table_candidates(world.prefix)
    ]

    # The FK goes with its target, leaving other_id unresolvable.
    delete_columns_batch([orphan])
    assert "tag_link" not in [
        r["table_name"] for r in d.fetch_bridge_table_candidates(world.prefix)
    ]
