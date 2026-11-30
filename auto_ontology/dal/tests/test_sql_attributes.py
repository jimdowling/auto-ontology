# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SqlAttribute reads and writes.

The zone scoping gets the most attention, because it is access control and both
of its rules fail quietly when wrong:

* an attribute is scoped by **the tables its own SQL references**, not by its
  parent Term's tables — the two genuinely differ;
* the check is **all-or-nothing** — one out-of-zone table hides the attribute
  entirely, so an attribute joining an in-zone table to an out-of-zone one must
  not appear.

The second is the one a positive-form check ("does it touch an allowed table?")
gets wrong while looking correct, so the fixture builds exactly that case.

Built and read through the public surface
(:mod:`auto_ontology.dal.tests.builders`), so it runs on both stores.
"""

from __future__ import annotations

import pytest

from auto_ontology.vectors import render
from auto_ontology.catalog.model.node import CatalogNode
from auto_ontology.catalog.store.queries import get_sql_by_full_query
from auto_ontology.dal import sql_attributes as sa
from auto_ontology.dal.pii import tag_attributes_of_tagged_columns
from auto_ontology.dal.tags import TARGET_COLUMN, TARGET_SQL_ATTRIBUTE, fetch_tags_map
from auto_ontology.dal.tests.builders import SQL_ATTRIBUTE, Ontology
from auto_ontology.semantic.constants import SQL_ATTR_SOURCE_BRIDGE


class World:
    def __init__(self, ontology: Ontology) -> None:
        self.ontology = ontology
        self.prefix = ontology.prefix
        self.database = ontology.database(self.prefix)
        self.schema = ontology.schema(self.database, "public")
        self.tables: dict[str, str] = {}
        self.terms: dict[str, str] = {}
        self.attributes: dict[str, str] = {}

    def table(self, name: str, columns: tuple[str, ...] = ("id",)) -> str:
        tid = self.ontology.table(self.schema, name)
        self.tables[name] = tid
        for position, column in enumerate(columns, start=1):
            self.ontology.column(
                tid, column, data_type="integer", ordinal_position=position
            )
        return tid

    def term(self, name: str, *, represents: tuple[str, ...] = ()) -> str:
        tid = self.ontology.term(
            f"{self.prefix}-{name}",
            represents=[self.tables[table] for table in represents],
        )
        self.terms[name] = tid
        return tid

    def attribute(
        self,
        name: str,
        term: str,
        *,
        sql: str | None = None,
        tables: tuple[str, ...] = (),
        columns: tuple[str, ...] = (),
        expression: str | None = None,
        source: str | None = None,
        **properties,
    ) -> str:
        """An attribute of *term* whose statement *sql* reads *tables* and the
        ``table.column`` *columns*; with no *sql*, one whose statement was
        detached, as an edit that fails to re-parse leaves it."""
        aid = self.ontology.sql_attribute(
            f"{self.prefix}-{name}",
            expression=expression or sql,
            statement=sql if expression else None,
            term_id=self.terms[term],
            tables=[self.tables[table] for table in tables],
            columns=[
                self.ontology.column_of(
                    self.tables[column.split(".")[0]], column.split(".")[1]
                )
                for column in columns
            ],
            source=source,
            **properties,
        )
        if sql is None:
            sa.detach_existing_sql_edges(aid)
        self.attributes[name] = aid
        return aid

    def statement_of(self, attribute: str, sql: str) -> None:
        """A further statement the attribute *attribute* has."""
        owner = CatalogNode(
            name=attribute,
            label=SQL_ATTRIBUTE,
            props={"name": attribute},
            existing_id=attribute,
            match_props={"id": attribute},
        )
        self.ontology.statement(sql, owner=owner)

    def zone(
        self,
        name: str,
        *,
        table: str | None = None,
        item: str | None = None,
        enabled: bool = True,
    ) -> str:
        """A zone over the table *table*, or over the catalog node *item*."""
        return self.ontology.zone(
            f"{self.prefix}-{name}",
            items=[item if item is not None else self.tables[table]],  # type: ignore[index]
            enabled=enabled,
        )


@pytest.fixture
def world(ontology: Ontology) -> World:
    return World(ontology)


@pytest.fixture
def scoped(world):
    """One in-zone table, one out, and three attributes across them.

    * ``inside``  — SQL over the in-zone table only
    * ``outside`` — SQL over the out-of-zone table only
    * ``both``    — SQL joining the two, which is the case that separates an
      all-or-nothing check from a permissive one
    """
    world.table("orders")
    world.table("secrets")
    world.term("Revenue")
    world.attribute("inside", "Revenue", sql="SELECT 1", tables=("orders",))
    world.attribute("outside", "Revenue", sql="SELECT 2", tables=("secrets",))
    world.attribute("both", "Revenue", sql="SELECT 3", tables=("orders", "secrets"))
    world.zone_id = world.zone("Sales", table="orders")
    return world


def _names(rows) -> set[str]:
    return {r["name"] for r in rows}


# --------------------------------------------------------------------------
# Zone scoping
# --------------------------------------------------------------------------


def test_an_attribute_touching_one_out_of_zone_table_is_hidden(scoped) -> None:
    """The case a permissive check gets wrong.

    `both` references an in-zone table, so "does it touch something allowed?"
    answers yes and shows it. The rule is the other way round: any disallowed
    table hides it.
    """
    visible = _names(
        sa.fetch_sql_attributes_by_term_id(scoped.terms["Revenue"], [scoped.zone_id])
    )
    assert visible == {f"{scoped.prefix}-inside"}


def test_no_zone_ids_means_unscoped_not_empty(scoped) -> None:
    """`None` is an admin seeing everything; `[]` is a viewer granted nothing.

    Conflating the two is how an access-control bug gets written, so both are
    asserted here rather than only the convenient one.
    """
    assert len(sa.fetch_sql_attributes_by_term_id(scoped.terms["Revenue"], None)) == 3
    assert sa.fetch_sql_attributes_by_term_id(scoped.terms["Revenue"], []) == []


def test_counts_use_the_same_scoping_as_the_list(scoped) -> None:
    """A badge that disagrees with its list is worse than no badge."""
    for zone_ids in ([scoped.zone_id], None, []):
        listed = sa.fetch_sql_attributes_by_term_id(scoped.terms["Revenue"], zone_ids)
        counted = sa.count_sql_attributes_by_term_id(scoped.terms["Revenue"], zone_ids)
        assert counted == len(listed), f"disagreed for zone_ids={zone_ids!r}"


def test_per_term_counts_use_the_same_scoping(scoped) -> None:
    counts = {
        r["term_id"]: r["count"]
        for r in sa.fetch_sql_attribute_counts([scoped.zone_id])
    }
    assert counts.get(scoped.terms["Revenue"]) == 1


def test_per_term_counts_can_be_narrowed_to_a_page(scoped) -> None:
    """The Terms list passes only the ids it is about to render."""
    other = scoped.term("Unrelated")
    scoped.attribute("elsewhere", "Unrelated", sql="SELECT 4", tables=("orders",))

    everything = sa.fetch_sql_attribute_counts(None)
    assert {scoped.terms["Revenue"], other} <= {r["term_id"] for r in everything}

    narrowed = sa.fetch_sql_attribute_counts(None, term_ids=[other])
    assert [r["term_id"] for r in narrowed] == [other]


def test_get_full_returns_none_for_an_out_of_zone_attribute(scoped) -> None:
    assert (
        sa.get_full_sql_attribute_by_id(scoped.attributes["outside"], [scoped.zone_id])
        is None
    )
    assert sa.get_full_sql_attribute_by_id(scoped.attributes["inside"], None)


# --------------------------------------------------------------------------
# Zone chips
# --------------------------------------------------------------------------


def test_zone_chips_come_from_the_sql_not_the_term(world) -> None:
    """The distinction the whole module is built around.

    The Term represents `customers`; the attribute's SQL queries `orders`. The
    chips must describe what the SQL touches — a zone covering `customers` is
    not evidence the viewer may see this attribute's data.
    """
    world.table("orders")
    world.table("customers")
    world.term("Customer", represents=("customers",))
    attr = world.attribute("revenue", "Customer", sql="SELECT 1", tables=("orders",))
    orders_zone = world.zone("Orders", table="orders")
    world.zone("Customers", table="customers")

    chips = sa.get_full_sql_attribute_by_id(attr, None)["zones"]
    assert [z["id"] for z in chips] == [orders_zone]


def test_a_zone_on_the_schema_covers_its_tables(world) -> None:
    """A zone can name any of the three grains."""
    world.table("orders")
    world.term("Revenue")
    attr = world.attribute("revenue", "Revenue", sql="SELECT 1", tables=("orders",))
    zone_id = world.zone("SchemaWide", item=world.schema)

    chips = sa.get_full_sql_attribute_by_id(attr, None)["zones"]
    assert [z["id"] for z in chips] == [zone_id]


def test_a_zone_on_the_database_covers_its_tables(world) -> None:
    world.table("orders")
    world.term("Revenue")
    attr = world.attribute("revenue", "Revenue", sql="SELECT 1", tables=("orders",))
    zone_id = world.zone("DatabaseWide", item=world.database)

    chips = sa.get_full_sql_attribute_by_id(attr, None)["zones"]
    assert [z["id"] for z in chips] == [zone_id]


def test_an_admin_sees_a_disabled_zone_marked_disabled(world) -> None:
    """Visible so it can be managed, flagged so it does not look active."""
    world.table("orders")
    world.term("Revenue")
    attr = world.attribute("revenue", "Revenue", sql="SELECT 1", tables=("orders",))
    retired = world.zone("Retired", table="orders", enabled=False)

    chips = sa.get_full_sql_attribute_by_id(attr, None)["zones"]
    assert [(z["id"], z["enabled"]) for z in chips] == [(retired, False)]


def test_a_viewer_never_sees_a_disabled_zone_chip(world) -> None:
    """Even when its id is in the request's zone list."""
    world.table("orders")
    world.term("Revenue")
    attr = world.attribute("revenue", "Revenue", sql="SELECT 1", tables=("orders",))
    live = world.zone("Live", table="orders")
    retired = world.zone("Retired", table="orders", enabled=False)

    chips = sa.get_full_sql_attribute_by_id(attr, [live, retired])["zones"]
    assert [z["id"] for z in chips] == [live]


# --------------------------------------------------------------------------
# The shared traversal
# --------------------------------------------------------------------------


def test_an_attribute_with_no_sql_is_invisible(world) -> None:
    """Invisible to the list *and* to the counts, which is the point.

    A count that included it would render a badge promising rows the list
    cannot produce.
    """
    world.term("Revenue")
    world.attribute("orphan", "Revenue")
    world.attribute("real", "Revenue", sql="SELECT 1")

    assert _names(sa.list_sql_attributes()) & {
        f"{world.prefix}-orphan",
        f"{world.prefix}-real",
    } == {f"{world.prefix}-real"}
    assert sa.count_sql_attributes_by_term_id(world.terms["Revenue"], None) == 1


def test_several_statements_still_yield_one_row(world) -> None:
    """`head(collect(sql))` after `ORDER BY sql.id`, as a scalar subquery.

    Without the collapse the rows outnumber the count the pager was handed, and
    the last attributes of a term become unreachable.
    """
    world.term("Revenue")
    attr = world.attribute("revenue", "Revenue", sql="SELECT 1")
    world.statement_of(attr, "SELECT 2")

    rows = sa.fetch_sql_attributes_by_term_id(world.terms["Revenue"], None)
    assert len(rows) == 1
    assert sa.count_sql_attributes_by_term_id(world.terms["Revenue"], None) == 1
    # Lowest id wins, and the same one each time.
    assert (
        rows[0]["sql"]
        == sa.fetch_sql_attributes_by_term_id(world.terms["Revenue"], None)[0]["sql"]
    )


def test_paging_is_stable_across_a_name_tie(world) -> None:
    """Same-named attributes are why the order carries `id` as a tiebreaker.

    On name alone the two tied rows can swap between requests, so page 1 and
    page 2 could show one twice and the other never. `sql_attribute.name` is
    unique, so the tie is built here on the *sort key* rather than the column:
    every name shares a prefix and differs only past it, and the assertion is
    that four distinct rows come back across two pages.
    """
    world.term("Revenue")
    for i in range(4):
        world.attribute(f"tied-{i}", "Revenue", sql=f"SELECT {i} -- {world.prefix}")

    seen: list[str] = []
    for skip in range(0, 4, 2):
        page = sa.fetch_sql_attributes_by_term_id(
            world.terms["Revenue"], None, skip=skip, limit=2
        )
        seen.extend(r["id"] for r in page)
    assert len(seen) == len(set(seen)) == 4


# --------------------------------------------------------------------------
# Conflict lookups
# --------------------------------------------------------------------------


def test_find_by_name_excludes_the_attribute_being_edited(world) -> None:
    """Without the exclusion, renaming an attribute to its own name conflicts."""
    world.term("Revenue")
    attr = world.attribute("revenue", "Revenue", sql="SELECT 1")

    assert sa.find_attr_by_name(f"{world.prefix}-revenue", exclude_id=attr) is None
    found = sa.find_attr_by_name(f"{world.prefix}-revenue", exclude_id=None)
    assert found == {"id": attr, "name": f"{world.prefix}-revenue"}


def test_find_by_expression_ignores_case_and_whitespace(world) -> None:
    world.term("Revenue")
    attr = world.attribute(
        "revenue", "Revenue", sql="SELECT 1", expression="SELECT  sum(amount)\n FROM p"
    )

    hit = sa.find_attr_by_expression(
        term_id=world.terms["Revenue"],
        expression="select sum(amount) from p",
        exclude_id=None,
    )
    assert hit == {"id": attr, "name": f"{world.prefix}-revenue"}


def test_find_by_expression_keeps_string_literal_case(world) -> None:
    """``'Open'`` and ``'OPEN'`` can select different rows."""
    world.term("Revenue")
    world.attribute(
        "open",
        "Revenue",
        sql="SELECT 1",
        expression="SELECT amount FROM p WHERE status = 'Open'",
    )

    assert (
        sa.find_attr_by_expression(
            term_id=world.terms["Revenue"],
            expression="SELECT amount FROM p WHERE status = 'OPEN'",
            exclude_id=None,
        )
        is None
    )


def test_find_by_expression_is_scoped_to_the_term(world) -> None:
    """Two terms may legitimately define the same SQL."""
    world.term("Revenue")
    world.term("Profit")
    world.attribute("revenue", "Revenue", sql="SELECT 1", expression="SELECT 1")

    assert (
        sa.find_attr_by_expression(
            term_id=world.terms["Profit"], expression="SELECT 1", exclude_id=None
        )
        is None
    )


def test_get_by_id_is_an_existence_check(world) -> None:
    world.term("Revenue")
    attr = world.attribute("revenue", "Revenue", sql="SELECT 1")
    assert sa.get_sql_attribute_by_id(attr) == attr
    assert sa.get_sql_attribute_by_id("no-such-attribute") is None


# --------------------------------------------------------------------------
# Writes
# --------------------------------------------------------------------------


def test_detaching_sql_leaves_the_statement_alone(world) -> None:
    """Sql rows are shared with query history; deleting one here is not ours."""
    world.term("Revenue")
    statement = f"SELECT 1 -- {world.prefix}"
    attr = world.attribute("revenue", "Revenue", sql=statement)

    sa.detach_existing_sql_edges(attr)

    assert _docs(attr) == []
    assert get_sql_by_full_query(statement) is not None


def test_link_to_term_replaces_the_previous_link(world) -> None:
    world.term("Revenue")
    world.term("Profit")
    attr = world.attribute("revenue", "Revenue", sql="SELECT 1")

    sa.link_to_term(attr, world.terms["Profit"])

    assert [
        r["id"] for r in sa.fetch_sql_attributes_by_term_id(world.terms["Profit"], None)
    ] == [attr]
    assert sa.fetch_sql_attributes_by_term_id(world.terms["Revenue"], None) == []


def test_link_to_term_is_idempotent(world) -> None:
    world.term("Revenue")
    attr = world.attribute("revenue", "Revenue", sql="SELECT 1")
    sa.link_to_term(attr, world.terms["Revenue"])
    sa.link_to_term(attr, world.terms["Revenue"])

    assert len(sa.fetch_sql_attributes_by_term_id(world.terms["Revenue"], None)) == 1
    assert sa.count_sql_attributes_by_term_id(world.terms["Revenue"], None) == 1


def test_update_leaves_omitted_fields_alone(world) -> None:
    world.term("Revenue")
    attr = world.attribute("revenue", "Revenue", sql="SELECT 1", source="manual")

    sa.update_sql_attribute(attr, description="first", certified=True)
    sa.update_sql_attribute(attr, expression="SELECT 2")

    row = sa.get_full_sql_attribute_by_id(attr, None)
    assert row["description"] == "first"
    assert row["certified"] is True
    assert row["expression"] == "SELECT 2"
    assert row["source"] == "manual"


def test_update_with_nothing_set_is_a_no_op(world) -> None:
    """Every argument None, which is what an empty PATCH body produces."""
    world.term("Revenue")
    attr = world.attribute("revenue", "Revenue", sql="SELECT 1", source="manual")

    sa.update_sql_attribute(attr)

    row = sa.get_full_sql_attribute_by_id(attr, None)
    assert row["name"] == f"{world.prefix}-revenue"
    assert row["source"] == "manual"


def test_update_leaves_pii_processed_alone(world) -> None:
    """PII realign lives on the service, not on this row patch.

    Seen through what the mark guards: PII propagation labels an attribute
    reading a tagged column once, and never one marked processed. The control
    is the same attribute unmarked.
    """
    world.table("people", columns=("email",))
    world.term("Revenue")
    marked = world.attribute(
        "revenue",
        "Revenue",
        sql=f"SELECT email -- {world.prefix} marked",
        tables=("people",),
        columns=("people.email",),
        source="manual",
        pii_processed=True,
    )
    control = world.attribute(
        "control",
        "Revenue",
        sql=f"SELECT email -- {world.prefix} control",
        tables=("people",),
        columns=("people.email",),
        source="manual",
    )
    pii = world.ontology.tag(f"{world.prefix}-pii")
    world.ontology.label(
        pii, TARGET_COLUMN, world.ontology.column_of(world.tables["people"], "email")
    )

    sa.update_sql_attribute(marked, description="metadata only", expression="SELECT 2")

    assert tag_attributes_of_tagged_columns(pii) == (0, 1)
    assert set(fetch_tags_map(TARGET_SQL_ATTRIBUTE, [marked, control])) == {control}


def test_description_suggestions_round_trip(world) -> None:
    world.term("Revenue")
    attr = world.attribute("revenue", "Revenue", sql="SELECT 1")

    sa.set_sql_attribute_description_suggestion(attr, "a guess")
    assert (
        sa.fetch_sql_attributes_by_term_id(world.terms["Revenue"], None)[0][
            "description_suggestion"
        ]
        == "a guess"
    )

    sa.clear_sql_attribute_description_suggestion(attr)
    assert (
        sa.fetch_sql_attributes_by_term_id(world.terms["Revenue"], None)[0][
            "description_suggestion"
        ]
        is None
    )


def test_clearing_suggestions_for_a_term_clears_all_of_them(world) -> None:
    world.term("Revenue")
    first = world.attribute("one", "Revenue", sql="SELECT 1")
    second = world.attribute("two", "Revenue", sql="SELECT 2")
    for attr in (first, second):
        sa.set_sql_attribute_description_suggestion(attr, "a guess")

    sa.clear_sql_attribute_description_suggestions_for_term(world.terms["Revenue"])

    rows = sa.fetch_sql_attributes_by_term_id(world.terms["Revenue"], None)
    assert [r["description_suggestion"] for r in rows] == [None, None]


def test_delete_cascades_its_links(world) -> None:
    """`DETACH DELETE` moved into the schema, so a new link table cannot be
    added later and forgotten here."""
    world.term("Revenue")
    attr = world.attribute("revenue", "Revenue", sql="SELECT 1")

    sa.delete_sql_attribute_node(attr)

    assert sa.get_sql_attribute_by_id(attr) is None
    assert _docs(attr) == []
    assert sa.fetch_sql_attributes_by_term_id(world.terms["Revenue"], None) == []
    assert sa.count_sql_attributes_by_term_id(world.terms["Revenue"], None) == 0
    assert sa.fetch_sql_attribute_counts(None, term_ids=[world.terms["Revenue"]]) == []


# --------------------------------------------------------------------------
# Retrieval helpers
# --------------------------------------------------------------------------


def test_with_sql_returns_one_row_per_attribute(world) -> None:
    world.term("Revenue")
    attr = world.attribute(
        "revenue", "Revenue", sql="SELECT 1", expression="sum(amount)"
    )

    rows = sa.fetch_sql_attributes_with_sql([attr])
    assert rows == [
        {
            "id": attr,
            "name": f"{world.prefix}-revenue",
            "description": "",
            "expression": "sum(amount)",
            "sql": "SELECT 1",
            "term_name": f"{world.prefix}-Revenue",
        }
    ]


def test_with_sql_is_empty_for_an_empty_list() -> None:
    assert sa.fetch_sql_attributes_with_sql([]) == []


def test_tables_from_attributes_dedupes_and_nests_columns(world) -> None:
    world.table("orders", columns=("id", "amount"))
    world.term("Revenue")
    first = world.attribute("one", "Revenue", sql="SELECT 1", tables=("orders",))
    second = world.attribute("two", "Revenue", sql="SELECT 2", tables=("orders",))

    tables = sa.fetch_tables_from_sql_attributes([first, second])
    assert len(tables) == 1
    assert tables[0]["name"] == "orders"
    assert [c["name"] for c in tables[0]["columns"]] == ["id", "amount"]


def test_tables_from_attributes_is_empty_for_an_empty_list() -> None:
    assert sa.fetch_tables_from_sql_attributes([]) == []


# --------------------------------------------------------------------------
# The vector's document (auto_ontology.vectors.render)
# --------------------------------------------------------------------------


def _docs(attr: str) -> list[dict]:
    return render.rows(render.SQL_ATTRIBUTE, [attr])


def test_doc_text_format_is_reproduced_exactly(world) -> None:
    """The text is what gets embedded.

    Changing a separator or reordering a part silently invalidates every stored
    vector for these attributes, and nothing downstream would fail — retrieval
    would just quietly get worse. So it is pinned literally.
    """
    world.term("Revenue")
    attr = world.attribute("revenue", "Revenue", sql="SELECT 1")
    sa.update_sql_attribute(attr, description="total revenue")

    [doc] = _docs(attr)
    assert doc["text"] == (
        f"sql_attribute: {world.prefix}-revenue, "
        f"description: total revenue, "
        f"term: {world.prefix}-Revenue, sql: SELECT 1"
    )
    assert {key: doc["metadata"][key] for key in ("name", "label", "id")} == {
        "name": f"{world.prefix}-revenue",
        "label": "SqlAttribute",
        "id": attr,
    }
    # No source set, and the empty string is deliberate: it rides into the
    # vector's metadata, where a None would have to be special-cased by every
    # reader.
    assert doc["metadata"]["source"] == ""


def test_doc_carries_the_attribute_source(world) -> None:
    """Retrieval filters bridge-table joins on this without a second read."""
    world.term("Revenue")
    attr = world.attribute(
        "bridge", "Revenue", sql="SELECT 1", source=SQL_ATTR_SOURCE_BRIDGE
    )

    assert _docs(attr)[0]["metadata"]["source"] == SQL_ATTR_SOURCE_BRIDGE


def test_a_blank_description_is_omitted_not_rendered_empty(world) -> None:
    world.term("Revenue")
    attr = world.attribute("revenue", "Revenue", sql="SELECT 1")
    sa.update_sql_attribute(attr, description="   ")

    text = _docs(attr)[0]["text"]
    assert "description:" not in text
    assert text.startswith(f"sql_attribute: {world.prefix}-revenue, term:")


def test_docs_are_empty_without_a_statement(world) -> None:
    world.term("Revenue")
    assert _docs(world.attribute("orphan", "Revenue")) == []
