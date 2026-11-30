# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What SQL gave the Exploration reads without being asked, held on relate.

Each test names one guarantee: the degree invariant, what counts as a
statement with text (MySQL's ``TRIM`` strips spaces only), the foreign key
read either way, the all-or-nothing zone rule, the order a page and a
truncation keep, and the rules this port states where the SQL took one row of
several with no order. They run in a job's binding on a new store of their
own. Exploration owns no label, so the nodes are other groups', made here as
those groups make them.
"""

from __future__ import annotations

import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from unittest import mock

import pytest

from auto_ontology.dal_graph import exploration as e
from auto_ontology.dal_graph import zones
from auto_ontology.dal_graph.tests import support
from auto_ontology.store import cypher, graph_schema, provenance
from auto_ontology.store.writer import Writer


@pytest.fixture
def job(tmp_path: Path) -> Iterator[Writer]:
    from auto_ontology.infra.mysql import store_configured

    if not store_configured():
        pytest.skip("MYSQL_* not set: the history and the lease are in RonDB")
    with support.graph_job(tmp_path) as writer:
        support.index_foreign_lookups()
        yield writer


def _node(label: str, **values: object) -> str:
    return cypher.merge_node(graph_schema.node(label), values)


def _other(label: str, **props: object) -> str:
    """A node of a label no catalog helper writes, stamped as its group would."""
    node_id = str(uuid.uuid4())
    keys = {
        "Term": {"source": "semantic"},
        "ColumnAttribute": {
            "source": "semantic",
            "source_column": "",
            "term_name": "",
            "table_id": "",
        },
        "SqlAttribute": {"certified": False, "pii_processed": False},
        "CustomAnalysis": {"origin": "person", "state": "certified"},
        "Zone": {"enabled": True},
    }.get(label, {})
    with provenance.source(provenance.Source.MODEL, "exploration-test"):
        cypher.write(
            f"CREATE (n:{label}) SET n = $props SET n += $prov",
            props={"id": node_id, **keys, **props},
        )
    return node_id


def _link(source: str, kind: str, target: str) -> None:
    rows = cypher.write(
        "MATCH (a) WHERE a.id = $a MATCH (b) WHERE b.id = $b\n"
        f"CREATE (a)-[r:{kind}]->(b) SET r += $prov RETURN count(r) AS n",
        a=source,
        b=target,
    )
    assert rows[0]["n"] == 1, (source, kind, target)


class World:
    """``shop.public`` with tables named ``x_<name>``, columns as
    ``<table>.<column>``."""

    def __init__(self) -> None:
        self.ids: dict[str, str] = {}
        self.ids["shop"] = _node("Database", name="shop")
        self.ids["public"] = _node(
            "Schema", database_id=self.ids["shop"], name="public"
        )

    def __getitem__(self, name: str) -> str:
        return self.ids[name]

    def table(
        self, name: str, *columns: str, schema: str = "public", table_name: str = ""
    ) -> str:
        table_id = _node(
            "Table", schema_id=self.ids[schema], name=table_name or f"x_{name}"
        )
        self.ids[name] = table_id
        for position, column in enumerate(columns or ("id",), start=1):
            self.ids[f"{name}.{column}"] = _node(
                "Column", table_id=table_id, name=column, ordinal_position=position
            )
        return table_id

    def foreign_key(self, source: str, target: str) -> None:
        _link(self.ids[source], "FOREIGN_KEY", self.ids[target])

    def statement(self, text: str, *reads: str) -> str:
        sql_id = _node("Sql", sql_full_query=text)
        for name in reads:
            _link(sql_id, "SQL", self.ids[name])
        return sql_id

    def term(self, name: str, *represented_by: str, source: str = "semantic") -> str:
        term_id = _other("Term", name=name, source=source)
        self.ids[name] = term_id
        for table in represented_by:
            _link(self.ids[table], "REPRESENTS", term_id)
        return term_id

    def attribute(self, name: str, term: str, *, source: str = "semantic") -> str:
        attribute_id = _other(
            "ColumnAttribute", name=name, term_name=term, source=source
        )
        _link(attribute_id, "PROPERTY_OF", self.ids[term])
        self.ids[name] = attribute_id
        return attribute_id

    def zone(self, name: str, *granted: str) -> str:
        zone_id = _other("Zone", name=name)
        for item in granted:
            _link(zone_id, "ZONE_OF", self.ids[item])
        return zone_id


@pytest.fixture
def world(job: Writer) -> World:
    return World()


@pytest.fixture
def graph(world: World) -> World:
    """Four tables wired so every edge mechanism is there at once:
    ``orders``-``customers`` by a foreign key and a statement, ``items`` to
    ``orders`` by a foreign key the other way, ``orders``-``audit`` by a
    statement, a self-referential key on ``orders``, and a statement of
    spaces between ``orders`` and ``items``."""
    world.table("orders", "id", "customer_id", "parent_id")
    world.table("customers", "id")
    world.table("items", "id", "order_id")
    world.table("audit", "id")
    world.foreign_key("orders.customer_id", "customers.id")
    world.foreign_key("items.order_id", "orders.id")
    world.foreign_key("orders.parent_id", "orders.id")
    world.ids["sql 1"] = world.statement(
        "SELECT 1 -- orders+customers", "orders", "customers"
    )
    world.ids["sql 2"] = world.statement("SELECT 2 -- orders+audit", "orders", "audit")
    world.statement("     ", "orders", "items")
    return world


def _degrees(payload: dict[str, Any]) -> dict[str, int]:
    return {node["id"]: node["relationship_count"] for node in payload["nodes"]}


# ---------------------------------------------------------------------------
# The degree invariant
# ---------------------------------------------------------------------------


def test_the_graph_degree_is_the_related_page_total(graph: World) -> None:
    degrees = _degrees(e.fetch_data_exploration_graph())
    totals = {
        name: e.fetch_exploration_related_nodes(graph[name], "data")["total"]
        for name in ("orders", "customers", "items", "audit")
    }
    assert totals == {"orders": 3, "customers": 1, "items": 1, "audit": 1}
    assert {name: degrees[graph[name]] for name in totals} == totals


def test_a_self_referential_key_is_no_relationship(graph: World) -> None:
    page = e.fetch_exploration_related_nodes(graph["orders"], "data")
    assert graph["orders"] not in {node["id"] for node in page["nodes"]}


def test_the_invariant_holds_under_a_zone_and_degrees_survive_truncation(
    graph: World,
) -> None:
    zone = graph.zone("sales", "orders", "customers")
    payload = e.fetch_data_exploration_graph([zone])
    assert set(_degrees(payload)) == {graph["orders"], graph["customers"]}
    for table_id, degree in _degrees(payload).items():
        page = e.fetch_exploration_related_nodes(table_id, "data", [zone])
        assert degree == page["total"] == 1

    (drawn,) = e.fetch_data_exploration_graph(limit=1)["nodes"]
    assert drawn["name"] == "x_audit"
    assert drawn["relationship_count"] == 1
    assert e.fetch_data_exploration_graph(limit=1)["links"] == []


def test_a_related_page_carries_each_neighbours_own_degree(graph: World) -> None:
    page = e.fetch_exploration_related_nodes(graph["orders"], "data", limit=2)
    assert page["total"] == 3
    assert [(n["name"], n["relationship_count"]) for n in page["nodes"]] == [
        ("x_audit", 1),
        ("x_customers", 1),
    ]
    assert page["nodes"][0]["database_id"] == graph["shop"]
    assert page["nodes"][0]["schema_id"] == graph["public"]


# ---------------------------------------------------------------------------
# Statements with text
# ---------------------------------------------------------------------------


def test_spaces_make_no_edge_and_a_newline_does_as_trim_said(world: World) -> None:
    world.table("alpha")
    world.table("beta")
    world.table("gamma")
    world.statement("   ", "alpha", "beta")
    world.statement(" \n ", "beta", "gamma")

    edges = e.fetch_data_exploration_edges()
    assert [(edge["source"], edge["target"]) for edge in edges] == [
        tuple(sorted((world["beta"], world["gamma"])))
    ]
    assert edges[0]["queries"] == [" \n "]
    assert e.fetch_exploration_related_nodes(world["alpha"], "data")["total"] == 0
    assert e.fetch_exploration_related_nodes(world["gamma"], "data")["total"] == 1


def test_a_table_lists_a_space_only_statement_and_not_an_empty_one(
    world: World,
) -> None:
    world.table("orders")
    world.table("audit")
    spaces = world.statement("   ", "orders", "audit")
    world.statement("", "orders")

    details = e.fetch_table_exploration_details(world["orders"])
    assert details["queries"] == [{"id": spaces, "sql": "   "}]
    assert e.fetch_data_exploration_edges() == []


def test_a_pair_connected_both_ways_is_one_edge_with_both_types(graph: World) -> None:
    edges = {
        (edge["source"], edge["target"]): edge
        for edge in e.fetch_data_exploration_edges()
    }
    both = edges[tuple(sorted((graph["orders"], graph["customers"])))]
    assert both["via_foreign_key"] is True
    assert both["queries"] == ["SELECT 1 -- orders+customers"]
    assert both["relationship_types"] == ["SQL", "FOREIGN_KEY"]
    assert len(both["foreign_keys"]) == 1
    keyed = edges[tuple(sorted((graph["orders"], graph["items"])))]
    assert (keyed["queries"], keyed["relationship_types"]) == ([], ["FOREIGN_KEY"])
    sql = edges[tuple(sorted((graph["orders"], graph["audit"])))]
    assert (sql["via_foreign_key"], sql["foreign_keys"]) == (False, [])
    assert list(edges) == sorted(edges)


def test_foreign_key_columns_follow_the_normalised_edge(world: World) -> None:
    world.table("alpha", "id", "beta_id")
    world.table("beta", "id")
    world.foreign_key("alpha.beta_id", "beta.id")
    cypher.write(
        "MATCH (c:Column {id: $id}) SET c.sample_values = $samples",
        id=world["alpha.beta_id"],
        samples="[1, 2]",
    )

    (edge,) = e.fetch_data_exploration_edges()
    detail = edge["foreign_keys"][0]
    owner = "alpha" if edge["source"] == world["alpha"] else "beta"
    expected = {
        "alpha": ("beta_id", "id", ["1", "2"], None),
        "beta": ("id", "beta_id", None, ["1", "2"]),
    }[owner]
    assert (
        detail["source_column"],
        detail["target_column"],
        detail["source_sample_values"],
        detail["target_sample_values"],
    ) == expected


def test_edges_need_both_ends_in_zone_and_no_zone_is_no_edge(graph: World) -> None:
    zone = graph.zone("sales", "orders", "customers")
    (edge,) = e.fetch_data_exploration_edges([zone])
    assert {edge["source"], edge["target"]} == {graph["orders"], graph["customers"]}
    assert len(e.fetch_data_exploration_edges(None)) == 3
    assert e.fetch_data_exploration_edges([]) == []
    assert e.fetch_exploration_related_nodes(graph["audit"], "data", [zone]) == {
        "nodes": [],
        "total": 0,
    }


# ---------------------------------------------------------------------------
# The details
# ---------------------------------------------------------------------------


@pytest.fixture
def linked(world: World) -> World:
    """``orders.customer_id`` has the Customer attribute and references it,
    ``customers`` represents Customer, a ``manual`` Term represents
    ``orders``, and a statement reads ``orders.customer_id``."""
    world.table("orders", "id", "customer_id")
    world.table("customers", "id")
    world.foreign_key("orders.customer_id", "customers.id")
    world.term("Customer", "customers")
    world.term("Curated", "orders", source="manual")
    world.attribute("customer id", "Customer")
    for kind in ("HAS_ATTRIBUTE", "SEMANTIC_FK"):
        _link(world["orders.customer_id"], kind, world["customer id"])
    world.ids["query"] = world.statement("SELECT 1", "orders", "customers")
    _link(world["query"], "SQL", world["orders.customer_id"])
    return world


def test_a_term_is_reached_by_every_route_and_labelled_by_each(linked: World) -> None:
    details = e.fetch_term_exploration_details(linked["Customer"])
    assert details["tables_total"] == 2
    assert {t["name"]: t["relationship_types"] for t in details["tables"]} == {
        "x_customers": ["REPRESENTS"],
        "x_orders": ["HAS_ATTRIBUTE", "SEMANTIC_FK"],
    }
    table = e.fetch_table_exploration_details(linked["orders"])
    assert [(t["name"], t["relationship_types"]) for t in table["terms"]] == [
        ("Customer", ["HAS_ATTRIBUTE", "SEMANTIC_FK"])
    ]
    assert table["terms_total"] == 1


def test_a_manual_term_is_no_exploration_link_and_counts_on_the_node(
    linked: World,
) -> None:
    """The data graph's Term count is the catalog tree's, which counts every
    Term; the Exploration links are the ``semantic`` ones only."""
    (node,) = [
        n
        for n in e.fetch_data_exploration_graph()["nodes"]
        if n["id"] == linked["orders"]
    ]
    assert node["terms_count"] == 2
    assert node["columns_count"] == 2
    assert node["sql_count"] == 1


def test_attribute_details_carry_the_term_and_every_column(linked: World) -> None:
    details = e.fetch_column_attribute_exploration_details(linked["customer id"])
    assert details["term"] == {
        "id": linked["Customer"],
        "name": "Customer",
        "description": None,
    }
    assert details["columns_total"] == 1
    assert [(c["id"], c["relationship_types"]) for c in details["columns"]] == [
        (linked["orders.customer_id"], ["HAS_ATTRIBUTE", "SEMANTIC_FK"])
    ]


def test_column_details_reach_one_hop_every_way(linked: World) -> None:
    details = e.fetch_column_exploration_details(linked["orders.customer_id"])
    assert details["column_attribute"]["id"] == linked["customer id"]
    assert details["column_attribute"]["relationship_type"] == "HAS_ATTRIBUTE"
    assert details["foreign_key_column"]["id"] == linked["customers.id"]
    assert details["foreign_key_column"]["table_name"] == "x_customers"
    assert details["sql_queries"] == [{"id": linked["query"], "sql": "SELECT 1"}]
    target = e.fetch_column_exploration_details(linked["customers.id"])
    assert [c["id"] for c in target["referencing_columns"]] == [
        linked["orders.customer_id"]
    ]


def test_of_several_attributes_a_column_shows_the_one_it_has(world: World) -> None:
    world.table("orders", "customer_id")
    world.term("Customer")
    world.term("Client")
    for name, term in (("a", "Customer"), ("b", "Client"), ("c", "Customer")):
        world.attribute(name, term)
    _link(world["orders.customer_id"], "SEMANTIC_FK", world["a"])
    _link(world["orders.customer_id"], "HAS_ATTRIBUTE", world["b"])
    _link(world["orders.customer_id"], "SEMANTIC_FK", world["c"])

    shown = e.fetch_column_exploration_details(world["orders.customer_id"])
    assert shown["column_attribute"]["id"] == world["b"]

    cypher.write("MATCH ()-[r:HAS_ATTRIBUTE]->() DELETE r")
    shown = e.fetch_column_exploration_details(world["orders.customer_id"])
    assert shown["column_attribute"]["id"] == min(world["a"], world["c"])


def test_of_several_keys_a_column_shows_the_first_visible_by_name(
    world: World,
) -> None:
    world.table("orders", "ref")
    world.table("beta", "id")
    world.table("alpha", "id")
    world.foreign_key("orders.ref", "beta.id")
    world.foreign_key("orders.ref", "alpha.id")
    assert (
        e.fetch_column_exploration_details(world["orders.ref"])["foreign_key_column"][
            "table_name"
        ]
        == "x_alpha"
    )
    zone = world.zone("z", "orders", "beta")
    assert (
        e.fetch_column_exploration_details(world["orders.ref"], [zone])[
            "foreign_key_column"
        ]["table_name"]
        == "x_beta"
    )


def test_a_statement_reading_a_hidden_table_is_hidden_whole(linked: World) -> None:
    zone = linked.zone("orders only", "orders")
    column = e.fetch_column_exploration_details(linked["orders.customer_id"], [zone])
    assert column["sql_queries"] == []
    assert column["foreign_key_column"] is None
    statement = e.fetch_sql_exploration_details(linked["query"], [zone])
    assert [t["id"] for t in statement["tables"]] == [linked["orders"]]
    assert [c["id"] for c in statement["columns"]] == [linked["orders.customer_id"]]
    assert e.fetch_column_exploration_details(linked["customers.id"], [zone]) == {
        "column_attribute": None,
        "foreign_key_column": None,
        "referencing_columns": [],
        "sql_queries": [],
    }


def test_a_sql_attribute_shows_its_lowest_visible_statement(world: World) -> None:
    world.table("orders")
    world.table("secrets")
    world.term("Revenue", "orders")
    attribute = _other("SqlAttribute", name="rev", source="manual")
    _link(attribute, "PROPERTY_OF", world["Revenue"])
    first = world.statement("SELECT 1", "orders", "secrets")
    second = world.statement("SELECT 2", "orders")
    for sql_id in (first, second):
        _link(attribute, "HAS_SQL", sql_id)
    analysis = _other("CustomAnalysis", name="spend")
    _link(analysis, "HAS_SQL", first)

    lowest = min((first, "SELECT 1"), (second, "SELECT 2"))
    assert e.fetch_sql_attribute_exploration_details(attribute)["sql"] == {
        "id": lowest[0],
        "sql": lowest[1],
    }
    zone = world.zone("z", "orders")
    scoped = e.fetch_sql_attribute_exploration_details(attribute, [zone])
    assert scoped["sql"] == {"id": second, "sql": "SELECT 2"}
    assert scoped["term"]["id"] == world["Revenue"]

    statement = e.fetch_sql_exploration_details(first)
    assert [a["name"] for a in statement["custom_analyses"]] == ["spend"]
    assert statement["sql_attributes"] == [
        {
            "id": attribute,
            "name": "rev",
            "description": None,
            "term_id": world["Revenue"],
            "term_name": "Revenue",
        }
    ]
    assert e.fetch_sql_exploration_details(first, [zone])["custom_analyses"] == []


# ---------------------------------------------------------------------------
# The graph payloads
# ---------------------------------------------------------------------------


def test_a_tie_on_name_is_broken_by_id_in_pages_and_truncation(world: World) -> None:
    world.ids["other"] = _node("Schema", database_id=world["shop"], name="other")
    world.table("one", table_name="x_same")
    world.table("two", table_name="x_same", schema="other")
    world.table("hub", table_name="z_hub")
    world.foreign_key("one.id", "hub.id")
    world.foreign_key("two.id", "hub.id")

    first = min(world["one"], world["two"])
    (drawn,) = e.fetch_data_exploration_graph(limit=1)["nodes"]
    assert drawn["id"] == first
    page = e.fetch_exploration_related_nodes(world["hub"], "data", limit=1)
    assert [node["id"] for node in page["nodes"]] == [first]


def test_the_limit_is_clamped_and_a_database_ignores_it(graph: World) -> None:
    assert len(e.fetch_data_exploration_graph(limit=0)["nodes"]) == 1
    assert len(e.fetch_data_exploration_graph(limit=10_000)["nodes"]) == 4
    every = e.fetch_data_exploration_graph(database_id=graph["shop"], limit=1)
    assert len(every["nodes"]) == 4
    other = _node("Database", name="other")
    assert e.fetch_data_exploration_graph(database_id=other) == {
        "nodes": [],
        "links": [],
    }


def test_graph_nodes_carry_their_description_and_zones(world: World) -> None:
    world.table("orders", "id", "total")
    world.term("Order", "orders")
    cypher.write(
        "MATCH (t:Term {id: $id}) SET t.description = 'An order.'", id=world["Order"]
    )
    zone = world.zone("sales", "orders")

    (node,) = e.fetch_data_exploration_graph()["nodes"]
    assert node["description"] == "An order."
    assert [z["id"] for z in node["zones"]] == [zone]
    assert node["database_name"] == "shop"
    assert node["terms_count"] == 1


def test_semantic_degrees_are_the_related_pages_totals(world: World) -> None:
    world.table("orders")
    world.table("island")
    world.term("Order", "orders")
    world.term("Customer", "orders")
    world.term("Lonely", "island")

    payload = e.fetch_semantic_exploration_graph()
    degrees = _degrees(payload)
    for name in ("Order", "Customer", "Lonely"):
        page = e.fetch_exploration_related_nodes(world[name], "semantic")
        assert degrees[world[name]] == page["total"]
    assert degrees[world["Order"]] == 1
    assert payload["links"] == [
        {
            "source": min(world["Order"], world["Customer"]),
            "target": max(world["Order"], world["Customer"]),
            "relationship_types": ["REPRESENTS"],
        }
    ]
    (named,) = e.fetch_exploration_related_nodes(world["Order"], "semantic")["nodes"]
    assert (named["name"], named["relationship_count"]) == ("Customer", 1)


def test_an_unknown_layer_raises(world: World) -> None:
    with pytest.raises(ValueError, match="Unsupported Exploration layer"):
        e.fetch_exploration_related_nodes("some-id", "nonsense")


def test_the_zones_map_is_the_one_from_zones() -> None:
    assert e.fetch_table_zones_map is zones.fetch_table_zones_map


def test_exploration_writes_nothing(linked: World) -> None:
    calls = _point_reads(linked)
    calls["fetch_data_exploration_graph"] = e.fetch_data_exploration_graph
    calls["fetch_semantic_exploration_graph"] = e.fetch_semantic_exploration_graph
    refused = mock.Mock(side_effect=AssertionError("exploration wrote"))
    with mock.patch.object(cypher, "write", refused):
        for call in calls.values():
            call()
    assert not refused.called


# ---------------------------------------------------------------------------
# Plans
# ---------------------------------------------------------------------------


def _point_reads(world: World) -> dict[str, Any]:
    zone = world.zone("plans", "orders", "customers")
    return {
        "fetch_table_exploration_details": lambda: e.fetch_table_exploration_details(
            world["orders"], [zone], limit=5
        ),
        "fetch_term_exploration_details": lambda: e.fetch_term_exploration_details(
            world["Customer"], [zone], limit=5
        ),
        "fetch_column_exploration_details": lambda: e.fetch_column_exploration_details(
            world["orders.customer_id"], [zone]
        ),
        "fetch_column_attribute_exploration_details": lambda: (
            e.fetch_column_attribute_exploration_details(
                world["customer id"], [zone], limit=5
            )
        ),
        "fetch_sql_attribute_exploration_details": lambda: (
            e.fetch_sql_attribute_exploration_details(world["query"], [zone])
        ),
        "fetch_sql_exploration_details": lambda: e.fetch_sql_exploration_details(
            world["query"], [zone]
        ),
        "related nodes (data)": lambda: e.fetch_exploration_related_nodes(
            world["orders"], "data", [zone], limit=5
        ),
        "related nodes (semantic)": lambda: e.fetch_exploration_related_nodes(
            world["Customer"], "semantic", [zone], limit=5
        ),
        "fetch_semantic_link_path": lambda: e.fetch_semantic_link_path(
            world["Customer"], world["Curated"], [zone]
        ),
        "fetch_data_exploration_graph(zone)": lambda: e.fetch_data_exploration_graph(
            [zone], limit=5
        ),
        "fetch_data_exploration_graph(database)": lambda: (
            e.fetch_data_exploration_graph(database_id=world["shop"])
        ),
    }


def test_a_read_from_one_node_scans_no_label(job: Writer, linked: World) -> None:
    """The reads from one node or a zone's tables seek. What a graph payload
    reads whole by design walks its label or relationship type: the edge set,
    and for an admin every zone. Those are timed in ``exploration_timing.py``
    instead."""
    found = {
        name: support.scans(job, read) for name, read in _point_reads(linked).items()
    }
    allowed = (
        "MATCH (a:Column)-[:FOREIGN_KEY]->(b:Column)",
        "MATCH (q:Sql) MATCH",
        "MATCH (z:Zone) MATCH",
    )
    assert {
        name: [scan for scan in scans if not any(a in scan for a in allowed)]
        for name, scans in found.items()
        if any(not any(a in scan for a in allowed) for scan in scans)
    } == {}
