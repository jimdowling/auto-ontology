# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Candidate enrichment.

``expand_info`` turns ``(label, id)`` pairs from the vector store into the rows
a prompt is built from. The output is what matters, and two parts of it are easy
to get subtly wrong:

* **``relevant_tables``** — a column hit must bring back its *whole* parent
  table, not just the column that matched, because the generator needs every
  column to write a query;
* **``sample_values``** — emitted only when non-empty. An empty list rendered
  into a prompt reads as "this column has no values", which is a different claim
  from "we never profiled it".

Malformed input is dropped rather than raising: these pairs come from vector
metadata, where one bad row must not cost the whole retrieval.
"""

from __future__ import annotations

import pytest

from auto_ontology.catalog.constants import Labels
from auto_ontology.dal import candidates as c
from auto_ontology.dal import custom_analyses as ca
from auto_ontology.dal import datasources as d
from auto_ontology.dal import sql_attributes as sa
from auto_ontology.dal.tests.builders import Ontology


class World:
    def __init__(self, ontology: Ontology) -> None:
        self.ontology = ontology
        self.prefix = ontology.prefix
        self.database = ontology.database(self.prefix)
        self.schema = ontology.schema(self.database, "public")
        self.table = ontology.table(self.schema, "orders")
        self.columns = {
            name: ontology.column(
                self.table, name, data_type=data_type, ordinal_position=position
            )
            for position, (name, data_type) in enumerate(
                [("id", "integer"), ("total", None)], start=1
            )
        }

    def statement(self, label: str) -> str:
        """The text of a statement that reads ``orders``."""
        return f"SELECT 1 -- {self.prefix}-{label}"

    def term(self, name: str) -> str:
        return self.ontology.term(f"{self.prefix}-{name}", represents=[self.table])

    def sql_attribute(self, name: str, term_id: str, label: str) -> str:
        return self.ontology.sql_attribute(
            f"{self.prefix}-{name}",
            expression=self.statement(label),
            term_id=term_id,
            tables=[self.table],
        )

    def analysis(self, name: str, label: str) -> str:
        return self.ontology.custom_analysis(
            f"{self.prefix}-{name}", sql=self.statement(label), tables=[self.table]
        )


@pytest.fixture
def world(ontology: Ontology) -> World:
    return World(ontology)


# --------------------------------------------------------------------------
# Input handling
# --------------------------------------------------------------------------


def test_malformed_pairs_are_dropped_not_raised() -> None:
    """One bad vector-metadata row must not cost the whole retrieval."""
    assert (
        c.expand_info(
            [
                None,
                "not a dict",
                {"label": "Table"},
                {"id": "x"},
                {"id": "x", "label": "   "},
            ]
        )
        == {}
    )


def test_none_and_empty_are_empty() -> None:
    assert c.expand_info(None) == {}
    assert c.expand_info([]) == {}


def test_an_unknown_label_is_skipped_with_a_warning(world, caplog) -> None:
    result = c.expand_info([{"id": world.table, "label": "Nonsense"}])
    assert result == {}
    assert "Nonsense" in caplog.text


def test_every_accepted_label_resolves_to_something(world) -> None:
    """An accepted label with no table is logged as missing and dropped."""
    nodes = {
        Labels.DB: world.database,
        Labels.CUSTOM_ANALYSIS: world.analysis("revenue", "analysis"),
        Labels.SCHEMA: world.schema,
        Labels.TABLE: world.table,
        Labels.COLUMN: world.columns["id"],
        Labels.SQL: world.ontology.statement(
            world.statement("history"), tables=[world.table]
        ),
    }
    assert set(nodes) == set(Labels.LIST_OF_ALL)

    unresolved = [
        label
        for label, node_id in nodes.items()
        if node_id not in c.expand_info([{"id": node_id, "label": label}])
    ]
    assert unresolved == []


# --------------------------------------------------------------------------
# Columns
# --------------------------------------------------------------------------


def test_a_column_brings_back_its_whole_parent_table(world) -> None:
    """A column hit is really a table hit.

    The generator needs every column to write a query, so the parent arrives
    with all of them — not just the one that matched.
    """
    result = c.expand_info([{"id": world.columns["id"], "label": Labels.COLUMN}])
    entry = result[world.columns["id"]]

    assert entry["table_name"] == "orders"
    assert entry["parent_id"] == world.table
    assert [col["name"] for col in entry["relevant_tables"][0]["columns"]] == [
        "id",
        "total",
    ]


def test_a_null_data_type_becomes_an_empty_string(world) -> None:
    """`toString(coalesce(...))`: callers concatenate this, and None renders."""
    result = c.expand_info([{"id": world.columns["id"], "label": Labels.COLUMN}])
    columns = {
        col["name"]: col
        for col in result[world.columns["id"]]["relevant_tables"][0]["columns"]
    }
    assert columns["total"]["data_type"] == ""
    assert columns["id"]["data_type"] == "integer"


def test_sample_values_are_omitted_when_absent(world) -> None:
    """None, not an empty list — the two make different claims in a prompt."""
    d.store_column_sample_values(world.table, {"id": ["1", "2"]})
    result = c.expand_info([{"id": world.columns["id"], "label": Labels.COLUMN}])
    columns = {
        col["name"]: col
        for col in result[world.columns["id"]]["relevant_tables"][0]["columns"]
    }
    assert columns["id"]["sample_values"] == ["1", "2"]
    assert columns["total"]["sample_values"] is None


def test_typed_sample_values_are_rendered_as_text(world) -> None:
    """The stored JSON keeps types; a prompt needs strings.

    Both copies are rendered: the one on the column item itself and the one
    inside the parent table's ``columns``.
    """
    d.store_column_sample_values(world.table, {"id": [10, 1.5, True]})
    entry = c.expand_info([{"id": world.columns["id"], "label": Labels.COLUMN}])[
        world.columns["id"]
    ]
    columns = {col["name"]: col for col in entry["relevant_tables"][0]["columns"]}

    assert entry["sample_values"] == ["10", "1.5", "True"]
    assert columns["id"]["sample_values"] == ["10", "1.5", "True"]


def test_two_columns_of_one_table_are_both_expanded(world) -> None:
    result = c.expand_info(
        [
            {"id": world.columns["id"], "label": Labels.COLUMN},
            {"id": world.columns["total"], "label": Labels.COLUMN},
        ]
    )
    assert set(result) == set(world.columns.values())


# --------------------------------------------------------------------------
# SqlAttribute
# --------------------------------------------------------------------------


def test_a_sql_attribute_carries_its_sql_term_and_tables(world) -> None:
    term = world.term("Revenue")
    attribute = world.sql_attribute("revenue", term, "revenue")

    entry = c.expand_info([{"id": attribute, "label": "SqlAttribute"}])[attribute]

    assert entry["sql"] == f"SELECT 1 -- {world.prefix}-revenue"
    assert entry["term_name"] == f"{world.prefix}-Revenue"
    assert entry["term_id"] == term
    assert [t["name"] for t in entry["relevant_tables"]] == ["orders"]


def test_a_sql_attribute_without_a_statement_does_not_appear(world) -> None:
    """This match was not optional, unlike the analysis branch. Preserved.

    Such an attribute has nothing to contribute to a prompt, and the caller
    reads a missing id as "no context available".
    """
    attribute = world.sql_attribute("orphan", world.term("Revenue"), "orphan")
    sa.detach_existing_sql_edges(attribute)

    assert c.expand_info([{"id": attribute, "label": "SqlAttribute"}]) == {}


# --------------------------------------------------------------------------
# CustomAnalysis
# --------------------------------------------------------------------------


def test_an_analysis_carries_its_sql_and_tables(world) -> None:
    analysis = world.analysis("revenue", "analysis")

    entry = c.expand_info([{"id": analysis, "label": Labels.CUSTOM_ANALYSIS}])[analysis]

    assert entry["sql"] == f"SELECT 1 -- {world.prefix}-analysis"
    assert [t["name"] for t in entry["relevant_tables"]] == ["orders"]


def test_an_analysis_without_a_statement_still_appears(world) -> None:
    """Optional here, unlike the SqlAttribute branch."""
    analysis = world.analysis("orphan", "orphan")
    ca.detach_existing_sql_edges(analysis)

    entry = c.expand_info([{"id": analysis, "label": Labels.CUSTOM_ANALYSIS}])[analysis]

    assert entry["sql"] == ""
    assert entry["relevant_tables"] == []


# --------------------------------------------------------------------------
# The default branch
# --------------------------------------------------------------------------


def test_a_table_returns_its_plain_properties(world) -> None:
    """No special branch: properties and nothing else."""
    entry = c.expand_info([{"id": world.table, "label": Labels.TABLE}])[world.table]
    assert entry["name"] == "orders"
    assert "relevant_tables" not in entry


def test_a_database_returns_its_plain_properties(world) -> None:
    entry = c.expand_info([{"id": world.database, "label": Labels.DB}])[world.database]
    assert entry["name"] == world.prefix


def test_labels_are_expanded_independently(world) -> None:
    """One batch, several labels — each dispatched to its own branch."""
    result = c.expand_info(
        [
            {"id": world.table, "label": Labels.TABLE},
            {"id": world.columns["id"], "label": Labels.COLUMN},
        ]
    )
    assert set(result) == {world.table, world.columns["id"]}
    assert "relevant_tables" in result[world.columns["id"]]
    assert "relevant_tables" not in result[world.table]


def test_a_missing_id_yields_no_entry(world) -> None:
    assert c.expand_info([{"id": "no-such-id", "label": Labels.TABLE}]) == {}
