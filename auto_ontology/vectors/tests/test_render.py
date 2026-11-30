# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The renderers against today's builders, on the same graph.

Each test runs one of today's builders as its caller feeds it and holds the
renderer's rows equal to its rows, except where plan D17 says they differ;
each such difference is asserted by itself, so a new one fails.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import pandas as pd
import pytest

from auto_ontology.dal_graph import custom_analyses as graph_analyses
from auto_ontology.dal_graph import pql_analyses as graph_pql
from auto_ontology.dal_graph import sql_attributes as graph_sql
from auto_ontology.dal_graph import terms as graph_terms
from auto_ontology.dal_graph.datasources import fetch_tables_and_columns_by_node_ids
from auto_ontology.semantic.embed import _build_rows
from auto_ontology.server.model_interchange import embed as import_embed
from auto_ontology.utils import embedding
from auto_ontology.utils.embedding import EmbedParams
from auto_ontology.utils.embedding_rows import CatalogEmbeddingRowsOp
from auto_ontology.vectors import render
from auto_ontology.vectors.tests import support

Row = dict[str, Any]

PARAMS = EmbedParams(model_name="test-model", embed_invoke_url="http://embed")


def _by_id(rows: list[Row]) -> dict[str, Row]:
    return {row["metadata"]["id"]: row for row in rows}


def _rendered(*kinds: str) -> dict[str, Row]:
    return _by_id([row for kind in kinds for row in render.rows(kind)])


def _pieces(columns: str) -> list[str]:
    return sorted(columns.strip("{}").split("},{"))


def _without(row: Row, key: str) -> Row:
    metadata = {k: v for k, v in row["metadata"].items() if k != key}
    metadata["content_metadata"] = {
        k: v for k, v in metadata["content_metadata"].items() if k != key
    }
    return {**row, "metadata": metadata}


@pytest.fixture
def captured(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[Row]]:
    """The rows the analyses' embedders hand to the vector store."""
    rows: list[Row] = []

    def capture(found: list[Row], *_: Any, **__: Any) -> int:
        rows.extend(found)
        return len(found)

    monkeypatch.setattr(embedding, "embed_rows_into_vdb", capture)
    yield rows


def test_terms_and_attributes_are_what_compile_and_the_embed_job_build(
    shop: dict[str, str],
) -> None:
    built: list[Row] = []
    for table in ("orders", "customers"):
        terms, attrs = graph_terms.fetch_terms_and_attributes_for_table(shop[table])
        for term in terms:
            mine = [attr for attr in attrs if attr["term_name"] == term["name"]]
            built.extend(_build_rows("shop", term, mine))
    today = _by_id(built)

    ours = _rendered(render.TERM, render.COLUMN_ATTRIBUTE)

    # The attribute's datatype, which the bulk re-embed's read carries and
    # the per-table read of compile and the embed job leaves out.
    assert {node_id: _without(ours[node_id], "data_type") for node_id in today} == today
    assert {
        ours[shop[name]]["metadata"]["data_type"]
        for name in ("Order id", "Customer id", "Customer name")
    } == {"integer", "text"}
    # A Term no table represents, which the per-table read never meets, has a
    # vector, unscoped.
    assert set(ours) - set(today) == {shop["Orphan"]}
    assert ours[shop["Orphan"]]["metadata"]["database_name"] is None
    assert ours[shop["Orphan"]]["text"] == "Term: Orphan. Belongs nowhere."


def test_an_import_built_attributes_without_their_terms_synonyms_and_families(
    shop: dict[str, str],
) -> None:
    ours = _rendered(render.TERM, render.COLUMN_ATTRIBUTE)
    for term, description in (
        ("Order", "A purchase."),
        ("Customer", "Someone who buys."),
        ("Orphan", "Belongs nowhere."),
    ):
        [today] = import_embed.build_term_semantic_rows(
            database_name="shop" if term != "Orphan" else "",
            live_id=shop[term],
            name=term,
            description=description,
        )
        expected = ours[shop[term]]
        if term == "Orphan":
            # The import scoped an unlinked Term to "", the renderer to none.
            today = {
                **today,
                "metadata": {
                    **today["metadata"],
                    "database_name": None,
                    "content_metadata": {
                        **today["metadata"]["content_metadata"],
                        "database_name": None,
                    },
                },
            }
        # The import passed no schema names.
        assert _without(expected, "schema_names") == today

    for name, term, table, column, description, unique, samples in (
        ("Order id", "Order", "orders", "id", "The order id.", True, [1, 2, 3]),
        (
            "Customer id",
            "Customer",
            "customers",
            "id",
            "  The customer id. ",
            True,
            None,
        ),
        (
            "Customer name",
            "Customer",
            "customers",
            "name",
            None,
            False,
            ["Ann", "Bo", "Cy", "Di", "Ed", "Flo", "Gus", "a" * 40],
        ),
    ):
        [today] = import_embed.build_column_attribute_semantic_rows(
            database_name="shop",
            live_id=shop[name],
            name=name,
            description="",
            column_description=description,
            term_name=term,
            source_column=column,
            table_id=shop[table],
            table_name=table,
            is_unique=unique,
            sample_values=samples,
            schema_name="public",
        )
        expected = _without(ours[shop[name]], "data_type")
        # The import passed no Term synonyms and no family.
        expected["text"] = (
            expected["text"].replace(" (purchase)", "").replace(", family cust", "")
        )
        assert expected == today
        assert ours[shop[name]]["metadata"]["data_type"]


def test_tables_and_columns_are_what_an_edit_rebuilds_with_the_columns_in_order(
    shop: dict[str, str],
) -> None:
    tables, columns, database = fetch_tables_and_columns_by_node_ids(
        [shop["orders"], shop["customers"]]
    )
    today = _by_id(
        CatalogEmbeddingRowsOp(database_name=database)
        .process((tables, columns))
        .to_dict(orient="records")
    )

    ours = _rendered(render.TABLE, render.COLUMN)

    assert set(ours) == set(today)
    for table in ("orders", "customers"):
        mine, theirs = ours.pop(shop[table]), today.pop(shop[table])
        # The same columns, in the order of the graph's answer there and by
        # ordinal position here.
        head, columns_text = mine["text"].split(", columns: ")
        their_head, their_columns = theirs["text"].split(", columns: ")
        assert head == their_head
        assert _pieces(columns_text) == _pieces(their_columns)
        assert {**mine, "text": ""} == {**theirs, "text": ""}
        assert columns_text.startswith("{name: id,")
    assert ours == today


def test_tables_and_columns_differ_from_the_ingests_where_the_store_holds_less_or_more(
    shop: dict[str, str],
) -> None:
    source_columns = [
        ("orders", "id", "integer", "The order id.", support.SAMPLES["id"]),
        ("orders", "customer_id", "integer", None, None),
        ("orders", "note", "text", None, support.SAMPLES["note"]),
        ("customers", "id", "integer", "  The customer id. ", None),
        ("customers", "name", "text", None, ["Ann", "Bo", "Cy", "Di", "Ed", "Flo"]),
    ]
    tables = pd.DataFrame(
        [
            {
                "id": shop["orders"],
                "table_name": "orders",
                "table_schema": "public",
                "description": "Customer orders.",
            },
            {
                "id": shop["customers"],
                "table_name": "customers",
                "table_schema": "public",
                "description": None,
            },
        ]
    )
    columns = pd.DataFrame(
        [
            {
                "id": shop[f"{table}.{name}"],
                "table_name": table,
                "table_schema": "public",
                "column_name": name,
                "data_type": data_type,
                "description": description,
                "sample_values": samples,
            }
            for table, name, data_type, description, samples in source_columns
        ]
    )
    today = _by_id(
        CatalogEmbeddingRowsOp(database_name="shop")
        .process((tables, columns))
        .to_dict(orient="records")
    )

    ours = _rendered(render.TABLE, render.COLUMN)

    differ = {node_id for node_id in ours if ours[node_id] != today[node_id]}
    # The store cut the long notes to fit its 800 characters; the column
    # without a description of its own takes its attribute's, in its own
    # document and in its table's.
    assert differ == {shop["orders.note"], shop["customers.name"], shop["customers"]}
    note = ours[shop["orders.note"]]["text"]
    assert support.SAMPLES["note"][0] in today[shop["orders.note"]]["text"]
    assert support.SAMPLES["note"][0][:60] + "," in note
    described = "column_description: What the customer is called."
    assert described in ours[shop["customers.name"]]["text"]
    assert described not in today[shop["customers.name"]]["text"]


def test_a_sql_attribute_is_what_its_service_embeds_with_one_connector(
    shop: dict[str, str], captured: list[Row]
) -> None:
    embedding.embed_docs_into_vdb(
        graph_sql.fetch_sql_attribute_docs(shop["order count"]), PARAMS, None, "shop"
    )

    assert _rendered(render.SQL_ATTRIBUTE) == _by_id(captured)


def test_custom_analyses_are_what_their_service_and_the_certify_route_embed(
    shop: dict[str, str], captured: list[Row]
) -> None:
    graph_analyses.embed_custom_analyses(
        PARAMS,
        None,
        analysis_id=shop["top customers"],
        database_name=graph_analyses.fetch_database_name_for_analysis(
            shop["top customers"]
        ),
    )
    graph_analyses.embed_custom_analyses(
        PARAMS, None, analysis_id=shop["orders by month"], database_name="shop"
    )

    ours = _rendered(render.CUSTOM_ANALYSIS)

    assert ours == _by_id(captured)
    assert shop["rejected"] not in ours


def test_pql_analyses_are_what_their_service_embeds(
    shop: dict[str, str], captured: list[Row]
) -> None:
    graph_pql.embed_pql_analyses(PARAMS, None)

    assert _rendered(render.PQL_ANALYSIS) == _by_id(captured)


def test_a_term_on_tables_of_two_databases_is_scoped_to_the_lowest_id_one(
    shop: dict[str, str],
) -> None:
    sales = support.node("Schema", database_id=shop["crm"], name="sales")
    deals = support.node("Table", schema_id=sales, name="deals")
    support.link("REPRESENTS", ("Table", deals), ("Term", shop["Order"]))

    [row] = render.rows(render.TERM, [shop["Order"]])

    lowest = min((shop["shop"], "shop"), (shop["crm"], "crm"))
    assert row["metadata"]["database_name"] == lowest[1]
    assert row["metadata"]["schema_names"] == [
        "sales" if lowest[1] == "crm" else "public"
    ]


def test_a_renderer_reads_the_objects_asked_for_and_leaves_out_the_gone(
    shop: dict[str, str],
) -> None:
    found = render.documents(
        [render.COLUMN_ATTRIBUTE, render.PQL_ANALYSIS],
        {render.COLUMN_ATTRIBUTE: [shop["Order id"], "gone"], render.PQL_ANALYSIS: []},
    )

    assert [(made.id, made.kind) for made in found] == [
        (shop["Order id"], render.COLUMN_ATTRIBUTE)
    ]
