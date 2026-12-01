# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the Table and Column text templates and the row they embed as.

These rows are what actually gets embedded, so the text templates are pinned
character-for-character below. A change that looks cosmetic here silently
invalidates every stored embedding — the assertions are deliberately exact
rather than "contains the table name".
"""

from __future__ import annotations


from auto_ontology.catalog.constants import Labels
from auto_ontology.utils.embedding_rows import (
    build_column_text,
    build_embed_row,
    build_table_text,
)

# ── Text templates ───────────────────────────────────────────────────────────


def test_table_text_is_exact() -> None:
    text = build_table_text(
        table_name="orders",
        table_description="All orders.",
        columns=[{"column_name": "id", "data_type": "int", "description": "PK"}],
        schema_name="public",
        database_name="shop",
    )
    assert text == (
        "database_name: shop, schema_name: public, table_name: orders"
        ", table_description: All orders."
        ", columns: {name: id, data_type: int, description: PK}"
    )


def test_table_text_omits_blank_description_but_keeps_columns_key() -> None:
    """An empty ``columns:`` tail is still emitted — the key is unconditional."""
    text = build_table_text(
        table_name="t",
        table_description="",
        columns=[],
        schema_name="s",
        database_name="d",
    )
    assert text == "database_name: d, schema_name: s, table_name: t, columns: "


def test_column_text_is_exact() -> None:
    text = build_column_text(
        column_name="total",
        column_description="Order total.",
        data_type="numeric",
        sample_values=[1, 2],
        table_name="orders",
        schema_name="public",
        database_name="shop",
    )
    assert text == (
        "database_name: shop, schema_name: public, table_name: orders"
        ", column_name: total, data_type: numeric"
        ", column_description: Order total."
        ", sample_values: 1, 2"
    )


def test_column_text_drops_empty_optional_parts() -> None:
    text = build_column_text(
        column_name="c",
        column_description="",
        data_type="text",
        sample_values=[],
        table_name="t",
        schema_name="s",
        database_name="d",
    )
    assert text == (
        "database_name: d, schema_name: s, table_name: t"
        ", column_name: c, data_type: text"
    )


# ── Row shape ────────────────────────────────────────────────────────────────


def test_row_uses_the_auto_ontology_path_prefix() -> None:
    """The prefix is provenance only, but it must match the rest of Auto Ontology.

    Every other emit site in the codebase writes ``auto_ontology:``; a row builder that
    disagreed would make stored provenance depend on which code path ingested
    it.
    """
    row = build_embed_row(
        text="  t  ",
        node_id="abc",
        label=Labels.TABLE,
        name="n",
        schema_name="s",
        database_name="d",
    )
    assert row["path"] == "auto_ontology:abc"
    assert row["metadata"]["source_path"] == "auto_ontology:abc"
    assert row["text"] == "t"
    assert row["page_number"] == -1


def test_row_falls_back_when_node_id_is_missing() -> None:
    for missing in (None, ""):
        row = build_embed_row(
            text="t",
            node_id=missing,
            label=Labels.COLUMN,
            name="n",
            schema_name="s",
            database_name="d",
        )
        assert row["path"] == "auto_ontology:unknown"


def test_identifiers_are_duplicated_into_content_metadata() -> None:
    """The nesting is load-bearing: only content_metadata survives the VDB write."""
    row = build_embed_row(
        text="t",
        node_id="i",
        label=Labels.TABLE,
        name="n",
        schema_name="s",
        database_name="d",
    )
    meta = row["metadata"]
    nested = meta["content_metadata"]
    for key in ("id", "label", "name", "source_path", "schema_name", "database_name"):
        assert meta[key] == nested[key]
    assert nested is not meta, "content_metadata must be a copy, not an alias"
