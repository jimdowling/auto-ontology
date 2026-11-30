# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The text of a Table's and a Column's vector, and the row it is embedded as.

This is the text that gets embedded and vector-searched, so the templates
below are effectively part of the retrieval contract: changing them changes
every stored embedding, and bumps the renderer version of the kind
(:mod:`auto_ontology.vectors.render`), so the next reconciliation embeds
them again.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

__all__ = [
    "build_column_text",
    "build_embed_row",
    "build_table_text",
]


# ── Text templates ───────────────────────────────────────────────────────────


def build_table_text(
    *,
    table_name: str,
    table_description: str,
    columns: list[Any],
    schema_name: str,
    database_name: str,
) -> str:
    """Build the embedding text for a table.

    Returns just the text string; the caller is responsible for wrapping it
    in an embed-row dict via :func:`build_embed_row`.
    """
    text = (
        f"database_name: {database_name}"
        f", schema_name: {schema_name}"
        f", table_name: {table_name}"
    )
    if table_description:
        text += f", table_description: {table_description}"

    column_pieces: list[str] = []
    for column in columns:
        column_name = column.get("column_name", "")
        data_type = "" if pd.isna(v := column.get("data_type")) else str(v).strip()
        piece = f"{{name: {column_name}, data_type: {data_type}"

        column_description = (
            "" if pd.isna(v := column.get("description")) else str(v).strip()
        )
        if column_description:
            piece += f", description: {column_description}"
        piece += "}"
        column_pieces.append(piece)

    text += f", columns: {','.join(column_pieces)}"
    return text


def build_column_text(
    *,
    column_name: str,
    column_description: str,
    data_type: str,
    sample_values: list[Any],
    table_name: str,
    schema_name: str,
    database_name: str,
) -> str:
    """Build the embedding text for a column.

    Returns just the text string; the caller is responsible for wrapping it
    in an embed-row dict via :func:`build_embed_row`.
    """
    text = (
        f"database_name: {database_name}"
        f", schema_name: {schema_name}"
        f", table_name: {table_name}"
        f", column_name: {column_name}"
        f", data_type: {data_type}"
    )
    if column_description:
        text += f", column_description: {column_description}"
    if len(sample_values) > 0:
        text += f", sample_values: {', '.join(str(x) for x in sample_values)}"
    return text


def build_embed_row(
    *,
    text: str,
    node_id: str | None,
    label: str,
    name: str,
    schema_name: str,
    database_name: str | None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Wrap embedding *text* in the row shape the embed → VDB path expects.

    *extra* adds label-specific identifiers alongside the common ones -- a
    conversation turn carries the transcript and position that let retrieval
    widen a hit to its neighbours, which no tabular row needs. They go into
    both copies of the metadata, so a consumer reading either sees the same
    fields.
    """
    path = f"auto_ontology:{node_id}" if node_id else "auto_ontology:unknown"
    # Retrieval reads the top-level copies: the store keeps the whole metadata
    # dict. The copies under content_metadata are kept so rows written now look
    # like the ones already stored.
    fields = {
        "id": node_id,
        "label": label,
        "name": name,
        "source_path": path,
        "schema_name": schema_name,
        "database_name": database_name,
        **(extra or {}),
    }
    return {
        "text": text.strip(),
        "path": path,
        "page_number": -1,
        "metadata": {
            **fields,
            "content_metadata": dict(fields),
        },
    }
