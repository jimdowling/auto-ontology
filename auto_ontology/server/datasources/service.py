# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Catalog datasource queries, and the catalog edit with its vectors refresh.

All direct store access lives in auto_ontology/dal/datasources.py.
"""

from __future__ import annotations

import logging
from typing import Any

from auto_ontology.catalog.constants import Labels
from auto_ontology.dal.datasources import (
    count_columns_for_table,
    fetch_parent_table_id_for_column,
    fetch_columns_for_table,
    fetch_databases,
    fetch_node_properties_by_id,
    fetch_schemas_for_database,
    fetch_tables_for_schema,
    patch_catalog_node,
)
from auto_ontology.server import graph_binding
from auto_ontology.utils.column_types import sample_values_edit_error
from auto_ontology.utils.sample_values import stringify_sample_values
from auto_ontology.vectors import bound as bound_vectors
from auto_ontology.vectors import render

logger = logging.getLogger(__name__)

__all__ = [
    "count_columns_for_table",
    "fetch_databases",
    "fetch_schemas_for_database",
    "fetch_tables_for_schema",
    "fetch_columns_for_table",
    "fetch_parent_table_id_for_column",
    "update_node_properties",
]


def update_node_properties(
    node_id: str,
    properties: dict[str, Any],
) -> dict[str, Any] | None:
    """Update properties on any catalog node matched by ``id``.

    Returns ``{id, ...updated_fields}``. When the patch touches fields that
    feed retrieval text (``Table``/``Column`` description or column
    ``sample_values``), the vectors that read them are refreshed once the
    write is accepted (:func:`~auto_ontology.server.graph_binding.after_commit`).

    Raises ``ValueError`` when the patch would put sample values on a column
    whose declared SQL type cannot hold hand-written text; both routes that
    edit sample values (the catalog column patch and the Term column-attribute
    patch) come through here, and both answer 422 with the message.
    """
    if not properties:
        return None

    if "sample_values" in properties:
        _reject_uneditable_sample_values(node_id)

    patched = patch_catalog_node(node_id, properties)
    if not patched:
        return None

    node_props = patched["props"]
    result = {"id": patched["id"], **{k: node_props.get(k) for k in properties}}
    if "sample_values" in result:
        # Read back from storage, so it is JSON text at this point while the
        # response model is a string list.
        result["sample_values"] = stringify_sample_values(result["sample_values"])

    label = patched["label"]
    if label in (Labels.TABLE, Labels.COLUMN) and (
        "description" in properties or "sample_values" in properties
    ):
        kind = render.TABLE if label == Labels.TABLE else render.COLUMN
        graph_binding.after_commit(lambda: _refresh_vectors({kind: [node_id]}))

    return result


def _refresh_vectors(ids: dict[str, list[str]]) -> None:
    try:
        bound_vectors.refresh(ids, dependents=True)
    except Exception:
        logger.warning("Failed to refresh the vectors of %r", ids, exc_info=True)


def _reject_uneditable_sample_values(node_id: str) -> None:
    """Raise ``ValueError`` when this column's samples are not text-editable.

    Checked before the write, so a rejected patch leaves the node as it was.
    The client leaves such a sample list read-only to begin with (see
    ``sampleValuesEditable``), which makes this the guard for everything that
    reaches the API another way.

    A node that is no Column is left alone: ``sample_values`` is a Column
    property, and there is no declared type elsewhere to check against.
    """
    props = fetch_node_properties_by_id(node_id, Labels.COLUMN)
    if props is None:
        return
    error = sample_values_edit_error(props.get("data_type"))
    if error is not None:
        raise ValueError(error)
