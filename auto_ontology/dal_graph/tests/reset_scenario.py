# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The reset's scenario: what its differential test runs on both stores.

On the two fixture catalogs and the semantic layer :data:`.layers.SETUP`
builds, the resets run as the reset job and the source routes drive them:
the semantic layer of a database that does not exist, of chinook, which
leaves the Term, the SqlAttribute and the CustomAnalysis pagila shares; then
chinook's catalog, which sweeps the statements nothing references any more;
chinook ingested again; everything of pagila; everything of a database a
source added and nothing ingested into; everything of a database that does
not exist; and last everything, which RonDB undoes once the graph has
been read, since its test database is shared.
"""

from __future__ import annotations

from typing import Any

from auto_ontology.dal_graph.tests import catalog_scenario
from auto_ontology.dal_graph.tests.layers import (
    COPY,
    SETUP,
    LayersImplementation,
    steps,
)
from auto_ontology.dal_graph.tests.catalog_scenario import CHINOOK, PAGILA, Names

NOWHERE = "f no such database"

_RESETS, _step = steps()


@_step("reset.semantic_layer.unknown_database")
def _(impl: LayersImplementation, names: Names, data: dict[str, Any]) -> Any:
    return impl.reset.delete_semantic_layer(NOWHERE)


@_step("reset.semantic_layer.chinook")
def _(impl: LayersImplementation, names: Names, data: dict[str, Any]) -> Any:
    return impl.reset.delete_semantic_layer(CHINOOK)


@_step("reset.data_layer.chinook")
def _(impl: LayersImplementation, names: Names, data: dict[str, Any]) -> Any:
    return impl.reset.delete_data_layer(CHINOOK)


@_step("ingest.chinook.again")
def _(impl: LayersImplementation, names: Names, data: dict[str, Any]) -> Any:
    return catalog_scenario._ingest(impl.base, data[CHINOOK])


@_step("reset.everything.pagila")
def _(impl: LayersImplementation, names: Names, data: dict[str, Any]) -> Any:
    return impl.reset.delete_all_data(PAGILA)


@_step("source.database_not_ingested_yet")
def _(impl: LayersImplementation, names: Names, data: dict[str, Any]) -> Any:
    import importlib

    prefix = "auto_ontology" if impl.name == "rondb" else "auto_ontology.dal_graph"
    rows = importlib.import_module(f"{prefix}.catalog.store.rows")
    return rows.upsert_row("Database", {"name": COPY}, {"name": COPY})


@_step("reset.everything.database_without_a_catalog")
def _(impl: LayersImplementation, names: Names, data: dict[str, Any]) -> Any:
    return impl.reset.delete_all_data(COPY)


@_step("reset.everything.unknown_database")
def _(impl: LayersImplementation, names: Names, data: dict[str, Any]) -> Any:
    return impl.reset.delete_all_data(NOWHERE)


@_step("reset.everything.every_database", undone=True)
def _(impl: LayersImplementation, names: Names, data: dict[str, Any]) -> Any:
    return impl.reset.delete_all_data(None)


STEPS = [*SETUP, *_RESETS]
