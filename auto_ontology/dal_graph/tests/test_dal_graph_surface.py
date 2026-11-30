# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The relate modules have their RonDB counterparts' surface.

A ported module has exactly the public functions and classes of its
counterpart, each with the same parameters: names, kinds and defaults. Type
hints are left out of the comparison, since the relate side has them where
the SQL side does not. A module whose SQL-typed functions have no counterpart
(zone scoping, zones, owners, search) has a subset of its counterpart's, each
the same; one that splits a function for its callers (the reset's graph and
vector halves) has its counterpart's and the additions listed in
:data:`ADDED`.
"""

from __future__ import annotations

import importlib
import inspect
from typing import Any

import pytest

from auto_ontology.dal.tests.test_dal_surface import _public_surface

#: ``dal_graph`` module to its counterpart.
PORTED = {
    "datasources": "auto_ontology.dal.datasources",
    "catalog.write": "auto_ontology.catalog.write",
    "catalog.store.db": "auto_ontology.catalog.store.db",
    "catalog.store.indexes": "auto_ontology.catalog.store.indexes",
    "catalog.store.queries": "auto_ontology.catalog.store.queries",
    "catalog.store.registry": "auto_ontology.catalog.store.registry",
    "catalog.store.rows": "auto_ontology.catalog.store.rows",
    "catalog.store.schemas": "auto_ontology.catalog.store.schemas",
    "groups": "auto_ontology.dal.groups",
    "pii": "auto_ontology.dal.pii",
    "rules": "auto_ontology.dal.rules",
    "terms": "auto_ontology.dal.terms",
    "attributes": "auto_ontology.dal.attributes",
    "candidates": "auto_ontology.dal.candidates",
    "sql_attributes": "auto_ontology.dal.sql_attributes",
    "custom_analyses": "auto_ontology.dal.custom_analyses",
    "pql_analyses": "auto_ontology.dal.pql_analyses",
    "tags": "auto_ontology.dal.tags",
    "model_interchange": "auto_ontology.dal.model_interchange",
    "reset": "auto_ontology.dal.reset",
    "exploration": "auto_ontology.dal.exploration",
    "connections": "auto_ontology.dal.connections",
    "entity_columns": "auto_ontology.dal.entity_columns",
}
#: Public functions a ported module adds to its counterpart's surface. The
#: reset's graph and vector halves, apart so a job can publish between them.
ADDED = {
    "reset": {
        "delete_all_graph",
        "delete_all_vectors",
        "delete_data_graph",
        "delete_data_vectors",
        "delete_semantic_graph",
        "delete_semantic_vectors",
    },
}
PARTIAL = {
    "users": "auto_ontology.dal.users",
    "zones": "auto_ontology.dal.zones",
    "owners": "auto_ontology.dal.owners",
    # All but attribute_family_prefix, which returns a SQL subquery.
    "term_families": "auto_ontology.dal.term_families",
    # The acronyms of settings; configurations and prompts stay in RonDB.
    "acronyms": "auto_ontology.dal.settings",
    # All but matching_id_selects, which returns SQL statements (plan D18).
    "search": "auto_ontology.dal.search",
}


def _parameters(obj: Any) -> Any:
    if inspect.isclass(obj):
        return "class"
    return [
        (p.name, p.kind, p.default) for p in inspect.signature(obj).parameters.values()
    ]


def _surface(module: str) -> dict[str, Any]:
    found = importlib.import_module(module)
    return {
        name: _parameters(getattr(found, name))
        for name in _public_surface(found)
        # Re-exported from the shared, storage-agnostic module on both sides.
        if getattr(getattr(found, name), "__module__", "")
        not in {"auto_ontology.catalog.diff", "auto_ontology.catalog.query_stats"}
    }


@pytest.mark.parametrize("module", sorted(PORTED))
def test_a_ported_module_has_its_counterparts_surface(module: str) -> None:
    ported = _surface(f"auto_ontology.dal_graph.{module}")
    original = _surface(PORTED[module])
    added = ADDED.get(module, set())
    assert added <= set(ported)
    ported = {name: found for name, found in ported.items() if name not in added}
    assert sorted(ported) == sorted(original)
    changed = {
        name: (original[name], ported[name])
        for name in original
        if original[name] != ported[name]
    }
    assert not changed


@pytest.mark.parametrize("module", sorted(PARTIAL))
def test_a_partly_ported_module_has_part_of_its_counterparts_surface(
    module: str,
) -> None:
    ported = _surface(f"auto_ontology.dal_graph.{module}")
    original = _surface(PARTIAL[module])
    assert ported, module
    assert set(ported) <= set(original)
    assert {name: original[name] for name in ported} == ported


def test_the_datasources_port_has_all_37_functions() -> None:
    assert len(_surface("auto_ontology.dal_graph.datasources")) == 37
