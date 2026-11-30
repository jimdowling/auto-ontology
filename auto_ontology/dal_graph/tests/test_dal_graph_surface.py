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

The modules are the ones ``AUTO_ONTOLOGY_DAL=graph`` puts in their
counterparts' place (:mod:`auto_ontology._dal_switch`), so a module is
checked here exactly when it is switched.
"""

from __future__ import annotations

import importlib
import inspect
from typing import Any

import pytest

from auto_ontology._dal_switch import PARTIAL, PORTED, SPLIT
from auto_ontology.dal.tests.test_dal_surface import _public_surface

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


@pytest.mark.parametrize("module", sorted({**PARTIAL, **SPLIT}))
def test_a_partly_ported_module_has_part_of_its_counterparts_surface(
    module: str,
) -> None:
    ported = _surface(f"auto_ontology.dal_graph.{module}")
    original = _surface({**PARTIAL, **SPLIT}[module])
    assert ported, module
    assert set(ported) <= set(original)
    assert {name: original[name] for name in ported} == ported


def test_the_datasources_port_has_all_37_functions() -> None:
    assert len(_surface("auto_ontology.dal_graph.datasources")) == 37
