# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``AUTO_ONTOLOGY_DAL=graph``: the data-access layer on relate, under the
names of the one on RonDB, until the switch moves the modules (switch design,
section 2). Deleted with the move.

With the variable set to ``graph``, importing ``auto_ontology.dal.<module>``,
``auto_ontology.catalog.store.<module>`` or ``auto_ontology.catalog.write``
gives the ported module of :mod:`auto_ontology.dal_graph` instead, the same
module object, so that callers, ``mock.patch`` targets and the goldens reach
the graph without changing an import. Unset or ``sql``, nothing changes.

The mapping is the ported modules' list, which the surface test
(``dal_graph/tests/test_dal_graph_surface.py``) checks: a port that lands adds
one line to :data:`PORTED`. Three kinds:

  PORTED   the graph module has its counterpart's whole surface, and replaces
           it
  PARTIAL  the graph module lacks only functions whose arguments or results
           are SQL (plan D18), and replaces its counterpart all the same: the
           switch deletes those functions or ports them under a new contract,
           so a caller of one fails in graph mode, with an ``AttributeError``
           or an ``ImportError`` that names the graph module, and never
           reads RonDB tables that graph mode no longer fills
  SPLIT    the graph module holds part of a module whose rest stays on RonDB
           by design (the acronyms of ``settings``, whose configurations and
           prompts are operational): the counterpart is loaded as it is, and
           the graph module's functions and classes replace its own of the
           same name
"""

from __future__ import annotations

import importlib
import importlib.abc
import importlib.machinery
import inspect
import os
import sys
from collections.abc import Sequence
from importlib.machinery import ModuleSpec
from types import ModuleType

VARIABLE = "AUTO_ONTOLOGY_DAL"
GRAPH = "graph"
SQL = "sql"

#: ``dal_graph`` module to its counterpart, for each kind of the module
#: docstring.
PORTED: dict[str, str] = {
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
PARTIAL: dict[str, str] = {
    # matching_id_selects returns SQL statements; its callers use
    # matching_ids (plan D18).
    "search": "auto_ontology.dal.search",
    # resolve_table_filter returns a SQL predicate.
    "users": "auto_ontology.dal.users",
    # zone_covers_table returns a SQL predicate.
    "zones": "auto_ontology.dal.zones",
    # current_owner and assign_owner take SQL tables; nothing calls them.
    "owners": "auto_ontology.dal.owners",
    # attribute_family_prefix returns a SQL subquery.
    "term_families": "auto_ontology.dal.term_families",
}
SPLIT: dict[str, str] = {
    "acronyms": "auto_ontology.dal.settings",
}


def graph_mode() -> bool:
    """Whether this process runs the data-access layer on relate.

    Raises ``ValueError`` when ``AUTO_ONTOLOGY_DAL`` is neither ``graph`` nor
    ``sql``, so that a misspelt value never runs the other leg silently.
    """
    value = os.environ.get(VARIABLE, SQL)
    if value not in (GRAPH, SQL):
        raise ValueError(f"{VARIABLE} is {value!r}: {GRAPH!r} or {SQL!r}")
    return value == GRAPH


def _graph_name(module: str) -> str:
    return f"auto_ontology.dal_graph.{module}"


def aliases() -> dict[str, str]:
    """Counterpart to the graph module that replaces it, for PORTED and
    PARTIAL."""
    return {
        counterpart: _graph_name(module)
        for module, counterpart in (*PORTED.items(), *PARTIAL.items())
    }


def _defined(module: ModuleType) -> dict[str, object]:
    return {
        name: value
        for name, value in vars(module).items()
        if not name.startswith("_")
        and (inspect.isfunction(value) or inspect.isclass(value))
        and value.__module__ == module.__name__
    }


class _Alias(importlib.abc.Loader):
    """Loads a counterpart as the graph module it is mapped to."""

    def __init__(self, target: str) -> None:
        self._target = target
        self._spec: ModuleSpec | None = None

    def create_module(self, spec: ModuleSpec) -> ModuleType:
        module = importlib.import_module(self._target)
        self._spec = module.__spec__
        return module

    def exec_module(self, module: ModuleType) -> None:
        # The graph module ran when it was imported. The import system gave
        # it the counterpart's spec, which a reload would then load.
        module.__spec__ = self._spec


class _Overlay(importlib.abc.Loader):
    """Loads a SPLIT counterpart, then puts the graph module's functions and
    classes over its own."""

    def __init__(self, loader: importlib.abc.Loader, ported: str) -> None:
        self._loader = loader
        self._ported = ported

    def create_module(self, spec: ModuleSpec) -> ModuleType | None:
        return self._loader.create_module(spec)

    def exec_module(self, module: ModuleType) -> None:
        self._loader.exec_module(module)
        for name, value in _defined(importlib.import_module(self._ported)).items():
            setattr(module, name, value)


class _Finder(importlib.abc.MetaPathFinder):
    def __init__(self) -> None:
        self._aliases = aliases()
        self._split = {
            counterpart: _graph_name(module) for module, counterpart in SPLIT.items()
        }

    def find_spec(
        self,
        fullname: str,
        path: Sequence[str] | None,
        target: ModuleType | None = None,
    ) -> ModuleSpec | None:
        if fullname in self._aliases:
            return importlib.machinery.ModuleSpec(
                fullname, _Alias(self._aliases[fullname])
            )
        if fullname in self._split:
            spec = importlib.machinery.PathFinder.find_spec(fullname, path)
            if spec is None or spec.loader is None:
                return None
            spec.loader = _Overlay(spec.loader, self._split[fullname])
            return spec
        return None


def install() -> bool:
    """Install the finder when :func:`graph_mode` says so; returns whether it
    is installed. Has to run before any mapped module is imported, which
    ``auto_ontology/__init__.py`` makes sure of. Safe to call again."""
    if not graph_mode():
        return False
    if not any(isinstance(finder, _Finder) for finder in sys.meta_path):
        sys.meta_path.insert(0, _Finder())
    return True
