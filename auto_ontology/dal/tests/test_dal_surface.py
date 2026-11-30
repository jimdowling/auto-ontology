# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Freeze the DAL's public function surface.

``auto_ontology.dal`` is consumed by ``auto_ontology.semantic``, ``auto_ontology.retrieval``, eleven routers
and the frontend. The likeliest way to break one of them is not a broken query
but a function quietly changed with a renamed keyword or a dropped pass-through
argument — which type checks fine and fails at runtime for one caller.

This snapshots every public callable each DAL module defines, with its
signature, and fails when the two disagree.

**Functions only, deliberately.** Module-level constants are not frozen.

Regenerate after an *intentional* signature change::

    uv run python -m auto_ontology.dal.tests.test_dal_surface

The snapshot is still RonDB's surface, compared with the changes listed in
:data:`EXPECTED_CHANGES` applied (plan D18, part 1). Nothing else may differ.
"""

from __future__ import annotations

import importlib
import inspect
import json
import pkgutil
import re
from pathlib import Path
from typing import Any

import pytest

import auto_ontology.dal

SNAPSHOT = Path(__file__).with_name("dal_surface.json")


def _dal_modules() -> list[str]:
    """Every domain module directly under ``auto_ontology.dal``.

    Packages are skipped, which covers ``tests``. ``auto_ontology.dal`` itself is not a
    module here, so ``close_store`` is out of scope: it is a lifecycle hook, not
    a data function.
    """
    return sorted(
        m.name for m in pkgutil.iter_modules(auto_ontology.dal.__path__) if not m.ispkg
    )


def _describe(obj: Any) -> str:
    """How ``obj`` presents itself to a caller.

    Classes are recorded by their bases rather than a signature: the DAL's
    public classes are exceptions and dataclasses, and what a caller depends on
    is ``except UnknownDatabaseIdsError`` still catching the same thing. Some —
    exceptions defined with no body — have no introspectable signature at all.
    """
    if inspect.isclass(obj):
        bases = ", ".join(base.__name__ for base in obj.__bases__)
        return f"class({bases})"
    try:
        return _stable(str(inspect.signature(obj)))
    except (ValueError, TypeError):  # C-implemented or otherwise opaque
        return "callable(?)"


#: ``<... object at 0x7f...>``, ``<function new_id at 0x7f...>`` — a default
#: argument without its own ``__repr__`` renders its address, which differs
#: every process. A snapshot containing one can never match itself, so the
#: address is normalised away and the name kept. ``sql_fragments`` defaults to a
#: ``Table``, whose repr is full of these.
_ADDRESS = re.compile(r" at 0x[0-9a-f]+")


def _stable(signature: str) -> str:
    return _ADDRESS.sub("", signature)


#: How the surface departs from the snapshot, by module and function: the
#: signature it has now, or ``None`` for a function it no longer has.
EXPECTED_CHANGES: dict[str, dict[str, str | None]] = {
    # Functions whose arguments or results are SQL, deleted at the switch
    # (plan D18). matching_id_selects is replaced for its callers by
    # matching_ids, which both stores have; current_owner and assign_owner
    # have no caller.
    "owners": {"assign_owner": None, "current_owner": None},
    "search": {"matching_id_selects": None},
    "term_families": {"attribute_family_prefix": None},
    "users": {"resolve_table_filter": None},
    "zones": {"zone_covers_table": None},
    # The reset's graph and vector halves, apart so that a job can publish
    # between them (switch design, section 3.6).
    "reset": {
        "delete_all_graph": "(database_name: 'str | None' = None) -> 'None'",
        "delete_all_vectors": "(database_name: 'str | None' = None) -> 'ResetResult'",
        "delete_data_graph": "(database_name: 'str | None' = None) -> 'int'",
        "delete_data_vectors": "(database_name: 'str | None' = None) -> 'int'",
        "delete_semantic_graph": "(database_name: 'str | None' = None) -> 'int'",
        "delete_semantic_vectors": "(database_name: 'str | None' = None) -> 'int'",
    },
}


def _public_surface(module: Any) -> dict[str, str]:
    """Public callables *defined in* ``module``, mapped to their shape.

    The ``__module__`` check drops re-exports — helpers imported into a module
    are not part of that module's own contract.
    """
    exported = set(getattr(module, "__all__", ()) or ())
    return {
        name: _describe(obj)
        for name, obj in vars(module).items()
        if not name.startswith("_")
        and callable(obj)
        and (
            getattr(obj, "__module__", None) == module.__name__
            # A module may deliberately re-export something defined elsewhere
            # (``exploration.fetch_table_zones_map`` lives in ``zones``). Those
            # are part of its contract, and __module__ points at the definition,
            # so ``__all__`` is what makes them visible here.
            or name in exported
        )
    }


def capture() -> dict[str, dict[str, str]]:
    """The current surface of every DAL module."""
    return {
        name: _public_surface(importlib.import_module(f"auto_ontology.dal.{name}"))
        for name in _dal_modules()
    }


def _load_snapshot() -> dict[str, dict[str, str]]:
    """The snapshot, with :data:`EXPECTED_CHANGES` applied."""
    snapshot = json.loads(SNAPSHOT.read_text())
    for module_name, changes in EXPECTED_CHANGES.items():
        for name, signature in changes.items():
            if signature is None:
                snapshot[module_name].pop(name, None)
            else:
                snapshot[module_name][name] = signature
    return snapshot


@pytest.mark.parametrize("module_name", _dal_modules())
def test_module_surface_is_unchanged(module_name: str) -> None:
    """Each module still exposes exactly the functions it did, unchanged."""
    expected = _load_snapshot()
    assert module_name in expected, (
        f"auto_ontology.dal.{module_name} is new. Regenerate the snapshot and record why "
        f"uv run python -m auto_ontology.dal.tests.test_dal_surface"
    )

    actual = _public_surface(
        importlib.import_module(f"auto_ontology.dal.{module_name}")
    )
    frozen = expected[module_name]

    assert set(actual) - set(frozen) == set(), (
        f"auto_ontology.dal.{module_name} gained public functions. Adding to the DAL is "
        f"fine — regenerate the snapshot."
    )
    assert set(frozen) - set(actual) == set(), (
        f"auto_ontology.dal.{module_name} lost public functions its consumers may call. "
        f"If the removal is intentional, regenerate the snapshot."
    )

    changed = {
        name: f"{frozen[name]} -> {actual[name]}"
        for name in frozen
        if frozen[name] != actual[name]
    }
    assert not changed, (
        f"auto_ontology.dal.{module_name} signatures changed. A renamed keyword or a "
        f"dropped argument breaks callers silently: {changed}"
    )


def test_no_module_disappeared() -> None:
    """A whole domain going missing should fail loudly, not vacuously pass."""
    assert set(_load_snapshot()) == set(_dal_modules())


@pytest.mark.parametrize("module_name", sorted(EXPECTED_CHANGES))
def test_an_expected_change_changes_the_snapshot(module_name: str) -> None:
    """A removal names a function the snapshot has, an addition one it lacks:
    an entry that changes nothing is stale."""
    frozen = json.loads(SNAPSHOT.read_text())[module_name]
    for name, signature in EXPECTED_CHANGES[module_name].items():
        assert (name in frozen) == (signature is None), f"{module_name}.{name}"


def test_snapshot_is_not_empty() -> None:
    """Guard against a regeneration that captured nothing."""
    snapshot = _load_snapshot()
    assert sum(len(fns) for fns in snapshot.values()) > 100


if __name__ == "__main__":
    SNAPSHOT.write_text(json.dumps(capture(), indent=2, sort_keys=True) + "\n")
    surface = capture()
    print(
        f"Wrote {SNAPSHOT.relative_to(Path.cwd())}: "
        f"{len(surface)} modules, {sum(len(f) for f in surface.values())} functions"
    )
