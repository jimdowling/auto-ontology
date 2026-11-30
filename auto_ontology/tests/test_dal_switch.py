# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``AUTO_ONTOLOGY_DAL`` decides which data-access modules a process imports
under the names of ``auto_ontology.dal``.

Each case runs in a process of its own: the switch is installed when
``auto_ontology`` is first imported.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from auto_ontology import _dal_switch

_ROOT = Path(__file__).resolve().parents[2]

_PROBE = """
import importlib, json
from auto_ontology import _dal_switch

found = {}
for counterpart in sorted({**_dal_switch.aliases(),
                           **{c: c for c in _dal_switch.SPLIT.values()}}):
    module = importlib.import_module(counterpart)
    parent, _, child = counterpart.rpartition(".")
    found[counterpart] = {
        "name": module.__name__,
        "spec": module.__spec__.name,
        "parent_attribute": getattr(importlib.import_module(parent), child).__name__,
    }

from auto_ontology.dal import settings
from auto_ontology.dal import tags
from unittest import mock

with mock.patch("auto_ontology.dal.terms.fetch_term_synonyms") as patched:
    import auto_ontology.dal_graph.terms as graph_terms
    patch_reaches_graph = graph_terms.fetch_term_synonyms is patched

print(json.dumps({
    "graph_mode": _dal_switch.graph_mode(),
    "modules": found,
    "acronyms": settings.list_acronyms.__module__,
    "configuration": settings.get_configuration.__module__,
    "sql_typed": hasattr(tags, "apply_labels_now_matched"),
    "patch_reaches_graph": patch_reaches_graph,
}))
"""


def _probe(dal: str | None) -> dict[str, Any]:
    environment = {
        key: value for key, value in os.environ.items() if key != _dal_switch.VARIABLE
    }
    if dal is not None:
        environment[_dal_switch.VARIABLE] = dal
    done = subprocess.run(
        [sys.executable, "-c", _PROBE],
        cwd=_ROOT,
        env=environment,
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout.strip().splitlines()[-1])


def test_graph_mode_imports_each_ported_module_under_its_counterparts_name() -> None:
    found = _probe("graph")

    assert found["graph_mode"] is True
    for counterpart, graph_module in _dal_switch.aliases().items():
        # The same module object, under its own name and spec, and as the
        # attribute of the counterpart's package.
        assert found["modules"][counterpart] == {
            "name": graph_module,
            "spec": graph_module,
            "parent_attribute": graph_module,
        }
    assert found["acronyms"] == "auto_ontology.dal_graph.acronyms"
    assert found["configuration"] == "auto_ontology.dal.settings"
    assert found["sql_typed"] is False
    assert found["patch_reaches_graph"] is True


@pytest.mark.parametrize("dal", [None, "sql"])
def test_sql_mode_changes_nothing(dal: str | None) -> None:
    found = _probe(dal)

    assert found["graph_mode"] is False
    assert all(
        names
        == {"name": counterpart, "spec": counterpart, "parent_attribute": counterpart}
        for counterpart, names in found["modules"].items()
    )
    assert found["acronyms"] == "auto_ontology.dal.settings"
    assert found["sql_typed"] is True
    assert found["patch_reaches_graph"] is False


def test_a_misspelt_mode_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(_dal_switch.VARIABLE, "Graph")
    with pytest.raises(ValueError, match="'graph' or 'sql'"):
        _dal_switch.graph_mode()


def test_every_switched_module_and_its_counterpart_exist() -> None:
    package = _ROOT / "auto_ontology"
    for module, counterpart in (
        *_dal_switch.PORTED.items(),
        *_dal_switch.PARTIAL.items(),
        *_dal_switch.SPLIT.items(),
    ):
        graph_file = package / "dal_graph" / f"{module.replace('.', '/')}.py"
        counterpart_file = _ROOT / f"{counterpart.replace('.', '/')}.py"
        assert graph_file.is_file(), module
        assert counterpart_file.is_file(), counterpart
