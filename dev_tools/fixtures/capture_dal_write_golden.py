# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The write golden's oracle and the differences the relate store makes from
it on purpose.

``dal_writes.json`` is what every DAL write left in the store when the
scenario in ``dev_tools/fixtures/write_golden/scenario.py`` was recorded on
RonDB, twice and identically, before the ontology moved to the relate store;
the replay test (``auto_ontology/dal/tests/test_golden_writes.py``) compares
the relate store with it. It has no recorder since: RonDB, the reference it
was recorded on, holds no ontology. A difference the relate store makes on
purpose is an entry of ``dal_writes_graph_accepted.json`` with the named case
that pins it, never an edit of the oracle.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


GOLDEN_DIR = (
    Path(__file__).resolve().parents[2] / "auto_ontology" / "dal" / "tests" / "golden"
)
ORACLE = GOLDEN_DIR / "dal_writes.json"
#: Where the relate store differs from the oracle on purpose: by step name,
#: the parts of the step's record relate gives instead (``record``), the named
#: case in ``auto_ontology/dal/tests`` that pins the difference
#: (``pinned_by``) and why (``why``).
GRAPH_ACCEPTED = GOLDEN_DIR / "dal_writes_graph_accepted.json"


def load_oracle() -> dict[str, Any]:
    """The recorded oracle, or an empty one when it has not been recorded."""
    if not ORACLE.is_file():
        return {"meta": {}, "initial": {}, "steps": []}
    return json.loads(ORACLE.read_text())


def load_graph_accepted() -> dict[str, dict[str, Any]]:
    """The accepted differences of the relate store (:data:`GRAPH_ACCEPTED`)."""
    return json.loads(GRAPH_ACCEPTED.read_text())
