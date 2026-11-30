# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SQL-only: ``search.matching_id_selects``, which returns unexecuted SQL
statements and has no counterpart on the graph, where ``matching_ids`` answers
with ids (plan D18). Deleted with the function at the move (S9).
"""

from __future__ import annotations

import pytest

from auto_ontology._dal_switch import graph_mode

if graph_mode():
    pytest.skip(
        "SQL-only: matching_id_selects returns SQL statements",
        allow_module_level=True,
    )

from auto_ontology.dal import search  # noqa: E402

ALL_TYPES = set(search.SEARCH_OBJECT_TYPES)


def test_a_query_that_matches_nothing_builds_no_statements() -> None:
    """Read by a caller syncing labels as "this rule matches nothing", which is
    a legitimate state for a standing rule."""
    assert search.matching_id_selects([], ALL_TYPES, include_description=False) == {}
    assert search.matching_id_selects(["x"], set(), include_description=False) == {}
