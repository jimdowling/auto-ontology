# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SQL-only: the RonDB link table of the NAMES links, deleted at the move
(S9), when ``column__names`` leaves the schema for the graph's ``NAMES``
relationship."""

from __future__ import annotations

import pytest

from auto_ontology._dal_switch import graph_mode

if graph_mode():
    pytest.skip("SQL-only: the RonDB column__names table", allow_module_level=True)

from auto_ontology.dal import migrations  # noqa: E402
from auto_ontology.dal import schema as s  # noqa: E402


def test_the_table_is_created_by_its_own_step() -> None:
    by_id = {step.id: step for step in migrations.steps()}
    create = by_id["create:column__names"]
    assert create.table == s.column__names.name
    assert "PRIMARY KEY (column_id, term_id)" in create.sql
    assert "ON DELETE CASCADE" in create.sql
    assert "INDEX `ix_column__names_term_id` (`term_id`)" in create.sql
