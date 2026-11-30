# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SQL-only tests of ``dal.attributes``: how many statements its join-hop
search sends to RonDB. Deleted at the move (switch design, S9) with the SQL
module; the relate port's reads are timed in ``dal_graph/tests``.
"""

from __future__ import annotations

import pytest

from auto_ontology._dal_switch import graph_mode

if graph_mode():
    pytest.skip("SQL-only: counts RonDB statements", allow_module_level=True)

from auto_ontology.dal import attributes as a  # noqa: E402
from auto_ontology.dal.tests.builders import Ontology  # noqa: E402
from auto_ontology.dal.tests.test_attributes import World  # noqa: E402


@pytest.fixture
def world(ontology: Ontology) -> World:
    return World(ontology)


def test_find_table_join_hops_queries_once_regardless_of_fan_out(world) -> None:
    """The property that separates this from a recursive CTE.

    A hub attribute referenced by many columns creates many distinct routes to
    the same table. The whole database's semantic edges are fetched in one
    query and walked in memory from there, so the query count never grows
    with the number of routes through the hub, of which there are 8 here --
    unlike a per-path traversal, which would re-expand the hub once per route.
    """
    world.table("hub", pk=["id"])
    world.column("hub", "id")
    world.attribute("hub-id", owner="hub.id")
    for i in range(8):
        world.table(f"spoke{i}")
        world.column(f"spoke{i}", "hub_id")
        world.references(f"spoke{i}.hub_id", "hub-id")
    world.table("island")
    world.column("island", "x")

    calls = 0
    original = a.store

    def counting_store():
        nonlocal calls
        calls += 1
        return original()

    a.store = counting_store
    try:
        a._find_table_join_hops(
            world.tables["spoke0"], world.tables["island"], world.databases["shopdb"]
        )
    finally:
        a.store = original

    assert calls == 1
