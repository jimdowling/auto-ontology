# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``store_column_sample_values``/``store_column_uniqueness``/``store_column_date_formats``.

All three are thin wrappers over ``_set_column_property``, which had no direct
test coverage of its own — only mocked out in ``auto_ontology/semantic/tests/test_visit_enter.py``,
which checks that profiling *calls* these with the right arguments, never that
the arguments actually land in the database the way each function's docstring
promises (JSON-encoding, bool coercion, skip-if-falsy).
"""

from __future__ import annotations

import json
import uuid

import pytest

from auto_ontology.dal import attributes as a
from auto_ontology.dal import datasources as d
from auto_ontology.dal.tests.builders import Ontology


class World:
    def __init__(self, ontology: Ontology) -> None:
        self.ontology = ontology
        self.prefix = ontology.prefix
        self.db = ontology.database(self.prefix)
        self.schema = ontology.schema(self.db, "public")
        self.tables: dict[str, str] = {}
        self.columns: dict[str, str] = {}

    def table(self, name: str, **properties) -> str:
        tid = self.ontology.table(self.schema, name, **properties)
        self.tables[name] = tid
        return tid

    def column(self, table: str, name: str, position: int = 1) -> str:
        cid = self.ontology.column(self.tables[table], name, ordinal_position=position)
        self.columns[f"{table}.{name}"] = cid
        return cid

    def distinct_values(self) -> dict[str, str | None]:
        """Each column's stored distinct values, by id. None of these columns
        has an attribute, so the work list of FK resolution reads them all."""
        return {
            row["id"]: row["distinct_values"]
            for row in a.find_unlinked_fk_columns(self.prefix)
        }


@pytest.fixture
def world(ontology: Ontology) -> World:
    return World(ontology)


def _row(column_id: str) -> dict:
    row = d.fetch_node_properties_by_id(column_id, "Column")
    assert row is not None
    return row


# --------------------------------------------------------------------------
# store_column_sample_values
# --------------------------------------------------------------------------


def test_store_column_sample_values_writes_json_encoded_lists(world) -> None:
    world.table("orders")
    world.column("orders", "status")

    d.store_column_sample_values(world.tables["orders"], {"status": ["open", "closed"]})

    row = _row(world.columns["orders.status"])
    assert json.loads(row["sample_values"]) == ["open", "closed"]


def test_store_column_sample_values_is_a_noop_for_empty_input(world) -> None:
    world.table("orders")
    world.column("orders", "status")

    d.store_column_sample_values(world.tables["orders"], {})

    assert _row(world.columns["orders.status"])["sample_values"] is None


# --------------------------------------------------------------------------
# store_column_uniqueness
# --------------------------------------------------------------------------


def test_store_column_uniqueness_writes_bool_flags(world) -> None:
    world.table("orders")
    world.column("orders", "id")
    world.column("orders", "status", position=2)

    d.store_column_uniqueness(world.tables["orders"], {"id": True, "status": False})

    assert _row(world.columns["orders.id"])["is_unique"] is True
    assert _row(world.columns["orders.status"])["is_unique"] is False


def test_store_column_uniqueness_coerces_truthy_values(world) -> None:
    """The docstring promises ``bool(flag)``, not "whatever truthy value was passed"."""
    world.table("orders")
    world.column("orders", "id")

    d.store_column_uniqueness(world.tables["orders"], {"id": 1})

    assert _row(world.columns["orders.id"])["is_unique"] is True


def test_store_column_distinct_ratios_writes_the_measured_share(world) -> None:
    world.table("orders")
    world.column("orders", "id")
    world.column("orders", "email", position=2)

    d.store_column_distinct_ratios(world.tables["orders"], {"id": 1, "email": 0.97})

    assert _row(world.columns["orders.id"])["distinct_ratio"] == 1.0
    assert _row(world.columns["orders.email"])["distinct_ratio"] == 0.97


def test_store_column_distinct_values_keeps_them_apart_from_samples(world) -> None:
    world.table("orders")
    world.column("orders", "id")
    orders = world.tables["orders"]
    d.store_column_sample_values(orders, {"id": [7, 3]})

    d.store_column_distinct_values(orders, {"id": [1, 2, 3]})

    column = world.columns["orders.id"]
    assert json.loads(world.distinct_values()[column]) == [1, 2, 3]
    assert json.loads(_row(column)["sample_values"]) == [7, 3]


def test_clear_column_values_nulls_only_the_named_columns(world) -> None:
    world.table("users")
    world.column("users", "email")
    world.column("users", "status", position=2)
    users = world.tables["users"]
    d.store_column_sample_values(users, {"email": ["a@b.c"], "status": ["open"]})
    d.store_column_distinct_values(users, {"email": ["a@b.c"], "status": ["open"]})
    d.store_column_uniqueness(users, {"email": True, "status": True})
    d.store_column_distinct_ratios(users, {"email": 1.0, "status": 1.0})
    d.store_column_date_formats(users, {"email": "YYYY-MM-DD", "status": "YYYY"})

    d.clear_column_values(users, ["email"])

    distinct = world.distinct_values()
    rows = {
        name: {
            **_row(world.columns[f"users.{name}"]),
            "distinct_values": distinct[world.columns[f"users.{name}"]],
        }
        for name in ("email", "status")
    }
    assert rows["email"]["sample_values"] is None
    assert rows["email"]["distinct_values"] is None
    assert rows["email"]["is_unique"] is None
    assert rows["email"]["distinct_ratio"] is None
    assert rows["email"]["format"] is None
    assert json.loads(rows["status"]["sample_values"]) == ["open"]
    assert json.loads(rows["status"]["distinct_values"]) == ["open"]
    assert rows["status"]["is_unique"] is True
    assert rows["status"]["distinct_ratio"] == 1.0
    assert rows["status"]["format"] == "YYYY"


def test_key_columns_count_only_fully_distinct_unique_columns(world) -> None:
    """A mostly-distinct column is unique for the semantic layer, but cannot
    prove a GROUP BY vacuous or a join 1:1 for the text-to-SQL validators."""
    world.table("orders")
    for position, name in enumerate(("id", "email", "legacy_code", "status"), 1):
        world.column("orders", name, position=position)
    orders = world.tables["orders"]
    d.store_column_uniqueness(
        orders, {"id": True, "email": True, "legacy_code": True, "status": False}
    )
    d.store_column_distinct_ratios(orders, {"id": 1.0, "email": 0.97, "status": 0.2})

    keys = d.find_table_key_columns("orders", world.prefix)

    assert sorted(keys["unique"]) == ["id", "legacy_code"]


def test_table_key_profile_keeps_the_columns_that_repeat(world: World) -> None:
    """The fanout check needs the measured repeats, not only the unique columns."""
    world.table("asn", pk=["ID"])
    for position, name in enumerate(("ID", "supplier_id", "note"), 1):
        world.column("asn", name, position=position)
    asn = world.tables["asn"]
    d.store_column_uniqueness(asn, {"ID": True, "supplier_id": False})
    d.store_column_distinct_ratios(asn, {"ID": 1.0, "supplier_id": 0.25})

    profile = d.fetch_table_key_profile(asn)

    assert profile == {
        "pk": ["id"],
        "columns": {
            "id": (True, 1.0),
            "supplier_id": (False, 0.25),
            "note": (None, None),
        },
    }
    assert d.fetch_table_key_profile(str(uuid.uuid4())) is None


# --------------------------------------------------------------------------
# store_column_date_formats
# --------------------------------------------------------------------------


def test_store_column_date_formats_writes_the_inferred_notation(world) -> None:
    world.table("events")
    world.column("events", "occurred_on")

    d.store_column_date_formats(world.tables["events"], {"occurred_on": "YYYY-MM-DD"})

    assert _row(world.columns["events.occurred_on"])["format"] == "YYYY-MM-DD"


def test_store_column_date_formats_skips_falsy_formats(world) -> None:
    """A column the inference declined to guess on (falsy format) is left alone.

    Not written as NULL -- that would discard a notation a previous run
    established, per the function's own docstring.
    """
    world.table("events")
    world.column("events", "occurred_on")
    d.store_column_date_formats(world.tables["events"], {"occurred_on": "YYYY-MM-DD"})

    d.store_column_date_formats(world.tables["events"], {"occurred_on": ""})

    assert _row(world.columns["events.occurred_on"])["format"] == "YYYY-MM-DD"


def test_store_column_date_formats_is_a_noop_for_empty_input(world) -> None:
    world.table("events")
    world.column("events", "occurred_on")

    d.store_column_date_formats(world.tables["events"], {})

    assert _row(world.columns["events.occurred_on"])["format"] is None


# --------------------------------------------------------------------------
# _set_column_property -- shared scoping behavior
# --------------------------------------------------------------------------


def test_set_column_property_only_touches_named_columns(world) -> None:
    """A column not named in *values* keeps whatever it already had."""
    world.table("orders")
    world.column("orders", "id")
    world.column("orders", "status", position=2)
    d.store_column_uniqueness(world.tables["orders"], {"id": True, "status": True})

    d.store_column_uniqueness(world.tables["orders"], {"id": False})

    assert _row(world.columns["orders.id"])["is_unique"] is False
    assert _row(world.columns["orders.status"])["is_unique"] is True


def test_set_column_property_scopes_to_the_given_table(world) -> None:
    """Same column name in a different table must not be touched."""
    world.table("orders")
    world.column("orders", "id")
    world.table("line_items")
    world.column("line_items", "id")

    d.store_column_uniqueness(world.tables["orders"], {"id": True})

    assert _row(world.columns["orders.id"])["is_unique"] is True
    assert _row(world.columns["line_items.id"])["is_unique"] is None
