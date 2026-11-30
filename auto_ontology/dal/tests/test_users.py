# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Zone scoping — the access-control boundary.

A mistake here does not surface as a wrong answer, it surfaces as one user
seeing another's data, so each expansion rule is tested on its own rather than
in aggregate. The rules are asymmetric and easy to get subtly wrong:

* granting a **database** admits its schemas and their tables (downward);
* granting a **schema** admits its parent database and its own tables (both);
* granting a **table** admits its schema and database (upward) — but **not**
  that schema's other tables, which is the case a transitive implementation
  would silently get wrong.

Needs a migrated database and skips without one.
"""

from __future__ import annotations

import uuid

import pytest

from auto_ontology.dal.tests.builders import Ontology
from auto_ontology.dal.users import (
    get_accessible_catalog_ids_for_zones,
    resolve_accessible_catalog_ids,
)


@pytest.fixture
def catalog(ontology: Ontology) -> dict[str, str]:
    """Two databases, each with two schemas of two tables.

    Enough shape that "everything" and "the right subset" are different
    answers — a filter that silently matched everything would pass against a
    single-table fixture.
    """
    prefix = f"z-{uuid.uuid4().hex[:8]}"
    ids: dict[str, str] = {"prefix": prefix}
    for db_n in (1, 2):
        db_id = ontology.database(f"{prefix}-db{db_n}")
        ids[f"db{db_n}"] = db_id
        for sch_n in (1, 2):
            schema_id = ontology.schema(db_id, f"sch{sch_n}")
            ids[f"db{db_n}.sch{sch_n}"] = schema_id
            for tbl_n in (1, 2):
                ids[f"db{db_n}.sch{sch_n}.t{tbl_n}"] = ontology.table(
                    schema_id, f"t{tbl_n}"
                )
    return ids


@pytest.fixture
def zone_over(ontology: Ontology, catalog: dict[str, str]):
    """A zone over one catalog item, by its id."""

    def make(item_id: str) -> str:
        return ontology.zone(
            f"{catalog['prefix']}-zone-{uuid.uuid4().hex[:8]}", items=[item_id]
        )

    return make


# --------------------------------------------------------------------------
# Expansion rules, one at a time
# --------------------------------------------------------------------------


def test_database_grant_admits_its_schemas_and_tables(catalog, zone_over) -> None:
    zone = zone_over(catalog["db1"])
    got = get_accessible_catalog_ids_for_zones([zone])

    assert got["db_ids"] == {catalog["db1"]}
    assert got["schema_ids"] == {catalog["db1.sch1"], catalog["db1.sch2"]}
    assert got["table_ids"] == {
        catalog["db1.sch1.t1"],
        catalog["db1.sch1.t2"],
        catalog["db1.sch2.t1"],
        catalog["db1.sch2.t2"],
    }


def test_schema_grant_admits_its_parent_and_its_tables(catalog, zone_over) -> None:
    zone = zone_over(catalog["db1.sch1"])
    got = get_accessible_catalog_ids_for_zones([zone])

    assert got["db_ids"] == {catalog["db1"]}, "the parent database is needed to render"
    assert got["schema_ids"] == {catalog["db1.sch1"]}
    assert got["table_ids"] == {catalog["db1.sch1.t1"], catalog["db1.sch1.t2"]}


def test_table_grant_admits_its_ancestors_only(catalog, zone_over) -> None:
    """The case a transitive expansion gets wrong.

    Granting one table admits its schema so the tree can be drawn — but must
    **not** then admit that schema's other tables, which would hand over data
    the zone never granted.
    """
    zone = zone_over(catalog["db1.sch1.t1"])
    got = get_accessible_catalog_ids_for_zones([zone])

    assert got["db_ids"] == {catalog["db1"]}
    assert got["schema_ids"] == {catalog["db1.sch1"]}
    assert got["table_ids"] == {catalog["db1.sch1.t1"]}
    assert catalog["db1.sch1.t2"] not in got["table_ids"], (
        "a sibling table leaked in — expansion is transitive when it must not be"
    )


def test_grants_from_several_zones_are_unioned(catalog, zone_over) -> None:
    zone_a = zone_over(catalog["db1.sch1.t1"])
    zone_b = zone_over(catalog["db2.sch2.t2"])

    got = get_accessible_catalog_ids_for_zones([zone_a, zone_b])

    assert got["table_ids"] == {catalog["db1.sch1.t1"], catalog["db2.sch2.t2"]}
    assert got["db_ids"] == {catalog["db1"], catalog["db2"]}


def test_other_databases_are_never_admitted(catalog, zone_over) -> None:
    zone = zone_over(catalog["db1"])
    got = get_accessible_catalog_ids_for_zones([zone])

    assert catalog["db2"] not in got["db_ids"]
    assert catalog["db2.sch1.t1"] not in got["table_ids"]


def test_no_zones_grants_nothing(catalog) -> None:
    got = get_accessible_catalog_ids_for_zones([])
    assert got == {"db_ids": set(), "schema_ids": set(), "table_ids": set()}


def test_unknown_zone_grants_nothing(catalog) -> None:
    got = get_accessible_catalog_ids_for_zones([str(uuid.uuid4())])
    assert got["table_ids"] == set()


# --------------------------------------------------------------------------
# The filter contract
# --------------------------------------------------------------------------
#
# A reader binds ``resolve_accessible_catalog_ids(...)["table_ids"]`` as its
# filter (plan D18): ``None`` for none, an empty set denying. The SQL
# predicate it replaces is tested in ``test_users_sql_only.py``.


def test_none_means_unscoped_not_empty(catalog) -> None:
    """``None`` is the whole catalog; ``[]`` is nothing. Conflating them is a bug."""
    assert resolve_accessible_catalog_ids(None) is None


def test_empty_zone_list_denies_everything(catalog) -> None:
    granted = resolve_accessible_catalog_ids([])
    assert granted is not None, "an empty zone list must deny, not permit"
    assert granted["table_ids"] == set()


def test_filter_admits_exactly_the_granted_tables(catalog, zone_over) -> None:
    zone = zone_over(catalog["db1.sch1"])

    granted = resolve_accessible_catalog_ids([zone])

    assert granted is not None
    assert granted["table_ids"] == {catalog["db1.sch1.t1"], catalog["db1.sch1.t2"]}


def test_prefetched_ids_are_reused_not_requeried(catalog) -> None:
    """Threading a resolved result through must not re-resolve it."""
    prefetched = {"db_ids": set(), "schema_ids": set(), "table_ids": {"sentinel"}}
    assert resolve_accessible_catalog_ids(["ignored"], prefetched) is prefetched
