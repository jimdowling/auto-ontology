# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SQL-only: ``users.resolve_table_filter``, which returns a SQL predicate and
has no counterpart on the graph, where a reader binds
``resolve_accessible_catalog_ids(...)["table_ids"]`` instead (plan D18).
Deleted with the function at the move (S9).
"""

from __future__ import annotations

import uuid

import pytest

from auto_ontology._dal_switch import graph_mode

if graph_mode():
    pytest.skip(
        "SQL-only: resolve_table_filter returns a SQL predicate",
        allow_module_level=True,
    )

from auto_ontology.dal import schema as s  # noqa: E402
from auto_ontology.dal.session import store  # noqa: E402
from auto_ontology.dal.types import new_id  # noqa: E402
from auto_ontology.dal.users import (  # noqa: E402
    resolve_accessible_catalog_ids,
    resolve_table_filter,
)


@pytest.fixture(scope="module", autouse=True)
def require_schema():
    from auto_ontology.infra.mysql import store_configured

    if not store_configured():
        pytest.skip("MYSQL_* not set")


@pytest.fixture
def catalog():
    """Two databases, each with two schemas of two tables.

    Enough shape that "everything" and "the right subset" are different
    answers: a filter that silently matched everything would pass against a
    single-table fixture.
    """
    prefix = f"z-{uuid.uuid4().hex[:8]}"
    ids: dict[str, str] = {"prefix": prefix}

    def insert(table, **values) -> str:
        values["id"] = new_id()
        store().query_write(table.insert().values(**values))
        return values["id"]

    for db_n in (1, 2):
        db_name = f"{prefix}-db{db_n}"
        db_id = insert(s.catalog_database, name=db_name)
        ids[f"db{db_n}"] = db_id
        for sch_n in (1, 2):
            schema_id = insert(s.catalog_schema, database_id=db_id, name=f"sch{sch_n}")
            ids[f"db{db_n}.sch{sch_n}"] = schema_id
            for tbl_n in (1, 2):
                table_id = insert(
                    s.catalog_table, schema_id=schema_id, name=f"t{tbl_n}"
                )
                ids[f"db{db_n}.sch{sch_n}.t{tbl_n}"] = table_id

    yield ids

    # Zones share the fixture's prefix so they can be cleaned up with it. They
    # did not, originally, and leaked ~8 rows per run into a shared store --
    # which `test_golden`'s `zones.list_zones` comparison eventually caught,
    # since it reads whatever is actually there.
    store().query_write(s.zone.delete().where(s.zone.c.name.like(f"{prefix}%")))
    store().query_write(
        s.catalog_database.delete().where(s.catalog_database.c.name.like(f"{prefix}%"))
    )


def _zone_over(prefix: str, **target) -> str:
    zone_id = new_id()
    store().query_write(
        s.zone.insert().values(id=zone_id, name=f"{prefix}-zone-{uuid.uuid4().hex[:8]}")
    )
    store().query_write(s.zone_target.insert().values(zone_id=zone_id, **target))
    return zone_id


def test_none_means_unscoped_not_empty(catalog) -> None:
    """``None`` is the whole catalog; ``[]`` is nothing. Conflating them is a bug."""
    assert resolve_accessible_catalog_ids(None) is None

    predicate = resolve_table_filter(None, s.catalog_table.c.id)
    assert predicate is None, "None must mean no restriction at all"


def test_empty_zone_list_denies_everything(catalog) -> None:
    predicate = resolve_table_filter([], s.catalog_table.c.id)
    assert predicate is not None, "an empty zone list must deny, not permit"

    rows = store().query_read(s.catalog_table.select().where(predicate))
    assert rows == []


def test_filter_admits_exactly_the_granted_tables(catalog) -> None:
    zone = _zone_over(catalog["prefix"], schema_id=catalog["db1.sch1"])
    predicate = resolve_table_filter([zone], s.catalog_table.c.id)

    rows = store().query_read(s.catalog_table.select().where(predicate))
    assert {r["id"] for r in rows} == {
        catalog["db1.sch1.t1"],
        catalog["db1.sch1.t2"],
    }


def test_filter_works_on_a_plain_id_column_too(catalog) -> None:
    """``column_attribute.table_id`` is a bare text column, not a foreign key.

    The filter has to apply to it as readily as to a real key, since that is
    how the semantic tier is scoped.
    """
    zone = _zone_over(catalog["prefix"], table_id=catalog["db1.sch1.t1"])
    predicate = resolve_table_filter([zone], s.column_attribute.c.table_id)
    assert predicate is not None


def test_prefetched_ids_are_reused_not_requeried(catalog) -> None:
    """Threading a resolved result through must not re-resolve it."""
    prefetched = {"db_ids": set(), "schema_ids": set(), "table_ids": {"sentinel"}}
    predicate = resolve_table_filter(
        ["ignored"], s.catalog_table.c.id, data_ids_by_zone=prefetched
    )
    compiled = str(predicate.compile(compile_kwargs={"literal_binds": True}))
    assert "sentinel" in compiled
