# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SQL-only: the RonDB reset's batching, deleted at the move (S9).

RonDB caps the rows one transaction changes, cascades included, so the SQL
reset walks the foreign keys (``reset._cascade_children``) and deletes bottom
up in batches of ``reset._BATCH``. These tests watch that walk. The graph
store has no cascades and batches its deletes in
``store.cypher.delete_nodes``; the behaviour both share is in
``test_reset.py``.
"""

from __future__ import annotations

import uuid

import pytest

from auto_ontology._dal_switch import graph_mode

if graph_mode():
    pytest.skip(
        "SQL-only: the RonDB cascade walk, deleted at the move", allow_module_level=True
    )

from sqlalchemy import func, or_, select  # noqa: E402

from auto_ontology.dal import reset as r  # noqa: E402
from auto_ontology.dal import schema as s  # noqa: E402
from auto_ontology.dal.ops import insert_returning  # noqa: E402
from auto_ontology.dal.session import store  # noqa: E402


@pytest.fixture(autouse=True)
def require_schema():
    from auto_ontology.infra.mysql import store_configured

    if not store_configured():
        pytest.skip("MYSQL_* not set")


class _StubVdb:
    def delete_all(self) -> int:
        return 0

    def delete_by_database(self, database_name: str) -> list[str]:
        return []


@pytest.fixture(autouse=True)
def stub_vdbs(monkeypatch):
    for factory in (
        "get_data_vdb",
        "get_semantic_vdb",
        "get_conversation_vdb",
        "get_conversation_semantic_vdb",
        "get_one_hop_path_vdb",
    ):
        stub = _StubVdb()
        monkeypatch.setattr(r, factory, lambda stub=stub: stub)


def _add(table, **values) -> str:
    return insert_returning(table, values, [table.c.id])[0]["id"]


def _link(table, **values) -> None:
    store().query_write(table.insert().values(**values))


def _exists(table, row_id: str) -> bool:
    return bool(store().query_read(select(table.c.id).where(table.c.id == row_id)))


class Database:
    """One database with a table, a column, and its own Terms."""

    def __init__(self, prefix: str, label: str) -> None:
        self.name = f"{prefix}-{label}"
        self.prefix = prefix
        self.id = _add(s.catalog_database, name=self.name)
        self.schema = _add(s.catalog_schema, database_id=self.id, name="public")
        self.table = _add(s.catalog_table, schema_id=self.schema, name="orders")
        self.column = _add(
            s.catalog_column, table_id=self.table, name="id", ordinal_position=1
        )

    def term(self, label: str) -> str:
        term_id = _add(s.term, name=f"{self.prefix}-{label}")
        _link(s.table__term, table_id=self.table, term_id=term_id)
        return term_id


@pytest.fixture
def world():
    prefix = f"r-{uuid.uuid4().hex[:8]}"
    created: list[Database] = []

    def make(label: str) -> Database:
        database = Database(prefix, label)
        created.append(database)
        return database

    yield prefix, make

    for database in created:
        store().query_write(
            s.catalog_database.delete().where(s.catalog_database.c.id == database.id)
        )
    store().query_write(s.term.delete().where(s.term.c.name.like(f"{prefix}%")))


def _deleted_without_cascades(monkeypatch) -> list[int]:
    """Batch sizes of every delete, asserting each found its children gone."""
    sizes: list[int] = []
    real = r.delete_returning

    def checked(table, where, returning):
        if "id" in table.c:
            ids = [
                row["id"] for row in store().query_read(select(table.c.id).where(where))
            ]
            for child, columns in r._cascade_children(table):
                left = store().query_read(
                    select(func.count().label("n"))
                    .select_from(child)
                    .where(or_(*(column.in_(ids) for column in columns)))
                )[0]["n"]
                assert left == 0, f"{child.name} rows would cascade from {table.name}"
        rows = real(table, where, returning)
        sizes.append(len(rows))
        return rows

    monkeypatch.setattr(r, "delete_returning", checked)
    return sizes


def test_a_catalog_larger_than_a_batch_goes_bottom_up(world, monkeypatch) -> None:
    """RonDB caps the rows one transaction changes, cascades included.

    So every delete must find its rows' children already gone, and no delete
    may exceed the batch. With a batch of two, three tables of three columns,
    foreign keys and tags all take several rounds.
    """
    prefix, make = world
    shop, warehouse = make("shop"), make("warehouse")
    tag = _add(s.tag, name=f"{prefix}-pii")
    columns = []
    for t in range(3):
        table = _add(s.catalog_table, schema_id=shop.schema, name=f"t{t}")
        _link(s.tag_target, tag_id=tag, table_id=table)
        for c in range(3):
            columns.append(_add(s.catalog_column, table_id=table, name=f"c{c}"))
            _link(s.tag_target, tag_id=tag, column_id=columns[-1])
    for source, target in zip(columns, columns[1:]):
        _link(s.column__foreign_key, source_column_id=source, target_column_id=target)
    monkeypatch.setattr(r, "_BATCH", 2)
    sizes = _deleted_without_cascades(monkeypatch)

    try:
        assert r._delete_data_rows(shop.name) == 1

        assert max(sizes) <= 2
        assert not _exists(s.catalog_database, shop.id)
        for column in columns:
            assert not _exists(s.catalog_column, column)
        assert not store().query_read(
            select(s.tag_target.c.id).where(s.tag_target.c.tag_id == tag)
        )
        assert _exists(s.catalog_column, warehouse.column)
    finally:
        store().query_write(s.tag.delete().where(s.tag.c.id == tag))


def test_a_scoped_semantic_reset_larger_than_a_batch(world, monkeypatch) -> None:
    prefix, make = world
    shop, warehouse = make("shop"), make("warehouse")
    own = [shop.term(f"own-{n}") for n in range(5)]
    theirs = warehouse.term("theirs")
    monkeypatch.setattr(r, "_BATCH", 2)
    sizes = _deleted_without_cascades(monkeypatch)

    r.delete_semantic_layer(shop.name)

    assert max(sizes) <= 2
    assert not any(_exists(s.term, term) for term in own)
    assert _exists(s.term, theirs)
