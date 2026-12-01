# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The migration runner's steps, where their tables are stored, and that a run
is idempotent and resumable.

The steps are derived from the schema, so what can go wrong is their order and
their bookkeeping: a table created before a table it references, two steps
sharing an id (the second would never run), a run that redoes or skips work
after an interruption. The storage tests drive :class:`migrations.AppTablesDDL`
with doubles of the Hopsworks app, as a client and a cluster with and without
in-memory tables answer. The live tests drive :func:`migrations.migrate` with a
DDL double that records what it is asked to do, against the session's real
``schema_version`` table; every table already exists, so recording a create
step without running it is the truth.
"""

from __future__ import annotations

import logging
import os
import re
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import pytest

pytest.importorskip("sqlalchemy")

from auto_ontology.dal import migrations  # noqa: E402
from auto_ontology.dal import schema as s  # noqa: E402
from auto_ontology.dal.schema_version import schema_state  # noqa: E402
from auto_ontology.dal.session import store  # noqa: E402


def test_step_ids_are_unique() -> None:
    ids = [step.id for step in migrations.steps()]
    assert len(ids) == len(set(ids))


def test_schema_version_comes_first() -> None:
    """Every later step is recorded in it, so it has to exist before them."""
    first = migrations.steps()[0]
    assert (first.kind, first.table) == ("create", s.schema_version.name)


def test_every_table_has_one_create_step() -> None:
    created = [step.table for step in migrations.steps() if step.kind == "create"]
    assert sorted(created) == sorted(s.METADATA.tables)


def test_a_table_is_created_after_every_table_it_references() -> None:
    """A create carries its foreign keys, which MySQL checks on the spot."""
    position = {
        step.table: index
        for index, step in enumerate(migrations.steps())
        if step.kind == "create"
    }
    for name, table in s.METADATA.tables.items():
        for foreign_key in table.foreign_keys:
            parent = foreign_key.column.table.name
            if parent != name:
                assert position[parent] < position[name], f"{name} before {parent}"


def test_every_string_column_states_its_character_set() -> None:
    """The project's online database on Hopsworks does not default to utf8mb4."""
    bare = re.compile(r"\b(VARCHAR\(\d+\)|MEDIUMTEXT|TEXT)(?! CHARACTER SET)")
    for step in migrations.steps():
        assert not bare.search(step.sql), step.id


def test_a_create_carries_the_tables_indexes() -> None:
    checkpoints = next(
        step for step in migrations.steps() if step.table == s.ontology_checkpoint.name
    )
    assert (
        "INDEX `ix_ontology_checkpoint_store_state` (`store`, `state`)"
        in checkpoints.sql
    )


def test_what_an_alteration_adds_stays_out_of_the_create() -> None:
    """A create's text is frozen: the alteration adds the column."""
    by_id = {step.id: step for step in migrations.steps()}
    create = by_id["create:job_lease"].sql
    alter = by_id["alter:job_lease:token"].sql
    assert "token" not in create
    assert "ADD COLUMN `token`" in alter


def test_the_chat_transcripts_have_no_table() -> None:
    """A conversation keeps its row; its messages and the questions'
    analytics are files (plan D50), and their steps went with the tables."""
    ids = {step.id for step in migrations.steps()}
    assert "create:conversations" in ids
    assert not ids & {
        "create:messages",
        "create:conversation_analytics",
        "alter:messages:sources",
    }
    assert not hasattr(s, "messages") and not hasattr(s, "conversation_analytics")


def test_every_alteration_step_is_named_in_the_schema() -> None:
    """A column or constraint an alteration adds says so, or the create grows."""
    named = {
        item.info[s.ADDED_BY]
        for table in s.METADATA.tables.values()
        for item in (*table.columns, *table.constraints)
        if s.ADDED_BY in item.info
    }
    assert named == {step.id for step in migrations.ALTERATIONS}


# --------------------------------------------------------------------------
# Where a table is stored
# --------------------------------------------------------------------------


class _App:
    """The tables API of a Hopsworks app whose client takes ``in_memory``.

    ``table`` is what the cluster reports of a table once created.
    """

    def __init__(self, table: dict[str, Any] | None = None) -> None:
        self.table = {"in_memory": True, "on_disk": False} if table is None else table
        self.creates: list[tuple[str, str, bool]] = []
        self.alters: list[tuple[str, str]] = []
        self.reads: list[str] = []

    def create_table(self, name: str, definition: str, in_memory: bool = False) -> str:
        self.creates.append((name, definition, in_memory))
        return name

    def alter_table(self, name: str, alteration: str) -> None:
        self.alters.append((name, alteration))

    def get_table(self, name: str) -> dict[str, Any]:
        self.reads.append(name)
        return {"name": name, "created": True, **self.table}


class _OlderClientApp:
    """The same API in a client released before the option."""

    def __init__(self) -> None:
        self.creates: list[tuple[str, str]] = []

    def create_table(self, name: str, definition: str) -> str:
        self.creates.append((name, definition))
        return name


def _on_disk_warnings(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [
        record.getMessage()
        for record in caplog.records
        if record.levelno == logging.WARNING and "on disk" in record.getMessage()
    ]


def test_the_app_asks_for_every_table_in_memory() -> None:
    app = _App()
    ddl = migrations.AppTablesDDL(app)
    creates = [step for step in migrations.steps() if step.kind == "create"]
    for step in creates:
        ddl.create_table(step.table, step.sql)
    assert app.creates == [(step.table, step.sql, True) for step in creates]


def test_no_step_names_an_engine_a_tablespace_or_a_storage() -> None:
    """The platform refuses a definition that does: the storage is asked for
    beside the definition, never in it."""
    chosen = re.compile(r"\b(ENGINE|TABLESPACE|STORAGE)\b", re.IGNORECASE)
    for step in migrations.steps():
        assert not chosen.search(step.sql), step.id


def test_an_alteration_goes_through_as_it_is() -> None:
    app = _App()
    migrations.AppTablesDDL(app).alter_table("t", "ADD COLUMN `c` INT NULL")
    assert app.alters == [("t", "ADD COLUMN `c` INT NULL")]


def test_an_older_client_gets_the_call_it_knows_and_one_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    app = _OlderClientApp()
    ddl = migrations.AppTablesDDL(app)
    with caplog.at_level(logging.WARNING, logger=migrations.logger.name):
        ddl.create_table("a", "id INT PRIMARY KEY")
        ddl.create_table("b", "id INT PRIMARY KEY")
    assert app.creates == [("a", "id INT PRIMARY KEY"), ("b", "id INT PRIMARY KEY")]
    assert len(_on_disk_warnings(caplog)) == 1


def test_an_older_cluster_is_reported_once(caplog: pytest.LogCaptureFixture) -> None:
    """It ignores the request and names no storage for the table it created."""
    app = _App(table={})
    ddl = migrations.AppTablesDDL(app)
    with caplog.at_level(logging.WARNING, logger=migrations.logger.name):
        ddl.create_table("a", "id INT PRIMARY KEY")
        ddl.create_table("b", "id INT PRIMARY KEY")
    assert [in_memory for _, _, in_memory in app.creates] == [True, True]
    assert app.reads == ["a"]
    assert len(_on_disk_warnings(caplog)) == 1


@pytest.mark.parametrize(
    "table",
    [
        {"in_memory": True, "on_disk": False},
        # Created on disk by an earlier version of the app, and left there.
        {"in_memory": False, "on_disk": True},
    ],
)
def test_a_cluster_that_names_the_storage_is_not_reported(
    table: dict[str, Any], caplog: pytest.LogCaptureFixture
) -> None:
    ddl = migrations.AppTablesDDL(_App(table=table))
    with caplog.at_level(logging.WARNING, logger=migrations.logger.name):
        ddl.create_table("a", "id INT PRIMARY KEY")
    assert _on_disk_warnings(caplog) == []


def test_another_type_error_is_not_taken_for_an_older_client() -> None:
    class Broken(_App):
        def create_table(
            self, name: str, definition: str, in_memory: bool = False
        ) -> str:
            super().create_table(name, definition, in_memory)
            raise TypeError("unsupported operand type(s)")

    app = Broken()
    with pytest.raises(TypeError, match="unsupported operand"):
        migrations.AppTablesDDL(app).create_table("a", "id INT PRIMARY KEY")
    assert app.creates == [("a", "id INT PRIMARY KEY", True)]


def test_a_refused_create_is_not_retried_on_disk() -> None:
    """Only a client without the option falls back; an error of the cluster is
    the step's error."""

    class Refusing(_App):
        def create_table(
            self, name: str, definition: str, in_memory: bool = False
        ) -> str:
            super().create_table(name, definition, in_memory)
            raise RuntimeError("the database refused the definition")

    app = Refusing()
    with pytest.raises(RuntimeError, match="refused"):
        migrations.AppTablesDDL(app).create_table("a", "id INT PRIMARY KEY")
    assert app.creates == [("a", "id INT PRIMARY KEY", True)]


def test_a_failed_read_of_the_storage_does_not_fail_the_create(
    caplog: pytest.LogCaptureFixture,
) -> None:
    class Unreadable(_App):
        def get_table(self, name: str) -> dict[str, Any]:
            raise RuntimeError("no such endpoint")

    app = Unreadable()
    ddl = migrations.AppTablesDDL(app)
    with caplog.at_level(logging.WARNING, logger=migrations.logger.name):
        ddl.create_table("a", "id INT PRIMARY KEY")
    assert app.creates == [("a", "id INT PRIMARY KEY", True)]
    assert _on_disk_warnings(caplog) == []


def test_the_direct_ddl_creates_in_memory_too(monkeypatch: pytest.MonkeyPatch) -> None:
    """NDB keeps a table in memory unless its statement names a tablespace."""
    statements: list[str] = []

    class _Connection:
        def execute(self, statement: Any) -> None:
            statements.append(str(statement))

    class _Engine:
        @contextmanager
        def begin(self) -> Iterator[_Connection]:
            yield _Connection()

    monkeypatch.setattr(migrations, "get_engine", lambda: _Engine())
    migrations.DirectDDL().create_table("t", "id INT PRIMARY KEY")
    assert statements == [
        "CREATE TABLE IF NOT EXISTS `t` (id INT PRIMARY KEY) "
        "ENGINE=ndbcluster DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_bin"
    ]


# --------------------------------------------------------------------------
# Against the session's store
# --------------------------------------------------------------------------


class RecordingDDL:
    """Records each create and alteration; refuses the one ``fail_on`` names."""

    def __init__(self, fail_on: migrations.Step | None = None) -> None:
        self.fail_on = fail_on
        self.calls: list[str] = []

    def _run(self, name: str, sql: str) -> None:
        if self.fail_on is not None and (name, sql) == (
            self.fail_on.table,
            self.fail_on.sql,
        ):
            raise RuntimeError(f"refused {self.fail_on.id}")
        self.calls.append(name)

    def create_table(self, name: str, definition: str) -> None:
        self._run(name, definition)

    def alter_table(self, name: str, alteration: str) -> None:
        self._run(name, alteration)


@pytest.fixture
def recorded_steps():
    """The session's ``schema_version``, put back whole however the test ends."""
    if not os.environ.get("MYSQL_USER"):
        pytest.skip("MYSQL_* not set")
    yield
    migrations.migrate(RecordingDDL())
    assert schema_state().current


def _forget(steps: list[migrations.Step]) -> None:
    store().query_write(
        s.schema_version.delete().where(
            s.schema_version.c.step.in_([step.id for step in steps])
        )
    )


def test_migrate_is_idempotent(recorded_steps) -> None:
    ddl = RecordingDDL()
    assert migrations.migrate(ddl) == []
    assert ddl.calls == [s.schema_version.name]


def test_migrate_resumes_after_a_failure(recorded_steps) -> None:
    """The steps before the failure stay recorded; the next run starts at it."""
    tail = migrations.steps()[-3:]
    _forget(tail)

    with pytest.raises(RuntimeError, match=tail[1].id):
        migrations.migrate(RecordingDDL(fail_on=tail[1]))
    recorded = migrations.applied_steps()
    assert tail[0].id in recorded
    assert {tail[1].id, tail[2].id}.isdisjoint(recorded)

    resumed = RecordingDDL()
    assert migrations.migrate(resumed) == [tail[1].id, tail[2].id]
    assert resumed.calls == [s.schema_version.name, tail[1].table, tail[2].table]


def test_schema_state_reports_a_step_not_yet_recorded(recorded_steps) -> None:
    last = migrations.steps()[-1]
    _forget([last])

    state = schema_state()
    assert not state.current
    assert state.missing == (last.id,)
