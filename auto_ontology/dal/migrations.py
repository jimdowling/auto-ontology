# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Creates and upgrades the store's tables, step by recorded step.

On Hopsworks the ontology app's database user cannot run DDL: the platform's
app-tables API creates and alters the app's tables on its behalf, adding the
engine, tablespace and ``STORAGE DISK`` itself (:class:`AppTablesDDL`). Tests
and local runs execute the same DDL directly (:class:`DirectDDL`).

The steps are one ``create`` per table in :data:`~auto_ontology.dal.schema.METADATA`,
in foreign-key order, with the table's indexes inline, followed by
:data:`ALTERATIONS` in the order they were written. Every step is recorded in
``schema_version`` when it lands, so a run interrupted half way resumes where
it stopped. Creating a table is idempotent on both backends, which covers a
table created in one RonDB region whose record never landed. An alteration is
never edited once released; a schema change is a new one appended to the list.
A create's text is frozen the same way: a column or constraint added later is
declared in the schema with the id of the alteration that adds it, and stays
out of the create. A table that needs rows from the start gets them with its create step
(:func:`_seed`).

The ontology app runs :func:`migrate` at startup. It is the only writer: a
Hopsworks app has one replica, and jobs only check :func:`schema_state`.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Any, Protocol

from sqlalchemy import Constraint, Index, Table, select, text
from sqlalchemy.dialects import mysql
from sqlalchemy.schema import CreateTable

from auto_ontology.dal import schema as s
from auto_ontology.dal.session import get_engine

logger = logging.getLogger(__name__)

_DIALECT = mysql.dialect()

#: Every string column states its character set: the project's online database
#: on Hopsworks does not default to utf8mb4, and names and descriptions come
#: from source databases in any language.
_STRING_TYPE = re.compile(r"\b(VARCHAR\(\d+\)|MEDIUMTEXT|TEXT)(?! CHARACTER SET)")


@dataclass(frozen=True)
class Step:
    """One recorded unit of DDL. ``sql`` is a column list for a create, or what
    follows ``ALTER TABLE <name>`` for an alteration."""

    id: str
    table: str
    kind: str
    sql: str


def _added_name(constraint: Constraint) -> str:
    """A constraint's name in the database: the schema's naming convention
    applied, the table prefix included."""
    return _DIALECT.identifier_preparer.format_constraint(constraint)


def _added_constraint(table: Table, step_id: str, name: str | None = None) -> str:
    """The name of the constraint the schema says step ``step_id`` adds to
    ``table``; ``name`` picks one when the step adds several."""
    return _added_name(
        next(
            c
            for c in table.constraints
            if c.info.get(s.ADDED_BY) == step_id
            and (name is None or str(c.name).endswith(f"_{name}"))
        )
    )


_SUGGESTIONS = "alter:custom_analysis:suggestions"

#: Schema changes after the first release, appended in order and never edited.
#: A column or constraint one of them adds carries the step's id in its
#: ``info`` in :mod:`~auto_ontology.dal.schema`, which keeps it out of its
#: table's create.
ALTERATIONS: list[Step] = [
    Step(
        id="alter:job_lease:token",
        table=s.job_lease.name,
        kind="alter",
        sql=(
            "ADD COLUMN `token` VARCHAR(64) CHARACTER SET utf8mb4 "
            "COLLATE utf8mb4_bin NULL"
        ),
    ),
    Step(
        id="alter:catalog_column:distinct_ratio",
        table=s.catalog_column.name,
        kind="alter",
        sql="ADD COLUMN `distinct_ratio` DOUBLE NULL",
    ),
    Step(
        id="alter:vector_row:conversation_content",
        table=s.vector_row.name,
        kind="alter",
        sql=(
            "ADD COLUMN `conversation_id` VARCHAR(191) CHARACTER SET utf8mb4 "
            "COLLATE utf8mb4_bin NULL, "
            "ADD COLUMN `content` MEDIUMTEXT CHARACTER SET utf8mb4 "
            "COLLATE utf8mb4_bin NULL"
        ),
    ),
    Step(
        id="alter:term:generation_status",
        table=s.term.name,
        kind="alter",
        sql=(
            "ADD COLUMN `generation_status` VARCHAR(128) CHARACTER SET utf8mb4 "
            "COLLATE utf8mb4_bin NOT NULL DEFAULT 'generated', "
            "ADD COLUMN `generation_note` TEXT CHARACTER SET utf8mb4 "
            "COLLATE utf8mb4_bin NULL, "
            "ADD CONSTRAINT "
            f"{_added_constraint(s.term, 'alter:term:generation_status')} "
            "CHECK (`generation_status` IN ('generated', 'fallback'))"
        ),
    ),
    Step(
        id=_SUGGESTIONS,
        table=s.custom_analysis.name,
        kind="alter",
        sql=(
            "ADD COLUMN `origin` VARCHAR(128) CHARACTER SET utf8mb4 "
            "COLLATE utf8mb4_bin NOT NULL DEFAULT 'person', "
            "ADD COLUMN `state` VARCHAR(128) CHARACTER SET utf8mb4 "
            "COLLATE utf8mb4_bin NOT NULL DEFAULT 'certified', "
            "ADD COLUMN `structured_query` TEXT CHARACTER SET utf8mb4 "
            "COLLATE utf8mb4_bin NULL, "
            "ADD CONSTRAINT "
            f"{_added_constraint(s.custom_analysis, _SUGGESTIONS, 'origin_value')} "
            "CHECK (`origin` IN ('person', 'suggested')), "
            "ADD CONSTRAINT "
            f"{_added_constraint(s.custom_analysis, _SUGGESTIONS, 'state_value')} "
            "CHECK (`state` IN ('suggested', 'certified', 'rejected'))"
        ),
    ),
    Step(
        id="alter:messages:sources",
        table=s.messages.name,
        kind="alter",
        sql=(
            "ADD COLUMN `sources` MEDIUMTEXT CHARACTER SET utf8mb4 "
            "COLLATE utf8mb4_bin NULL"
        ),
    ),
]


class DDL(Protocol):
    def create_table(self, name: str, definition: str) -> None: ...

    def alter_table(self, name: str, alteration: str) -> None: ...


class DirectDDL:
    """Runs the DDL on the DAL's own connection, which needs DDL rights."""

    def create_table(self, name: str, definition: str) -> None:
        with get_engine().begin() as connection:
            connection.execute(
                text(
                    f"CREATE TABLE IF NOT EXISTS `{name}` ({definition}) "
                    "ENGINE=ndbcluster DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_bin"
                )
            )

    def alter_table(self, name: str, alteration: str) -> None:
        with get_engine().begin() as connection:
            connection.execute(text(f"ALTER TABLE `{name}` {alteration}"))


class AppTablesDDL:
    """Runs the DDL through a Hopsworks app's tables API (``hopsworks_common.app.App``)."""

    def __init__(self, app: Any) -> None:
        self._app = app

    def create_table(self, name: str, definition: str) -> None:
        self._app.create_table(name, definition)

    def alter_table(self, name: str, alteration: str) -> None:
        self._app.alter_table(name, alteration)


def _index_clause(index: Index) -> str:
    columns = ", ".join(f"`{column.name}`" for column in index.columns)
    kind = "UNIQUE INDEX" if index.unique else "INDEX"
    return f"{kind} `{index.name}` ({columns})"


def table_definition(table: Table) -> str:
    """The text inside ``CREATE TABLE <name> ( ... )`` for ``table``, indexes included.

    Columns and constraints that an alteration adds are left out.
    """
    create = CreateTable(table)
    create.columns = [
        column for column in create.columns if s.ADDED_BY not in column.element.info
    ]
    ddl = str(create.compile(dialect=_DIALECT)).strip()
    body = ddl[ddl.index("(") + 1 : ddl.rindex(")")]
    added = tuple(
        f"CONSTRAINT {_added_name(constraint)} "
        for constraint in table.constraints
        if s.ADDED_BY in constraint.info
    )
    clauses = [
        clause
        for line in body.splitlines()
        if (clause := line.strip().rstrip(",")) and not clause.startswith(added)
    ]
    clauses.extend(
        _index_clause(index) for index in sorted(table.indexes, key=lambda i: i.name)
    )
    return ", ".join(
        _STRING_TYPE.sub(r"\1 CHARACTER SET utf8mb4 COLLATE utf8mb4_bin", clause)
        for clause in clauses
    )


def steps() -> list[Step]:
    """Every step, ``schema_version`` first so the others can be recorded."""
    tables = [s.schema_version] + [
        table for table in s.METADATA.sorted_tables if table is not s.schema_version
    ]
    creates = [
        Step(
            id=f"create:{table.name.removeprefix(s.TABLE_PREFIX)}",
            table=table.name,
            kind="create",
            sql=table_definition(table),
        )
        for table in tables
    ]
    return creates + ALTERATIONS


def applied_steps() -> set[str]:
    """The recorded step ids. Raises when ``schema_version`` is missing or unreadable."""
    with get_engine().connect() as connection:
        return set(connection.execute(select(s.schema_version.c.step)).scalars())


def _seed(table: str) -> None:
    """Write the rows ``table`` holds from its creation on.

    Part of the table's create step and run before that step is recorded, so a
    run interrupted in between seeds again: every seed is idempotent.
    """
    if table == s.ontology_checkpoint.name:
        # Imported here: the store package is built on this one.
        from auto_ontology.store import history

        for store_name in history.STORES:
            history.ensure_generation_zero(store_name)


def migrate(ddl: DDL) -> list[str]:
    """Apply every unrecorded step through ``ddl``; return the ids applied.

    Stops at the first failing step and raises its error; the steps before it
    stay recorded, so the next run resumes there.
    """
    all_steps = steps()
    ddl.create_table(s.schema_version.name, all_steps[0].sql)
    done = applied_steps()
    applied: list[str] = []
    for step in all_steps:
        if step.id in done:
            continue
        logger.info("Schema step %s", step.id)
        if step.kind == "create":
            ddl.create_table(step.table, step.sql)
            _seed(step.table)
        else:
            ddl.alter_table(step.table, step.sql)
        with get_engine().begin() as connection:
            connection.execute(s.schema_version.insert().values(step=step.id))
        applied.append(step.id)
    return applied
