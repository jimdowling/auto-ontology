# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run the SQL a chat turn issues: one read-only query, logged, and capped in time.

These behaviours deliberately live here rather than in the connectors. A
connector's ``execute`` is the chokepoint for *all* SQL — ingestion
introspection and column profiling included — where neither behaviour is
wanted: logging there buries a question's few statements under hundreds of
housekeeping queries, and a short timeout would break metadata scans over a
large ``information_schema``, which legitimately take minutes.

Only agent-issued SQL reaches the calls here, which is also why every statement
an answer ran is recorded here (:func:`recording_runs`).
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import UTC, datetime
from typing import Any

import pandas as pd
import sqlglot
from sqlglot import exp
from sqlglot.errors import SqlglotError

from auto_ontology.infra.feature_flags import get_sql_query_timeout_seconds

logger = logging.getLogger(__name__)

# Generated SQL is normally short, but a pathological statement shouldn't flood
# the log; keep enough to be recognisable and say how much was cut.
_MAX_LOGGED_SQL_CHARS = 4000

# A driver's error can echo the whole statement and a stack of context; the
# record keeps enough to say why it failed.
_MAX_RECORDED_ERROR_CHARS = 500

_runs: ContextVar[list[dict[str, Any]] | None] = ContextVar(
    "chat_sql_runs", default=None
)


@contextmanager
def recording_runs() -> Iterator[list[dict[str, Any]]]:
    """Record every statement :func:`execute_chat_sql` runs in this context.

    Yields the list the records are appended to, one per statement that
    reached the database, in order: ``sql`` as it ran, ``database`` and
    ``engine`` of the connector, ``kind``, ``started_at`` and ``finished_at``
    as ISO 8601 UTC strings, ``rows`` (``None`` after a failure) and
    ``error``. Plain values only, so the list crosses a process queue and
    JSON as it is. A statement refused before it ran is not recorded.
    """
    runs: list[dict[str, Any]] = []
    token = _runs.set(runs)
    try:
        yield runs
    finally:
        _runs.reset(token)


def _now() -> str:
    return datetime.now(UTC).isoformat()


# Nodes that write or change state wherever they sit in the tree: a CTE may
# hold a DELETE ... RETURNING on Postgres, and SELECT ... INTO creates a table.
_WRITES = (
    exp.Insert,
    exp.Update,
    exp.Delete,
    exp.Merge,
    exp.Create,
    exp.Drop,
    exp.Alter,
    exp.TruncateTable,
    exp.Into,
    exp.Command,
)


class ReadOnlySQLError(ValueError):
    """The SQL is not exactly one query that only reads."""


def require_read_only(sql: str, dialect: str | None) -> None:
    """Raise :class:`ReadOnlySQLError` unless ``sql`` is a single SELECT or WITH
    query with no write anywhere in it. SQL sqlglot cannot parse is refused."""
    try:
        statements = [
            statement
            for statement in sqlglot.parse(sql, read=dialect or None)
            if statement is not None
        ]
    except SqlglotError as exc:
        raise ReadOnlySQLError(f"Only a single SELECT query may run: {exc}") from exc
    if len(statements) != 1 or not isinstance(statements[0], exp.Query):
        raise ReadOnlySQLError("Only a single SELECT query may run")
    if statements[0].find(*_WRITES) is not None:
        raise ReadOnlySQLError("Only a query that reads may run; this one writes")


def truncate_sql(sql: str) -> str:
    """Return *sql* capped at a length that is safe to log."""
    if len(sql) <= _MAX_LOGGED_SQL_CHARS:
        return sql
    omitted = len(sql) - _MAX_LOGGED_SQL_CHARS
    return f"{sql[:_MAX_LOGGED_SQL_CHARS]}… [{omitted} more chars]"


def log_chat_sql(connector: Any, sql: str, *, kind: str = "chat SQL") -> None:
    """Log one agent-issued statement at INFO."""
    database = getattr(connector, "database_name", None) or "unknown"
    logger.info("[%s] Executing %s:\n%s", database, kind, truncate_sql(sql))


def execute_chat_sql(
    connector: Any,
    sql: str,
    *,
    kind: str = "chat SQL",
    timeout_s: float | None = None,
) -> pd.DataFrame:
    """Log and run one agent-issued statement, capped in time.

    A user is waiting on the answer and the pipeline allows one stream at a
    time, so a runaway query would pin the slot. The cap is *timeout_s*, or
    when that is ``None`` the SQL Query Timeout from Settings > Agent Settings
    (30s unless an admin changed it, and always 30s without the frontend).
    Connecting and warehouse scheduling may sit outside it, so expect roughly
    the cap plus a couple of seconds of wall clock.

    Every built-in connector honours the cap -- server side where the engine
    has a statement timeout, client side for DuckDB, SQLite and HeavyDB. One
    that doesn't advertise ``supports_statement_timeout`` is called unchanged,
    so the cap never breaks a connector with no way to honour it.

    Raises :class:`ReadOnlySQLError`, before anything runs, for SQL that is not
    one read-only query. The statement also runs read-only on connectors
    advertising ``supports_read_only``: the SQL is model-written, and no
    parse-level check can see what a function it calls does.
    """
    require_read_only(sql, getattr(connector, "dialect", None))
    log_chat_sql(connector, sql, kind=kind)

    kwargs: dict[str, Any] = {}
    if getattr(connector, "supports_read_only", False) is True:
        kwargs["read_only"] = True
    if getattr(connector, "supports_statement_timeout", False):
        kwargs["timeout_s"] = (
            get_sql_query_timeout_seconds() if timeout_s is None else timeout_s
        )
    runs = _runs.get()
    if runs is None:
        return connector.execute(sql, **kwargs)
    run: dict[str, Any] = {
        "sql": sql,
        "database": getattr(connector, "database_name", None),
        "engine": getattr(connector, "dialect", None),
        "kind": kind,
        "started_at": _now(),
        "finished_at": None,
        "rows": None,
        "error": None,
    }
    runs.append(run)
    try:
        frame = connector.execute(sql, **kwargs)
    except Exception as exc:
        run["error"] = " ".join(str(exc).split())[:_MAX_RECORDED_ERROR_CHARS]
        raise
    finally:
        run["finished_at"] = _now()
    run["rows"] = len(frame)
    return frame
