# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""History of semantic compilation passes, and the progress of a running one.

The compile job records a start/end row for every pass and its stage and table
counts as it goes; the status endpoint reads the latest pass, the last
successful one and, if more recent, the last failed one back for the settings
page.

``status`` is a nullable string outcome -- ``RUN_SUCCEEDED``, ``RUN_FAILED``,
or ``NULL``. A row is only ever written to when the pass reaches one of those
two terminal outcomes; there is no "aborted" value. ``NULL`` therefore covers
every other case -- still running, stopped, or killed with the job -- and
stays that way for a row nobody finishes. Whether a pass is running *now* is
the compile job's execution state in Hopsworks, not this table's.

Every function is best-effort: a store hiccup must not fail a pass or break the
status endpoint.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from typing import Any

from sqlalchemy import func, select

from auto_ontology.dal import schema as s
from auto_ontology.dal.schema import RUN_FAILED, RUN_SUCCEEDED
from auto_ontology.dal.session import get_engine, store
from auto_ontology.dal.types import utcnow

logger = logging.getLogger(__name__)

__all__ = [
    "RUN_FAILED",
    "RUN_SUCCEEDED",
    "TableProgress",
    "get_last_failure_if_most_recent",
    "get_last_successful_run",
    "get_latest_run",
    "record_progress",
    "record_run_finish",
    "record_run_start",
]

_VALID_OUTCOMES = frozenset({RUN_SUCCEEDED, RUN_FAILED})
_history = s.semantic_compilation_history
_STAGE_LENGTH = _history.c.stage.type.length

#: The shortest time between two writes of a compiling database's table
#: counts, so a database of many quick tables does not update the row per table.
PROGRESS_INTERVAL_SECONDS = 5.0


def record_run_start() -> int | None:
    """Insert a row for a pass starting now; returns its id, or ``None`` on failure.

    Callers skip :func:`record_run_finish` when this returns ``None``, since
    there is no row to update.
    """
    try:
        with get_engine().begin() as connection:
            result = connection.execute(_history.insert().values(started_at=utcnow()))
            return int(result.inserted_primary_key[0])
    except Exception:
        logger.exception("Failed to record semantic compilation run start")
        return None


def record_progress(
    run_id: int | None, stage: str, done: int | None = None, total: int | None = None
) -> None:
    """Record where a running pass is; a no-op without a run id. A stage
    longer than the column is cut to fit."""
    if run_id is None:
        return
    try:
        store().query_write(
            _history.update()
            .where(_history.c.id == run_id)
            .values(stage=stage[:_STAGE_LENGTH], tables_done=done, tables_total=total)
        )
    except Exception:
        logger.exception(
            "Failed to record semantic compilation progress (id=%s)", run_id
        )


class TableProgress:
    """A ``(done, total)`` callback that records a compiling database's tables
    done of its tables total under ``stage``, through :func:`record_progress`.

    It writes at most once every ``interval`` seconds, except for the first
    call and for ``done == total``, which are always written: the database's
    later stages can run for minutes, and the row would otherwise show its
    tables unfinished all that time. Not thread-safe; call it from one thread.
    """

    def __init__(
        self,
        run_id: int | None,
        stage: str,
        *,
        interval: float = PROGRESS_INTERVAL_SECONDS,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._run_id = run_id
        self._stage = stage
        self._interval = interval
        self._clock = clock
        self._written_at: float | None = None

    def __call__(self, done: int, total: int) -> None:
        now = self._clock()
        if (
            self._written_at is not None
            and done < total
            and now - self._written_at < self._interval
        ):
            return
        self._written_at = now
        record_progress(self._run_id, self._stage, done, total)


def record_run_finish(run_id: int | None, outcome: str | None) -> None:
    """Mark a started run as finished with *outcome*.

    ``None`` for *run_id* or *outcome* is a no-op, leaving the row as
    :func:`record_run_start` inserted it. Raises ``ValueError`` for an outcome
    other than ``RUN_SUCCEEDED``/``RUN_FAILED``.
    """
    if run_id is None or outcome is None:
        return
    if outcome not in _VALID_OUTCOMES:
        raise ValueError(f"invalid semantic compilation run outcome: {outcome!r}")
    try:
        store().query_write(
            _history.update()
            .where(_history.c.id == run_id)
            .values(finished_at=utcnow(), status=outcome)
        )
    except Exception:
        logger.exception(
            "Failed to record semantic compilation run finish (id=%s)", run_id
        )


def _isoformat(rows: list[dict]) -> str | None:
    if rows and rows[0]["finished_at"] is not None:
        return rows[0]["finished_at"].isoformat()
    return None


def get_latest_run() -> dict[str, Any] | None:
    """The most recently started pass, or ``None`` when none has started or
    the read failed.

    Its keys are ``started_at``, ``stage``, ``tables_done``, ``tables_total``,
    ``outcome`` (``RUN_SUCCEEDED`` or ``RUN_FAILED``) and ``finished_at``, the
    timestamps in ISO 8601. ``outcome`` and ``finished_at`` are ``None`` until
    the pass finishes, and stay so for a pass that never does.
    """
    try:
        rows = store().query_read(
            select(
                _history.c.started_at,
                _history.c.finished_at,
                _history.c.status,
                _history.c.stage,
                _history.c.tables_done,
                _history.c.tables_total,
            )
            # Not by id alone: each MySQL server of an NDB cluster hands out
            # auto-increment values from a range of its own.
            .order_by(_history.c.started_at.desc(), _history.c.id.desc())
            .limit(1)
        )
    except Exception:
        logger.exception("Failed to read the latest semantic compilation run")
        return None
    if not rows:
        return None
    row = rows[0]
    finished_at = row["finished_at"]
    return {
        "started_at": row["started_at"].isoformat(),
        "stage": row["stage"],
        "tables_done": row["tables_done"],
        "tables_total": row["tables_total"],
        "outcome": row["status"],
        "finished_at": finished_at.isoformat() if finished_at is not None else None,
    }


def get_last_successful_run() -> str | None:
    """ISO 8601 timestamp of the most recently finished successful pass, or ``None``."""
    try:
        return _isoformat(
            store().query_read(
                select(_history.c.finished_at)
                .where(_history.c.status == RUN_SUCCEEDED)
                .order_by(_history.c.finished_at.desc())
                .limit(1)
            )
        )
    except Exception:
        logger.exception("Failed to read last successful semantic compilation run")
        return None


def get_last_failure_if_most_recent() -> str | None:
    """ISO 8601 timestamp of the last failed pass, only if more recent than the
    last successful one; ``None`` otherwise.

    "Failed" means the pass ran and raised; a ``NULL`` status (running,
    stopped, killed) is not a verdict and never reads as a failure.
    """
    try:
        last_success = (
            select(func.max(_history.c.finished_at))
            .where(_history.c.status == RUN_SUCCEEDED)
            .scalar_subquery()
        )
        return _isoformat(
            store().query_read(
                select(_history.c.finished_at)
                .where(
                    _history.c.status == RUN_FAILED,
                    (last_success.is_(None)) | (_history.c.finished_at > last_success),
                )
                .order_by(_history.c.finished_at.desc())
                .limit(1)
            )
        )
    except Exception:
        logger.exception("Failed to read last failed semantic compilation run")
        return None
