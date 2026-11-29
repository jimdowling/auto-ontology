# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The statement pieces the lease and the history share.

Every time either of them stores or compares is the database's UTC clock, read
inside the statement: pods' clocks differ, and a lease judged by one of them
does not fence.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, TypeVar

from sqlalchemy import ColumnElement, func, literal_column, select
from sqlalchemy.exc import DBAPIError

from auto_ontology.dal.ops import mysql_errno
from auto_ontology.dal.session import store, write_transaction
from auto_ontology.dal.types import UTCDateTime

T = TypeVar("T")

#: UTC, because that is what ``UTCDateTime`` columns hold; ``NOW(6)`` is in the
#: session's time zone.
NOW: ColumnElement[Any] = literal_column("UTC_TIMESTAMP(6)", type_=UTCDateTime)

LOCK_WAIT_TIMEOUT = 1205
DEADLOCK = 1213
#: NDB gives up on a row lock after about 1.2 s
#: (``TransactionDeadlockDetectionTimeout``) and reports it as one of these.
LOCK_ERRORS = (LOCK_WAIT_TIMEOUT, DEADLOCK)

_LOCK_ATTEMPTS = 3


def after(seconds: float) -> ColumnElement[Any]:
    """The database's UTC time ``seconds`` from now."""
    microseconds = int(seconds * 1_000_000)
    return literal_column(
        f"TIMESTAMPADD(MICROSECOND, {microseconds}, UTC_TIMESTAMP(6))",
        type_=UTCDateTime,
    )


def changed(statement: Any) -> int:
    """Run an insert, update or delete and return the rows it matched."""
    # ROW_COUNT() answers for the connection's previous statement, so both
    # have to run on one.
    with write_transaction():
        store().query_write(statement)
        return int(store().query_read(select(func.row_count().label("n")))[0]["n"])


def retrying(transaction: Callable[[], T]) -> T:
    """Run ``transaction``, again when it lost a wait for a row lock.

    ``transaction`` must be one whole database transaction with no effect
    outside it.
    """
    attempts = _LOCK_ATTEMPTS
    while True:
        attempts -= 1
        try:
            return transaction()
        except DBAPIError as exc:
            if attempts == 0 or mysql_errno(exc) not in LOCK_ERRORS:
                raise
