# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Garbage collection of a store root, in two steps.

A collector that reads the history, stalls past its lease and then deletes
"what the history does not name" would delete a head accepted meanwhile. So
deletion never works from a reading of the history that can be stale. First
:func:`mark`, under the locked lease row with a live token, turns specific ids
into ``abandoned`` or ``retired``, states nothing leaves. Then :func:`sweep`
deletes only directories whose row is in one of them, which is safe at any
later time and for anyone. A directory with no row is reported and left alone,
which also covers a RonDB restored to an earlier time than HopsFS. What is
left of a generation a recovery marked lost is left alone too.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime, timedelta

from auto_ontology.store import history
from auto_ontology.store.history import ABANDONED, RETIRED, Marked, Row
from auto_ontology.store.lease import Lease
from auto_ontology.store.lineage import Lineage

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Retention:
    """Which accepted generations are kept: the last ``generations``, every
    one accepted within ``younger_than``, and the last accepted on each of the
    ``daily`` UTC days before today."""

    generations: int = 5
    younger_than: timedelta = timedelta(hours=1)
    daily: int = 7


GRAPH_RETENTION = Retention()
#: The vectors can be rebuilt from the graph: the current and the previous
#: checkpoint are enough.
VECTORS_RETENTION = Retention(generations=2, younger_than=timedelta(0), daily=0)


@dataclass(frozen=True)
class Swept:
    deleted: tuple[str, ...]
    #: Directories whose id the history does not know. Left alone.
    unregistered: tuple[str, ...]


def retained(accepted: list[Row], now: datetime, retention: Retention) -> set[str]:
    """The ids of ``accepted`` that ``retention`` keeps at ``now``.

    Each row needs ``id``, ``epoch``, ``generation`` and ``accepted_at``.
    """
    newest_first = sorted(
        accepted, key=lambda row: (row["epoch"], row["generation"]), reverse=True
    )
    keep = {row["id"] for row in newest_first[: retention.generations]}
    keep |= {
        row["id"]
        for row in accepted
        if row["accepted_at"] > now - retention.younger_than
    }
    days = {now.date() - timedelta(days=back) for back in range(1, retention.daily + 1)}
    last_of_day: dict[object, Row] = {}
    for row in newest_first:
        last_of_day.setdefault(row["accepted_at"].date(), row)
    keep |= {row["id"] for day, row in last_of_day.items() if day in days}
    return keep


def mark(
    lineage: Lineage, lease: Lease, retention: Retention = GRAPH_RETENTION
) -> Marked:
    """Mark what the store no longer needs, under the live lease: uploads of
    other writers become abandoned, accepted generations past ``retention``
    become retired. Deletes nothing.

    Raises :class:`~auto_ontology.store.errors.LeaseLostError` unless
    ``lease`` is live by the database's clock.
    """
    return history.mark(
        lease,
        lineage.store,
        lambda accepted, now: (
            {row["id"] for row in accepted} - retained(accepted, now, retention)
        ),
    )


def sweep(lineage: Lineage) -> Swept:
    """Delete the directories of the store root whose row is abandoned or
    retired. Needs no lease and is safe at any time, from any process."""
    deleted: list[str] = []
    unregistered: list[str] = []
    for checkpoint_id in lineage.files.checkpoint_ids():
        row = history.row(checkpoint_id)
        if row is None:
            unregistered.append(checkpoint_id)
        elif row["store"] == lineage.store and row["state"] in (ABANDONED, RETIRED):
            lineage.files.remove(checkpoint_id)
            deleted.append(checkpoint_id)
    if unregistered:
        logger.warning(
            "The %s store of %s holds directories the history does not know, "
            "left alone: %s",
            lineage.store,
            lineage.system,
            ", ".join(unregistered),
        )
    return Swept(tuple(deleted), tuple(unregistered))


def collect(
    lineage: Lineage, lease: Lease, retention: Retention = GRAPH_RETENTION
) -> tuple[Marked, Swept]:
    """:func:`mark`, then :func:`sweep`."""
    return mark(lineage, lease, retention), sweep(lineage)
