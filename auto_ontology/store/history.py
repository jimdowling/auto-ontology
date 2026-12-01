# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The accepted history of the relate stores: ``ontology_checkpoint`` in RonDB.

One row per checkpoint id. A row is ``uploading`` from its registration,
``accepted`` once the complete, verified checkpoint was given a generation, and
ends ``abandoned`` (never accepted), ``retired`` (accepted, then past
retention) or ``lost`` (accepted, and a recovery found its checkpoint gone).
Nothing leaves the last three states, and a row outlives its directory, so
"accepted and since pruned" is never mistaken for "never accepted". The head of a store is its accepted row with the highest
(epoch, generation), and readers take the id, the generation and the manifest's
digest from that one row. Nobody learns the head from a directory listing,
which shows unaccepted uploads too.

Every change here is one transaction that first locks the lease's row, so they
are serialised, and all but :func:`abandon_upload` require the caller's token
to be the live one. A writer that stalled past its lease therefore cannot
register, accept or mark, however far it got before.
"""

from __future__ import annotations

from collections.abc import Callable, Collection
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from sqlalchemy import literal, or_, select, text
from sqlalchemy.exc import IntegrityError

from auto_ontology.dal import schema as s
from auto_ontology.dal.ops import chunks
from auto_ontology.dal.session import store, write_transaction
from auto_ontology.store import _db
from auto_ontology.store.errors import (
    HeadMovedError,
    HistoryMissingError,
    NotUploadingError,
)
from auto_ontology.store.lease import Lease, lock_row
from auto_ontology.store.lineage import Counts

UPLOADING, ACCEPTED, ABANDONED, RETIRED, LOST = s.CHECKPOINT_STATES

#: The stores a system has, each with a lineage of its own.
STORES = ("graph", "vectors")

Row = dict[str, Any]


@dataclass(frozen=True)
class Head:
    """An accepted generation, as one history row names it."""

    id: str
    generation: int
    epoch: int
    #: ``None`` only for generation 0, which has no checkpoint.
    manifest_digest: str | None

    @property
    def initialised(self) -> bool:
        return self.generation > 0

    @property
    def position(self) -> tuple[int, int]:
        """What orders generations across a restore: a restored generation is
        newer than every generation of the epoch before it."""
        return (self.epoch, self.generation)


@dataclass(frozen=True)
class Marked:
    abandoned: tuple[str, ...]
    retired: tuple[str, ...]


def generation_zero_id(store_name: str) -> str:
    return f"{store_name}-generation-0"


def ensure_generation_zero(store_name: str) -> bool:
    """Give ``store_name`` its "not initialised" row unless it has any row.

    Returns whether the row was inserted. Never touches an existing lineage,
    so it is safe to repeat. It runs once, with the table's create step: a
    store whose rows went missing later is a recovery error
    (:class:`HistoryMissingError`), not a new system.
    """
    checkpoint = s.ontology_checkpoint
    any_row = select(literal(1)).where(checkpoint.c.store == store_name).exists()
    columns = ["id", "store", "state", "epoch", "generation"]
    columns += ["registered_at", "accepted_at"]
    first = (
        select(
            literal(generation_zero_id(store_name)),
            literal(store_name),
            literal(ACCEPTED),
            literal(0),
            literal(0),
            _db.NOW,
            _db.NOW,
        )
        .select_from(text("DUAL"))
        .where(~any_row)
    )
    try:
        return bool(_db.changed(checkpoint.insert().from_select(columns, first)))
    except IntegrityError:
        # Another caller inserted it between the check and the insert.
        return False


def _head_row(store_name: str) -> Row | None:
    checkpoint = s.ontology_checkpoint
    rows = store().query_read(
        select(
            checkpoint.c.id,
            checkpoint.c.generation,
            checkpoint.c.epoch,
            checkpoint.c.manifest_digest,
        )
        .where(checkpoint.c.store == store_name, checkpoint.c.state == ACCEPTED)
        .order_by(checkpoint.c.epoch.desc(), checkpoint.c.generation.desc())
        .limit(1)
    )
    return rows[0] if rows else None


def head(store_name: str) -> Head:
    """The store's head. Generation 0 means nothing was published yet.

    Raises :class:`HistoryMissingError` when the store has no accepted row.
    """
    row = _head_row(store_name)
    if row is None:
        raise HistoryMissingError(
            f"the history has no accepted row for the {store_name} store, not even "
            "generation 0: it was lost or restored from before the system existed"
        )
    return Head(row["id"], row["generation"], row["epoch"], row["manifest_digest"])


def row(checkpoint_id: str) -> Row | None:
    checkpoint = s.ontology_checkpoint
    rows = store().query_read(
        select(checkpoint).where(checkpoint.c.id == checkpoint_id)
    )
    return rows[0] if rows else None


def state(checkpoint_id: str) -> str | None:
    found = row(checkpoint_id)
    return found["state"] if found else None


def rows(store_name: str) -> list[Row]:
    """Every row of the store, oldest registration first."""
    checkpoint = s.ontology_checkpoint
    return store().query_read(
        select(checkpoint)
        .where(checkpoint.c.store == store_name)
        .order_by(checkpoint.c.registered_at, checkpoint.c.id)
    )


def register(
    lease: Lease,
    store_name: str,
    checkpoint_id: str,
    *,
    parent: Head,
    operation_id: str | None = None,
    publisher: str | None = None,
    origin: str | None = None,
) -> datetime:
    """Record ``checkpoint_id`` as uploading, built on ``parent``.

    Returns the registration time by the database's clock. Raises
    :class:`~auto_ontology.store.errors.LeaseLostError` unless ``lease`` is
    live.
    """
    checkpoint = s.ontology_checkpoint

    def transaction() -> datetime:
        with write_transaction():
            lease.lock()
            store().query_write(
                checkpoint.insert().values(
                    id=checkpoint_id,
                    store=store_name,
                    state=UPLOADING,
                    epoch=parent.epoch,
                    parent_id=parent.id,
                    operation_id=operation_id,
                    publisher=publisher,
                    lease_token=lease.token,
                    registered_at=_db.NOW,
                    origin=origin,
                )
            )
            written = store().query_read(
                select(checkpoint.c.registered_at).where(
                    checkpoint.c.id == checkpoint_id
                )
            )
            return written[0]["registered_at"]

    return _db.retrying(transaction)


def accept(
    lease: Lease,
    store_name: str,
    checkpoint_id: str,
    *,
    expected: Head,
    manifest_digest: str,
    counts: Counts,
    new_epoch: bool = False,
) -> Head:
    """Make the upload ``checkpoint_id`` the head, one generation after
    ``expected``, in one transaction. With ``new_epoch`` it also starts the
    next epoch.

    The caller has verified what the store root holds under that id. Raises
    :class:`~auto_ontology.store.errors.LeaseLostError` unless ``lease`` is
    live by the database's clock, :class:`HeadMovedError` when the head is not
    ``expected`` or not the parent the upload was registered with, and
    :class:`NotUploadingError` when the row is no longer uploading. Any other
    error leaves the outcome unknown until the row is read again.
    """
    checkpoint = s.ontology_checkpoint
    accepted = Head(
        id=checkpoint_id,
        generation=expected.generation + 1,
        epoch=expected.epoch + 1 if new_epoch else expected.epoch,
        manifest_digest=manifest_digest,
    )

    def transaction() -> Head:
        with write_transaction():
            lease.lock()
            current = _head_row(store_name)
            if (
                current is None
                or current["id"] != expected.id
                or current["generation"] != expected.generation
            ):
                raise HeadMovedError(
                    f"the head of the {store_name} store is no longer generation "
                    f"{expected.generation} ({expected.id})"
                )
            upload = store().query_read(
                select(checkpoint.c.state, checkpoint.c.parent_id)
                .where(checkpoint.c.id == checkpoint_id)
                .with_for_update()
            )
            if not upload or upload[0]["state"] != UPLOADING:
                raise NotUploadingError(
                    f"checkpoint {checkpoint_id} is "
                    f"{upload[0]['state'] if upload else 'not registered'}"
                )
            if upload[0]["parent_id"] != expected.id:
                raise HeadMovedError(
                    f"checkpoint {checkpoint_id} was registered on "
                    f"{upload[0]['parent_id']}, not on the head {expected.id}"
                )
            updated = _db.changed(
                checkpoint.update()
                .where(
                    checkpoint.c.id == checkpoint_id, checkpoint.c.state == UPLOADING
                )
                .values(
                    state=ACCEPTED,
                    generation=accepted.generation,
                    epoch=accepted.epoch,
                    accepted_at=_db.NOW,
                    manifest_digest=manifest_digest,
                    node_count=counts.node_count,
                    relationship_count=counts.relationship_count,
                    counts=counts.to_json(),
                )
            )
            if updated != 1:
                raise NotUploadingError(
                    f"accepting checkpoint {checkpoint_id} changed {updated} rows"
                )
            return accepted

    return _db.retrying(transaction)


def abandon_upload(lease: Lease, checkpoint_id: str) -> str | None:
    """Give up the upload ``checkpoint_id``; returns the row's state afterwards.

    For the writer that registered it. Needs no live lease: abandoning an
    upload only ever stops it from being accepted. The state returned is
    ``abandoned`` unless the row had already left ``uploading``, in particular
    ``accepted`` when an acceptance whose reply was lost did land. ``None``
    when the id was never registered.
    """
    checkpoint = s.ontology_checkpoint

    def transaction() -> str | None:
        with write_transaction():
            lock_row(lease.name)
            store().query_write(
                checkpoint.update()
                .where(
                    checkpoint.c.id == checkpoint_id, checkpoint.c.state == UPLOADING
                )
                .values(state=ABANDONED)
            )
            return state(checkpoint_id)

    return _db.retrying(transaction)


def mark(
    lease: Lease,
    store_name: str,
    past_retention: Callable[[list[Row], datetime], Collection[str]],
) -> Marked:
    """Mark the store's garbage, in one transaction under the live lease.

    Uploads registered under another token than ``lease``'s become abandoned:
    their writers no longer hold the lease, and an abandoned upload can no
    longer be accepted. ``past_retention`` is given the accepted rows above
    generation 0 and the database's time, and the ids it returns become
    retired, the head excepted whatever it returns. It is called with the
    lease's row locked, which other writers wait on for about a second at
    most, so it must only compute. Raises
    :class:`~auto_ontology.store.errors.LeaseLostError` unless ``lease`` is
    live, so a collector that stalled marks nothing.
    """
    checkpoint = s.ontology_checkpoint

    def transaction() -> Marked:
        with write_transaction():
            lease.lock()
            now = store().query_read(select(_db.NOW.label("now")))[0]["now"]
            uploads = [
                found["id"]
                for found in store().query_read(
                    select(checkpoint.c.id).where(
                        checkpoint.c.store == store_name,
                        checkpoint.c.state == UPLOADING,
                        or_(
                            checkpoint.c.lease_token.is_(None),
                            checkpoint.c.lease_token != lease.token,
                        ),
                    )
                )
            ]
            accepted = store().query_read(
                select(
                    checkpoint.c.id,
                    checkpoint.c.generation,
                    checkpoint.c.epoch,
                    checkpoint.c.accepted_at,
                ).where(
                    checkpoint.c.store == store_name,
                    checkpoint.c.state == ACCEPTED,
                    checkpoint.c.generation > 0,
                )
            )
            newest = max(
                accepted,
                key=lambda found: (found["epoch"], found["generation"]),
                default=None,
            )
            chosen = set(past_retention(accepted, now))
            retire = [
                found["id"]
                for found in accepted
                if found["id"] in chosen and found is not newest
            ]
            for batch in chunks(uploads):
                store().query_write(
                    checkpoint.update()
                    .where(checkpoint.c.id.in_(batch), checkpoint.c.state == UPLOADING)
                    .values(state=ABANDONED)
                )
            for batch in chunks(retire):
                store().query_write(
                    checkpoint.update()
                    .where(checkpoint.c.id.in_(batch), checkpoint.c.state == ACCEPTED)
                    .values(state=RETIRED)
                )
            return Marked(tuple(uploads), tuple(retire))

    return _db.retrying(transaction)


def mark_lost(
    lease: Lease, store_name: str, checkpoint_ids: Collection[str]
) -> tuple[str, ...]:
    """Mark accepted generations of the store as lost, in one transaction
    under the live lease; returns the ids marked.

    For a recovery that found their checkpoints gone from the store root. The
    head is never marked, whatever is passed: a store whose head is gone gets
    a head again first, from a restore. Ids that are not accepted generations
    of the store are skipped. Raises
    :class:`~auto_ontology.store.errors.LeaseLostError` unless ``lease`` is
    live.
    """
    checkpoint = s.ontology_checkpoint

    def transaction() -> tuple[str, ...]:
        with write_transaction():
            lease.lock()
            current = _head_row(store_name)
            lost = [
                found["id"]
                for batch in chunks(sorted(checkpoint_ids))
                for found in store().query_read(
                    select(checkpoint.c.id).where(
                        checkpoint.c.id.in_(batch),
                        checkpoint.c.store == store_name,
                        checkpoint.c.state == ACCEPTED,
                        checkpoint.c.generation > 0,
                    )
                )
                if current is None or found["id"] != current["id"]
            ]
            for batch in chunks(lost):
                store().query_write(
                    checkpoint.update()
                    .where(checkpoint.c.id.in_(batch), checkpoint.c.state == ACCEPTED)
                    .values(state=LOST)
                )
            return tuple(lost)

    return _db.retrying(transaction)
