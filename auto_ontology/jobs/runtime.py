# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What every pipeline job shares: the schema check and the pipeline lease.

The lease itself is :mod:`auto_ontology.store.lease`: one row in ``job_lease``,
taken with a token of its own, renewed from a background thread, expired by the
database's clock. A job killed with its pod stops renewing, so its lease
expires after :data:`LEASE_SECONDS` and the next run proceeds.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

from auto_ontology.dal.schema_version import require_current_schema
from auto_ontology.store import lease as leases
from auto_ontology.store.errors import LeaseHeldError
from auto_ontology.store.lease import (
    LEASE_SECONDS,
    PIPELINE_LEASE,
    RENEW_SECONDS,
    default_holder,
)

WAIT_POLL_SECONDS = leases.POLL_SECONDS

__all__ = [
    "LEASE_SECONDS",
    "PIPELINE_LEASE",
    "RENEW_SECONDS",
    "WAIT_POLL_SECONDS",
    "LeaseHeldError",
    "acquire",
    "pipeline_lease",
    "release",
    "renew",
]

#: The acquisitions made through the holder-keyed calls below, which have no
#: lease object to hand back.
_acquired: dict[tuple[str, str], leases.Lease] = {}


def acquire(name: str, holder: str) -> bool:
    """Take the lease if it is free or expired; returns whether this call got it."""
    lease = leases.try_acquire(name, holder, LEASE_SECONDS)
    if lease is None:
        return False
    _acquired[(name, holder)] = lease
    return True


def renew(name: str, holder: str) -> bool:
    """Extend the lease ``holder`` took with :func:`acquire`; returns False
    when that acquisition no longer has it."""
    lease = _acquired.get((name, holder))
    return lease is not None and lease.renew()


def release(name: str, holder: str) -> None:
    lease = _acquired.pop((name, holder), None)
    if lease is not None:
        lease.release()


@contextmanager
def pipeline_lease(wait_seconds: float = 0) -> Iterator[None]:
    """Hold the pipeline lease for the block. Raises :class:`LeaseHeldError`
    when another holder still has it after ``wait_seconds``, and the schema
    error when the schema is behind."""
    require_current_schema()
    with leases.held(
        PIPELINE_LEASE,
        default_holder(),
        wait_seconds=wait_seconds,
        ttl_seconds=LEASE_SECONDS,
        renew_seconds=RENEW_SECONDS,
        poll_seconds=WAIT_POLL_SECONDS,
    ):
        yield
