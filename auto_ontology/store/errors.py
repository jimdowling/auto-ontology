# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What the lineage of a relate store can refuse, by cause."""

from __future__ import annotations

from datetime import datetime


class StoreError(RuntimeError):
    """A lineage operation was refused or failed; the head is as it was."""


class LeaseHeldError(StoreError):
    """Another acquisition of the lease is live.

    ``holder`` and ``expires_at`` describe it, and ``retry_after`` is the
    seconds until it expires unless renewed, all by the database's clock. They
    are ``None`` when the row could not be read after the refusal.
    """

    def __init__(
        self,
        name: str,
        holder: str | None = None,
        expires_at: datetime | None = None,
        retry_after: float | None = None,
    ) -> None:
        self.name = name
        self.holder = holder
        self.expires_at = expires_at
        self.retry_after = retry_after
        if holder is None or expires_at is None:
            message = f"the {name} lease is held"
        else:
            message = (
                f"the {name} lease is held by {holder} "
                f"until {expires_at:%Y-%m-%d %H:%M:%S} UTC"
            )
        super().__init__(message)


class LeaseLostError(StoreError):
    """This acquisition of the lease expired, was released or was taken over."""


class HistoryMissingError(StoreError):
    """The history has no accepted row for the store, not even generation 0.

    A recovery error: a migrated system always has generation 0, so the history
    was lost or restored from before the system existed.
    """


class NotInitialisedError(StoreError):
    """The store is at generation 0: nothing was ever published."""


class HeadMovedError(StoreError):
    """The head is no longer the generation the upload was built on."""


class NotUploadingError(StoreError):
    """The upload's row is not in the uploading state, so it cannot be accepted."""


class CheckpointError(StoreError):
    """A checkpoint directory does not match its publication manifest."""


class CheckpointMissingError(CheckpointError):
    """The directory is not there, or holds no file."""


class CheckpointIncompleteError(CheckpointError):
    """The manifest, or a file it lists, is absent or shorter than recorded."""


class CheckpointCorruptError(CheckpointError):
    """The directory is all there and differs from what was published."""


class CheckoutError(StoreError):
    """No verified copy of the head could be made before the deadline."""


class RetiredWhileCopyingError(CheckoutError):
    """Every head that was resolved was retired and deleted during its copy."""


class HeadCorruptError(CheckoutError):
    """The head's directory fails verification although the history still accepts it."""


class UnknownCheckpointError(StoreError):
    """The checkpoint was written for a graph model, by a relate version or in
    a store format that this process does not know."""


class LegacyStoreError(StoreError):
    """The system directory holds the graph of the earlier layout, so the
    system has an ontology already and is not a new one."""


class ForeignCheckpointError(StoreError):
    """The checkpoint was published by another system, or for another store."""


class CandidateDiscardedError(StoreError):
    """The writer has no candidate: a publish failed, or the context is closed."""


class ServiceStoppedError(StoreError):
    """The graph service is not running, or the generation asked for was
    closed because the request that pinned it has ended."""
