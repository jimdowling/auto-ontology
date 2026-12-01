# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Publishing a closed store as the next generation of its lineage.

The checkpoint is complete in the store root and verified there before the
history can name it. So the head never names something that cannot be opened,
nothing ever needs repair, and a publish that fails leaves a directory no
reader is ever told about.
"""

from __future__ import annotations

import logging
import shutil
import tempfile
from pathlib import Path

import relate

from auto_ontology.store import history, manifest
from auto_ontology.store.errors import CheckpointCorruptError
from auto_ontology.store.history import ABANDONED, ACCEPTED, Head
from auto_ontology.store.lease import Lease
from auto_ontology.store.lineage import Counts, Lineage, new_checkpoint_id

logger = logging.getLogger(__name__)


def _verify_upload(
    lineage: Lineage,
    checkpoint_id: str,
    document: manifest.Manifest,
    digest: str,
    scratch: Path | None,
    opened: bool,
) -> None:
    if scratch is not None:
        scratch.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="verify-", dir=scratch))
    try:
        download = work / "checkpoint"
        expected = [manifest.MANIFEST_NAME, *(entry.name for entry in document.files)]
        lineage.files.fetch_independent(checkpoint_id, download, expected)
        manifest.verify(download, digest)
        if opened:
            return
        try:
            found = manifest.count(download)
        except relate.Error as exc:
            raise CheckpointCorruptError(
                f"the upload of checkpoint {checkpoint_id} does not open: {exc}"
            ) from exc
        if found != document.counts:
            raise CheckpointCorruptError(
                f"the upload of checkpoint {checkpoint_id} holds {found}, "
                f"its manifest says {document.counts}"
            )
    finally:
        shutil.rmtree(work, ignore_errors=True)


def _withdraw(lineage: Lineage, lease: Lease, checkpoint_id: str) -> Head | None:
    """Abandon an upload and delete its directory.

    Returns the head the upload became when its row turns out to be accepted,
    which an acceptance whose reply was lost leaves behind. The directory is
    deleted only once the row says the upload is abandoned: while the row
    cannot be read it is left for the collector, since deleting an accepted
    checkpoint is the one thing that must not happen.
    """
    try:
        state = history.abandon_upload(lease, checkpoint_id)
        if state == ABANDONED:
            lineage.files.remove(checkpoint_id)
        elif state == ACCEPTED and (found := history.row(checkpoint_id)):
            return Head(
                found["id"],
                found["generation"],
                found["epoch"],
                found["manifest_digest"],
            )
    except Exception:
        logger.exception(
            "Could not withdraw checkpoint %s; the collector removes it once "
            "its row is marked",
            checkpoint_id,
        )
    return None


def publish(
    lineage: Lineage,
    lease: Lease,
    candidate: Path,
    base: Head,
    *,
    operation_id: str | None = None,
    counts: Counts | None = None,
    new_epoch: bool = False,
    origin: str | None = None,
    scratch: Path | None = None,
    opened: bool = False,
) -> Head:
    """Publish the store in ``candidate`` as the generation after ``base``.

    ``candidate`` must hold a CLOSED relate store, which leaves a header-only
    log, and nothing may open it writable until this returns: its files are
    hashed, copied and compared. ``base`` is the head the candidate was
    checked out from. ``counts`` is what the store held when it was closed,
    counted here through a read-only open when omitted. The publication
    manifest is written into ``candidate``. ``scratch`` is where the upload is
    downloaded for verification, by default the system's temporary directory.

    The download is compared with the manifest file by file, and then opened
    read-only and counted, which is what shows that the checkpoint opens.
    ``opened`` says that the caller has done that already: ``counts`` come
    from a read-only open of the closed ``candidate``, whose bytes the
    comparison shows the download to be, so the download is not opened again.

    Raises :class:`~auto_ontology.store.errors.LeaseLostError`,
    :class:`~auto_ontology.store.errors.CheckpointError` when what the store
    root holds after the upload is not what was written,
    :class:`~auto_ontology.store.errors.HeadMovedError`,
    :class:`~auto_ontology.store.errors.NotUploadingError`, or whatever the
    file store or the database raised. After any of them the head is unchanged
    and the upload is abandoned and removed, or left for the collector when
    its row could not be marked. One exception: an acceptance that failed
    without the database saying why may have landed, and is returned as a
    success if the history shows it did. The candidate must not be published
    again after a failure, since the outcome of its first publish decides what
    it would be built on.
    """
    checkpoint_id = new_checkpoint_id()
    registered_at = history.register(
        lease,
        lineage.store,
        checkpoint_id,
        parent=base,
        operation_id=operation_id,
        publisher=lease.holder,
        origin=origin,
    )
    try:
        if counts is None:
            counts = manifest.count(candidate)
        document = manifest.Manifest(
            system=lineage.system,
            store=lineage.store,
            checkpoint_id=checkpoint_id,
            generation=base.generation + 1,
            epoch=base.epoch + 1 if new_epoch else base.epoch,
            parent_id=base.id,
            operation_id=operation_id,
            published_at=registered_at,
            publisher=lease.holder,
            model=lineage.model,
            relate_version=relate.__version__,
            store_format=manifest.store_format(candidate),
            counts=counts,
            files=manifest.scan(candidate),
            origin=origin,
        )
        digest = manifest.write(candidate, document)
        lineage.files.upload(candidate, checkpoint_id)
        _verify_upload(lineage, checkpoint_id, document, digest, scratch, opened)
    except BaseException:
        _withdraw(lineage, lease, checkpoint_id)
        raise
    try:
        return history.accept(
            lease,
            lineage.store,
            checkpoint_id,
            expected=base,
            manifest_digest=digest,
            counts=counts,
            new_epoch=new_epoch,
        )
    except BaseException:
        accepted = _withdraw(lineage, lease, checkpoint_id)
        if accepted is None:
            raise
        logger.warning(
            "Checkpoint %s was accepted although its acceptance raised", checkpoint_id
        )
        return accepted
