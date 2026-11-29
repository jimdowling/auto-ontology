# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Publishing: what a generation records, and that a failure never moves the head."""

from __future__ import annotations

from pathlib import Path

import pytest
import relate

from auto_ontology.store import history, manifest
from auto_ontology.store import publish as publishing
from auto_ontology.store.checkout import checkout
from auto_ontology.store.errors import CheckpointCorruptError, StoreError
from auto_ontology.store.files import CHECKPOINT_PREFIX, LocalFileStore
from auto_ontology.store.lineage import Lineage
from auto_ontology.store.tests import support
from auto_ontology.store.writer import first_start, writer

pytestmark = pytest.mark.database


def _root(lineage: Lineage) -> Path:
    return lineage.files.root


def _directories(lineage: Lineage) -> list[str]:
    return sorted(entry.name for entry in _root(lineage).iterdir())


def test_first_start_publishes_generation_one_with_a_manifest(
    lineage: Lineage, tmp_path: Path
) -> None:
    head = first_start(lineage, tmp_path / "base", support.schema, **support.QUICK)

    assert (head.generation, head.epoch) == (1, 0)
    assert history.head("graph") == head
    assert _directories(lineage) == [f"{CHECKPOINT_PREFIX}{head.id}"]

    row = history.row(head.id)
    assert row["state"] == history.ACCEPTED
    assert row["parent_id"] == history.generation_zero_id("graph")
    assert row["operation_id"] == "first-start"
    assert (row["node_count"], row["relationship_count"]) == (0, 0)

    document, digest = manifest.read(_root(lineage) / f"{CHECKPOINT_PREFIX}{head.id}")
    assert digest == head.manifest_digest == row["manifest_digest"]
    assert document.system == support.SYSTEM
    assert (document.generation, document.parent_id) == (1, row["parent_id"])
    assert document.published_at == row["registered_at"]
    assert document.relate_version == relate.__version__
    assert document.store_format == 5
    assert "manifest.json" in {entry.name for entry in document.files}
    assert manifest.MANIFEST_NAME not in {entry.name for entry in document.files}


def test_a_publish_records_counts_and_leaves_a_header_only_log(
    started: Lineage, tmp_path: Path
) -> None:
    with writer(started, tmp_path / "base", **support.QUICK) as context:
        support.add_table(context, "orders")
        support.add_table(context, "customers")
        context.execute(
            "MATCH (a:Table {id: 'orders'}), (b:Table {id: 'customers'}) "
            "CREATE (a)-[:JOIN]->(b)"
        )
        head = context.publish("op-7")
        # The candidate is open again and takes more writes.
        support.add_table(context, "unpublished")

    assert head.generation == 2
    row = history.row(head.id)
    assert row["operation_id"] == "op-7"
    assert row["counts"] == {
        "nodes": {"Table": 2},
        "relationships": {"JOIN": 1},
        "node_count": 2,
        "relationship_count": 1,
    }
    copy = checkout(started, tmp_path / "copy")
    assert copy.head == head
    assert support.tables(copy.path) == ["customers", "orders"]
    assert [log.stat().st_size for log in (copy.path / "wal").glob("*.log")] == [8]


def test_an_upload_corrupted_at_the_same_length_is_refused(
    started: Lineage, tmp_path: Path
) -> None:
    before = history.head("graph")

    def flip_a_byte(checkpoint_id: str) -> None:
        directory = _root(started) / f"{CHECKPOINT_PREFIX}{checkpoint_id}"
        [shard] = (directory / "nodes").iterdir()
        content = bytearray(shard.read_bytes())
        content[len(content) // 2] ^= 0xFF
        shard.write_bytes(content)

    files = support.Hooked(LocalFileStore(_root(started)), "upload", after=flip_a_byte)
    corrupting = support.lineage_at(_root(started), files)
    with writer(corrupting, tmp_path / "base", **support.QUICK) as context:
        support.add_table(context, "orders")
        with pytest.raises(CheckpointCorruptError, match="sha256"):
            context.publish()
        with pytest.raises(StoreError):
            context.execute("MATCH (n) RETURN count(n) AS n")

    [refused] = files.calls
    assert history.state(refused) == history.ABANDONED
    assert history.head("graph") == before
    assert _directories(started) == [f"{CHECKPOINT_PREFIX}{before.id}"]


def test_an_upload_that_fails_is_withdrawn_and_reset_goes_on(
    started: Lineage, tmp_path: Path
) -> None:
    before = history.head("graph")
    fail = [True]

    def break_once(checkpoint_id: str) -> None:
        if fail.pop():
            fail.append(False)
            raise OSError("the mount went away")

    files = support.Hooked(LocalFileStore(_root(started)), "upload", before=break_once)
    with writer(
        support.lineage_at(_root(started), files), tmp_path / "base", **support.QUICK
    ) as context:
        support.add_table(context, "lost")
        with pytest.raises(OSError, match="mount"):
            context.publish()
        assert history.head("graph") == before

        context.reset()
        assert context.execute("MATCH (t:Table) RETURN count(t) AS n") == [{"n": 0}]
        support.add_table(context, "kept")
        after = context.publish()

    assert after.generation == before.generation + 1
    assert [history.state(checkpoint_id) for checkpoint_id in files.calls] == [
        history.ABANDONED,
        history.ACCEPTED,
    ]
    assert support.tables(checkout(started, tmp_path / "copy").path) == ["kept"]


def test_an_acceptance_whose_reply_was_lost_is_a_success(
    started: Lineage, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    accept = history.accept

    def accept_then_lose_the_reply(*args: object, **kwargs: object) -> None:
        accept(*args, **kwargs)
        raise ConnectionError("the reply was lost")

    monkeypatch.setattr(publishing.history, "accept", accept_then_lose_the_reply)
    with writer(started, tmp_path / "base", **support.QUICK) as context:
        support.add_table(context, "orders")
        head = context.publish()

    assert head == history.head("graph")
    assert head.generation == 2
    assert support.tables(checkout(started, tmp_path / "copy").path) == ["orders"]


def test_an_upload_whose_row_cannot_be_marked_is_left_for_the_collector(
    started: Lineage, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from auto_ontology.store import garbage
    from auto_ontology.store import lease as leases

    before = history.head("graph")

    def no_answer(*args: object, **kwargs: object) -> None:
        raise ConnectionError("no answer")

    with writer(started, tmp_path / "base", **support.QUICK) as context:
        support.add_table(context, "orders")
        monkeypatch.setattr(publishing.history, "accept", no_answer)
        monkeypatch.setattr(publishing.history, "abandon_upload", no_answer)
        with pytest.raises(ConnectionError):
            context.publish()
        monkeypatch.undo()

    # Nobody knows whether it was accepted, so nothing was deleted.
    [left] = [row["id"] for row in history.rows("graph") if row["generation"] is None]
    assert history.state(left) == history.UPLOADING
    assert f"{CHECKPOINT_PREFIX}{left}" in _directories(started)
    assert history.head("graph") == before

    with leases.held(**support.QUICK) as lease:
        marked, swept = garbage.collect(started, lease)
    assert (marked.abandoned, swept.deleted) == ((left,), (left,))
    assert _directories(started) == [f"{CHECKPOINT_PREFIX}{before.id}"]


def test_an_abandoned_upload_can_no_longer_be_accepted(
    started: Lineage, tmp_path: Path
) -> None:
    from auto_ontology.store import lease as leases
    from auto_ontology.store.errors import NotUploadingError
    from auto_ontology.store.lineage import Counts

    base = history.head("graph")
    with leases.held(**support.QUICK) as lease:
        history.register(lease, "graph", "upload-1", parent=base)
        assert history.abandon_upload(lease, "upload-1") == history.ABANDONED
        with pytest.raises(NotUploadingError):
            history.accept(
                lease,
                "graph",
                "upload-1",
                expected=base,
                manifest_digest="0" * 64,
                counts=Counts({}, {}, 0, 0),
            )
    assert history.head("graph") == base
