# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The history's own rules, and the schema steps that carry it."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import pytest
from sqlalchemy.exc import DBAPIError, IntegrityError

from auto_ontology.dal import migrations
from auto_ontology.dal import schema as s
from auto_ontology.dal.session import store
from auto_ontology.store import _db, history
from auto_ontology.store import lease as leases
from auto_ontology.store.errors import (
    HeadMovedError,
    HistoryMissingError,
    LeaseLostError,
    NotUploadingError,
)
from auto_ontology.store.lineage import Counts
from auto_ontology.store.tests import support

EMPTY = Counts({}, {}, 0, 0)


def _accept(
    lease: leases.Lease, checkpoint_id: str, expected: history.Head
) -> history.Head:
    return history.accept(
        lease,
        "graph",
        checkpoint_id,
        expected=expected,
        manifest_digest=checkpoint_id.ljust(64, "0"),
        counts=EMPTY,
    )


def _generations() -> list[tuple[str, int | None, str]]:
    return [
        (row["id"], row["generation"], row["state"]) for row in history.rows("graph")
    ]


def test_an_added_column_stays_out_of_its_tables_create_step() -> None:
    added = {
        (table.name, column.name): column.info[s.ADDED_BY]
        for table in s.METADATA.tables.values()
        for column in table.columns
        if s.ADDED_BY in column.info
    }
    assert added[(s.job_lease.name, "token")] == "alter:job_lease:token"
    alterations = {step.id: step for step in migrations.ALTERATIONS}
    creates = {step.table: step for step in migrations.steps() if step.kind == "create"}
    for (table, column), step_id in added.items():
        assert alterations[step_id].table == table
        assert f"ADD COLUMN `{column}`" in alterations[step_id].sql
        assert column not in creates[table].sql
    # What the first release recorded for the lease's table.
    assert creates[s.job_lease.name].sql == (
        "name VARCHAR(128) CHARACTER SET utf8mb4 COLLATE utf8mb4_bin NOT NULL, "
        "holder VARCHAR(255) CHARACTER SET utf8mb4 COLLATE utf8mb4_bin NOT NULL, "
        "expires_at DATETIME(6) NOT NULL, CONSTRAINT pk_job_lease PRIMARY KEY (name)"
    )


@pytest.mark.database
def test_the_migrated_store_has_the_history_and_the_token() -> None:
    applied = migrations.applied_steps()
    assert {"create:ontology_checkpoint", "alter:job_lease:token"} <= applied
    columns = {
        row["COLUMN_NAME"]
        for row in store().query_read(
            "SELECT COLUMN_NAME FROM information_schema.COLUMNS "
            "WHERE TABLE_SCHEMA = DATABASE() AND TABLE_NAME = :name",
            {"name": s.job_lease.name},
        )
    }
    assert columns == {"name", "holder", "expires_at", "token"}


class _NoDDL:
    def create_table(self, name: str, definition: str) -> None:
        pass

    def alter_table(self, name: str, alteration: str) -> None:
        pass


def _run_the_create_step_again() -> None:
    store().query_write(
        s.schema_version.delete().where(
            s.schema_version.c.step == "create:ontology_checkpoint"
        )
    )
    assert migrations.migrate(_NoDDL()) == ["create:ontology_checkpoint"]


@pytest.mark.database
def test_the_create_step_seeds_generation_zero_for_every_store() -> None:
    store().query_write(s.ontology_checkpoint.delete())
    _run_the_create_step_again()

    for store_name in history.STORES:
        head = history.head(store_name)
        assert head == history.Head(history.generation_zero_id(store_name), 0, 0, None)
        assert not head.initialised
        [row] = history.rows(store_name)
        assert row["state"] == history.ACCEPTED
        assert row["registered_at"] == row["accepted_at"]


@pytest.mark.database
def test_generation_zero_never_lands_on_an_existing_lineage(
    clean_history: None,
) -> None:
    assert not history.ensure_generation_zero("graph")
    with ThreadPoolExecutor(4) as pool:
        assert (
            list(pool.map(history.ensure_generation_zero, ["graph"] * 8)) == [False] * 8
        )
    zero = history.head("graph")

    with leases.held(**support.QUICK) as lease:
        history.register(lease, "graph", "c1", parent=zero)
        one = _accept(lease, "c1", zero)
    # A lineage that lost its generation 0 row is still a lineage.
    store().query_write(
        s.ontology_checkpoint.delete().where(s.ontology_checkpoint.c.id == zero.id)
    )
    assert not history.ensure_generation_zero("graph")
    _run_the_create_step_again()

    assert _generations() == [("c1", 1, history.ACCEPTED)]
    assert history.head("graph") == one


@pytest.mark.database
def test_a_store_without_rows_is_a_recovery_error(clean_history: None) -> None:
    store().query_write(s.ontology_checkpoint.delete())
    with pytest.raises(HistoryMissingError, match="lost or restored"):
        history.head("graph")


@pytest.mark.database
def test_acceptance_gives_the_next_generation_to_one_upload_per_head(
    clean_history: None,
) -> None:
    zero = history.head("graph")
    with leases.held(**support.QUICK) as lease:
        history.register(lease, "graph", "c1", parent=zero, operation_id="op-1")
        history.register(lease, "graph", "c2", parent=zero)
        assert history.head("graph") == zero

        one = _accept(lease, "c1", zero)
        assert one == history.Head("c1", 1, 0, "c1".ljust(64, "0"))
        assert history.head("graph") == one

        with pytest.raises(NotUploadingError, match="accepted"):
            _accept(lease, "c1", one)
        # Built on generation 0, which is no longer the head.
        with pytest.raises(HeadMovedError):
            _accept(lease, "c2", zero)
        with pytest.raises(HeadMovedError, match="registered on"):
            _accept(lease, "c2", one)
        with pytest.raises(NotUploadingError, match="not registered"):
            _accept(lease, "c3", one)

        history.register(lease, "graph", "c4", parent=one)
        two = history.accept(
            lease,
            "graph",
            "c4",
            expected=one,
            manifest_digest="4" * 64,
            counts=EMPTY,
            new_epoch=True,
        )
        assert two.position == (1, 2)

    assert _generations() == [
        (zero.id, 0, history.ACCEPTED),
        ("c1", 1, history.ACCEPTED),
        ("c2", None, history.UPLOADING),
        ("c4", 2, history.ACCEPTED),
    ]
    row = history.row("c1")
    assert (row["operation_id"], row["parent_id"]) == ("op-1", zero.id)
    assert row["lease_token"] == lease.token
    assert row["accepted_at"] >= row["registered_at"]


@pytest.mark.database
def test_the_table_refuses_a_duplicate_generation_and_an_unknown_state(
    clean_history: None,
) -> None:
    with pytest.raises(IntegrityError):
        store().query_write(
            s.ontology_checkpoint.insert().values(
                id="forged",
                store="graph",
                state=history.ACCEPTED,
                epoch=3,
                generation=0,
                registered_at=_db.NOW,
            )
        )
    with pytest.raises(DBAPIError, match="state_value"):
        store().query_write(s.ontology_checkpoint.update().values(state="published"))


@pytest.mark.database
def test_marking_lost_takes_accepted_generations_below_the_head_only(
    clean_history: None,
) -> None:
    zero = history.head("graph")
    with leases.held(**support.QUICK) as lease:
        history.register(lease, "graph", "c1", parent=zero)
        one = _accept(lease, "c1", zero)
        history.register(lease, "graph", "c2", parent=one)
        two = _accept(lease, "c2", one)
        history.register(lease, "graph", "c3", parent=two)
        named = ["c1", "c2", "c3", zero.id, "nobody"]

        assert history.mark_lost(lease, "vectors", named) == ()
        assert history.mark_lost(lease, "graph", named) == ("c1",)
        assert history.mark_lost(lease, "graph", named) == ()

    assert _generations() == [
        (zero.id, 0, history.ACCEPTED),
        ("c1", 1, history.LOST),
        ("c2", 2, history.ACCEPTED),
        ("c3", None, history.UPLOADING),
    ]
    assert history.head("graph") == two


@pytest.mark.database
def test_a_holder_whose_lease_was_released_marks_nothing_lost(
    clean_history: None,
) -> None:
    zero = history.head("graph")
    with leases.held(**support.QUICK) as lease:
        history.register(lease, "graph", "c1", parent=zero)
        one = _accept(lease, "c1", zero)
        history.register(lease, "graph", "c2", parent=one)
        _accept(lease, "c2", one)
    with pytest.raises(LeaseLostError):
        history.mark_lost(lease, "graph", ["c1"])
    assert history.state("c1") == history.ACCEPTED
