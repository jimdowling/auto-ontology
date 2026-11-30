# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A person's merge and split against a store that another writer changes
between the decision's read and its writes."""

from __future__ import annotations

from collections.abc import Callable, Collection, Sequence
from dataclasses import replace
from datetime import UTC, datetime

import pytest

from auto_ontology.entities import decisions
from auto_ontology.entities.aliases import AliasRow, EntityType, MemoryAliasStore
from auto_ontology.entities.errors import DecidedMeanwhile
from auto_ontology.entities.tests.fakes import CUSTOMER, alias_row

LATER = datetime(2026, 12, 1, tzinfo=UTC)

Meanwhile = Callable[[MemoryAliasStore], None]


class Interleaved(MemoryAliasStore):
    """Runs ``after_read`` once, after read ``reads`` of entities, and
    ``after_write`` once, after the first write: another writer's decision
    landing in between. Counts the decision's writes."""

    def __init__(self) -> None:
        super().__init__()
        self.after_read: Meanwhile | None = None
        self.reads = 1
        self.after_write: Meanwhile | None = None
        self.writes: list[int] = []

    def by_canonical(
        self, entity_type: EntityType, canonical_ids: Collection[str]
    ) -> list[AliasRow]:
        rows = super().by_canonical(entity_type, canonical_ids)
        self.reads -= 1
        if self.reads == 0 and self.after_read is not None:
            self.after_read(self)
        return rows

    def write(self, entity_type: EntityType, rows: Sequence[AliasRow]) -> int:
        self.writes.append(len(rows))
        written = super().write(entity_type, rows)
        if self.after_write is not None:
            after, self.after_write = self.after_write, None
            after(self)
        return written


def _seeded() -> Interleaved:
    store = Interleaved()
    MemoryAliasStore.write(
        store,
        CUSTOMER,
        [
            alias_row("IBM", "e-ibm", "IBM"),
            alias_row("I.B.M.", "e-ibm", "IBM", column="alias"),
            alias_row("Apple Inc", "e-apple", "Apple Inc"),
        ],
    )
    return store


def _redecide(raw: str, **changes: object) -> Meanwhile:
    """Another person's decision on spelling ``raw``."""

    def decide(store: MemoryAliasStore) -> None:
        (row,) = [r for r in store.read(CUSTOMER) if r.raw_value == raw]
        decided = replace(
            row, method="person", decided_at=LATER, decided_by="grace", **changes
        )
        MemoryAliasStore.write(store, CUSTOMER, [decided])

    return decide


def _rows(store: MemoryAliasStore) -> dict[str, AliasRow]:
    return {row.raw_value: row for row in store.read(CUSTOMER)}


@pytest.mark.parametrize(
    "changes", [{"canonical_id": "e-new"}, {}], ids=["moved", "decided-in-place"]
)
def test_a_merge_writes_nothing_when_a_spelling_was_decided_after_its_read(
    changes: dict[str, object],
) -> None:
    store = _seeded()
    store.after_read = _redecide("Apple Inc", **changes)

    with pytest.raises(DecidedMeanwhile):
        decisions.merge(store, CUSTOMER, "e-ibm", ["e-apple"], by="ada")

    assert store.writes == []
    rows = _rows(store)
    assert rows["Apple Inc"].decided_by == "grace"
    assert rows["IBM"].method == "normalised"


def test_the_fence_runs_right_before_each_write_and_stops_the_rest(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(decisions, "BATCH", 1)
    store = _seeded()
    fenced: list[int] = []

    def fence() -> None:
        fenced.append(len(store.writes))
        if len(fenced) == 2:
            raise RuntimeError("the lease was taken over")

    with pytest.raises(RuntimeError, match="taken over"):
        decisions.merge(store, CUSTOMER, "e-ibm", ["e-apple"], by="ada", fence=fence)

    assert fenced == [0, 1]
    assert store.writes == [1]
    assert [row.method for row in _rows(store).values()].count("person") == 1


def test_a_decision_between_two_writes_stops_the_later_ones(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(decisions, "BATCH", 2)
    store = _seeded()
    store.after_write = _redecide("Apple Inc", canonical_id="e-new")

    with pytest.raises(DecidedMeanwhile):
        decisions.merge(store, CUSTOMER, "e-ibm", ["e-apple"], by="ada")

    rows = _rows(store)
    assert store.writes == [2]
    assert (rows["IBM"].decided_by, rows["I.B.M."].decided_by) == ("ada", "ada")
    assert (rows["Apple Inc"].canonical_id, rows["Apple Inc"].decided_by) == (
        "e-new",
        "grace",
    )


def test_a_split_refuses_when_its_spelling_or_its_target_changed_meanwhile() -> None:
    apple = _rows(_seeded())["Apple Inc"]

    store = _seeded()
    store.after_read = _redecide("Apple Inc")
    with pytest.raises(DecidedMeanwhile):
        decisions.split(store, CUSTOMER, "e-apple", apple.key, by="ada")

    def merged_away(store: MemoryAliasStore) -> None:
        moved = [
            replace(row, canonical_id="e-other", decided_at=LATER)
            for row in store.by_canonical(CUSTOMER, ["e-ibm"])
        ]
        MemoryAliasStore.write(store, CUSTOMER, moved)

    store = _seeded()
    # After the read of the spelling and the read of the entity it joins.
    store.reads, store.after_read = 2, merged_away
    with pytest.raises(DecidedMeanwhile):
        decisions.split(store, CUSTOMER, "e-apple", apple.key, by="ada", into="e-ibm")
    assert store.writes == []
    assert _rows(store)["Apple Inc"].canonical_id == "e-apple"
