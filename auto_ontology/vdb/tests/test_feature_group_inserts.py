# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Concurrent inserts into one feature group, without the store."""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import pytest

from auto_ontology.vdb import feature_group as fgvdb
from auto_ontology.vdb.feature_group import FeatureGroupVDB


class _OneCommitAtATime:
    """A feature group whose offline table refuses overlapping commits."""

    def __init__(self) -> None:
        self.inside = 0
        self.ids: list[str] = []

    def insert(self, frame: Any, write_options: dict[str, Any]) -> None:
        self.inside += 1
        try:
            if self.inside > 1:
                raise RuntimeError("a concurrent transaction added new data")
            time.sleep(0.05)
            self.ids.extend(frame["id"])
        finally:
            self.inside -= 1

    def get_latest_online_ingestion(self) -> Any:
        result = type("Result", (), {"status": "UPDATED"})()
        return type("Ingestion", (), {"id": 1, "results": [result]})()


def test_threads_insert_into_one_feature_group_one_at_a_time(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = _OneCommitAtATime()
    monkeypatch.setattr(fgvdb.ops, "upsert", lambda *args, **kwargs: None)
    # Two handles on one feature group, as compile's table workers have.
    handles = []
    for _ in range(2):
        handle = FeatureGroupVDB(
            collection_name="data_objects_layer",
            feature_group="fg_inserts",
            version=1,
            dimension=2,
        )
        monkeypatch.setattr(handle, "_feature_group", lambda create=True: fake)
        handles.append(handle)

    def write(index: int) -> int:
        record = {
            "text": f"column {index}",
            "metadata": {
                "id": f"n{index}",
                "label": "Column",
                "database_name": "sales",
                "embedding": [1.0, 0.0],
            },
        }
        return handles[index % 2].run([[record]])

    with ThreadPoolExecutor(max_workers=4) as pool:
        assert list(pool.map(write, range(8))) == [1] * 8

    assert sorted(fake.ids) == [f"n{index}" for index in range(8)]
