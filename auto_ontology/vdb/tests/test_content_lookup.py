# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``ids_with_content_containing`` on both stores.

The feature-group store answers from ``vector_row``'s copy of the text, on the
test store; its feature group is a fake, as in ``test_feature_group``.
"""

from __future__ import annotations

import os
import uuid
from typing import Any

import pytest

from auto_ontology.vdb.feature_group import FeatureGroupVDB
from auto_ontology.vdb.memory import MemoryVDB
from auto_ontology.vdb.tests.test_feature_group import FakeFeatureGroup

_ROWS = [
    ("a-email", "ColumnAttribute: Email. Sample values: x@y.z."),
    ("a-status", "ColumnAttribute: Status. Sample values: open."),
    ("a-clean", "ColumnAttribute: Phone."),
    ("a-percent", "ColumnAttribute: Rate. 100% Sample values"),
]


def _records() -> list[list[dict[str, Any]]]:
    return [
        [
            {
                "text": text,
                "document_type": "text",
                "metadata": {
                    "id": node_id,
                    "label": "ColumnAttribute",
                    "database_name": "shop",
                    "embedding": [1.0, 0.0],
                },
            }
            for node_id, text in _ROWS
        ]
    ]


def _feature_group_vdb(monkeypatch: pytest.MonkeyPatch) -> FeatureGroupVDB:
    if not os.environ.get("MYSQL_USER"):
        pytest.skip("MYSQL_* not set")
    store_vdb = FeatureGroupVDB(
        collection_name=f"lookup_{uuid.uuid4().hex[:8]}",
        feature_group="fg",
        version=1,
        dimension=2,
    )
    fake = FakeFeatureGroup()
    monkeypatch.setattr(store_vdb, "_feature_group", lambda create=True: fake)
    return store_vdb


@pytest.fixture(params=["memory", "feature_group"])
def vdb(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> Any:
    """A collection holding ``_ROWS``."""
    if request.param == "memory":
        store_vdb: Any = MemoryVDB(f"lookup_{uuid.uuid4().hex[:8]}")
    else:
        store_vdb = _feature_group_vdb(monkeypatch)
    store_vdb.run(_records())
    yield store_vdb
    store_vdb.delete_all()


def test_only_the_named_rows_holding_the_fragment(vdb: Any) -> None:
    found = vdb.ids_with_content_containing(
        ["a-email", "a-clean", "a-missing"], "Sample values:"
    )

    assert found == ["a-email"]


def test_the_fragment_is_literal(vdb: Any) -> None:
    """``%`` would match anything under ``LIKE``."""
    assert vdb.ids_with_content_containing(["a-email", "a-percent"], "0%") == [
        "a-percent"
    ]


def test_no_ids_asks_nothing(vdb: Any) -> None:
    assert vdb.ids_with_content_containing([], "Sample values:") == []


def test_a_collection_not_yet_written_holds_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert (
        MemoryVDB(f"absent_{uuid.uuid4().hex[:8]}").ids_with_content_containing(
            ["a-email"], "Sample values:"
        )
        == []
    )
    absent = _feature_group_vdb(monkeypatch)
    assert absent.ids_with_content_containing(["a-email"], "Sample values:") == []


def test_a_vector_whose_text_was_never_recorded_counts_as_holding_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Rows written before ``vector_row`` kept the text: nothing says what they
    hold, so the caller is told to rewrite them."""
    from auto_ontology.dal import schema as s
    from auto_ontology.dal.session import store

    vdb = _feature_group_vdb(monkeypatch)
    vdb.run(_records())
    try:
        store().query_write(
            s.vector_row.update()
            .where(
                s.vector_row.c.collection == vdb.collection_name,
                s.vector_row.c.id == "a-clean",
            )
            .values(content=None)
        )
        assert vdb.ids_with_content_containing(
            ["a-clean", "a-status"], "Sample values:"
        ) == ["a-clean", "a-status"]
    finally:
        vdb.delete_all()
