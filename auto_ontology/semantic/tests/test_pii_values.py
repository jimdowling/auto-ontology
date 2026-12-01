# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Withholding PII values from the catalog and the vectors."""

from __future__ import annotations

from collections.abc import Iterator

import pytest

from auto_ontology.dal.tags import PII_TAG_NAME, TARGET_COLUMN, attach_tag, create_tag
from auto_ontology.semantic.pii_values import (
    PiiWithholdingResult,
    withhold_pii_column_values,
)
from auto_ontology.store import context
from auto_ontology.vectors.bound import LocalVectors
from auto_ontology.vectors.render import SAMPLE_VALUES_MARKER
from auto_ontology.vectors.store import VectorsStore
from auto_ontology.vectors.tests.conftest import graph, local_vectors, shop
from auto_ontology.vectors.tests.support import SPACE, FakeEmbedder, LocalStore

__all__ = ["graph", "local_vectors", "shop"]


class _Failing(FakeEmbedder):
    def __call__(self, texts: list[str]) -> list[list[float]]:
        raise ConnectionError("endpoint down")


@pytest.fixture
def vectors(shop: dict[str, str], local_vectors: LocalStore) -> Iterator[LocalVectors]:
    """The shop's vectors, every one current, bound with its graph; the
    customers' name column tagged ``PII`` afterwards."""
    found = LocalVectors(VectorsStore.on(local_vectors), FakeEmbedder(), SPACE)
    with context.with_vectors(found):
        found.reconcile()
        tag = create_tag(name=PII_TAG_NAME)["id"]
        attach_tag(tag_id=tag, kind=TARGET_COLUMN, item_id=shop["customers.name"])
        yield found


def _texts(vectors: LocalVectors, *ids: str) -> dict[str, str]:
    return {
        node_id: stored.text for node_id, stored in vectors.store.stored(ids).items()
    }


def test_the_vectors_of_a_tagged_column_are_embedded_again_without_its_values(
    shop: dict[str, str], vectors: LocalVectors
) -> None:
    tagged = (shop["customers.name"], shop["Customer name"])
    assert all("Ann" in text for text in _texts(vectors, *tagged).values())

    result = withhold_pii_column_values()

    assert result == PiiWithholdingResult(
        columns_cleared=1, vectors_deleted=0, vectors_reembedded=2
    )
    texts = _texts(vectors, *tagged)
    assert set(texts) == set(tagged)
    assert not any("Ann" in text for text in texts.values())
    assert SAMPLE_VALUES_MARKER not in texts[shop["Customer name"]]
    assert withhold_pii_column_values() == PiiWithholdingResult()


def test_a_vector_that_cannot_be_embedded_again_is_deleted(
    shop: dict[str, str], vectors: LocalVectors
) -> None:
    vectors.embed = _Failing()

    result = withhold_pii_column_values([shop["customers.name"]])

    assert result == PiiWithholdingResult(
        columns_cleared=1, vectors_deleted=2, vectors_reembedded=0
    )
    assert _texts(vectors, shop["customers.name"], shop["Customer name"]) == {}
    assert shop["customers"] in _texts(vectors, shop["customers"])


def test_without_vectors_only_the_catalog_is_cleared(
    shop: dict[str, str], vectors: LocalVectors
) -> None:
    with context.with_vectors(None):
        result = withhold_pii_column_values()

    assert result == PiiWithholdingResult(columns_cleared=1)
