# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Ingest embeds only what changed, and a failed embed loses no vector.

After the catalog write the database's vectors are refreshed from the graph
(:func:`auto_ontology.vectors.bound.refresh_database`): a vector whose
document is unchanged is left, the previous vector stays until the new
document has embedded, and the vectors of what is gone are removed.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import pytest

from auto_ontology.store import context
from auto_ontology.vectors.bound import LocalVectors
from auto_ontology.vectors.store import VectorsStore
from auto_ontology.vectors.tests.conftest import graph, local_vectors, shop
from auto_ontology.vectors.tests.support import SPACE, FakeEmbedder, LocalStore

__all__ = ["graph", "local_vectors", "shop"]


class _Connector:
    database_name = "shop"


class _Embedder(FakeEmbedder):
    """Fails the texts that hold one of ``failing``."""

    def __init__(self) -> None:
        super().__init__()
        self.failing: tuple[str, ...] = ()

    def __call__(self, texts: list[str]) -> list[list[float] | None]:
        vectors: list[list[float] | None] = list(super().__call__(texts))
        return [
            None if any(part in text for part in self.failing) else vector
            for text, vector in zip(texts, vectors, strict=True)
        ]


@pytest.fixture
def ingest(
    shop: dict[str, str], local_vectors: LocalStore, monkeypatch: pytest.MonkeyPatch
) -> Iterator[Any]:
    """``ingest()`` runs one ingest of ``shop``, whose catalog write is the
    graph as the test left it; returns the texts sent to the embedder."""
    import auto_ontology.ingestion_service.ingest as mod

    monkeypatch.setattr(mod, "ingest_catalog", lambda connector: ([], []))
    monkeypatch.setattr(mod, "is_pii_detection_enabled", lambda: False)
    embed = _Embedder()
    vectors = LocalVectors(VectorsStore.on(local_vectors), embed, SPACE)
    vectors.store.prepare(SPACE)

    def run() -> list[str]:
        embed.calls.clear()
        mod.run_ingest(_Connector())
        return embed.embedded

    run.embed = embed
    run.vectors = vectors
    with context.with_vectors(vectors):
        yield run


def _text(ingest: Any, node_id: str) -> str:
    return ingest.vectors.store.stored([node_id])[node_id].text


def test_an_unchanged_catalog_embeds_nothing(ingest: Any) -> None:
    # Of the shop's 17 documents, those of the database: not the Term no
    # table represents, the PqlAnalysis, nor the analysis whose only link to
    # it is its semantic-layer query.
    assert len(ingest()) == 14
    assert ingest() == []


def test_only_changed_text_is_embedded_again(ingest: Any, shop: dict[str, str]) -> None:
    ingest()
    context.graph().write(
        "MATCH (x:Table) WHERE x.id = $id SET x.description = 'Placed orders.'",
        {"id": shop["orders"]},
    )

    [text] = ingest()

    assert "table_description: Placed orders." in text
    assert _text(ingest, shop["orders"]) == text


def test_a_failed_embed_keeps_the_old_vector_and_retries(
    ingest: Any, shop: dict[str, str]
) -> None:
    ingest()
    before = _text(ingest, shop["orders"])
    context.graph().write(
        "MATCH (x:Table) WHERE x.id = $id SET x.description = 'Placed orders.'",
        {"id": shop["orders"]},
    )
    ingest.embed.failing = ("Placed orders.",)

    assert len(ingest()) == 1
    assert _text(ingest, shop["orders"]) == before

    ingest.embed.failing = ()
    assert len(ingest()) == 1
    assert "Placed orders." in _text(ingest, shop["orders"])


def test_a_dropped_table_loses_its_vectors(ingest: Any, shop: dict[str, str]) -> None:
    ingest()
    context.graph().write(
        "MATCH (x:Table) WHERE x.id = $id\n"
        "MATCH (x)-[:CONTAINS]->(c:Column)\nDETACH DELETE c",
        {"id": shop["customers"]},
    )
    context.graph().write(
        "MATCH (x:Table) WHERE x.id = $id DETACH DELETE x", {"id": shop["customers"]}
    )

    ingest()

    held = set(ingest.vectors.store.fingerprints())
    assert shop["customers"] not in held
    assert shop["customers.name"] not in held
    assert shop["orders"] in held
