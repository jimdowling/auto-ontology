# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A model and an embedder that record what they are given."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping, Sequence

from auto_ontology.entities.adjudicate import Candidate

DIMENSION = 64


def trigram_vector(text: str) -> list[float]:
    """Character trigrams hashed into :data:`DIMENSION` buckets: close
    spellings get close vectors."""
    padded = f"  {text.casefold()} "
    vector = [0.0] * DIMENSION
    for start in range(len(padded) - 2):
        digest = hashlib.sha256(padded[start : start + 3].encode()).digest()
        vector[digest[0] % DIMENSION] += 1.0
    norm = math.sqrt(sum(x * x for x in vector)) or 1.0
    return [x / norm for x in vector]


class RecordingEmbedder:
    """Embeds with :func:`trigram_vector`, or with ``fixed`` for the texts
    it names, and records every text."""

    def __init__(self, fixed: Mapping[str, Sequence[float]] | None = None) -> None:
        self.fixed = dict(fixed or {})
        self.texts: list[str] = []

    def __call__(self, texts: Sequence[str]) -> list[list[float] | None]:
        self.texts.extend(texts)
        return [list(self.fixed.get(text) or trigram_vector(text)) for text in texts]


class RecordingModel:
    """Answers each pair from ``truth`` (spelling to entity label), or
    ``answer`` for every pair, and records the pairs."""

    def __init__(
        self, truth: Mapping[str, object] | None = None, answer: str | None = None
    ) -> None:
        self.truth = dict(truth or {})
        self.answer = answer
        self.calls: list[tuple[str, list[Candidate]]] = []

    @property
    def candidates(self) -> list[Candidate]:
        return [candidate for _, batch in self.calls for candidate in batch]

    def __call__(self, entity_type: str, candidates: Sequence[Candidate]) -> list[str]:
        self.calls.append((entity_type, list(candidates)))
        if self.answer is not None:
            return [self.answer] * len(candidates)
        return [
            "same" if self.truth.get(c.left) == self.truth.get(c.right) else "different"
            for c in candidates
        ]
