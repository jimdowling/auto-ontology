# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Whether two names of different normalised forms name one entity.

A pair is ``same``, ``different`` or ``unsure``. Rules first: names whose
numbers differ are different (``Widget X100`` and ``Widget X200``); an acronym
written in capitals or with dots is the same as the multi-word name whose
initials it spells (``IBM`` and ``International Business Machines``), and
unsure when written otherwise. Then the string similarity, the best of
rapidfuzz's token sort ratio, the same without accents, and its ratio of the
names run together: at or above :attr:`Thresholds.same` same, below
:attr:`Thresholds.different` different, the band between unsure. A name whose words are all in the other
(``Apple`` and ``Apple Hospitality``) is at least unsure, never different.

The embedding cosine decides within the band: at or above
:attr:`Thresholds.embedding_same` the pair is the same. A cosine means
something only for the embedding model it was measured on, so
:func:`thresholds_for` gives the configured model's thresholds: for a model
with no measured one, no pair is the same on its embedding alone. What is
still unsure goes to the model, and stays apart without one.
"""

from __future__ import annotations

from dataclasses import dataclass

from rapidfuzz import fuzz

from auto_ontology.entities.normalize import Name

SAME = "same"
DIFFERENT = "different"
UNSURE = "unsure"

#: How a pair came to be the same, best first. ``normalised`` is two
#: spellings of one normalised form; ``person`` is a person's decision.
METHOD_NORMALISED = "normalised"
METHOD_RULE = "rule"
METHOD_EMBEDDING = "embedding"
METHOD_MODEL = "model"
METHOD_PERSON = "person"
METHODS = (
    METHOD_NORMALISED,
    METHOD_RULE,
    METHOD_EMBEDDING,
    METHOD_MODEL,
    METHOD_PERSON,
)

#: The score of a pair the acronym rule joins.
ACRONYM_SCORE = 0.95


@dataclass(frozen=True)
class Thresholds:
    same: float = 0.92
    different: float = 0.80
    #: ``None``: no pair is the same on its embedding alone.
    embedding_same: float | None = 0.95


# Embedding models whose cosines ``Thresholds.embedding_same`` was set on, as
# a part of the model's name. Others are not comparable: multilingual-e5-base
# scores two different customers of one chain 0.97 (HWORKS-3940).
_MEASURED_EMBEDDING_MODELS = ("text-embedding-3",)


def thresholds_for(embedding_model: str | None) -> Thresholds:
    """The thresholds for names embedded by ``embedding_model``."""
    measured = embedding_model is not None and any(
        name in embedding_model for name in _MEASURED_EMBEDDING_MODELS
    )
    return Thresholds() if measured else Thresholds(embedding_same=None)


@dataclass(frozen=True)
class Score:
    verdict: str
    score: float
    #: :data:`METHOD_RULE` or :data:`METHOD_EMBEDDING` for a same pair.
    method: str | None = None
    #: The pair is an acronym and the name it abbreviates.
    acronym: bool = False


def similarity(left: Name, right: Name) -> float:
    """String similarity of two names in ``[0, 1]``: the best of the token
    sort ratio with and without accents and the ratio run together."""
    return (
        max(
            fuzz.token_sort_ratio(left.normalised, right.normalised),
            fuzz.token_sort_ratio(left.plain, right.plain),
            fuzz.ratio(left.compact, right.compact),
        )
        / 100
    )


def _abbreviates(short: Name, long: Name) -> bool:
    return short.is_acronym and len(long.words) > 1 and short.compact in long.acronyms


def _contained(left: Name, right: Name) -> bool:
    shorter, longer = sorted((set(left.words), set(right.words)), key=len)
    return bool(shorter) and shorter < longer


def score(
    left: Name,
    right: Name,
    *,
    cosine: float | None = None,
    thresholds: Thresholds = Thresholds(),
) -> Score:
    """The verdict on two names of different normalised forms; ``cosine`` is
    their embeddings' cosine similarity, when both have one."""
    string = similarity(left, right)
    if left.digits != right.digits:
        return Score(DIFFERENT, string)
    for short, long in ((left, right), (right, left)):
        if _abbreviates(short, long):
            if short.capitals:
                return Score(SAME, ACRONYM_SCORE, METHOD_RULE, acronym=True)
            return Score(UNSURE, max(string, thresholds.different), acronym=True)
    if string >= thresholds.same:
        return Score(SAME, string, METHOD_RULE)
    best = max(string, cosine or 0.0)
    if (
        cosine is not None
        and thresholds.embedding_same is not None
        and cosine >= thresholds.embedding_same
    ):
        return Score(SAME, cosine, METHOD_EMBEDDING)
    if best >= thresholds.different or _contained(left, right):
        return Score(UNSURE, best)
    return Score(DIFFERENT, best)
