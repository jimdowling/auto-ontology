# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The model's verdict on the pairs of names the rules leave uncertain.

The model sees both names, each with up to three other columns of one source
row that holds it (a country, a city), and answers ``same``, ``different`` or
``unsure`` for each pair; ``unsure`` and any pair it leaves out keep the names
apart. Personal data never comes here: the engine does not send a pair with a
spelling from a column tagged ``PII``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Literal

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage

from auto_ontology.utils.llm_invoke import StrictLLMOutputModel

#: Pairs per model call.
BATCH = 20
_VALUE_CHARS = 120
_CONTEXT_CHARS = 80

_SYSTEM = """\
You decide whether two values stored in a database name the same real-world \
{entity_type}: the same organisation, person, product or place, written \
differently.

Each value comes with other columns of a row that holds it. Rules:
- same: the two values are spellings, abbreviations or variants of the name \
of one thing, and the other columns do not contradict it.
- different: they name two things, such as two companies that share a word, \
two products of one family with different models or sizes, or values whose \
other columns place them apart.
- unsure: the evidence does not decide it. Prefer unsure to a guess.
Answer every pair by its number, with a short reason."""


@dataclass(frozen=True)
class Candidate:
    """A pair of names for the model, each with columns of a row holding it."""

    left: str
    right: str
    left_context: Mapping[str, str] = field(default_factory=dict)
    right_context: Mapping[str, str] = field(default_factory=dict)


class PairVerdict(StrictLLMOutputModel):
    pair: int
    verdict: Literal["same", "different", "unsure"]
    reason: str


class PairVerdicts(StrictLLMOutputModel):
    verdicts: list[PairVerdict]


#: ``(messages, schema) -> reply or None``, as
#: :func:`~auto_ontology.utils.llm_invoke.invoke_with_structured_output` with
#: a client bound.
Ask = Callable[[list[BaseMessage], type[PairVerdicts]], PairVerdicts | None]


def _clip(text: object, limit: int) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= limit else f"{text[: limit - 1]}…"


def _side(value: str, context: Mapping[str, str]) -> str:
    shown = repr(_clip(value, _VALUE_CHARS))
    if not context:
        return shown
    columns = ", ".join(
        f"{name}: {_clip(found, _CONTEXT_CHARS)}" for name, found in context.items()
    )
    return f"{shown} ({columns})"


def prompt(entity_type: str, candidates: Sequence[Candidate]) -> list[BaseMessage]:
    """The messages asking about ``candidates``, numbered from 1."""
    lines = [
        f"{number}. A: {_side(c.left, c.left_context)} | "
        f"B: {_side(c.right, c.right_context)}"
        for number, c in enumerate(candidates, start=1)
    ]
    return [
        SystemMessage(content=_SYSTEM.format(entity_type=entity_type)),
        HumanMessage(content="Pairs:\n" + "\n".join(lines)),
    ]


class ModelAdjudicator:
    """The engine's ``adjudicate``: asks ``ask`` about :data:`BATCH` pairs
    at a time. A batch whose call fails is ``unsure`` throughout."""

    def __init__(self, ask: Ask, batch: int = BATCH) -> None:
        self._ask = ask
        self._batch = batch

    def __call__(self, entity_type: str, candidates: Sequence[Candidate]) -> list[str]:
        verdicts: list[str] = []
        for start in range(0, len(candidates), self._batch):
            batch = candidates[start : start + self._batch]
            reply = self._ask(prompt(entity_type, batch), PairVerdicts)
            found = {
                verdict.pair: verdict.verdict
                for verdict in (reply.verdicts if reply is not None else [])
            }
            verdicts += [
                found.get(number, "unsure") for number in range(1, len(batch) + 1)
            ]
        return verdicts
