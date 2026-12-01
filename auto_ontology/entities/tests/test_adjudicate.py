# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The model's verdicts on uncertain pairs, in batches."""

from __future__ import annotations

from auto_ontology.entities.adjudicate import (
    Candidate,
    ModelAdjudicator,
    PairVerdict,
    PairVerdicts,
    prompt,
)


def test_the_prompt_numbers_the_pairs_with_their_rows() -> None:
    messages = prompt(
        "Customer",
        [
            Candidate("Fabrikam Inc", "Fabricam", {"country": "US"}, {}),
            Candidate("Apple Inc", "Apple Hospitality"),
        ],
    )

    assert "real-world Customer" in messages[0].content
    assert messages[1].content.splitlines() == [
        "Pairs:",
        "1. A: 'Fabrikam Inc' (country: US) | B: 'Fabricam'",
        "2. A: 'Apple Inc' | B: 'Apple Hospitality'",
    ]


def test_batches_and_a_missing_or_failed_answer_is_unsure() -> None:
    calls: list[int] = []

    def ask(messages, schema):
        pairs = messages[1].content.count("\n")
        calls.append(pairs)
        if len(calls) == 2:
            return None
        return PairVerdicts(
            verdicts=[
                PairVerdict(pair=1, verdict="same", reason="one company"),
                PairVerdict(pair=3, verdict="different", reason="two companies"),
            ]
        )

    adjudicate = ModelAdjudicator(ask, batch=3)
    verdicts = adjudicate("Customer", [Candidate(f"a{i}", f"b{i}") for i in range(5)])

    assert calls == [3, 2]
    assert verdicts == ["same", "unsure", "different", "unsure", "unsure"]
