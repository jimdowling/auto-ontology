# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fake clients for the two LLM roles, behind ``llm_invoke``'s real fallback.

For a step's test of which role it asks: :func:`failing_fast_role` replaces the
client builder and the retried structured call, and leaves the role choice and
the fallback from the non-reasoning role to the reasoning one as they run.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import pytest

from auto_ontology.utils import llm_invoke


class _Client:
    def __init__(self, role: str) -> None:
        self.role = role


class FakeRoles:
    """What a step asked of each role.

    ``built`` holds ``(role, max_tokens)`` per client built and ``asked``
    ``(role, schema name)`` per structured call, in order. Every call on the
    non-reasoning role raises; a call on the reasoning role answers with
    ``answers[schema name]``.
    """

    def __init__(self, answers: Mapping[str, Any]) -> None:
        self.answers = answers
        self.built: list[tuple[str, int]] = []
        self.asked: list[tuple[str, str]] = []

    def _build(self, *, max_tokens: int, role: str = "REASONING", **_: Any) -> _Client:
        self.built.append((role, max_tokens))
        return _Client(role)

    def _invoke(self, llm: _Client, _messages: list, schema: type) -> Any:
        self.asked.append((llm.role, schema.__name__))
        if llm.role == "NON_REASONING":
            raise RuntimeError("503 Service Unavailable")
        return schema.model_validate(self.answers[schema.__name__])


def failing_fast_role(
    monkeypatch: pytest.MonkeyPatch, answers: Mapping[str, Any]
) -> FakeRoles:
    """Install fake clients for both roles for the rest of the test."""
    roles = FakeRoles(answers)
    monkeypatch.setattr(llm_invoke, "_API_KEY", "sk-test")
    monkeypatch.setattr(llm_invoke, "_NON_REASONING_API_KEY", "sk-test")
    monkeypatch.setattr(llm_invoke, "_NON_REASONING_IDS", set())
    monkeypatch.setattr(llm_invoke, "_NON_REASONING_STRONG_REFS", {})
    monkeypatch.setattr(llm_invoke, "_REASONING_FALLBACK_CLIENT", None)
    monkeypatch.setattr(llm_invoke, "_build_client", roles._build)
    monkeypatch.setattr(llm_invoke, "safe_invoke_with_structured_output", roles._invoke)
    return roles
