# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A description suggestion on the graph store is cached in RonDB by the
fingerprint of its input, so reading one writes no graph (plan D14)."""

from __future__ import annotations

from collections.abc import Iterator
from types import SimpleNamespace
from typing import Any

import pytest

from auto_ontology.dal.types import new_id
from auto_ontology.server.sql_attributes import description_suggester as suggester
from auto_ontology.server.sql_attributes import suggestion_cache


@pytest.fixture
def attribute(monkeypatch: pytest.MonkeyPatch) -> Iterator[dict[str, Any]]:
    from auto_ontology.infra.mysql import store_configured

    if not store_configured():
        pytest.skip("MYSQL_* not set: the cache is in RonDB")
    row: dict[str, Any] = {"id": new_id(), "name": "Revenue", "term_name": "Order"}
    monkeypatch.setattr(suggester, "graph_mode", lambda: True)
    monkeypatch.setattr(suggester, "get_full_sql_attribute_by_id", lambda _id: row)

    def never(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("the graph was written")

    monkeypatch.setattr(suggester, "set_sql_attribute_description_suggestion", never)
    monkeypatch.setattr(suggester, "get_llm_client", lambda **kwargs: None)
    yield row
    from auto_ontology.dal import schema as s
    from auto_ontology.dal.session import store

    table = s.sql_attribute_suggestion
    store().query_write(table.delete().where(table.c.attribute_id == row["id"]))


def _model_answers(monkeypatch: pytest.MonkeyPatch, answers: list[str]) -> list[str]:
    asked: list[str] = []

    def invoke(llm: Any, messages: list[Any], schema: Any) -> SimpleNamespace:
        asked.append(messages[1].content)
        return SimpleNamespace(description=answers[len(asked) - 1])

    monkeypatch.setattr(suggester, "invoke_with_structured_output", invoke)
    return asked


def test_a_suggestion_is_asked_once_per_input(
    attribute: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    asked = _model_answers(monkeypatch, ["Revenue of an order.", "Revenue of a sale."])

    first = suggester.suggest_sql_attribute_description(attribute["id"])
    again = suggester.suggest_sql_attribute_description(attribute["id"])
    assert first == again == "Revenue of an order."
    assert len(asked) == 1

    # A renamed Term is another input: the cached suggestion is not served.
    attribute["term_name"] = "Sale"
    assert suggester.suggest_sql_attribute_description(attribute["id"]) == (
        "Revenue of a sale."
    )
    assert len(asked) == 2


def test_a_late_suggestion_for_an_old_input_is_never_served(
    attribute: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    asked = _model_answers(monkeypatch, ["Revenue of a sale."])
    stale = suggestion_cache.fingerprint("an older prompt", "an older input")
    suggestion_cache.remember(attribute["id"], stale, "Outdated.")

    assert suggester.suggest_sql_attribute_description(attribute["id"]) == (
        "Revenue of a sale."
    )
    assert len(asked) == 1
