# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The step that suggests questions of a database's semantic project.

The semantic project and the model are fakes; what is kept is stored in the
session's store, under a database name of each test's own.
"""

from __future__ import annotations

import os
import uuid
from collections.abc import Iterator, Sequence
from types import SimpleNamespace
from typing import Any

import pandas as pd
import pytest
from langchain_core.messages import BaseMessage

from auto_ontology.dal import custom_analyses as ca
from auto_ontology.dal import schema as s
from auto_ontology.hopsworks import semantic_suggest
from auto_ontology.hopsworks.semantic_bridge import Suggestion
from auto_ontology.hopsworks.semantic_suggest import (
    FROM_HISTORY,
    FROM_MODEL,
    MAX_SUGGESTIONS,
    MAX_TRIED,
    PROMPT_LIMIT,
    GroupBy,
    Metric,
    SuggestedQuestion,
    SuggestedQuestions,
    Suggester,
    history_records,
    prompt,
    read_metrics,
    structured_query,
)

MODEL = "test/model-1"


@pytest.fixture(autouse=True)
def require_store() -> None:
    if not os.environ.get("MYSQL_USER"):
        pytest.skip("MYSQL_* not set")


@pytest.fixture
def database(monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    name = f"retail_{uuid.uuid4().hex[:8]}"
    monkeypatch.setattr(
        semantic_suggest,
        "table_profiles",
        lambda database_name: [
            "sales.customer: People who buy.\n  - country (text) e.g. 'SE', 'DE'"
        ],
    )
    yield name
    for row in ca.list_suggestions(name):
        ca.delete_custom_analysis_node(row["id"])


class FakeProject:
    """A semantic project whose build has ``metrics``, each groupable by
    country and by day or month."""

    def __init__(
        self,
        history: Sequence[dict[str, Any]] = (),
        metrics: Sequence[str] = ("total_revenue", "order_count"),
    ) -> None:
        self.history = list(history)
        self.metrics = list(metrics)
        #: Metrics whose queries return no rows, and that the gateway refuses.
        self.empty: set[str] = set()
        self.refused: set[str] = set()
        self.queries: list[dict[str, Any]] = []

    def list_metrics(self) -> list[SimpleNamespace]:
        return [SimpleNamespace(name=n, description=f"{n}.") for n in self.metrics]

    def group_bys(self, metrics: list[str]) -> list[SimpleNamespace]:
        return [
            SimpleNamespace(
                name="customer_id__country",
                type="CATEGORICAL",
                queryable_granularities=None,
            ),
            SimpleNamespace(
                name="metric_time",
                type="TIME",
                # Upper case, as the gateway lists them.
                queryable_granularities=["DAY", "MONTH"],
            ),
        ]

    def query(self, **request: Any) -> list[dict[str, Any]]:
        self.queries.append(request)
        assert request["dataframe_type"] == "python" and request["limit"] <= 10
        if set(request["metrics"]) & self.refused:
            raise RuntimeError("400 unknown group-by")
        if set(request["metrics"]) & self.empty:
            return []
        return [{"total_revenue": 1}]

    def query_history(self, limit: int) -> pd.DataFrame:
        frame = pd.DataFrame(
            self.history, columns=["user", "status", "rows", "request", "sql"]
        )
        frame["rows"] = frame["rows"].astype("Int64")
        return frame


class FakeModel:
    def __init__(self, *questions: SuggestedQuestion) -> None:
        self.questions = list(questions)
        self.asked: list[list[BaseMessage]] = []

    def __call__(
        self, messages: list[BaseMessage], schema: type[SuggestedQuestions]
    ) -> SuggestedQuestions | None:
        self.asked.append(messages)
        return schema(questions=self.questions)


def question(
    name: str,
    metrics: Sequence[str] = ("total_revenue",),
    group_by: Sequence[str] = ("customer_id__country",),
    **parts: Any,
) -> SuggestedQuestion:
    values = {
        "name": name,
        "question": f"Question {name}?",
        "metrics": list(metrics),
        "group_by": list(group_by),
        "where": [],
        "order_by": [],
        "limit": None,
        "why": f"Because {name}.",
        **parts,
    }
    return SuggestedQuestion(**values)


def suggester(model: FakeModel, *, generate: bool = True) -> Suggester:
    return Suggester(generate=generate, ask=model, model=lambda: MODEL)


def asked_row(user: str, metrics: list[str], group_by: list[str]) -> dict[str, Any]:
    return {
        "user": user,
        "status": "SUCCEEDED",
        "rows": 3,
        "request": {"metrics": metrics, "groupBy": [{"name": n} for n in group_by]},
        "sql": "select 1",
    }


def test_an_answerable_question_is_kept_and_stored_with_its_provenance(
    database: str,
) -> None:
    model = FakeModel(question("by_country", order_by=["-total_revenue"], limit=5))

    outcome = suggester(model).run(FakeProject(), database)

    [kept] = outcome.published
    assert (kept.name, kept.limit, kept.certified) == ("by_country", 5, False)
    [row] = ca.list_suggestions(database)
    assert row["name"] == "Question by_country?"
    assert row["description"] == "Because by_country."
    assert (row["origin"], row["state"]) == ("suggested", "suggested")
    assert row["structured_query"] == {
        "database": database,
        "name": "by_country",
        "question": "Question by_country?",
        "metrics": ["total_revenue"],
        "group_by": ["customer_id__country"],
        "where": [],
        "order_by": ["-total_revenue"],
        "limit": 5,
        "why": "Because by_country.",
        "source": FROM_MODEL,
        "model": MODEL,
    }
    assert "suggested question 'Question by_country?' stored as by_country" in (
        outcome.report
    )


def test_what_the_build_cannot_answer_is_dropped_with_its_reason(
    database: str,
) -> None:
    project = FakeProject(metrics=["total_revenue", "order_count", "refused_metric"])
    project.empty = {"order_count"}
    project.refused = {"refused_metric"}
    model = FakeModel(
        question("no_such", metrics=["margin"]),
        question("bad_grouping", group_by=["customer_id__city"]),
        question("bad_grain", group_by=["metric_time__year"]),
        question("bad_order", order_by=["-order_count"]),
        question("empty", metrics=["order_count"]),
        question("monthly", group_by=["metric_time__month"]),
        question("refused", metrics=["refused_metric"]),
    )

    outcome = suggester(model).run(project, database)

    assert [q.name for q in outcome.published] == ["monthly"]
    dropped = [line for line in outcome.report if "dropped" in line]
    assert dropped == [
        "candidate 'Question no_such?' dropped: the project has no metric margin",
        "candidate 'Question bad_grouping?' dropped: total_revenue cannot be "
        "grouped by customer_id__city",
        "candidate 'Question bad_grain?' dropped: total_revenue cannot be grouped "
        "by metric_time__year",
        "candidate 'Question bad_order?' dropped: it orders by -order_count, which "
        "it does not select",
        "candidate 'Question empty?' dropped: it returns no rows",
        "candidate 'Question refused?' dropped: the semantic layer refused it: "
        "400 unknown group-by",
    ]
    # Names the build does not have never reach the query engine.
    assert len(project.queries) == 3


def test_the_most_asked_questions_come_first_and_need_no_model(
    database: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(semantic_suggest, "MAX_SUGGESTIONS", 1)
    project = FakeProject(
        [
            asked_row("ann", ["order_count"], []),
            asked_row("ann", ["total_revenue"], ["customer_id__country"]),
            asked_row("bob", ["total_revenue"], ["customer_id__country"]),
            {**asked_row("bob", ["order_count"], []), "rows": None},
        ]
    )
    model = FakeModel(question("never_asked"))

    outcome = suggester(model).run(project, database)

    [kept] = outcome.published
    assert kept.metrics == ("total_revenue",)
    assert kept.why == "Asked 2 times by 2 members."
    [row] = ca.list_suggestions(database)
    assert row["structured_query"]["source"] == FROM_HISTORY
    assert row["structured_query"]["model"] is None
    assert model.asked == []


def test_the_model_is_asked_only_for_the_room_left(
    database: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(semantic_suggest, "MAX_SUGGESTIONS", 3)
    model = FakeModel(*(question(f"q{n}", limit=n + 1) for n in range(10)))

    outcome = suggester(model).run(FakeProject(), database)

    assert len(outcome.published) == 3
    assert "Suggest up to 3 questions." in model.asked[0][1].content
    again = suggester(FakeModel(question("more", limit=99))).run(
        FakeProject(), database
    )
    assert (
        "no new suggestions: 3 are waiting for a person to certify or reject them"
        in (again.report)
    )
    assert len(ca.list_suggestions(database)) == 3


def test_the_model_reply_is_cut_to_what_was_asked_for(database: str) -> None:
    project = FakeProject()
    project.empty = {"total_revenue"}
    model = FakeModel(*(question(f"q{n}", limit=n + 1) for n in range(40)))

    outcome = suggester(model).run(project, database)

    assert outcome.published == []
    assert len(project.queries) == MAX_SUGGESTIONS


def test_no_more_candidates_are_run_than_the_bound(database: str) -> None:
    names = [f"m{n}" for n in range(30)]
    project = FakeProject([asked_row("ann", [n], []) for n in names], metrics=names)
    project.empty = set(names)
    model = FakeModel(question("late", metrics=["m0"], group_by=[]))

    outcome = suggester(model).run(project, database)

    assert outcome.published == []
    assert len(project.queries) == MAX_TRIED
    assert model.asked == []


def test_a_question_stored_already_is_not_stored_again(database: str) -> None:
    model = FakeModel(question("first"), question("first_again"))

    outcome = suggester(model).run(FakeProject(), database)
    again = suggester(FakeModel(question("first_reworded"))).run(
        FakeProject(), database
    )

    assert [q.name for q in outcome.published] == ["first"]
    assert (
        "candidate 'Question first_again?' dropped: the same query is stored, suggested"
    ) in outcome.report
    assert [q.name for q in again.published] == ["first"]
    assert len(ca.list_suggestions(database)) == 1


def test_a_rejected_question_is_never_suggested_again(database: str) -> None:
    suggester(FakeModel(question("disliked"))).run(FakeProject(), database)
    [row] = ca.list_suggestions(database)
    ca.set_suggestion_state(row["id"], s.ANALYSIS_STATE_REJECTED)

    model = FakeModel(question("disliked_again"))
    outcome = suggester(model).run(FakeProject(), database)

    assert outcome.published == []
    assert (
        "candidate 'Question disliked_again?' dropped: a person rejected the same query"
    ) in outcome.report
    assert [r["state"] for r in ca.list_suggestions(database)] == ["rejected"]
    assert "- Question disliked?" in model.asked[0][1].content


def test_the_history_s_copy_of_a_stored_question_is_not_stored_again(
    database: str,
) -> None:
    model = FakeModel(
        question("top", order_by=["-total_revenue"], limit=5),
        question("disliked", metrics=["order_count"], limit=3),
    )
    suggester(model).run(FakeProject(), database)
    rows = {r["structured_query"]["name"]: r for r in ca.list_suggestions(database)}
    ca.set_suggestion_state(rows["disliked"]["id"], s.ANALYSIS_STATE_REJECTED)
    # What the checks of the two left in the history, as asked() reads it.
    project = FakeProject(
        [
            asked_row("ann", ["total_revenue"], ["customer_id__country"]),
            asked_row("ann", ["order_count"], ["customer_id__country"]),
        ]
    )

    outcome = suggester(FakeModel()).run(project, database)

    assert [q.name for q in outcome.published] == ["top"]
    assert [line for line in outcome.report if "dropped" in line] == [
        "candidate 'Order count by country' dropped: a person rejected the same query",
        "candidate 'Total revenue by country' dropped: the same query is stored, "
        "suggested",
    ]
    assert len(ca.list_suggestions(database)) == 2


def test_publishing_only_checks_what_is_stored(database: str) -> None:
    suggester(
        FakeModel(question("kept"), question("stale", metrics=["order_count"]))
    ).run(FakeProject(), database)
    rows = {r["structured_query"]["name"]: r for r in ca.list_suggestions(database)}
    ca.set_suggestion_state(rows["kept"]["id"], s.ANALYSIS_STATE_CERTIFIED)
    project = FakeProject()
    project.empty = {"order_count"}
    model = FakeModel(question("new"))

    outcome = suggester(model, generate=False).run(project, database)

    [kept] = outcome.published
    assert (kept.name, kept.certified) == ("kept", True)
    assert outcome.report == [
        "saved query stale left out this time: it returns no rows"
    ]
    assert model.asked == []
    assert [q.name for q in suggester(model).published(database)] == ["kept", "stale"]


def test_the_build_s_grains_are_read_as_qualified_names_spell_them() -> None:
    [metric, _] = read_metrics(FakeProject())

    [_, time] = metric.group_bys
    assert time == GroupBy("metric_time", True, ("day", "month"))
    assert time.accepts("metric_time__month")
    assert not time.accepts("metric_time__year")


def test_the_prompt_names_what_the_build_has_and_fits_its_bound() -> None:
    metrics = [
        Metric(
            "total_revenue",
            "Revenue.",
            (
                GroupBy("customer_id__country"),
                GroupBy("metric_time", True, ("day", "month")),
            ),
        )
    ]
    offered = [
        Suggestion(
            name="old", question="Revenue per month?", metrics=("total_revenue",)
        )
    ]

    [system, user] = prompt("retail", metrics, ["t" * 20_000] * 3, offered, 5)

    assert "Use only the metric and group-by names listed" in system.content
    assert "G1: customer_id__country, metric_time__<day|month>" in user.content
    assert "- total_revenue (G1): Revenue." in user.content
    assert "- Revenue per month?" in user.content
    assert user.content.endswith("Suggest up to 5 questions.")
    assert len(user.content) <= PROMPT_LIMIT
    assert user.content.count("t" * 20_000) == 1


def test_history_rows_lose_pandas_missing_values() -> None:
    frame = pd.DataFrame({"rows": [1, None], "user": ["a", None]})
    frame["rows"] = frame["rows"].astype("Int64")

    assert history_records(frame) == [
        {"rows": 1, "user": "a"},
        {"rows": None, "user": None},
    ]


def test_a_stored_question_says_where_it_came_from() -> None:
    suggestion = Suggestion(name="q", question="Q?", metrics=("m",), certified=True)

    stored = structured_query(suggestion, "retail", FROM_HISTORY, MODEL)

    assert "certified" not in stored
    assert (stored["database"], stored["source"], stored["model"]) == (
        "retail",
        FROM_HISTORY,
        None,
    )


def test_a_table_profile_withholds_the_values_of_personal_columns(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import json

    from auto_ontology.dal import pii
    from auto_ontology.dal.ops import insert_returning

    def add(table: Any, **values: Any) -> str:
        return insert_returning(table, values, [table.c.id])[0]["id"]

    name = f"profiled_{uuid.uuid4().hex[:8]}"
    database = add(s.catalog_database, name=name)
    try:
        schema = add(s.catalog_schema, database_id=database, name="sales")
        table = add(
            s.catalog_table,
            schema_id=schema,
            name="customer",
            description="People who buy.",
            pk=["customer_id"],
        )
        add(
            s.catalog_column,
            table_id=table,
            name="country",
            data_type="text",
            ordinal_position=1,
            sample_values=json.dumps(["SE", "DE", "FR", "NO"]),
        )
        email = add(
            s.catalog_column,
            table_id=table,
            name="email",
            data_type="text",
            ordinal_position=2,
            sample_values=json.dumps(["a@b.se"]),
        )
        monkeypatch.setattr(pii, "pii_tagged_column_ids", lambda ids: {email})

        [profile] = semantic_suggest.table_profiles(name)
    finally:
        from sqlalchemy import delete

        from auto_ontology.dal.session import store

        store().query_write(
            delete(s.catalog_database).where(s.catalog_database.c.id == database)
        )

    assert profile == (
        "sales.customer: People who buy. Key: customer_id.\n"
        "  - country (text) e.g. 'SE', 'DE', 'FR'\n"
        "  - email (text)"
    )
