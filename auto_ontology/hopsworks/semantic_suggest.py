# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Questions worth asking of a database, offered as saved queries of its
semantic project.

Once a database's semantic project has compiled, :meth:`Suggester.run` takes
candidate questions from two places: the most asked questions of the
project's query history (:func:`~auto_ontology.hopsworks.semantic_bridge.asked`),
which need no model, then a model that is given the names the build really
has (each metric with what it can be grouped by) and the profiles of the
database's tables. A candidate is kept only when the semantic layer answers it
with rows (:func:`~auto_ontology.hopsworks.semantic_bridge.unanswerable`), and
is stored as a suggested custom analysis. What is dropped is in the report
with its reason.

A question already stored, in any state, is not stored again, so a rejected
one is never suggested again. At most :data:`MAX_SUGGESTIONS` of a database
wait for a person at a time, and at most :data:`MAX_TRIED` candidates are run
on the query engine per database and run.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from typing import Any

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage

from auto_ontology.dal import schema as s
from auto_ontology.hopsworks.semantic_bridge import (
    Suggestion,
    asked,
    semantic_name,
    unanswerable,
)
from auto_ontology.utils.llm_invoke import StrictLLMOutputModel

logger = logging.getLogger(__name__)

#: Suggestions of one database waiting for a person, at most.
MAX_SUGGESTIONS = 12
#: Candidates run on the query engine per database and run, at most.
MAX_TRIED = 2 * MAX_SUGGESTIONS
#: Queries of the history read per run. The semantic layer keeps 30 days.
HISTORY_LIMIT = 1000
#: Characters of the prompt's user message, at most.
PROMPT_LIMIT = 30_000

#: Where a stored suggestion came from, which provenance names at the switch
#: to the graph store.
FROM_MODEL = "model"
FROM_HISTORY = "query_history"

_METRICS = 40
_TABLES = 40
_COLUMNS = 30
_SAMPLES = 3
_SAMPLE_CHARS = 40
_DESCRIPTION_CHARS = 200
_QUESTION_CHARS = 240
_WHY_CHARS = 500
_NAME_CHARS = 60
_LIMIT_MAX = 1000
#: Asked for beyond the room left, since some candidates are dropped.
_SPARE = 4
_GRAIN_SEPARATOR = "__"

_SYSTEM = """\
You suggest questions that people would find worth asking of a database, each \
answered by a query of its semantic layer.

Rules:
- Use only the metric and group-by names listed. Every group-by of a question \
must be listed for every metric of that question.
- A time group-by is written with one of its grains as a suffix, such as \
metric_time__month.
- A where condition is written in the semantic layer's template form, such as \
{{ Dimension('customer_id__country') }} = 'SE', \
{{ TimeDimension('metric_time', 'day') }} >= '2024-01-01' or \
{{ Entity('customer_id') }} = 42. Use only values shown in the table profiles.
- An order_by entry is a metric or group-by of the same question; a leading - \
sorts descending. Set limit when the question asks for a top or bottom few, \
otherwise null.
- Prefer questions that compare, rank or follow a trend over ones that return \
a single number, and different metrics over variations of one.
- name is a short snake_case identifier. why says in one sentence what a \
reader learns from the answer.
- Do not repeat a question listed as already offered."""


class SuggestedQuestion(StrictLLMOutputModel):
    """One question as the model proposes it."""

    name: str
    question: str
    metrics: list[str]
    group_by: list[str]
    where: list[str]
    order_by: list[str]
    limit: int | None
    why: str


class SuggestedQuestions(StrictLLMOutputModel):
    """The model's reply."""

    questions: list[SuggestedQuestion]


#: ``(messages, schema) -> reply or None``, as
#: :func:`~auto_ontology.utils.llm_invoke.invoke_with_structured_output` with
#: a client bound.
Ask = Callable[[list[BaseMessage], type[SuggestedQuestions]], SuggestedQuestions | None]


@dataclass(frozen=True)
class GroupBy:
    """A name a metric can be grouped by. A time dimension takes one of its
    ``grains`` as a suffix, any grain when none are listed."""

    name: str
    time: bool = False
    grains: tuple[str, ...] = ()

    def accepts(self, qualified: str) -> bool:
        if qualified == self.name or not self.time:
            return qualified == self.name
        base, _, grain = qualified.rpartition(_GRAIN_SEPARATOR)
        return base == self.name and (not self.grains or grain in self.grains)

    def text(self) -> str:
        if not self.time:
            return self.name
        return f"{self.name}__<{'|'.join(self.grains) or 'grain'}>"


@dataclass(frozen=True)
class Metric:
    name: str
    description: str | None
    group_bys: tuple[GroupBy, ...]


@dataclass
class Outcome:
    """What a database's semantic project carries after :meth:`Suggester.run`."""

    #: Suggested and certified questions that answer with rows, by name.
    published: list[Suggestion]
    #: One line for each question left out, dropped or added.
    report: list[str] = field(default_factory=list)


def shape(suggestion: Suggestion) -> tuple[Any, ...]:
    """What makes two suggestions the same query, whatever their wording."""
    return (
        tuple(sorted(suggestion.metrics)),
        tuple(sorted(suggestion.group_by)),
        tuple(sorted(suggestion.where)),
        tuple(suggestion.order_by),
        suggestion.limit,
    )


def question_of(suggestion: Suggestion) -> tuple[Any, ...]:
    """What makes two queries one question as
    :func:`~auto_ontology.hopsworks.semantic_bridge.asked` counts them: the
    metrics and the grouping."""
    return tuple(sorted(suggestion.metrics)), tuple(sorted(suggestion.group_by))


def stored_suggestion(row: Mapping[str, Any]) -> Suggestion:
    """The :class:`Suggestion` a stored suggested analysis holds."""
    query = row["structured_query"] or {}
    return Suggestion(
        name=str(query["name"]),
        question=str(query.get("question") or row["name"]),
        metrics=tuple(query.get("metrics") or ()),
        group_by=tuple(query.get("group_by") or ()),
        where=tuple(query.get("where") or ()),
        order_by=tuple(query.get("order_by") or ()),
        limit=query.get("limit"),
        why=query.get("why"),
        certified=row["state"] == s.ANALYSIS_STATE_CERTIFIED,
    )


def structured_query(
    suggestion: Suggestion, database_name: str, source: str, model: str | None
) -> dict[str, Any]:
    """``suggestion`` as a suggested analysis stores it: the question, the
    database it was asked of, and where it came from (``source`` and, for
    :data:`FROM_MODEL`, the ``model``'s name)."""
    stored = asdict(suggestion)
    stored.pop("certified")
    for key in ("metrics", "group_by", "where", "order_by"):
        stored[key] = list(stored[key])
    return {
        **stored,
        "database": database_name,
        "source": source,
        "model": model if source == FROM_MODEL else None,
    }


def read_metrics(project: Any) -> list[Metric]:
    """The first metrics of ``project``'s current build, each with what it
    can be grouped by. Raises what the client raises."""
    metrics = []
    for found in project.list_metrics()[:_METRICS]:
        group_bys = tuple(
            GroupBy(
                str(group_by.name),
                str(group_by.type).upper() == "TIME",
                # The gateway lists grains as MONTH; a qualified name spells
                # them metric_time__month.
                tuple(str(g).lower() for g in group_by.queryable_granularities or ()),
            )
            for group_by in project.group_bys([found.name])
            if group_by.name
        )
        metrics.append(Metric(str(found.name), found.description, group_bys))
    return metrics


def table_profiles(database_name: str) -> list[str]:
    """Each table of ``database_name`` in the catalog as a few lines of text:
    its description and key, and its columns with type, description and a
    few sample values. Values of a column tagged PII are left out."""
    from auto_ontology.dal.datasources import (
        fetch_columns_for_table,
        fetch_table_by_id,
        fetch_table_column_names,
    )
    from auto_ontology.dal.pii import pii_tagged_column_ids

    profiles = []
    listed = sorted(
        fetch_table_column_names(database_name),
        key=lambda table: (table["schema_name"], table["name"]),
    )
    for table in listed[:_TABLES]:
        header = fetch_table_by_id(table["id"]) or {}
        found = fetch_columns_for_table(table["id"], limit=_COLUMNS) or {}
        columns = found.get("columns") or []
        personal = pii_tagged_column_ids([column["id"] for column in columns])
        qualified = ".".join(
            part for part in (table["schema_name"], table["name"]) if part
        )
        line = qualified
        if header.get("description"):
            line += f": {_clip(header['description'], _DESCRIPTION_CHARS)}"
        if header.get("pk"):
            line += f" Key: {', '.join(header['pk'])}."
        lines = [line]
        for column in columns:
            text = f"  - {column['column_name']} ({column.get('data_type') or '?'})"
            if column.get("description"):
                text += f": {_clip(column['description'], _DESCRIPTION_CHARS)}"
            samples = column.get("sample_values") or []
            if samples and column["id"] not in personal:
                shown = ", ".join(
                    repr(_clip(str(value), _SAMPLE_CHARS))
                    for value in samples[:_SAMPLES]
                )
                text += f" e.g. {shown}"
            lines.append(text)
        profiles.append("\n".join(lines))
    return profiles


def _clip(text: Any, limit: int) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= limit else f"{text[: limit - 1]}…"


def prompt(
    database_name: str,
    metrics: Sequence[Metric],
    profiles: Sequence[str],
    offered: Iterable[Suggestion],
    wanted: int,
) -> list[BaseMessage]:
    """The messages that ask for ``wanted`` questions. Table profiles are
    dropped from the end until the user message fits :data:`PROMPT_LIMIT`."""
    sets: dict[tuple[GroupBy, ...], str] = {}
    for metric in metrics:
        sets.setdefault(metric.group_bys, f"G{len(sets) + 1}")
    lines = ["Group-by sets:"]
    lines += [
        f"{label}: {', '.join(g.text() for g in group_bys) or '(none)'}"
        for group_bys, label in sets.items()
    ]
    lines += ["", "Metrics, each with its group-by set:"]
    for metric in metrics:
        line = f"- {metric.name} ({sets[metric.group_bys]})"
        if metric.description:
            line += f": {_clip(metric.description, _DESCRIPTION_CHARS)}"
        lines.append(line)
    already = [f"- {suggestion.question}" for suggestion in offered]
    if already:
        lines += ["", "Already offered or turned down:", *already[:MAX_TRIED]]
    head = f"Database: {database_name}\n\n" + "\n".join(lines)
    tail = f"\n\nSuggest up to {wanted} questions."
    budget = PROMPT_LIMIT - len(head) - len(tail)
    kept: list[str] = []
    for profile in profiles:
        if len(profile) + 2 > budget:
            break
        kept.append(profile)
        budget -= len(profile) + 2
    tables = "\n\nTables:\n" + "\n\n".join(kept) if kept else ""
    return [
        SystemMessage(content=_SYSTEM),
        HumanMessage(content=(head + tables + tail)[:PROMPT_LIMIT]),
    ]


def from_model(found: SuggestedQuestion) -> Suggestion | None:
    """The model's question as a :class:`Suggestion`, cut to size, or
    ``None`` when it names no metric or no question."""
    question = _clip(found.question, _QUESTION_CHARS)
    metrics = tuple(name.strip() for name in found.metrics if name.strip())
    if not metrics or not question:
        return None
    limit = found.limit if found.limit is not None and found.limit > 0 else None
    return Suggestion(
        name=semantic_name(found.name[:_NAME_CHARS] or question[:_NAME_CHARS]),
        question=question,
        metrics=metrics,
        group_by=tuple(name.strip() for name in found.group_by if name.strip()),
        where=tuple(text.strip() for text in found.where if text.strip()),
        order_by=tuple(name.strip() for name in found.order_by if name.strip()),
        limit=min(limit, _LIMIT_MAX) if limit is not None else None,
        why=_clip(found.why, _WHY_CHARS) or None,
    )


def unknown_names(suggestion: Suggestion, metrics: Sequence[Metric]) -> str | None:
    """Why ``suggestion`` names something the build does not have, or
    ``None``. Only what ``metrics`` lists is checked."""
    by_name = {metric.name: metric for metric in metrics}
    missing = [name for name in suggestion.metrics if name not in by_name]
    if missing:
        return f"the project has no metric {', '.join(missing)}"
    for name in suggestion.group_by:
        refused = [
            metric
            for metric in suggestion.metrics
            if not any(g.accepts(name) for g in by_name[metric].group_bys)
        ]
        if refused:
            return f"{', '.join(refused)} cannot be grouped by {name}"
    sortable = {*suggestion.metrics, *suggestion.group_by}
    unsorted = [
        name for name in suggestion.order_by if name.lstrip("-") not in sortable
    ]
    if unsorted:
        return f"it orders by {', '.join(unsorted)}, which it does not select"
    return None


def history_records(history: Any) -> list[Mapping[str, Any]]:
    """The rows of ``SemanticProject.query_history``, a pandas frame, as
    mappings whose missing values are ``None``."""
    if hasattr(history, "astype"):
        return history.astype(object).where(history.notna(), None).to_dict("records")
    return list(history)


def _default_ask(
    messages: list[BaseMessage], schema: type[SuggestedQuestions]
) -> SuggestedQuestions | None:
    from auto_ontology.utils.llm_invoke import (
        get_llm_client,
        invoke_with_structured_output,
    )

    return invoke_with_structured_output(get_llm_client(), messages, schema)


def _default_model() -> str:
    from auto_ontology.utils.model_config import resolve

    return resolve("REASONING", "MODEL")


@dataclass
class Suggester:
    """The questions of a database's semantic project, and the step that
    suggests new ones.

    ``generate`` off only checks and publishes what is stored, which is what
    a certify or a reject needs. ``ask`` and ``model`` default to the
    reasoning model the ontology is configured with.
    """

    generate: bool = True
    ask: Ask = _default_ask
    model: Callable[[], str] = _default_model

    def published(self, database_name: str) -> list[Suggestion]:
        """The stored suggested and certified questions of ``database_name``,
        by name; the ones its semantic project carries."""
        from auto_ontology.dal.custom_analyses import list_suggestions

        rows = list_suggestions(
            database_name,
            states=[s.ANALYSIS_STATE_SUGGESTED, s.ANALYSIS_STATE_CERTIFIED],
        )
        return sorted((stored_suggestion(row) for row in rows), key=_by_name)

    def run(self, project: Any, database_name: str) -> Outcome:
        """Check the stored questions of ``database_name`` against
        ``project``'s current build and, with ``generate``, store new ones.

        Runs each candidate as the process's Hopsworks login, ten rows at
        most. Never raises for a candidate: a failure to read the history, to
        read the build's names or to ask the model is a report line, and the
        step goes on with what it has.
        """
        from auto_ontology.dal.custom_analyses import list_suggestions

        report: list[str] = []
        rows = list_suggestions(database_name)
        stored = [(row["state"], stored_suggestion(row)) for row in rows]
        published = []
        for state, suggestion in stored:
            if state == s.ANALYSIS_STATE_REJECTED:
                continue
            reason = unanswerable(project, suggestion)
            if reason is None:
                published.append(suggestion)
            else:
                report.append(
                    f"saved query {suggestion.name} left out this time: {reason}"
                )
        if not self.generate:
            return Outcome(sorted(published, key=_by_name), report)
        waiting = sum(state == s.ANALYSIS_STATE_SUGGESTED for state, _ in stored)
        room = MAX_SUGGESTIONS - waiting
        if room <= 0:
            report.append(
                f"no new suggestions: {waiting} are waiting for a person to "
                "certify or reject them"
            )
            return Outcome(sorted(published, key=_by_name), report)
        run = _Run(
            database_name,
            project,
            {shape(suggestion): state for state, suggestion in stored},
            {question_of(suggestion): state for state, suggestion in stored},
            {suggestion.name for _, suggestion in stored},
            room,
            report,
        )
        try:
            metrics = read_metrics(project)
        except Exception as error:
            metrics = []
            report.append(f"cannot read the build's metrics: {error}")
        try:
            history = asked(history_records(project.query_history(HISTORY_LIMIT)))
        except Exception as error:
            history = []
            report.append(f"cannot read the query history: {error}")
        for found in history:
            if run.full:
                break
            run.consider(found.suggestion, metrics, FROM_HISTORY, None)
        if not run.full and metrics:
            for found in self._ask(database_name, metrics, stored, run, report):
                if run.full:
                    break
                run.consider(found, metrics, FROM_MODEL, self.model())
        published += run.kept
        report.append(f"{len(run.kept)} new suggested questions stored")
        return Outcome(sorted(published, key=_by_name), report)

    def _ask(
        self,
        database_name: str,
        metrics: Sequence[Metric],
        stored: Sequence[tuple[str, Suggestion]],
        run: _Run,
        report: list[str],
    ) -> list[Suggestion]:
        wanted = min(MAX_SUGGESTIONS, run.room - len(run.kept) + _SPARE)
        try:
            profiles = table_profiles(database_name)
        except Exception as error:
            profiles = []
            report.append(f"cannot read the table profiles: {error}")
        offered = [suggestion for _, suggestion in stored] + run.kept
        reply = self.ask(
            prompt(database_name, metrics, profiles, offered, wanted),
            SuggestedQuestions,
        )
        if reply is None:
            report.append("the model suggested nothing: its call failed")
            return []
        made = []
        for found in reply.questions[:wanted]:
            suggestion = from_model(found)
            if suggestion is None:
                report.append(
                    f"candidate {found.name!r} dropped: it names no question or metric"
                )
            else:
                made.append(suggestion)
        return made


def _by_name(suggestion: Suggestion) -> str:
    return suggestion.name


@dataclass
class _Run:
    """The candidates of one database in one run."""

    database_name: str
    project: Any
    #: State by shape of every stored question, rejected ones included.
    shapes: dict[tuple[Any, ...], str]
    #: The same, by :func:`question_of`.
    questions: dict[tuple[Any, ...], str]
    #: Saved query names the project already has.
    names: set[str]
    room: int
    report: list[str]
    kept: list[Suggestion] = field(default_factory=list)
    tried: int = 0

    @property
    def full(self) -> bool:
        return len(self.kept) >= self.room or self.tried >= MAX_TRIED

    def drop(self, suggestion: Suggestion, reason: str) -> None:
        self.report.append(f"candidate {suggestion.question!r} dropped: {reason}")

    def consider(
        self,
        suggestion: Suggestion,
        metrics: Sequence[Metric],
        source: str,
        model: str | None,
    ) -> None:
        from auto_ontology.dal.custom_analyses import (
            CustomAnalysisNameConflict,
            insert_suggestion,
        )

        state = self.shapes.get(shape(suggestion))
        if state is None and source == FROM_HISTORY:
            # The history holds this step's own check of every stored question
            # as a query of its own, and asked() leaves out its order and
            # limit, so only the question can match.
            state = self.questions.get(question_of(suggestion))
        if state == s.ANALYSIS_STATE_REJECTED:
            return self.drop(suggestion, "a person rejected the same query")
        if state is not None:
            return self.drop(suggestion, f"the same query is stored, {state}")
        reason = unknown_names(suggestion, metrics) if metrics else None
        if reason is None:
            self.tried += 1
            reason = unanswerable(self.project, suggestion)
        if reason is not None:
            return self.drop(suggestion, reason)
        name = semantic_name(suggestion.name, self.names)
        kept = replace(suggestion, name=name, certified=False)
        query = structured_query(kept, self.database_name, source, model)
        for title in _titles(kept.question, self.database_name):
            try:
                insert_suggestion(title, kept.why, query)
                break
            except CustomAnalysisNameConflict:
                continue
        else:
            return self.drop(suggestion, "every name for it is taken")
        self.names.add(name)
        self.shapes[shape(kept)] = s.ANALYSIS_STATE_SUGGESTED
        self.questions[question_of(kept)] = s.ANALYSIS_STATE_SUGGESTED
        self.kept.append(kept)
        self.report.append(f"suggested question {kept.question!r} stored as {name}")


def _titles(question: str, database_name: str) -> Iterable[str]:
    """Names for the custom analysis of ``question``, the plain one first;
    a custom analysis's name is unique across databases."""
    yield question[:191]
    for number in range(1, 10):
        suffix = (
            f" ({database_name})" if number == 1 else f" ({database_name} {number})"
        )
        yield question[: 191 - len(suffix)] + suffix
