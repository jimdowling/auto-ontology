# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The ontology as a Hopsworks semantic project: what goes around Ossie's dbt converter.

The ontology is exported as an Apache Ossie semantic model, and Ossie's dbt
converter turns that into dbt's ``semantic_manifest.json``, which the Hopsworks
semantic layer reads. Converted as it comes, the manifest parses there and does
not compile. Two steps of our own make it compile:

  :func:`prepare`  on the Ossie model, before the converter
  :func:`finish`   on the manifest, after it

Both change their argument in place and return a report, one line for each
thing they changed or left out. Nothing is lost silently: what the semantic
layer cannot hold is in the report. :func:`publish` then makes the manifest
the definitions of a semantic project and compiles it.

The semantic layer reads a mounted table through a Trino catalog of its data
source and addresses a column by the name of its feature, so a column whose
feature is not named after it cannot be carried and is left out.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import sqlglot
import sqlglot.expressions as exp

#: The one file name the semantic layer reads a manifest from.
MANIFEST_NAME = "semantic_manifest.json"

#: Ossie datatypes that make a field a time dimension.
_TEMPORAL = {"Date", "DateTime", "Timestamp", "TimestampTz", "Time"}
_EXTENSIONS = (
    "description",
    "ai_context",
    "custom_extensions",
    "nonportable_extensions",
)

#: What the semantic layer accepts as the name of a model, entity, dimension
#: or metric (its validator's NAME, reserved names and keyword list).
_NAME = re.compile(r"[a-z]((?!__)[a-z0-9_])*[a-z0-9]\Z")
_GRAINS = {
    "nanosecond",
    "microsecond",
    "millisecond",
    "second",
    "minute",
    "hour",
    "day",
    "week",
    "month",
    "quarter",
    "year",
}
_RESERVED = {"metric_time", "mf_internal_uuid"}
_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_$]*\Z")
_KEYWORDS = {
    "and",
    "as",
    "create",
    "distinct",
    "for",
    "from",
    "full",
    "having",
    "in",
    "inner",
    "into",
    "is",
    "join",
    "left",
    "like",
    "natural",
    "not",
    "null",
    "on",
    "or",
    "right",
    "select",
    "union",
    "using",
    "where",
    "with",
}


@dataclass(frozen=True)
class Binding:
    """The feature group a source table was mounted as."""

    feature_group: str
    version: int
    #: Feature name by source column name.
    features: Mapping[str, str]
    #: Only for a feature group of another project's feature store.
    feature_store: str | None = None

    def feature(self, column: str) -> str | None:
        """The feature the semantic layer can read ``column`` by: the one
        named after it, whatever the case. ``None`` when the column was not
        mounted or its feature carries another name."""
        named = {
            source.lower(): feature for source, feature in self.features.items()
        }.get(column.lower())
        return named if named is not None and named.lower() == column.lower() else None


@dataclass
class _Models:
    """The manifest's semantic models and metrics while they are reworked."""

    manifest: dict[str, Any]
    report: list[str] = field(default_factory=list)

    @property
    def models(self) -> list[dict[str, Any]]:
        return self.manifest.setdefault("semantic_models", [])

    @property
    def metrics(self) -> list[dict[str, Any]]:
        return self.manifest.setdefault("metrics", [])

    def model_of(self, metric: dict[str, Any]) -> str | None:
        params = (metric.get("type_params") or {}).get("metric_aggregation_params")
        return (params or {}).get("semantic_model")

    def drop_metrics(self, names: set[str], why: str) -> None:
        """Remove the metrics ``names`` and every metric that reads one."""
        dropped: dict[str, str] = dict.fromkeys(names, why)
        changed = True
        while changed:
            changed = False
            for metric in self.metrics:
                if metric["name"] in dropped:
                    continue
                read = _inputs(metric) & set(dropped)
                if read:
                    dropped[metric["name"]] = f"it reads {', '.join(sorted(read))}"
                    changed = True
        for name, reason in dropped.items():
            self.report.append(f"metric {name} left out: {reason}")
        self.manifest["metrics"] = [m for m in self.metrics if m["name"] not in dropped]


def _inputs(metric: dict[str, Any]) -> set[str]:
    params = metric.get("type_params") or {}
    named = [params.get("numerator"), params.get("denominator")]
    named += params.get("metrics") or []
    return {found["name"] for found in named if isinstance(found, dict)}


def _parse(text: str) -> exp.Expression | None:
    try:
        return sqlglot.parse_one(text, read="snowflake")
    except sqlglot.errors.SqlglotError:
        return None


def _expression(holder: dict[str, Any]) -> tuple[dict[str, Any], str]:
    """The dialect entry an Ossie expression carries, and its text."""
    expression = holder.get("expression") or {}
    entry = (expression.get("dialects") or [{}])[0]
    return entry, str(entry.get("expression") or "")


def prepare(model: dict[str, Any]) -> list[str]:
    """Rework the Ossie semantic model ``model`` so that the dbt converter
    makes metrics and time dimensions of it.

    A dataset field whose expression aggregates is a SQL attribute, which the
    converter would turn into a dimension: it becomes a metric. A field of a
    temporal datatype is marked as a time dimension. A row-level expression
    loses the table qualifiers of its SQL, which a dimension does not have.
    A dataset with a single-column key and a time dimension gets a metric
    ``<dataset>_count`` of its distinct keys unless a metric counts them
    already, so a source with no aggregate in its history still has one.
    """
    report: list[str] = []
    datasets = {str(dataset["name"]) for dataset in model.get("datasets") or []}
    metrics = model.setdefault("metrics", [])
    taken = {str(metric["name"]) for metric in metrics}
    for dataset in model.get("datasets") or []:
        kept = []
        for found in dataset.get("fields") or []:
            entry, text = _expression(found)
            tree = _parse(text)
            if tree is not None and tree.find(exp.AggFunc) is not None:
                name = str(found["name"])
                if name in taken:
                    name = f"{dataset['name']}_{name}"
                taken.add(name)
                for column in tree.find_all(exp.Column):
                    if column.table not in datasets:
                        column.set("table", exp.to_identifier(str(dataset["name"])))
                        column.set("db", None)
                        column.set("catalog", None)
                entry["expression"] = tree.sql(dialect="snowflake")
                metric = {"name": name, "expression": found["expression"]}
                metric.update({key: found[key] for key in _EXTENSIONS if key in found})
                metrics.append(metric)
                report.append(
                    f"{dataset['name']}.{found['name']} is an aggregate: metric {name}"
                )
                continue
            if found.get("datatype") in _TEMPORAL and "dimension" not in found:
                found["dimension"] = {"is_time": True}
                report.append(f"{dataset['name']}.{found['name']} is a time dimension")
            if tree is not None:
                qualified = [
                    column for column in tree.find_all(exp.Column) if column.table
                ]
                for column in qualified:
                    column.set("table", None)
                    column.set("db", None)
                    column.set("catalog", None)
                if qualified:
                    entry["expression"] = tree.sql(dialect="snowflake")
            kept.append(found)
        dataset["fields"] = kept
        counted = _count(dataset, metrics, taken)
        if counted is not None:
            report.append(
                f"metric {counted} added: the number of {dataset['name']} rows, "
                f"by its key {dataset['primary_key'][0]}"
            )
    if not metrics:
        model.pop("metrics")
    return report


def _count(
    dataset: dict[str, Any], metrics: list[dict[str, Any]], taken: set[str]
) -> str | None:
    """Add the metric ``<dataset>_count``, the number of distinct keys of a
    dataset with a single-column key and a time dimension, unless a metric is
    already that count; returns the name added, or ``None``."""
    keys = dataset.get("primary_key") or []
    fields = {str(found["name"]): found for found in dataset.get("fields") or []}
    if len(keys) != 1 or str(keys[0]) not in fields:
        return None
    if not any(
        (found.get("dimension") or {}).get("is_time") for found in fields.values()
    ):
        return None
    key = _parse(_expression(fields[str(keys[0])])[1])
    if not isinstance(key, exp.Column):
        return None
    name = str(dataset["name"])
    for metric in metrics:
        tree = _parse(_expression(metric)[1])
        counted = tree.find(exp.Column) if isinstance(tree, exp.Count) else None
        if (
            counted is not None
            and counted.name == key.name
            and counted.table in ("", name)
        ):
            return None
    made = f"{name}_count"
    if made in taken:
        return None
    taken.add(made)
    metrics.append(
        {
            "name": made,
            "expression": {
                "dialects": [
                    {
                        "dialect": "ANSI_SQL",
                        "expression": f"COUNT(DISTINCT {name}.{key.name})",
                    }
                ]
            },
            "description": f"Number of {name} rows, counted by {keys[0]}",
        }
    )
    return made


def _valid(name: str, used: Iterable[str]) -> str:
    """``name`` as the semantic layer accepts one, and not in ``used``."""
    made = re.sub(r"[^a-z0-9_]+", "_", name.lower())
    made = re.sub(r"_{2,}", "_", made).strip("_")
    if not made or not made[0].isalpha():
        made = f"n_{made}" if made else "n"
    if len(made) < 2 or made in _GRAINS | _RESERVED | _KEYWORDS:
        made = f"{made}_value"
    taken = set(used)
    candidate, number = made, 2
    while candidate in taken:
        candidate = f"{made}_{number}"
        number += 1
    return candidate


def semantic_name(name: str, used: Iterable[str] = ()) -> str:
    """``name`` as the semantic layer accepts the name of a model, entity,
    dimension, metric or saved query, and not in ``used``."""
    return _valid(name, used)


def _acceptable(name: str) -> bool:
    return bool(_NAME.match(name)) and name not in _GRAINS | _RESERVED | _KEYWORDS


def _elements(model: dict[str, Any]) -> list[dict[str, Any]]:
    return [*(model.get("entities") or []), *(model.get("dimensions") or [])]


def _source(model: dict[str, Any]) -> str:
    relation = model.get("node_relation") or {}
    parts = (
        relation.get("database"),
        relation.get("schema_name"),
        relation.get("alias"),
    )
    return ".".join(part for part in parts if part)


def _bind(state: _Models, bindings: Mapping[str, Binding]) -> dict[str, Binding]:
    """Bind every semantic model to its feature group; a model whose table
    was not mounted is left out with the metrics on it."""
    bound: dict[str, Binding] = {}
    kept = []
    for model in state.models:
        binding = bindings.get(_source(model))
        if binding is None:
            state.report.append(
                f"semantic model {model['name']} left out: its table "
                f"{_source(model)} is not mounted as a feature group"
            )
            continue
        hopsworks = {"feature_group": binding.feature_group, "version": binding.version}
        if binding.feature_store:
            hopsworks["feature_store"] = binding.feature_store
        config = model.setdefault("config", {}) or {}
        meta = config.setdefault("meta", {}) or {}
        meta["hopsworks"] = {**(meta.get("hopsworks") or {}), **hopsworks}
        config["meta"] = meta
        model["config"] = config
        # Its parts are checked against SQL keywords even when the binding
        # decides, and it names a schema that is no feature store.
        model.pop("node_relation", None)
        bound[model["name"]] = binding
        kept.append(model)
    state.manifest["semantic_models"] = kept
    unbound = {m["name"] for m in state.metrics if state.model_of(m) not in bound}
    unbound -= {m["name"] for m in state.metrics if state.model_of(m) is None}
    if unbound:
        state.drop_metrics(unbound, "its table is not mounted")
    return bound


def _readable(text: str, binding: Binding) -> str | None:
    """``text`` with every column written as its feature, or ``None`` when a
    column it reads has no feature named after it."""
    if _IDENTIFIER.match(text):
        # A bare name is a column, also when it reads as an SQL keyword.
        return binding.feature(text)
    tree = _parse(text)
    if tree is None:
        return None
    for column in tree.find_all(exp.Column):
        feature = binding.feature(column.name)
        if feature is None:
            return None
        column.set("this", exp.to_identifier(feature))
    return tree.sql(dialect="snowflake")


def _unreadable(text: str, binding: Binding) -> str:
    """Why ``text``, which :func:`_readable` refused, cannot be written in
    feature names: the first column it reads that is not mounted, or whose
    feature carries another name."""
    tree = None if _IDENTIFIER.match(text) else _parse(text)
    columns = [text] if tree is None else [c.name for c in tree.find_all(exp.Column)]
    mounted = {source.lower(): feature for source, feature in binding.features.items()}
    for column in columns:
        feature = mounted.get(column.lower())
        if feature is None:
            return f"it reads column {column}, which the feature group does not mount"
        if feature.lower() != column.lower():
            return (
                f"it reads column {column} through feature {feature}, and the "
                "semantic layer addresses a column by its feature's name"
            )
    return "it reads a column the semantic layer cannot address"


def _columns(state: _Models, bound: Mapping[str, Binding]) -> None:
    """Write every expression in feature names, and leave out what reads a
    column the semantic layer cannot address."""
    for model in state.models:
        binding = bound[model["name"]]
        for kind in ("entities", "dimensions"):
            kept = []
            for element in model.get(kind) or []:
                source = str(element.get("expr") or element["name"])
                text = _readable(source, binding)
                if text is None:
                    state.report.append(
                        f"{model['name']}.{element['name']} left out: "
                        f"{_unreadable(source, binding)}"
                    )
                    continue
                if text != element["name"]:
                    element["expr"] = text
                kept.append(element)
            model[kind] = kept
    unreadable: dict[str, str] = {}
    for metric in state.metrics:
        owner = state.model_of(metric)
        if owner is None:
            continue
        params = metric["type_params"]
        source = str(params.get("expr") or "")
        text = _readable(source, bound[owner])
        if text is None:
            unreadable[metric["name"]] = _unreadable(source, bound[owner])
        else:
            params["expr"] = text
    for name, reason in unreadable.items():
        state.drop_metrics({name}, reason)


def _entities(state: _Models, ossie: Mapping[str, Any]) -> None:
    """Give every key an entity name of its own, shared by the foreign keys
    that point at it.

    The converter names an entity after its key field, and the semantic layer
    joins two models through entities of one name. So two tables whose keys
    are both called ``id`` would join each other, and a foreign key called
    otherwise than the key it points at would join nothing.
    """
    models = {model["name"]: model for model in state.models}
    keys = {
        str(dataset["name"]): str(dataset["primary_key"][0])
        for dataset in ossie.get("datasets") or []
        if len(dataset.get("primary_key") or []) == 1
    }
    relationships = [
        found
        for found in ossie.get("relationships") or []
        if len(found.get("from_columns") or []) == 1
        and found.get("from") in models
        and found.get("to") in models
    ]
    renamed: dict[str, str] = {}
    for name, model in models.items():
        primary = next(
            (e for e in model.get("entities") or [] if e.get("type") == "primary"),
            None,
        )
        if primary is None or primary["name"] != keys.get(name):
            continue
        pointing = [r for r in relationships if r["to"] == name]
        used = {e["name"] for e in _elements(model)} - {primary["name"]}
        for relationship in pointing:
            reader = models[relationship["from"]]
            used |= {e["name"] for e in _elements(reader)} - {
                str(relationship["from_columns"][0])
            }
        used |= set(renamed.values())
        new = primary["name"]
        if new in used or not new.startswith(name):
            new = _valid(name, used)
        if new != primary["name"]:
            primary.setdefault("expr", primary["name"])
            state.report.append(f"key {name}.{primary['name']} is the entity {new}")
            primary["name"] = new
        renamed[name] = new
    for relationship in relationships:
        reader, target = models[relationship["from"]], relationship["to"]
        column = str(relationship["from_columns"][0])
        if target not in renamed:
            continue
        entities = reader.get("entities") or []
        foreign = next(
            (
                e
                for e in entities
                if e.get("type") == "foreign"
                and e["name"] == column
                and not e.get("_joined")
            ),
            None,
        )
        if foreign is None:
            continue
        if any(e["name"] == renamed[target] for e in entities if e is not foreign):
            entities.remove(foreign)
            state.report.append(
                f"join {reader['name']}.{column} to {target} left out: "
                f"{reader['name']} joins {target} through another key already"
            )
            continue
        if foreign["name"] != renamed[target]:
            foreign.setdefault("expr", foreign["name"])
            foreign["name"] = renamed[target]
        foreign["_joined"] = True
    for model in state.models:
        for entity in model.get("entities") or []:
            entity.pop("_joined", None)


def _names(state: _Models) -> None:
    """Rename the dimensions and entities the semantic layer would refuse by
    name. One refused name invalidates the whole project."""
    for model in state.models:
        used = {element["name"] for element in _elements(model)}
        for element in _elements(model):
            if _acceptable(element["name"]):
                continue
            new = _valid(element["name"], used)
            element.setdefault("expr", element["name"])
            state.report.append(
                f"{model['name']}.{element['name']} is named {new}: the semantic "
                "layer does not accept its name"
            )
            used.add(new)
            element["name"] = new


def _time(state: _Models) -> None:
    """Give every model its aggregation time dimension, and leave out the
    metrics of a model that has no time dimension."""
    timeless = set()
    for model in state.models:
        times = [
            d["name"] for d in model.get("dimensions") or [] if d.get("type") == "time"
        ]
        if not times:
            timeless.add(model["name"])
            continue
        defaults = model.get("defaults") or {}
        if not defaults.get("agg_time_dimension"):
            defaults["agg_time_dimension"] = times[0]
            model["defaults"] = defaults
    undated = {m["name"] for m in state.metrics if state.model_of(m) in timeless}
    if undated:
        state.drop_metrics(undated, "its table has no date or time column")


def finish(
    manifest: dict[str, Any],
    ossie: Mapping[str, Any],
    bindings: Mapping[str, Binding],
    saved_queries: Sequence[Mapping[str, Any]] = (),
) -> list[str]:
    """Rework the converter's ``manifest`` into one the Hopsworks semantic
    layer compiles; returns the report.

    ``ossie`` is the Ossie model the manifest was converted from, read for its
    keys and relationships. ``bindings`` gives the feature group of each
    source table, by ``database.schema.table``. ``saved_queries`` are added as
    they are: they have to name the metrics, entities and dimensions the
    manifest has when this returns.
    """
    state = _Models(manifest)
    bound = _bind(state, bindings)
    _columns(state, bound)
    _entities(state, ossie)
    _names(state)
    _time(state)
    manifest["saved_queries"] = [
        *(manifest.get("saved_queries") or []),
        *(dict(query) for query in saved_queries),
    ]
    return state.report


@dataclass(frozen=True)
class Suggestion:
    """A question about the data, as the semantic layer answers it.

    ``group_by`` and ``order_by`` use the semantic layer's qualified names,
    such as ``customer__country`` and ``metric_time__month``; an ``order_by``
    that starts with ``-`` is descending. ``where`` holds conditions in the
    semantic layer's template form, such as
    ``{{ Dimension('order__status') }} = 'COMPLETED'``.
    """

    name: str
    question: str
    metrics: tuple[str, ...]
    group_by: tuple[str, ...] = ()
    where: tuple[str, ...] = ()
    order_by: tuple[str, ...] = ()
    limit: int | None = None
    #: Why the question is worth asking.
    why: str | None = None
    #: A person has confirmed it. Until then it is marked as generated.
    certified: bool = False


def _reference(name: str) -> str:
    """A qualified group-by name in the form a manifest refers to it by."""
    base, _, last = name.rpartition("__")
    if base and last in _GRAINS:
        return f"TimeDimension('{base}', '{last}')"
    return f"Dimension('{name}')" if base else f"Entity('{name}')"


def saved_query(suggestion: Suggestion) -> dict[str, Any]:
    """``suggestion`` as a saved query of a manifest.

    A saved query is the only form in which the semantic layer keeps a
    question, and it has no state of its own, so one that no person has
    certified says so in its label and description.
    """
    order_by = []
    for name in suggestion.order_by:
        descending = name.startswith("-")
        name = name.lstrip("-")
        target = f"Metric('{name}')" if name in suggestion.metrics else _reference(name)
        order_by.append(f"{target}.descending(True)" if descending else target)
    parameters: dict[str, Any] = {
        "metrics": list(suggestion.metrics),
        "group_by": [_reference(name) for name in suggestion.group_by],
    }
    if suggestion.where:
        parameters["where"] = {
            "where_filters": [
                {"where_sql_template": condition} for condition in suggestion.where
            ]
        }
    if order_by:
        parameters["order_by"] = order_by
    if suggestion.limit is not None:
        parameters["limit"] = suggestion.limit
    status = (
        "Certified in the ontology."
        if suggestion.certified
        else "Generated by the ontology, not yet certified."
    )
    label = suggestion.question.strip()
    if not suggestion.certified:
        label = f"{label[:243]} (suggested)"
    return {
        "name": suggestion.name,
        "label": label[:255],
        "description": " ".join(filter(None, (status, suggestion.why)))[:1000],
        "query_params": parameters,
        "exports": [],
    }


@dataclass(frozen=True)
class Asked:
    """A question members have put to the semantic layer, by its shape."""

    suggestion: Suggestion
    #: Executions that succeeded with rows.
    times: int
    #: Members who ran it.
    users: int


def _qualified(reference: Any) -> str | None:
    """A group-by of a recorded request as a qualified name."""
    if isinstance(reference, str):
        return reference
    if not isinstance(reference, Mapping) or not reference.get("name"):
        return None
    if reference.get("grain"):
        return f"{reference['name']}__{reference['grain']}"
    part = reference.get("datePart", reference.get("date_part"))
    return f"{reference['name']}__extract_{part}" if part else str(reference["name"])


def _words(name: str) -> str:
    base, _, last = name.rpartition("__")
    if base and last in _GRAINS:
        return f"per {last}"
    return last.replace("_", " ")


def asked(history: Iterable[Mapping[str, Any]]) -> list[Asked]:
    """The questions in a semantic project's query history, most asked first.

    ``history`` are the rows of the client's ``SemanticProject.query_history``
    as mappings. A question is the metrics and the grouping of a query that
    succeeded and returned rows; two queries that differ only in their
    conditions, order or limit are one question, counted by executions and by
    members. Conditions are left out on purpose: they hold the values a member
    filtered on, which are nobody else's to read and no part of a question
    worth offering to everyone. A run of a saved query is not counted: it is a
    question the project already has.
    """
    found: dict[tuple[tuple[str, ...], tuple[str, ...]], tuple[int, set[str]]] = {}
    for row in history:
        request = row.get("request")
        if isinstance(request, str):
            try:
                request = json.loads(request)
            except ValueError:
                continue
        if not isinstance(request, Mapping) or request.get("savedQuery"):
            continue
        if str(row.get("status", "")).upper() != "SUCCEEDED" or not row.get("rows"):
            continue
        metrics = tuple(sorted(str(metric) for metric in request.get("metrics") or []))
        if not metrics:
            continue
        references = [_qualified(found) for found in request.get("groupBy") or []]
        group_by = tuple(sorted(name for name in references if name))
        times, users = found.get((metrics, group_by), (0, set()))
        found[(metrics, group_by)] = (times + 1, users | {str(row.get("user"))})
    questions = []
    for (metrics, group_by), (times, users) in found.items():
        shape = "|".join((*metrics, "", *group_by))
        digest = hashlib.sha256(shape.encode()).hexdigest()[:8]
        dimensions = [
            _words(name) for name in group_by if not _words(name).startswith("per ")
        ]
        grains = [_words(name) for name in group_by if _words(name).startswith("per ")]
        question = " and ".join(_words(metric) for metric in metrics)
        if dimensions:
            question += f" by {', '.join(dimensions)}"
        if grains:
            question += f", {' '.join(grains)}"
        questions.append(
            Asked(
                Suggestion(
                    name=f"asked_{_valid(metrics[0], ())[:40]}_{digest}",
                    question=question[:1].upper() + question[1:],
                    metrics=metrics,
                    group_by=group_by,
                    why=f"Asked {times} times by {len(users)} members.",
                ),
                times,
                len(users),
            )
        )
    return sorted(questions, key=lambda q: (-q.users, -q.times, q.suggestion.name))


def unanswerable(project: Any, suggestion: Suggestion) -> str | None:
    """Why the semantic project ``project`` of the ``hopsworks`` client cannot
    answer ``suggestion``, or ``None`` when it answers with rows.

    The question is run as the caller, on the project's current build and
    with at most ten rows asked for, so it need not be a saved query yet. A
    suggestion is worth keeping only if this returns ``None``.
    """
    try:
        rows = project.query(
            metrics=list(suggestion.metrics),
            group_by=list(suggestion.group_by) or None,
            where=list(suggestion.where) or None,
            order_by=list(suggestion.order_by) or None,
            limit=min(suggestion.limit or 10, 10),
            dataframe_type="python",
        )
    except Exception as exc:
        return f"the semantic layer refused it: {exc}"
    return None if rows else "it returns no rows"


def project_name(slug: str) -> str:
    """The semantic project of the ontology system ``slug``: its name as the
    semantic layer accepts one."""
    return _valid(slug, ())


def publish(
    semantic_layer: Any,
    datasets: Any,
    name: str,
    root: str,
    manifest: Mapping[str, Any],
    scratch: Path,
) -> Any:
    """Make ``manifest`` the definitions of the semantic project ``name`` and
    compile it; returns the client's build, which is valid.

    ``semantic_layer`` and ``datasets`` are the semantic layer API and the
    dataset API of the ``hopsworks`` client, ``root`` the project's folder,
    relative to the Hopsworks project, and ``scratch`` a local directory. The
    semantic project is created on first use. The file goes up through the
    dataset API: the semantic layer's own files API refuses a project of this
    format.

    Raises the client's ``SemanticBuildException``, which carries the issues,
    when the manifest does not compile. The semantic project then keeps
    answering from its last valid build, and the folder holds the manifest
    that was refused until the next publication.
    """
    scratch.mkdir(parents=True, exist_ok=True)
    local = scratch / MANIFEST_NAME
    local.write_text(json.dumps(manifest, indent=1, sort_keys=True))
    if not datasets.exists(root):
        datasets.mkdir(root)
    datasets.upload(str(local), root, overwrite=True)
    project = semantic_layer.get_project(name)
    if project is None:
        project = semantic_layer.create_project(name, root, format="MANIFEST_JSON")
    return project.compile(wait=True)
