# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The two steps around Ossie's dbt converter.

``fixtures/ossie_retail.yaml`` is what the ontology exports, and
``fixtures/semantic_manifest_converted.json`` what the dbt converter made of
it after :func:`prepare`, so the tests need no converter. What ``finish``
makes of that manifest was compiled, and its joins planned, by the semantic
layer's own compiler when the fixtures were recorded.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest
import yaml

from auto_ontology.hopsworks.semantic_bridge import (
    MANIFEST_NAME,
    Asked,
    Binding,
    Suggestion,
    asked,
    finish,
    prepare,
    project_name,
    publish,
    saved_query,
    unanswerable,
)

FIXTURES = Path(__file__).parent / "fixtures"

COLUMNS = {
    "retail.sales.customer": (
        "customer",
        ["customer_id", "email", "full_name", "country", "signup_date"],
    ),
    "retail.sales.orders": (
        "orders",
        ["order_id", "customer_id", "order_date", "status", "total_amount"],
    ),
    "retail.sales.order_item": (
        "order_item",
        ["order_item_id", "order_id", "product_id", "quantity", "unit_price"],
    ),
    "retail.sales.product": (
        "product",
        ["product_id", "name", "category", "list_price"],
    ),
    "retail.sales.payment": (
        "payment",
        ["payment_id", "order_id", "method", "amount", "paid_at"],
    ),
}


def _bindings(**renamed: dict[str, str]) -> dict[str, Binding]:
    """Every table mounted with features named after its columns, except the
    columns ``renamed`` gives by feature group."""
    return {
        source: Binding(
            group,
            1,
            {column: renamed.get(group, {}).get(column, column) for column in columns},
        )
        for source, (group, columns) in COLUMNS.items()
    }


@pytest.fixture
def ossie() -> dict[str, Any]:
    return yaml.safe_load((FIXTURES / "ossie_retail.yaml").read_text())


@pytest.fixture
def prepared(ossie: dict[str, Any]) -> dict[str, Any]:
    prepare(ossie)
    return ossie


@pytest.fixture
def converted() -> dict[str, Any]:
    return json.loads((FIXTURES / "semantic_manifest_converted.json").read_text())


def _model(manifest: dict[str, Any], name: str) -> dict[str, Any]:
    return next(m for m in manifest["semantic_models"] if m["name"] == name)


def _entities(manifest: dict[str, Any], name: str) -> list[tuple[str, str, str | None]]:
    return [
        (entity["name"], entity["type"], entity.get("expr"))
        for entity in _model(manifest, name)["entities"]
    ]


def _metrics(manifest: dict[str, Any]) -> set[str]:
    return {metric["name"] for metric in manifest["metrics"]}


def _expression(holder: dict[str, Any]) -> str:
    return holder["expression"]["dialects"][0]["expression"]


def test_aggregates_become_metrics_and_dates_time_dimensions(
    ossie: dict[str, Any],
) -> None:
    before = {metric["name"] for metric in ossie["metrics"]}

    report = prepare(ossie)

    metrics = {metric["name"]: metric for metric in ossie["metrics"]}
    assert set(metrics) - before == {
        "customer_lifetime_value",
        "total_revenue",
        "order_count",
        "average_order_value",
        "units_sold",
        "customer_count",
        "payment_count",
    }
    # A bare column is qualified by its dataset, which a metric needs.
    assert _expression(metrics["units_sold"]) == "SUM(order_item.quantity)"
    assert metrics["total_revenue"]["description"]
    fields = {
        (dataset["name"], found["name"]): found
        for dataset in ossie["datasets"]
        for found in dataset["fields"]
    }
    assert ("order", "total_revenue") not in fields
    time = {key for key, found in fields.items() if "dimension" in found}
    assert time == {
        ("customer", "signup_date"),
        ("order", "order_date"),
        ("payment", "paid_at"),
    }
    line_total = _expression(fields[("order_item", "order_item_line_total")])
    assert line_total == "quantity * unit_price"
    assert len(report) == 10
    assert "order_item.units_sold is an aggregate: metric units_sold" in report


def test_a_dataset_with_a_key_and_a_date_gets_a_count_metric(
    ossie: dict[str, Any],
) -> None:
    report = prepare(ossie)

    metrics = {metric["name"]: metric for metric in ossie["metrics"]}
    # The key is customer_number, a field over the column customer_id.
    assert (
        _expression(metrics["customer_count"]) == "COUNT(DISTINCT customer.customer_id)"
    )
    assert _expression(metrics["payment_count"]) == "COUNT(DISTINCT payment.payment_id)"
    assert (
        "metric customer_count added: the number of customer rows, "
        "by its key customer_number"
    ) in report
    # order_count already counts the orders; product and order_item have no date.
    assert not {
        "order_count_2",
        "order_count_count",
        "product_count",
        "order_item_count",
    } & set(metrics)
    assert sum(line.startswith("metric ") for line in report) == 2


def test_no_count_metric_without_a_single_column_key(ossie: dict[str, Any]) -> None:
    payment = next(d for d in ossie["datasets"] if d["name"] == "payment")
    payment["primary_key"] = ["payment_id", "order_id"]

    prepare(ossie)

    assert "payment_count" not in {metric["name"] for metric in ossie["metrics"]}


def test_the_manifest_is_bound_to_the_feature_groups(
    prepared: dict[str, Any], converted: dict[str, Any]
) -> None:
    report = finish(converted, prepared, _bindings())

    for source, (group, _) in COLUMNS.items():
        model = next(
            m
            for m in converted["semantic_models"]
            if m["config"]["meta"]["hopsworks"]["feature_group"] == group
        )
        assert model["config"]["meta"]["hopsworks"] == {
            "feature_group": group,
            "version": 1,
        }
        assert "node_relation" not in model, source
    assert _model(converted, "order")["defaults"] == {
        "agg_time_dimension": "order_date"
    }
    # order_item has no date column, so the semantic layer cannot hold its
    # one metric.
    assert report == [
        "metric units_sold left out: its table has no date or time column"
    ]
    assert _metrics(converted) == {
        "total_paid_amount",
        "revenue_per_customer",
        "revenue_per_customer_numerator",
        "revenue_per_customer_denominator",
        "customer_lifetime_value",
        "total_revenue",
        "order_count",
        "customer_count",
        "payment_count",
        "average_order_value",
    }


def test_a_foreign_key_takes_the_entity_name_of_the_key_it_points_at(
    prepared: dict[str, Any], converted: dict[str, Any]
) -> None:
    assert ("customer_id", "foreign", None) in _entities(converted, "order")

    finish(converted, prepared, _bindings())

    assert _entities(converted, "customer") == [
        ("customer_number", "primary", "customer_id")
    ]
    assert _entities(converted, "order") == [
        ("order_id", "primary", None),
        ("customer_number", "foreign", "customer_id"),
    ]
    assert ("product_number", "foreign", "product_id") in _entities(
        converted, "order_item"
    )


def test_two_keys_of_one_name_are_two_entities(
    prepared: dict[str, Any], converted: dict[str, Any]
) -> None:
    # Both tables call their key "id", as most schemas do.
    for dataset, old in (("customer", "customer_number"), ("order", "order_id")):
        found = next(d for d in prepared["datasets"] if d["name"] == dataset)
        found["primary_key"] = ["id"]
        entity = next(
            e for e in _model(converted, dataset)["entities"] if e["name"] == old
        )
        entity.update(name="id", expr=entity.get("expr") or old)
    for relationship in prepared["relationships"]:
        if relationship["to"] in ("customer", "order"):
            relationship["to_columns"] = ["id"]

    report = finish(converted, prepared, _bindings())

    assert _entities(converted, "customer") == [("customer", "primary", "customer_id")]
    assert _entities(converted, "order") == [
        ("order", "primary", "order_id"),
        ("customer", "foreign", "customer_id"),
    ]
    assert ("order", "foreign", "order_id") in _entities(converted, "payment")
    assert "key customer.id is the entity customer" in report


def test_a_second_foreign_key_to_one_table_is_left_out_and_said(
    prepared: dict[str, Any], converted: dict[str, Any]
) -> None:
    prepared["relationships"].append(
        {
            "name": "order_referrer_to_customer",
            "from": "order",
            "to": "customer",
            "from_columns": ["referrer_id"],
            "to_columns": ["customer_number"],
        }
    )
    _model(converted, "order")["entities"].append(
        {"name": "referrer_id", "type": "foreign", "expr": "customer_id"}
    )

    report = finish(converted, prepared, _bindings())

    assert [name for name, _, _ in _entities(converted, "order")] == [
        "order_id",
        "customer_number",
    ]
    assert (
        "join order.referrer_id to customer left out: order joins customer "
        "through another key already"
    ) in report


def test_a_table_that_is_not_mounted_leaves_with_what_reads_it(
    prepared: dict[str, Any], converted: dict[str, Any]
) -> None:
    bindings = _bindings()
    del bindings["retail.sales.customer"]

    report = finish(converted, prepared, bindings)

    assert "customer" not in {m["name"] for m in converted["semantic_models"]}
    # The ratio reads a metric on the customer table.
    assert not {"revenue_per_customer", "revenue_per_customer_denominator"} & _metrics(
        converted
    )
    assert "revenue_per_customer_numerator" in _metrics(converted)
    assert report[0] == (
        "semantic model customer left out: its table retail.sales.customer is "
        "not mounted as a feature group"
    )
    assert (
        "metric revenue_per_customer left out: it reads "
        "revenue_per_customer_denominator"
    ) in report


def test_a_column_whose_feature_has_another_name_is_left_out(
    prepared: dict[str, Any], converted: dict[str, Any]
) -> None:
    bindings = _bindings(
        customer={"country": "billing_country"}, orders={"total_amount": "amount_eur"}
    )

    report = finish(converted, prepared, bindings)

    dimensions = {d["name"] for d in _model(converted, "customer")["dimensions"]}
    assert "customer_country" not in dimensions and "customer_email" in dimensions
    assert (
        "customer.customer_country left out: it reads column country through "
        "feature billing_country, and the semantic layer addresses a column by "
        "its feature's name"
    ) in report
    assert not {"total_revenue", "average_order_value"} & _metrics(converted)
    assert "order_count" in _metrics(converted)


def test_a_column_the_feature_group_does_not_mount_is_left_out_as_such(
    prepared: dict[str, Any], converted: dict[str, Any]
) -> None:
    bindings = _bindings()
    customer = bindings["retail.sales.customer"]
    bindings["retail.sales.customer"] = Binding(
        customer.feature_group,
        customer.version,
        {k: v for k, v in customer.features.items() if k != "email"},
    )

    report = finish(converted, prepared, bindings)

    assert (
        "customer.customer_email left out: it reads column email, which the "
        "feature group does not mount"
    ) in report


def test_a_column_is_read_by_its_feature_whatever_the_case(
    prepared: dict[str, Any], converted: dict[str, Any]
) -> None:
    bindings = _bindings()
    bindings["retail.sales.customer"] = Binding(
        "customer",
        1,
        {column.upper(): column for column in COLUMNS["retail.sales.customer"][1]},
    )
    country = next(
        d
        for d in _model(converted, "customer")["dimensions"]
        if d["name"] == "customer_country"
    )
    country["expr"] = "COUNTRY"

    finish(converted, prepared, bindings)

    assert country["expr"] == "country"
    assert _entities(converted, "customer") == [
        ("customer_number", "primary", "customer_id")
    ]


def test_a_name_the_semantic_layer_refuses_is_changed_and_said(
    prepared: dict[str, Any], converted: dict[str, Any]
) -> None:
    dimensions = _model(converted, "product")["dimensions"]
    dimensions.append({"name": "year", "type": "categorical", "expr": "category"})
    dimensions.append({"name": "größe", "type": "categorical", "expr": "name"})

    report = finish(converted, prepared, _bindings())

    names = {d["name"]: d.get("expr") for d in dimensions}
    assert names["year_value"] == "category"
    assert names["gr_e"] == "name"
    assert (
        "product.year is named year_value: the semantic layer does not accept its name"
    ) in report


def test_saved_queries_are_added_as_they_are(
    prepared: dict[str, Any], converted: dict[str, Any]
) -> None:
    query = {
        "name": "revenue_by_country",
        "label": "Revenue by country (suggested)",
        "query_params": {
            "metrics": ["total_revenue"],
            "group_by": ["Dimension('customer_number__customer_country')"],
        },
    }
    given = copy.deepcopy(query)

    finish(converted, prepared, _bindings(), [query])

    assert converted["saved_queries"] == [given]
    assert converted["saved_queries"][0] is not query


class FakeDatasets:
    def __init__(self, existing: set[str]) -> None:
        self.directories = set(existing)
        self.uploads: list[tuple[str, str, dict[str, Any]]] = []

    def exists(self, path: str) -> bool:
        return path in self.directories

    def mkdir(self, path: str) -> str:
        self.directories.add(path)
        return path

    def upload(self, local: str, target: str, overwrite: bool = False) -> str:
        assert overwrite and target in self.directories
        self.uploads.append(
            (Path(local).name, target, json.loads(Path(local).read_text()))
        )
        return f"{target}/{Path(local).name}"


class FakeSemanticProject:
    def __init__(self, refuse: Exception | None) -> None:
        self._refuse = refuse
        self.compiled = 0

    def compile(self, wait: bool = False) -> str:
        assert wait
        self.compiled += 1
        if self._refuse is not None:
            raise self._refuse
        return f"build-{self.compiled}"


class FakeSemanticLayer:
    def __init__(self, refuse: Exception | None = None) -> None:
        self._refuse = refuse
        self.projects: dict[str, FakeSemanticProject] = {}
        self.created: list[tuple[str, str, str]] = []

    def get_project(self, name: str) -> FakeSemanticProject | None:
        return self.projects.get(name)

    def create_project(self, name: str, root: str, format: str) -> FakeSemanticProject:
        self.created.append((name, root, format))
        self.projects[name] = FakeSemanticProject(self._refuse)
        return self.projects[name]


def test_a_manifest_is_published_as_the_semantic_projects_only_file(
    tmp_path: Path,
) -> None:
    layer, datasets = FakeSemanticLayer(), FakeDatasets(set())
    root = "Resources/ontology/sales-ontology/semantic"
    name = project_name("sales-ontology")
    assert name == "sales_ontology"

    first = publish(layer, datasets, name, root, {"metrics": [1]}, tmp_path / "s")
    second = publish(layer, datasets, name, root, {"metrics": [2]}, tmp_path / "s")

    assert (first, second) == ("build-1", "build-2")
    assert layer.created == [("sales_ontology", root, "MANIFEST_JSON")]
    assert datasets.uploads == [
        (MANIFEST_NAME, root, {"metrics": [1]}),
        (MANIFEST_NAME, root, {"metrics": [2]}),
    ]


def test_a_manifest_the_semantic_layer_refuses_raises_its_issues(
    tmp_path: Path,
) -> None:
    refused = RuntimeError("INVALID: 2 errors")
    layer, datasets = FakeSemanticLayer(refused), FakeDatasets({"semantic"})

    with pytest.raises(RuntimeError, match="2 errors"):
        publish(layer, datasets, "sales", "semantic", {"metrics": []}, tmp_path)

    assert len(datasets.uploads) == 1


def test_a_suggestion_is_a_saved_query_that_says_it_was_generated() -> None:
    suggestion = Suggestion(
        name="revenue_by_country_monthly",
        question="How much revenue does each country bring in per month?",
        metrics=("total_revenue",),
        group_by=(
            "metric_time__month",
            "customer_number__customer_country",
            "order_id",
        ),
        where=("{{ Dimension('order_id__order_status') }} = 'COMPLETED'",),
        order_by=("-total_revenue", "metric_time__month"),
        limit=100,
        why="Revenue is the measure most analyses start from.",
    )

    assert saved_query(suggestion) == {
        "name": "revenue_by_country_monthly",
        "label": "How much revenue does each country bring in per month? (suggested)",
        "description": (
            "Generated by the ontology, not yet certified. Revenue is the "
            "measure most analyses start from."
        ),
        "query_params": {
            "metrics": ["total_revenue"],
            "group_by": [
                "TimeDimension('metric_time', 'month')",
                "Dimension('customer_number__customer_country')",
                "Entity('order_id')",
            ],
            "where": {
                "where_filters": [
                    {
                        "where_sql_template": (
                            "{{ Dimension('order_id__order_status') }} = 'COMPLETED'"
                        )
                    }
                ]
            },
            "order_by": [
                "Metric('total_revenue').descending(True)",
                "TimeDimension('metric_time', 'month')",
            ],
            "limit": 100,
        },
        "exports": [],
    }


def test_a_certified_question_keeps_its_wording_within_the_label_limit() -> None:
    certified = saved_query(
        Suggestion("orders", "How many orders?", ("order_count",), certified=True)
    )
    assert certified["label"] == "How many orders?"
    assert certified["description"] == "Certified in the ontology."
    assert certified["query_params"] == {"metrics": ["order_count"], "group_by": []}

    long = saved_query(Suggestion("long", "why " * 100, ("order_count",)))
    assert len(long["label"]) <= 255 and long["label"].endswith(" (suggested)")


class FakeAnswers:
    def __init__(self, answer: Any) -> None:
        self._answer = answer
        self.asked: list[dict[str, Any]] = []

    def query(self, **request: Any) -> list[dict[str, Any]]:
        self.asked.append(request)
        if isinstance(self._answer, Exception):
            raise self._answer
        return self._answer


def test_a_suggestion_is_kept_only_if_the_semantic_layer_answers_it_with_rows() -> None:
    suggestion = Suggestion(
        "revenue_by_country",
        "Which countries bring in the most revenue?",
        ("total_revenue",),
        group_by=("customer__country",),
        order_by=("-total_revenue",),
        limit=500,
    )
    answered = FakeAnswers([{"customer__country": "SE", "total_revenue": 10}])

    assert unanswerable(answered, suggestion) is None
    assert answered.asked == [
        {
            "metrics": ["total_revenue"],
            "group_by": ["customer__country"],
            "where": None,
            "order_by": ["-total_revenue"],
            "limit": 10,
            "dataframe_type": "python",
        }
    ]
    assert unanswerable(FakeAnswers([]), suggestion) == "it returns no rows"
    refused = unanswerable(
        FakeAnswers(RuntimeError("'customer__country' is not available")), suggestion
    )
    assert refused == (
        "the semantic layer refused it: 'customer__country' is not available"
    )


def _run(user: str, request: Any, status: str = "SUCCEEDED", rows: int = 5) -> dict:
    return {"user": user, "status": status, "rows": rows, "request": request}


def test_the_query_history_is_read_as_questions_by_how_many_members_ask_them() -> None:
    revenue = {
        "metrics": ["total_revenue"],
        "groupBy": [
            {"name": "metric_time", "grain": "month"},
            {"name": "customer__customer_country"},
        ],
    }
    history = [
        _run("ann", {**revenue, "where": ["{{ Dimension('x') }} = 'secret'"]}),
        _run("bob", json.dumps({**revenue, "limit": 5, "orderBy": [{"name": "x"}]})),
        _run("ann", revenue),
        _run("ann", {"metrics": ["order_count"]}),
        _run("ann", {"metrics": ["order_count"]}),
        _run("ann", {"metrics": ["order_count"]}),
        # None of these is a question worth offering.
        _run("cat", {"metrics": ["total_paid_amount"]}, status="FAILED"),
        _run("cat", {"metrics": ["total_paid_amount"]}, rows=0),
        _run("cat", {"savedQuery": "revenue_by_country"}),
        _run("cat", None),
        _run("cat", "{"),
    ]

    [first, second] = asked(history)

    assert (first.times, first.users) == (3, 2)
    assert first.suggestion.metrics == ("total_revenue",)
    assert first.suggestion.group_by == (
        "customer__customer_country",
        "metric_time__month",
    )
    assert first.suggestion.question == "Total revenue by customer country, per month"
    assert first.suggestion.why == "Asked 3 times by 2 members."
    # Nothing a member filtered on is kept.
    assert first.suggestion.where == ()
    assert "secret" not in str(first)
    assert (second.times, second.users) == (3, 1)
    assert second.suggestion.question == "Order count"
    assert second.suggestion.name.startswith("asked_order_count_")
    assert isinstance(second, Asked)
    # The same history gives the same names, so a question is published once.
    assert [q.suggestion.name for q in asked(history)] == [
        first.suggestion.name,
        second.suggestion.name,
    ]
