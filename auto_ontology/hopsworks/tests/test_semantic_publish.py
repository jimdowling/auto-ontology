# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A database's ontology published as a semantic project, end to end.

The export is faked with ``fixtures/ossie_retail.yaml``, the client with fakes;
the converter is Apache Ossie's own. What is published is compared with what
:func:`finish` makes of ``fixtures/semantic_manifest_converted.json``, the
converter's output recorded with the fixtures, which the semantic layer's
compiler accepted.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import yaml

from auto_ontology.hopsworks import mounting, semantic_publish
from auto_ontology.hopsworks.mount import Column, Table
from auto_ontology.hopsworks.mounting import CatalogTable
from auto_ontology.hopsworks.semantic_bridge import (
    MANIFEST_NAME,
    Suggestion,
    finish,
    prepare,
    saved_query,
)
from auto_ontology.hopsworks.semantic_publish import (
    SKIPPED,
    Target,
    catalog_name,
    publish_compiled,
    publish_database,
)
from auto_ontology.hopsworks.semantic_suggest import Outcome, Suggester
from auto_ontology.hopsworks.tests.test_mount import FakeSource, FakeStore, feature
from auto_ontology.hopsworks.tests.test_semantic_bridge import (
    COLUMNS,
    FakeDatasets,
    _bindings,
)

FIXTURES = Path(__file__).parent / "fixtures"
SYSTEM = "sales-ontology"
DIRECTORY = "Resources/ontology/sales-ontology"
PROJECT = "sales_ontology_retail"
ROOT = f"{DIRECTORY}/semantic/{PROJECT}"


class Store(FakeStore):
    def __init__(self) -> None:
        super().__init__()
        self.sources: dict[str, FakeSource] = {}

    def get_data_source(self, name: str) -> Any:
        return self.sources.get(name) or SimpleNamespace(storage_connector=None)


class Disabled(Exception):
    """What the client raises for a semantic layer that is switched off."""

    response = SimpleNamespace(status_code=404)


class Refused(Exception):
    """The client's SemanticBuildException, by what it carries."""

    def __init__(self, issues: list[str]) -> None:
        super().__init__(
            f"Build 8 of semantic project '{PROJECT}' is INVALID with "
            f"{len(issues)} errors and 0 warnings.\n" + "\n".join(issues)
        )
        self.build = SimpleNamespace(id=8, status="INVALID")
        self.issues = issues


class FakeLayer:
    def __init__(self) -> None:
        self.on = True
        self.refuse: Exception | None = None
        self.projects: dict[str, SimpleNamespace] = {}
        self.created: list[tuple[str, str, str]] = []
        self.builds: list[SimpleNamespace] = []

    def get_projects(self) -> list[SimpleNamespace]:
        if not self.on:
            raise Disabled("404 SEMANTIC_LAYER_DISABLED")
        return list(self.projects.values())

    def get_project(self, name: str) -> SimpleNamespace | None:
        return self.projects.get(name)

    def create_project(self, name: str, root: str, format: str) -> SimpleNamespace:
        self.created.append((name, root, format))
        self.projects[name] = SimpleNamespace(
            compile=self._compile,
            serving=lambda: SimpleNamespace(build_id=self.builds[-1].id),
        )
        return self.projects[name]

    def _compile(self, wait: bool = False) -> SimpleNamespace:
        """Builds are numbered from 7."""
        assert wait
        if self.refuse is not None:
            raise self.refuse
        self.builds.append(SimpleNamespace(id=7 + len(self.builds), status="VALID"))
        return self.builds[-1]


class Exports:
    def __init__(self) -> None:
        self.asked: list[str] = []

    def __call__(self, database_name: str) -> str:
        self.asked.append(database_name)
        return (FIXTURES / "ossie_retail.yaml").read_text()


@pytest.fixture
def store() -> Store:
    found = Store()
    source = FakeSource(found)
    source.storage_connector = object()
    found.sources["retail_pg"] = source
    return found


def _mount(store: Store, *sources: str) -> None:
    """Mount the fixture's tables ``sources``, each feature named after its column."""
    for source in sources:
        group, columns = COLUMNS[source]
        store.create_external_feature_group(
            name=group,
            version=1,
            description="",
            primary_key=[],
            event_time=None,
            data_source=SimpleNamespace(group="sales", table=source.split(".")[-1]),
            features=[feature(name=column, column_name=column) for column in columns],
            statistics_config=False,
        ).save()


@pytest.fixture
def layer() -> FakeLayer:
    return FakeLayer()


@pytest.fixture
def datasets() -> FakeDatasets:
    return FakeDatasets({DIRECTORY})


@pytest.fixture
def catalogs() -> list[dict[str, Any]]:
    return [
        {"name": "iceberg", "defaultCatalog": True, "status": "SYNCED"},
        {
            "name": "shop__retail_pg",
            "status": "SYNCED",
            "operation": "NONE",
            "scope": "PROJECT",
        },
    ]


@pytest.fixture
def target(
    store: Store,
    layer: FakeLayer,
    datasets: FakeDatasets,
    catalogs: list[dict[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
) -> Target:
    from auto_ontology.connectors import sources

    tables = []
    for source, (_, columns) in COLUMNS.items():
        _, schema, name = source.split(".")
        columns = tuple(Column(column) for column in columns)
        tables.append(CatalogTable(Table(schema, name, columns), False))
    monkeypatch.setattr(
        sources,
        "list_sources",
        lambda: [{"name": "retail_pg", "database_name": "retail"}],
    )
    monkeypatch.setattr(mounting, "catalog_tables", lambda database_name: tables)
    return Target(
        project="shop",
        feature_store=store,
        semantic_layer=layer,
        datasets=datasets,
        trino_catalogs=SimpleNamespace(get_catalogs=lambda: catalogs),
        feature=feature,
    )


def _finished(*unmounted: str) -> dict[str, Any]:
    """What finish makes of the recorded conversion, the tables ``unmounted`` left out."""
    ossie = yaml.safe_load((FIXTURES / "ossie_retail.yaml").read_text())
    prepare(ossie)
    manifest = json.loads((FIXTURES / "semantic_manifest_converted.json").read_text())
    bindings = _bindings()
    for source in unmounted:
        del bindings[source]
    finish(manifest, ossie, bindings)
    return manifest


def _publish(target: Target, exports: Exports | None = None) -> list[str]:
    return publish_database(
        "retail",
        target,
        system=SYSTEM,
        directory=DIRECTORY,
        export=exports or Exports(),
    )


def test_the_ontology_is_published_as_finish_makes_it(
    target: Target, store: Store, layer: FakeLayer, datasets: FakeDatasets
) -> None:
    _mount(store, *COLUMNS)

    report = _publish(target)

    assert datasets.uploads == [(MANIFEST_NAME, ROOT, _finished())]
    assert f"{DIRECTORY}/semantic" in datasets.directories
    assert layer.created == [(PROJECT, ROOT, "MANIFEST_JSON")]
    assert "order.total_revenue is an aggregate: metric total_revenue" in report
    [converted] = [line for line in report if line.startswith("UNSUPPORTED_")]
    assert converted.startswith(
        "UNSUPPORTED_METRIC_EXPRESSION: revenue_by_country was dropped during "
        "conversion because MetricFlow SIMPLE metrics require"
    )
    assert "metric units_sold left out: its table has no date or time column" in report
    assert report[-1] == f"published as semantic project {PROJECT}, build 7"
    # Nothing was mounted or changed to find the feature groups.
    assert [group.name for group in store.groups] == [
        group for group, _ in COLUMNS.values()
    ]


def test_a_table_that_is_not_mounted_is_left_out_and_said(
    target: Target, store: Store, datasets: FakeDatasets
) -> None:
    _mount(store, *(source for source in COLUMNS if source != "retail.sales.customer"))

    report = _publish(target)

    assert datasets.uploads == [
        (MANIFEST_NAME, ROOT, _finished("retail.sales.customer"))
    ]
    assert (
        "semantic model customer left out: its table retail.sales.customer is "
        "not mounted as a feature group"
    ) in report


def test_nothing_is_published_while_the_semantic_layer_is_switched_off(
    target: Target, store: Store, layer: FakeLayer, datasets: FakeDatasets
) -> None:
    _mount(store, *COLUMNS)
    layer.on = False
    exports = Exports()

    assert _publish(target, exports) == [
        f"{SKIPPED}the semantic layer is not switched on in this cluster"
    ]
    assert (exports.asked, datasets.uploads, layer.created) == ([], [], [])


def test_nothing_is_published_when_no_table_is_mounted(
    target: Target, datasets: FakeDatasets, layer: FakeLayer
) -> None:
    exports = Exports()

    assert _publish(target, exports) == [
        f"{SKIPPED}no table of retail is mounted as a feature group"
    ]
    assert (exports.asked, datasets.uploads, layer.created) == ([], [], [])


@pytest.mark.parametrize(
    "catalog",
    [
        None,
        {"name": "shop__retail_pg", "status": "PENDING", "operation": "CREATE"},
        {"name": "shop__retail_pg", "status": "FAILED", "operation": "NONE"},
        {"name": "shop__retail_pg", "status": "SYNCED", "operation": "REMOVE"},
        {"name": "_ann__retail_pg", "status": "SYNCED", "scope": "PRIVATE"},
    ],
)
def test_nothing_is_published_without_a_trino_catalog_that_trino_serves(
    target: Target,
    store: Store,
    datasets: FakeDatasets,
    catalogs: list[dict[str, Any]],
    catalog: dict[str, Any] | None,
) -> None:
    _mount(store, *COLUMNS)
    catalogs[1:] = [catalog] if catalog else []

    assert _publish(target) == [
        f"{SKIPPED}data source retail_pg has no Trino catalog shop__retail_pg "
        "that Trino serves, and the semantic layer reads a mounted table only "
        "through one"
    ]
    assert datasets.uploads == []


def test_a_catalog_being_edited_is_still_served(
    target: Target, store: Store, datasets: FakeDatasets, catalogs: list
) -> None:
    _mount(store, *COLUMNS)
    catalogs[1].update(status="PENDING", operation="UPDATE")

    assert _publish(target)[-1] == f"published as semantic project {PROJECT}, build 7"


def test_a_renamed_catalog_made_from_the_data_source_is_found(
    target: Target, store: Store, catalogs: list
) -> None:
    _mount(store, *COLUMNS)
    catalogs[1].update(name="sales", createdFromDataSource="retail_pg")

    assert _publish(target)[-1] == f"published as semantic project {PROJECT}, build 7"


def test_a_catalog_made_from_another_data_source_is_not_taken_for_it(
    target: Target, store: Store, datasets: FakeDatasets, catalogs: list
) -> None:
    _mount(store, *COLUMNS)
    # The default name, but the listing says it reads another data source.
    catalogs[1].update(createdFromDataSource="crm_pg")

    assert _publish(target)[0].startswith(f"{SKIPPED}data source retail_pg")
    assert datasets.uploads == []


def test_a_catalog_made_from_a_namesake_in_another_feature_store_is_not_taken(
    target: Target, store: Store, datasets: FakeDatasets, catalogs: list
) -> None:
    _mount(store, *COLUMNS)
    store.id = 67
    catalogs[1].update(createdFromDataSource="retail_pg", createdFromFeaturestoreId=12)

    assert _publish(target)[0].startswith(f"{SKIPPED}data source retail_pg")
    assert datasets.uploads == []

    catalogs[1].update(createdFromFeaturestoreId=67)

    assert _publish(target)[-1] == f"published as semantic project {PROJECT}, build 7"


def test_nothing_is_published_for_a_database_no_source_reads(
    target: Target, monkeypatch: pytest.MonkeyPatch
) -> None:
    from auto_ontology.connectors import sources

    monkeypatch.setattr(sources, "list_sources", lambda: [])

    assert _publish(target) == [f"{SKIPPED}no source reads database retail"]


def test_a_manifest_that_does_not_compile_is_reported_with_its_issues(
    target: Target, store: Store, layer: FakeLayer, datasets: FakeDatasets
) -> None:
    _mount(store, *COLUMNS)
    issues = [
        "ERROR RELATION semantic_model:order: no feature group in shop_featurestore "
        "matches orders version 1"
    ]
    layer.refuse = Refused(issues)

    report = _publish(target)

    assert report[-2:] == [
        f"semantic project {PROJECT} did not compile and serves its last valid "
        f"build, if it has one: Build 8 of semantic project '{PROJECT}' is "
        "INVALID with 1 errors and 0 warnings.",
        f"  {issues[0]}",
    ]
    # The refused manifest stays in the folder until the next publication.
    assert len(datasets.uploads) == 1


def test_any_other_error_of_the_client_is_raised(
    target: Target, store: Store, layer: FakeLayer
) -> None:
    _mount(store, *COLUMNS)
    layer.refuse = ConnectionError("reset by peer")

    with pytest.raises(ConnectionError):
        _publish(target)


def test_a_catalog_is_looked_for_by_the_name_hopsworks_proposes() -> None:
    assert catalog_name("Shop", "Retail PG") == "shop__retail_pg"
    assert catalog_name("shop", "1db") == "shop__ds_1db"
    assert catalog_name("shop", "x" * 80) == "shop__" + "x" * 63


def test_every_compiled_database_is_published_and_a_failure_stops_none(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    from auto_ontology.hopsworks import config

    published: list[str] = []

    def publish(database_name: str, target: Any, **settings: Any) -> list[str]:
        published.append(database_name)
        assert settings == {
            "system": SYSTEM,
            "directory": DIRECTORY,
            "suggester": suggester,
        }
        if database_name == "crm":
            raise RuntimeError("export failed")
        return ["published as semantic project x, build 1"]

    monkeypatch.setattr(semantic_publish, "login_target", lambda: "target")
    monkeypatch.setattr(semantic_publish, "system_directory", lambda: DIRECTORY)
    monkeypatch.setattr(config, "load", lambda: SimpleNamespace(name=SYSTEM))
    monkeypatch.setattr(semantic_publish, "publish_database", publish)
    caplog.set_level(logging.INFO, logger=semantic_publish.__name__)

    suggester = Suggester(generate=False)
    publish_compiled(["crm", "retail"], suggester=suggester)

    assert published == ["crm", "retail"]
    assert "Could not publish crm to the semantic layer" in caplog.text
    assert "Semantic layer, retail: published as semantic project x" in caplog.text


def test_nothing_is_published_without_a_login(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def login() -> Target:
        raise RuntimeError("401")

    monkeypatch.setattr(semantic_publish, "login_target", login)

    publish_compiled(["retail"])

    assert "Cannot publish to the semantic layer" in caplog.text


@pytest.mark.parametrize(
    ("path", "directory"),
    [
        ("Resources/ontology/sales/ontology.yaml", "Resources/ontology/sales"),
        ("/hopsfs/Resources/ontology/sales/ontology.yaml", "Resources/ontology/sales"),
    ],
)
def test_the_system_directory_is_where_the_job_reads_its_config(
    monkeypatch: pytest.MonkeyPatch, path: str, directory: str
) -> None:
    monkeypatch.setenv("ONTOLOGY_CONFIG", path)

    assert semantic_publish.system_directory() == directory


def test_a_config_in_the_working_directory_names_no_system_directory(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ONTOLOGY_CONFIG", "ontology.yaml")

    with pytest.raises(ValueError, match="names no directory"):
        semantic_publish.system_directory()


class FakeSuggester:
    """Stores ``stored`` and makes ``outcome`` of a run."""

    def __init__(self, stored: list[Suggestion], outcome: list[Suggestion]) -> None:
        self.stored = stored
        self.outcome = outcome
        self.ran: list[tuple[Any, str]] = []

    def published(self, database_name: str) -> list[Suggestion]:
        return list(self.stored)

    def run(self, project: Any, database_name: str) -> Outcome:
        self.ran.append((project, database_name))
        return Outcome(list(self.outcome), ["1 new suggested questions stored"])


REVENUE = Suggestion(
    name="revenue_by_month",
    question="Revenue by month?",
    metrics=("total_revenue",),
    group_by=("metric_time__month",),
    certified=True,
)
ORDERS = Suggestion(
    name="orders_by_country",
    question="Orders by country?",
    metrics=("order_count",),
    group_by=("customer__country",),
    why="Where the orders come from.",
)


def _with(suggester: FakeSuggester, target: Target) -> list[str]:
    return publish_database(
        "retail",
        target,
        system=SYSTEM,
        directory=DIRECTORY,
        export=Exports(),
        suggester=suggester,  # type: ignore[arg-type]
    )


def _saved(upload: tuple[str, str, dict[str, Any]]) -> list[dict[str, Any]]:
    return upload[2]["saved_queries"]


def test_the_questions_are_published_and_published_again_when_they_change(
    target: Target, store: Store, layer: FakeLayer, datasets: FakeDatasets
) -> None:
    _mount(store, *COLUMNS)
    suggester = FakeSuggester([REVENUE], [ORDERS, REVENUE])

    report = _with(suggester, target)

    first, second = datasets.uploads
    assert _saved(first) == [saved_query(REVENUE)]
    assert _saved(second) == [saved_query(ORDERS), saved_query(REVENUE)]
    assert {**second[2], "saved_queries": []} == _finished()
    assert _saved(second)[0]["label"] == "Orders by country? (suggested)"
    assert _saved(second)[0]["description"] == (
        "Generated by the ontology, not yet certified. Where the orders come from."
    )
    assert suggester.ran == [(layer.projects[PROJECT], "retail")]
    assert report[-3:] == [
        f"published as semantic project {PROJECT}, build 7",
        "1 new suggested questions stored",
        "published again with 2 saved queries, build 8",
    ]


def test_nothing_is_published_again_when_the_questions_did_not_change(
    target: Target, store: Store, datasets: FakeDatasets
) -> None:
    _mount(store, *COLUMNS)

    report = _with(FakeSuggester([REVENUE], [REVENUE]), target)

    assert [_saved(upload) for upload in datasets.uploads] == [[saved_query(REVENUE)]]
    assert report[-1] == "1 new suggested questions stored"


def test_a_question_whose_metric_is_gone_is_left_out_and_said(
    target: Target, store: Store, datasets: FakeDatasets
) -> None:
    _mount(store, *COLUMNS)
    gone = Suggestion(name="margin", question="Margin?", metrics=("margin",))

    report = _with(FakeSuggester([gone, REVENUE], [REVENUE]), target)

    assert _saved(datasets.uploads[0]) == [saved_query(REVENUE)]
    assert "saved query margin left out: the project has no metric margin" in report


def test_questions_that_break_the_build_are_published_without(
    target: Target, store: Store, layer: FakeLayer, datasets: FakeDatasets
) -> None:
    _mount(store, *COLUMNS)

    def compile_(wait: bool = False) -> SimpleNamespace:
        if _saved(datasets.uploads[-1]):
            raise Refused(["ERROR SAVED_QUERY revenue_by_month: unknown group-by"])
        layer.builds.append(SimpleNamespace(id=7, status="VALID"))
        return layer.builds[-1]

    layer._compile = compile_  # type: ignore[method-assign]

    report = _with(FakeSuggester([REVENUE], []), target)

    assert [_saved(upload) for upload in datasets.uploads] == [
        [saved_query(REVENUE)],
        [],
    ]
    assert f"publishing {PROJECT} again without its 1 saved queries" in report
    assert f"published as semantic project {PROJECT}, build 7" in report
