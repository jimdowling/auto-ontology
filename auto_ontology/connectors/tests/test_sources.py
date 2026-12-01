# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Adding, removing and seeding sources, on the test store."""

from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

import pytest

pytestmark = pytest.mark.skipif(
    not os.environ.get("MYSQL_USER"), reason="MYSQL_* not set"
)

#: data source name -> the database its connector reports.
DATABASES = {"sales_mysql": "sales", "sales_copy": "sales", "crm_pg": "crm"}


@pytest.fixture(autouse=True)
def _connectors(monkeypatch: pytest.MonkeyPatch) -> None:
    from auto_ontology.connectors import sources
    from auto_ontology.dal import schema as s
    from auto_ontology.dal.session import store

    store().query_write(
        s.configurations.delete().where(
            s.configurations.c.key == sources.SOURCES_SEEDED
        )
    )
    monkeypatch.setattr(
        sources.hopsworks, "connection_string", lambda source: source["data_source"]
    )
    monkeypatch.setattr(
        sources,
        "create_connector",
        lambda name: SimpleNamespace(database_name=DATABASES[name], close=lambda: None),
    )


def test_a_source_is_filed_under_its_connectors_database() -> None:
    from auto_ontology.connectors import sources

    added = sources.add_source("sales_mysql", ["public"], "^fact_")
    assert added == {
        "name": "sales_mysql",
        "schemas": ["public"],
        "table_regex": "^fact_",
        "database_name": "sales",
    }
    assert sources.list_sources() == [added]


def test_adding_a_source_again_changes_its_filters() -> None:
    from auto_ontology.connectors import sources

    sources.add_source("sales_mysql")
    sources.add_source("sales_mysql", table_regex="^dim_")
    assert [source["table_regex"] for source in sources.list_sources()] == ["^dim_"]


def test_two_sources_may_not_read_one_database() -> None:
    from auto_ontology.connectors import sources

    sources.add_source("sales_mysql")
    with pytest.raises(ValueError, match="already reads"):
        sources.add_source("sales_copy")


def test_removing_a_source_names_the_database_to_reset() -> None:
    from auto_ontology.connectors import sources

    sources.add_source("crm_pg")
    assert sources.remove_source("crm_pg") == "crm"
    assert sources.list_sources() == []
    assert sources.remove_source("crm_pg") is None


def test_ontology_yaml_seeds_only_an_empty_store() -> None:
    from auto_ontology.connectors import sources
    from auto_ontology.hopsworks.config import Source

    config = SimpleNamespace(
        sources=(
            Source(name="sales_mysql", schemas=(), table_regex=None),
            Source(name="missing", schemas=(), table_regex=None),
        )
    )
    assert sources.seed_sources(config) == (["sales_mysql"], ["missing"])
    sources.remove_source("sales_mysql")
    sources.add_source("crm_pg")
    assert sources.seed_sources(config) == ([], [])
    assert [source["name"] for source in sources.list_sources()] == ["crm_pg"]


def test_a_source_removed_in_the_app_is_not_seeded_again() -> None:
    from auto_ontology.connectors import sources
    from auto_ontology.hopsworks.config import Source

    config = SimpleNamespace(
        sources=(Source(name="sales_mysql", schemas=(), table_regex=None),)
    )
    assert sources.seed_sources(config) == (["sales_mysql"], [])
    sources.remove_source("sales_mysql")

    assert sources.seed_sources(config) == ([], [])
    assert sources.list_sources() == []


def _seeded_in_the_graph() -> object:
    from auto_ontology.store import cypher

    found = cypher.read("MATCH (o:Ontology) RETURN o.sources_seeded AS seeded")
    return found[0]["seeded"]


def test_the_seeding_is_recorded_in_the_graph_with_the_sources() -> None:
    from auto_ontology.connectors import sources
    from auto_ontology.hopsworks.config import Source

    config = SimpleNamespace(
        sources=(Source(name="sales_mysql", schemas=(), table_regex=None),)
    )
    assert _seeded_in_the_graph() is None

    assert sources.seed_sources(config) == (["sales_mysql"], [])

    assert _seeded_in_the_graph() is True
    assert sources.settings.get_configuration(sources.SOURCES_SEEDED) is None


def test_a_source_added_in_the_app_is_recorded_as_seeding_the_store() -> None:
    from auto_ontology.connectors import sources
    from auto_ontology.hopsworks.config import Source

    sources.add_source("crm_pg")
    sources.remove_source("crm_pg")
    config = SimpleNamespace(
        sources=(Source(name="sales_mysql", schemas=(), table_regex=None),)
    )

    assert sources.seed_sources(config) == ([], [])


def test_a_store_seeded_before_the_graph_recorded_it_is_not_seeded_again() -> None:
    from auto_ontology.connectors import sources
    from auto_ontology.hopsworks.config import Source

    sources.settings.set_configuration(sources.SOURCES_SEEDED, "true")
    config = SimpleNamespace(
        sources=(Source(name="sales_mysql", schemas=(), table_regex=None),)
    )

    assert sources.seed_sources(config) == ([], [])
    assert sources.list_sources() == []


@pytest.mark.parametrize(
    ("database", "seeded"),
    [({"connection": "{}"}, True), ({}, None)],
    ids=["a source", "no source"],
)
def test_the_schema_step_records_a_store_with_a_source_as_seeded(
    tmp_path: Path, database: dict[str, str], seeded: bool | None
) -> None:
    import relate

    from auto_ontology.store import graph_schema

    db = relate.connect(str(tmp_path / "store"))
    try:
        graph_schema.initialise(db)
        db.execute(
            "CREATE (d:Database {id: 'd', name: 'sales'}) SET d += $values",
            {"values": database},
        )
        # A store checked out before the step existed.
        db.execute(
            "MATCH (o:Ontology) SET o.schema_steps = $steps",
            {"steps": [s.id for s in graph_schema.STEPS if s.id != "sources-1"]},
        )
        graph_schema.initialise(db)
        found = list(db.execute("MATCH (o:Ontology) RETURN o.sources_seeded AS seeded"))
    finally:
        db.close()

    assert [row["seeded"] for row in found] == [seeded]
