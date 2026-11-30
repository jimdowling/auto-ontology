# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The jobs as writers of a local lineage (plan D15): what each one publishes,
and when; what a failure discards; and what every job does at its end.

The steps a job runs are replaced by ones that write ``Marker`` nodes into the
job's candidate, and each accepted generation is opened afterwards to see
which markers it holds.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import relate

from auto_ontology.jobs import compile as compile_job
from auto_ontology.jobs import import_model, ingest, reset, runtime
from auto_ontology.jobs.runtime import JobStore
from auto_ontology.store import context, cypher, history, provenance
from auto_ontology.store.files import CHECKPOINT_PREFIX
from auto_ontology.store.provenance import Source


def mark(*names: str) -> None:
    for name in names:
        context.graph().write("CREATE (:Marker {name: $name})", {"name": name})


def _markers(checkpoint: Path) -> list[str]:
    db = relate.connect(str(checkpoint), read_only=True)
    try:
        return sorted(
            row["name"] for row in db.execute("MATCH (m:Marker) RETURN m.name AS name")
        )
    finally:
        db.close()


def generations(store: JobStore) -> list[list[str]]:
    """The markers of each accepted generation after the first, oldest first."""
    accepted = sorted(
        (
            row
            for row in history.rows(store.lineage.store)
            if row["state"] == history.ACCEPTED and row["generation"] > 1
        ),
        key=lambda row: row["generation"],
    )
    root = store.lineage.files.root  # type: ignore[attr-defined]
    return [_markers(root / f"{CHECKPOINT_PREFIX}{row['id']}") for row in accepted]


def head_generation(store: JobStore) -> int:
    return history.head(store.lineage.store).generation


def seed(*names: str) -> None:
    """A generation holding ``names``, published by an ingest of its own."""
    with runtime.pipeline("ingest") as run:
        mark(*names)
        run.publish("the seed")


# ingest


SOURCES = [
    {"name": "sales_mysql", "database_name": "sales"},
    {"name": "crm_pg", "database_name": "crm"},
    {"name": "gone", "database_name": "gone"},
]


@pytest.fixture
def started(monkeypatch: pytest.MonkeyPatch) -> list[object]:
    """The jobs another job starts, instead of starting them."""
    from auto_ontology.hopsworks import jobs

    seen: list[object] = []
    monkeypatch.setattr(
        jobs, "start_pipeline_job", lambda step, args=None: seen.append(step)
    )
    return seen


def test_ingest_publishes_each_source_and_discards_one_that_fails(
    local_store: JobStore, started: list[object], monkeypatch: pytest.MonkeyPatch
) -> None:
    from auto_ontology.connectors import registry, sources
    from auto_ontology.hopsworks import config
    from auto_ontology.infra import feature_flags
    from auto_ontology.ingestion_service import config as ingestion_config
    from auto_ontology.ingestion_service import ingest as ingest_service
    from auto_ontology.ingestion_service import rules

    seeded_as: list[object] = []

    def seed_sources(config: object) -> tuple[list[str], list[str]]:
        seeded_as.append(provenance.current())
        mark("ontology.yaml")
        return ["sales_mysql"], []

    def run_ingest(connector: SimpleNamespace) -> None:
        mark(connector.database_name)
        if connector.database_name == "crm":
            raise RuntimeError("connection reset")

    monkeypatch.setattr(
        config, "load", lambda: SimpleNamespace(sources=(), mount_tables=False)
    )
    monkeypatch.setattr(feature_flags, "seed_from_config", lambda config: None)
    monkeypatch.setattr(sources, "seed_sources", seed_sources)
    monkeypatch.setattr(sources, "list_sources", lambda: SOURCES)
    monkeypatch.setattr(
        registry,
        "get_connectors",
        lambda: [SimpleNamespace(database_name=name) for name in ("crm", "sales")],
    )
    monkeypatch.setattr(ingest_service, "run_ingest", run_ingest)
    monkeypatch.setattr(rules, "replay_rules", lambda stage: mark("rules"))
    monkeypatch.setattr(
        ingestion_config, "is_semantic_compilation_enabled", lambda: True
    )

    assert ingest.main([]) == 1

    assert generations(local_store) == [
        ["ontology.yaml"],
        ["ontology.yaml", "sales"],
        ["ontology.yaml", "rules", "sales"],
    ]
    assert seeded_as == [(Source.IMPORT, "ontology.yaml")]
    assert started == ["compile"]


def test_an_ingest_whose_last_publication_fails_starts_no_compile(
    local_store: JobStore, started: list[object], monkeypatch: pytest.MonkeyPatch
) -> None:
    from auto_ontology.connectors import sources
    from auto_ontology.hopsworks import config
    from auto_ontology.infra import feature_flags
    from auto_ontology.ingestion_service import config as ingestion_config
    from auto_ontology.ingestion_service import rules
    from auto_ontology.store.writer import Writer

    publish = Writer.publish

    def fails_after_the_rules(writer: Writer, operation_id: str | None = None) -> Any:
        if writer.execute("MATCH (m:Marker {name: 'rules'}) RETURN m"):
            raise OSError("the store root is unreachable")
        return publish(writer, operation_id)

    monkeypatch.setattr(
        config, "load", lambda: SimpleNamespace(sources=(), mount_tables=False)
    )
    monkeypatch.setattr(feature_flags, "seed_from_config", lambda config: None)
    monkeypatch.setattr(sources, "seed_sources", lambda config: ([], []))
    monkeypatch.setattr(ingest, "ingest_sources", lambda only, run: (1, 0))
    monkeypatch.setattr(rules, "replay_rules", lambda stage: mark("rules"))
    monkeypatch.setattr(
        ingestion_config, "is_semantic_compilation_enabled", lambda: True
    )
    monkeypatch.setattr(Writer, "publish", fails_after_the_rules)

    with pytest.raises(OSError, match="unreachable"):
        ingest.main([])
    assert generations(local_store) == []
    assert started == []


@pytest.fixture
def unseeded() -> Iterator[None]:
    """No run has recorded the store as seeded, before the test and after."""
    from auto_ontology.connectors.sources import SOURCES_SEEDED
    from auto_ontology.dal import schema as s
    from auto_ontology.dal.session import store

    def forget() -> None:
        store().query_write(
            s.configurations.delete().where(s.configurations.c.key == SOURCES_SEEDED)
        )

    forget()
    yield
    forget()


def test_sources_seeded_by_a_run_whose_publication_failed_are_seeded_again(
    local_store: JobStore,
    started: list[object],
    unseeded: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from auto_ontology.connectors import sources
    from auto_ontology.dal import settings
    from auto_ontology.hopsworks import config
    from auto_ontology.hopsworks.config import Source
    from auto_ontology.infra import feature_flags
    from auto_ontology.store.writer import Writer

    yaml = SimpleNamespace(
        sources=(Source(name="sales_mysql", schemas=(), table_regex=None),),
        mount_tables=False,
    )
    monkeypatch.setattr(config, "load", lambda: yaml)
    monkeypatch.setattr(feature_flags, "seed_from_config", lambda config: None)
    monkeypatch.setattr(
        sources.hopsworks, "connection_string", lambda source: source["data_source"]
    )
    monkeypatch.setattr(
        sources,
        "create_connector",
        lambda name: SimpleNamespace(database_name="sales", close=lambda: None),
    )
    monkeypatch.setattr(ingest, "ingest_sources", lambda only, run: (0, 0))
    publish = Writer.publish
    failing = [True]

    def fails_once(writer: Writer, operation_id: str | None = None) -> Any:
        if failing.pop() if failing else False:
            raise OSError("the store root is unreachable")
        return publish(writer, operation_id)

    monkeypatch.setattr(Writer, "publish", fails_once)

    with pytest.raises(OSError, match="unreachable"):
        ingest.main([])
    assert head_generation(local_store) == 1

    assert ingest.main([]) == 0

    db = relate.connect(str(_head_checkpoint(local_store)), read_only=True)
    try:
        found = db.execute(
            "MATCH (d:Database) WHERE d.connection IS NOT NULL RETURN d.name AS name"
        )
        assert [row["name"] for row in found] == ["sales"]
        seeded = db.execute("MATCH (o:Ontology) RETURN o.sources_seeded AS seeded")
        assert [row["seeded"] for row in seeded] == [True]
    finally:
        db.close()
    assert settings.get_configuration(sources.SOURCES_SEEDED) is None


def test_a_source_removed_after_its_seeding_was_accepted_is_not_seeded_again(
    local_store: JobStore,
    started: list[object],
    unseeded: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from auto_ontology.connectors import sources
    from auto_ontology.dal import reset as graph_reset
    from auto_ontology.hopsworks import config
    from auto_ontology.hopsworks.config import Source
    from auto_ontology.infra import feature_flags
    from auto_ontology.store.writer import Writer

    yaml = SimpleNamespace(
        sources=(Source(name="sales_mysql", schemas=(), table_regex=None),),
        mount_tables=False,
    )
    monkeypatch.setattr(config, "load", lambda: yaml)
    monkeypatch.setattr(feature_flags, "seed_from_config", lambda config: None)
    monkeypatch.setattr(
        sources.hopsworks, "connection_string", lambda source: source["data_source"]
    )
    monkeypatch.setattr(
        sources,
        "create_connector",
        lambda name: SimpleNamespace(database_name="sales", close=lambda: None),
    )
    monkeypatch.setattr(ingest, "ingest_sources", lambda only, run: (0, 0))
    monkeypatch.setattr(graph_reset, "delete_all_vectors", lambda name: None)
    publish = Writer.publish
    killed = [True]

    def killed_once_accepted(writer: Writer, operation_id: str | None = None) -> Any:
        head = publish(writer, operation_id)
        if killed.pop() if killed else False:
            raise OSError("the pod was killed")
        return head

    monkeypatch.setattr(Writer, "publish", killed_once_accepted)

    with pytest.raises(OSError, match="killed"):
        ingest.main([])
    assert _databases(local_store) == {"sales": (True, False)}
    _published(local_store, lambda: sources.remove_source("sales_mysql"))

    assert ingest.main([]) == 0

    assert _databases(local_store) == {}


# compile


@pytest.fixture
def compiling(monkeypatch: pytest.MonkeyPatch, local_store: JobStore) -> list[object]:
    """The compile job's steps, writing markers; returns what they record,
    with the markers of the head when the entity column answers are kept."""
    seen: list[object] = []
    answers = compile_job.ProposalReport(answered={"entity_columns_asked:t": "f"})

    def remember(report: compile_job.ProposalReport) -> None:
        seen.append(("answers kept", report.answered, generations(local_store)[-1]))

    def compiled(database_name: str, **_: object) -> int:
        mark(database_name)
        seen.append(("compile", database_name))
        if database_name == "crm":
            raise RuntimeError("the LLM timed out")
        return 3

    def reconcile() -> int:
        seen.append("reconcile")
        return 0

    monkeypatch.setattr(compile_job, "is_semantic_compilation_enabled", lambda: True)
    monkeypatch.setattr(
        compile_job.embed, "database_names", lambda: ["crm", "retail", "sales"]
    )
    monkeypatch.setattr(compile_job, "record_run_start", lambda: 7)
    monkeypatch.setattr(
        compile_job,
        "record_progress",
        lambda run_id, stage, *counts: seen.append(("progress", stage)),
    )
    monkeypatch.setattr(
        compile_job,
        "record_run_finish",
        lambda run_id, outcome: seen.append(("finish", run_id, outcome)),
    )
    monkeypatch.setattr(compile_job, "run_semantic_compilation", compiled)
    monkeypatch.setattr(compile_job.embed, "reconcile_all", reconcile)
    monkeypatch.setattr(compile_job, "run_pii_propagation", lambda stage: None)
    monkeypatch.setattr(compile_job, "replay_rules", lambda stage: mark("rules"))
    monkeypatch.setattr(compile_job, "propose_entity_columns", lambda names: answers)
    monkeypatch.setattr(compile_job, "remember_answered", remember)
    monkeypatch.setattr(reset, "remember_answered", remember)
    monkeypatch.setattr(
        compile_job, "publish_compiled", lambda names, suggester: mark("suggestions")
    )
    monkeypatch.setattr(compile_job, "resolve_entities", lambda: seen.append("resolve"))
    return seen


def test_compile_publishes_each_database_and_records_the_accepted_generation(
    local_store: JobStore, started: list[object], compiling: list[object]
) -> None:
    assert compile_job.main([]) == 1

    assert generations(local_store) == [
        ["retail"],
        ["retail", "sales"],
        ["retail", "rules", "sales"],
        ["retail", "rules", "sales", "suggestions"],
    ]
    head = head_generation(local_store)
    # Once the generation holding the proposals is accepted, not before.
    assert (
        "answers kept",
        {"entity_columns_asked:t": "f"},
        ["retail", "rules", "sales"],
    ) in compiling
    assert compiling[-3:] == [
        ("progress", f"published as generation {head}"),
        ("finish", 7, "failed"),
        "resolve",
    ]
    assert started == []


def test_entity_column_answers_are_not_kept_when_their_publication_fails(
    local_store: JobStore,
    started: list[object],
    compiling: list[object],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    publish = runtime._Publishing.publish

    def fails_at_the_proposals(self: runtime._Publishing, what: str) -> None:
        if what == "the vectors, tagging and entity columns":
            raise RuntimeError("the upload failed")
        publish(self, what)

    monkeypatch.setattr(runtime._Publishing, "publish", fails_at_the_proposals)

    with pytest.raises(RuntimeError, match="the upload failed"):
        compile_job.main([])

    assert not [
        step
        for step in compiling
        if isinstance(step, tuple) and step[0] == "answers kept"
    ]


# reset


@pytest.fixture
def semantic_reset(
    local_store: JobStore, compiling: list[object], monkeypatch: pytest.MonkeyPatch
) -> list[object]:
    """A store whose semantic layer is an old ``Customer``; the reset deletes
    it, and compiling ``retail`` makes a new one, which ``sales`` then links
    to. Returns what the steps record."""
    from auto_ontology.dal import reset as graph_reset

    with runtime.pipeline("ingest") as run:
        mark("catalog")
        context.graph().write("CREATE (:Marker {name: 'Customer', id: 'old'})")
        run.publish("the old layer")

    def delete_vectors(database_name: str | None) -> int:
        compiling.append("vectors deleted")
        return 2

    def delete_graph(database_name: str | None) -> int:
        context.graph().write("MATCH (m:Marker {name: 'Customer'}) DETACH DELETE m")
        return 1

    def compiled(database_name: str, **_: object) -> int:
        compiling.append(("compile", database_name))
        if database_name == "retail":
            context.graph().write("CREATE (:Marker {name: 'Customer', id: 'new'})")
        else:
            cypher.write(
                "MATCH (c:Marker {name: 'Customer'}) "
                "CREATE (:Marker {name: $name})-[:REFERS]->(c)",
                name=database_name,
            )
        return 3

    def reconcile() -> int:
        compiling.append(("reconcile", _customers()))
        return 0

    monkeypatch.setattr(graph_reset, "delete_semantic_vectors", delete_vectors)
    monkeypatch.setattr(graph_reset, "delete_semantic_graph", delete_graph)
    monkeypatch.setattr(
        compile_job.embed, "database_names", lambda: ["retail", "sales"]
    )
    monkeypatch.setattr(compile_job, "run_semantic_compilation", compiled)
    monkeypatch.setattr(compile_job.embed, "reconcile_all", reconcile)
    compiling.clear()
    return compiling


def _customers() -> list[str]:
    return [
        row["id"]
        for row in context.graph().read(
            "MATCH (m:Marker {name: 'Customer'}) RETURN m.id AS id"
        )
    ]


def test_a_semantic_reset_publishes_once_after_the_compile(
    local_store: JobStore, started: list[object], semantic_reset: list[object]
) -> None:
    before = len(generations(local_store))

    assert reset.main(["--semantic"]) == 0

    published = generations(local_store)[before:]
    assert published == [["Customer", "catalog", "rules", "sales"]]
    assert semantic_reset.index("vectors deleted") < semantic_reset.index(
        ("compile", "retail")
    )
    # sales linked to the Customer that retail recreated, before the one
    # publication.
    assert ("reconcile", ["new"]) in semantic_reset
    assert semantic_reset[-3] == (
        "answers kept",
        {"entity_columns_asked:t": "f"},
        ["Customer", "catalog", "rules", "sales"],
    )
    assert semantic_reset[-1] == ("finish", 7, "succeeded")
    db = relate.connect(str(_head_checkpoint(local_store)), read_only=True)
    try:
        linked = db.execute(
            "MATCH (:Marker {name: 'sales'})-[:REFERS]->(c:Marker) RETURN c.id AS id"
        )
        assert [row["id"] for row in linked] == ["new"]
    finally:
        db.close()
    assert started == []


def test_a_semantic_reset_whose_compile_fails_publishes_nothing(
    local_store: JobStore,
    started: list[object],
    semantic_reset: list[object],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fails(database_name: str, **_: object) -> int:
        mark("half a layer")
        semantic_reset.append(("compile", database_name))
        raise RuntimeError("table orders failed")

    monkeypatch.setattr(compile_job, "run_semantic_compilation", fails)
    before = generations(local_store)

    assert reset.main(["--semantic"]) == 1

    assert generations(local_store) == before
    assert before[-1] == ["Customer", "catalog"]
    # The pass stops at the first database, and the vectors of the layer that
    # stays are reconciled on its generation again.
    assert semantic_reset == [
        "vectors deleted",
        ("progress", "compiling retail (database 1 of 2)"),
        ("compile", "retail"),
        ("reconcile", ["old"]),
        ("finish", 7, "failed"),
    ]


#: data source name -> the database its connector reports.
DATABASES = {"sales_mysql": "sales", "crm_pg": "crm"}


@pytest.fixture
def attached(
    local_store: JobStore, monkeypatch: pytest.MonkeyPatch
) -> list[tuple[str, str, int]]:
    """Sources ``sales_mysql`` and ``crm_pg`` in an accepted generation, with
    the vectors deletes recorded, not done: returns ``(database, what,
    head generation)`` of each."""
    from auto_ontology.connectors import sources
    from auto_ontology.dal import reset as graph_reset

    monkeypatch.setattr(
        sources.hopsworks, "connection_string", lambda source: source["data_source"]
    )
    monkeypatch.setattr(
        sources,
        "create_connector",
        lambda name: SimpleNamespace(database_name=DATABASES[name], close=lambda: None),
    )
    seen: list[tuple[str, str, int]] = []
    monkeypatch.setattr(
        graph_reset,
        "delete_all_vectors",
        lambda name: seen.append((name, "vectors", head_generation(local_store))),
    )
    with runtime.pipeline("ingest") as run:
        for name in DATABASES:
            sources.add_source(name)
        run.publish("the sources")
    return seen


def _published(store: JobStore, *changes: Callable[[], object]) -> None:
    """Each change published as a generation of its own, as the app's writes
    are."""
    with runtime.pipeline("ingest") as run:
        for change in changes:
            change()
            run.publish("a change")


def _databases(store: JobStore) -> dict[str, tuple[bool, bool]]:
    """The head's databases: whether a source reads each, and whether it is
    pending removal."""
    db = relate.connect(str(_head_checkpoint(store)), read_only=True)
    try:
        found = db.execute(
            "MATCH (d:Database) RETURN d.name AS name, "
            "d.connection IS NOT NULL AS attached, d.removal IS NOT NULL AS pending"
        )
        return {row["name"]: (row["attached"], row["pending"]) for row in found}
    finally:
        db.close()


def test_removing_a_source_publishes_its_removal_before_its_vectors_go(
    local_store: JobStore,
    started: list[object],
    attached: list[tuple[str, str, int]],
) -> None:
    from auto_ontology.connectors import sources

    _published(local_store, lambda: sources.remove_source("sales_mysql"))
    assert _databases(local_store) == {"sales": (False, True), "crm": (True, False)}
    removed = head_generation(local_store)

    assert reset.main(["--all", "--database", "sales"]) == 0

    assert _databases(local_store) == {"crm": (True, False)}
    assert attached == [("sales", "vectors", removed + 1)]
    assert started == []


def test_a_reset_delayed_past_the_sources_return_deletes_nothing(
    local_store: JobStore,
    started: list[object],
    attached: list[tuple[str, str, int]],
) -> None:
    from auto_ontology.connectors import sources

    _published(
        local_store,
        lambda: sources.remove_source("sales_mysql"),
        lambda: sources.add_source("sales_mysql"),
    )
    before = head_generation(local_store)

    assert reset.main(["--all", "--database", "sales"]) == 0

    assert _databases(local_store) == {"sales": (True, False), "crm": (True, False)}
    assert head_generation(local_store) == before
    assert attached == []


def test_removals_no_reset_did_are_done_by_the_next_reset_or_ingest(
    local_store: JobStore,
    started: list[object],
    attached: list[tuple[str, str, int]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from auto_ontology.connectors import sources
    from auto_ontology.hopsworks import config
    from auto_ontology.infra import feature_flags

    # Accepted, and the job starts that would have followed were lost with
    # the app.
    _published(local_store, lambda: sources.remove_source("sales_mysql"))

    # A reset started for another database removes it too.
    _published(local_store, lambda: sources.add_source("sales_mysql"))
    _published(
        local_store,
        lambda: sources.remove_source("sales_mysql"),
        lambda: sources.remove_source("crm_pg"),
    )
    assert reset.main(["--all", "--database", "crm"]) == 0
    assert _databases(local_store) == {}
    assert [name for name, _, _ in attached] == ["crm", "sales"]

    # The next ingest does what no reset did.
    _published(local_store, lambda: sources.add_source("crm_pg"))
    _published(local_store, lambda: sources.remove_source("crm_pg"))
    monkeypatch.setattr(
        config, "load", lambda: SimpleNamespace(sources=(), mount_tables=False)
    )
    monkeypatch.setattr(feature_flags, "seed_from_config", lambda config: None)
    monkeypatch.setattr(sources, "seed_sources", lambda config: ([], []))
    monkeypatch.setattr(ingest, "ingest_sources", lambda only, run: (0, 0))

    assert ingest.main([]) == 0

    assert _databases(local_store) == {}
    assert [name for name, _, _ in attached] == ["crm", "sales", "crm"]


# import


def test_an_import_publishes_once_and_embeds_after_it(
    local_store: JobStore, started: list[object], monkeypatch: pytest.MonkeyPatch
) -> None:
    from auto_ontology.server.model_interchange import embed

    seen: list[object] = []

    def apply(yaml_text: str, *, replace: bool) -> tuple[dict[str, Any], object]:
        seen.append(provenance.current())
        mark("term-a", "term-b")
        return {"created": 2}, "buffer"

    def flush(buffer: object) -> dict[str, Any]:
        seen.append(("embedded", buffer, head_generation(local_store)))
        return {"semantic_rows": 2}

    monkeypatch.setattr(import_model, "_read", lambda path: "yaml")
    monkeypatch.setattr(import_model, "apply_model", apply)
    monkeypatch.setattr(embed, "flush_import_embeddings", flush)

    assert import_model.main(["--file", "Resources/model.yaml"]) == 0

    assert generations(local_store) == [["term-a", "term-b"]]
    assert seen == [
        (Source.IMPORT, "Resources/model.yaml"),
        ("embedded", "buffer", head_generation(local_store)),
    ]
    assert started == []


def test_an_import_that_fails_publishes_nothing(
    local_store: JobStore, started: list[object], monkeypatch: pytest.MonkeyPatch
) -> None:
    def apply(yaml_text: str, *, replace: bool) -> tuple[dict[str, Any], object]:
        mark("term-a")
        raise ValueError("SQL attribute 'revenue' no longer parses")

    monkeypatch.setattr(import_model, "_read", lambda path: "yaml")
    monkeypatch.setattr(import_model, "apply_model", apply)

    with pytest.raises(ValueError, match="no longer parses"):
        import_model.main(["--file", "Resources/model.yaml"])
    assert generations(local_store) == []


# the writer


def _head_checkpoint(store: JobStore) -> Path:
    head = history.head(store.lineage.store)
    return store.lineage.files.root / f"{CHECKPOINT_PREFIX}{head.id}"  # type: ignore[attr-defined]


def _schema_steps() -> list[str]:
    from auto_ontology.store import graph_schema

    found = context.graph().read(
        "MATCH (o:Ontology {id: $id}) RETURN o.schema_steps AS steps",
        {"id": graph_schema.ONTOLOGY_ID},
    )
    return list(found[0]["steps"]) if found else []


def test_the_candidate_gets_the_schema_steps_at_check_out_and_after_a_discard(
    local_store: JobStore,
) -> None:
    from auto_ontology.store import graph_schema
    from auto_ontology.store.writer import first_start

    first_start(
        local_store.lineage,
        local_store.base / "first",
        lambda db: None,
        lease_name=local_store.lease_name,
        poll_seconds=0.05,
    )
    every_step = [step.id for step in graph_schema.STEPS]

    with runtime.pipeline("ingest") as run:
        assert _schema_steps() == every_step
        mark("half a source")
        run.discard("a failed source")
        assert _schema_steps() == every_step
        assert not context.graph().read("MATCH (m:Marker) RETURN m")


def test_a_job_refuses_a_system_built_with_the_earlier_layout(
    local_store: JobStore,
) -> None:
    from auto_ontology.store.errors import LegacyStoreError

    local_store.legacy_store.mkdir()
    with pytest.raises(LegacyStoreError):
        with runtime.pipeline("ingest"):
            pass


def test_a_job_started_before_the_app_refuses_an_ontology_in_rondb(
    local_store: JobStore,
) -> None:
    from auto_ontology.store.errors import LegacyStoreError
    from auto_ontology.store.testing import earlier_rondb_ontology

    with earlier_rondb_ontology():
        with pytest.raises(LegacyStoreError, match="catalog_database"):
            with runtime.pipeline("ingest"):
                pass
    # Nothing was published that the app would take for a started system.
    assert head_generation(local_store) == 0


def test_a_job_ends_by_collecting_the_store_and_copying_it_for_the_project(
    local_store: JobStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dataclasses import replace
    from datetime import timedelta

    from auto_ontology.store import project_copy
    from auto_ontology.store.garbage import Retention

    only_the_head = replace(
        local_store,
        retention=Retention(generations=1, younger_than=timedelta(0), daily=0),
    )
    monkeypatch.setattr(runtime, "job_store", lambda: only_the_head)
    seed("first")
    seed("second")

    head = history.head(local_store.lineage.store)
    root = local_store.lineage.files.root  # type: ignore[attr-defined]
    assert [path.name for path in root.iterdir()] == [f"{CHECKPOINT_PREFIX}{head.id}"]
    copy = project_copy.latest(local_store.project_copies)
    assert copy is not None
    assert copy.name == f"{CHECKPOINT_PREFIX}{_copy_name(head)}"


def _copy_name(head: history.Head) -> str:
    from auto_ontology.store import project_copy
    from auto_ontology.store.allowlist import ALLOWLIST

    return project_copy.copy_name(head, ALLOWLIST.version)


def test_a_job_replaces_the_copy_an_earlier_system_of_the_slug_left(
    local_store: JobStore,
) -> None:
    from auto_ontology.store import project_copy

    # The rebuilt system starts at generation 1, below what the earlier one
    # had reached.
    foreign = local_store.project_copies / f"checkpoint-000000000042-v2-{'f' * 32}"
    foreign.mkdir(parents=True)

    seed("first")

    head = history.head(local_store.lineage.store)
    copy = project_copy.latest(local_store.project_copies)
    assert copy is not None
    assert copy.name == f"{CHECKPOINT_PREFIX}{_copy_name(head)}"
    assert not foreign.exists()

    # Left after the copy of this system's head was built: the next job,
    # which finds that copy, removes it.
    foreign.mkdir()
    with runtime.pipeline("ingest"):
        pass

    assert [path.name for path in local_store.project_copies.iterdir()] == [copy.name]


def test_the_threads_of_a_compile_write_through_carry(
    local_store: JobStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    from auto_ontology.semantic import pipeline

    tables = [{"id": f"t{index}", "name": f"table_{index}"} for index in range(8)]
    threads: set[str] = set()
    lock = threading.Lock()

    def process(
        table: dict[str, Any], ctx: object, *, commit_slot: Any, **_: object
    ) -> SimpleNamespace:
        with lock:
            threads.add(threading.current_thread().name)
        # Reads while other workers write, then the table's one mutation.
        cypher.read("MATCH (m:Marker) RETURN count(m) AS n")
        with commit_slot, context.graph_transaction():
            cypher.write(
                "CREATE (t:Marker {name: $name}) SET t += $prov", name=table["name"]
            )
            cypher.write(
                "MATCH (t:Marker {name: $name}) "
                "CREATE (t)-[:CONTAINS]->(c:Marker {name: $column}) SET c += $prov",
                name=table["name"],
                column=f"{table['name']}.id",
            )
        return SimpleNamespace(
            term_names=[table["name"]],
            attr_names=[],
            sql_attr_names=[],
            sql_attr_failed_terms=[],
        )

    _patch_pipeline(monkeypatch, pipeline, tables, process)

    with runtime.pipeline("compile") as run:
        operation = context.origin().gen
        assert pipeline.compile_semantic_layer("sales", domain_summary=object()) == 8
        run.publish("the tables")

    assert len(threads) > 1
    db = relate.connect(str(_head_checkpoint(local_store)), read_only=True)
    try:
        rows = db.execute(
            "MATCH (t:Marker)-[:CONTAINS]->(c:Marker) "
            "RETURN t.name AS name, t.src AS src, t.gen AS gen, c.gen AS column_gen"
        )
        found = sorted(
            (row["name"], row["src"], row["gen"], row["column_gen"]) for row in rows
        )
    finally:
        db.close()
    assert found == [(table["name"], "model", operation, operation) for table in tables]


def _patch_pipeline(
    monkeypatch: pytest.MonkeyPatch,
    pipeline: Any,
    tables: list[dict[str, Any]],
    process: Callable[..., Any],
) -> None:
    monkeypatch.setattr(pipeline, "reset_sampling_breaker", lambda database: None)
    monkeypatch.setattr(pipeline, "fetch_all_tables_without_term", lambda db: tables)
    monkeypatch.setattr(
        pipeline, "fetch_table_context", lambda table_id: {"columns": [table_id]}
    )
    monkeypatch.setattr(pipeline, "is_distinct_value_probing_enabled", lambda: False)
    monkeypatch.setattr(pipeline, "is_semantic_fk_db_query_prevented", lambda: True)
    monkeypatch.setattr(
        pipeline, "is_table_sql_attribute_extraction_enabled", lambda: False
    )
    monkeypatch.setattr(pipeline, "is_cancelled", lambda: False)
    monkeypatch.setattr(pipeline, "process_table", process)
