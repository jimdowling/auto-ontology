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
from collections.abc import Callable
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
    monkeypatch.setattr(jobs, "start_graph_job", lambda: seen.append("graph"))
    monkeypatch.setattr(
        jobs, "start_pipeline_job", lambda step, args=None: seen.append(step)
    )
    monkeypatch.setattr(compile_job, "start_graph_job", lambda: seen.append("graph"))
    monkeypatch.setattr(reset, "start_graph_job", lambda: seen.append("graph"))
    monkeypatch.setattr(import_model, "start_graph_job", lambda: seen.append("graph"))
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


# compile


@pytest.fixture
def compiling(monkeypatch: pytest.MonkeyPatch) -> list[object]:
    """The compile job's steps, writing markers; returns what they record."""
    seen: list[object] = []

    def compiled(database_name: str) -> int:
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
    monkeypatch.setattr(compile_job, "propose_entity_columns", lambda names: None)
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
    assert compiling[-3:] == [
        ("progress", f"published as generation {head}"),
        ("finish", 7, "failed"),
        "resolve",
    ]
    assert started == []


# reset


@pytest.fixture
def semantic_reset(
    local_store: JobStore, compiling: list[object], monkeypatch: pytest.MonkeyPatch
) -> list[object]:
    """A store whose semantic layer is an old ``Customer``; the reset deletes
    it, and compiling ``retail`` makes a new one, which ``sales`` then links
    to. Returns what the steps record."""
    from auto_ontology.dal_graph import reset as graph_reset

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

    def compiled(database_name: str) -> int:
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
    def fails(database_name: str) -> int:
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
        ("progress", "compiling retail"),
        ("compile", "retail"),
        ("reconcile", ["old"]),
        ("finish", 7, "failed"),
    ]


def test_removing_a_database_publishes_before_its_vectors_go(
    local_store: JobStore, started: list[object], monkeypatch: pytest.MonkeyPatch
) -> None:
    from auto_ontology.dal_graph import reset as graph_reset

    seed("sales", "crm")
    seen: list[object] = []

    def delete_graph(database_name: str) -> None:
        context.graph().write(
            "MATCH (m:Marker {name: $name}) DELETE m", {"name": database_name}
        )

    def delete_vectors(database_name: str) -> object:
        seen.append(("vectors", database_name, head_generation(local_store)))
        return "removed"

    monkeypatch.setattr(graph_reset, "delete_all_graph", delete_graph)
    monkeypatch.setattr(graph_reset, "delete_all_vectors", delete_vectors)
    seeded = head_generation(local_store)

    assert reset.main(["--all", "--database", "sales"]) == 0

    assert generations(local_store)[-2:] == [["crm", "sales"], ["crm"]]
    assert seen == [("vectors", "sales", seeded + 1)]
    assert started == []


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
    assert copy.name == f"{CHECKPOINT_PREFIX}{project_copy.copy_name(head)}"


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
