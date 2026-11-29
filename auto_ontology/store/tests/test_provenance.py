# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Every write says where its facts came from and when (plan D29).

The binding gives the defaults, a ``source`` block overrides them, and the
store's write helpers apply them: all five on what a write creates, all but
``gen`` on what it changes, nothing on what it leaves as it was.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from auto_ontology.dal.types import new_id
from auto_ontology.store import context, cypher, history, provenance
from auto_ontology.store.context import GraphNotBoundError, GraphReadOnlyError, graph
from auto_ontology.store.graph_schema import NodeModel, Property
from auto_ontology.store.lineage import Lineage
from auto_ontology.store.provenance import Source
from auto_ontology.store.serving import GraphService
from auto_ontology.store.tests import support
from auto_ontology.store.writer import writer

SHELF = NodeModel(
    "Shelf",
    (Property("id", default=new_id), Property("name"), Property("note")),
    key=("name",),
)
BOOK = NodeModel(
    "Book",
    (
        Property("id", default=new_id),
        Property("shelf_id"),
        Property("name"),
        Property("note"),
    ),
    key=("shelf_id", "name"),
    parent=("Shelf", "shelf_id"),
)


def _node(label: str, node_id: str) -> dict[str, Any]:
    return graph().read(
        f"MATCH (n:{label} {{id: $id}}) RETURN properties(n) AS p", {"id": node_id}
    )[0]["p"]


def _stamp(props: dict[str, Any]) -> dict[str, Any]:
    return {name: props.get(name) for name in provenance.PROPERTIES}


def _contains(book_id: str) -> list[dict[str, Any]]:
    return [
        {"shelf": row["shelf"], **_stamp(row["p"])}
        for row in graph().read(
            "MATCH (s:Shelf)-[r:CONTAINS]->(:Book {id: $id})\n"
            "RETURN s.id AS shelf, properties(r) AS p",
            {"id": book_id},
        )
    ]


def test_a_model_that_declares_a_provenance_property_is_refused() -> None:
    for name in provenance.PROPERTIES:
        with pytest.raises(ValueError, match=f"declares {name}"):
            NodeModel("Bad", (Property("id"), Property(name)), key=("id",))
        with pytest.raises(ValueError, match=f"declares {name}"):
            NodeModel("Bad", (Property("id"),), key=("id",), extra=(Property(name),))
        with pytest.raises(ValueError, match=f"declares {name}"):
            NodeModel(
                "Bad", (Property("id"),), key=("id",), derived={name: ("id", str)}
            )


def test_a_stamp_needs_a_binding_that_writes_and_a_known_source() -> None:
    with pytest.raises(GraphNotBoundError):
        cypher.stamp()
    with pytest.raises(ValueError):
        with provenance.source("guesswork"):
            pytest.fail("an unknown source")


@pytest.mark.database
def test_a_job_stamps_its_kinds_source_its_run_and_its_operation(
    started: Lineage, tmp_path: Path
) -> None:
    with (
        writer(
            started, tmp_path / "job", holder="ingest#7@pod", **support.QUICK
        ) as job,
        context.job(job, "ingest"),
    ):
        before = datetime.now(UTC)
        fiction = cypher.merge_node(SHELF, {"name": "fiction"})
        stamp = _stamp(_node("Shelf", fiction))
        first = job.operation_id
        assert stamp == {
            "src": "source_catalog",
            "src_ref": None,
            "at": stamp["at"],
            "by": "ingest#7@pod",
            "gen": first,
        }
        assert before <= stamp["at"] <= datetime.now(UTC)

        # The operation is what the history records, and a publish starts the
        # next one: each operation maps to one checkpoint.
        head = job.publish()
        assert history.row(head.id)["operation_id"] == first
        assert job.operation_id != first
        poetry = cypher.merge_node(SHELF, {"name": "poetry"})
        assert _node("Shelf", poetry)["gen"] == job.operation_id
        assert _node("Shelf", fiction)["gen"] == first
        second = job.publish()
        assert history.row(second.id)["operation_id"] == _node("Shelf", poetry)["gen"]

        with pytest.raises(ValueError, match="no job kind 'nightly'"):
            with context.job(job, "nightly"):
                pytest.fail("a job kind without a source")

    for kind, src in provenance.JOB_SOURCES.items():
        with (
            writer(started, tmp_path / kind, **support.QUICK) as job,
            context.job(job, kind),
        ):
            assert cypher.stamp()["src"] == src


@pytest.mark.database
def test_a_writing_request_stamps_a_person_its_user_and_its_operation(
    service: GraphService,
) -> None:
    with context.writing(service, "request-1", by="alice") as tx:
        shelf = cypher.merge_node(SHELF, {"name": "fiction"})
        stamp = _stamp(_node("Shelf", shelf))
    assert (stamp["src"], stamp["by"], stamp["gen"]) == ("person", "alice", "request-1")
    assert history.row(tx.head.id)["operation_id"] == "request-1"

    # Without a user it is the operation's; without an operation id the
    # write is given one, which the history records as it records a named one.
    with context.writing(service) as unnamed:
        poetry = cypher.merge_node(SHELF, {"name": "poetry"})
        stamp = _stamp(_node("Shelf", poetry))
    assert unnamed.operation_id
    assert stamp["by"] == stamp["gen"] == unnamed.operation_id
    assert history.row(unnamed.head.id)["operation_id"] == unnamed.operation_id

    with context.reading(service):
        with pytest.raises(GraphReadOnlyError):
            cypher.stamp()


@pytest.mark.database
def test_a_source_block_overrides_the_binding_innermost_first_and_in_carried_work(
    started: Lineage, tmp_path: Path
) -> None:
    with (
        writer(started, tmp_path / "job", **support.QUICK) as job,
        context.job(job, "compile"),
        ThreadPoolExecutor(1) as pool,
    ):
        assert (cypher.stamp()["src"], cypher.stamp()["src_ref"]) == ("model", None)
        with provenance.source(Source.IMPORT, "ontology.yaml"):
            with provenance.source(Source.RULE, "rule-9"):
                ruled = cypher.merge_node(SHELF, {"name": "ruled"})
                carried = context.carry(cypher.stamp)
            imported = cypher.merge_node(SHELF, {"name": "imported"})
        defaulted = cypher.merge_node(SHELF, {"name": "defaulted"})

        assert (_node("Shelf", ruled)["src"], _node("Shelf", ruled)["src_ref"]) == (
            "rule",
            "rule-9",
        )
        assert _stamp(_node("Shelf", imported))["src_ref"] == "ontology.yaml"
        assert _node("Shelf", imported)["src"] == "import"
        assert _node("Shelf", defaulted)["src"] == "model"
        assert "src_ref" not in _node("Shelf", defaulted)
        # Work carried from inside a block keeps it, on another thread and
        # after the block ended.
        in_thread = pool.submit(carried).result(30)
        assert (in_thread["src"], in_thread["src_ref"]) == ("rule", "rule-9")


@pytest.mark.database
def test_a_changed_fact_keeps_its_gen_and_takes_the_new_stamp(
    service: GraphService,
) -> None:
    with context.writing(service, "op-1", by="alice"):
        shelf = cypher.merge_node(SHELF, {"name": "fiction", "note": "a"})
    with context.reading(service):
        created = _stamp(_node("Shelf", shelf))

    with context.writing(service, "op-2", by="bob"):
        with provenance.source(Source.MODEL, "summariser"):
            cypher.merge_node(SHELF, {"name": "fiction"}, {"note": "b"})
    with context.reading(service):
        changed = _stamp(_node("Shelf", shelf))
    assert changed["gen"] == created["gen"] == "op-1"
    assert (changed["src"], changed["src_ref"], changed["by"]) == (
        "model",
        "summariser",
        "bob",
    )
    assert changed["at"] > created["at"]

    # The same value again changes nothing, its provenance included.
    with context.writing(service, "op-3", by="carol"):
        cypher.merge_node(SHELF, {"name": "fiction"}, {"note": "b"})
        cypher.write(
            "MATCH (n:Shelf {id: $id})\n" + cypher.changing("n", "SET n.note = 'b'"),
            id=shelf,
        )
    with context.reading(service):
        assert _stamp(_node("Shelf", shelf)) == changed

    # A raw statement restamps through changing() as merge_node does.
    with context.writing(service, "op-4", by="dave"):
        cypher.write(
            "MATCH (n:Shelf {id: $id})\n" + cypher.changing("n", "REMOVE n.note"),
            id=shelf,
        )
    with context.reading(service):
        removed = _node("Shelf", shelf)
    assert "note" not in removed
    assert (removed["gen"], removed["by"], removed["src"]) == ("op-1", "dave", "person")
    assert "src_ref" not in removed


@pytest.mark.database
def test_a_relationship_is_stamped_when_created_and_kept_when_unchanged(
    service: GraphService,
) -> None:
    with context.writing(service, "op-1", by="alice"):
        fiction = cypher.merge_node(SHELF, {"name": "fiction"})
        poetry = cypher.merge_node(SHELF, {"name": "poetry"})
        book = cypher.merge_node(BOOK, {"shelf_id": fiction, "name": "Ulysses"})
        cypher.write(
            "MATCH (a:Shelf {id: $a}) MATCH (b:Shelf {id: $b})\n"
            "MERGE (a)-[r:NEXT_TO]->(b) ON CREATE SET r += $prov",
            a=fiction,
            b=poetry,
        )
    with context.reading(service):
        [contained] = _contains(book)
        next_to = graph().read("MATCH ()-[r:NEXT_TO]->() RETURN properties(r) AS p")
    assert contained["shelf"] == fiction
    assert (contained["src"], contained["by"], contained["gen"]) == (
        "person",
        "alice",
        "op-1",
    )
    assert _stamp(next_to[0]["p"])["gen"] == "op-1"

    # Moving the book makes a new relationship of the move's operation, and
    # restamps the book, which keeps its gen.
    with context.writing(service, "op-2", by="bob"):
        assert cypher.move_node(BOOK, book, poetry)
        cypher.write(
            "MATCH (a:Shelf {id: $a}) MATCH (b:Shelf {id: $b})\n"
            "MERGE (a)-[r:NEXT_TO]->(b) ON CREATE SET r += $prov",
            a=fiction,
            b=poetry,
        )
    with context.reading(service):
        [moved] = _contains(book)
        restamped = _stamp(_node("Book", book))
        next_again = graph().read("MATCH ()-[r:NEXT_TO]->() RETURN properties(r) AS p")
    assert (moved["shelf"], moved["by"], moved["gen"]) == (poetry, "bob", "op-2")
    assert (restamped["gen"], restamped["by"]) == ("op-1", "bob")
    assert next_again == next_to

    # A move to the shelf it is on changes neither.
    with context.writing(service, "op-3", by="carol"):
        assert cypher.move_node(BOOK, book, poetry)
    with context.reading(service):
        assert _contains(book) == [moved]
        assert _stamp(_node("Book", book)) == restamped
