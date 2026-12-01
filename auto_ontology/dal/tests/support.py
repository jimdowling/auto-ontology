# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What the named cases and the timing scripts of the data-access layer
share: a store of their own (:func:`graph_job`), nodes of other groups as
they will be written (:class:`RelateOverlay`), the provenance check of the
whole graph (:class:`ProvenanceGate`), and the plans of what a call runs
(:func:`scans`).
"""

from __future__ import annotations

import contextlib
import itertools
import uuid
from collections.abc import Callable, Iterator
from datetime import datetime
from pathlib import Path
from typing import Any

from auto_ontology.store import context, graph_schema, history
from auto_ontology.store.files import LocalFileStore
from auto_ontology.store.lineage import Lineage
from auto_ontology.store.writer import Writer, first_start, writer

QUICK = {"poll_seconds": 0.05}


def lineage_at(root: Path) -> Lineage:
    return Lineage(
        system="port-sample",
        store="graph",
        files=LocalFileStore(root),
        model=graph_schema.GRAPH_MODEL,
    )


@contextlib.contextmanager
def graph_job(base: Path) -> Iterator[Writer]:
    """A new, empty ontology store with the graph schema, written by an ingest
    job of its own: the history is emptied, generation 1 published, and the
    writer's candidate bound for the block.

    Needs the migrated RonDB test store, which holds the history and the lease.
    """
    from auto_ontology.dal import schema as s
    from auto_ontology.dal.session import store

    store().query_write(s.ontology_checkpoint.delete())
    store().query_write(s.job_lease.delete())
    history.ensure_generation_zero("graph")
    lineage = lineage_at(base / "root")
    first_start(lineage, base / "first", graph_schema.initialise, **QUICK)
    with writer(lineage, base / "writer", **QUICK) as job, context.job(job, "ingest"):
        yield job


#: What the catalog group's statements look up in other groups' labels, as
#: ``(label, property)``. Those groups' schema steps have to index each: the
#: catalog's reads and deletes seek by them, and scan the label without.
FOREIGN_LOOKUPS = (
    ("Tag", "id"),
    ("Tag", "name_key"),
    ("Term", "id"),
    ("ColumnAttribute", "id"),
    ("SqlAttribute", "id"),
    ("Zone", "id"),
)


def index_foreign_lookups() -> None:
    """Index :data:`FOREIGN_LOOKUPS` in the bound graph, as the other groups'
    schema steps will."""
    for label, name in FOREIGN_LOOKUPS:
        context.graph().write(
            f"CREATE CONSTRAINT port_{label.lower()}_{name} IF NOT EXISTS "
            f"FOR (n:{label}) REQUIRE n.{name} IS UNIQUE"
        )


class _Recording:
    """A writer that keeps every statement run through it."""

    def __init__(self, job: Writer) -> None:
        self._job = job
        self.transaction = job.transaction
        self.lease = job.lease
        self.statements: list[tuple[str, dict[str, Any] | None]] = []

    @property
    def operation_id(self) -> str:
        return self._job.operation_id

    def execute(
        self, query: str, parameters: dict[str, Any] | None = None
    ) -> list[dict[str, Any]]:
        self.statements.append((query, parameters))
        return self._job.execute(query, parameters)


def _scans(node: dict[str, Any]) -> Iterator[str]:
    """The operators under *node* that read a whole label, relationship type
    or graph: a ``...Scan``, and an ``Expand`` nothing feeds, which walks
    every relationship of its type."""
    children = node.get("children") or []
    operator = node["operator"]
    if operator.endswith("Scan") or (operator.startswith("Expand") and not children):
        yield f"{operator} {node.get('details') or ''}"
    for child in children:
        yield from _scans(child)


def scans(job: Writer, call: Callable[[], Any]) -> list[str]:
    """The scans in the plans of the statements *call* runs on *job*'s graph:
    one ``operator details | statement`` per plan operator that reads a whole
    label, relationship type or graph.

    The plan is relate's ``EXPLAIN``. It shows how each ``MATCH`` finds its
    nodes and nothing of what a pattern comprehension walks, so an empty
    answer says the lookups seek, not that the statement is fast.
    """
    recording = _Recording(job)
    with context.job(recording, "ingest"):  # type: ignore[arg-type]
        call()
    found: list[str] = []
    for query, parameters in recording.statements:
        plan = job.call(
            lambda db, q=query, p=parameters: (
                db.execute(f"EXPLAIN {q}", p).consume().plan
            )
        )
        found.extend(
            f"{scan} | {' '.join(query.split())[:120]}" for scan in _scans(plan["root"])
        )
    return found


def graph_counts() -> tuple[int, int]:
    """Nodes and relationships in the bound graph, the ``Ontology`` node left out."""
    nodes = context.graph().read("MATCH (n) WHERE NOT n:Ontology RETURN count(n) AS n")[
        0
    ]["n"]
    relationships = context.graph().read("MATCH ()-[r]->() RETURN count(r) AS n")[0][
        "n"
    ]
    return int(nodes), int(relationships)


Row = dict[str, Any]


class RelateOverlay:
    """Nodes of other groups on relate, in the graph schema document's shape,
    stamped as those groups will stamp them: as a model's, which is not the
    binding's default."""

    def __init__(self) -> None:
        self.created_tags: list[str] = []

    def _create(self, label: str, props: Row) -> str:
        from auto_ontology.store import cypher, provenance

        props = {"id": str(uuid.uuid4()), **props}
        with provenance.source(provenance.Source.MODEL, "port-overlay"):
            cypher.write(
                f"CREATE (n:{label}) SET n = $props SET n += $prov", props=props
            )
        return props["id"]

    def _link(
        self,
        source: tuple[str, str],
        kind: str,
        target: tuple[str, str],
        props: Row | None = None,
    ) -> None:
        from auto_ontology.store import cypher, provenance

        with provenance.source(provenance.Source.MODEL, "port-overlay"):
            rows = cypher.write(
                f"MATCH (a:{source[0]} {{id: $a}}) MATCH (b:{target[0]} {{id: $b}})\n"
                f"CREATE (a)-[r:{kind}]->(b) SET r = $props SET r += $prov\n"
                "RETURN count(r) AS n",
                a=source[1],
                b=target[1],
                props=props or {},
            )
        assert rows and rows[0]["n"] == 1, (source, kind, target)

    def term(self, name: str, description: str | None) -> str:
        props = {"name": name, "source": "semantic"}
        if description is not None:
            props["description"] = description
        return self._create("Term", props)

    def represents(self, table_id: str, term_id: str) -> None:
        self._link(("Table", table_id), "REPRESENTS", ("Term", term_id))

    def attribute(
        self,
        name: str,
        description: str | None,
        term_id: str,
        owner_column_id: str | None,
        *,
        pii_processed: bool = False,
    ) -> str:
        props = {
            "name": name,
            "source_column": name,
            "term_name": name,
            "table_id": "",
            "source": "semantic",
            "pii_processed": pii_processed,
        }
        if description is not None:
            props["description"] = description
        attribute_id = self._create("ColumnAttribute", props)
        self._link(("ColumnAttribute", attribute_id), "PROPERTY_OF", ("Term", term_id))
        if owner_column_id is not None:
            self._link(
                ("Column", owner_column_id),
                "HAS_ATTRIBUTE",
                ("ColumnAttribute", attribute_id),
            )
        return attribute_id

    def semantic_fk(self, column_id: str, attribute_id: str) -> None:
        self._link(
            ("Column", column_id),
            "SEMANTIC_FK",
            ("ColumnAttribute", attribute_id),
            {"use_in_join_paths": True},
        )

    def sql_attribute(
        self, name: str, source: str, sql_id: str, *, pii_processed: bool = False
    ) -> str:
        attribute_id = self._create(
            "SqlAttribute",
            # The analyses group's node key and NOT NULL flags.
            {
                "name": name,
                "source": source,
                "pii_processed": pii_processed,
                "certified": False,
            },
        )
        self._link(("SqlAttribute", attribute_id), "HAS_SQL", ("Sql", sql_id))
        return attribute_id

    def tag(self, name: str) -> str:
        from auto_ontology.dal.tags import get_tag_by_name

        found = get_tag_by_name(name)
        if found is not None:
            return found["id"]
        tag_id = self._create("Tag", {"name": name, "name_key": name.strip().lower()})
        self.created_tags.append(tag_id)
        return tag_id

    def tagged(self, tag_id: str, kind: str, item_id: str) -> None:
        from auto_ontology.dal.tags import _TARGET_LABELS

        self._link((_TARGET_LABELS[kind], item_id), "TAGGED", ("Tag", tag_id))

    def zone(self, name: str, kind: str, target_id: str) -> str:
        zone_id = self._create("Zone", {"name": name, "enabled": True})
        label = {"database": "Database", "schema": "Schema", "table": "Table"}[kind]
        self._link(("Zone", zone_id), "ZONE_OF", (label, target_id))
        return zone_id

    def table_join(self, source_id: str, target_id: str, join_columns: Any) -> None:
        from auto_ontology.store import graph_schema

        self._link(
            ("Table", source_id),
            "JOIN",
            ("Table", target_id),
            {"join_columns": graph_schema.encode_join_columns(join_columns)},
        )


class ProvenanceGate:
    """The provenance of the whole bound graph, step by step: what every
    group's port of the data-access layer inherits.

    :meth:`check` after a step that ran as operation *operation* from
    *started* on holds that every node but ``Ontology``, and every
    relationship, carries the five properties with their types; that a new
    one has the step's ``gen`` and an ``at`` from the step; that one that was
    there keeps its ``gen``; that one whose other properties the step changed
    has an ``at`` from the step; and that one the step did not change has the
    five it had. A relationship is known by its type and its two ends.
    """

    def __init__(self) -> None:
        self._seen: dict[str, Row] = {}

    def check(self, operation: str, started: datetime) -> list[str]:
        """What is wrong, one line per node or relationship; empty when
        nothing is."""
        from auto_ontology.store import cypher, provenance

        current: dict[str, Row] = {}
        for row in cypher.read(
            "MATCH (n) WHERE NOT n:Ontology\n"
            "RETURN labels(n)[0] AS label, n.id AS id, properties(n) AS p"
        ):
            current[f"({row['label']} {row['id']})"] = row["p"]
        for row in cypher.read(
            "MATCH (a)-[r]->(b)\n"
            "RETURN type(r) AS type, a.id AS a, b.id AS b, properties(r) AS p"
        ):
            current[f"({row['a']})-[{row['type']}]->({row['b']})"] = row["p"]

        def stamp(props: Row) -> Row:
            return {name: props.get(name) for name in provenance.PROPERTIES}

        def facts(props: Row) -> Row:
            return {k: v for k, v in props.items() if k not in provenance.PROPERTIES}

        found: list[str] = []
        for key, props in sorted(current.items()):
            wrong = provenance.problems(props)
            if wrong:
                found.append(f"{key}: {'; '.join(wrong)}")
                continue
            before = self._seen.get(key)
            if before is None:
                if props["gen"] != operation or props["at"] < started:
                    found.append(
                        f"{key} is new and stamped {stamp(props)}, not by "
                        f"operation {operation} from {started}"
                    )
            elif props["gen"] != before.get("gen"):
                found.append(
                    f"{key} gen went from {before.get('gen')} to {props['gen']}"
                )
            elif facts(props) != facts(before):
                if props["at"] < started:
                    found.append(f"{key} changed and kept its stamp {stamp(props)}")
            elif stamp(props) != stamp(before):
                found.append(
                    f"{key} did not change and was restamped from "
                    f"{stamp(before)} to {stamp(props)}"
                )
        self._seen = current
        return found


def reid(document: Any, seed: str, database: str) -> Any:
    """*document* with every id and every semantic name rewritten, as an
    export from another deployment, into *database*. The new ids follow
    names, never the old ids, which differ from store to store."""
    counter = itertools.count(1)
    mapping: dict[str, str] = {}

    def new(old: str) -> str:
        return mapping.setdefault(old, f"{seed}-{next(counter)}")

    def renamed(name: str) -> str:
        return f"f {seed} {name.removeprefix('f ')}"

    for found in sorted(
        document.data_layer.databases,
        key=lambda found: found.schemas[0].database_name if found.schemas else "",
    ):
        found.id = new(found.id)
        for schema in found.schemas:
            schema.id = new(schema.id)
            schema.database_name = database
            for table_ in schema.tables:
                table_.id = new(table_.id)
                for column_ in table_.columns:
                    column_.id = new(column_.id)
    for fk in document.data_layer.foreign_keys:
        fk.source_column_id = new(fk.source_column_id)
        fk.target_column_id = new(fk.target_column_id)
    for join in document.data_layer.joins:
        join.source_table_id = new(join.source_table_id)
        join.target_table_id = new(join.target_table_id)
    layer = document.semantic_layer
    for term in layer.terms:
        term.id = new(term.id)
        term.name = renamed(term.name)
        term.represents = [new(table_id) for table_id in term.represents]
        for attribute in sorted(term.columns_attributes, key=lambda a: a.name):
            attribute.id = new(attribute.id)
            attribute.column_id = new(attribute.column_id)
            attribute.name = renamed(attribute.name)
    for fk in layer.semantic_fks:
        fk.column_id = new(fk.column_id)
        fk.column_attribute_id = new(fk.column_attribute_id)
    for key in ("manual", "table", "sql", "bridge_table"):
        for attribute in getattr(layer.sql_attributes, key):
            attribute.id = new(attribute.id)
            attribute.name = renamed(attribute.name)
            attribute.term_id = new(attribute.term_id)
            attribute.sql_column_is = [new(c) for c in attribute.sql_column_is]
    for analysis in layer.custom_analyses:
        analysis.id = new(analysis.id)
        analysis.name = renamed(analysis.name)
        analysis.sql_column_is = [new(c) for c in analysis.sql_column_is]
    return document


def settle(job: Writer) -> None:
    """Checkpoint *job*'s candidate now (relate's ``flush``), so that no
    checkpoint of what a load wrote runs in the background while reads are
    timed, and the write-ahead log starts empty."""
    job.call(lambda db: db.flush())


#: relate's cap on one write-ahead log record, which bounds one transaction.
WAL_CAP = 256 * 1024 * 1024


#: The record limit a store measured against the cap is opened with, through
#: ``RELATE_WAL_PAYLOAD_LIMIT``: a transaction that commits under it is under
#: half the cap, whatever the WAL's size on disk says.
HALF_WAL_CAP = WAL_CAP // 2


def wal_bytes(job: Writer) -> int:
    """The bytes in *job*'s candidate's write-ahead log now. Its growth
    across one transaction approximates the transaction's record: a commit
    past the WAL's rotation threshold has a background checkpoint recycle
    closed segments, which can make it smaller."""
    return sum(
        path.stat().st_size
        for path in (job._candidate / "wal").rglob("*")
        if path.is_file()
    )


def over_thresholds(
    title: str,
    timings: dict[str, tuple[float, float]],
    thresholds: dict[str, float],
) -> list[str]:
    """Print each read's median and worst in milliseconds beside its
    threshold, and return the reads whose median is over it or which have
    none. The thresholds are about twice the largest median of the runs made
    when the ontology moved to the relate store, and 5 ms at least (plan D18,
    part 6)."""
    print(f"\n{title}")
    print(f"{'read':56} {'median':>9} {'worst':>9} {'limit':>9}")
    over: list[str] = []
    for name, (median, worst) in timings.items():
        limit = thresholds.get(name)
        shown = "-" if limit is None else f"{limit:.1f}"
        flag = "" if limit is not None and median <= limit else "  over"
        print(f"{name:56} {median:9.2f} {worst:9.2f} {shown:>9}{flag}")
        if flag:
            over.append(f"{name}: {median:.2f} ms against {shown}")
    over.extend(
        f"{name}: has a threshold and was not timed"
        for name in sorted(set(thresholds) - set(timings))
    )
    return over
