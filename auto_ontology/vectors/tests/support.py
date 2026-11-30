# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What the vectors tests share: a graph of their own bound as a job, a
vectors store on local disk, a deterministic embedder, and a small ontology
with every kind of object and the links that make a renderer choose."""

from __future__ import annotations

import hashlib
import json
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
import relate

from auto_ontology.dal_graph import attributes, terms
from auto_ontology.store import context, cypher, graph_schema, history
from auto_ontology.store.files import LocalFileStore
from auto_ontology.store.lineage import Lineage
from auto_ontology.store.writer import OwnerThread, Writer, first_start, writer
from auto_ontology.vectors.documents import EmbeddingSpace

QUICK = {"poll_seconds": 0.05}
GRAPH_STORE = "vectors-test-graph"
SPACE = EmbeddingSpace("test-model", 16, False)
#: The sample values a source gives for ``orders`` columns: the notes are
#: longer than the 800 characters of JSON a column keeps.
SAMPLES: dict[str, list[Any]] = {
    "id": [1, 2, 3],
    "note": [f"note {n} " + "x" * 300 for n in range(6)],
}


def forget(store_name: str) -> None:
    """Delete the history of ``store_name`` and the lease of the same name."""
    from auto_ontology.dal import schema as s
    from auto_ontology.dal.session import store

    checkpoint, lease = s.ontology_checkpoint, s.job_lease
    store().query_write(checkpoint.delete().where(checkpoint.c.store == store_name))
    store().query_write(lease.delete().where(lease.c.name == store_name))


def lineage_at(root: Path, store_name: str, model: int) -> Lineage:
    return Lineage(
        system="vectors-test",
        store=store_name,
        files=LocalFileStore(root),
        model=model,
    )


def start(
    lineage: Lineage, base: Path, schema: Any, lease_name: str = GRAPH_STORE
) -> None:
    """A new lineage at generation 1, the empty store with ``schema``."""
    forget(lineage.store)
    history.ensure_generation_zero(lineage.store)
    first_start(lineage, base, schema, lease_name=lease_name, **QUICK)


@contextmanager
def graph_job(root: Path) -> Iterator[Writer]:
    """A new, empty ontology graph written by an ingest job of its own, bound
    for the block. Needs the migrated RonDB test store."""
    lineage = lineage_at(root / "graph", GRAPH_STORE, graph_schema.GRAPH_MODEL)
    start(lineage, root / "graph-first", graph_schema.initialise)
    with (
        writer(lineage, root / "graph-writer", lease_name=GRAPH_STORE, **QUICK) as job,
        context.job(job, "ingest"),
    ):
        yield job


class LocalStore:
    """A relate store on local disk, open writable on a thread of its own,
    with a writer's ``execute``."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._owner = OwnerThread(f"local-{path.name}")
        self._db = self._owner.submit(lambda: relate.connect(str(path))).result()

    def is_owner(self) -> bool:
        return self._owner.is_current()

    def execute(
        self, query: str, parameters: dict[str, Any] | None = None
    ) -> list[dict[str, Any]]:
        return self._owner.submit(
            lambda: [dict(row) for row in self._db.execute(query, parameters)]
        ).result()

    def close(self) -> None:
        self._owner.submit(self._db.close).result()
        self._owner.stop()


class FakeEmbedder:
    """Vectors made from a hash of the text, in FLOAT32 values, so that a
    text always gets the same vector; records each call's texts and thread."""

    def __init__(self, dimension: int = SPACE.dimension) -> None:
        self.dimension = dimension
        self.calls: list[list[str]] = []
        self.threads: list[threading.Thread] = []

    def vector(self, text: str) -> list[float]:
        seed = int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "little")
        values = np.random.default_rng(seed).standard_normal(self.dimension)
        return values.astype(np.float32).tolist()

    def __call__(self, texts: list[str]) -> list[list[float]]:
        self.calls.append(list(texts))
        self.threads.append(threading.current_thread())
        return [self.vector(text) for text in texts]

    @property
    def embedded(self) -> list[str]:
        return [text for call in self.calls for text in call]


def node(label: str, **values: Any) -> str:
    return cypher.merge_node(graph_schema.node(label), values)


def link(kind: str, source: tuple[str, str], target: tuple[str, str]) -> None:
    (source_label, source_id), (target_label, target_id) = source, target
    cypher.write(
        f"MATCH (a:{source_label}) WHERE a.id = $a\n"
        f"MATCH (b:{target_label}) WHERE b.id = $b\n"
        f"CREATE (a)-[r:{kind}]->(b) SET r += $prov",
        a=source_id,
        b=target_id,
    )


def seed_shop() -> dict[str, str]:
    """A database ``shop`` and an empty ``crm``, with every kind of object.

    ``shop.public.orders(note, id, customer_id)``, its columns made out of
    ordinal order, ``note`` with :data:`SAMPLES` too long to keep whole;
    ``shop.public.customers(id unique, name)``, ``name`` with no description
    of its own, eight sample values and an attribute with one;
    Terms ``Order`` (synonym ``purchase``) and ``Customer`` (family ``cust``)
    with an attribute on each ``id``; ``orders.customer_id`` referencing the
    ``Customer id`` attribute; a Term ``Orphan`` no table represents; a
    SqlAttribute of ``Order`` reading ``orders``; a CustomAnalysis reading
    ``customers``, a certified suggestion with a semantic-layer query only,
    and a rejected one; a PqlAnalysis.
    """
    ids = {"shop": node("Database", name="shop"), "crm": node("Database", name="crm")}
    ids["public"] = node("Schema", database_id=ids["shop"], name="public")
    ids["orders"] = node(
        "Table",
        schema_id=ids["public"],
        name="orders",
        description="Customer orders.",
        pk=["id"],
    )
    for name, position, data_type in (
        ("note", 3, "text"),
        ("id", 1, "integer"),
        ("customer_id", 2, "integer"),
    ):
        ids[f"orders.{name}"] = node(
            "Column",
            table_id=ids["orders"],
            name=name,
            ordinal_position=position,
            data_type=data_type,
            description="The order id." if name == "id" else None,
            is_unique=name == "id",
            sample_values=json.dumps(SAMPLES[name]) if name in SAMPLES else None,
        )
    ids["customers"] = node(
        "Table", schema_id=ids["public"], name="customers", pk=["id"]
    )
    ids["customers.id"] = node(
        "Column",
        table_id=ids["customers"],
        name="id",
        ordinal_position=1,
        data_type="integer",
        description="  The customer id. ",
        is_unique=True,
    )
    ids["customers.name"] = node(
        "Column",
        table_id=ids["customers"],
        name="name",
        ordinal_position=2,
        data_type="text",
        is_unique=False,
        sample_values=json.dumps(
            ["Ann", "Bo", "Cy", "Di", "Ed", "Flo", "Gus", "a" * 40]
        ),
    )
    ids["Order"] = terms.upsert_table_term(
        "Order", "A purchase.", ids["orders"], synonyms=["purchase"]
    )[0]
    ids["Customer"] = terms.upsert_table_term(
        "Customer", "Someone who buys.", ids["customers"]
    )[0]
    for term, table, column, name, datatype in (
        ("Order", "orders", "id", "Order id", "integer"),
        ("Customer", "customers", "id", "Customer id", "integer"),
        ("Customer", "customers", "name", "Customer name", "text"),
    ):
        ids[name] = attributes.merge_column_attribute(
            term_name=term,
            table_id=ids[table],
            source_column=column,
            attr_name=name,
            datatype=datatype,
            description="What the customer is called."
            if name == "Customer name"
            else None,
        )
    ids["cust"] = node("TermFamily", schema_id=ids["public"], prefix="cust")
    link("MEMBER_OF", ("Term", ids["Customer"]), ("TermFamily", ids["cust"]))
    link(
        "SEMANTIC_FK",
        ("Column", ids["orders.customer_id"]),
        ("ColumnAttribute", ids["Customer id"]),
    )
    ids["Orphan"] = node("Term", name="Orphan", description="Belongs nowhere.")

    ids["order count"] = node(
        "SqlAttribute",
        name="order count",
        description="How many orders.",
        expression="count(*)",
        source="manual",
    )
    ids["sql order count"] = node("Sql", sql_full_query="SELECT count(*) FROM orders")
    link(
        "HAS_SQL", ("SqlAttribute", ids["order count"]), ("Sql", ids["sql order count"])
    )
    link("SQL", ("Sql", ids["sql order count"]), ("Table", ids["orders"]))
    link("PROPERTY_OF", ("SqlAttribute", ids["order count"]), ("Term", ids["Order"]))

    ids["top customers"] = node("CustomAnalysis", name="top customers", description="")
    ids["sql top customers"] = node(
        "Sql", sql_full_query="SELECT name FROM customers LIMIT 10"
    )
    link(
        "HAS_SQL",
        ("CustomAnalysis", ids["top customers"]),
        ("Sql", ids["sql top customers"]),
    )
    link("SQL", ("Sql", ids["sql top customers"]), ("Table", ids["customers"]))
    query = {"database": "shop", "metrics": ["order_count"], "group_by": ["month"]}
    ids["orders by month"] = node(
        "CustomAnalysis",
        name="orders by month",
        description="Monthly orders.",
        origin="suggested",
        state="certified",
        structured_query=query,
    )
    ids["rejected"] = node(
        "CustomAnalysis",
        name="rejected",
        origin="suggested",
        state="rejected",
        structured_query=query,
    )
    ids["churn"] = node(
        "PqlAnalysis",
        name="Which customers churn?",
        description="Customers without an order in 30 days.",
        pql="PREDICT ...",
    )
    return ids
