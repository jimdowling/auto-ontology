# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The schema of the vectors store.

One ``Vector`` node per object that has a vector, keyed by the object's id:

  id              the object's id in the graph (a Term, a Column, ...)
  collection      ``data_objects_layer`` (Table, Column) or ``semantic_layer``
                  (Term, ColumnAttribute, SqlAttribute, CustomAnalysis,
                  PqlAnalysis)
  label           the object's kind
  database_name   its database scope; absent for an unscoped object
  name, schema_name, term_name, table_id, table_name, source_column,
  data_type, source_path
                  the rest of the metadata searches filter on, as strings
  is_unique       the uniqueness of an attribute's column, a boolean
  text            the text that was embedded
  metadata        the whole metadata a hit returns, as JSON text
  fingerprint     :meth:`~auto_ontology.vectors.documents.Document.fingerprint`
  embedding       the vector, little-endian FLOAT32, base64-encoded

and one ``VectorStore`` node for the store as a whole: the graph checkpoint
the vectors were built for (``graph_checkpoint``, ``graph_generation``,
``graph_epoch``), the embedding space (``model``, ``dimension``, ``prefix``),
:data:`VECTORS_MODEL` and the steps applied.

The vector is a string and not relate's ``VECTOR`` type. Measured on relate
1.4.0 with 36,000 vectors of 1,024 dimensions: as ``VECTOR FLOAT32`` the store
took 645 MB on disk, 1.8 GB of memory and 15 s to open read-only (47 s with
one load thread, the interpreter lock held throughout), and a filtered
``SEARCH`` 60 to 134 ms; as strings, 205 MB, 0.3 GB and 1.2 s. The search
runs on an index the process builds from the store
(:class:`~auto_ontology.vectors.store.VectorsStore`).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import relate

from auto_ontology.store.errors import UnknownCheckpointError
from auto_ontology.store.graph_schema import Step

#: Version of the labels and properties above, the ``model`` of the vectors
#: lineage's manifests. A renamed or removed property bumps it.
VECTORS_MODEL = 1

VECTOR = "Vector"
STORE_NODE = "VectorStore"
STORE_ID = "vectors"

#: The metadata keys a search filters on as strings, as the feature groups
#: promoted them to features of their own.
STRING_FILTERS = (
    "label",
    "name",
    "database_name",
    "schema_name",
    "term_name",
    "table_id",
    "table_name",
    "source_column",
    "data_type",
    "source_path",
)
#: Every key a search may filter on.
FILTERS = (*STRING_FILTERS, "is_unique")

STEPS: tuple[Step, ...] = (
    Step(
        "vectors-1",
        (
            f"CREATE CONSTRAINT vector_id IF NOT EXISTS FOR (n:{VECTOR}) "
            "REQUIRE n.id IS UNIQUE",
            f"CREATE INDEX vector_database_name IF NOT EXISTS FOR (n:{VECTOR}) "
            "ON (n.database_name)",
            f"CREATE CONSTRAINT vector_store_id IF NOT EXISTS FOR (n:{STORE_NODE}) "
            "REQUIRE n.id IS UNIQUE",
        ),
    ),
)

Execute = Callable[[str, dict[str, Any] | None], Any]


def _apply(execute: Execute) -> list[str]:
    found = list(
        execute(
            f"MATCH (s:{STORE_NODE} {{id: $id}}) "
            "RETURN s.vectors_model AS model, s.schema_steps AS steps",
            {"id": STORE_ID},
        )
    )
    stored = dict(found[0]) if found else {"model": None, "steps": None}
    if stored["model"] is not None and stored["model"] > VECTORS_MODEL:
        raise UnknownCheckpointError(
            f"the vectors store is at model {stored['model']} and this code "
            f"writes {VECTORS_MODEL}"
        )
    done = list(stored["steps"] or [])
    applied: list[str] = []
    for step in STEPS:
        if step.id in done:
            continue
        for statement in step.statements:
            execute(statement, None)
        applied.append(step.id)
        execute(
            f"MERGE (s:{STORE_NODE} {{id: $id}}) SET s.schema_steps = $steps",
            {"id": STORE_ID, "steps": [*done, *applied]},
        )
    if applied or stored["model"] != VECTORS_MODEL:
        execute(
            f"MERGE (s:{STORE_NODE} {{id: $id}}) SET s.vectors_model = $model",
            {"id": STORE_ID, "model": VECTORS_MODEL},
        )
    return applied


def initialise(db: relate.Connection) -> None:
    """Apply every step to a new store: the ``schema`` argument of
    :func:`auto_ontology.store.writer.first_start` for the vectors lineage."""
    _apply(db.execute)


def migrate(execute: Execute) -> list[str]:
    """Apply the steps the store behind ``execute`` lacks, in order, and
    return their ids. Each statement commits by itself: call it outside a
    transaction. Raises
    :class:`~auto_ontology.store.errors.UnknownCheckpointError` for a store of
    a newer :data:`VECTORS_MODEL`."""
    return _apply(execute)
