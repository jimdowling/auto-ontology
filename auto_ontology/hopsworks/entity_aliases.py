# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Entity resolution's alias rows in Hopsworks feature groups.

Two online feature groups per entity type and system. The alias rows are
``<system stem>_<term slug>_entity_alias`` version 1
(:func:`~auto_ontology.entities.aliases.alias_feature_group`), keyed by
``source``, ``source_version``, ``column_name`` and ``raw_value``, in the
online store: every read of them, all rows, a page of entities, or the rows
of some spellings or entities, is SQL on its online table. The embedding of
each normalised spelling is in ``<system stem>_<term slug>_entity_vectors``
version 1 (:func:`~auto_ontology.entities.aliases.vector_feature_group`),
keyed by ``normalized_value``, with an embedding index (``ontology.yaml``'s
embedding dimension) for the nearest-name lookup.

They are two because a feature group with an embedding index keeps its online
rows in the vector database alone, where a string is analysed text: its
online table stays empty, and an equality filter matches a single lower-case
word only, never a name of two words or an entity's id.

Hopsworks keeps their history; the job writes only the rows that changed and
removes the ones whose spelling is gone. A vector stays when its spellings
are gone, and finds no row. A form that a row of personal data has is never
embedded, and its vector, written while no such row had it, is removed.

The alias feature group of a type with a column tagged as personal data
carries the ``pii`` keyword, kept in step as
:func:`~auto_ontology.hopsworks.mount.mark_pii` keeps a mounted table's.

Takes the feature store as an object of the ``hopsworks`` client and imports
it only where a default needs it.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable, Collection, Sequence
from dataclasses import replace
from datetime import UTC, datetime
from typing import Any

from auto_ontology.entities.aliases import (
    VERSION,
    AliasKey,
    AliasRow,
    EntityType,
    alias_feature_group,
    cosine,
    vector_feature_group,
)
from auto_ontology.hopsworks.mount import Mount, mark_pii

logger = logging.getLogger(__name__)

KEY = ("source", "source_version", "column_name", "raw_value")

#: Online ``varchar`` length of each string feature. The key's three fit
#: RonDB's 3,072 byte key in utf8mb4.
_STRINGS = {
    "source": 255,
    "column_name": 191,
    "raw_value": 255,
    "database_name": 191,
    "schema_name": 191,
    "table_name": 191,
    "entity_type": 191,
    "canonical_id": 64,
    "canonical_name": 255,
    "normalized_value": 255,
    "method": 32,
    "src": 32,
    "decided_by": 255,
}
_TYPES = {
    "source_version": "int",
    "score": "double",
    "pii": "boolean",
    "decided_at": "timestamp",
    "embedding": "array<float>",
}
#: The vector feature group's features, its key first.
VECTOR_COLUMNS = ("normalized_value", "embedding")
#: The alias feature group's features, in the order the rows are written.
COLUMNS = (
    "source",
    "source_version",
    "column_name",
    "raw_value",
    "database_name",
    "schema_name",
    "table_name",
    "entity_type",
    "canonical_id",
    "canonical_name",
    "normalized_value",
    "method",
    "score",
    "pii",
    "src",
    "decided_at",
    "decided_by",
)
#: Rows per insert.
BATCH = 5000
#: Seconds to wait for one batch's online ingestion.
INGESTION_TIMEOUT_S = 600


class AliasIngestionError(RuntimeError):
    """Hopsworks reported alias rows of a batch failed or ignored."""


def features(feature: Callable[..., Any], names: Sequence[str] = COLUMNS) -> list[Any]:
    """The features ``names`` (by default the alias feature group's), built
    with ``feature`` (``hsfs.feature.Feature``)."""
    built = []
    for name in names:
        if name in _STRINGS:
            built.append(
                feature(name, type="string", online_type=f"varchar({_STRINGS[name]})")
            )
        else:
            built.append(feature(name, type=_TYPES[name]))
    return built


def _hsfs_feature(*args: Any, **kwargs: Any) -> Any:
    from hsfs.feature import Feature

    return Feature(*args, **kwargs)


def _hsfs_index(name: str, dimension: int) -> Any:
    from hsfs.embedding import EmbeddingIndex, SimilarityFunctionType

    index = EmbeddingIndex(index_name=name)
    index.add_embedding(
        "embedding", dimension, similarity_function_type=SimilarityFunctionType.COSINE
    )
    return index


def _text(value: Any) -> str | None:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    return str(value)


def _time(value: Any) -> datetime:
    if hasattr(value, "to_pydatetime"):
        value = value.to_pydatetime()
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=UTC)
    return datetime.fromtimestamp(0, UTC)


def _vector(value: Any) -> tuple[float, ...] | None:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    vector = tuple(float(x) for x in value)
    return vector or None


def row_of(record: dict[str, Any]) -> AliasRow:
    """An alias row from a feature group record."""
    return AliasRow(
        source=str(record["source"]),
        source_version=int(record["source_version"]),
        column_name=str(record["column_name"]),
        raw_value=str(record["raw_value"]),
        database_name=_text(record.get("database_name")) or "",
        schema_name=_text(record.get("schema_name")),
        table_name=_text(record.get("table_name")) or "",
        entity_type=_text(record.get("entity_type")) or "",
        canonical_id=str(record["canonical_id"]),
        canonical_name=_text(record.get("canonical_name")) or "",
        normalized_value=_text(record.get("normalized_value")) or "",
        method=str(record["method"]),
        score=float(record.get("score") or 0.0),
        pii=bool(record.get("pii")),
        src=_text(record.get("src")) or "",
        decided_at=_time(record.get("decided_at")),
        decided_by=_text(record.get("decided_by")) or "",
        embedding=_vector(record.get("embedding")),
    )


def record_of(row: AliasRow) -> dict[str, Any]:
    """The alias feature group record of an alias row."""
    return {name: getattr(row, name) for name in COLUMNS}


def vector_record(value: str, embedding: Sequence[float]) -> dict[str, Any]:
    """The vector feature group record of a normalised spelling; the
    embedding as float32, which the ``array<float>`` feature takes."""
    import numpy as np

    return {
        "normalized_value": value,
        "embedding": np.asarray(embedding, dtype=np.float32),
    }


def frame_of(records: Sequence[dict[str, Any]], columns: Sequence[str]) -> Any:
    """``records`` as a pandas frame whose ``source_version``, when it has
    one, is ``int32``: the client checks each column's type against the
    feature's, and an ``int`` feature refuses pandas' default ``int64``."""
    import pandas as pd

    frame = pd.DataFrame(list(records), columns=list(columns))
    if "source_version" in frame:
        frame = frame.astype({"source_version": "int32"})
    return frame


def _literal(value: str) -> str:
    """``value`` as a MySQL string literal in a statement the client runs as
    SQLAlchemy ``text()``, which would read ``:word`` as a bind parameter;
    MySQL reads ``\\:`` as ``:`` too."""
    escaped = value.replace("\\", "\\\\").replace("'", "''").replace(":", "\\:")
    return f"'{escaped}'"


def _records(frame: Any) -> list[dict[str, Any]]:
    if frame is None:
        return []
    if hasattr(frame, "to_dict"):
        return frame.astype(object).where(frame.notna(), None).to_dict("records")
    return list(frame)


class HopsworksAliasStore:
    """An :class:`~auto_ontology.entities.aliases.AliasStore` in
    ``feature_store``.

    ``marks`` records which feature groups carry the ``pii`` keyword because
    the ontology set it (:class:`~auto_ontology.hopsworks.mounting.StoredMarks`
    by default, which needs the store). Raises what the client raises.
    """

    def __init__(
        self,
        feature_store: Any,
        *,
        prefix: str,
        dimension: int,
        feature: Callable[..., Any] = _hsfs_feature,
        embedding_index: Callable[[str, int], Any] = _hsfs_index,
        marks: Any = None,
    ) -> None:
        self._feature_store = feature_store
        self._prefix = prefix
        self._dimension = dimension
        self._feature = feature
        self._index = embedding_index
        self._marks = marks
        self._groups: dict[str, Any] = {}

    def _name(self, entity_type: EntityType) -> str:
        return alias_feature_group(entity_type.name, self._prefix)

    def _open(self, name: str, create: dict[str, Any] | None) -> Any | None:
        """Feature group ``name``, created with ``create`` when it is missing
        and ``create`` is given; ``None`` when it is missing."""
        if name in self._groups:
            return self._groups[name]
        if create is not None:
            group = self._feature_store.get_or_create_feature_group(
                name=name,
                version=VERSION,
                online_enabled=True,
                statistics_config=False,
                **create,
            )
        else:
            try:
                group = self._feature_store.get_feature_group(name, VERSION)
            except Exception:
                logger.debug("No feature group %s", name, exc_info=True)
                group = None
            if group is None:
                return None
        self._groups[name] = group
        return group

    def _group(self, entity_type: EntityType, *, create: bool) -> Any | None:
        return self._open(
            self._name(entity_type),
            {
                "description": (
                    f"Spellings of {entity_type.name} entities in the sources of "
                    f"ontology system {self._prefix}, and the entity each names"
                )[:256],
                "primary_key": list(KEY),
                "features": features(self._feature),
            }
            if create
            else None,
        )

    def _vectors(self, entity_type: EntityType, *, create: bool) -> Any | None:
        name = vector_feature_group(entity_type.name, self._prefix)
        return self._open(
            name,
            {
                "description": (
                    f"Embeddings of the normalised spellings of {entity_type.name} "
                    f"entities of ontology system {self._prefix}"
                )[:256],
                "primary_key": [VECTOR_COLUMNS[0]],
                "embedding_index": self._index(f"{name}_{VERSION}", self._dimension),
                "features": features(self._feature, VECTOR_COLUMNS),
            }
            if create
            else None,
        )

    def read(self, entity_type: EntityType) -> list[AliasRow]:
        if self._group(entity_type, create=False) is None:
            return []
        return self._select(entity_type, "")

    def _select(self, entity_type: EntityType, where: str) -> list[AliasRow]:
        table = f"{self._name(entity_type)}_{VERSION}"
        frame = self._feature_store.sql(
            f"SELECT {', '.join(f'`{c}`' for c in COLUMNS)} FROM `{table}`{where}",
            dataframe_type="pandas",
            online=True,
        )
        return [row_of(record) for record in _records(frame)]

    def _insert(self, group: Any, name: str, frame: Any) -> None:
        group.insert(
            frame,
            write_options={
                "wait_for_online_ingestion": True,
                "online_ingestion_options": {"timeout": INGESTION_TIMEOUT_S},
                "start_offline_materialization": False,
            },
        )
        ingestion = group.get_latest_online_ingestion()
        statuses = {result.status for result in (ingestion.results or [])}
        if statuses & {"FAILED", "IGNORED"}:
            raise AliasIngestionError(
                f"{name}: online ingestion {ingestion.id} ended {sorted(statuses)}"
            )

    def write(self, entity_type: EntityType, rows: Sequence[AliasRow]) -> int:
        if not rows:
            return 0
        group = self._group(entity_type, create=True)
        name = self._name(entity_type)
        written = 0
        for start in range(0, len(rows), BATCH):
            batch = rows[start : start + BATCH]
            self._insert(
                group, name, frame_of([record_of(row) for row in batch], COLUMNS)
            )
            written += len(batch)
        personal = {row.normalized_value for row in rows if row.pii}
        embedded = {
            row.normalized_value: row.embedding
            for row in rows
            if row.embedding and not row.pii and row.normalized_value not in personal
        }
        if embedded:
            vectors = self._vectors(entity_type, create=True)
            records = [vector_record(v, e) for v, e in sorted(embedded.items())]
            for start in range(0, len(records), BATCH):
                self._insert(
                    vectors,
                    vector_feature_group(entity_type.name, self._prefix),
                    frame_of(records[start : start + BATCH], VECTOR_COLUMNS),
                )
        if personal:
            vectors = self._vectors(entity_type, create=False)
            if vectors is not None:
                listed = sorted(personal)
                for start in range(0, len(listed), BATCH):
                    vectors.remove_rows(
                        frame_of(
                            [
                                {VECTOR_COLUMNS[0]: value}
                                for value in listed[start : start + BATCH]
                            ],
                            VECTOR_COLUMNS[:1],
                        ),
                        storage="online",
                        write_options={"wait_for_online_ingestion": True},
                    )
        return written

    def delete(self, entity_type: EntityType, keys: Collection[AliasKey]) -> int:
        group = self._group(entity_type, create=False)
        if group is None or not keys:
            return 0
        listed = list(keys)
        for start in range(0, len(listed), BATCH):
            group.remove_rows(
                frame_of(
                    [
                        dict(zip(KEY, key, strict=True))
                        for key in listed[start : start + BATCH]
                    ],
                    KEY,
                ),
                storage="online",
                write_options={"wait_for_online_ingestion": True},
            )
        return len(listed)

    def _filtered(
        self, entity_type: EntityType, column: str, values: Collection[str]
    ) -> list[AliasRow]:
        if not values or self._group(entity_type, create=False) is None:
            return []
        listed = ", ".join(_literal(value) for value in sorted(set(values)))
        return self._select(entity_type, f" WHERE `{column}` IN ({listed})")

    def by_normalised(self, entity_type: EntityType, value: str) -> list[AliasRow]:
        return self._filtered(entity_type, "normalized_value", [value])

    def by_normalised_in(
        self, entity_type: EntityType, values: Collection[str]
    ) -> list[AliasRow]:
        return self._filtered(entity_type, "normalized_value", values)

    def entity_page(
        self, entity_type: EntityType, *, skip: int, limit: int
    ) -> tuple[list[str], int]:
        """As the protocol says, in two SQL queries on the online table; the
        offset is scanned past, so a deep page costs as much as the pages
        before it."""
        if self._group(entity_type, create=False) is None:
            return [], 0
        table = f"`{self._name(entity_type)}_{VERSION}`"
        page = _records(
            self._feature_store.sql(
                "SELECT `canonical_id` FROM ("
                "SELECT `canonical_id`, LOWER(MAX(`canonical_name`)) AS `name` "
                f"FROM {table} GROUP BY `canonical_id`) AS `entities` "
                f"ORDER BY `name`, `canonical_id` LIMIT {int(limit)} OFFSET {int(skip)}",
                dataframe_type="pandas",
                online=True,
            )
        )
        counted = _records(
            self._feature_store.sql(
                f"SELECT COUNT(DISTINCT `canonical_id`) AS `entities` FROM {table}",
                dataframe_type="pandas",
                online=True,
            )
        )
        total = int(counted[0]["entities"]) if counted else 0
        return [str(record["canonical_id"]) for record in page], total

    def by_canonical(
        self, entity_type: EntityType, canonical_ids: Collection[str]
    ) -> list[AliasRow]:
        return self._filtered(entity_type, "canonical_id", canonical_ids)

    def nearest(
        self, entity_type: EntityType, vector: Sequence[float], k: int
    ) -> list[tuple[AliasRow, float]]:
        """The rows of the ``k`` normalised spellings whose embedding is
        nearest ``vector``, each with its spelling's embedding and cosine
        similarity, nearest first."""
        vectors = self._vectors(entity_type, create=False)
        if vectors is None:
            return []
        names = [feature.name for feature in vectors.features]
        similar: dict[str, tuple[tuple[float, ...], float]] = {}
        for _score, values in vectors.find_neighbors(list(vector), k=k):
            found = dict(zip(names, values, strict=False))
            embedding = _vector(found.get("embedding"))
            if embedding:
                similar[str(found["normalized_value"])] = (
                    embedding,
                    cosine(vector, embedding),
                )
        hits = [
            (
                replace(row, embedding=similar[row.normalized_value][0]),
                similar[row.normalized_value][1],
            )
            for row in self.by_normalised_in(entity_type, list(similar))
        ]
        hits.sort(key=lambda hit: -hit[1])
        return hits

    def mark_pii(self, entity_type: EntityType, personal: bool) -> None:
        group = self._group(entity_type, create=False)
        if group is None:
            return
        if self._marks is None:
            from auto_ontology.hopsworks.mounting import StoredMarks

            self._marks = StoredMarks()
        mount = Mount(group.name, group.version, False, {})
        ours = self._marks.ours(mount)
        now = mark_pii(group, personal, ours)
        if now != ours:
            self._marks.record(mount, now)
