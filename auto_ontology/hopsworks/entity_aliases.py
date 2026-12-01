# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Entity resolution's alias rows in Hopsworks feature groups.

Two online feature groups per entity type and system. The alias rows are
``<system stem>_<term slug>_<term key>_entity_alias`` version 1
(:func:`~auto_ontology.entities.aliases.alias_feature_group`, the key from
the Term's id), keyed by ``source``, ``source_version``, ``column_name`` and
``raw_value``, in the online store: every read of them, all rows, a page of
entities, or the rows of some spellings or entities, is SQL on its online
table. The embedding of each normalised spelling is in the group of the same
name ending in ``_entity_vectors``, version 1, keyed by ``normalized_value``,
with an embedding index (``ontology.yaml``'s embedding dimension) for the
nearest-name lookup. Both descriptions begin with whose group it is,
:func:`~auto_ontology.entities.aliases.owner_phrase`: ``Entity aliases of
ontology system <slug>; term <Term id>: ...``, then the Term's name.

Both are written to the online store only, never the offline one, so a row
removed online is gone.

They are two because a feature group with an embedding index keeps its online
rows in the vector database alone, where a string is analysed text: its
online table stays empty, and an equality filter matches a single lower-case
word only, never a name of two words or an entity's id.

The job writes only the rows that changed and removes the ones whose
spelling is gone. A form that a row of personal data has is never embedded,
and the job removes the vector of every form it may not embed, whether a row
has the form or not (:meth:`HopsworksAliasStore.vector_keys`).

The alias feature group of a type with a column tagged as personal data
carries the ``pii`` keyword, kept in step as
:func:`~auto_ontology.hopsworks.mount.mark_pii` keeps a mounted table's.

Takes the feature store as an object of the ``hopsworks`` client and imports
it only where a default needs it.
"""

from __future__ import annotations

import logging
import math
import re
from collections.abc import Callable, Collection, Sequence
from dataclasses import replace
from datetime import UTC, datetime
from typing import Any

from auto_ontology.entities.aliases import (
    BATCH,
    VERSION,
    AliasKey,
    AliasRow,
    EntityType,
    alias_feature_group,
    cosine,
    group_stem,
    is_alias_group_of,
    owner_of,
    owner_phrase,
    term_key,
    vectors_of,
)
from auto_ontology.entities.errors import AliasesUnavailable
from auto_ontology.hopsworks.mount import DESCRIPTION_LIMIT, Mount, mark_pii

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
#: Seconds to wait for one batch's online ingestion.
INGESTION_TIMEOUT_S = 600
_ALIAS_SUFFIX = "_entity_alias"
#: The backend's error code for a feature group it does not have
#: (``hsfs.feature_group.FeatureGroupBase.NOT_FOUND_ERROR_CODE``).
_FEATURE_GROUP_NOT_FOUND = "270009"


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


def _not_found(error: Exception) -> bool:
    """Whether ``error`` is the backend's answer that a feature group does
    not exist, as the client tells it (``hsfs.decorators._catch_not_found``):
    a 400 or 404 with the feature group's not-found code. The client turns
    that answer into ``None`` itself; this catches it from a client that
    does not."""
    status = getattr(getattr(error, "response", None), "status_code", None)
    code = getattr(error, "error_code", None)
    return status in (400, 404) and str(code) == _FEATURE_GROUP_NOT_FOUND


def _remove(group: Any, key: Sequence[str], values: Collection[Any]) -> int:
    """Remove the online rows of ``group`` whose key, the features ``key``,
    is one of ``values`` (tuples for a key of several features); returns how
    many were asked for."""
    listed = sorted(set(values))
    for start in range(0, len(listed), BATCH):
        batch = listed[start : start + BATCH]
        group.remove_rows(
            frame_of(
                [
                    dict(zip(key, value if len(key) > 1 else (value,), strict=True))
                    for value in batch
                ],
                key,
            ),
            storage="online",
            write_options={"wait_for_online_ingestion": True},
        )
    return len(listed)


def _term_key_of(name: str, prefix: str) -> str | None:
    """The term key ending alias feature group ``name`` of the system of stem
    ``prefix``, or ``None`` when the name is no such group's."""
    head = f"{group_stem(prefix)}_" if prefix else ""
    if not name.startswith(head) or not name.endswith(_ALIAS_SUFFIX):
        return None
    key = name[len(head) : -len(_ALIAS_SUFFIX)].rpartition("_")[2]
    return key if re.fullmatch(r"[0-9a-f]{8}", key) else None


def _described(
    kind: str, system: str, entity_type: EntityType, what: str, tail: str
) -> str:
    """A group's description: ``<kind> of <owner phrase>: <what> Term <name>``
    and ``tail``. Only the Term's name is cut to Hopsworks' description
    limit, so the owner phrase, by which the alias store and teardown tell
    whose group it is, is always whole."""
    head = f"{kind} of {owner_phrase(system, entity_type.term_id)}: {what} Term "
    after = f", {tail}" if tail else ""
    room = DESCRIPTION_LIMIT - len(head) - len(after)
    return f"{head}{entity_type.name[: max(room, 0)]}{after}"[:DESCRIPTION_LIMIT]


class HopsworksAliasStore:
    """An :class:`~auto_ontology.entities.aliases.AliasStore` in
    ``feature_store``, of the system whose slug is ``system`` and whose
    feature groups are named after ``prefix``.

    A type's groups are found by its Term's id: under the name
    :func:`~auto_ontology.entities.aliases.alias_feature_group` gives now,
    unless their description names another owner
    (:func:`~auto_ontology.entities.aliases.owner_of`), else in the feature
    store's listing as the group whose description names this system and
    the Term, under the name the Term had when it was made
    (:func:`~auto_ontology.entities.aliases.is_alias_group_of`). A Term
    renamed since keeps its groups; one whose groups were made before
    descriptions named an owner keeps them while it keeps its name.

    ``marks`` records which feature groups carry the ``pii`` keyword because
    the ontology set it (:class:`~auto_ontology.hopsworks.mounting.StoredMarks`
    by default, which needs the store). A missing group reads as no aliases;
    when the client fails to open, list or query the groups, raises
    :class:`~auto_ontology.entities.errors.AliasesUnavailable`, and otherwise
    what the client raises.
    """

    def __init__(
        self,
        feature_store: Any,
        *,
        system: str,
        prefix: str,
        dimension: int,
        feature: Callable[..., Any] = _hsfs_feature,
        embedding_index: Callable[[str, int], Any] = _hsfs_index,
        marks: Any = None,
    ) -> None:
        self._feature_store = feature_store
        self._system = system
        self._prefix = prefix
        self._dimension = dimension
        self._feature = feature
        self._index = embedding_index
        self._marks = marks
        self._groups: dict[str, Any] = {}
        #: Term id to the name of its alias feature group, once found.
        self._names: dict[str, str] = {}

    def _get(self, name: str) -> Any | None:
        """Feature group ``name``, or ``None`` when the feature store has
        none of that name."""
        try:
            return self._feature_store.get_feature_group(name, VERSION)
        except Exception as error:
            if _not_found(error):
                return None
            raise AliasesUnavailable(f"{name}: {error}") from error

    def _listed(self) -> list[Any]:
        """The feature store's groups of version :data:`VERSION`."""
        try:
            listed = self._feature_store.get_feature_groups()
        except Exception as error:
            raise AliasesUnavailable(f"listing the feature groups: {error}") from error
        return [group for group in listed or [] if group.version == VERSION]

    def _found(self, entity_type: EntityType) -> Any | None:
        """``entity_type``'s alias feature group, or ``None`` when it has
        none."""
        name = self._names.get(entity_type.term_id)
        if name is not None:
            return self._groups[name]
        group = self._get(alias_feature_group(entity_type, self._prefix))
        if group is not None and self._owned(group, entity_type) is False:
            raise AliasesUnavailable(
                f"{group.name} is not the alias feature group of "
                f"{owner_phrase(self._system, entity_type.term_id)}"
            )
        if group is None:
            group = next(
                (
                    listed
                    for listed in self._listed()
                    if is_alias_group_of(listed.name, entity_type, self._prefix)
                    and self._owned(listed, entity_type)
                ),
                None,
            )
        if group is not None:
            self._names[entity_type.term_id] = group.name
            self._groups[group.name] = group
        return group

    def _owned(self, group: Any, entity_type: EntityType) -> bool | None:
        """Whether ``group``'s description names this system and
        ``entity_type``'s Term as its owner; ``None`` when it names none."""
        owner = owner_of(getattr(group, "description", None))
        if owner is None:
            return None
        return owner == (self._system, entity_type.term_id)

    def _create(self, name: str, create: dict[str, Any]) -> Any:
        if name not in self._groups:
            try:
                self._groups[name] = self._feature_store.get_or_create_feature_group(
                    name=name,
                    version=VERSION,
                    online_enabled=True,
                    statistics_config=False,
                    **create,
                )
            except Exception as error:
                raise AliasesUnavailable(f"{name}: {error}") from error
        return self._groups[name]

    def _group(self, entity_type: EntityType, *, create: bool) -> Any | None:
        group = self._found(entity_type)
        if group is not None or not create:
            return group
        name = alias_feature_group(entity_type, self._prefix)
        group = self._create(
            name,
            {
                "description": _described(
                    "Entity aliases",
                    self._system,
                    entity_type,
                    "the spellings in its sources of the entities of",
                    "and the entity each names",
                ),
                "primary_key": list(KEY),
                "features": features(self._feature),
            },
        )
        self._names[entity_type.term_id] = name
        return group

    def _vectors(self, entity_type: EntityType, *, create: bool) -> Any | None:
        """``entity_type``'s vector feature group, beside its alias feature
        group: ``None`` when it has none, or no alias feature group."""
        aliases = self._found(entity_type)
        if aliases is None:
            return None
        name = vectors_of(aliases.name)
        if name in self._groups:
            return self._groups[name]
        if not create:
            group = self._get(name)
            if group is not None:
                self._groups[name] = group
            return group
        return self._create(
            name,
            {
                "description": _described(
                    "Entity alias embeddings",
                    self._system,
                    entity_type,
                    "the normalised spellings of the entities of",
                    "",
                ),
                "primary_key": [VECTOR_COLUMNS[0]],
                "embedding_index": self._index(f"{name}_{VERSION}", self._dimension),
                "features": features(self._feature, VECTOR_COLUMNS),
            },
        )

    def _sql(self, query: str) -> Any:
        try:
            return self._feature_store.sql(query, dataframe_type="pandas", online=True)
        except Exception as error:
            raise AliasesUnavailable(f"the alias feature group: {error}") from error

    def read(self, entity_type: EntityType) -> list[AliasRow]:
        if self._group(entity_type, create=False) is None:
            return []
        return self._select(entity_type, "")

    def _select(self, entity_type: EntityType, where: str) -> list[AliasRow]:
        """``where``'s rows of the type's alias feature group, which
        :meth:`_group` found."""
        table = f"{self._names[entity_type.term_id]}_{VERSION}"
        frame = self._sql(
            f"SELECT {', '.join(f'`{c}`' for c in COLUMNS)} FROM `{table}`{where}"
        )
        return [row_of(record) for record in _records(frame)]

    def _insert(self, group: Any, name: str, frame: Any) -> None:
        group.insert(
            frame,
            storage="online",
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
        name = group.name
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
                    vectors.name,
                    frame_of(records[start : start + BATCH], VECTOR_COLUMNS),
                )
        if personal:
            self.drop_vectors(entity_type, personal)
        return written

    def drop_vectors(self, entity_type: EntityType, values: Collection[str]) -> int:
        vectors = self._vectors(entity_type, create=False)
        return 0 if vectors is None else _remove(vectors, VECTOR_COLUMNS[:1], values)

    def vector_keys(self, entity_type: EntityType) -> set[str]:
        """As the protocol says, read from the vector database, which
        answers at most its result window of documents (OpenSearch's
        ``index.max_result_window``, 10,000 unless the cluster sets it)."""
        vectors = self._vectors(entity_type, create=False)
        return set() if vectors is None else self._keys(vectors)

    @staticmethod
    def _keys(vectors: Any) -> set[str]:
        try:
            frame = vectors.read(online=True, dataframe_type="pandas")
        except Exception as error:
            raise AliasesUnavailable(f"{vectors.name}: {error}") from error
        if frame is None or not len(frame):
            return set()
        return {str(value) for value in frame[VECTOR_COLUMNS[0]]}

    def delete(self, entity_type: EntityType, keys: Collection[AliasKey]) -> int:
        group = self._group(entity_type, create=False)
        return 0 if group is None else _remove(group, KEY, keys)

    def stored(self) -> dict[str, str]:
        """As the protocol says, from one listing of the feature store: the
        alias feature groups whose description names this system as their
        owner, the Term's key in the name and the id in the description
        agreeing, and those made before descriptions named an owner whose
        description says ``of ontology system <stem>:``. A system whose stem
        begins another's never takes the other's groups for its own."""
        earlier = f"of ontology system {self._prefix}:"
        found: dict[str, str] = {}
        for group in self._listed():
            key = _term_key_of(group.name, self._prefix)
            if key is None:
                continue
            description = getattr(group, "description", None) or ""
            owner = owner_of(description)
            if owner is None:
                if earlier not in description:
                    continue
            elif owner[0] != self._system or term_key(owner[1]) != key:
                continue
            found[key] = group.name
            self._groups.setdefault(group.name, group)
        return found

    def clear(self, key: str) -> int:
        """As the protocol says: the embeddings are every one the vector
        feature group has, whether a row has its form or not."""
        name = self.stored().get(key)
        if name is None:
            return 0
        group = self._groups[name]
        rows = [
            row_of(record)
            for record in _records(
                self._sql(
                    f"SELECT {', '.join(f'`{c}`' for c in COLUMNS)} "
                    f"FROM `{name}_{VERSION}`"
                )
            )
        ]
        vectors = self._get(vectors_of(name))
        if vectors is not None:
            keys = self._keys(vectors)
            if keys:
                _remove(vectors, VECTOR_COLUMNS[:1], keys)
        if rows:
            _remove(group, KEY, [row.key for row in rows])
        self._mark(group, False)
        return len(rows)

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
        table = f"`{self._names[entity_type.term_id]}_{VERSION}`"
        page = _records(
            self._sql(
                "SELECT `canonical_id` FROM ("
                "SELECT `canonical_id`, LOWER(MAX(`canonical_name`)) AS `name` "
                f"FROM {table} GROUP BY `canonical_id`) AS `entities` "
                f"ORDER BY `name`, `canonical_id` LIMIT {int(limit)} OFFSET {int(skip)}"
            )
        )
        counted = _records(
            self._sql(
                f"SELECT COUNT(DISTINCT `canonical_id`) AS `entities` FROM {table}"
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
        if group is not None:
            self._mark(group, personal)

    def _mark(self, group: Any, personal: bool) -> None:
        if self._marks is None:
            from auto_ontology.hopsworks.mounting import StoredMarks

            self._marks = StoredMarks()
        mount = Mount(group.name, group.version, False, {})
        ours = self._marks.ours(mount)
        now = mark_pii(group, personal, ours)
        if now != ours:
            self._marks.record(mount, now)
