# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The vectors store behind one handle.

A handle is what runs Cypher on one open vectors store: a writer's candidate
(:class:`~auto_ontology.store.writer.Writer`), a write of a service
(:class:`~auto_ontology.store.serving.Write`), or a read-only snapshot
(:class:`~auto_ontology.store.serving.Snapshot`,
:class:`~auto_ontology.store.serving.Reading`). :class:`VectorsStore` keeps,
beside it, an exact index of the store's vectors in this process's memory,
built at the first search and kept in step by every write made through the
same object. A write made through another object or another handle is not
seen by the index: one :class:`VectorsStore` per open store.

A search is exact: every vector the filters admit is scored, the filters are
applied before the top results are taken, and the distance is one minus the
cosine, computed in double precision from the stored FLOAT32 values, as the
feature-group store computed it.
"""

from __future__ import annotations

import base64
import json
import threading
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import numpy as np

from auto_ontology.store.history import Head
from auto_ontology.vectors import schema
from auto_ontology.vectors.documents import COLLECTIONS, Document, EmbeddingSpace

Execute = Callable[[str, dict[str, Any] | None], list[dict[str, Any]]]

#: Vectors written, or read into the index, per statement.
BATCH = 500
_DTYPE = np.dtype("<f4")
#: Scores within this of the k-th best are scored again in double precision
#: before the top k are cut, so FLOAT32 rounding never decides a place.
_TIE_MARGIN = 1e-5


class VectorsError(RuntimeError):
    """The vectors store cannot do what was asked."""


class VectorsNotReadyError(VectorsError):
    """The store holds no vectors of the space asked for: it was never built,
    or built for another model, dimension or prefix mode, and has to be
    rebuilt before it is served."""


class DimensionError(VectorsError, ValueError):
    """A vector's length is not the store's dimension."""


class StaleGraphError(VectorsError):
    """The vectors were built for a newer generation of the graph than the one
    offered: vectors of an older graph never replace them."""


class ReadOnlyError(VectorsError):
    """A write through a handle that only reads."""


@dataclass(frozen=True)
class GraphPosition:
    """The graph checkpoint a store's vectors were built for."""

    checkpoint: str
    generation: int
    epoch: int

    @property
    def position(self) -> tuple[int, int]:
        return (self.epoch, self.generation)

    @classmethod
    def of(cls, head: Head) -> GraphPosition:
        return cls(head.id, head.generation, head.epoch)


@dataclass(frozen=True)
class State:
    """What the store as a whole says: ``None`` for what was never set."""

    space: EmbeddingSpace | None
    graph: GraphPosition | None


@dataclass(frozen=True)
class Stored:
    """One stored vector's document."""

    id: str
    collection: str
    label: str
    text: str
    metadata: dict[str, Any]
    fingerprint: str


@dataclass(frozen=True)
class Hit:
    id: str
    distance: float


def encode(vector: Sequence[float]) -> str:
    return base64.b64encode(np.asarray(vector, dtype=_DTYPE).tobytes()).decode("ascii")


def decode(text: str) -> np.ndarray:
    return np.frombuffer(base64.b64decode(text), dtype=_DTYPE)


def _filter_value(key: str, value: Any) -> Any:
    if value is None or key not in schema.STRING_FILTERS:
        return value
    return str(value)


def _norms(rows: np.ndarray) -> np.ndarray:
    """The length of each row, in double precision."""
    wide = rows.astype(np.float64)
    return np.sqrt(np.einsum("ij,ij->i", wide, wide))


class _Index:
    """The vectors of one store in memory, one slot each, with the filter
    values of every slot as codes. Not thread-safe: its store's lock guards it.
    """

    def __init__(self, dimension: int) -> None:
        self.dimension = dimension
        self.size = 0
        self.slots: dict[str, int] = {}
        self.ids: list[str | None] = []
        self._free: list[int] = []
        self.live = np.zeros(0, dtype=bool)
        self.matrix = np.zeros((0, dimension), dtype=_DTYPE)
        self.norms = np.zeros(0, dtype=np.float64)
        self._keys = ("collection", *schema.FILTERS)
        self.codes = {key: np.zeros(0, dtype=np.int32) for key in self._keys}
        self._vocab: dict[str, dict[Any, int]] = {key: {} for key in self._keys}

    @classmethod
    def loaded(
        cls, dimension: int, rows: list[dict[str, Any]], matrix: np.ndarray
    ) -> _Index:
        """An index of ``rows``, each with its id and filter values, whose
        vectors are the rows of ``matrix``, which it keeps, in the same
        order."""
        index = cls(dimension)
        count = len(rows)
        index.size = count
        index.ids = [row["id"] for row in rows]
        index.slots = {node_id: slot for slot, node_id in enumerate(index.ids)}
        index.live = np.ones(count, dtype=bool)
        index.matrix = matrix
        index.norms = np.empty(count, dtype=np.float64)
        for start in range(0, count, 4096):
            index.norms[start : start + 4096] = _norms(
                index.matrix[start : start + 4096]
            )
        for key in index._keys:
            index.codes[key] = np.fromiter(
                (index._code(key, _filter_value(key, row.get(key))) for row in rows),
                dtype=np.int32,
                count=count,
            )
        return index

    def _grow(self) -> None:
        capacity = max(1024, 2 * len(self.live))
        grown = capacity - len(self.live)
        self.live = np.concatenate([self.live, np.zeros(grown, dtype=bool)])
        self.norms = np.concatenate([self.norms, np.zeros(grown, dtype=np.float64)])
        self.matrix = np.concatenate(
            [self.matrix, np.zeros((grown, self.dimension), dtype=_DTYPE)]
        )
        for key in self._keys:
            self.codes[key] = np.concatenate(
                [self.codes[key], np.full(grown, -1, dtype=np.int32)]
            )

    def _code(self, key: str, value: Any) -> int:
        if value is None:
            return -1
        vocabulary = self._vocab[key]
        return vocabulary.setdefault(value, len(vocabulary))

    def put(self, node_id: str, vector: np.ndarray, values: Mapping[str, Any]) -> None:
        slot = self.slots.get(node_id)
        if slot is None:
            if self._free:
                slot = self._free.pop()
            else:
                if self.size == len(self.live):
                    self._grow()
                slot = self.size
                self.size += 1
                self.ids.append(None)
            self.slots[node_id] = slot
            self.ids[slot] = node_id
        self.live[slot] = True
        self.matrix[slot] = vector
        self.norms[slot] = _norms(vector[np.newaxis, :])[0]
        for key in self._keys:
            self.codes[key][slot] = self._code(key, _filter_value(key, values.get(key)))

    def remove(self, node_id: str) -> None:
        slot = self.slots.pop(node_id, None)
        if slot is not None:
            self.live[slot] = False
            self.ids[slot] = None
            self._free.append(slot)

    def mask(
        self,
        collection: str,
        where: Mapping[str, Any] | None,
        exclude: Collection[str],
    ) -> np.ndarray:
        n = self.size
        mask = self.live[:n].copy()
        for key, value in {"collection": collection, **(where or {})}.items():
            if key not in self.codes:
                raise ValueError(
                    f"cannot filter on {key!r}: a search filters on "
                    f"{', '.join(schema.FILTERS)}"
                )
            values = list(value) if isinstance(value, list | tuple | set) else [value]
            vocabulary = self._vocab[key]
            codes = [
                -1 if found is None else vocabulary.get(found, -2)
                for found in (_filter_value(key, one) for one in values)
            ]
            mask &= np.isin(self.codes[key][:n], codes)
        for node_id in exclude:
            slot = self.slots.get(node_id)
            if slot is not None:
                mask[slot] = False
        return mask

    def search(self, query: np.ndarray, top_k: int, mask: np.ndarray) -> list[Hit]:
        eligible = np.flatnonzero(mask)
        k = min(top_k, len(eligible))
        if k <= 0:
            return []
        query_norm = float(np.linalg.norm(query))
        if query_norm == 0.0:
            return sorted(
                (Hit(self.ids[slot], 1.0) for slot in eligible), key=lambda h: h.id
            )[:k]
        query32 = query.astype(_DTYPE)
        # A product over every row reads the matrix in place; a few eligible
        # rows are cheaper copied out first.
        if len(eligible) * 4 < self.size:
            products = self.matrix[eligible] @ query32
        else:
            products = (self.matrix[: self.size] @ query32)[eligible]
        with np.errstate(divide="ignore", invalid="ignore"):
            scores = products / (self.norms[eligible] * query_norm)
        scores = np.nan_to_num(scores, nan=0.0, posinf=0.0, neginf=0.0)
        kth = np.partition(scores, len(scores) - k)[len(scores) - k]
        close = eligible[scores >= kth - _TIE_MARGIN]
        norms = self.norms[close] * query_norm
        with np.errstate(divide="ignore", invalid="ignore"):
            cosines = (self.matrix[close].astype(np.float64) @ query) / norms
        distances = np.where(norms > 0, 1.0 - cosines, 1.0)
        hits = [
            Hit(self.ids[slot], float(distance))
            for slot, distance in zip(close, distances, strict=True)
        ]
        hits.sort(key=lambda hit: (hit.distance, hit.id))
        return hits[:k]


class SharedLock:
    """Held by many at once on its shared side, or by one on its exclusive
    side."""

    def __init__(self) -> None:
        self._changed = threading.Condition()
        self._sharing = 0
        self._exclusive = False

    @contextmanager
    def shared(self) -> Iterator[None]:
        with self._changed:
            while self._exclusive:
                self._changed.wait()
            self._sharing += 1
        try:
            yield
        finally:
            with self._changed:
                self._sharing -= 1
                self._changed.notify_all()

    @contextmanager
    def exclusive(self) -> Iterator[None]:
        with self._changed:
            while self._exclusive or self._sharing:
                self._changed.wait()
            self._exclusive = True
        try:
            yield
        finally:
            with self._changed:
                self._exclusive = False
                self._changed.notify_all()


class VectorsStore:
    """The vectors store behind ``read`` and ``write``, two ways of running
    one Cypher statement on the same open store; ``write`` is ``None`` for a
    handle that only reads, whose writes raise :class:`ReadOnlyError`.

    Any thread may call it. Searches run at the same time as each other, and
    wait for a write's change of the index, which waits for them. A write is
    one statement per batch of :data:`BATCH`: outside a transaction of the
    handle, a failure leaves the batches before it written. Model calls never
    happen here.
    """

    def __init__(self, read: Execute, write: Execute | None = None) -> None:
        self._read = read
        self._write = write
        #: Guards ``_index`` and ``_state``; never held across a search.
        self._lock = threading.Lock()
        #: Shared by searches, which run at once, exclusive to a write of the
        #: index's contents. Taken after ``_lock``.
        self._contents = SharedLock()
        self._index: _Index | None = None
        self._state: State | None = None

    @classmethod
    def on(cls, handle: Any) -> VectorsStore:
        """The store behind a :class:`~auto_ontology.store.writer.Writer`
        (``execute``), a :class:`~auto_ontology.store.serving.Write`
        (``read`` and ``write``) or a read-only snapshot (``read``)."""
        if hasattr(handle, "execute"):
            return cls(handle.execute, handle.execute)
        return cls(handle.read, getattr(handle, "write", None))

    def _writing(self) -> Execute:
        if self._write is None:
            raise ReadOnlyError("this vectors store was opened to read")
        return self._write

    def forget(self) -> None:
        """Drop what this object read from the store: for a handle whose
        store changed under it, a writer's candidate after
        :meth:`~auto_ontology.store.writer.Writer.reset`."""
        with self._lock:
            self._index = None
            self._state = None

    # -- the store as a whole -------------------------------------------------

    def state(self) -> State:
        """The space and the graph checkpoint the store's vectors are of."""
        with self._lock:
            if self._state is None:
                self._state = self._read_state()
            return self._state

    def _read_state(self) -> State:
        found = self._read(
            f"MATCH (s:{schema.STORE_NODE} {{id: $id}})\n"
            "RETURN s.model AS model, s.dimension AS dimension, s.prefix AS prefix,\n"
            "  s.graph_checkpoint AS checkpoint, s.graph_generation AS generation,\n"
            "  s.graph_epoch AS epoch",
            {"id": schema.STORE_ID},
        )
        row = found[0] if found else {}
        space = None
        if row.get("dimension") is not None:
            space = EmbeddingSpace(
                row["model"] or "", int(row["dimension"]), bool(row["prefix"])
            )
        graph = None
        if row.get("checkpoint") is not None:
            graph = GraphPosition(
                row["checkpoint"], int(row["generation"]), int(row["epoch"])
            )
        return State(space, graph)

    def prepare(self, space: EmbeddingSpace) -> bool:
        """Make ``space`` the store's space, applying the schema's missing
        steps first. A store of another space, or of none, is emptied and its
        graph checkpoint forgotten: its vectors can never be compared with
        vectors of ``space``. Returns whether it was emptied.

        Call it outside a transaction of the handle, and before the first
        :meth:`put`.
        """
        write = self._writing()
        schema.migrate(write)
        if self.state().space == space:
            return False
        with self._lock:
            while write(
                f"MATCH (n:{schema.VECTOR}) WITH n LIMIT {BATCH * 10}\n"
                "DETACH DELETE n RETURN count(*) AS deleted",
                None,
            )[0]["deleted"]:
                pass
            write(
                f"MERGE (s:{schema.STORE_NODE} {{id: $id}})\n"
                "SET s.model = $model, s.dimension = $dimension, s.prefix = $prefix,\n"
                "  s.graph_checkpoint = null, s.graph_generation = null,\n"
                "  s.graph_epoch = null",
                {
                    "id": schema.STORE_ID,
                    "model": space.model,
                    "dimension": space.dimension,
                    "prefix": space.prefix,
                },
            )
            self._index = None
            self._state = State(space, None)
        return True

    def check_graph(self, head: Head) -> None:
        """Raise :class:`StaleGraphError` when the store was built for a
        newer generation of the graph than ``head``."""
        built = self.state().graph
        if built is not None and built.position > (head.epoch, head.generation):
            raise StaleGraphError(
                f"the vectors were built for graph generation {built.generation} "
                f"(epoch {built.epoch}), newer than generation {head.generation} "
                f"(epoch {head.epoch})"
            )

    def built_for(self, head: Head) -> None:
        """Record that the store's vectors are those of the graph checkpoint
        ``head`` names. Raises :class:`StaleGraphError` as
        :meth:`check_graph` does."""
        self.check_graph(head)
        self._writing()(
            f"MERGE (s:{schema.STORE_NODE} {{id: $id}})\n"
            "SET s.graph_checkpoint = $checkpoint, s.graph_generation = $generation,\n"
            "  s.graph_epoch = $epoch",
            {
                "id": schema.STORE_ID,
                "checkpoint": head.id,
                "generation": head.generation,
                "epoch": head.epoch,
            },
        )
        with self._lock:
            if self._state is not None:
                self._state = State(self._state.space, GraphPosition.of(head))

    # -- vectors ------------------------------------------------------------

    def fingerprints(
        self, *, ids: Collection[str] | None = None
    ) -> dict[str, tuple[str, str]]:
        """``{id: (label, fingerprint)}`` of every vector, or of those of
        ``ids`` that exist."""
        statement = (
            f"MATCH (n:{schema.VECTOR})\n{{where}}"
            "RETURN n.id AS id, n.label AS label, n.fingerprint AS fingerprint"
        )
        if ids is None:
            rows = self._read(statement.format(where=""), None)
        else:
            wanted = sorted(set(ids))
            rows = []
            for start in range(0, len(wanted), BATCH):
                rows.extend(
                    self._read(
                        statement.format(where="WHERE n.id IN $ids\n"),
                        {"ids": wanted[start : start + BATCH]},
                    )
                )
        return {row["id"]: (row["label"], row["fingerprint"]) for row in rows}

    def put(self, embedded: Iterable[tuple[Document, Sequence[float]]]) -> int:
        """Write each document with its vector, replacing what the store held
        under its id; returns how many.

        Raises :class:`VectorsNotReadyError` before :meth:`prepare`, and
        :class:`DimensionError`, before anything is written, for a vector of
        another length than the store's dimension, or one that is not finite.
        """
        space = self.state().space
        if space is None:
            raise VectorsNotReadyError("the vectors store has no embedding space yet")
        checked: list[tuple[Document, np.ndarray]] = []
        for made, vector in embedded:
            if made.collection not in COLLECTIONS:
                raise ValueError(f"no collection {made.collection!r} in the store")
            array = np.asarray(vector, dtype=_DTYPE)
            if array.shape != (space.dimension,) or not np.isfinite(array).all():
                raise DimensionError(
                    f"the vector of {made.id} has shape {array.shape}, the store "
                    f"holds vectors of {space.dimension} finite values"
                )
            checked.append((made, array))
        write = self._writing()
        for start in range(0, len(checked), BATCH):
            batch = checked[start : start + BATCH]
            write(
                f"UNWIND $rows AS row\nMERGE (n:{schema.VECTOR} {{id: row.id}})\n"
                "SET n = row",
                {"rows": [_properties(made, array, space) for made, array in batch]},
            )
            with self._lock, self._contents.exclusive():
                if self._index is not None:
                    for made, array in batch:
                        self._index.put(made.id, array, _values(made))
        return len(checked)

    def remove(self, ids: Iterable[str]) -> list[str]:
        """Delete the vectors of ``ids``; returns the ids that had one."""
        write = self._writing()
        removed: list[str] = []
        wanted = sorted(set(ids))
        for start in range(0, len(wanted), BATCH):
            removed.extend(
                row["id"]
                for row in write(
                    f"MATCH (n:{schema.VECTOR}) WHERE n.id IN $ids\n"
                    "WITH n, n.id AS id DELETE n RETURN id",
                    {"ids": wanted[start : start + BATCH]},
                )
            )
        with self._lock, self._contents.exclusive():
            if self._index is not None:
                for node_id in removed:
                    self._index.remove(node_id)
        return removed

    def ids(
        self,
        collection: str,
        *,
        database_name: str | None = None,
        labels: Collection[str] | None = None,
    ) -> list[str]:
        """The ids of the collection's vectors, of one database's and of some
        labels' only when given."""
        conditions = ["n.collection = $collection"]
        if database_name is not None:
            conditions.append("n.database_name = $database_name")
        if labels:
            conditions.append("n.label IN $labels")
        return [
            row["id"]
            for row in self._read(
                f"MATCH (n:{schema.VECTOR}) WHERE {' AND '.join(conditions)}\n"
                "RETURN n.id AS id ORDER BY id",
                {
                    "collection": collection,
                    "database_name": database_name,
                    "labels": sorted(labels or ()),
                },
            )
        ]

    def stored(self, ids: Iterable[str]) -> dict[str, Stored]:
        """The documents of the vectors of ``ids`` that exist, by id."""
        found: dict[str, Stored] = {}
        wanted = sorted(set(ids))
        for start in range(0, len(wanted), BATCH):
            for row in self._read(
                f"MATCH (n:{schema.VECTOR}) WHERE n.id IN $ids\n"
                "RETURN n.id AS id, n.collection AS collection, n.label AS label,\n"
                "  n.text AS text, n.metadata AS metadata,\n"
                "  n.fingerprint AS fingerprint",
                {"ids": wanted[start : start + BATCH]},
            ):
                found[row["id"]] = Stored(
                    row["id"],
                    row["collection"],
                    row["label"],
                    row["text"],
                    json.loads(row["metadata"]),
                    row["fingerprint"],
                )
        return found

    def vectors(self, ids: Iterable[str]) -> dict[str, np.ndarray]:
        """The stored vectors of ``ids`` that exist, by id."""
        found: dict[str, np.ndarray] = {}
        wanted = sorted(set(ids))
        for start in range(0, len(wanted), BATCH):
            for row in self._read(
                f"MATCH (n:{schema.VECTOR}) WHERE n.id IN $ids\n"
                "RETURN n.id AS id, n.embedding AS embedding",
                {"ids": wanted[start : start + BATCH]},
            ):
                found[row["id"]] = decode(row["embedding"])
        return found

    def search(
        self,
        collection: str,
        vector: Sequence[float],
        top_k: int,
        where: Mapping[str, Any] | None = None,
        *,
        exclude: Collection[str] = (),
    ) -> list[Hit]:
        """The ``top_k`` vectors of ``collection`` nearest ``vector`` among
        those ``where`` admits and ``exclude`` does not name, nearest first,
        ties by id.

        ``where`` maps a key of :data:`~auto_ontology.vectors.schema.FILTERS`
        to a value, or to a list, tuple or set of alternatives; ``None``
        matches an absent value. Values of the string keys compare as
        strings. Raises ``ValueError`` for another key,
        :class:`VectorsNotReadyError` for a store without a space, and
        :class:`DimensionError` for a query of another length. The first
        search of the object reads every vector of the store into memory.
        """
        space = self.state().space
        if space is None:
            raise VectorsNotReadyError("the vectors store has no embedding space yet")
        query = np.asarray(vector, dtype=np.float64)
        if query.shape != (space.dimension,):
            raise DimensionError(
                f"a query of shape {query.shape} against vectors of "
                f"{space.dimension} dimensions"
            )
        with self._lock:
            index = self._loaded(space)
        with self._contents.shared():
            mask = index.mask(collection, where, exclude)
            return index.search(query, top_k, mask)

    def search_documents(
        self,
        space: EmbeddingSpace,
        collection: str,
        vector: Sequence[float],
        top_k: int,
        where: Mapping[str, Any] | None = None,
        *,
        exclude: Collection[str] = (),
    ) -> list[tuple[Hit, Stored]]:
        """:meth:`search`, each hit with its stored document, for a caller
        that embeds in ``space``.

        Raises :class:`VectorsNotReadyError` when the store is not of
        ``space``, and what :meth:`search` raises.
        """
        if self.state().space != space:
            raise VectorsNotReadyError(
                f"the vectors are not of {space}: they are rebuilt before they "
                "are served"
            )
        hits = self.search(collection, vector, top_k, where, exclude=exclude)
        stored = self.stored(hit.id for hit in hits)
        return [(hit, stored[hit.id]) for hit in hits if hit.id in stored]

    def _loaded(self, space: EmbeddingSpace) -> _Index:
        if self._index is not None and self._index.dimension == space.dimension:
            return self._index
        ids = [
            row["id"]
            for row in self._read(f"MATCH (n:{schema.VECTOR}) RETURN n.id AS id", None)
        ]
        rows: list[dict[str, Any]] = []
        matrix = np.empty((len(ids), space.dimension), dtype=_DTYPE)
        for start in range(0, len(ids), BATCH * 4):
            for row in self._read(
                f"MATCH (n:{schema.VECTOR}) WHERE n.id IN $ids\n"
                "RETURN n.id AS id, n.collection AS collection, "
                + ", ".join(f"n.{key} AS {key}" for key in schema.FILTERS)
                + ", n.embedding AS embedding",
                {"ids": ids[start : start + BATCH * 4]},
            ):
                vector = decode(row.pop("embedding"))
                if vector.shape == (space.dimension,) and len(rows) < len(ids):
                    matrix[len(rows)] = vector
                    rows.append(row)
        self._index = _Index.loaded(space.dimension, rows, matrix[: len(rows)])
        return self._index


def _values(made: Document) -> dict[str, Any]:
    """The filter values of ``made`` as the store keeps them."""
    values = {key: _filter_value(key, made.metadata.get(key)) for key in schema.FILTERS}
    unique = values["is_unique"]
    values["is_unique"] = None if unique is None else bool(unique)
    values["collection"] = made.collection
    return values


def _properties(made: Document, vector: np.ndarray, space: EmbeddingSpace) -> dict:
    properties = _values(made)
    properties.update(
        id=made.id,
        label=made.kind,
        text=made.text,
        metadata=json.dumps(made.metadata, default=str, ensure_ascii=False),
        fingerprint=made.fingerprint(space),
        embedding=encode(vector),
    )
    return {key: value for key, value in properties.items() if value is not None}
