# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The vector seam on the ontology's vectors store (plan D17).

:class:`RelateVDB` is one collection, ``data_objects_layer`` or
``semantic_layer``, of a :class:`~auto_ontology.vectors.store.VectorsStore`,
with the methods and the contract of the feature-group store
(:class:`~auto_ontology.vdb.feature_group.FeatureGroupVDB`):

  - ``retrieval`` applies ``where`` before it takes the top results, a list
    value being alternatives, and returns ``{"text", "metadata",
    "_distance"}`` hits nearest first, ``_distance`` one minus the cosine;
  - ``metadata_filter_format`` is ``"dict"``, a flat ``{key: value |
    [values]}`` over :data:`~auto_ontology.vectors.schema.FILTERS`;
  - a write replaces the vector stored under the record's id;
  - the ``delete_*`` methods remove vectors and say what they removed.

Beyond it, a search serves only vectors that are current in the caller's
graph: a hit counts when its fingerprint is the one its object has in the
graph bound to the calling context, and the search widens past the hits that
fail until it has ``top_k`` or the collection runs out. The hits are a
:class:`Hits`, which says how many were dropped and whether that cut the
result short. A store of another embedding space is not served at all
(:class:`~auto_ontology.vectors.store.VectorsNotReadyError`).

The transcript collections are not in the store: the conversation tier is
not ported (plan D30).
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Sequence
from typing import Any

from auto_ontology.vectors import render
from auto_ontology.vectors.documents import (
    COLLECTIONS,
    Document,
    EmbeddingSpace,
    document,
)
from auto_ontology.vectors.store import VectorsNotReadyError, VectorsStore

logger = logging.getLogger(__name__)


class Hits(list):
    """The hits of one query, nearest first."""

    def __init__(
        self, hits: Iterable[dict[str, Any]] = (), *, dropped: int = 0, short: bool
    ) -> None:
        super().__init__(hits)
        #: Hits whose vector was stale in the caller's graph and that would
        #: otherwise have been served, left out.
        self.dropped = dropped
        #: Whether leaving them out left fewer hits than asked for.
        self.cut_short = short


def _flatten(records: Iterable[Any]) -> Iterable[dict[str, Any]]:
    for record in records or ():
        if isinstance(record, list):
            yield from _flatten(record)
        elif isinstance(record, dict):
            yield record


class RelateVDB:
    """One collection of the vectors store behind ``vectors``, of vectors in
    ``space``.

    ``database_name`` with ``reset`` deletes that database's vectors of the
    collection first, as the feature-group store did before an ingest.
    ``check`` turns off the search's check against the caller's graph, for a
    caller with no graph bound; every other caller keeps it. Any thread may
    call it; a search with ``check`` reads the graph bound to the calling
    thread's context.
    """

    metadata_filter_format = "dict"

    def __init__(
        self,
        vectors: VectorsStore,
        *,
        collection_name: str,
        space: EmbeddingSpace,
        database_name: str | None = None,
        reset: bool = False,
        check: bool = True,
    ) -> None:
        if collection_name not in COLLECTIONS:
            raise ValueError(
                f"the vectors store holds {', '.join(COLLECTIONS)}, "
                f"not {collection_name!r}"
            )
        self.collection_name = collection_name
        self.database_name = database_name
        self.dimension = space.dimension
        self.vectors = vectors
        self.space = space
        self._check = check
        if database_name and reset:
            deleted = self.delete_by_database(database_name)
            logger.info(
                "Deleted %d vectors of database %s", len(deleted), database_name
            )

    def _document(self, row: dict[str, Any]) -> Document | None:
        label = str((row.get("metadata") or {}).get("label") or "")
        return document(
            row, collection=self.collection_name, renderer=render.version(label)
        )

    def create_index(self, **_: Any) -> str:
        """Nothing to create: the store's schema is the vectors lineage's."""
        return self.collection_name

    def write_to_index(
        self, records: list, batch_size: int = 500, *, upsert: bool = False, **_: Any
    ) -> int:
        """Write the records' vectors, replacing what is stored under each
        id; returns how many. Records without an id, text or embedding are
        skipped. Always an upsert, whatever ``upsert`` says.

        The vector is stored with the fingerprint of the record as given:
        when the record is not what the object's renderer makes of the graph,
        a search drops it and the next reconciliation replaces it. Raises
        :class:`~auto_ontology.vectors.store.DimensionError` for a vector of
        another dimension, before anything is written.
        """
        pairs = []
        for record in _flatten(records):
            metadata = record.get("metadata") or {}
            vector = metadata.get("embedding")
            text = (
                record.get("text") or record.get("content") or metadata.get("content")
            )
            if not vector or not text:
                continue
            made = self._document({**record, "text": text})
            if made is not None:
                pairs.append((made, vector))
        return self.vectors.put(pairs)

    def run(self, records: list, *, upsert: bool = False) -> int:
        return self.write_to_index(records, upsert=upsert)

    def split_changed(
        self, rows: list[dict[str, Any]]
    ) -> tuple[list[dict[str, Any]], list[str]]:
        """``(rows to embed, ids of every row)``: a row is unchanged when the
        store holds its id with the fingerprint the row has now. Rows without
        an id or text are dropped."""
        documents = [
            (row, made) for row in rows if (made := self._document(row)) is not None
        ]
        stored = self.vectors.fingerprints(ids=[made.id for _, made in documents])
        changed = [
            row
            for row, made in documents
            if stored.get(made.id, (None, None))[1] != made.fingerprint(self.space)
        ]
        return changed, [made.id for _, made in documents]

    def delete_missing(
        self,
        database_name: str,
        keep: Iterable[str],
        labels: Sequence[str] | None = None,
    ) -> int:
        """Remove the collection's vectors of ``database_name`` whose ids are
        not in ``keep``, only of ``labels`` when given; returns how many."""
        kept = {str(node_id) for node_id in keep}
        stale = [
            node_id
            for node_id in self.vectors.ids(
                self.collection_name, database_name=database_name, labels=labels
            )
            if node_id not in kept
        ]
        return len(self.vectors.remove(stale))

    def delete_by_database(self, database_name: str) -> list[str]:
        """Remove the collection's vectors of ``database_name``; returns
        their ids."""
        return self.vectors.remove(
            self.vectors.ids(self.collection_name, database_name=database_name)
        )

    def delete_all(self) -> int:
        """Remove every vector of the collection; returns how many."""
        return len(self.vectors.remove(self.vectors.ids(self.collection_name)))

    def delete_by_id(self, node_id: str) -> int:
        """Remove the vector of ``node_id`` if the collection holds it;
        returns 1 or 0."""
        stored = self.vectors.stored([str(node_id)]).get(str(node_id))
        if stored is None or stored.collection != self.collection_name:
            return 0
        return len(self.vectors.remove([str(node_id)]))

    def delete_by_conversation(self, database_name: str, conversation_id: str) -> int:
        """Nothing: no transcript is in the store. Returns 0."""
        return 0

    def ids_with_content_containing(
        self, node_ids: list[str], fragment: str
    ) -> list[str]:
        """Those of ``node_ids`` the collection holds a vector of whose text
        holds ``fragment`` literally, in the order given."""
        stored = self.vectors.stored(str(node_id) for node_id in node_ids)
        return [
            node_id
            for node_id in dict.fromkeys(str(node_id) for node_id in node_ids)
            if node_id in stored
            and stored[node_id].collection == self.collection_name
            and fragment in stored[node_id].text
        ]

    def retrieval(self, queries: list, top_k: int = 10, **kwargs: Any) -> list[Hits]:
        """The ``top_k`` nearest hits of each query vector among those
        ``kwargs["where"]`` admits, as :class:`Hits`: none for a ``top_k``
        of 0 or less.

        Raises :class:`~auto_ontology.vectors.store.VectorsNotReadyError` when
        the store is not of this adapter's space, ``ValueError`` for a filter
        key the store does not keep, and, with ``check``, what reading the
        bound graph raises:
        :class:`~auto_ontology.store.context.GraphNotBoundError` without one.
        """
        if self.vectors.state().space != self.space:
            raise VectorsNotReadyError(
                f"the {self.collection_name} vectors are not of {self.space}: "
                "they are rebuilt before they are served"
            )
        where = kwargs.get("where")
        return [self._search(query, top_k, where) for query in queries]

    def _search(
        self, query: Sequence[float], top_k: int, where: dict[str, Any] | None
    ) -> Hits:
        if top_k <= 0:
            return Hits(short=False)
        # Stale hits by distance, and the window, which doubles while the
        # nearest hits are stale, so a search after many changes takes a few
        # rounds and not one per stale hit.
        dropped: dict[str, float] = {}
        window = top_k
        while True:
            hits = self.vectors.search(
                self.collection_name, query, window, where, exclude=dropped
            )
            stored = self.vectors.stored(hit.id for hit in hits)
            stale = self._stale(stored) if self._check else set()
            served = [hit for hit in hits if hit.id in stored and hit.id not in stale]
            dropped |= {hit.id: hit.distance for hit in hits if hit.id in stale}
            if len(served) >= top_k or len(hits) < window:
                served = served[:top_k]
                reach = served[-1].distance if len(served) == top_k else float("inf")
                passed = sum(1 for distance in dropped.values() if distance <= reach)
                return Hits(
                    (
                        {
                            "text": stored[hit.id].text,
                            "metadata": dict(stored[hit.id].metadata),
                            "_distance": hit.distance,
                        }
                        for hit in served
                    ),
                    dropped=passed,
                    short=bool(passed) and len(served) < top_k,
                )
            window *= 2

    def _stale(self, stored: dict[str, Any]) -> set[str]:
        """The ids among ``stored`` whose fingerprint is not the one their
        object has in the bound graph, or whose object it does not have."""
        by_kind: dict[str, list[str]] = {}
        for node_id, found in stored.items():
            by_kind.setdefault(found.label, []).append(node_id)
        current = render.fingerprints(
            {kind: ids for kind, ids in by_kind.items() if kind in render.RENDERERS},
            self.space,
        )
        return {
            node_id
            for node_id, found in stored.items()
            if current.get(node_id) != found.fingerprint
        }

    def close(self) -> None:
        """Nothing to release: the store's handle belongs to its opener."""
