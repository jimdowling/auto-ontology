# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bringing the vectors store up to date with the bound graph.

:func:`reconcile` is the safety net and the rebuild path: it renders every
object of the graph, embeds what has no vector of its current fingerprint,
and deletes the vectors of objects that are gone. :func:`refresh` does the
same for named objects, for a writer that has just written them.

Both read the graph bound to the calling context and call the model on the
calling thread, never on the store's owner thread: so neither may run inside
a transaction of the vectors store's handle, nor as work handed to its owner
thread.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass

from auto_ontology.store.history import Head
from auto_ontology.utils.embedding import EmbedParams, embed_texts, get_embed_params
from auto_ontology.vectors import render
from auto_ontology.vectors.documents import Document, EmbeddingSpace
from auto_ontology.vectors.store import (
    DimensionError,
    VectorsNotReadyError,
    VectorsStore,
)

logger = logging.getLogger(__name__)

#: Texts to vectors, one per text and in order; ``None`` for a text that did
#: not embed. Raises when the whole call failed.
Embedder = Callable[[list[str]], Sequence[Sequence[float] | None]]

#: Texts per call of the embedder: one wave of 32 requests of 32 texts
#: (:func:`auto_ontology.utils.embedding.embed_chunk_size`).
EMBED_BATCH = 1024


@dataclass(frozen=True)
class Reconciled:
    """What one pass did."""

    #: Objects with a document in the graph.
    rendered: int
    #: Of those, the ones whose vector was current already.
    unchanged: int
    embedded: int
    #: Objects whose embedding failed: they keep the vector they had, which a
    #: search drops as stale, or stay without one.
    failed: int
    #: Vectors deleted because their object is gone or has no document.
    deleted: int
    #: Whether the store's space was changed, which emptied it first.
    emptied: bool = False


def passages(space: EmbeddingSpace, params: EmbedParams | None = None) -> Embedder:
    """An :data:`Embedder` that embeds passages at the configured endpoint
    (:func:`auto_ontology.utils.embedding.embed_texts`), with ``params`` or
    the process's. A vector of another length than ``space``'s dimension
    raises :class:`~auto_ontology.vectors.store.DimensionError` at once."""
    resolved = params or get_embed_params()

    def embed(texts: list[str]) -> list[Sequence[float] | None]:
        vectors = embed_texts(texts, resolved, "passage")
        for vector in vectors:
            if vector is not None and len(vector) != space.dimension:
                raise DimensionError(
                    f"the model answered {len(vector)} dimensions, the vectors "
                    f"store holds {space.dimension}"
                )
        return vectors

    return embed


def _embed_changed(
    vectors: VectorsStore,
    embed: Embedder,
    changed: list[Document],
    batch: int,
) -> tuple[int, list[str]]:
    """``(vectors written, ids of the documents that did not embed)``."""
    embedded = 0
    failed: list[str] = []
    for start in range(0, len(changed), batch):
        documents = changed[start : start + batch]
        try:
            found = list(embed([made.text for made in documents]))
            if len(found) != len(documents):
                raise RuntimeError(
                    f"the embedder answered {len(found)} vectors for "
                    f"{len(documents)} texts"
                )
        except DimensionError:
            raise
        except Exception:
            logger.exception(
                "Embedding %d documents failed; they keep their stale vectors",
                len(documents),
            )
            failed.extend(made.id for made in documents)
            continue
        pairs = [
            (made, vector)
            for made, vector in zip(documents, found, strict=True)
            if vector is not None
        ]
        failed.extend(
            made.id
            for made, vector in zip(documents, found, strict=True)
            if vector is None
        )
        embedded += vectors.put(pairs)
    return embedded, failed


def reconcile(
    vectors: VectorsStore,
    embed: Embedder,
    space: EmbeddingSpace,
    *,
    graph: Head | None = None,
    kinds: Sequence[str] = render.KINDS,
    batch: int = EMBED_BATCH,
) -> Reconciled:
    """Make the store hold, for every object of ``kinds`` in the bound graph,
    a vector of its current fingerprint, and nothing else of those kinds.

    ``graph`` is the generation the bound graph is: refused with
    :class:`~auto_ontology.vectors.store.StaleGraphError` before anything is
    written when the store was built for a newer one, and recorded as what the
    store is built for when every object embedded. A store of another space
    is emptied first (:meth:`VectorsStore.prepare`).

    An embedding call that fails leaves its documents as they were and the
    pass goes on: :attr:`Reconciled.failed` counts them, and the graph is then
    not recorded. Raises what the graph raises, and
    :class:`~auto_ontology.vectors.store.DimensionError` for a vector of
    another length, after the batches before it were written.
    """
    if graph is not None:
        vectors.check_graph(graph)
    emptied = vectors.prepare(space)
    documents = render.documents(kinds)
    stored = {
        node_id: fingerprint
        for node_id, (label, fingerprint) in vectors.fingerprints().items()
        if label in kinds
    }
    changed = [
        made for made in documents if stored.get(made.id) != made.fingerprint(space)
    ]
    embedded, failed = _embed_changed(vectors, embed, changed, batch)
    current = {made.id for made in documents}
    deleted = vectors.remove(node_id for node_id in stored if node_id not in current)
    if graph is not None and not failed:
        vectors.built_for(graph)
    result = Reconciled(
        rendered=len(documents),
        unchanged=len(documents) - len(changed),
        embedded=embedded,
        failed=len(failed),
        deleted=len(deleted),
        emptied=emptied,
    )
    logger.info("Reconciled the vectors: %s", result)
    return result


def refresh(
    vectors: VectorsStore,
    embed: Embedder,
    space: EmbeddingSpace,
    ids: Mapping[str, Collection[str]],
    *,
    batch: int = EMBED_BATCH,
    drop_failed: bool = False,
) -> Reconciled:
    """:func:`reconcile` for the objects listed per kind in ``ids`` only:
    what a writer calls for the objects it has just written. A listed object
    that is gone, or has no document any more, loses its vector, and with
    ``drop_failed`` so does one whose document did not embed, where it
    otherwise keeps its stale vector: for a document that no longer may say
    what its stale vector's text says.

    Only the objects listed are rendered. A write that changes what another
    object's document reads (a Term's name or synonyms its attributes and
    SqlAttributes show, a column's description its table shows) lists that
    object too; what it misses a search drops as stale until the next
    :func:`reconcile`.

    The store must have ``space`` already (:meth:`VectorsStore.prepare`):
    raises :class:`~auto_ontology.vectors.store.VectorsNotReadyError`
    otherwise, since emptying a store is a rebuild and not a refresh.
    """
    if vectors.state().space != space:
        raise VectorsNotReadyError(
            "the vectors store is not of the space asked for: reconcile it first"
        )
    documents = render.documents(list(ids), ids)
    listed = {node_id for kind_ids in ids.values() for node_id in kind_ids}
    stored = {
        node_id: fingerprint
        for node_id, (_, fingerprint) in vectors.fingerprints(ids=listed).items()
    }
    changed = [
        made for made in documents if stored.get(made.id) != made.fingerprint(space)
    ]
    embedded, failed = _embed_changed(vectors, embed, changed, batch)
    current = {made.id for made in documents} - set(failed if drop_failed else ())
    deleted = vectors.remove(node_id for node_id in stored if node_id not in current)
    return Reconciled(
        rendered=len(documents),
        unchanged=len(documents) - len(changed),
        embedded=embedded,
        failed=len(failed),
        deleted=len(deleted),
    )
