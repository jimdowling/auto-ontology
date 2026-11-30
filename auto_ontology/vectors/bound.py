# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The vectors of the calling context, and what a writer does with them.

The vectors travel with the graph binding
(:func:`auto_ontology.store.context.vectors`): a job binds its own vectors
candidate (:class:`LocalVectors`), the app its vectors service
(:class:`~auto_ontology.vectors.serving.VectorsService`), a chat worker a
client of the app's (:class:`~auto_ontology.vectors.remote.RemoteVectors`).
A binding with none, a test's, makes :func:`refresh`, :func:`refresh_database`
and :func:`reconcile` do nothing and return ``None``, and a search raise
:class:`VectorsNotBoundError`.

Every function here renders from the bound graph and calls the model on the
calling thread: none may run inside a transaction of the graph.
"""

from __future__ import annotations

import logging
from collections.abc import Collection, Mapping, Sequence
from typing import Any, Protocol

from auto_ontology.store import context
from auto_ontology.store.context import GraphContextError
from auto_ontology.store.history import Head
from auto_ontology.vectors import reconcile as reconciling
from auto_ontology.vectors import render
from auto_ontology.vectors.documents import EmbeddingSpace
from auto_ontology.vectors.reconcile import Embedder, Reconciled
from auto_ontology.vectors.store import Hit, ReadOnlyError, Stored, VectorsStore

logger = logging.getLogger(__name__)

Ids = Mapping[str, Collection[str]]


class VectorsNotBoundError(GraphContextError):
    """A search where the binding carries no vectors."""


class Vectors(Protocol):
    """The vectors a binding carries."""

    space: EmbeddingSpace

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
        """:meth:`VectorsStore.search_documents
        <auto_ontology.vectors.store.VectorsStore.search_documents>`."""
        ...

    def refresh(self, ids: Ids, *, drop_failed: bool = False) -> Reconciled:
        """:func:`auto_ontology.vectors.reconcile.refresh` of ``ids`` against
        the bound graph. Raises :class:`ReadOnlyError` for vectors that are
        only searched."""
        ...

    def reconcile(self, kinds: Sequence[str] = render.KINDS) -> Reconciled:
        """:func:`auto_ontology.vectors.reconcile.reconcile` of ``kinds``
        against the bound graph. Raises :class:`ReadOnlyError` for vectors
        that are only searched."""
        ...

    def stored_ids(self, database_name: str) -> dict[str, set[str]]:
        """The ids of the vectors the store holds for ``database_name``, by
        kind."""
        ...


class LocalVectors:
    """The vectors store behind ``store``, written by this process: a job's
    candidate, or a test's store. ``behind`` turns true when a refresh or a
    reconciliation left objects without a current vector, and false when a
    reconciliation of every kind leaves none."""

    def __init__(
        self, store: VectorsStore, embed: Embedder, space: EmbeddingSpace
    ) -> None:
        self.store = store
        self.embed = embed
        self.space = space
        self.behind = False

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
        return self.store.search_documents(
            space, collection, vector, top_k, where, exclude=exclude
        )

    def refresh(self, ids: Ids, *, drop_failed: bool = False) -> Reconciled:
        found = reconciling.refresh(
            self.store, self.embed, self.space, ids, drop_failed=drop_failed
        )
        if found.failed:
            self.behind = True
        return found

    def reconcile(
        self, kinds: Sequence[str] = render.KINDS, *, graph: Head | None = None
    ) -> Reconciled:
        found = reconciling.reconcile(
            self.store, self.embed, self.space, graph=graph, kinds=kinds
        )
        if found.failed:
            self.behind = True
        elif set(kinds) >= set(render.KINDS):
            self.behind = False
        return found

    def stored_ids(self, database_name: str) -> dict[str, set[str]]:
        return {
            kind: set(
                self.store.ids(
                    renderer.collection, database_name=database_name, labels=[kind]
                )
            )
            for kind, renderer in render.RENDERERS.items()
        }


def bound() -> Vectors | None:
    """The vectors bound with the calling context's graph, or ``None``.
    Raises :class:`~auto_ontology.store.context.GraphNotBoundError` without a
    graph binding."""
    return context.vectors()


def require() -> Vectors:
    """The vectors bound with the calling context's graph. Raises
    :class:`VectorsNotBoundError` when it carries none."""
    found = bound()
    if found is None:
        raise VectorsNotBoundError(
            "no vectors are bound with this graph: a job, the app and a chat "
            "worker bind theirs, a test binds a store of its own"
        )
    return found


def _writable() -> Vectors | None:
    found = bound()
    if found is None:
        logger.debug("No vectors bound: nothing to refresh")
    return found


def refresh(
    ids: Ids, *, dependents: bool = False, drop_failed: bool = False
) -> Reconciled | None:
    """Bring the vectors of the objects listed per kind in ``ids`` up to date
    with the bound graph, and with ``dependents`` those of the objects whose
    documents read what an edit of them changes (:func:`render.dependents`).
    What a writer calls once its write is accepted, through
    :func:`~auto_ontology.store.context.after_commit`.

    Returns ``None`` without vectors bound. A document whose embedding failed
    keeps its stale vector, which a search drops, unless ``drop_failed``.
    Raises what the graph and the vectors store raise.
    """
    found = _writable()
    if found is None:
        return None
    listed = render.dependents(ids) if dependents else ids
    if not any(listed.values()):
        return Reconciled(0, 0, 0, 0, 0)
    return found.refresh(listed, drop_failed=drop_failed)


def refresh_database(database_name: str) -> Reconciled | None:
    """:func:`refresh` of every object of ``database_name``
    (:func:`render.database_ids`) and of every vector the store holds for it,
    so that the vectors of objects gone from it are deleted. Returns ``None``
    without vectors bound."""
    found = _writable()
    if found is None:
        return None
    ids = render.database_ids(database_name)
    stored = found.stored_ids(database_name)
    listed = {
        kind: ids.get(kind, set()) | stored.get(kind, set()) for kind in render.KINDS
    }
    return found.refresh(listed)


def reconcile(kinds: Sequence[str] = render.KINDS) -> Reconciled | None:
    """Reconcile the vectors of ``kinds`` with the bound graph
    (:func:`auto_ontology.vectors.reconcile.reconcile`); returns ``None``
    without vectors bound."""
    found = _writable()
    if found is None:
        return None
    return found.reconcile(kinds)


def reconcile_soon() -> None:
    """Have the bound vectors reconciled with the graph after the caller
    returns, where they keep a worker for it (the app's,
    :meth:`~auto_ontology.vectors.serving.VectorsService.reconcile_soon`).
    Nothing otherwise: a job reconciles before it publishes."""
    found = _writable()
    soon = getattr(found, "reconcile_soon", None)
    if soon is not None:
        soon()


__all__ = [
    "Ids",
    "LocalVectors",
    "ReadOnlyError",
    "Vectors",
    "VectorsNotBoundError",
    "bound",
    "reconcile",
    "reconcile_soon",
    "refresh",
    "refresh_database",
    "require",
]
