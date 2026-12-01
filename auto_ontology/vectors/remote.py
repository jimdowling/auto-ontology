# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The app's vectors, searched from a chat worker over a local socket (plan D17).

A chat worker holds no vectors, so a pod keeps one copy of them: the app's
(:class:`~auto_ontology.vectors.serving.VectorsService`). The worker binds a
:class:`RemoteVectors` with its pinned generation, which sends each search to
the app's :class:`VectorsServer` and gets the hits back with their stored
documents, one round trip per search. The worker checks their fingerprints
against its own generation and widens past the stale ones
(:class:`~auto_ontology.vdb.relate.RelateVDB`), so what it serves is current
in the generation it reads, whatever the app has refreshed since.

The socket is a Unix socket in a directory only the app's user may enter,
and a connection must prove it holds the key the app hands each worker when
it spawns it (:mod:`multiprocessing.connection`).
"""

from __future__ import annotations

import logging
import os
import shutil
import tempfile
import threading
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from multiprocessing.connection import Client, Connection, Listener
from typing import Any

from auto_ontology.vectors.documents import EmbeddingSpace
from auto_ontology.vectors.reconcile import Reconciled
from auto_ontology.vectors.store import (
    DimensionError,
    Hit,
    ReadOnlyError,
    Stored,
    VectorsError,
    VectorsNotReadyError,
)

logger = logging.getLogger(__name__)

_SEARCH = "search"
_ERRORS: dict[str, type[Exception]] = {
    error.__name__: error
    for error in (VectorsNotReadyError, DimensionError, ReadOnlyError, ValueError)
}


@dataclass(frozen=True)
class Address:
    """Where a worker reaches the app's vectors, and the key it proves."""

    path: str
    authkey: bytes
    space: EmbeddingSpace


class VectorsServer:
    """Serves the searches of ``vectors`` (anything with
    ``search_documents``) to the app's chat workers, one thread per
    connection. :meth:`start` opens the socket; :meth:`stop` closes it and
    every connection."""

    def __init__(self, vectors: Any, space: EmbeddingSpace) -> None:
        self._vectors = vectors
        self._space = space
        self._directory: str | None = None
        self._listener: Listener | None = None
        self._lock = threading.Lock()
        self._connections: list[Connection] = []
        self._accepting: threading.Thread | None = None
        self.address: Address | None = None

    def start(self) -> Address:
        self._directory = tempfile.mkdtemp(prefix="ontology-vectors-")
        path = os.path.join(self._directory, "socket")
        authkey = os.urandom(32)
        self._listener = Listener(path, family="AF_UNIX", authkey=authkey)
        self.address = Address(path, authkey, self._space)
        self._accepting = threading.Thread(
            target=self._accept, name="vectors-server", daemon=True
        )
        self._accepting.start()
        return self.address

    def stop(self) -> None:
        listener, self._listener = self._listener, None
        if listener is not None:
            listener.close()
        with self._lock:
            connections, self._connections = self._connections, []
        for connection in connections:
            connection.close()
        if self._directory is not None:
            shutil.rmtree(self._directory, ignore_errors=True)
            self._directory = None

    def _accept(self) -> None:
        while (listener := self._listener) is not None:
            try:
                connection = listener.accept()
            except OSError:
                # Closed by stop().
                return
            except Exception:
                # A client that failed the key's challenge.
                logger.warning("Refused a connection to the vectors", exc_info=True)
                continue
            with self._lock:
                self._connections.append(connection)
            threading.Thread(
                target=self._serve,
                args=(connection,),
                name="vectors-client",
                daemon=True,
            ).start()

    def _serve(self, connection: Connection) -> None:
        try:
            while True:
                try:
                    request = connection.recv()
                except (EOFError, OSError):
                    return
                connection.send(self._answer(request))
        finally:
            # Otherwise stop() has taken it, and closes it.
            with self._lock:
                mine = connection in self._connections
                if mine:
                    self._connections.remove(connection)
            if mine:
                connection.close()

    def _answer(self, request: Any) -> tuple[Any, ...]:
        try:
            kind, space, collection, vector, top_k, where, exclude = request
            if kind != _SEARCH:
                raise ValueError(f"no request {kind!r}")
            found = self._vectors.search_documents(
                EmbeddingSpace(*space),
                collection,
                vector,
                top_k,
                where,
                exclude=exclude,
            )
        except Exception as error:
            name = type(error).__name__ if type(error) in _ERRORS.values() else ""
            if not name:
                logger.exception("A worker's search failed")
            return ("error", name, str(error))
        return (
            "ok",
            [
                (
                    hit.id,
                    hit.distance,
                    stored.collection,
                    stored.label,
                    stored.text,
                    stored.metadata,
                    stored.fingerprint,
                )
                for hit, stored in found
            ],
        )


class RemoteVectors:
    """The vectors a chat worker binds: searched in the app's process, never
    written from here. One connection, used by one thread at a time."""

    def __init__(self, address: Address) -> None:
        self.space = address.space
        self._address = address
        self._lock = threading.Lock()
        self._connection: Connection | None = None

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
        """The app's :meth:`VectorsStore.search_documents
        <auto_ontology.vectors.store.VectorsStore.search_documents>`, raising
        what it raises; :class:`VectorsError` when the app cannot be
        reached."""
        request = (
            _SEARCH,
            (space.model, space.dimension, space.prefix),
            collection,
            [float(value) for value in vector],
            top_k,
            dict(where) if where else None,
            list(exclude),
        )
        with self._lock:
            try:
                connection = self._connected()
                connection.send(request)
                answer = connection.recv()
            except (EOFError, OSError) as error:
                self._drop()
                raise VectorsError(
                    f"the app's vectors cannot be reached: {error}"
                ) from error
        if answer[0] == "error":
            _, name, message = answer
            raise _ERRORS.get(name, VectorsError)(message)
        return [
            (
                Hit(node_id, distance),
                Stored(node_id, collection_, label, text, metadata, fingerprint),
            )
            for (
                node_id,
                distance,
                collection_,
                label,
                text,
                metadata,
                fingerprint,
            ) in answer[1]
        ]

    def refresh(self, ids: Mapping[str, Collection[str]], **_: Any) -> Reconciled:
        raise ReadOnlyError("a chat worker searches the app's vectors and writes none")

    def reconcile(self, *_: Any, **__: Any) -> Reconciled:
        raise ReadOnlyError("a chat worker searches the app's vectors and writes none")

    def stored_ids(self, database_name: str) -> dict[str, set[str]]:
        raise ReadOnlyError("a chat worker searches the app's vectors and writes none")

    def close(self) -> None:
        with self._lock:
            self._drop()

    def _connected(self) -> Connection:
        if self._connection is None:
            self._connection = Client(
                self._address.path, family="AF_UNIX", authkey=self._address.authkey
            )
        return self._connection

    def _drop(self) -> None:
        connection, self._connection = self._connection, None
        if connection is not None:
            connection.close()
