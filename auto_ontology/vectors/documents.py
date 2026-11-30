# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What one vector is of, and when a stored vector is current.

A :class:`Document` is the text an object is embedded as and the metadata a
search filters on and returns. Its fingerprint covers the text, the metadata,
the embedding space and the version of the renderer that made it, so a change
of any of them, ``is_unique`` under the same text included, makes the stored
vector stale.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any

from auto_ontology.utils.model_config import resolve
from auto_ontology.vdb import DATA_VDB_COLLECTION, SEMANTIC_VDB_COLLECTION
from auto_ontology.vdb.records import to_vdb_records

DATA = DATA_VDB_COLLECTION
SEMANTIC = SEMANTIC_VDB_COLLECTION
COLLECTIONS = (DATA, SEMANTIC)


@dataclass(frozen=True)
class EmbeddingSpace:
    """The space a store's vectors live in: vectors of two spaces are never
    compared, and a store holds vectors of one only."""

    model: str
    dimension: int
    #: Whether a passage is sent with the ``passage: `` text prefix
    #: (:func:`auto_ontology.utils.embedding._text_prefix`).
    prefix: bool

    def __post_init__(self) -> None:
        if self.dimension < 1:
            raise ValueError(f"an embedding space of {self.dimension} dimensions")

    @classmethod
    def current(cls, dimension: int | None = None) -> EmbeddingSpace:
        """The space this process embeds in: ``EMBED_MODEL``, ``dimension``
        or else ``EMBED_DIMENSIONS``, and the prefix mode of that model.

        Raises ``ValueError`` when neither gives a dimension.
        """
        from auto_ontology.utils.embedding import _text_prefix

        model = resolve("EMBED", "MODEL") or ""
        if dimension is None:
            configured = resolve("EMBED", "DIMENSIONS")
            if not configured:
                raise ValueError(
                    "no embedding dimension: pass one or set EMBED_DIMENSIONS"
                )
            dimension = int(configured)
        return cls(model, dimension, bool(_text_prefix(model, "passage")))


@dataclass(frozen=True)
class Document:
    """The text and metadata of one object's vector.

    ``metadata`` is what a hit returns as its metadata: the row's fields with
    ``content``, ``content_metadata`` and ``source_metadata`` as
    :func:`~auto_ontology.vdb.records.to_vdb_records` adds them.
    """

    id: str
    kind: str
    collection: str
    text: str
    metadata: dict[str, Any]
    #: The version of the renderer of ``kind`` the document was made with.
    renderer: int

    def fingerprint(self, space: EmbeddingSpace) -> str:
        canonical = json.dumps(
            {
                "kind": self.kind,
                "renderer": self.renderer,
                "text": self.text,
                "metadata": self.metadata,
                "model": space.model,
                "dimension": space.dimension,
                "prefix": space.prefix,
            },
            sort_keys=True,
            default=str,
            ensure_ascii=False,
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def record_metadata(row: dict[str, Any]) -> tuple[str, dict[str, Any]] | None:
    """``(text, metadata)`` of an embedding row (``text``, ``path``,
    ``page_number``, ``metadata``) as the store keeps them, or ``None`` for a
    row without text or id. An ``embedding`` in the row's metadata is left
    out."""
    metadata = dict(row.get("metadata") or {})
    metadata.pop("embedding", None)
    if not metadata.get("id"):
        return None
    # to_vdb_records shapes only an embedded row: a placeholder stands in.
    records = to_vdb_records([{**row, "metadata": {**metadata, "embedding": [1.0]}}])
    if not records:
        return None
    shaped = dict(records[0][0]["metadata"])
    shaped.pop("embedding")
    return shaped["content"], shaped


def document(row: dict[str, Any], *, collection: str, renderer: int) -> Document | None:
    """The document of an embedding row, or ``None`` for a row without text
    or id. Its kind is the row's ``label``."""
    shaped = record_metadata(row)
    if shaped is None:
        return None
    text, metadata = shaped
    return Document(
        id=str(metadata["id"]),
        kind=str(metadata.get("label") or ""),
        collection=collection,
        text=text,
        metadata=metadata,
        renderer=renderer,
    )
