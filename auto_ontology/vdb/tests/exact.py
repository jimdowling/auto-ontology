# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""An exact filtered search over a dict, with the vector seam's methods: the
reference the relate adapter is held to (plan D17, P1b exit 2)."""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from typing import Any

from auto_ontology.vectors.schema import STRING_FILTERS


def _flatten(records: Iterable[Any]) -> Iterable[dict[str, Any]]:
    for record in records or ():
        if isinstance(record, list):
            yield from _flatten(record)
        elif isinstance(record, dict):
            yield record


def _cosine_distance(query: Sequence[float], stored: Sequence[float]) -> float:
    dot = sum(a * b for a, b in zip(query, stored, strict=False))
    norms = math.sqrt(sum(a * a for a in query)) * math.sqrt(sum(b * b for b in stored))
    return 1.0 - dot / norms if norms else 1.0


class ExactVDB:
    metadata_filter_format = "dict"

    def __init__(self, collection_name: str) -> None:
        self.collection_name = collection_name
        self.rows: dict[str, dict[str, Any]] = {}

    def run(self, records: list, *, upsert: bool = False) -> int:
        written = 0
        for record in _flatten(records):
            metadata = dict(record.get("metadata") or {})
            embedding = metadata.pop("embedding", None)
            text = (
                record.get("text") or record.get("content") or metadata.get("content")
            )
            if not embedding or not text or not metadata.get("id"):
                continue
            self.rows[str(metadata["id"])] = {
                "text": text,
                "metadata": metadata,
                "embedding": [float(v) for v in embedding],
            }
            written += 1
        return written

    def delete_by_database(self, database_name: str) -> list[str]:
        ids = [
            node_id
            for node_id, row in self.rows.items()
            if row["metadata"].get("database_name") == database_name
        ]
        for node_id in ids:
            del self.rows[node_id]
        return ids

    def delete_all(self) -> int:
        count = len(self.rows)
        self.rows.clear()
        return count

    def delete_by_id(self, node_id: str) -> int:
        return 1 if self.rows.pop(node_id, None) is not None else 0

    def _matches(self, metadata: dict[str, Any], where: dict[str, Any] | None) -> bool:
        for key, value in (where or {}).items():
            actual = metadata.get(key)
            if key in STRING_FILTERS and actual is not None:
                actual = str(actual)
            if isinstance(value, list | tuple | set):
                expected = {str(v) if key in STRING_FILTERS else v for v in value}
                if actual not in expected:
                    return False
            elif actual != (str(value) if key in STRING_FILTERS else value):
                return False
        return True

    def retrieval(
        self, queries: list, top_k: int = 10, **kwargs: Any
    ) -> list[list[dict]]:
        where = kwargs.get("where")
        results = []
        for query in queries:
            hits = [
                {
                    "text": row["text"],
                    "metadata": row["metadata"],
                    "_distance": _cosine_distance(query, row["embedding"]),
                }
                for row in self.rows.values()
                if self._matches(row["metadata"], where)
            ]
            hits.sort(key=lambda hit: hit["_distance"])
            results.append(hits[:top_k])
        return results
