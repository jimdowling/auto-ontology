# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What identifies one relate store's lineage, and the values its parts pass on."""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import Any

from auto_ontology.store.files import FileStore


@dataclass(frozen=True)
class Lineage:
    """One relate store of one system.

    ``store`` is the name its rows carry in the history (``graph`` or
    ``vectors``), ``files`` its store root, and ``model`` the version of the
    graph schema its writers produce, recorded in every manifest.
    """

    system: str
    store: str
    files: FileStore
    model: int


@dataclass(frozen=True)
class Counts:
    """What a store holds: per label and relationship type, and in total.

    A node with two labels counts under both, so ``node_count`` is not the sum
    of ``nodes``.
    """

    nodes: dict[str, int]
    relationships: dict[str, int]
    node_count: int
    relationship_count: int

    def to_json(self) -> dict[str, Any]:
        return {
            "nodes": dict(sorted(self.nodes.items())),
            "relationships": dict(sorted(self.relationships.items())),
            "node_count": self.node_count,
            "relationship_count": self.relationship_count,
        }

    @classmethod
    def from_json(cls, document: dict[str, Any]) -> Counts:
        return cls(
            nodes={str(k): int(v) for k, v in document["nodes"].items()},
            relationships={
                str(k): int(v) for k, v in document["relationships"].items()
            },
            node_count=int(document["node_count"]),
            relationship_count=int(document["relationship_count"]),
        )


def new_checkpoint_id() -> str:
    return uuid.uuid4().hex
