# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The project's copy of an accepted generation: what every member may read.

The store holds what some members must not read, sample values among it, and
no file mode hides a project file from them. So the store stays in its owner's
home, and the project gets a copy of each accepted generation that is built
from an allowlist: the labels, the properties of each and the relationship
types a reader may see. It is a relate store of its own, written by reading
only what the allowlist names out of the accepted checkpoint, never by copying
the checkpoint and deleting from it, so nothing the list does not name can be
left behind in a file. Relationships carry no properties in it.

A copy is ``<root>/checkpoint-<generation, 12 digits>-<id>/``, renamed into
place when it is complete and never written again, and the copy before it is
removed afterwards. Only complete copies of accepted generations ever carry
such a name, so here, unlike in the store root, a reader may take the highest
one from a listing.
"""

from __future__ import annotations

import re
import shutil
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import relate

from auto_ontology.store import manifest
from auto_ontology.store.files import CHECKPOINT_PREFIX, LocalFileStore
from auto_ontology.store.history import Head
from auto_ontology.store.lineage import Counts, new_checkpoint_id

#: The property nodes are looked up by in the copy; a label that may show it
#: gets a uniqueness constraint on it, which is also the readers' index.
KEY = "id"

_BATCH = 1_000
_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")
#: Where a node's id in the source is kept while its relationships are copied.
_SOURCE_ID = "_copied_from"


@dataclass(frozen=True)
class Allowlist:
    """What a copy may hold: the properties by label, and the relationship types.

    A node is copied when it has a listed label, with its listed labels and
    the listed properties of those. A relationship is copied when its type is
    listed and both its ends were.
    """

    nodes: Mapping[str, frozenset[str]]
    relationships: frozenset[str]

    def __post_init__(self) -> None:
        names = [*self.nodes, *self.relationships]
        names += [name for properties in self.nodes.values() for name in properties]
        for name in names:
            # They are written into Cypher text, which takes no parameter for
            # a label, a type or a property name.
            if not _IDENTIFIER.match(name) or name == _SOURCE_ID:
                raise ValueError(f"{name!r} cannot be a name in the project copy")


def _batches(rows: list[dict[str, Any]]) -> Iterator[list[dict[str, Any]]]:
    for start in range(0, len(rows), _BATCH):
        yield rows[start : start + _BATCH]


def _copy_nodes(
    source: relate.Connection, target: relate.Connection, allowlist: Allowlist
) -> dict[int, str]:
    """Copy the allowed nodes; returns one copied label by source node id."""
    copied: dict[int, str] = {}
    for label in sorted(allowlist.nodes):
        target.execute(
            f"CREATE INDEX copied_{label.lower()} IF NOT EXISTS "
            f"FOR (n:{label}) ON (n.{_SOURCE_ID})"
        )
    for row in source.execute("MATCH (n) RETURN DISTINCT labels(n) AS labels"):
        labels = sorted(set(row["labels"]) & set(allowlist.nodes))
        if not labels:
            continue
        properties = sorted(set().union(*(allowlist.nodes[label] for label in labels)))
        projection = ", ".join(f".{name}" for name in properties)
        # Matched on its exact label set, so that a node with two allowed
        # labels is copied once.
        found = source.execute(
            f"MATCH (n:{':'.join(row['labels'])}) WHERE size(labels(n)) = $count "
            f"RETURN id(n) AS key, n {{{projection}}} AS properties",
            {"count": len(row["labels"])},
        )
        rows = [
            {
                "key": node["key"],
                "properties": {
                    name: value
                    for name, value in node["properties"].items()
                    if value is not None
                },
            }
            for node in found
        ]
        for batch in _batches(rows):
            target.execute(
                f"UNWIND $rows AS row CREATE (n:{':'.join(labels)}) "
                f"SET n = row.properties, n.{_SOURCE_ID} = row.key",
                {"rows": batch},
            )
        copied.update({node["key"]: labels[0] for node in rows})
    return copied


def _copy_relationships(
    source: relate.Connection,
    target: relate.Connection,
    allowlist: Allowlist,
    copied: Mapping[int, str],
) -> None:
    for kind in sorted(allowlist.relationships):
        by_labels: dict[tuple[str, str], list[dict[str, Any]]] = {}
        for row in source.execute(
            f"MATCH (a)-[:{kind}]->(b) RETURN id(a) AS source, id(b) AS target"
        ):
            if row["source"] in copied and row["target"] in copied:
                ends = (copied[row["source"]], copied[row["target"]])
                by_labels.setdefault(ends, []).append(dict(row))
        # Grouped by the labels of the two ends: a lookup without a label
        # cannot use the index and scans the store for every relationship.
        for (start, end), rows in sorted(by_labels.items()):
            for batch in _batches(rows):
                target.execute(
                    f"UNWIND $rows AS row "
                    f"MATCH (a:{start} {{{_SOURCE_ID}: row.source}}) "
                    f"MATCH (b:{end} {{{_SOURCE_ID}: row.target}}) "
                    f"CREATE (a)-[:{kind}]->(b)",
                    {"rows": batch},
                )


def filtered(source: Path, target: Path, allowlist: Allowlist) -> Counts:
    """Write into ``target``, which must not exist, a new closed store with
    what ``allowlist`` names of the closed store in ``source``; returns what
    it holds.

    ``source`` is opened read-only and not changed. Raises ``relate.Error``
    when either store does not open or a statement fails, and leaves no
    ``target`` behind then.
    """
    reader = relate.connect(str(source), read_only=True)
    try:
        writer = relate.connect(str(target))
        try:
            copied = _copy_nodes(reader, writer, allowlist)
            _copy_relationships(reader, writer, allowlist, copied)
            for label in sorted(allowlist.nodes):
                writer.execute(f"MATCH (n:{label}) REMOVE n.{_SOURCE_ID}")
                writer.execute(f"DROP INDEX copied_{label.lower()} IF EXISTS")
                if KEY in allowlist.nodes[label]:
                    writer.execute(
                        f"CREATE CONSTRAINT {label.lower()}_{KEY} IF NOT EXISTS "
                        f"FOR (n:{label}) REQUIRE n.{KEY} IS UNIQUE"
                    )
            counts = manifest.count_open(writer)
        except BaseException:
            writer.close()
            shutil.rmtree(target, ignore_errors=True)
            raise
        writer.close()
        return counts
    finally:
        reader.close()


def _complete(root: Path) -> list[str]:
    """The names of the copies in ``root``, without uploads still under way."""
    if not root.is_dir():
        return []
    return sorted(
        entry.name.removeprefix(CHECKPOINT_PREFIX)
        for entry in root.iterdir()
        if entry.name.startswith(CHECKPOINT_PREFIX)
    )


def copy_name(head: Head) -> str:
    """What follows ``checkpoint-`` in the directory of ``head``'s copy.

    Generations only grow, across restores too, so the names sort in the
    order the generations were accepted.
    """
    return f"{head.generation:012d}-{head.id}"


def publish(
    checkpoint: Path,
    head: Head,
    root: Path,
    allowlist: Allowlist,
    *,
    system: str,
    model: int,
    scratch: Path,
) -> Path | None:
    """Put the project's copy of the accepted generation ``head`` into
    ``root`` and remove the copies of earlier generations; returns the copy's
    directory.

    ``checkpoint`` is a verified local copy of that generation's checkpoint,
    ``scratch`` a local directory to build in. Returns ``None``, and changes
    nothing, when ``root`` already holds this generation or a later one: the
    copy is derived, so building it again, late or twice, is harmless. Raises
    ``relate.Error`` and ``OSError``; a copy that is in ``root`` is complete.
    """
    files = LocalFileStore(root)
    name = copy_name(head)
    if any(found >= name for found in _complete(root)):
        return None
    stage = scratch / f"project-copy-{new_checkpoint_id()}"
    scratch.mkdir(parents=True, exist_ok=True)
    try:
        counts = filtered(checkpoint, stage, allowlist)
        source, _ = manifest.read(checkpoint)
        document = manifest.Manifest(
            system=system,
            store="project-copy",
            checkpoint_id=name,
            generation=head.generation,
            epoch=head.epoch,
            parent_id=head.id,
            operation_id=None,
            published_at=source.published_at,
            publisher=None,
            model=model,
            relate_version=relate.__version__,
            store_format=manifest.store_format(stage),
            counts=counts,
            files=manifest.scan(stage),
            origin=f"checkpoint {head.id}, generation {head.generation}",
        )
        manifest.write(stage, document)
        # The name is the generation's, so a builder killed during its upload
        # left a directory under it that must not be copied into.
        files.remove(name)
        files.upload(stage, name)
    finally:
        shutil.rmtree(stage, ignore_errors=True)
    # Also the uploads that builders killed earlier left under way.
    for earlier in files.checkpoint_ids():
        if earlier < name:
            files.remove(earlier)
    return root / f"{CHECKPOINT_PREFIX}{name}"


def latest(root: Path) -> Path | None:
    """The newest copy in ``root``, for a reader; ``None`` when there is none."""
    names = _complete(root)
    return root / f"{CHECKPOINT_PREFIX}{names[-1]}" if names else None
