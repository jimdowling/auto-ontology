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

A copy is ``<root>/checkpoint-<generation, 12 digits>-<id>/``, uploaded
under ``.tmp-`` and a name of its builder's own, renamed into place when it is
complete and never written again, and the copy before it is removed
afterwards. Only complete copies of accepted generations ever carry such a
name, so here, unlike in the store root, a reader may take the highest one
from a listing, once the next copy built has removed what an earlier system
of the same slug left.
"""

from __future__ import annotations

import logging
import re
import shutil
import threading
import time
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

import relate

from auto_ontology.store import history, manifest
from auto_ontology.store.files import CHECKPOINT_PREFIX, UPLOAD_PREFIX, copy_tree
from auto_ontology.store.history import Head
from auto_ontology.store.lineage import Counts, new_checkpoint_id

if TYPE_CHECKING:
    from auto_ontology.store.serving import GraphService

logger = logging.getLogger(__name__)

#: The property nodes are looked up by in the copy; a label that may show it
#: gets a uniqueness constraint on it, which is also the readers' index.
KEY = "id"

_BATCH = 1_000
_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")
#: Where a node's id in the source is kept while its relationships are copied.
_SOURCE_ID = "_copied_from"


@dataclass(frozen=True)
class Allowlist:
    """What a copy may hold: the properties by label, the rows of a label
    where a reader sees only some, and the relationship types.

    A node is copied when it has a listed label, and every one of its listed
    labels that ``where`` names admits it: each property ``where`` gives for
    the label has the value given. It is copied with its listed labels and
    the listed properties of those. A relationship is copied when its type is
    listed and both its ends were.
    """

    nodes: Mapping[str, frozenset[str]]
    relationships: frozenset[str]
    where: Mapping[str, Mapping[str, Any]] = field(
        default_factory=lambda: MappingProxyType({})
    )

    def __post_init__(self) -> None:
        names = [*self.nodes, *self.relationships]
        names += [name for properties in self.nodes.values() for name in properties]
        names += [name for values in self.where.values() for name in values]
        for name in names:
            # They are written into Cypher text, which takes no parameter for
            # a label, a type or a property name.
            if not _IDENTIFIER.match(name) or name == _SOURCE_ID:
                raise ValueError(f"{name!r} cannot be a name in the project copy")
        if unlisted := sorted(set(self.where) - set(self.nodes)):
            raise ValueError(f"where names labels the copy does not hold: {unlisted}")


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
        conditions = ["size(labels(n)) = $count"]
        parameters: dict[str, Any] = {"count": len(row["labels"])}
        for label in labels:
            for name, value in sorted(allowlist.where.get(label, {}).items()):
                key = f"value{len(parameters)}"
                conditions.append(f"n.{name} = ${key}")
                parameters[key] = value
        found = source.execute(
            f"MATCH (n:{':'.join(row['labels'])}) WHERE {' AND '.join(conditions)} "
            f"RETURN id(n) AS key, n {{{projection}}} AS properties",
            parameters,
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


def _filtered_from(
    reader: relate.Connection, target: Path, allowlist: Allowlist
) -> Counts:
    """:func:`filtered` from the read-only connection ``reader``, on the
    calling thread, which opens, uses and closes the target's connection."""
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
        return _filtered_from(reader, target, allowlist)
    finally:
        reader.close()


#: The generation a lineage's history accepted a checkpoint id as, or
#: ``None`` for an id it never accepted.
Accepted = Callable[[str], int | None]
#: Runs work with a read-only connection on the checkpoint a copy is built
#: from, as :meth:`Reading.call <auto_ontology.store.serving.Reading.call>`
#: does.
ReadCall = Callable[[Callable[[relate.Connection], Counts]], Counts]


def accepted_in(store_name: str) -> Accepted:
    """The :data:`Accepted` of the lineage ``store_name``, from its history
    in RonDB: one read per id asked about."""

    def generation(checkpoint_id: str) -> int | None:
        found = history.row(checkpoint_id)
        if found is None or found["store"] != store_name:
            return None
        if found["state"] not in (history.ACCEPTED, history.RETIRED, history.LOST):
            return None
        return found["generation"]

    return generation


def _ours(name: str, accepted: Accepted) -> bool:
    """Whether ``name``, a copy's name after ``checkpoint-`` or an upload's
    after ``.tmp-``, is of a generation ``accepted`` knows: a copy an earlier
    system of the same slug left is not, whatever its generation."""
    generation, _, rest = name.partition("-")
    checkpoint_id = rest.split("-", 1)[0]
    if not generation.isdigit() or not checkpoint_id:
        return False
    return accepted(checkpoint_id) == int(generation)


def _names(root: Path, prefix: str) -> list[str]:
    if not root.is_dir():
        return []
    return sorted(
        entry.name.removeprefix(prefix)
        for entry in root.iterdir()
        if entry.name.startswith(prefix)
    )


def copy_name(head: Head) -> str:
    """What follows ``checkpoint-`` in the directory of ``head``'s copy.

    Generations only grow, across restores too, so the names sort in the
    order the generations were accepted.
    """
    return f"{head.generation:012d}-{head.id}"


def holds(root: Path, head: Head, accepted: Accepted) -> bool:
    """Whether ``root`` holds a copy of ``head``'s generation, or of a later
    one, of the lineage whose history ``accepted`` reads."""
    name = copy_name(head)
    return any(
        found >= name and _ours(found, accepted)
        for found in _names(root, CHECKPOINT_PREFIX)
    )


def _place(incoming: Path, target: Path) -> bool:
    """Rename the complete upload ``incoming`` to ``target``; returns False,
    and leaves ``target`` as it is, when another builder's complete copy of
    the generation is there already. Raises ``OSError``."""
    if target.exists():
        return False
    try:
        incoming.rename(target)
    except OSError:
        if target.exists():
            return False
        raise
    return True


def publish(
    checkpoint: Path,
    head: Head,
    root: Path,
    allowlist: Allowlist,
    *,
    system: str,
    model: int,
    accepted: Accepted,
    scratch: Path,
    read: ReadCall | None = None,
) -> Path | None:
    """Put the project's copy of the accepted generation ``head`` into
    ``root``, and remove the copies of earlier generations and those of
    another lineage; returns the copy's directory.

    ``checkpoint`` is a verified local copy of that generation's checkpoint,
    ``scratch`` a local directory to build in, and ``accepted`` the history
    of the lineage ``head`` is of. ``read``, when given, runs the copy with a
    read-only connection on ``checkpoint`` that is open already, as a
    served generation's reader does; otherwise ``checkpoint`` is opened here.

    Returns ``None``, and changes nothing, when ``root`` already holds a copy
    of this lineage of this generation or a later one: the copy is derived,
    so building it again, late or twice, is harmless. A copy of the same
    generation another builder completed meanwhile is never replaced or
    removed: each builder uploads under a name of its own, and the first one
    renamed into place stays. A copy another lineage left, an earlier system
    of the same slug, counts for nothing and is removed whatever its
    generation. Raises ``relate.Error`` and ``OSError``; a copy that is in
    ``root`` is complete.
    """
    if holds(root, head, accepted):
        return None
    name = copy_name(head)
    target = root / f"{CHECKPOINT_PREFIX}{name}"
    stage = scratch / f"project-copy-{new_checkpoint_id()}"
    incoming = root / f"{UPLOAD_PREFIX}{name}-{new_checkpoint_id()}"
    scratch.mkdir(parents=True, exist_ok=True)
    try:
        if read is None:
            counts = filtered(checkpoint, stage, allowlist)
        else:
            counts = read(lambda db: _filtered_from(db, stage, allowlist))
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
        root.mkdir(parents=True, exist_ok=True)
        copy_tree(stage, incoming)
        placed = _place(incoming, target)
    finally:
        shutil.rmtree(stage, ignore_errors=True)
        shutil.rmtree(incoming, ignore_errors=True)
    for found in _names(root, CHECKPOINT_PREFIX):
        if found < name or not _ours(found, accepted):
            shutil.rmtree(root / f"{CHECKPOINT_PREFIX}{found}", ignore_errors=True)
    # What builders killed during their upload left. One of this generation
    # or a later one may be another builder's, under way.
    for found in _names(root, UPLOAD_PREFIX):
        if found < name or not _ours(found, accepted):
            shutil.rmtree(root / f"{UPLOAD_PREFIX}{found}", ignore_errors=True)
    return target if placed else None


def latest(root: Path) -> Path | None:
    """The newest copy in ``root``, for a reader; ``None`` when there is none."""
    names = _names(root, CHECKPOINT_PREFIX)
    return root / f"{CHECKPOINT_PREFIX}{names[-1]}" if names else None


#: Seconds from the first generation served that the project's copy lacks to
#: its build: the edits of a burst share one.
FOLLOW_DELAY_SECONDS = 30.0


class Follower:
    """Keeps the project's copy of what a graph service serves (plan D16),
    for the app: its own edits, and a job's generations, whose copy the job
    builds only when it ends.

    After a generation is served, the copy is built at most
    ``delay_seconds`` after the first one it lacks; :meth:`stop` builds what
    is pending, and :meth:`start` builds at once what an earlier process left
    uncopied. Builds run on a thread of their own, outside every request and
    the lease, from the served generation's open reader. A build that fails
    is logged, and the next generation served, or the stop, tries again.
    """

    def __init__(
        self,
        service: GraphService,
        root: Path,
        allowlist: Allowlist,
        *,
        system: str,
        model: int,
        accepted: Accepted,
        scratch: Path,
        delay_seconds: float = FOLLOW_DELAY_SECONDS,
    ) -> None:
        self._service = service
        self._root = root
        self._allowlist = allowlist
        self._system = system
        self._model = model
        self._accepted = accepted
        self._scratch = scratch
        self._delay = delay_seconds
        self._condition = threading.Condition()
        #: When the next build is due, by the monotonic clock; ``None`` when
        #: nothing is pending. Guarded by ``_condition``.
        self._due: float | None = None
        self._stopping = False
        self._thread: threading.Thread | None = None
        self._unlisten: Callable[[], None] | None = None

    def start(self) -> None:
        """Listen to the service, which is running, and build the copy of
        what it serves now unless the root holds it."""
        self._unlisten = self._service.on_served(self._served)
        with self._condition:
            self._due = time.monotonic()
        self._thread = threading.Thread(
            target=self._run, name="project-copy", daemon=True
        )
        self._thread.start()

    def stop(self) -> None:
        """Stop listening, wait for a build under way, and build what is
        pending before returning. Called while the service still runs."""
        if self._unlisten is not None:
            self._unlisten()
        with self._condition:
            self._stopping = True
            self._condition.notify_all()
        if self._thread is not None:
            self._thread.join()
        with self._condition:
            pending, self._due = self._due is not None, None
        if pending:
            self.build()

    def build(self) -> Path | None:
        """Build the copy of the generation served now unless the root holds
        it; returns the new copy's directory, ``None`` when none was built.
        Never raises: the copy is derived, and a later build makes it up."""
        try:
            with self._service.reading() as view:
                if holds(self._root, view.head, self._accepted):
                    return None
                built = publish(
                    view.path,
                    view.head,
                    self._root,
                    self._allowlist,
                    system=self._system,
                    model=self._model,
                    accepted=self._accepted,
                    scratch=self._scratch,
                    read=view.call,
                )
        except Exception:
            logger.exception("Could not build the project's copy of the graph")
            return None
        if built is not None:
            logger.info("Built the project's copy of the graph: %s", built)
        return built

    def _served(self, head: Head) -> None:
        with self._condition:
            if self._due is None:
                self._due = time.monotonic() + self._delay
                self._condition.notify_all()

    def _run(self) -> None:
        while True:
            with self._condition:
                while not self._stopping and (
                    self._due is None or self._due > time.monotonic()
                ):
                    timeout = (
                        None if self._due is None else self._due - time.monotonic()
                    )
                    self._condition.wait(timeout)
                if self._stopping:
                    return
                self._due = None
            self.build()
