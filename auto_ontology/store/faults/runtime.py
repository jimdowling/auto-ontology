# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What a role of a fault scenario works with.

A :class:`Run` holds the scenario's lineage, the role's barriers and timings,
and the hooks a role sets at the points of a publish or a copy where a fault
is injected. The lineage's file store is the real one behind
:class:`Instrumented`, and :meth:`Run.instrumented` wraps the registration,
the acceptance and the verification of the library for the role's length, so
every step is timed and reachable by a hook without the library knowing.

**What an operation is.** Every publication of a scenario adds exactly one
``Table`` node, named after the publication's operation id (``writer-1``).
The state of a generation is therefore the set of table names in it, and what
it has to be follows from the history alone (:func:`replay`).

Importing this module imports the schema: the table prefix has to be settled
first (:func:`auto_ontology.store.faults.cli.configure`).
"""

from __future__ import annotations

import argparse
import os
import re
import signal
import socket
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Collection, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, TypeVar

import relate
from sqlalchemy import inspect, select

from auto_ontology.dal import migrations
from auto_ontology.dal import schema as s
from auto_ontology.dal.session import get_engine, store
from auto_ontology.store import _db, history, manifest
from auto_ontology.store import lease as leases
from auto_ontology.store.checkout import Checkout, checkout, fetch_verified
from auto_ontology.store.errors import CheckpointError
from auto_ontology.store.faults.control import Control, Steps, read_results
from auto_ontology.store.faults.plan import Scenario
from auto_ontology.store.files import FileStore, HopsworksFileStore, LocalFileStore
from auto_ontology.store.history import ABANDONED, ACCEPTED, UPLOADING, Head
from auto_ontology.store.lease import Lease
from auto_ontology.store.lineage import Lineage
from auto_ontology.store.writer import Writer, first_start, writer

E = TypeVar("E", bound=BaseException)

STORE = "graph"
MODEL = 1
#: The operation id :func:`auto_ontology.store.writer.first_start` publishes
#: under. It adds no table.
FIRST_START = "first-start"

# How restore.py names the checkpoint a restored generation came from.
_ORIGIN = re.compile(r"checkpoint ([0-9a-f]{32})")


class Unexpected(AssertionError):
    """A scenario did not go the way it is expected to."""


def check(condition: object, message: str) -> None:
    """Raise :class:`Unexpected` with ``message`` unless ``condition`` holds."""
    if not condition:
        raise Unexpected(message)


def file_store(
    store_root: Path, dataset_root: str | None, dataset_api: Any | None = None
) -> FileStore:
    """The store root as a file store: a local directory, or with
    ``dataset_root`` a HopsFS one, mounted at ``store_root``."""
    if dataset_root is None:
        return LocalFileStore(store_root)
    return HopsworksFileStore(store_root, dataset_root, dataset_api)


def schema(db: relate.Connection) -> None:
    db.execute(
        "CREATE CONSTRAINT table_id IF NOT EXISTS FOR (n:Table) REQUIRE n.id IS UNIQUE"
    )


def tables(path: Path) -> list[str]:
    """The names of the Table nodes in the closed store at ``path``."""
    db = relate.connect(str(path), read_only=True)
    try:
        return sorted(
            row["name"] for row in db.execute("MATCH (t:Table) RETURN t.name AS name")
        )
    finally:
        db.close()


def tables_in(context: Writer) -> list[str]:
    """The names of the Table nodes in a writer's candidate."""
    rows = context.execute("MATCH (t:Table) RETURN t.name AS name")
    return sorted(row["name"] for row in rows)


def create_tables() -> list[str]:
    """Create the lease and the history under the process's table prefix, with
    the migration steps of exactly those two tables run as direct DDL, and
    give the graph store its generation 0. Returns the step ids applied.

    Raises :class:`Unexpected` when either table exists: a scenario's lineage
    is its own, and tables that are there already are somebody else's.
    """
    wanted = {s.job_lease.name, s.ontology_checkpoint.name}
    existing = sorted(wanted & set(inspect(get_engine()).get_table_names()))
    check(
        not existing,
        f"{', '.join(existing)} exist already: the table prefix "
        f"{s.TABLE_PREFIX!r} is in use",
    )
    ddl = migrations.DirectDDL()
    applied = []
    for step in migrations.steps():
        if step.table not in wanted:
            continue
        if step.kind == "create":
            ddl.create_table(step.table, step.sql)
        else:
            ddl.alter_table(step.table, step.sql)
        applied.append(step.id)
    check(history.ensure_generation_zero(STORE), "generation 0 was there already")
    return applied


def replay(rows: Mapping[str, Mapping[str, Any]], checkpoint_id: str) -> set[str]:
    """The operations whose tables the generation ``checkpoint_id`` has to
    hold, from the history's ``rows`` by id: those of the generations it was
    built on, and for a restored generation those of the checkpoint it was
    restored from.

    Raises :class:`Unexpected` when the chain leaves the history.
    """
    operations: set[str] = set()
    current = checkpoint_id
    while True:
        row = rows.get(current)
        check(
            row is not None and row["generation"] is not None,
            f"{current} is not a generation of the history",
        )
        if row["generation"] == 0:
            return operations
        if row["origin"]:
            source = _ORIGIN.search(row["origin"])
            check(source, f"the origin {row['origin']!r} names no checkpoint")
            current = source.group(1)
            continue
        if row["operation_id"] != FIRST_START:
            operations.add(row["operation_id"])
        current = row["parent_id"]


def flip_a_byte(directory: Path) -> str:
    """Corrupt the largest file the checkpoint's manifest lists, in place and
    without changing its length; returns the file's name."""
    document, _ = manifest.read(directory)
    entry = max(document.files, key=lambda found: found.length)
    path = directory / entry.name
    content = bytearray(path.read_bytes())
    content[len(content) // 2] ^= 0xFF
    path.write_bytes(content)
    check(
        path.stat().st_size == entry.length,
        f"{path} changed its length when it was corrupted",
    )
    return entry.name


class Instrumented:
    """The role's file store: the real one, each call timed, with the role's
    hooks run around uploads and fetches."""

    def __init__(self, inner: FileStore, run: Run) -> None:
        self.inner = inner
        self._run = run
        #: Every upload and fetch, as (method, checkpoint id).
        self.calls: list[tuple[str, str]] = []

    def upload(self, source: Path, checkpoint_id: str) -> None:
        run = self._run
        self.calls.append(("upload", checkpoint_id))
        if run.registered_at is not None:
            run.steps.add("publish.manifest", time.monotonic() - run.registered_at)
        run.reach("registered", checkpoint_id)
        with run.steps.time("publish.upload"):
            self.inner.upload(source, checkpoint_id)
        run.reach("uploaded", checkpoint_id)
        # After the hook: a role that stalls there is not verifying.
        run.uploaded_at = time.monotonic()

    def fetch(self, checkpoint_id: str, target: Path) -> None:
        self.calls.append(("fetch", checkpoint_id))
        self._run.reach("resolved", checkpoint_id)
        with self._run.steps.time("checkout.fetch"):
            self.inner.fetch(checkpoint_id, target)
        self._run.reach("fetched", checkpoint_id)

    def fetch_independent(
        self, checkpoint_id: str, target: Path, expected: Collection[str] = ()
    ) -> None:
        with self._run.steps.time("publish.verify.fetch"):
            self.inner.fetch_independent(checkpoint_id, target, expected)

    def remove(self, checkpoint_id: str) -> None:
        self.inner.remove(checkpoint_id)

    def checkpoint_ids(self) -> list[str]:
        return self.inner.checkpoint_ids()


@dataclass
class Run:
    """One role of one scenario, in this process."""

    scenario: Scenario
    role: str
    args: argparse.Namespace
    #: The store root as this process reads and writes it.
    root: Path
    #: Local disk of this process, for candidates and copies.
    scratch: Path
    control: Control
    results: Path
    holder: str
    #: The lease timings every acquisition of the scenario uses.
    lease: dict[str, float]
    #: How long to wait for a barrier or for the lease.
    wait: float
    steps: Steps = field(default_factory=Steps)
    outcome: dict[str, Any] = field(default_factory=dict)
    hooks: dict[str, Callable[[str], None]] = field(default_factory=dict)
    registered_at: float | None = None
    uploaded_at: float | None = None
    files: Instrumented = field(init=False)
    lineage: Lineage = field(init=False)

    def __post_init__(self) -> None:
        self.files = Instrumented(file_store(self.root, self.args.dataset_root), self)
        self.lineage = Lineage(
            system=self.args.system, store=STORE, files=self.files, model=MODEL
        )

    @classmethod
    def start(cls, scenario: Scenario, args: argparse.Namespace) -> Run:
        ttl = args.lease_ttl or leases.LEASE_SECONDS
        poll = args.poll_seconds or leases.POLL_SECONDS
        scratch = args.scratch or Path(tempfile.mkdtemp(prefix=f"faults-{args.role}-"))
        return cls(
            scenario=scenario,
            role=args.role,
            args=args,
            root=args.store_root,
            scratch=scratch,
            control=Control(args.store_root.parent / "control", args.role, poll),
            results=args.store_root.parent / "results",
            holder=f"{scenario.name}/{args.role}@{socket.gethostname()}:{os.getpid()}",
            lease={
                "ttl_seconds": ttl,
                "renew_seconds": ttl / 3,
                "poll_seconds": poll,
            },
            wait=args.wait_seconds,
        )

    # Barriers

    def signal(self, event: str, **facts: Any) -> None:
        """Raise this role's barrier ``<role>.<event>``."""
        self.control.signal(f"{self.role}.{event}", **facts)

    def wait_for(self, barrier: str) -> dict[str, Any]:
        return self.control.wait(barrier, self.wait)

    def block(self, event: str, **facts: Any) -> None:
        """Raise the barrier and wait to be killed from outside. Never returns."""
        # A stop that arrives as a signal has to end the process as a kill
        # does, without unwinding: an unwinding publish withdraws its upload,
        # which a killed writer never gets to do.
        for number in (signal.SIGINT, signal.SIGTERM):
            signal.signal(number, signal.SIG_DFL)
        self.signal(event, **facts)
        while True:
            time.sleep(3600)

    def result_of(self, role: str) -> dict[str, Any]:
        """The result another role of the scenario wrote before this one read it."""
        found = read_results(self.results)
        check(role in found, f"{role} left no result in {self.results}")
        return found[role]

    def child_command(self, role: str) -> list[str]:
        """The command line that runs ``role`` of this scenario on this
        process's scratch disk, with this process's store and timings."""
        command = [
            sys.executable,
            "-m",
            "auto_ontology.store.faults",
            self.scenario.name,
            *("--role", role),
            *("--store-root", str(self.root)),
            *("--table-prefix", self.args.table_prefix),
            *("--scratch", str(self.scratch)),
            *("--system", self.args.system),
            *("--lease-ttl", str(self.lease["ttl_seconds"])),
            *("--poll-seconds", str(self.lease["poll_seconds"])),
            *("--wait-seconds", str(self.wait)),
        ]
        if self.args.dataset_root is not None:
            command += ["--dataset-root", self.args.dataset_root]
        return command

    def child(self, role: str) -> subprocess.Popen[bytes]:
        """Start ``role`` as a process beside this one. It inherits the
        environment, and with it the database this process settled on."""
        return subprocess.Popen(self.child_command(role))

    # Hooks

    def once(self, point: str, hook: Callable[[str], None]) -> None:
        """Call ``hook`` with the checkpoint id the next time ``point`` is
        reached: ``registered`` (before an upload), ``uploaded`` (after it,
        before the verification), ``accepted`` (after the acceptance
        committed), ``resolved`` (before a fetch) or ``fetched`` (after it,
        before the copy is verified)."""
        self.hooks[point] = hook

    def reach(self, point: str, checkpoint_id: str) -> None:
        hook = self.hooks.pop(point, None)
        if hook is None:
            return
        started = time.monotonic()
        try:
            hook(checkpoint_id)
        finally:
            self.steps.pause(time.monotonic() - started)

    def fired(self, point: str) -> None:
        check(point not in self.hooks, f"the {point} point was never reached")

    @contextmanager
    def instrumented(self) -> Iterator[None]:
        """For the block, time the library's registration, acceptance and
        verification, and run the ``accepted`` hook after an acceptance.

        They are replaced on their modules, as the library's own tests do to
        lose a reply, and put back when the block ends.
        """
        register, accept, verify = history.register, history.accept, manifest.verify

        def timed_register(*args: Any, **kwargs: Any) -> datetime:
            self.uploaded_at = None
            with self.steps.time("publish.register"):
                registered = register(*args, **kwargs)
            self.registered_at = time.monotonic()
            return registered

        def timed_accept(
            lease: Lease, store_name: str, checkpoint_id: str, **kwargs: Any
        ) -> Head:
            if self.uploaded_at is not None:
                self.steps.add("publish.verify", time.monotonic() - self.uploaded_at)
            self.registered_at = self.uploaded_at = None
            with self.steps.time("publish.accept"):
                head = accept(lease, store_name, checkpoint_id, **kwargs)
            self.reach("accepted", checkpoint_id)
            return head

        def timed_verify(*args: Any, **kwargs: Any) -> manifest.Manifest:
            # Between an upload and its acceptance, the copy verified is the
            # publisher's download of what it uploaded.
            step = (
                "checkout.verify"
                if self.uploaded_at is None
                else "publish.verify.check"
            )
            with self.steps.time(step):
                return verify(*args, **kwargs)

        history.register, history.accept = timed_register, timed_accept
        manifest.verify = timed_verify
        try:
            yield
        finally:
            history.register, history.accept = register, accept
            manifest.verify = verify

    # The lineage

    def operation(self, number: int | str) -> str:
        return f"{self.role}-{number}"

    def setup(self, first: bool = True) -> None:
        """Create the scenario's tables at generation 0 and, with ``first``,
        publish generation 1."""
        self.outcome["schema_steps"] = create_tables()
        if first:
            head = self.first_start()
            check(head.generation == 1, f"first start made {head}")

    def first_start(self) -> Head:
        with self.steps.during(FIRST_START):
            return first_start(
                self.lineage,
                self.scratch / "first",
                schema,
                holder=self.holder,
                wait_seconds=self.wait,
                **self.lease,
            )

    @contextmanager
    def writer(self, base: str = "writer") -> Iterator[Writer]:
        """A writer context on ``<scratch>/<base>``, waiting for the lease."""
        with writer(
            self.lineage,
            self.scratch / base,
            holder=self.holder,
            wait_seconds=self.wait,
            **self.lease,
        ) as context:
            yield context

    def add(self, context: Writer, number: int | str) -> str:
        """Commit this role's operation ``number`` to the candidate, without
        publishing; returns the operation id."""
        operation = self.operation(number)
        context.execute("CREATE (:Table {id: $name, name: $name})", {"name": operation})
        return operation

    def publish(self, context: Writer, number: int | str) -> Head:
        operation = self.operation(number)
        with self.steps.during(operation), self.steps.time("publish.total"):
            return context.publish(operation)

    def write(self, context: Writer, number: int | str) -> Head:
        """:meth:`add` and :meth:`publish`, expected to be accepted."""
        self.add(context, number)
        return self.publish(context, number)

    def checkout(self, name: str) -> Checkout:
        with self.steps.time("checkout.total"):
            return checkout(self.lineage, self.scratch / name)

    def freeze(self, lease: Lease) -> None:
        """Stop ``lease`` from being renewed, as when its holder stalls: the
        lease runs out by the database's clock while the holder still believes
        it has it."""
        # The renewing thread calls lease.renew(); an attribute of the
        # instance is found before the method.
        lease.renew = lambda: True

    def refused(self, kind: type[E], action: Callable[[], object]) -> E:
        """Run ``action``, which has to raise ``kind``; returns what it raised."""
        try:
            action()
        except kind as problem:
            return problem
        raise Unexpected(f"expected {kind.__name__}, and nothing was refused")

    def upload_of(self, operation: str) -> dict[str, Any]:
        """The history's one row for ``operation``."""
        found = [row for row in history.rows(STORE) if row["operation_id"] == operation]
        check(len(found) == 1, f"{len(found)} rows for the operation {operation}")
        return found[0]

    def database_time(self) -> datetime:
        return store().query_read(select(_db.NOW.label("now")))[0]["now"]

    def sleep_until(self, moment: datetime) -> None:
        """Sleep until ``moment`` by the database's clock, which is the one
        clock the processes of a scenario share."""
        remaining = (moment - self.database_time()).total_seconds()
        if remaining > 0:
            time.sleep(remaining)


def _described(row: Mapping[str, Any]) -> dict[str, Any]:
    keys = ("id", "state", "generation", "epoch", "parent_id", "operation_id", "origin")
    return {key: row[key] for key in keys}


def audit(
    run: Run, *, operations: Collection[str], generation: int, epoch: int = 0
) -> dict[str, Any]:
    """Resolve, verify and open the head as a fresh reader does, and check the
    lineage against its history. Returns what was found, also kept in the
    role's outcome.

    Expected: one ordered accepted history, with generations 0 to
    ``generation`` each built on the one before; the head at
    (``epoch``, ``generation``) holding exactly ``operations``, which is also
    what replaying its accepted operations gives; and every generation the
    history still calls accepted opening from this process with its replayed
    state. Nothing is read by listing: a directory the history did not accept
    is never opened.
    """
    rows = history.rows(STORE)
    by_id = {row["id"]: row for row in rows}
    numbered = sorted(
        (row for row in rows if row["generation"] is not None),
        key=lambda row: row["generation"],
    )
    check(
        [row["generation"] for row in numbered] == list(range(len(numbered))),
        f"the generations are {[row['generation'] for row in numbered]}",
    )
    for row in rows:
        check(
            (row["generation"] is None) == (row["state"] in (UPLOADING, ABANDONED)),
            f"checkpoint {row['id']} is {row['state']} at generation "
            f"{row['generation']}",
        )
    for before, after in zip(numbered, numbered[1:]):
        check(
            after["parent_id"] == before["id"] and after["epoch"] >= before["epoch"],
            f"generation {after['generation']} was not built on generation "
            f"{before['generation']}",
        )

    head = history.head(STORE)
    check(
        head.id == numbered[-1]["id"] and numbered[-1]["state"] == ACCEPTED,
        f"the head {head} is not the last generation of the history",
    )
    check(
        head.position == (epoch, generation),
        f"the head is at {head.position}, expected {(epoch, generation)}",
    )
    copy = run.checkout("head")
    check(copy.head == head, f"checked out {copy.head}, the head is {head}")
    with run.steps.time("open"):
        found = tables(copy.path)
    check(
        set(found) == replay(by_id, head.id) == set(operations),
        f"the head holds {found}, its history replays to "
        f"{sorted(replay(by_id, head.id))}, expected {sorted(operations)}",
    )

    retained = [row for row in numbered[1:-1] if row["state"] == ACCEPTED]
    for row in retained:
        target = run.scratch / "retained" / row["id"]
        was = Head(row["id"], row["generation"], row["epoch"], row["manifest_digest"])
        try:
            fetch_verified(run.lineage, was, target)
        except CheckpointError as problem:
            raise Unexpected(
                f"the history calls generation {row['generation']} accepted, and "
                f"it does not open: {problem}"
            ) from problem
        held = tables(target)
        check(
            set(held) == replay(by_id, row["id"]),
            f"generation {row['generation']} holds {held}, its history replays "
            f"to {sorted(replay(by_id, row['id']))}",
        )

    directories = {
        checkpoint_id: by_id[checkpoint_id]["state"] if checkpoint_id in by_id else None
        for checkpoint_id in run.files.checkpoint_ids()
    }
    for row in [*retained, numbered[-1]]:
        check(
            directories.get(row["id"]) == ACCEPTED,
            f"generation {row['generation']} has no directory in the store root",
        )
    found_out = {
        "head": {"id": head.id, "generation": head.generation, "epoch": head.epoch},
        "tables": found,
        "history": [_described(row) for row in rows],
        "retained_opened": [row["generation"] for row in retained],
        "directories": directories,
    }
    run.outcome.update(found_out)
    return found_out
