# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What the lineage tests and their helper processes share."""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

import relate

from auto_ontology.store.files import FileStore, LocalFileStore
from auto_ontology.store.lineage import Lineage

if TYPE_CHECKING:
    from auto_ontology.store.serving import GraphService

SYSTEM = "sales-ontology"
MODEL = 1

#: Lease timings for tests that never wait for an expiry.
QUICK = {"poll_seconds": 0.05}
#: A lease that is not renewed and expires soon: its holder has "stalled".
STALLED = {"ttl_seconds": 2.0, "renew_seconds": 3600.0, "poll_seconds": 0.05}
#: A head check that never comes round in a test.
NO_HEAD_CHECK = 3600.0

#: Connections as the ``opened`` fixture records them: (directory name,
#: read-only, connection).
Opened = list[tuple[str, bool, relate.Connection]]


def lineage_at(
    root: Path, files: FileStore | None = None, system: str = SYSTEM
) -> Lineage:
    return Lineage(
        system=system, store="graph", files=files or LocalFileStore(root), model=MODEL
    )


def service_at(lineage: Lineage, base: Path, **options: Any) -> GraphService:
    """The app's graph service as the tests run it, not started: held as
    ``app``, and with no head check unless ``follow_seconds`` says so."""
    # Here, not at the top: the helper processes import this module too.
    from auto_ontology.store.serving import GraphService

    settings = {"follow_seconds": NO_HEAD_CHECK, **QUICK, **options}
    return GraphService(lineage, base, holder="app", **settings)


def schema(db: relate.Connection) -> None:
    db.execute(
        "CREATE CONSTRAINT table_id IF NOT EXISTS FOR (n:Table) REQUIRE n.id IS UNIQUE"
    )


def add_table(context: Any, name: str) -> None:
    context.execute("CREATE (:Table {id: $name, name: $name})", {"name": name})


def tables(path: Path) -> list[str]:
    """The names of the Table nodes in the closed store at ``path``."""
    db = relate.connect(str(path), read_only=True)
    try:
        return sorted(
            row["name"] for row in db.execute("MATCH (t:Table) RETURN t.name AS name")
        )
    finally:
        db.close()


def wait_for(condition: Callable[[], bool], seconds: float = 30.0) -> None:
    deadline = time.monotonic() + seconds
    while not condition():
        if time.monotonic() > deadline:
            raise TimeoutError("the condition did not come true")
        time.sleep(0.02)


class Hooked:
    """A file store that calls ``before`` and ``after`` around one of the
    methods of the store it wraps, with the checkpoint id."""

    def __init__(
        self,
        inner: FileStore,
        method: str,
        before: Callable[[str], None] | None = None,
        after: Callable[[str], None] | None = None,
    ) -> None:
        self._inner = inner
        self._method = method
        self._before = before
        self._after = after
        self.calls: list[str] = []

    def __getattr__(self, name: str) -> Any:
        target = getattr(self._inner, name)
        if name != self._method:
            return target

        def hooked(*args: Any) -> Any:
            checkpoint_id = next(arg for arg in args if isinstance(arg, str))
            self.calls.append(checkpoint_id)
            if self._before is not None:
                self._before(checkpoint_id)
            result = target(*args)
            if self._after is not None:
                self._after(checkpoint_id)
            return result

        return hooked
