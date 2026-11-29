# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The fault scenarios, as a driver sees them.

A driver is whatever starts the roles: a test with local processes, or one
that runs each role as a job in a pod. It needs no knowledge of a scenario
beyond its entry here:

1. Give the scenario a store root and a table prefix that nothing else uses.
2. For each phase in order, start every role of the phase at once, each with
   the scenario's arguments, and wait until all of them have exited with 0.
3. If the scenario has a ``kill``, wait for the file
   ``<control>/<barrier>.json`` instead, kill that role from outside, and
   expect neither an exit status of 0 nor a result from it.
4. Afterwards every ``<results>/<role>.json`` but a killed role's says
   ``"ok": true``, and every role started and not killed has one. A scenario
   with a ``gap`` is the exception: it states what the plan requires and the
   library does not do yet, so it is expected to fail, in the way its gap
   says, until the library closes it.

The roles of a phase order themselves through barriers, so a driver never
sequences inside a phase. Importing this module touches neither the database
nor the schema.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

#: Where a writer can block to be killed: after registering and before the
#: upload, after the upload and before the acceptance, right after the
#: acceptance.
KILL_POINTS = ("registered", "uploaded", "accepted")


@dataclass(frozen=True)
class Kill:
    """The role to kill from outside, once it has raised ``barrier``."""

    role: str
    barrier: str


@dataclass(frozen=True)
class Scenario:
    name: str
    shows: str
    phases: tuple[tuple[str, ...], ...]
    kill: Kill | None = None
    #: Roles that another role starts as a process beside itself, because they
    #: have to share its local disk. A driver never starts them. One that its
    #: parent does not kill leaves a result like any other role.
    children: tuple[str, ...] = ()
    #: What the plan requires here that the library does not do yet.
    gap: str | None = None

    @property
    def roles(self) -> tuple[str, ...]:
        """Every role a driver starts, in phase order."""
        return tuple(role for phase in self.phases for role in phase)

    def to_json(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "shows": self.shows,
            "phases": [list(phase) for phase in self.phases],
            "kill": None
            if self.kill is None
            else {"role": self.kill.role, "barrier": self.kill.barrier},
            "children": list(self.children),
            "gap": self.gap,
        }


def _killed(point: str, shows: str) -> Scenario:
    return Scenario(
        name=f"kill-{point}",
        shows=shows,
        phases=(("writer",), ("reader",), ("successor",), ("final-reader",)),
        kill=Kill("writer", f"writer.at-{point}"),
    )


_ALL = (
    Scenario(
        name="stalled-writer",
        shows=(
            "a writer stalls through its lease's expiry after its upload, a second "
            "writer is accepted, and the first is refused when it resumes"
        ),
        phases=(("writer", "second-writer"), ("reader",)),
    ),
    Scenario(
        name="stalled-collector",
        shows=(
            "a collector reads the history and stalls through its lease's expiry; "
            "the head accepted meanwhile survives its return"
        ),
        phases=(("collector", "writer"), ("reader",)),
    ),
    Scenario(
        name="first-start-race",
        shows="two first starts from generation 0 make exactly one generation 1",
        phases=(("starter-a", "starter-b"), ("reader",)),
    ),
    _killed("registered", "a writer killed after registering, before its upload"),
    _killed("uploaded", "a writer killed after its upload, before the acceptance"),
    _killed("accepted", "a writer killed right after the acceptance"),
    Scenario(
        name="lost-reply",
        shows=(
            "the reply to an acceptance is lost after the commit, and the outcome "
            "is settled from the history"
        ),
        phases=(("writer",), ("reader",)),
    ),
    Scenario(
        name="dirty-candidate",
        shows=(
            "a writer restarts on a candidate with a committed, unpublished "
            "change, which the next publication does not contain"
        ),
        phases=(("writer",), ("reader",)),
        children=("crasher",),
    ),
    Scenario(
        name="reader-copying",
        shows="two publications while a reader is copying, before and after its copy",
        phases=(("writer", "copier"), ("reader",)),
    ),
    Scenario(
        name="installers",
        shows=(
            "one id installed at once by two threads and by two processes, and an "
            "older generation asked for after a newer one"
        ),
        phases=(("installer",), ("reader",)),
        children=("second-installer",),
    ),
    Scenario(
        name="corrupt-upload",
        shows=(
            "an upload corrupted without changing a file's length is refused and "
            "the head stays"
        ),
        phases=(("writer",), ("reader",)),
    ),
    Scenario(
        name="garbage",
        shows=(
            "collection against an upload in flight, then mark and delete in two "
            "processes with a directory the history does not know"
        ),
        phases=(("writer", "collector"), ("sweeper",), ("reader",)),
    ),
    Scenario(
        name="restore",
        shows="a restore from a history id and one from a checkpoint directory",
        phases=(("restorer",), ("reader",)),
    ),
    Scenario(
        name="restore-lost",
        shows=(
            "a restore from a directory after the head's own directory was lost: "
            "a head is there again, and the history says which generation is lost"
        ),
        phases=(("restorer",), ("reader",)),
        gap=(
            "D12, recovery epoch: a restore has to mark the rows whose directory "
            "is gone as lost. restore() marks nothing, so the history still calls "
            "the lost generation accepted"
        ),
    ),
)

SCENARIOS: dict[str, Scenario] = {scenario.name: scenario for scenario in _ALL}
