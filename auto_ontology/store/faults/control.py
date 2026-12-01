# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Barriers, results and timings: how the roles of a scenario coordinate and report.

A barrier is a marker file ``<control>/<name>.json``, raised once and never
lowered, with a few facts for those who wait on it. Files and not rows of a
table, for three reasons. A driver outside the pods, with neither the mount
nor a database user of the project, waits on them through the same dataset
API it reads the results with. A barrier does not go through the database
whose lease and history are under test. And the same code runs over a local
directory and over a HopsFS mount.

Every file here is written once, under a name never used before, as a
temporary file renamed into place: a HopsFS mount keeps what it has read under
a path, and a reader must never meet half a file.
"""

from __future__ import annotations

import json
import os
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

FAILED_PREFIX = "FAILED-"
_SUFFIX = ".json"


class BarrierTimeout(RuntimeError):
    """The barrier was not raised before the deadline."""


class RoleFailed(RuntimeError):
    """Another role of the scenario reported a failure while this one waited."""


def write_json(path: Path, document: dict[str, Any]) -> None:
    """Write ``document`` so that ``path`` appears complete or not at all."""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    partial.write_text(json.dumps(document, indent=1, sort_keys=True, default=str))
    os.rename(partial, path)


class Control:
    """The barriers of one scenario, for one role."""

    def __init__(self, directory: Path, role: str, poll_seconds: float) -> None:
        self.directory = directory
        self.role = role
        self.poll_seconds = poll_seconds

    def signal(self, name: str, **facts: Any) -> None:
        """Raise the barrier ``name``, with ``facts`` for those who wait on it."""
        write_json(self.directory / f"{name}{_SUFFIX}", facts)

    def fail(self, error: str) -> None:
        """Tell the roles that wait on a barrier that this one has failed."""
        write_json(
            self.directory / f"{FAILED_PREFIX}{self.role}{_SUFFIX}", {"error": error}
        )

    def wait(self, name: str, seconds: float) -> dict[str, Any]:
        """Wait until the barrier ``name`` is raised and return its facts.

        Raises :class:`RoleFailed` as soon as any role has reported a failure,
        and :class:`BarrierTimeout` after ``seconds``.
        """
        deadline = time.monotonic() + seconds
        wanted = f"{name}{_SUFFIX}"
        while True:
            names = self._names()
            if wanted in names:
                return json.loads((self.directory / wanted).read_text())
            failed = sorted(
                found.removeprefix(FAILED_PREFIX).removesuffix(_SUFFIX)
                for found in names
                if found.startswith(FAILED_PREFIX)
            )
            if failed:
                raise RoleFailed(
                    f"{', '.join(failed)} failed while {self.role} waited for {name}"
                )
            if time.monotonic() >= deadline:
                raise BarrierTimeout(
                    f"{self.role} waited {seconds:.0f} s for the barrier {name}"
                )
            time.sleep(self.poll_seconds)

    def _names(self) -> set[str]:
        # A listing, never a stat of the one name: a mount may remember that a
        # name it was asked for did not exist.
        try:
            return set(os.listdir(self.directory))
        except FileNotFoundError:
            return set()


class Steps:
    """Wall-clock timings of a role's steps, in the order they ended."""

    def __init__(self) -> None:
        self.recorded: list[dict[str, Any]] = []
        self._during: str | None = None
        self._paused = 0.0

    def add(self, step: str, seconds: float, failed: bool = False) -> None:
        entry: dict[str, Any] = {"step": step, "seconds": round(seconds, 6)}
        if self._during is not None:
            entry["during"] = self._during
        if failed:
            entry["failed"] = True
        self.recorded.append(entry)

    def pause(self, seconds: float) -> None:
        """Take ``seconds`` out of every step being timed: a role stalled on
        purpose, which is no part of what the step costs."""
        self._paused += seconds

    @contextmanager
    def time(self, step: str) -> Iterator[None]:
        """Record how long the block took, marked ``failed`` when it raised."""
        started, paused = time.monotonic(), self._paused
        try:
            yield
        except BaseException:
            self.add(step, self._since(started, paused), failed=True)
            raise
        self.add(step, self._since(started, paused))

    def _since(self, started: float, paused: float) -> float:
        return time.monotonic() - started - (self._paused - paused)

    @contextmanager
    def during(self, label: str) -> Iterator[None]:
        """Label the steps recorded in the block with what they were part of."""
        before, self._during = self._during, label
        try:
            yield
        finally:
            self._during = before


def write_result(directory: Path, role: str, document: dict[str, Any]) -> Path:
    path = directory / f"{role}{_SUFFIX}"
    write_json(path, document)
    return path


def read_results(directory: Path) -> dict[str, dict[str, Any]]:
    """The result of every role that wrote one, by role."""
    if not directory.is_dir():
        return {}
    return {
        entry.name.removesuffix(_SUFFIX): json.loads(entry.read_text())
        for entry in sorted(directory.iterdir())
        if entry.name.endswith(_SUFFIX) and not entry.name.startswith(".")
    }
