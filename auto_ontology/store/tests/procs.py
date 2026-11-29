# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Writers that run as processes of their own, for the tests that kill one or
race two.

    python -m auto_ontology.store.tests.procs <command> '<json arguments>'

A process tells its test how far it got by creating the file ``marker``, and
then waits to be killed.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from auto_ontology.store import history
from auto_ontology.store import publish as publishing
from auto_ontology.store.files import LocalFileStore
from auto_ontology.store.tests import support
from auto_ontology.store.writer import first_start, writer

_REPOSITORY = Path(__file__).parents[3]
_MODULE = "auto_ontology.store.tests.procs"

#: A lease the process renews while it lives, and that expires soon after it
#: is killed.
_LEASE = {"ttl_seconds": 1.5, "renew_seconds": 0.3, "poll_seconds": 0.05}


def start(command: str, **arguments: Any) -> subprocess.Popen[bytes]:
    return subprocess.Popen(
        [sys.executable, "-m", _MODULE, command, json.dumps(arguments)],
        cwd=_REPOSITORY,
    )


def run_until(marker: Path, command: str, **arguments: Any) -> subprocess.Popen[bytes]:
    """Start ``command`` and return once it has created ``marker``."""
    process = start(command, marker=str(marker), **arguments)

    def reached() -> bool:
        if process.poll() is not None:
            raise RuntimeError(f"{command} exited with {process.returncode}")
        return marker.exists()

    try:
        support.wait_for(reached, seconds=60)
    except BaseException:
        process.kill()
        raise
    return process


def kill(process: subprocess.Popen[bytes]) -> None:
    process.kill()
    assert process.wait(timeout=30) == -9


def _stall(marker: str) -> None:
    Path(marker).touch()
    while True:
        time.sleep(3600)


def _first_start(root: str, base: str, barrier: str, result: str) -> None:
    support.wait_for(Path(barrier).exists, seconds=60)
    head = first_start(
        support.lineage_at(Path(root)),
        Path(base),
        support.schema,
        wait_seconds=60,
        **support.QUICK,
    )
    Path(result).write_text(json.dumps([head.id, head.generation]))


def _write_and_stall(root: str, base: str, table: str, stall: str, marker: str) -> None:
    """Add ``table`` and publish, stopping for good at ``stall``: ``committed``
    (before the publish), ``registered`` (before the upload), ``uploaded``
    (before the acceptance) or ``accepted`` (right after it)."""
    files = LocalFileStore(Path(root))
    if stall == "registered":
        files = support.Hooked(files, "upload", before=lambda _: _stall(marker))
    if stall == "uploaded":
        files = support.Hooked(files, "upload", after=lambda _: _stall(marker))
    if stall == "accepted":
        accept = history.accept

        def accept_and_stall(*args: Any, **kwargs: Any) -> None:
            accept(*args, **kwargs)
            _stall(marker)

        publishing.history.accept = accept_and_stall
    with writer(support.lineage_at(Path(root), files), Path(base), **_LEASE) as context:
        support.add_table(context, table)
        if stall == "committed":
            _stall(marker)
        context.publish()
    raise AssertionError(f"never stalled at {stall}")


if __name__ == "__main__":
    {"first-start": _first_start, "write-and-stall": _write_and_stall}[sys.argv[1]](
        **json.loads(sys.argv[2])
    )
