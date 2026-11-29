# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What a small edit through the graph service costs at the reference size,
step by step.

Not collected with the suite: it takes about a minute and asserts no
threshold. Run it by naming the file, with the suite's environment:

    uv run pytest auto_ontology/store/tests/serving_timing.py -s -p no:cacheprovider

The store root is a local directory, so ``publish`` is the floor of what a
store root on HopsFS costs, and the rows that leave it out are what the app's
own pod contributes.

A second pass prints what a request that reads waits while writes go on. No
read waits for a write's lock, and relate 1.4.0 holds the interpreter lock
through every open and close, so that wait is the length of the opens and
closes a write makes. The requests are due at a steady rate and each is
timed from when it was due, so a stall counts for every request that fell
into it and not for the one that happened to be running.
"""

from __future__ import annotations

import math
import os
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest

from auto_ontology.store import history
from auto_ontology.store.lineage import Lineage, new_checkpoint_id
from auto_ontology.store.serving import GraphService
from auto_ontology.store.tests import support
from auto_ontology.store.writer import writer

EDITS = 20
#: The writes of the second pass, during which a reader measures its waits.
EDITS_WITH_READS = 10
#: Seconds between two requests of the reader.
READ_EVERY = 0.01
#: A read that took longer than this many seconds waited for something.
SLOW_READ = 0.1

#: The rows of the report: a step of :attr:`Write.steps
#: <auto_ontology.store.serving.Write.steps>`, or ``local``, and its label.
STEPS = {
    "lease": "lease",
    "bring_up": "bring-up",
    "copy": "copy to candidate",
    "open": "open",
    "transaction": "transaction",
    "commit_close": "commit and close",
    "open_closed": "open closed and count",
    "install": "install",
    "swap": "reader swap",
    "release": "lease release",
    "local": "whole without publish",
    "publish": "publish",
    "total": "whole",
}


def measure(service: GraphService, edits: int) -> dict[str, list[float]]:
    """Publish ``edits`` writes of one node each through ``service``; returns
    the seconds of every row of :data:`STEPS`, per write."""
    samples: dict[str, list[float]] = {step: [] for step in STEPS}
    for _ in range(edits):
        name = new_checkpoint_id()
        with service.writing(f"timing-{name}") as tx:
            tx.write("CREATE (:Table {id: $name, name: $name})", {"name": name})
        steps = {**tx.steps, "local": tx.steps["total"] - tx.steps["publish"]}
        for step in STEPS:
            samples[step].append(steps[step])
    return samples


@contextmanager
def reads_meanwhile(service: GraphService) -> Iterator[list[float]]:
    """Read through ``service`` for the block, a request every
    :data:`READ_EVERY` seconds on a thread of its own; yields the seconds from
    when each request was due to its answer, complete once the block has
    ended."""
    waits: list[float] = []
    done = threading.Event()

    def read() -> None:
        due = time.monotonic()
        while not done.is_set():
            time.sleep(max(due - time.monotonic(), 0.0))
            with service.reading() as view:
                view.read("MATCH (t:Table) RETURN count(t) AS n")
            waits.append(time.monotonic() - due)
            due += READ_EVERY

    reader = threading.Thread(target=read, name="timing-reader")
    reader.start()
    try:
        yield waits
    finally:
        done.set()
        reader.join()


def _percentile(values: list[float], percent: int) -> float:
    """By nearest rank: of 20 values, the 10th and the 19th."""
    ordered = sorted(values)
    return ordered[max(math.ceil(percent / 100 * len(ordered)), 1) - 1]


def report(samples: dict[str, list[float]]) -> str:
    lines = [f"{'step':<24}{'p50 ms':>10}{'p95 ms':>10}"]
    for step, label in STEPS.items():
        p50, p95 = (1000 * _percentile(samples[step], p) for p in (50, 95))
        lines.append(f"{label:<24}{p50:>10.1f}{p95:>10.1f}")
    return "\n".join(lines)


def report_reads(label: str, waits: list[float]) -> str:
    """One line on the requests of :func:`reads_meanwhile`."""
    p50, p95 = (1000 * _percentile(waits, p) for p in (50, 95))
    slow = sum(wait > SLOW_READ for wait in waits)
    return (
        f"{label:<24}{p50:>10.1f}{p95:>10.1f}{1000 * max(waits):>10.1f}"
        f"{len(waits):>8}{100 * slow / len(waits):>9.0f} %"
    )


@pytest.mark.database
def test_print_the_steps_of_a_write_at_the_reference_size(
    started: Lineage, tmp_path: Path
) -> None:
    # Here, not at the top: it brings the fault runtime in, which the suite's
    # own process otherwise never imports.
    from auto_ontology.store.faults.roles import _load_reference

    with writer(started, tmp_path / "load", **support.QUICK) as context:
        _load_reference(context)
        loaded = context.publish("reference-size")
    row = history.row(loaded.id)

    with GraphService(started, tmp_path / "app", holder="timing") as service:
        samples = measure(service, EDITS)
        with reads_meanwhile(service) as idle:
            time.sleep(2)
        with reads_meanwhile(service) as writing:
            measure(service, EDITS_WITH_READS)

    print(
        f"\n{row['node_count']} nodes, {row['relationship_count']} relationships, "
        f"{EDITS} writes of one node each, local file store, "
        f"RELATE_LOAD_THREADS={os.environ['RELATE_LOAD_THREADS']}"
    )
    print(report(samples))
    print(
        f"\n{'a request that reads':<24}{'p50 ms':>10}{'p95 ms':>10}{'max ms':>10}"
        f"{'n':>8}   over {1000 * SLOW_READ:.0f} ms"
    )
    print(report_reads("with no write", idle))
    print(report_reads(f"during {EDITS_WITH_READS} writes", writing))
