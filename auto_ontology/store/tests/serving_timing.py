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
"""

from __future__ import annotations

import math
import os
from pathlib import Path

import pytest

from auto_ontology.store import history
from auto_ontology.store.lineage import Lineage, new_checkpoint_id
from auto_ontology.store.serving import GraphService
from auto_ontology.store.tests import support
from auto_ontology.store.writer import writer

EDITS = 20

#: The rows of the report: a step of :attr:`Write.steps
#: <auto_ontology.store.serving.Write.steps>`, or ``local``, and its label.
STEPS = {
    "lease": "lease",
    "bring_up": "bring-up",
    "copy": "copy to candidate",
    "open": "open",
    "transaction": "transaction",
    "commit_close": "commit and close",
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

    print(
        f"\n{row['node_count']} nodes, {row['relationship_count']} relationships, "
        f"{EDITS} writes of one node each, local file store, "
        f"RELATE_LOAD_THREADS={os.environ['RELATE_LOAD_THREADS']}"
    )
    print(report(samples))
