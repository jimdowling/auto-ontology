# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What one chat worker's graph costs in memory at the reference size, and so
what four chats cost.

Not collected with the suite: it builds the catalog's reference store (about
36,800 nodes and 87,900 relationships, ``dal_graph/tests/catalog_timing.py``)
and spawns workers, a minute or two in all, and asserts no threshold. Run it
by naming the file, with the suite's environment:

    uv run pytest auto_ontology/server/chat/tests/worker_memory.py -s -p no:cacheprovider

It prints, in MB of resident memory:

  open only     a process that opens the generation read-only as a worker
                does, before the open, after it, and after reading every
                node, relationship and column property once
  worker        a chat worker ready to ask, pinned to the generation, and
                one with no graph (``AUTO_ONTOLOGY_DAL=sql``)
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from auto_ontology import _dal_switch
from auto_ontology.server.chat import worker as worker_module
from auto_ontology.store import context, history
from auto_ontology.store.testing import AppGraph
from auto_ontology.store.writer import writer

_OPEN_ONLY = """
import json, sys
from pathlib import Path


def rss():
    with open("/proc/self/status") as status:
        for line in status:
            if line.startswith("VmRSS"):
                return int(line.split()[1]) / 1024


import relate
from auto_ontology.store import context

sizes = {"before": rss()}
with context.reading_snapshot(Path(sys.argv[1])):
    sizes["opened"] = rss()
    graph = context.graph()
    graph.read("MATCH (n) RETURN count(n) AS n")
    graph.read("MATCH ()-[r]->() RETURN count(r) AS n")
    graph.read(
        "MATCH (c:Column) RETURN c.name AS name, c.description AS description, "
        "c.sample_values AS samples"
    )
    sizes["read"] = rss()
print(json.dumps(sizes))
"""


def _rss(pid: int) -> float:
    with open(f"/proc/{pid}/status") as status:
        for line in status:
            if line.startswith("VmRSS"):
                return int(line.split()[1]) / 1024
    raise LookupError(f"no VmRSS for process {pid}")


def _ready_worker_rss(service: object | None) -> float:
    worker = worker_module.PrewarmedWorker(service)  # type: ignore[arg-type]
    try:
        assert worker.drain_until_ready(timeout=300), worker.startup_error
        return _rss(worker._proc.pid)
    finally:
        worker.kill()


def test_print_the_memory_of_a_workers_graph_at_the_reference_size(
    app_graph: AppGraph,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from auto_ontology.dal_graph.tests import catalog_timing

    with (
        writer(
            app_graph.lineage,
            tmp_path / "load",
            lease_name=app_graph.lease_name,
            poll_seconds=0.05,
        ) as job,
        context.job(job, "ingest"),
    ):
        catalog_timing._load_relate(catalog_timing._catalog())
        job.publish("reference-size")
    head = app_graph.service.catch_up()
    row = history.row(head.id)

    with app_graph.service.reading() as served:
        opened = json.loads(
            subprocess.run(
                [sys.executable, "-c", _OPEN_ONLY, str(served.path)],
                check=True,
                capture_output=True,
                text=True,
                env={**os.environ, "RELATE_LOAD_THREADS": "1"},
            ).stdout
        )

    monkeypatch.setenv(_dal_switch.VARIABLE, _dal_switch.GRAPH)
    pinned = _ready_worker_rss(app_graph.service)
    monkeypatch.setenv(_dal_switch.VARIABLE, _dal_switch.SQL)
    bare = _ready_worker_rss(None)

    print(
        f"\n{row['node_count']} nodes, {row['relationship_count']} relationships"
        "\nresident MB"
        f"\n  open only: before {opened['before']:.0f}, opened {opened['opened']:.0f}, "
        f"after reading all {opened['read']:.0f}"
        f"\n  worker ready: pinned {pinned:.0f}, no graph {bare:.0f}"
    )
