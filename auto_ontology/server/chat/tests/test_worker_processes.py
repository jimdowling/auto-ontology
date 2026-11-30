# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Chat workers as the processes they are, with the ontology in the graph
store: which generation each one opens, and what a chat in flight answers
from while the app serves a newer one.

Each worker is a spawned process that imports the agent, a few seconds
apiece. The workers run graph mode on either leg of the suite: what they
read does not depend on which modules the test process aliases.
"""

from __future__ import annotations

import os
import re
import threading
import uuid
from pathlib import Path

import pytest

from auto_ontology import _dal_switch
from auto_ontology.server import capacity
from auto_ontology.server.chat import router
from auto_ontology.server.chat import worker as worker_module
from auto_ontology.server.models import AnswerSources
from auto_ontology.store.testing import AppGraph
from auto_ontology.store.tests.support import wait_for

pytestmark = pytest.mark.skipif(
    not Path("/proc/self/fd").is_dir(), reason="reads a process's open files"
)

#: Seconds a worker may take to import the agent and open its generation.
START_SECONDS = 120.0


@pytest.fixture(autouse=True)
def _workers_in_graph_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(_dal_switch.VARIABLE, _dal_switch.GRAPH)


def _open_in(worker: worker_module.PrewarmedWorker, directory: Path) -> bool:
    """Whether the worker's process holds a file under ``directory`` open."""
    pid = worker._proc.pid
    opened = []
    for fd in os.listdir(f"/proc/{pid}/fd"):
        try:
            opened.append(os.readlink(f"/proc/{pid}/fd/{fd}"))
        except OSError:
            continue
    return any(target.startswith(f"{directory}{os.sep}") for target in opened)


def _ready_standby(pool: worker_module.WarmPool, generation: str) -> bool:
    standby = pool._standby
    return standby is not None and standby.generation == generation


def test_a_chat_in_flight_answers_from_its_generation_while_a_new_one_replaces_the_standby(
    app_graph: AppGraph,
) -> None:
    from auto_ontology.dal import settings as acronyms

    service = app_graph.service
    first = service.head
    pool = worker_module.start_pool(service)
    try:
        wait_for(lambda: _ready_standby(pool, first.id), START_SECONDS)
        chat = pool.acquire()
        assert chat.pinned is not None
        first_directory = Path(chat.pinned.path)
        assert _open_in(chat, first_directory)

        with app_graph.seed("second"):
            acronyms.create_acronym("MRR", "monthly recurring revenue")
        second = service.head
        wait_for(lambda: _ready_standby(pool, second.id), START_SECONDS)
        standby = pool._standby
        assert standby is not None
        assert _open_in(standby, first_directory.parent / second.id)
        assert not _open_in(standby, first_directory)
        assert _open_in(chat, first_directory)

        # The question runs to its end in the worker, which has neither a
        # model nor a source here, and its record names the generation the
        # worker read.
        capacity.acquire()
        slot = router._Slot(
            key=str(uuid.uuid4()),
            worker=chat,
            user_id=None,
            conversation_id=None,
            analytics_id=None,
            question="How many customers?",
            client_alive=threading.Event(),
            cancelled=threading.Event(),
            released=threading.Event(),
            graph=service,
        )
        chat.submit(slot.question)
        router._pump(slot)

        [ended] = [event for event in slot.buffer if event["type"] == "error"]
        record = AnswerSources.model_validate(ended["sources"])
        assert record.ontology_generation == first.id != service.head.id
        # Released to a pool that serves a newer generation: killed, and its
        # generation goes with it.
        assert not chat.is_alive()
        wait_for(lambda: not first_directory.exists())
        assert pool._standby is standby and standby.is_alive()
    finally:
        worker_module.shutdown_pool()


def test_a_worker_with_no_graph_bound_fails_to_start_instead_of_answering_without_it() -> (
    None
):
    worker = worker_module.PrewarmedWorker()
    try:
        assert worker.drain_until_ready(timeout=START_SECONDS) is False
        assert worker.startup_error is not None
        assert re.search(r"no graph (is )?bound", worker.startup_error)
    finally:
        worker.kill()
