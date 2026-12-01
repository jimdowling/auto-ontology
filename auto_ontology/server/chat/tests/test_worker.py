# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the prewarmed chat worker's request loop."""

import threading
import time
from collections.abc import Callable
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from pytest import MonkeyPatch

from auto_ontology.server.chat import settings_dal
from auto_ontology.server.chat import worker as worker_module
from auto_ontology.server.chat.entity_phase import Outcome
from auto_ontology.store import context
from auto_ontology.store.context import GraphNotBoundError, Refusals
from auto_ontology.store.testing import AppGraph


class _FakeQueue:
    """Queue stub: yields queued messages, then ends the loop like a closed pipe."""

    def __init__(self, items: list[Any] | None = None) -> None:
        self._items = list(items or [])
        self.puts: list[Any] = []

    def get(self) -> Any:
        if self._items:
            return self._items.pop(0)
        # The real loop returns when the pipe closes; this ends the test cleanly.
        raise EOFError

    def put(self, item: Any) -> None:
        self.puts.append(item)


class _Phase:
    """The first phase, answering with ``outcome`` and recording its calls."""

    def __init__(self, outcome: Outcome) -> None:
        self.outcome = outcome
        self.calls: list[tuple[str, bool, str | None]] = []

    def run(
        self, question: str, *, read_personal: bool, database: str | None
    ) -> Outcome:
        self.calls.append((question, read_personal, database))
        return self.outcome


def _run_loop(
    monkeypatch: MonkeyPatch,
    connector_batches: list[list[str]],
    *,
    evidence: str | None = None,
    phase: _Phase | None = None,
    read_personal: bool = False,
    out_q: "_FakeQueue | None" = None,
    pinned: "worker_module.Pinned | None" = None,
    acronyms: Callable[[], list[dict[str, str]]] | None = lambda: [],
    connectors: Callable[[], list[Any]] | None = None,
) -> dict:
    """Drive one ASK through ``_worker_loop`` and return the agent payload it built.

    ``connector_batches`` is what successive ``get_connectors()`` calls return, so a
    worker that booted before the store was reachable can be simulated with ``[[], [...]]``.
    ``connectors`` replaces ``get_connectors`` instead. ``acronyms`` replaces
    ``fetch_acronyms``; ``None`` keeps it.
    """
    # Importing the agent module builds LLM clients at import time and lets an
    # EnvironmentError escape when no key is configured. Stub the factories before that
    # import is triggered below; the clients are never used, since stream_agent_response
    # is replaced too. (Patching the env instead is not enough — model config resolution
    # is cached, so an earlier import in the same session wins.)
    monkeypatch.setattr(
        "auto_ontology.utils.llm_invoke.get_llm_client", lambda *a, **k: None
    )
    monkeypatch.setattr(
        "auto_ontology.utils.llm_invoke.get_non_reasoning_llm_client",
        lambda *a, **k: None,
    )

    remaining = list(connector_batches)

    def fake_get_connectors() -> list[str]:
        return remaining.pop(0) if remaining else []

    captured: dict = {}

    def fake_stream(payload: dict) -> Any:
        captured.update(payload)
        return iter(())

    monkeypatch.setattr(
        "auto_ontology.connectors.get_connectors", connectors or fake_get_connectors
    )
    monkeypatch.setattr(
        "auto_ontology.utils.get_data_objects_retriever", lambda: "data"
    )
    monkeypatch.setattr(
        "auto_ontology.utils.get_semantic_objects_retriever", lambda: "semantic"
    )
    if acronyms is not None:
        monkeypatch.setattr(
            "auto_ontology.server.chat.settings_dal.fetch_acronyms", acronyms
        )
    monkeypatch.setattr(
        "auto_ontology.server.chat.settings_dal.fetch_custom_prompts", lambda: ""
    )
    monkeypatch.setattr(
        "auto_ontology.retrieval.text_to_sql.main.stream_agent_response", fake_stream
    )

    monkeypatch.setattr(
        "auto_ontology.server.chat.entity_phase.configured",
        lambda: phase or _Phase(Outcome()),
    )

    in_q = _FakeQueue(
        [(worker_module._MSG_ASK, ("q", None, None, [], evidence, read_personal))]
    )
    worker_module._worker_loop(in_q, out_q or _FakeQueue(), pinned)
    return captured


def test_worker_reresolves_connectors_before_building_the_payload(
    monkeypatch: MonkeyPatch,
) -> None:
    """A worker that booted with no connections must heal on the next question.

    Regression: the payload was built from a reference captured *before* the lazy
    re-resolve, so rebinding the local did not reach it and every question kept
    failing with "missing required 'connectors'" until the pod restarted.
    """
    payload = _run_loop(monkeypatch, connector_batches=[[], ["healed-connector"]])

    assert payload["connectors"] == ["healed-connector"]


def test_worker_reuses_the_boot_connectors_when_they_are_present(
    monkeypatch: MonkeyPatch,
) -> None:
    """The healthy path must not re-resolve — that would query the store per question."""
    payload = _run_loop(monkeypatch, connector_batches=[["boot-connector"]])

    assert payload["connectors"] == ["boot-connector"]
    assert payload["question"] == "q"
    assert payload["evidence"] == ""


def test_worker_forwards_evidence_without_changing_question(
    monkeypatch: MonkeyPatch,
) -> None:
    payload = _run_loop(
        monkeypatch,
        connector_batches=[["boot-connector"]],
        evidence="status means accounts.status",
    )

    assert payload["question"] == "q"
    assert payload["processing_question"] == "q"
    assert payload["evidence"] == "status means accounts.status"


def test_the_entities_the_question_names_reach_the_agent_and_the_record(
    monkeypatch: MonkeyPatch,
) -> None:
    anchor = {
        "phrase": "IBM",
        "kind": "entity",
        "tbl": "accounts",
        "col": "name",
        "stored_value": "I.B.M.",
        "entity": 'Customer "IBM"',
    }
    phase = _Phase(
        Outcome(anchors=[anchor], resolutions=[{"mention": "IBM"}], skipped=None)
    )
    out_q = _FakeQueue()
    connector = type("Connector", (), {"database_name": "crm"})()

    payload = _run_loop(
        monkeypatch,
        connector_batches=[[connector]],
        phase=phase,
        read_personal=True,
        out_q=out_q,
    )

    assert payload["value_anchors"] == [anchor]
    # The standalone question, the member's right, and the only database.
    assert phase.calls == [("q", True, "crm")]
    assert (
        worker_module._TAG_EVENT,
        {
            "type": worker_module.SOURCES_EVENT,
            "entity_resolutions": [{"mention": "IBM"}],
            "entity_resolution_skipped": None,
            "connections": {},
        },
    ) in out_q.puts


def test_a_question_naming_no_entity_gets_no_anchors(monkeypatch: MonkeyPatch) -> None:
    payload = _run_loop(monkeypatch, connector_batches=[["a", "b"]])

    assert "value_anchors" not in payload


# --------------------------------------------------------------------------
# The worker's binding to the graph store
# --------------------------------------------------------------------------


def test_a_pinned_worker_reads_its_generation_after_a_newer_one_is_served(
    monkeypatch: MonkeyPatch, app_graph: AppGraph
) -> None:
    from auto_ontology.dal import settings as acronyms

    with app_graph.seed("first"):
        acronyms.create_acronym("ARR", "annual recurring revenue")
    with app_graph.service.reading() as first:
        with app_graph.seed("second"):
            acronyms.create_acronym("MRR", "monthly recurring revenue")
        assert app_graph.service.head != first.head

        payload = _run_loop(
            monkeypatch,
            connector_batches=[["boot-connector"]],
            pinned=worker_module.Pinned(str(first.path), first.head.id),
            acronyms=None,
        )

    assert payload["acronyms"] == [
        {"name": "ARR", "description": "annual recurring revenue"}
    ]


def test_the_worker_names_the_data_sources_of_its_own_generation(
    monkeypatch: MonkeyPatch, app_graph: AppGraph
) -> None:
    from auto_ontology.dal import connections

    with app_graph.seed("first"):
        connections.insert_connection(
            connection={"data_source": "pagila_before"}, database_name="pagila"
        )
    out_q = _FakeQueue()
    with app_graph.service.reading() as first:
        # The source moves to another data source while the question runs.
        with app_graph.seed("second"):
            connections.insert_connection(
                connection={"data_source": "pagila_after"}, database_name="pagila"
            )
        _run_loop(
            monkeypatch,
            connector_batches=[["boot-connector"]],
            pinned=worker_module.Pinned(str(first.path), first.head.id),
            out_q=out_q,
        )

    [sources] = [
        value
        for tag, value in out_q.puts
        if tag == worker_module._TAG_EVENT
        and value["type"] == worker_module.SOURCES_EVENT
    ]
    assert sources["connections"] == {"pagila": "pagila_before"}


class _Refusing:
    """``context.refusals`` of a process in which ``refuse()`` is a call the
    graph refused and the code that met it swallowed."""

    def __init__(self) -> None:
        self.count = 0

    def refusals(self) -> Refusals:
        return Refusals(unbound=self.count, read_only=0)

    def refuse(self) -> None:
        self.count += 1


def test_a_refusal_swallowed_at_init_fails_the_worker_instead_of_starting_it(
    monkeypatch: MonkeyPatch,
) -> None:
    refusing = _Refusing()
    monkeypatch.setattr(context, "refusals", refusing.refusals)
    out_q = _FakeQueue()

    def no_connectors_after_a_refusal() -> list[str]:
        refusing.refuse()
        return []

    payload = _run_loop(
        monkeypatch,
        connector_batches=[],
        out_q=out_q,
        connectors=no_connectors_after_a_refusal,
    )

    assert payload == {}
    [(error, message), done] = out_q.puts
    assert (error, done) == (worker_module._TAG_ERROR, (worker_module._TAG_DONE, None))
    assert message.startswith("Worker init failed: the chat worker's graph refused 1")


def test_a_refusal_swallowed_in_a_question_fails_it_instead_of_answering(
    monkeypatch: MonkeyPatch,
) -> None:
    refusing = _Refusing()
    monkeypatch.setattr(context, "refusals", refusing.refusals)
    out_q = _FakeQueue()

    def no_acronyms_after_a_refusal() -> list[dict[str, str]]:
        refusing.refuse()
        return []

    _run_loop(
        monkeypatch,
        connector_batches=[["boot-connector"]],
        out_q=out_q,
        acronyms=no_acronyms_after_a_refusal,
    )

    tags = [put[0] for put in out_q.puts]
    assert tags == [
        worker_module._TAG_READY,
        worker_module._TAG_EVENT,
        worker_module._TAG_ERROR,
        worker_module._TAG_DONE,
    ]
    assert "refused 1 call(s) with no graph bound" in out_q.puts[2][1]


def test_a_question_whose_sources_meet_no_graph_fails_instead_of_answering(
    monkeypatch: MonkeyPatch,
) -> None:
    def unbound() -> list[dict[str, Any]]:
        raise GraphNotBoundError("no graph is bound here")

    monkeypatch.setattr("auto_ontology.dal.connections.list_connections", unbound)
    out_q = _FakeQueue()

    payload = _run_loop(
        monkeypatch, connector_batches=[["boot-connector"]], out_q=out_q
    )

    assert payload == {}
    tags = [put[0] for put in out_q.puts]
    assert tags == [
        worker_module._TAG_READY,
        worker_module._TAG_ERROR,
        worker_module._TAG_DONE,
    ]
    assert out_q.puts[1][1] == "no graph is bound here"


def test_acronyms_are_not_taken_as_none_when_no_graph_is_bound(
    monkeypatch: MonkeyPatch,
) -> None:
    def unbound(**_: Any) -> list[dict[str, Any]]:
        raise GraphNotBoundError("no graph is bound here")

    monkeypatch.setattr(settings_dal.settings, "list_acronyms", unbound)

    with pytest.raises(GraphNotBoundError):
        settings_dal.fetch_acronyms()


class _FakeProc:
    """Process stub whose liveness and exit code the test controls."""

    def __init__(self, alive: bool, exitcode: int | None = None) -> None:
        self.alive = alive
        self.exitcode = exitcode

    def is_alive(self) -> bool:
        return self.alive

    def terminate(self) -> None:
        self.alive = False

    def kill(self) -> None:
        self.alive = False

    def join(self, timeout: float | None = None) -> None:
        pass


class _FakeOutQueue:
    """Outbound queue stub with the timeout semantics ``drain_until_ready`` uses."""

    def __init__(self, items: list[Any] | None = None) -> None:
        self._items = list(items or [])

    def get(self, timeout: float | None = None) -> Any:
        if self._items:
            return self._items.pop(0)
        raise worker_module.Empty

    def get_nowait(self) -> Any:
        return self.get(timeout=0)


# Captured before tests swap ``worker_module.PrewarmedWorker`` for a factory.
_PrewarmedWorker = worker_module.PrewarmedWorker


def _fake_worker(
    proc: _FakeProc, out_items: list[Any] | None = None
) -> "worker_module.PrewarmedWorker":
    """A ``PrewarmedWorker`` wired to stubs instead of a real subprocess."""
    worker = _PrewarmedWorker.__new__(_PrewarmedWorker)
    worker._proc = proc  # type: ignore[assignment]
    worker._out_q = _FakeOutQueue(out_items)  # type: ignore[assignment]
    worker._in_q = _FakeQueue()  # type: ignore[assignment]
    worker._startup_error = None
    worker._pin = ExitStack()
    worker.pinned = None
    return worker


def test_drain_returns_when_the_worker_exits_before_ready() -> None:
    """Regression: a child that died during startup left the wait blocked forever."""
    worker = _fake_worker(_FakeProc(alive=False, exitcode=1))

    assert worker.drain_until_ready() is False
    assert worker.startup_error == "worker exited during startup (exit code 1)"


def test_drain_reads_an_error_queued_just_before_the_worker_exited() -> None:
    """The child's init-error message must win over the bare exit code."""
    proc = _FakeProc(alive=False, exitcode=0)
    worker = _fake_worker(proc)
    queue = worker._out_q
    gets = iter([worker_module.Empty, (worker_module._TAG_ERROR, "boom")])

    def get(timeout: float | None = None) -> Any:
        item = next(gets)
        if item is worker_module.Empty:
            raise worker_module.Empty
        return item

    queue.get = get  # type: ignore[method-assign]
    queue.get_nowait = lambda: get(0)  # type: ignore[method-assign]

    assert worker.drain_until_ready() is False
    assert worker.startup_error == "boom"


def test_drain_records_a_reported_init_error() -> None:
    worker = _fake_worker(
        _FakeProc(alive=True),
        [
            (worker_module._TAG_ERROR, "Worker init failed: no model"),
            (worker_module._TAG_DONE, None),
        ],
    )

    assert worker.drain_until_ready() is False
    assert worker.startup_error == "Worker init failed: no model"


def test_drain_returns_true_on_ready() -> None:
    worker = _fake_worker(_FakeProc(alive=True), [(worker_module._TAG_READY, None)])

    assert worker.drain_until_ready() is True
    assert worker.startup_error is None


def test_drain_times_out_while_the_worker_is_still_warming() -> None:
    worker = _fake_worker(_FakeProc(alive=True))

    assert worker.drain_until_ready(timeout=0.01) is False
    assert worker.startup_error is None


def test_submit_queues_nothing_after_a_failed_startup() -> None:
    """No child reads the input pipe, so a large payload could block the feeder."""
    worker = _fake_worker(_FakeProc(alive=False, exitcode=1))
    worker.drain_until_ready()

    worker.submit("q", evidence="x" * 1_000_000)

    assert worker._in_q.puts == []


def test_events_raise_the_startup_error_instead_of_waiting() -> None:
    worker = _fake_worker(_FakeProc(alive=False, exitcode=1))
    worker.drain_until_ready()

    try:
        next(worker.events())
    except RuntimeError as exc:
        assert str(exc) == (
            "chat worker failed to start: worker exited during startup (exit code 1)"
        )
    else:
        raise AssertionError("events() should raise the startup error")


def test_acquire_cold_start_fails_fast_when_the_worker_dies(
    monkeypatch: MonkeyPatch,
) -> None:
    """``acquire()`` must hand back a worker whose events report the failure."""
    monkeypatch.setattr(worker_module.WarmPool, "_spawn_async", lambda self: None)
    monkeypatch.setattr(
        worker_module,
        "PrewarmedWorker",
        lambda _service=None, _vectors=None: _fake_worker(
            _FakeProc(alive=False, exitcode=1)
        ),
    )
    pool = worker_module.WarmPool()

    worker = pool.acquire()

    assert worker.startup_error is not None
    assert not worker.is_alive()


def test_standby_that_fails_to_start_is_not_kept(monkeypatch: MonkeyPatch) -> None:
    monkeypatch.setattr(worker_module.WarmPool, "_spawn_async", lambda self: None)
    monkeypatch.setattr(
        worker_module,
        "PrewarmedWorker",
        lambda _service=None, _vectors=None: _fake_worker(
            _FakeProc(alive=False, exitcode=1)
        ),
    )
    pool = worker_module.WarmPool()

    pool._spawn_sync()

    assert pool._standby is None


class _Unspawned(_PrewarmedWorker):
    """A worker whose generation is pinned for real, with no subprocess."""

    def _spawn(self, pinned: "worker_module.Pinned | None") -> None:
        self._proc = _FakeProc(alive=True)  # type: ignore[assignment]
        self._in_q = _FakeQueue()  # type: ignore[assignment]
        self._out_q = _FakeOutQueue([(worker_module._TAG_READY, None)])  # type: ignore[assignment]


def test_the_pool_hands_out_and_keeps_only_workers_of_the_generation_served(
    monkeypatch: MonkeyPatch, app_graph: AppGraph
) -> None:
    from auto_ontology.dal import settings as acronyms
    from auto_ontology.store.tests.support import wait_for

    monkeypatch.setattr(worker_module, "PrewarmedWorker", _Unspawned)
    monkeypatch.setattr(
        worker_module.WarmPool, "_spawn_async", lambda self: self._spawn_sync()
    )
    service = app_graph.service
    pool = worker_module.WarmPool(service)
    try:
        first = service.head
        assert pool._standby is not None
        assert pool._standby.generation == first.id

        in_flight = pool.acquire()
        assert in_flight.generation == first.id
        with app_graph.seed("second"):
            acronyms.create_acronym("MRR", "monthly recurring revenue")
        second = service.head
        # The new generation's standby, spawned on a thread of the pool's.
        wait_for(lambda: pool._standby is not None)
        assert pool._standby.generation == second.id

        # The generation the chat in flight reads stays while it does.
        assert in_flight.pinned is not None
        first_directory = Path(in_flight.pinned.path)
        assert first_directory.name == first.id
        assert first_directory.is_dir()
        pool.return_alive(in_flight)
        assert not in_flight.is_alive()
        assert not first_directory.exists()
        assert pool._standby.generation == second.id

        # A standby whose generation was superseded before the listener
        # replaced it is never handed out.
        assert pool._stop_listening is not None
        pool._stop_listening()
        stale = pool._standby
        with app_graph.seed("third"):
            acronyms.create_acronym("NRR", "net revenue retention")
        fresh = pool.acquire()
        assert fresh is not stale
        assert fresh.generation == service.head.id
        assert not stale.is_alive()
        fresh.kill()
    finally:
        pool.shutdown()


class _Served:
    """A graph service that serves the generations a test names, and nothing
    else of a service."""

    def __init__(self) -> None:
        self.head = SimpleNamespace(id="g0")
        self._listeners: list[Callable[[Any], None]] = []

    def on_served(self, listener: Callable[[Any], None]) -> Callable[[], None]:
        self._listeners.append(listener)
        return lambda: self._listeners.remove(listener)

    def serve(self, generation: str) -> None:
        self.head = SimpleNamespace(id=generation)
        for listener in list(self._listeners):
            listener(self.head)


class _Warming:
    """A worker of the generation its service serves when it is made, ready
    once the test says so."""

    made: list["_Warming"] = []

    def __init__(self, service: _Served, _vectors: Any = None) -> None:
        self.generation = service.head.id
        self.startup_error = None
        self.warmed = threading.Event()
        self.killed = False
        _Warming.made.append(self)

    def drain_until_ready(self, timeout: float | None = None) -> bool:
        return self.warmed.wait(30)

    def is_alive(self) -> bool:
        return not self.killed

    def kill(self) -> None:
        self.killed = True


def test_a_burst_of_generations_warms_one_replacement_at_a_time(
    monkeypatch: MonkeyPatch,
) -> None:
    from auto_ontology.store.tests.support import wait_for

    monkeypatch.setattr(_Warming, "made", [])
    monkeypatch.setattr(worker_module, "PrewarmedWorker", _Warming)
    service = _Served()
    pool = worker_module.WarmPool(service)  # type: ignore[arg-type]
    try:
        wait_for(lambda: len(_Warming.made) == 1)
        _Warming.made[0].warmed.set()
        wait_for(lambda: pool._standby is _Warming.made[0])

        for generation in ("g1", "g2", "g3", "g4", "g5"):
            service.serve(generation)
        wait_for(lambda: len(_Warming.made) == 2)
        time.sleep(0.2)
        assert len(_Warming.made) == 2
        assert _Warming.made[0].killed

        # Ready after the burst, the replacement is of an older generation
        # unless it was made after the last one: then one more, of the newest.
        _Warming.made[1].warmed.set()
        if _Warming.made[1].generation != "g5":
            wait_for(lambda: len(_Warming.made) == 3)
            _Warming.made[2].warmed.set()
        wait_for(lambda: pool._standby is not None)
        assert pool._standby.generation == "g5"
        assert len(_Warming.made) <= 3
        assert [w for w in _Warming.made if not w.killed] == [pool._standby]
        assert not pool._renewing
    finally:
        pool.shutdown()
