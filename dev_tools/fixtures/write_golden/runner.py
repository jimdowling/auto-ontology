# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Runs the write scenario and turns each step into a comparable record.

A record holds what the step returned or raised, the ids it created, and what
changed in the store: a delta of the graph and of the public reads against the
step before, plus a digest of the whole normalised state. Deltas keep the
oracle readable and small; the digest is what makes a delta that hides a
difference impossible.
"""

from __future__ import annotations

import contextlib
import difflib
import hashlib
import json
import re
from collections.abc import Iterator
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any
from unittest import mock

from dev_tools.fixtures.write_golden import scenario
from dev_tools.fixtures.write_golden.normalise import (
    Binder,
    Clock,
    OracleError,
    canonical,
    describe_error,
    make_normaliser,
)
from dev_tools.fixtures.write_golden.observer import (
    Graph,
    normalise_graph,
    read_graph,
    read_public,
)


def empty_store() -> None:
    """Delete everything the scenario can leave behind, through the DAL.

    Raises :class:`OracleError` when a row survives, since a run that does not
    start from nothing is not a recording of the scenario.
    """
    from auto_ontology.connectors.registry import invalidate_connectors_cache
    from auto_ontology.dal import groups, rules, settings, tags
    from dev_tools.fixtures import seed_graph_fixture

    seed_graph_fixture.reset_graph()
    for rule in rules.list_rules():
        rules.delete_rule(rule["id"], keep_tags=True)
    for tag in tags.list_tags():
        tags.delete_tag(tag["id"])
    for acronym in settings.list_acronyms():
        settings.delete_acronym(acronym["id"])
    for group in groups.list_groups():
        groups.delete_group(group["id"])
    invalidate_connectors_cache()

    graph = read_graph()
    left = {kind: len(rows) for kind, rows in graph.nodes.items() if rows}
    left.update({kind: len(rows) for kind, rows in graph.links.items() if rows})
    if left:
        raise OracleError(f"the store is not empty before the scenario: {left}")


@contextlib.contextmanager
def _seams(clock: Clock) -> Iterator[None]:
    """Everything the scenario replaces, at the seams the existing tests use.

    Embedding and Hopsworks are out of reach locally and are no part of what
    the oracle grades; the clock is the DAL's own source of Python time.
    """
    from auto_ontology.connectors import sources
    from auto_ontology.dal import types as dal_types
    from auto_ontology.server.custom_analyses import service as analyses
    from auto_ontology.server.datasources import service as catalog
    from auto_ontology.server.pql_analyses import service as pql
    from auto_ontology.server.sql_attributes import service as sql_attributes
    from auto_ontology.server.terms import service as terms

    def nothing(*args: Any, **kwargs: Any) -> None:
        return None

    def connector(data_source: str) -> SimpleNamespace:
        return SimpleNamespace(
            database_name=scenario.SOURCE_DATABASES[data_source], close=nothing
        )

    replaced = [
        (dal_types, "datetime", SimpleNamespace(now=clock.now)),
        (sql_attributes, "_embed_sql_attribute", nothing),
        (sql_attributes, "_reembed_sql_attribute", nothing),
        (analyses, "embed_custom_analyses", nothing),
        (pql, "embed_pql_analyses", nothing),
        (catalog, "_refresh_vdb_embeddings", nothing),
        (catalog, "_refresh_semantic_column_attribute_embeddings", nothing),
        (catalog, "build_semantic_embedder", nothing),
        (terms, "build_semantic_embedder", nothing),
        (sources, "create_connector", connector),
        (sources.hopsworks, "connection_string", lambda source: source["data_source"]),
    ]
    with contextlib.ExitStack() as stack:
        for module, name, replacement in replaced:
            stack.enter_context(mock.patch.object(module, name, replacement))
        yield


@contextlib.contextmanager
def _observing() -> Iterator[None]:
    """What an observation reads under: one RonDB transaction, or in graph
    mode the bound candidate read only (:func:`dev_tools.fixtures.binding.reading`)."""
    from auto_ontology._dal_switch import graph_mode

    if graph_mode():
        from dev_tools.fixtures import binding

        with binding.reading():
            yield
        return
    from auto_ontology.dal.session import write_transaction

    with write_transaction():
        yield


def _delta(before: dict[str, dict[str, Any]], after: dict[str, dict[str, Any]]) -> Any:
    """What separates two ``{kind: {key: properties}}`` maps, by kind."""
    out: dict[str, Any] = {}
    for kind in sorted(before.keys() | after.keys()):
        old, new = before.get(kind, {}), after.get(kind, {})
        change: dict[str, Any] = {}
        added = {key: new[key] for key in sorted(new.keys() - old.keys())}
        removed = sorted(old.keys() - new.keys())
        changed = {
            key: {
                name: {"from": old[key].get(name), "to": new[key].get(name)}
                for name in sorted(old[key].keys() | new[key].keys())
                if old[key].get(name) != new[key].get(name)
            }
            for key in sorted(old.keys() & new.keys())
            if old[key] != new[key]
        }
        if added:
            change["added"] = added
        if removed:
            change["removed"] = removed
        if changed:
            change["changed"] = changed
        if change:
            out[kind] = change
    return out


def dumps(value: Any, level: int = 0) -> str:
    """*value* as JSON in the oracle's layout: a row of plain values is one line.

    Sorted keys, and the line structure a diff wants: changing one row of a
    two-hundred-row answer changes one line.
    """
    nested = value.values() if isinstance(value, dict) else value
    if not isinstance(value, (dict, list)) or not any(
        isinstance(item, (dict, list)) for item in nested
    ):
        return json.dumps(value, sort_keys=True, ensure_ascii=False)
    pad, close = " " * (level + 1), " " * level
    if isinstance(value, dict):
        members = [
            f"{pad}{json.dumps(key, ensure_ascii=False)}: {dumps(item, level + 1)}"
            for key, item in sorted(value.items())
        ]
        return "{\n" + ",\n".join(members) + "\n" + close + "}"
    members = [pad + dumps(item, level + 1) for item in value]
    return "[\n" + ",\n".join(members) + "\n" + close + "]"


def _public_delta(before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
    """The reads whose answer changed, each as the lines that changed in it."""
    answers: dict[str, list[str]] = {}
    for key in sorted(after):
        if key in before and before[key] == after[key]:
            continue
        old = dumps(before[key]).splitlines() if key in before else []
        changed = difflib.unified_diff(
            old, dumps(after[key]).splitlines(), lineterm="", n=0
        )
        answers[key] = list(changed)[2:]
    return {"answers": answers, "gone": sorted(before.keys() - after.keys())}


def _digest(state: dict[str, Any]) -> str:
    return hashlib.sha256(canonical(state).encode()).hexdigest()


def _plain(value: Any) -> Any:
    """*value* as it reads back from the oracle file."""
    return json.loads(json.dumps(value, ensure_ascii=False))


class Run:
    """One pass over the scenario against whatever store the DAL is using."""

    def __init__(self) -> None:
        self.clock = Clock()
        self.binder = Binder()
        self.binder.reserve(scenario.MISSING_ID, "<missing>")
        self.normaliser = make_normaliser(
            self.binder, self.clock, scenario.LITERAL_TIMESTAMPS
        )
        self.context = scenario.Context()
        self.steps_run = 0
        #: Steps declared to fail (:attr:`scenario.Step.fails`) that raised.
        self.errors_run = 0
        #: Un-normalised, per step, for diagnosis only.
        self.raw: list[dict[str, Any]] = []
        self._state: dict[str, Any] = {}
        self._seeded_tables: set[str] | None = None
        self._raw_graph: dict[str, Any] = {}

    def _observe(self) -> tuple[dict[str, Any], dict[str, str], Graph]:
        # One connection for some hundreds of reads on RonDB, a binding that
        # refuses writes on relate.
        with _observing():
            graph = read_graph()
            bound = self.binder.bind_new(graph.identities)
            state = {"graph": _plain(normalise_graph(graph, self.normaliser))}
            if state["graph"] == self._state.get("graph"):
                # The reads are functions of the graph, and a sweep of them is
                # nine tenths of an observation: a step that left every object
                # and link as it was is not asked what the reads answer again.
                state["public"] = self._state["public"]
            else:
                if self._seeded_tables is None:
                    self._seeded_tables = set(graph.nodes["Table"])
                # The tables the scenario works on, and any it creates.
                column_tables = {
                    node_id
                    for kind, key, node_id in graph.identities
                    if kind == "Table"
                    and (
                        key in scenario.WATCHED_TABLES
                        or node_id not in self._seeded_tables
                    )
                }
                public = read_public(graph, self.binder, column_tables)
                state["public"] = _plain(
                    {
                        key: self.normaliser.value(value, f"public|{key}")
                        for key, value in public.items()
                    }
                )
        return state, bound, graph

    def seed(self) -> dict[str, Any]:
        """Build the fixture the read golden uses and return its whole state."""
        from dev_tools.fixtures import seed_graph_fixture

        empty_store()
        seed_graph_fixture.build(reset=False)
        self._state, bound, graph = self._observe()
        self._keep_raw("seed", None, bound, graph)
        return self._state

    def play(self) -> Iterator[dict[str, Any]]:
        """Run the steps in order, yielding each one's record as it finishes.

        A step that raises is a record like any other. Raises
        :class:`OracleError` when observing a step breaks a rule of the oracle.
        """
        for index, step in enumerate(scenario.STEPS, start=1):
            self.clock.advance()
            failure: BaseException | None = None
            returned: Any = None
            try:
                returned = step.run(self.context)
            except Exception as exc:  # noqa: BLE001 - a raising write is a recorded fact
                failure = exc

            try:
                state, bound, graph = self._observe()
                if failure is not None:
                    outcome = {"raised": describe_error(failure, self.binder)}
                else:
                    outcome = {"returned": self.normaliser.returned(returned)}
            except OracleError as exc:
                raise OracleError(f"step {index} {step.name}: {exc}") from exc

            record = {
                "step": index,
                "name": step.name,
                "outcome": outcome,
                "bound": sorted(bound.values()),
                "graph": {
                    "nodes": _delta(
                        self._state["graph"]["nodes"], state["graph"]["nodes"]
                    ),
                    "links": _delta(
                        self._state["graph"]["links"], state["graph"]["links"]
                    ),
                },
                "public": _public_delta(self._state["public"], state["public"]),
                "digest": _digest(state),
            }
            self._state = state
            self.steps_run += 1
            self.errors_run += failure is not None and step.fails
            self._keep_raw(step.name, failure or returned, bound, graph)
            yield _plain(record)

    def _keep_raw(
        self, name: str, outcome: Any, bound: dict[str, str], graph: Graph
    ) -> None:
        """The step as the store had it: real ids, real times, changed kinds only."""
        before = self._raw_graph
        self._raw_graph = {"nodes": graph.nodes, "links": graph.links}
        self.raw.append(
            {
                "name": name,
                "python_time": self.clock.now().isoformat(),
                "outcome": repr(outcome),
                "bound": bound,
                **{
                    section: {
                        kind: rows
                        for kind, rows in found.items()
                        if before.get(section, {}).get(kind) != rows
                    }
                    for section, found in self._raw_graph.items()
                },
            }
        )


@contextlib.contextmanager
def scenario_run() -> Iterator[Run]:
    """A :class:`Run` with the seams in place; the store is emptied on the way out."""
    from auto_ontology.connectors.registry import invalidate_connectors_cache

    run = Run()
    with _seams(run.clock):
        try:
            yield run
        finally:
            invalidate_connectors_cache()
            empty_store()


def difference(expected: Any, actual: Any, what: str, lines: int = 200) -> str:
    """A readable account of how *actual* departs from *expected*."""

    diff = list(
        difflib.unified_diff(
            dumps(expected).splitlines(),
            dumps(actual).splitlines(),
            "oracle",
            "this run",
            lineterm="",
            n=4,
        )
    )
    cut = [f"... {len(diff) - lines} more lines"] if len(diff) > lines else []
    return "\n".join([what, *diff[:lines], *cut])


@dataclass
class Replay:
    """How a run of the scenario compared with a recorded oracle."""

    steps_run: int
    #: Steps declared to fail that raised.
    errors_run: int
    #: The first step that differs, explained; ``None`` when every step matched.
    first_difference: str | None
    #: The accepted differences the run met, by step name, in step order.
    accepted_used: list[str] = field(default_factory=list)


#: The parts of a step's record an accepted difference may replace; the
#: digest is rebuilt from them (:class:`_Rebuilt`).
ACCEPTED_PARTS = ("outcome", "bound", "graph", "public")


_HUNK = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+\d+(?:,\d+)? @@$")


def _patched(old: list[str], hunks: list[str], what: str) -> list[str]:
    """*old* with the zero-context hunks :func:`_public_delta` wrote applied.

    Raises :class:`OracleError` when a hunk's removed lines are not *old*'s.
    """
    out: list[str] = []
    position = 0
    index = 0
    while index < len(hunks):
        found = _HUNK.match(hunks[index])
        if found is None:
            raise OracleError(f"{what}: {hunks[index]!r} is not a hunk header")
        start, count = int(found.group(1)), int(found.group(2) or "1")
        # A hunk that removes nothing inserts after line ``start``.
        begin = start - 1 if count else start
        out.extend(old[position:begin])
        index += 1
        removed: list[str] = []
        while index < len(hunks) and not hunks[index].startswith("@@"):
            line = hunks[index]
            if line.startswith("-"):
                removed.append(line[1:])
            else:
                out.append(line[1:])
            index += 1
        if removed != old[begin : begin + count]:
            raise OracleError(f"{what}: a hunk removes lines the answer does not have")
        position = begin + count
    out.extend(old[position:])
    return out


class _Rebuilt:
    """A state rebuilt from the oracle's initial state and step deltas, so
    that a step whose record is an accepted difference has a digest, and so
    has every step after it: the oracle keeps only the digests of its own
    states."""

    def __init__(self, initial: dict[str, Any]) -> None:
        self.state = json.loads(json.dumps(initial))

    def apply(self, record: dict[str, Any]) -> str:
        """Apply *record*'s graph and public deltas; returns the new digest.

        Raises :class:`OracleError` when a delta does not apply.
        """
        what = f"step {record['step']} {record['name']}"
        for section in ("nodes", "links"):
            kinds = self.state["graph"][section]
            for kind, change in record["graph"][section].items():
                found = kinds.setdefault(kind, {})
                found.update(change.get("added", {}))
                for key in change.get("removed", []):
                    found.pop(key)
                for key, names in change.get("changed", {}).items():
                    for name, values in names.items():
                        found[key][name] = values["to"]
        public = self.state["public"]
        for key, hunks in record["public"]["answers"].items():
            old = dumps(public[key]).splitlines() if key in public else []
            public[key] = json.loads(
                "\n".join(_patched(old, hunks, f"{what} public {key}"))
            )
        for key in record["public"]["gone"]:
            public.pop(key)
        return _digest(self.state)


def replay(
    oracle: dict[str, Any], accepted: dict[str, dict[str, Any]] | None = None
) -> Replay:
    """Run the scenario against the current store, stopping at the first step
    whose record is not the oracle's.

    *accepted* maps a step's name to the parts of its record
    (:data:`ACCEPTED_PARTS`) the store under test gives in place of the
    oracle's, on purpose: those parts are expected instead, and the digests
    of that step and of every later one are those of the state rebuilt with
    them. Every other part, and every other step, is the oracle's.

    A broken oracle rule (an unbound id, a row out of order, a timestamp that
    neither clock explains, a step failing or passing against its declaration)
    is that step's difference too, as is an oracle whose deltas do not rebuild
    its own digests.
    """
    accepted = accepted or {}
    with scenario_run() as run:
        found: str | None = None
        used: list[str] = []
        try:
            initial = run.seed()
            if initial != oracle["initial"]:
                found = difference(
                    oracle["initial"], initial, "the fixture differs before any step"
                )
            else:
                rebuilt = _Rebuilt(oracle["initial"])
                diverged = False
                for recorded, actual in zip(oracle["steps"], run.play()):
                    expected = recorded
                    if recorded["name"] in accepted:
                        used.append(recorded["name"])
                        expected = {**recorded, **accepted[recorded["name"]]}
                    digest = rebuilt.apply(expected)
                    if not diverged and expected is recorded:
                        if digest != recorded["digest"]:
                            raise OracleError(
                                f"step {recorded['step']} {recorded['name']}: the "
                                "oracle's deltas do not rebuild its digest"
                            )
                    diverged = diverged or digest != recorded["digest"]
                    expected = {**expected, "digest": digest}
                    if actual != expected:
                        found = difference(
                            expected,
                            actual,
                            f"step {actual['step']} {actual['name']} differs",
                        )
                        break
        except OracleError as exc:
            found = str(exc)
        return Replay(run.steps_run, run.errors_run, found, used)


def record() -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run the whole scenario; returns the oracle payload and the raw capture.

    Raises :class:`OracleError` when a step raises without being declared a
    deliberate failure, or the other way round: what the scenario says it
    exercises has to be what happened on the reference implementation.
    """
    with scenario_run() as run:
        initial = run.seed()
        steps = list(run.play())
        for declared, taken in zip(scenario.STEPS, steps):
            if ("raised" in taken["outcome"]) != declared.fails:
                raise OracleError(
                    f"step {taken['step']} {taken['name']} is declared "
                    f"fails={declared.fails} and gave {taken['outcome']}"
                )
        oracle = {
            "meta": {
                "steps": run.steps_run,
                "error_cases": run.errors_run,
                "functions_called": sorted(run.context.called),
            },
            "initial": initial,
            "steps": steps,
        }
        return oracle, run.raw
