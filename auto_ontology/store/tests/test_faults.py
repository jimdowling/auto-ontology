# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The fault scenarios, driven here the way plan.py asks a driver to.

Every role is a process of its own, started with the command line a pod would
run, against the local cluster and a temporary store root; a killed role is
killed with ``kill -9``. The expected outcomes are the roles' own: a scenario
passes when every role exited 0 and wrote ``"ok": true``. What the tests add is
that the outcome each scenario exists for was the one recorded.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
import uuid
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest import mock

import pytest

from auto_ontology.store import history
from auto_ontology.store.faults import cli, control
from auto_ontology.store.faults.plan import KILL_POINTS, SCENARIOS, Scenario
from auto_ontology.store.files import LocalFileStore
from auto_ontology.store.installer import Installer
from auto_ontology.store.lineage import Lineage
from auto_ontology.store.tests import support
from auto_ontology.store.tests.test_files import FakeDatasetApi

#: A lease that runs out three seconds after its holder stalls or is killed, and
#: is renewed every second while it lives.
TIMINGS = ["--lease-ttl", "3", "--poll-seconds", "0.05", "--wait-seconds", "60"]
EXIT_SECONDS = 180
#: The store root of a process that plays a job pod, relative to its project.
DATASET_ROOT = "Users/meb10000/lineage/store"


@dataclass(frozen=True)
class Pod:
    """What makes a local process a job pod: the stand-in ``hopsworks`` client
    on its path, a directory for the project's files, and no ``MYSQL_*``."""

    project: Path
    log: Path
    environment: dict[str, str]

    @classmethod
    def beside(cls, base: Path) -> Pod:
        settings = base / "hopsworks.json"
        log = base / "hopsworks.log"
        log.touch()
        host, port = os.environ["MYSQL_HOST"], os.environ["MYSQL_PORT"]
        connector = {
            "connection_string": f"jdbc:mysql://{host}:{port}/{os.environ['MYSQL_DB']}"
            "?useSSL=false",
            "arguments": [
                {"name": "user", "value": os.environ["MYSQL_USER"]},
                {"name": "password", "value": os.environ["MYSQL_PASSWORD"]},
            ],
        }
        settings.write_text(
            json.dumps(
                {
                    "project": str(base / "project"),
                    "log": str(log),
                    "connector": connector,
                }
            )
        )
        environment = {
            name: value
            for name, value in os.environ.items()
            if not name.startswith("MYSQL_")
        }
        environment["FAKE_HOPSWORKS"] = str(settings)
        environment["PYTHONPATH"] = str(Path(__file__).parent / "pod")
        return cls(base / "project", log, environment)

    def calls(self) -> list[str]:
        return self.log.read_text().splitlines()


@dataclass
class Driven:
    #: The directory that holds the store root, the barriers and the results.
    beside: Path
    exits: dict[str, int]
    results: dict[str, dict[str, Any]]

    def outcome(self, role: str) -> dict[str, Any]:
        return self.results[role]["outcome"]

    def steps(self, role: str) -> list[str]:
        return [timing["step"] for timing in self.results[role]["timings"]]


def _store(base: Path, pod: Pod | None) -> Path:
    return base / "store" if pod is None else pod.project / DATASET_ROOT


def _command(
    scenario: str,
    role: str,
    base: Path,
    prefix: str,
    scratch: str | None = None,
    pod: Pod | None = None,
) -> list[str]:
    store = ["--store-root", str(_store(base, pod))]
    if pod is not None:
        store += ["--dataset-root", DATASET_ROOT]
    return [
        sys.executable,
        "-m",
        "auto_ontology.store.faults",
        scenario,
        *("--role", role),
        *store,
        *("--table-prefix", prefix),
        *("--scratch", str(base / "scratch" / (scratch or role))),
        *TIMINGS,
    ]


def drive(
    scenario: Scenario, base: Path, prefix: str, pod: Pod | None = None
) -> Driven:
    """Run the scenario's roles as local processes, on a local store root or,
    with ``pod``, each as a job pod on its stand-in project."""
    exits: dict[str, int] = {}
    beside = _store(base, pod).parent
    for phase in scenario.phases:
        running = {
            role: subprocess.Popen(
                _command(scenario.name, role, base, prefix, pod=pod),
                env=None if pod is None else pod.environment,
            )
            for role in phase
        }
        try:
            if scenario.kill is not None and scenario.kill.role in running:
                victim = running[scenario.kill.role]
                barrier = beside / "control" / f"{scenario.kill.barrier}.json"
                support.wait_for(
                    lambda: barrier.exists() or victim.poll() is not None, seconds=120
                )
                assert victim.poll() is None, "the role to kill exited by itself"
                victim.kill()
            for role, process in running.items():
                exits[role] = process.wait(timeout=EXIT_SECONDS)
        finally:
            for process in running.values():
                process.kill()
    return Driven(beside, exits, control.read_results(beside / "results"))


@pytest.fixture
def prefix() -> Iterator[str]:
    """A table prefix nothing else uses; its tables are dropped afterwards."""
    from sqlalchemy import text

    from auto_ontology.dal.session import get_engine

    name = f"f{uuid.uuid4().hex[:10]}_"
    yield name
    with get_engine().begin() as connection:
        connection.execute(
            text(f"DROP TABLE IF EXISTS `{name}job_lease`, `{name}ontology_checkpoint`")
        )


def _passed(scenario: Scenario, driven: Driven, store: str = "local") -> None:
    """What plan.py says holds after a scenario."""
    killed = {scenario.kill.role} if scenario.kill else set()
    failures = {
        role: result["traceback"]
        for role, result in driven.results.items()
        if not result["ok"]
    }
    assert not failures, "\n".join(failures.values())
    assert driven.exits == {
        role: -9 if role in killed else 0 for role in scenario.roles
    }
    assert set(scenario.roles) - killed <= set(driven.results)
    assert set(driven.results) <= {*scenario.roles, *scenario.children} - killed
    for result in driven.results.values():
        assert result["plan"] == scenario.to_json()
        assert result["store"] == store


def _run(name: str, tmp_path: Path, prefix: str, pod: Pod | None = None) -> Driven:
    scenario = SCENARIOS[name]
    driven = drive(scenario, tmp_path, prefix, pod)
    _passed(scenario, driven, "local" if pod is None else "hopsfs")
    return driven


def _tables(driven: Driven, role: str = "reader") -> list[str]:
    return driven.outcome(role)["tables"]


def _generation(driven: Driven, role: str = "reader") -> int:
    return driven.outcome(role)["head"]["generation"]


def _states(driven: Driven, role: str = "reader") -> list[tuple[int | None, str]]:
    return [
        (row["generation"], row["state"]) for row in driven.outcome(role)["history"]
    ]


@pytest.mark.database
def test_a_writer_that_stalls_through_its_lease_is_refused(
    tmp_path: Path, prefix: str
) -> None:
    driven = _run("stalled-writer", tmp_path, prefix)

    stalled, reader = driven.outcome("writer"), driven.outcome("reader")
    assert stalled["refused"] == "LeaseLostError"
    assert (_generation(driven), _tables(driven)) == (2, ["second-writer-1"])
    assert reader["head"]["id"] == driven.outcome("second-writer")["accepted"]
    assert (None, "abandoned") in _states(driven)
    assert stalled["upload"] not in reader["directories"]


@pytest.mark.database
def test_a_stalled_collector_leaves_the_head_accepted_meanwhile(
    tmp_path: Path, prefix: str
) -> None:
    driven = _run("stalled-collector", tmp_path, prefix)

    assert driven.outcome("collector")["refused"] == "LeaseLostError"
    accepted = driven.outcome("writer")["accepted"]
    assert accepted not in driven.outcome("collector")["read"]
    assert driven.outcome("reader")["head"]["id"] == accepted
    assert driven.outcome("reader")["directories"][accepted] == "accepted"
    assert _tables(driven) == ["collector-1", "writer-1"]
    assert _states(driven) == [(g, "accepted") for g in range(4)]


@pytest.mark.database
def test_two_first_starts_make_one_generation_one(tmp_path: Path, prefix: str) -> None:
    driven = _run("first-start-race", tmp_path, prefix)

    assert _states(driven) == [(0, "accepted"), (1, "accepted")]
    assert _tables(driven) == []
    winner = "starter-a" if driven.outcome("starter-a")["published"] else "starter-b"
    loser = "starter-b" if winner == "starter-a" else "starter-a"
    assert "publish.accept" in driven.steps(winner)
    assert "publish.register" not in driven.steps(loser)
    # The loser did not simply come late: it too set out from generation 0.
    assert driven.outcome(loser)["saw_generation"] == 0


@pytest.mark.database
@pytest.mark.parametrize("point", KILL_POINTS)
def test_a_writer_killed_at_any_point_leaves_a_head_that_opens(
    tmp_path: Path, prefix: str, point: str
) -> None:
    driven = _run(f"kill-{point}", tmp_path, prefix)

    accepted = point == "accepted"
    after_kill = driven.outcome("reader")
    assert after_kill["upload_state"] == ("accepted" if accepted else "uploading")
    assert after_kill["upload_directory"] == (point != "registered")
    assert _generation(driven) == (2 if accepted else 1)
    assert _tables(driven) == (["writer-1"] if accepted else [])
    assert (after_kill["upload"] == after_kill["head"]["id"]) == accepted

    upload = [] if accepted else [after_kill["upload"]]
    assert driven.outcome("successor")["abandoned"] == upload
    assert driven.outcome("successor")["deleted"] == (
        upload if point == "uploaded" else []
    )
    assert _tables(driven, "final-reader") == (
        ["successor-1", "writer-1"] if accepted else ["successor-1"]
    )
    left = driven.outcome("final-reader")["directories"]
    assert (after_kill["upload"] in left) == accepted


@pytest.mark.database
def test_a_lost_reply_is_settled_from_the_history(tmp_path: Path, prefix: str) -> None:
    driven = _run("lost-reply", tmp_path, prefix)

    assert (_generation(driven), _tables(driven)) == (3, ["writer-1", "writer-2"])
    settled = driven.outcome("writer")["settled"]
    by_id = {row["id"]: row for row in driven.outcome("reader")["history"]}
    assert (by_id[settled]["generation"], by_id[settled]["state"]) == (2, "accepted")
    assert _states(driven) == [(g, "accepted") for g in range(4)]


@pytest.mark.database
def test_a_dirty_candidate_does_not_reach_the_next_publication(
    tmp_path: Path, prefix: str
) -> None:
    driven = _run("dirty-candidate", tmp_path, prefix)

    assert (_generation(driven), _tables(driven)) == (2, ["writer-1"])
    dirty = driven.outcome("writer")["dirty_candidate"]
    assert not (tmp_path / "scratch" / "writer" / "base" / "candidate" / dirty).exists()
    assert "crasher" not in driven.results


@pytest.mark.database
def test_two_publications_while_a_reader_is_copying(
    tmp_path: Path, prefix: str
) -> None:
    driven = _run("reader-copying", tmp_path, prefix)

    assert _generation(driven) == 6
    assert _tables(driven) == [f"writer-{n}" for n in range(1, 6)]
    assert driven.steps("copier").count("checkout.total") == 3
    assert _states(driven) == [(g, "accepted") for g in range(7)]


@pytest.mark.database
def test_one_id_is_installed_once_and_never_an_older_one(
    tmp_path: Path, prefix: str
) -> None:
    driven = _run("installers", tmp_path, prefix)

    installed = driven.outcome("installer")["installed"]
    assert driven.outcome("second-installer")["installed"] == installed
    assert driven.outcome("reader")["head"]["id"] == installed
    shared = tmp_path / "scratch" / "installer" / "shared"
    assert [entry.name for entry in (shared / "accepted").iterdir()] == [installed]
    assert list((shared / "staging").iterdir()) == []


@pytest.mark.database
def test_an_upload_corrupted_at_the_same_length_is_refused(
    tmp_path: Path, prefix: str
) -> None:
    driven = _run("corrupt-upload", tmp_path, prefix)

    assert driven.outcome("writer")["refused"] == "CheckpointCorruptError"
    assert (_generation(driven), _tables(driven)) == (3, ["writer-1", "writer-3"])
    assert (None, "abandoned") in _states(driven)
    failed = [
        timing for timing in driven.results["writer"]["timings"] if timing.get("failed")
    ]
    assert [(timing["step"], timing["during"]) for timing in failed] == [
        ("publish.verify.check", "writer-2"),
        ("publish.total", "writer-2"),
    ]


@pytest.mark.database
def test_garbage_is_marked_under_the_lease_and_deleted_by_anyone(
    tmp_path: Path, prefix: str
) -> None:
    driven = _run("garbage", tmp_path, prefix)

    marked = driven.outcome("collector")
    assert len(marked["abandoned"]) == 1 and len(marked["retired"]) == 3
    assert sorted(driven.outcome("sweeper")["deleted"]) == sorted(
        marked["abandoned"] + marked["retired"]
    )
    assert driven.outcome("sweeper")["unregistered"] == [marked["unknown"]]
    assert (tmp_path / "store" / f"checkpoint-{marked['unknown']}").is_dir()
    assert (_generation(driven), _tables(driven)) == (
        4,
        ["writer-1", "writer-2", "writer-3"],
    )
    assert sorted(_states(driven), key=str) == sorted(
        [
            (0, "accepted"),
            (1, "retired"),
            (2, "retired"),
            (3, "retired"),
            (4, "accepted"),
            (None, "abandoned"),
        ],
        key=str,
    )


@pytest.mark.database
def test_restores_from_a_history_id_and_from_a_directory(
    tmp_path: Path, prefix: str
) -> None:
    driven = _run("restore", tmp_path, prefix)

    head = driven.outcome("reader")["head"]
    assert (head["epoch"], head["generation"]) == (2, 6)
    assert _tables(driven) == ["restorer-1", "restorer-2"]
    assert driven.outcome("restorer")["restored"][1] == head["id"]
    assert Path(driven.outcome("restorer")["backup"]).parent == tmp_path / "backup"
    epochs = [row["epoch"] for row in driven.outcome("reader")["history"]]
    assert epochs == [0, 0, 0, 0, 1, 1, 2]


@pytest.mark.database
def test_a_restore_after_a_loss_says_which_generation_is_lost(
    tmp_path: Path, prefix: str
) -> None:
    driven = _run("restore-lost", tmp_path, prefix)

    by_id = {row["id"]: row for row in driven.outcome("reader")["history"]}
    assert by_id[driven.outcome("restorer")["lost"]]["state"] == "lost"
    assert _states(driven).count((3, "lost")) == 1
    assert _tables(driven) == ["restorer-1"]
    assert driven.outcome("reader")["retained_opened"] == [1, 2]


@pytest.mark.database
def test_a_store_of_the_reference_size_is_published_edited_and_read(
    tmp_path: Path, prefix: str
) -> None:
    driven = _run("reference-size", tmp_path, prefix)

    writer = driven.outcome("writer")
    assert (writer["nodes"], writer["relationships"]) == (36_001, 87_500)
    assert _generation(driven) == 22
    assert _tables(driven) == sorted(f"writer-{number}" for number in range(1, 22))
    steps = [timing["step"] for timing in driven.results["writer"]["timings"]]
    assert steps.count("reference.load") == 1
    assert steps.count("edit.open") == steps.count("edit.whole") == 10
    assert steps.count("publish.total") == 21


@pytest.mark.database
def test_in_a_pod_uploads_are_verified_through_the_dataset_api(
    tmp_path: Path, prefix: str
) -> None:
    pod = Pod.beside(tmp_path)
    driven = _run("corrupt-upload", tmp_path, prefix, pod)

    assert driven.outcome("writer")["refused"] == "CheckpointCorruptError"
    assert (_generation(driven), _tables(driven)) == (3, ["writer-1", "writer-3"])
    # Written through the mount, under the project's files.
    root = pod.project / DATASET_ROOT
    assert sorted(driven.outcome("reader")["directories"]) == sorted(
        entry.name.removeprefix("checkpoint-") for entry in root.iterdir()
    )
    calls = pod.calls()
    # The database is the connector's: each driven process asked for it once.
    assert calls.count("connector") == 2
    downloads = [call.removeprefix("download ") for call in calls if "download" in call]
    refused = driven.outcome("writer")["corrupted"]
    by_checkpoint = {download.split("/")[4] for download in downloads}
    assert all(
        download.startswith(f"{DATASET_ROOT}/checkpoint-") for download in downloads
    )
    # Four uploads were verified, the corrupted one included; nothing a reader did
    # went through the dataset API.
    assert len(by_checkpoint) == 4
    assert sum(download.endswith(f"/{refused}") for download in downloads) == 4
    assert sum(download.endswith("/publication.json") for download in downloads) == 4
    assert "publish.verify.fetch" not in driven.steps("reader")


@pytest.mark.database
@pytest.mark.parametrize("name", ["dirty-candidate", "installers", "restore"])
def test_in_a_pod_a_role_and_the_process_it_starts_share_the_store_and_the_database(
    tmp_path: Path, prefix: str, name: str
) -> None:
    pod = Pod.beside(tmp_path)
    driven = _run(name, tmp_path, prefix, pod)

    assert driven.beside == pod.project / "Users/meb10000/lineage"
    beside = {entry.name for entry in driven.beside.iterdir()}
    assert beside - {"control"} == {"results", "store"} | (
        {"backup"} if name == "restore" else set()
    )
    # A child process takes the database from its parent's environment.
    assert pod.calls().count("connector") == len(SCENARIOS[name].roles)


@pytest.mark.database
def test_every_scenario_times_its_publish_verification_and_check_out(
    tmp_path: Path, prefix: str
) -> None:
    driven = _run("lost-reply", tmp_path, prefix)

    publish = [
        "publish.register",
        "publish.manifest",
        "publish.upload",
        "publish.verify.fetch",
        "publish.verify.check",
        "publish.verify",
        "publish.accept",
    ]
    writer = driven.results["writer"]["timings"]
    first_start = [t["step"] for t in writer if t.get("during") == "first-start"]
    assert first_start == publish
    second = [t["step"] for t in writer if t.get("during") == "writer-2"]
    assert second == [*publish, "publish.total"]
    assert driven.steps("writer").count("checkout.fetch") == 1
    assert driven.steps("reader") == [
        "checkout.fetch",
        "checkout.verify",
        "checkout.total",
        "open",
        "checkout.fetch",
        "checkout.verify",
        "checkout.fetch",
        "checkout.verify",
    ]
    for result in driven.results.values():
        assert all(0 <= timing["seconds"] < 30 for timing in result["timings"])


@pytest.mark.database
def test_a_role_that_sees_something_else_exits_non_zero_and_says_what(
    tmp_path: Path, prefix: str
) -> None:
    _run("lost-reply", tmp_path, prefix)

    # The reader of another scenario expects another head.
    command = _command("corrupt-upload", "reader", tmp_path, prefix, "other-reader")
    assert subprocess.run(command, timeout=EXIT_SECONDS).returncode == 1

    result = control.read_results(tmp_path / "results")["reader"]
    assert not result["ok"]
    assert result["error"].startswith("Unexpected: the head holds ")
    assert "['writer-1', 'writer-2']" in result["error"]
    failed = json.loads((tmp_path / "control" / "FAILED-reader.json").read_text())
    assert failed == {"error": result["error"]}


@pytest.mark.database
def test_a_table_prefix_in_use_is_refused(tmp_path: Path, prefix: str) -> None:
    _run("lost-reply", tmp_path / "first", prefix)

    again = _command("lost-reply", "writer", tmp_path / "second", prefix)
    assert subprocess.run(again, timeout=EXIT_SECONDS).returncode == 1
    result = control.read_results(tmp_path / "second" / "results")["writer"]
    assert "is in use" in result["error"]
    assert not (tmp_path / "second" / "store").exists()


@pytest.mark.database
def test_an_installer_started_beside_one_that_is_staging_leaves_its_copy(
    started: Lineage, tmp_path: Path
) -> None:
    head = history.head("graph")
    base = tmp_path / "app"
    started_meanwhile: list[Installer] = []
    staging = support.Hooked(
        LocalFileStore(started.files.root),
        "fetch",
        after=lambda _: started_meanwhile.append(Installer(started, base)),
    )
    first = Installer(support.lineage_at(started.files.root, staging), base)

    assert first.install(head).checkpoint_id == head.id
    assert len(started_meanwhile) == 1


def test_every_role_of_the_plan_is_implemented_and_no_other() -> None:
    from auto_ontology.store.faults import roles

    planned = {
        (scenario.name, role)
        for scenario in SCENARIOS.values()
        for role in (*scenario.roles, *scenario.children)
    }
    assert set(roles.ROLES) == planned
    for scenario in SCENARIOS.values():
        assert len(set(scenario.roles)) == len(scenario.roles)
        if scenario.kill is not None:
            assert scenario.kill.role in scenario.phases[0]
            assert scenario.kill.barrier.startswith(f"{scenario.kill.role}.")
    assert [name for name in SCENARIOS if name.startswith("kill-")] == [
        f"kill-{point}" for point in KILL_POINTS
    ]


def test_the_plan_is_printed_as_json(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["plan"]) == 0
    printed = json.loads(capsys.readouterr().out)
    assert list(printed) == list(SCENARIOS)
    assert printed["kill-uploaded"]["kill"] == {
        "role": "writer",
        "barrier": "writer.at-uploaded",
    }
    assert printed["garbage"]["phases"] == [
        ["writer", "collector"],
        ["sweeper"],
        ["reader"],
    ]


def test_the_command_line_a_job_gives_a_role_is_parsed(tmp_path: Path) -> None:
    from auto_ontology.store.faults.runtime import Run
    from auto_ontology.store.files import HopsworksFileStore
    from auto_ontology.store.lease import LEASE_SECONDS, POLL_SECONDS

    # As the loadtest's job arguments are: one string, split on spaces.
    base = "Users/meb10000/lineage/3fa9c1d2/stalled-writer"
    arguments = (
        f"stalled-writer --role second-writer --store-root /hopsfs/{base}/store "
        f"--dataset-root {base}/store --table-prefix lin3fa9c1d2_00_ "
        "--lease-ttl 30 --poll-seconds 1 --wait-seconds 1200"
    )
    args = cli.parser().parse_args(arguments.split(" "))
    run = Run.start(SCENARIOS[args.scenario], args)

    assert isinstance(run.files.inner, HopsworksFileStore)
    assert run.root == Path(f"/hopsfs/{base}/store")
    assert run.control.directory == Path(f"/hopsfs/{base}/control")
    assert run.results == Path(f"/hopsfs/{base}/results")
    assert run.lease == {"ttl_seconds": 30, "renew_seconds": 10, "poll_seconds": 1}
    assert (run.wait, run.control.poll_seconds) == (1200, 1)
    assert run.holder.startswith("stalled-writer/second-writer@")
    # Candidates and copies are on the pod's own disk, never under the mount.
    assert run.scratch.is_dir() and Path("/hopsfs") not in run.scratch.parents
    run.scratch.rmdir()

    child = run.child_command("crasher")
    assert child[:5] == [
        sys.executable,
        "-m",
        "auto_ontology.store.faults",
        "stalled-writer",
        "--role",
    ]
    again = cli.parser().parse_args(child[3:])
    assert (again.role, again.scratch) == ("crasher", run.scratch)
    for same in ("store_root", "dataset_root", "table_prefix", "system"):
        assert getattr(again, same) == getattr(args, same)
    assert (again.lease_ttl, again.poll_seconds, again.wait_seconds) == (30, 1, 1200)

    local = cli.parser().parse_args(
        ["restore", "--role", "reader", "--store-root", str(tmp_path / "store")]
        + ["--table-prefix", "p_", "--scratch", str(tmp_path / "scratch")]
    )
    run = Run.start(SCENARIOS["restore"], local)
    assert run.lease == {
        "ttl_seconds": LEASE_SECONDS,
        "renew_seconds": LEASE_SECONDS / 3,
        "poll_seconds": POLL_SECONDS,
    }
    assert "--dataset-root" not in run.child_command("reader")


def test_a_role_needs_its_store_root_and_its_table_prefix() -> None:
    with pytest.raises(SystemExit):
        cli.main(["restore", "--role", "restorer", "--table-prefix", "p_"])
    with pytest.raises(SystemExit):
        cli.main(["restore", "--role", "restorer", "--store-root", "/tmp/nowhere"])


def test_a_barrier_is_waited_for_and_carries_its_facts(tmp_path: Path) -> None:
    writer = control.Control(tmp_path / "control", "writer", poll_seconds=0.01)
    reader = control.Control(tmp_path / "control", "reader", poll_seconds=0.01)
    threading.Timer(
        0.2, writer.signal, ["writer.uploaded"], {"checkpoint": "c1"}
    ).start()

    started = time.monotonic()
    assert reader.wait("writer.uploaded", seconds=10) == {"checkpoint": "c1"}
    assert time.monotonic() - started >= 0.2
    assert reader.wait("writer.uploaded", seconds=0) == {"checkpoint": "c1"}
    # Renamed into place: no half-written file ever had the barrier's name.
    assert os.listdir(tmp_path / "control") == ["writer.uploaded.json"]


def test_a_barrier_that_is_not_raised_times_out_by_name(tmp_path: Path) -> None:
    waiting = control.Control(tmp_path / "missing", "reader", poll_seconds=0.01)
    with pytest.raises(control.BarrierTimeout, match="reader waited .* writer.ready"):
        waiting.wait("writer.ready", seconds=0.1)


def test_a_failed_role_ends_the_others_waits(tmp_path: Path) -> None:
    writer = control.Control(tmp_path, "writer", poll_seconds=0.01)
    reader = control.Control(tmp_path, "reader", poll_seconds=0.01)
    writer.fail("LeaseHeldError: the pipeline lease is held")

    started = time.monotonic()
    with pytest.raises(control.RoleFailed, match="writer failed while reader waited"):
        reader.wait("writer.ready", seconds=30)
    assert time.monotonic() - started < 5
    # A barrier already raised is still passed.
    writer.signal("writer.ready")
    assert reader.wait("writer.ready", seconds=0) == {}


def test_a_stall_is_no_part_of_the_step_it_happened_in() -> None:
    steps = control.Steps()
    with steps.during("writer-1"):
        with steps.time("publish.total"):
            time.sleep(0.05)
            steps.pause(10.0)
    with pytest.raises(ValueError):
        with steps.time("publish.upload"):
            raise ValueError
    [total, failed] = steps.recorded
    assert (total["step"], total["during"]) == ("publish.total", "writer-1")
    assert -10.0 < total["seconds"] < -9.0
    assert failed == {
        "step": "publish.upload",
        "seconds": failed["seconds"],
        "failed": True,
    }


def test_results_are_read_by_role(tmp_path: Path) -> None:
    assert control.read_results(tmp_path / "results") == {}
    control.write_result(tmp_path / "results", "reader", {"ok": True})
    control.write_result(tmp_path / "results", "writer", {"ok": False})
    (tmp_path / "results" / ".writer.json.partial.tmp").write_text("{")
    assert control.read_results(tmp_path / "results") == {
        "reader": {"ok": True},
        "writer": {"ok": False},
    }


def test_the_table_prefix_is_settled_before_the_schema_is_imported(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from auto_ontology.dal import schema

    monkeypatch.setenv("ONTOLOGY_TABLE_PREFIX", schema.TABLE_PREFIX)
    for refused in ("", "has-a-dash", "x" * 31, "drop`table"):
        with pytest.raises(ValueError, match="table prefix"):
            cli.configure(refused, hopsworks=False)
    # This process imported the schema long ago, with its own prefix.
    with pytest.raises(RuntimeError, match="was imported with the table prefix"):
        cli.configure("another_", hopsworks=False)
    assert os.environ["ONTOLOGY_TABLE_PREFIX"] == schema.TABLE_PREFIX


def test_on_hopsworks_the_database_is_the_members_online_storage_connector(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from auto_ontology.dal import schema
    from auto_ontology.hopsworks import client

    connector = SimpleNamespace(
        connection_string="jdbc:mysql://onlinefs.mysql.service.consul:3306/lineage_p",
        arguments=[
            {"name": "user", "value": "lineage_p_meb10000"},
            {"name": "password", "value": "s3cret"},
        ],
    )
    asked: list[str | None] = []

    def feature_store(name: str | None = None) -> SimpleNamespace:
        asked.append(name)
        return SimpleNamespace(get_online_storage_connector=lambda: connector)

    monkeypatch.setattr(client, "feature_store", feature_store)
    prefix = schema.TABLE_PREFIX or "p_"
    monkeypatch.setattr(schema, "TABLE_PREFIX", prefix)
    with mock.patch.dict(os.environ):
        os.environ.pop("MYSQL_USER", None)
        cli.configure(prefix, hopsworks=False)
        assert asked == [] and "MYSQL_USER" not in os.environ

        cli.configure(prefix, hopsworks=True)
        assert asked == [None]
        assert {
            key: os.environ[key] for key in os.environ if key.startswith("MYSQL_")
        } == {
            "MYSQL_HOST": "onlinefs.mysql.service.consul",
            "MYSQL_PORT": "3306",
            "MYSQL_DB": "lineage_p",
            "MYSQL_USER": "lineage_p_meb10000",
            "MYSQL_PASSWORD": "s3cret",
        }
        # A database already named in the environment is the one used.
        cli.configure(prefix, hopsworks=True)
        assert asked == [None]


def test_the_file_store_is_chosen_by_the_dataset_root(tmp_path: Path) -> None:
    from auto_ontology.store.faults.runtime import file_store
    from auto_ontology.store.files import HopsworksFileStore, LocalFileStore

    local = file_store(tmp_path / "local", None)
    assert isinstance(local, LocalFileStore) and local.root == tmp_path / "local"

    project = tmp_path / "hopsfs"
    dataset_root = "Users/meb10000/lineage/store"
    api = FakeDatasetApi(project, page=1000)
    mounted = file_store(project / dataset_root, dataset_root, api)
    assert isinstance(mounted, HopsworksFileStore)

    source = tmp_path / "candidate"
    source.mkdir()
    (source / "manifest.json").write_text("{}")
    mounted.upload(source, "c1")
    assert (project / dataset_root / "checkpoint-c1" / "manifest.json").is_file()
    mounted.fetch_independent("c1", tmp_path / "download")
    assert api.downloads == [f"{dataset_root}/checkpoint-c1/manifest.json"]


def _row(
    checkpoint_id: str,
    generation: int | None,
    parent: str | None = None,
    operation: str | None = None,
    origin: str | None = None,
) -> dict[str, Any]:
    return {
        "id": checkpoint_id,
        "generation": generation,
        "parent_id": parent,
        "operation_id": operation,
        "origin": origin,
    }


def test_a_generation_replays_to_the_operations_it_was_built_on() -> None:
    from auto_ontology.store.faults.runtime import Unexpected, replay

    one, two, three, four, five = ("1" * 32, "2" * 32, "3" * 32, "4" * 32, "5" * 32)
    rows = {
        "zero": _row("zero", 0),
        one: _row(one, 1, "zero", "first-start"),
        two: _row(two, 2, one, "writer-1"),
        three: _row(three, 3, two, "writer-2"),
        # Restored from generation 2, then written to, then restored from a
        # directory that was a copy of generation 3.
        four: _row(four, 4, three, "undo", f"checkpoint {two}, generation 2"),
        five: _row(five, 5, four, "writer-3"),
        "six": _row(
            "six", 6, five, "undo", f"directory /b (checkpoint {three}), generation 3"
        ),
        "upload": _row("upload", None, five, "writer-4"),
    }
    assert replay(rows, "zero") == replay(rows, one) == set()
    assert replay(rows, three) == {"writer-1", "writer-2"}
    assert replay(rows, four) == {"writer-1"}
    assert replay(rows, five) == {"writer-1", "writer-3"}
    assert replay(rows, "six") == {"writer-1", "writer-2"}

    with pytest.raises(Unexpected, match="upload is not a generation"):
        replay(rows, "upload")
    with pytest.raises(Unexpected, match="gone is not a generation"):
        replay({"seven": _row("seven", 7, "gone", "writer-5")}, "seven")
    lost = _row("eight", 8, five, "undo", "a directory nobody recorded")
    with pytest.raises(Unexpected, match="names no checkpoint"):
        replay({**rows, "eight": lost}, "eight")
