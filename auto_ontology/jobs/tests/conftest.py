# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A local lineage for the jobs as writers, in either leg."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from auto_ontology.jobs.runtime import JobStore

#: The history and lease name of the jobs' lineage, apart from the ``graph``
#: store, the ``pipeline`` lease and the other tests' lineages.
JOBS_STORE = "graph-jobs"


def _forget(store_name: str) -> None:
    from auto_ontology.dal import schema as s
    from auto_ontology.dal.session import store

    checkpoint, lease = s.ontology_checkpoint, s.job_lease
    store().query_write(checkpoint.delete().where(checkpoint.c.store == store_name))
    store().query_write(lease.delete().where(lease.c.name == store_name))


@pytest.fixture
def local_store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[JobStore]:
    """The jobs' :class:`~auto_ontology.jobs.runtime.JobStore`: a lineage at
    generation 0 on local disk under ``tmp_path``, with its history in the
    test store, and :func:`~auto_ontology.jobs.runtime.pipeline` running jobs
    as its writers whatever ``AUTO_ONTOLOGY_DAL`` says. Skips without the
    migrated RonDB store, which holds the history."""
    from auto_ontology.infra.mysql import store_configured

    if not store_configured():
        pytest.skip("MYSQL_* not set: the lineage's history is in RonDB")

    from auto_ontology.jobs import runtime
    from auto_ontology.store import graph_schema, history
    from auto_ontology.store.files import LocalFileStore
    from auto_ontology.store.lineage import Lineage

    _forget(JOBS_STORE)
    history.ensure_generation_zero(JOBS_STORE)
    store = runtime.JobStore(
        lineage=Lineage(
            system="jobs-test",
            store=JOBS_STORE,
            files=LocalFileStore(tmp_path / "store"),
            model=graph_schema.GRAPH_MODEL,
        ),
        base=tmp_path / "job",
        project_copies=tmp_path / "project-copy",
        legacy_store=tmp_path / "relate.db",
        lease_name=JOBS_STORE,
    )
    monkeypatch.setattr(runtime, "job_store", lambda: store)
    monkeypatch.setattr(runtime, "graph_mode", lambda: True)
    monkeypatch.setattr(runtime, "WAIT_POLL_SECONDS", 0.05)
    yield store
    _forget(JOBS_STORE)
