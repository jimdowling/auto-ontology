# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest

from auto_ontology.store.writer import Writer
from auto_ontology.vectors.tests import support


@pytest.fixture
def graph(tmp_path: Path) -> Iterator[Writer]:
    """A new, empty graph of the test's own, its candidate bound as an ingest
    job for the test."""
    from auto_ontology.infra.mysql import store_configured

    if not store_configured():
        pytest.skip("MYSQL_* not set: the graph's history and lease are in RonDB")
    with support.graph_job(tmp_path / "graph") as job:
        yield job


@pytest.fixture
def shop(graph: Writer) -> dict[str, str]:
    """:func:`support.seed_shop` in the test's graph; the ids by name."""
    return support.seed_shop()


@pytest.fixture
def local_vectors(tmp_path: Path) -> Iterator[support.LocalStore]:
    """An empty vectors store on local disk, open writable."""
    store = support.LocalStore(tmp_path / "vectors")
    try:
        yield store
    finally:
        store.close()
