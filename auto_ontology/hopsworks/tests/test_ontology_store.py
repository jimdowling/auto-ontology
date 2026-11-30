# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Where a system's relate stores live: on HopsFS under the system directory,
or under ``ONTOLOGY_STORE_ROOT``."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import pytest

from auto_ontology.hopsworks import config, ontology_store
from auto_ontology.hopsworks.tests.test_config import DOCUMENT
from auto_ontology.store.files import LocalFileStore
from auto_ontology.store.graph_schema import GRAPH_MODEL
from auto_ontology.vectors.schema import VECTORS_MODEL

SYSTEM = config.parse(copy.deepcopy(DOCUMENT))


@pytest.fixture
def mount(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A HopsFS mount in ``tmp_path`` with the system's ``ontology.yaml`` in
    a member's home, named by a job's project-relative path."""
    mount = tmp_path / "hopsfs"
    system = mount / "Users" / "meb10000" / "sales-ontology"
    system.mkdir(parents=True)
    (system / "ontology.yaml").write_text("schema_version: 1\n")
    monkeypatch.setattr(config, "_HOPSFS_MOUNT", mount)
    monkeypatch.setattr(ontology_store, "_HOPSFS", mount)
    monkeypatch.setenv("ONTOLOGY_CONFIG", "Users/meb10000/sales-ontology/ontology.yaml")
    monkeypatch.delenv(ontology_store.STORE_ROOT_VARIABLE, raising=False)
    return mount


def test_the_graph_store_is_under_the_system_directory_on_hopsfs(
    mount: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    built: list[Any] = []
    monkeypatch.setattr(
        ontology_store,
        "HopsworksFileStore",
        lambda root, dataset_root: built.append((root, dataset_root)) or built,
    )

    lineage = ontology_store.graph_lineage(SYSTEM)

    root = mount.resolve() / "Users" / "meb10000" / "sales-ontology" / "relate"
    assert built == [(root / "graph", "Users/meb10000/sales-ontology/relate/graph")]
    assert (lineage.system, lineage.store, lineage.model) == (
        "sales-ontology",
        "graph",
        GRAPH_MODEL,
    )
    assert ontology_store.project_copy_root(SYSTEM) == (
        mount / "Resources" / "ontology" / "sales-ontology" / "graph"
    )


def test_a_local_store_root_holds_the_graph_and_the_project_copy(
    mount: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    local = tmp_path / "stores"
    monkeypatch.setenv(ontology_store.STORE_ROOT_VARIABLE, str(local))

    files = ontology_store.graph_lineage(SYSTEM).files

    assert isinstance(files, LocalFileStore) and files.root == local / "graph"
    assert ontology_store.project_copy_root(SYSTEM) == local / "project-copy"


def test_a_system_directory_off_hopsfs_needs_a_local_store_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "ontology.yaml").write_text("schema_version: 1\n")
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("ONTOLOGY_CONFIG", raising=False)
    monkeypatch.delenv(ontology_store.STORE_ROOT_VARIABLE, raising=False)

    with pytest.raises(ValueError, match=ontology_store.STORE_ROOT_VARIABLE):
        ontology_store.graph_lineage(SYSTEM)


def test_the_app_and_each_systems_jobs_have_local_directories_of_their_own(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    other = config.parse({**copy.deepcopy(DOCUMENT), "name": "hr-ontology"})

    assert ontology_store.app_base() == Path("/workspace/.ontology")
    assert ontology_store.job_base(SYSTEM) == tmp_path / ".ontology" / "sales-ontology"
    assert ontology_store.job_base(other) == tmp_path / ".ontology" / "hr-ontology"


def test_the_vectors_store_is_beside_the_graph_store(
    mount: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    built: list[Any] = []
    monkeypatch.setattr(
        ontology_store,
        "HopsworksFileStore",
        lambda root, dataset_root: built.append((root, dataset_root)) or built,
    )

    lineage = ontology_store.vectors_lineage(SYSTEM)

    root = mount.resolve() / "Users" / "meb10000" / "sales-ontology" / "relate"
    assert built == [(root / "vectors", "Users/meb10000/sales-ontology/relate/vectors")]
    assert (lineage.system, lineage.store, lineage.model) == (
        "sales-ontology",
        "vectors",
        VECTORS_MODEL,
    )
    monkeypatch.setenv(ontology_store.STORE_ROOT_VARIABLE, str(tmp_path / "stores"))
    files = ontology_store.vectors_lineage(SYSTEM).files
    assert isinstance(files, LocalFileStore)
    assert files.root == tmp_path / "stores" / "vectors"
