# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The two store roots: a local directory, and HopsFS with the client mocked."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import pytest

from auto_ontology.store.errors import CheckpointMissingError
from auto_ontology.store.files import HopsworksFileStore, LocalFileStore


@pytest.fixture
def closed_store(tmp_path: Path) -> Path:
    source = tmp_path / "candidate"
    (source / "wal").mkdir(parents=True)
    (source / ".relate" / "schema").mkdir(parents=True)
    (source / "manifest.json").write_text('{"format_version": 5}')
    (source / ".cypherlite.writer").write_bytes(b"")
    (source / "wal" / "00000002.log").write_bytes(b"MDBWAL01")
    (source / ".relate" / "schema" / "schema.cypher").write_text("CREATE CONSTRAINT")
    return source


def _files(directory: Path) -> dict[str, bytes]:
    return {
        path.relative_to(directory).as_posix(): path.read_bytes()
        for path in directory.rglob("*")
        if path.is_file()
    }


def test_a_local_upload_is_a_copy_renamed_into_place(
    closed_store: Path, tmp_path: Path
) -> None:
    files = LocalFileStore(tmp_path / "root" / "graph")
    files.upload(closed_store, "c1")

    assert [entry.name for entry in files.root.iterdir()] == ["checkpoint-c1"]
    assert files.checkpoint_ids() == ["c1"]
    for fetch in (files.fetch, files.fetch_independent):
        target = tmp_path / fetch.__name__
        fetch("c1", target)
        assert _files(target) == _files(closed_store)


def test_a_missing_checkpoint_is_reported_as_missing(tmp_path: Path) -> None:
    files = LocalFileStore(tmp_path / "root")
    assert files.checkpoint_ids() == []
    with pytest.raises(CheckpointMissingError):
        files.fetch("nope", tmp_path / "target")
    assert not (tmp_path / "target").exists()


def test_an_id_names_an_entry_of_the_root_and_nothing_else(
    closed_store: Path, tmp_path: Path
) -> None:
    root = tmp_path / "home" / "system" / "relate" / "graph"
    files = LocalFileStore(root)
    files.upload(closed_store, "c1")
    elsewhere = tmp_path / "home" / "elsewhere"
    shutil.copytree(closed_store, elsewhere / "checkpoint-x")
    (root / "checkpoint-linked").symlink_to(elsewhere / "checkpoint-x")
    hopsfs = HopsworksFileStore(root, "Users/system/relate/graph", dataset_api=object())

    for checkpoint_id in (
        "x/../../../../elsewhere/checkpoint-x",
        "c1/../../../../elsewhere/checkpoint-x",
        "linked",
    ):
        for fetch in (files.fetch, hopsfs.fetch_independent):
            with pytest.raises(CheckpointMissingError, match="not an entry"):
                fetch(checkpoint_id, tmp_path / "target")
        files.remove(checkpoint_id)
    assert not (tmp_path / "target").exists()
    assert _files(elsewhere / "checkpoint-x") == _files(closed_store)
    files.fetch("c1", tmp_path / "target")


def test_an_interrupted_upload_never_carries_a_checkpoint_name(
    closed_store: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    files = LocalFileStore(tmp_path / "root")
    copied: list[str] = []

    def copy_two_files(source: str, target: str) -> None:
        if len(copied) == 2:
            raise OSError("the mount went away")
        copied.append(target)
        Path(target).write_bytes(Path(source).read_bytes())

    monkeypatch.setattr(shutil, "copyfile", copy_two_files)
    with pytest.raises(OSError, match="mount"):
        files.upload(closed_store, "c1")

    assert [entry.name for entry in files.root.iterdir()] == [".tmp-c1"]
    assert files.checkpoint_ids() == ["c1"]
    with pytest.raises(CheckpointMissingError):
        files.fetch("c1", tmp_path / "target")
    files.remove("c1")
    assert list(files.root.iterdir()) == []


def test_a_fetch_skips_files_deleted_underneath_it(
    closed_store: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    files = LocalFileStore(tmp_path / "root")
    files.upload(closed_store, "c1")
    copyfile = shutil.copyfile

    def delete_the_rest_after_the_first(source: str, target: str) -> None:
        copyfile(source, target)
        shutil.rmtree(files.root / "checkpoint-c1")

    monkeypatch.setattr(shutil, "copyfile", delete_the_rest_after_the_first)
    files.fetch("c1", tmp_path / "target")
    assert len(_files(tmp_path / "target")) == 1


class FakeDatasetApi:
    """The four calls of ``hopsworks``'s dataset API the file store makes,
    served from a local directory that stands for the project's files."""

    def __init__(self, project: Path, page: int) -> None:
        self._project = project
        self._page = page
        self.downloads: list[str] = []
        self.listings: list[tuple[str, int]] = []
        self.asked: list[str] = []

    def exists(self, path: str) -> bool:
        return (self._project / path).exists()

    def list(self, path: str, offset: int = 0, limit: int = 1000) -> list[str]:
        self.listings.append((path, offset))
        entries = sorted(entry.name for entry in (self._project / path).iterdir())
        return [f"{path}/{name}" for name in entries[offset : offset + limit]]

    def get(self, path: str) -> dict[str, Any]:
        self.asked.append(path)
        return {"attributes": {"path": path, "dir": (self._project / path).is_dir()}}

    def download(
        self, path: str, local_path: str | None = None, overwrite: bool = False
    ) -> str:
        assert overwrite
        self.downloads.append(path)
        shutil.copyfile(self._project / path, local_path)
        return local_path


def test_hopsfs_writes_through_the_mount_and_verifies_through_the_dataset_api(
    closed_store: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from auto_ontology.store import files as files_module

    project = tmp_path / "hopsfs"
    dataset_root = "Users/meb1/sales-ontology/relate/graph"
    api = FakeDatasetApi(project, page=2)
    monkeypatch.setattr(files_module, "_LIST_PAGE", 2)
    files = HopsworksFileStore(project / dataset_root, f"/{dataset_root}/", api)

    files.upload(closed_store, "c1")
    assert (project / dataset_root / "checkpoint-c1" / "manifest.json").is_file()
    assert api.downloads == [] and api.listings == []

    mounted = tmp_path / "mounted"
    files.fetch("c1", mounted)
    assert _files(mounted) == _files(closed_store)
    assert api.downloads == []

    downloaded = tmp_path / "downloaded"
    files.fetch_independent("c1", downloaded)
    assert _files(downloaded) == _files(closed_store)
    checkpoint = f"{dataset_root}/checkpoint-c1"
    assert sorted(api.downloads) == sorted(
        f"{checkpoint}/{name}" for name in _files(closed_store)
    )
    # Four entries at the top, listed two at a time.
    assert [offset for path, offset in api.listings if path == checkpoint] == [0, 2, 4]

    with pytest.raises(CheckpointMissingError, match="dataset API"):
        files.fetch_independent("c2", tmp_path / "absent")

    assert files.checkpoint_ids() == ["c1"]
    files.remove("c1")
    assert files.checkpoint_ids() == []


def test_expected_files_are_not_asked_about_and_everything_is_still_copied(
    closed_store: Path, tmp_path: Path
) -> None:
    project = tmp_path / "hopsfs"
    api = FakeDatasetApi(project, page=1000)
    files = HopsworksFileStore(project / "graph", "graph", api)
    files.upload(closed_store, "c1")
    checkpoint = project / "graph" / "checkpoint-c1"
    (checkpoint / "stray.txt").write_text("not the publisher's")
    (checkpoint / "extra" / "deep").mkdir(parents=True)
    (checkpoint / "extra" / "deep" / "file").write_text("nor this")
    names = sorted(_files(closed_store))
    assert any("/" in name for name in names)

    files.fetch_independent("c1", tmp_path / "hinted", [*names, "gone/missing"])

    # Only what the caller did not expect is asked about, the directories
    # that hold expected files excepted.
    assert sorted(api.asked) == [
        "graph/checkpoint-c1/extra",
        "graph/checkpoint-c1/extra/deep",
        "graph/checkpoint-c1/extra/deep/file",
        "graph/checkpoint-c1/stray.txt",
    ]
    assert _files(tmp_path / "hinted") == _files(checkpoint)
    assert not (tmp_path / "hinted" / "gone").exists()

    api.asked.clear()
    files.fetch_independent("c1", tmp_path / "plain")
    assert _files(tmp_path / "plain") == _files(checkpoint)
    # Without the hint every file and directory is asked about, once.
    assert len(api.asked) == len(set(api.asked)) == len(list(checkpoint.rglob("*")))


def test_a_download_that_fails_fails_the_independent_fetch(
    closed_store: Path, tmp_path: Path
) -> None:
    project = tmp_path / "hopsfs"
    api = FakeDatasetApi(project, page=1000)
    files = HopsworksFileStore(project / "graph", "graph", api)
    files.upload(closed_store, "c1")
    download = api.download

    def refuse_the_manifest(path: str, *args: Any, **kwargs: Any) -> str:
        if path.endswith("/manifest.json"):
            raise ConnectionError("the dataset API closed the connection")
        return download(path, *args, **kwargs)

    api.download = refuse_the_manifest
    with pytest.raises(ConnectionError):
        files.fetch_independent("c1", tmp_path / "downloaded")


def test_hopsfs_takes_the_dataset_api_from_the_process_login(
    closed_store: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import SimpleNamespace

    from auto_ontology.hopsworks import client

    project = tmp_path / "hopsfs"
    api = FakeDatasetApi(project, page=1000)
    logins: list[int] = []

    def login() -> SimpleNamespace:
        logins.append(1)
        return SimpleNamespace(get_dataset_api=lambda: api)

    monkeypatch.setattr(client, "login", login)
    files = HopsworksFileStore(project / "graph", "graph")
    files.upload(closed_store, "c1")
    assert logins == []

    files.fetch_independent("c1", tmp_path / "one")
    files.fetch_independent("c1", tmp_path / "two")
    assert logins == [1]
    assert _files(tmp_path / "two") == _files(closed_store)
