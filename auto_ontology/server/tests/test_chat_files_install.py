# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The app chooses its chat files when it starts, before it serves."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from auto_ontology.hopsworks import config, ontology_store
from auto_ontology.infra import chat_files
from auto_ontology.server import __main__ as main


@pytest.fixture
def started(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    """The app's start with its stores replaced: what ran, in order, and
    which chat files the graph's start found installed."""
    order: list[Any] = []

    def start(app: FastAPI) -> None:
        order.append(("graph", chat_files.files().root))
        app.state.graph = object()
        app.state.vectors_server = SimpleNamespace(address=None)

    monkeypatch.setattr(
        main, "_prepare_store_on_hopsworks", lambda: order.append("schema")
    )
    monkeypatch.setattr(main.graph_lifecycle, "start", start)
    monkeypatch.setattr(main.graph_lifecycle, "stop", lambda _app: None)
    monkeypatch.setattr(main, "start_pool", lambda *_args: None)
    monkeypatch.setattr(main, "shutdown_pool", lambda: None)
    monkeypatch.setattr(main, "close_store", lambda: None)
    return order


def test_the_app_installs_its_chat_files_at_start_and_removes_them_at_stop(
    started: list[Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(ontology_store.STORE_ROOT_VARIABLE, str(tmp_path))

    with TestClient(main.create_app()):
        installed = chat_files.files()
        assert isinstance(installed, chat_files.DirectoryChatFiles)
        assert installed.root == tmp_path

    assert started == ["schema", ("graph", tmp_path)]
    with pytest.raises(chat_files.ChatFilesNotInstalledError):
        chat_files.files()


def test_an_app_whose_system_directory_every_member_reads_does_not_start(
    started: list[Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mount = tmp_path / "hopsfs"
    shared = mount / "Resources" / "ontology" / "sales-ontology"
    shared.mkdir(parents=True)
    (shared / "ontology.yaml").write_text("schema_version: 1\n")
    monkeypatch.setattr(config, "_HOPSFS_MOUNT", mount)
    monkeypatch.setattr(ontology_store, "_HOPSFS", mount)
    monkeypatch.setenv(
        "ONTOLOGY_CONFIG", "Resources/ontology/sales-ontology/ontology.yaml"
    )
    monkeypatch.delenv(ontology_store.STORE_ROOT_VARIABLE, raising=False)

    with pytest.raises(ValueError, match="every member reads"):
        with TestClient(main.create_app()):
            pass

    assert started == ["schema"]
