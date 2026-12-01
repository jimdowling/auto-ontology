# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A stand-in for the ``hopsworks`` client, for processes that play a job pod.

Only on the path of those processes (``PYTHONPATH``), where the real client is
not installed. ``FAKE_HOPSWORKS`` names a JSON file with ``project``, the
directory that stands for the project's files; ``connector``, what the online
storage connector hands out; and ``log``, a file every call is appended to.

The dataset API answers in the shapes of
``hopsworks_common.core.dataset_api``: a listing is project-relative paths with
a leading slash, a path is accepted with or without one, and a download writes
to the file path it is given or into the directory it is given.
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from types import SimpleNamespace
from typing import Any


def _settings() -> dict[str, Any]:
    return json.loads(Path(os.environ["FAKE_HOPSWORKS"]).read_text())


def _record(call: str) -> None:
    with open(_settings()["log"], "a") as log:
        log.write(call + "\n")


class DatasetApi:
    def __init__(self, project: Path) -> None:
        self._project = project

    def _local(self, path: str) -> Path:
        return self._project / path.lstrip("/")

    def exists(self, path: str) -> bool:
        return self._local(path).exists()

    def list(self, path: str, offset: int = 0, limit: int = 1000) -> list[str]:
        directory = self._local(path)
        names = sorted(entry.name for entry in directory.iterdir())
        relative = directory.relative_to(self._project).as_posix()
        return [f"/{relative}/{name}" for name in names[offset : offset + limit]]

    def get(self, path: str) -> dict[str, Any]:
        local = self._local(path)
        return {
            "attributes": {
                "path": str(local),
                "dir": local.is_dir(),
                "size": local.stat().st_size,
            }
        }

    def download(
        self, path: str, local_path: str | None = None, overwrite: bool = False
    ) -> str:
        target = Path(local_path or os.getcwd())
        if target.is_dir():
            target = target / Path(path).name
        if target.exists() and not overwrite:
            raise OSError(f"{target} already exists, set overwrite=True")
        _record(f"download {path.lstrip('/')}")
        shutil.copyfile(self._local(path), target)
        return str(target)


class Project:
    def get_dataset_api(self) -> DatasetApi:
        return DatasetApi(Path(_settings()["project"]))

    def get_feature_store(self, name: str | None = None) -> SimpleNamespace:
        def connector() -> SimpleNamespace:
            _record("connector")
            return SimpleNamespace(**_settings()["connector"])

        return SimpleNamespace(get_online_storage_connector=connector)


def login() -> Project:
    _record("login")
    return Project()
