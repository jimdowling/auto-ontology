# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A fake of the ``hopsworks`` client's feature store, enough for the alias
feature groups: groups keyed by name and version, their online rows in a
frame, which a write to the offline store would fail, and SQL on them run on
SQLite."""

from __future__ import annotations

import re
import sqlite3
from typing import Any

import pandas as pd

from auto_ontology.hopsworks.entity_aliases import KEY


class ClientError(Exception):
    """What the client raises for a backend answer: its HTTP status and the
    backend's error code, as ``RestAPIError`` carries them."""

    def __init__(self, status: int, error_code: int | None = None) -> None:
        super().__init__(f"HTTP {status}, error code {error_code}")
        self.response = type("Response", (), {"status_code": status})()
        self.error_code = error_code


class Feature:
    def __init__(self, name: str, type: str, online_type: str | None = None) -> None:
        self.name, self.type, self.online_type = name, type, online_type


class Ingestion:
    def __init__(self, statuses: list[str]) -> None:
        self.id = 7
        self.results = [type("R", (), {"status": s})() for s in statuses]


class FeatureGroup:
    def __init__(
        self,
        name: str,
        version: int,
        features: list[Feature],
        primary_key: list[str] = list(KEY),
    ) -> None:
        self.name, self.version, self.features = name, version, features
        self.primary_key = primary_key
        self.description: str | None = None
        self.frame = pd.DataFrame(columns=[f.name for f in features])
        self.keywords: list[str] = ["sales"]
        self.removed: list[pd.DataFrame] = []
        self.statuses = ["UPSERTED"]
        self.write_options: dict[str, Any] = {}
        #: Refuses every read from the vector database when set.
        self.read_failure: Exception | None = None

    def _check_types(self, frame: pd.DataFrame) -> None:
        # hsfs refuses a frame whose int64 column feeds an ``int`` feature.
        for feature in self.features:
            if feature.type == "int" and feature.name in frame:
                assert str(frame[feature.name].dtype) == "int32", feature.name

    def insert(
        self,
        frame: pd.DataFrame,
        storage: str | None = None,
        write_options: dict[str, Any] | None = None,
    ) -> None:
        assert storage == "online", "the offline store would keep the rows"
        self._check_types(frame)
        self.write_options = write_options
        both = [self.frame, frame] if len(self.frame) else [frame]
        keyed = pd.concat(both).drop_duplicates(self.primary_key, keep="last")
        self.frame = keyed.reset_index(drop=True)

    def get_latest_online_ingestion(self) -> Ingestion:
        return Ingestion(self.statuses)

    def remove_rows(
        self, frame: pd.DataFrame, storage: str, write_options: dict
    ) -> None:
        assert storage == "online"
        self._check_types(frame)
        self.removed.append(frame)
        gone = set(frame.itertuples(index=False, name=None))
        key = list(frame.columns)
        self.frame = self.frame[
            [
                tuple(row) not in gone
                for row in self.frame[key].itertuples(index=False, name=None)
            ]
        ].reset_index(drop=True)

    def read(self, online: bool, dataframe_type: str) -> pd.DataFrame:
        """The group's rows, as an embedding index's group answers a read
        online: from the vector database."""
        assert online and dataframe_type == "pandas"
        if self.read_failure is not None:
            raise self.read_failure
        return self.frame.copy()

    def find_neighbors(
        self, vector: list[float], k: int
    ) -> list[tuple[float, list[Any]]]:
        names = [f.name for f in self.features]
        return [
            (0.5, [row[name] for name in names])
            for row in self.frame.to_dict("records")
        ][:k]

    def get_keywords(self) -> list[str]:
        return list(self.keywords)

    def set_keywords(self, keywords: list[str]) -> list[str]:
        self.keywords = list(keywords)
        return self.keywords


class FeatureStore:
    def __init__(self) -> None:
        self.groups: dict[tuple[str, int], FeatureGroup] = {}
        self.created: list[dict[str, Any]] = []
        self.queries: list[str] = []
        #: Raised by every lookup of a group by name, and of the listing,
        #: when set.
        self.failure: Exception | None = None
        self.listing_failure: Exception | None = None
        self.listings = 0

    def get_or_create_feature_group(self, **kwargs: Any) -> FeatureGroup:
        key = (kwargs["name"], kwargs["version"])
        if key not in self.groups:
            self.created.append(kwargs)
            self.groups[key] = FeatureGroup(
                kwargs["name"],
                kwargs["version"],
                kwargs["features"],
                kwargs["primary_key"],
            )
            self.groups[key].description = kwargs.get("description")
        return self.groups[key]

    def get_feature_group(self, name: str, version: int) -> FeatureGroup | None:
        if self.failure is not None:
            raise self.failure
        return self.groups.get((name, version))

    def get_feature_groups(self) -> list[FeatureGroup]:
        if self.listing_failure is not None:
            raise self.listing_failure
        self.listings += 1
        return list(self.groups.values())

    def sql(self, query: str, dataframe_type: str, online: bool) -> pd.DataFrame:
        assert online and dataframe_type == "pandas"
        self.queries.append(query)
        (table,) = re.findall(r"FROM `(\w+)_1`", query)
        group = self.groups[(table, 1)]
        # It runs for real on SQLite, which reads MySQL's quoting but not the
        # escapes of text() and MySQL.
        statement = query.replace("\\:", ":").replace("\\\\", "\\")
        with sqlite3.connect(":memory:") as connection:
            group.frame.to_sql(f"{group.name}_{group.version}", connection, index=False)
            return pd.read_sql_query(
                statement,
                connection,
                parse_dates=["decided_at"] if "`decided_at`" in query else None,
            )


class Marks:
    def __init__(self) -> None:
        self.ours_by_name: dict[str, bool] = {}

    def ours(self, mount: Any) -> bool:
        return self.ours_by_name.get(mount.name, False)

    def record(self, mount: Any, ours: bool) -> None:
        self.ours_by_name[mount.name] = ours
