# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The alias feature groups, against a fake of the ``hopsworks`` client."""

from __future__ import annotations

import re
import sqlite3
from datetime import UTC, datetime
from typing import Any

import pandas as pd
import pytest

from auto_ontology.entities.aliases import AliasRow, EntityType
from auto_ontology.hopsworks.entity_aliases import (
    COLUMNS,
    KEY,
    AliasIngestionError,
    HopsworksAliasStore,
)

CUSTOMER = EntityType("term-1", "Customer")
NOW = datetime(2026, 11, 29, 12, tzinfo=UTC)


def _row(raw: str, **changes: Any) -> AliasRow:
    values: dict[str, Any] = {
        "source": "accounts",
        "source_version": 1,
        "column_name": "name",
        "raw_value": raw,
        "database_name": "crm",
        "schema_name": "public",
        "table_name": "accounts",
        "entity_type": "Customer",
        "canonical_id": "e-1",
        "canonical_name": "IBM",
        "normalized_value": "ibm",
        "method": "normalised",
        "score": 1.0,
        "pii": False,
        "src": "entity_resolution",
        "decided_at": NOW,
        "decided_by": "resolve#1",
        "embedding": (1.0, 0.0),
    }
    values.update(changes)
    return AliasRow(**values)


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
        self.frame = pd.DataFrame(columns=[f.name for f in features])
        self.keywords: list[str] = ["sales"]
        self.removed: list[pd.DataFrame] = []
        self.statuses = ["UPSERTED"]
        self.write_options: dict[str, Any] = {}

    def _check_types(self, frame: pd.DataFrame) -> None:
        # hsfs refuses a frame whose int64 column feeds an ``int`` feature.
        for feature in self.features:
            if feature.type == "int" and feature.name in frame:
                assert str(frame[feature.name].dtype) == "int32", feature.name

    def insert(self, frame: pd.DataFrame, write_options: dict[str, Any]) -> None:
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
        return self.groups[key]

    def get_feature_group(self, name: str, version: int) -> FeatureGroup | None:
        return self.groups.get((name, version))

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


@pytest.fixture
def fs() -> FeatureStore:
    return FeatureStore()


@pytest.fixture
def store(fs: FeatureStore) -> HopsworksAliasStore:
    return HopsworksAliasStore(
        fs,
        prefix="sales",
        dimension=2,
        feature=Feature,
        embedding_index=lambda name, dimension: ("index", name, dimension),
        marks=Marks(),
    )


def test_nothing_is_created_until_a_row_is_written(fs, store) -> None:
    assert store.read(CUSTOMER) == []
    assert store.by_normalised(CUSTOMER, "ibm") == []
    assert store.delete(CUSTOMER, [("accounts", 1, "name", "IBM")]) == 0
    store.mark_pii(CUSTOMER, True)
    assert fs.created == []


def test_the_feature_groups_of_a_type(fs, store) -> None:
    store.write(CUSTOMER, [_row("IBM")])

    aliases, vectors = fs.created
    assert (aliases["name"], aliases["version"]) == ("sales_customer_entity_alias", 1)
    assert aliases["primary_key"] == [
        "source",
        "source_version",
        "column_name",
        "raw_value",
    ]
    assert aliases["online_enabled"] is True
    assert "embedding_index" not in aliases, "its rows stay in the online table"
    types = {f.name: (f.type, f.online_type) for f in aliases["features"]}
    assert types["raw_value"] == ("string", "varchar(255)")
    assert types["source_version"] == ("int", None)
    assert types["decided_at"] == ("timestamp", None)
    assert list(types) == list(COLUMNS)
    assert (vectors["name"], vectors["primary_key"]) == (
        "sales_customer_entity_vectors",
        ["normalized_value"],
    )
    assert vectors["embedding_index"] == ("index", "sales_customer_entity_vectors_1", 2)
    types = {f.name: (f.type, f.online_type) for f in vectors["features"]}
    assert types == {
        "normalized_value": ("string", "varchar(255)"),
        "embedding": ("array<float>", None),
    }


def test_a_spelling_of_several_words_and_an_id_are_found(fs, store) -> None:
    store.write(
        CUSTOMER,
        [
            _row(
                "Fabrikam Retail (Fresno 20)",
                canonical_id="0b5e2a1c-9f1d-4a43-8c1e-2f6f6c1d7a10",
                normalized_value="fabrikam retail fresno 20",
            ),
            _row("O'Brien: Ltd \\ Co", normalized_value="obrien ltd co"),
        ],
    )

    found = store.by_normalised(CUSTOMER, "fabrikam retail fresno 20")
    assert [row.raw_value for row in found] == ["Fabrikam Retail (Fresno 20)"]
    by_id = store.by_canonical(CUSTOMER, ["0b5e2a1c-9f1d-4a43-8c1e-2f6f6c1d7a10"])
    assert [row.raw_value for row in by_id] == ["Fabrikam Retail (Fresno 20)"]
    assert (
        "WHERE `canonical_id` IN ('0b5e2a1c-9f1d-4a43-8c1e-2f6f6c1d7a10')"
        in (fs.queries[-1])
    )
    (quoted,) = store.by_normalised(CUSTOMER, "obrien ltd co")
    assert quoted.raw_value == "O'Brien: Ltd \\ Co"


def test_a_form_with_personal_data_loses_its_vector(fs, store) -> None:
    store.write(CUSTOMER, [_row("IBM")])
    vectors = fs.groups[("sales_customer_entity_vectors", 1)]
    assert vectors.frame["normalized_value"].tolist() == ["ibm"]

    store.write(CUSTOMER, [_row("Ibm", pii=True, embedding=None)])

    assert vectors.frame["normalized_value"].tolist() == []
    assert store.nearest(CUSTOMER, [1.0, 0.0], k=5) == []


def test_rows_round_trip(fs, store) -> None:
    rows = [
        _row("IBM"),
        _row("I.B.M.", method="person", src="person", decided_by="ada"),
        _row(
            "Jo Smith",
            schema_name=None,
            pii=True,
            embedding=None,
            normalized_value="jo smith",
        ),
    ]

    assert store.write(CUSTOMER, rows) == 3

    group = fs.groups[("sales_customer_entity_alias", 1)]
    assert group.write_options["wait_for_online_ingestion"] is True
    vectors = fs.groups[("sales_customer_entity_vectors", 1)]
    assert vectors.frame["normalized_value"].tolist() == ["ibm"]
    assert str(vectors.frame["embedding"][0].dtype) == "float32"
    read = {row.raw_value: row for row in store.read(CUSTOMER)}
    assert fs.queries == [
        f"SELECT {', '.join(f'`{c}`' for c in COLUMNS)} FROM `sales_customer_entity_alias_1`"
    ]
    assert read["I.B.M."].method == "person" and read["I.B.M."].decided_by == "ada"
    assert read["Jo Smith"].schema_name is None and read["Jo Smith"].pii
    assert read["IBM"].embedding is None, "the SQL read leaves the vectors out"
    found = {row.raw_value: row for row in store.by_canonical(CUSTOMER, ["e-1"])}
    assert found["IBM"].decided_at == NOW
    assert {row.raw_value for row in store.by_normalised(CUSTOMER, "ibm")} == {
        "IBM",
        "I.B.M.",
    }


def test_delete_by_key(fs, store) -> None:
    store.write(CUSTOMER, [_row("IBM"), _row("I.B.M.")])

    assert store.delete(CUSTOMER, [("accounts", 1, "name", "IBM")]) == 1

    group = fs.groups[("sales_customer_entity_alias", 1)]
    assert list(group.removed[0].columns) == list(KEY)
    assert [row.raw_value for row in store.read(CUSTOMER)] == ["I.B.M."]


def test_a_failed_ingestion_raises(fs, store) -> None:
    store.write(CUSTOMER, [_row("IBM")])
    fs.groups[("sales_customer_entity_alias", 1)].statuses = ["FAILED"]

    with pytest.raises(AliasIngestionError):
        store.write(CUSTOMER, [_row("I.B.M.")])


def test_nearest_by_cosine(store) -> None:
    store.write(
        CUSTOMER,
        [
            _row("IBM"),
            _row("I.B.M."),
            _row("Apple", embedding=(0.0, 1.0), normalized_value="apple"),
            _row("Jo", embedding=None, normalized_value="jo"),
        ],
    )

    hits = store.nearest(CUSTOMER, [1.0, 0.1], k=5)

    assert sorted(row.raw_value for row, _ in hits[:2]) == ["I.B.M.", "IBM"]
    assert hits[2][0].raw_value == "Apple"
    assert hits[0][1] == pytest.approx(0.995, abs=0.001)
    assert hits[0][0].embedding == (1.0, 0.0)


def test_the_pii_keyword_is_kept_in_step_and_only_ours_removed(fs, store) -> None:
    store.write(CUSTOMER, [_row("IBM")])
    group = fs.groups[("sales_customer_entity_alias", 1)]

    store.mark_pii(CUSTOMER, True)
    assert group.keywords == ["sales", "pii"]
    store.mark_pii(CUSTOMER, False)
    assert group.keywords == ["sales"]
    group.keywords = ["pii"]
    store.mark_pii(CUSTOMER, False)
    assert group.keywords == ["pii"], "a keyword a person set stays"


def test_spellings_of_several_forms_are_found_in_one_read(fs, store) -> None:
    assert store.by_normalised_in(CUSTOMER, ["ibm"]) == []
    store.write(
        CUSTOMER,
        [
            _row("IBM"),
            _row("Apple", canonical_id="e-2", normalized_value="apple"),
            _row("Pear", canonical_id="e-3", normalized_value="pear"),
        ],
    )

    found = store.by_normalised_in(CUSTOMER, ["ibm", "apple", "litware"])

    assert sorted(row.raw_value for row in found) == ["Apple", "IBM"]
    assert store.by_normalised_in(CUSTOMER, []) == []


def test_a_page_of_entities_is_ordered_by_name_without_case(fs, store) -> None:
    assert store.entity_page(CUSTOMER, skip=0, limit=10) == ([], 0)
    store.write(
        CUSTOMER,
        [
            _row("IBM"),
            _row("I.B.M."),
            _row("apple", canonical_id="e-2", canonical_name="apple"),
            _row("Zeta", canonical_id="e-3", canonical_name="Zeta"),
            _row("Beta", canonical_id="e-4", canonical_name="Beta"),
        ],
    )

    assert store.entity_page(CUSTOMER, skip=0, limit=2) == (["e-2", "e-4"], 4)
    assert store.entity_page(CUSTOMER, skip=2, limit=2) == (["e-1", "e-3"], 4)
    assert "LIMIT 2 OFFSET 2" in fs.queries[-2]
