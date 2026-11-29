# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The ingest job's mount step: a source's catalog tables as feature groups.

After the sources' catalogs are ingested, every table of them is mounted with
:class:`~auto_ontology.hopsworks.mount.Mounter`, and the feature group of a
table with a column tagged as personal data carries the ``pii`` keyword
(:func:`~auto_ontology.hopsworks.mount.mark_pii`). Nothing is recorded about a
table that failed, so the next run mounts it; a table that is mounted already
is reused without asking the model again.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any, Protocol

from auto_ontology.hopsworks.mount import Column, Mount, Mounter, Table, mark_pii

logger = logging.getLogger(__name__)

_PII_KEYWORD_SET = "pii_keyword_set"


@dataclass(frozen=True)
class CatalogTable:
    table: Table
    #: A column of it is tagged as personal data.
    personal: bool


class Marks(Protocol):
    """Which feature groups carry the ``pii`` keyword because the ontology set it."""

    def ours(self, mount: Mount) -> bool: ...

    def record(self, mount: Mount, ours: bool) -> None: ...


class StoredMarks:
    """:class:`Marks` in the store's configuration, one key per feature group."""

    def ours(self, mount: Mount) -> bool:
        from auto_ontology.dal.settings import get_configuration

        return get_configuration(_key(mount)) == "true"

    def record(self, mount: Mount, ours: bool) -> None:
        from auto_ontology.dal.settings import set_configuration

        set_configuration(_key(mount), "true" if ours else "false")


def _key(mount: Mount) -> str:
    return f"{_PII_KEYWORD_SET}:{mount.name}:{mount.version}"


def _qualified(table: Table) -> str:
    return f"{table.schema}.{table.name}" if table.schema else table.name


def catalog_tables(database_name: str) -> list[CatalogTable]:
    """Every table of ``database_name`` in the catalog that has a column, its
    columns in ordinal order with their descriptions, and its declared key."""
    from auto_ontology.dal.datasources import (
        fetch_columns_for_table,
        fetch_table_by_id,
        fetch_table_column_names,
    )
    from auto_ontology.dal.pii import pii_tagged_column_ids

    read = []
    for listed in fetch_table_column_names(database_name):
        header = fetch_table_by_id(listed["id"])
        table = fetch_columns_for_table(listed["id"])
        if header is None or table is None:
            continue
        read.append((header, table))
    tagged = pii_tagged_column_ids(
        [column["id"] for _, table in read for column in table["columns"]]
    )
    return [
        CatalogTable(
            Table(
                schema=table["schema_name"] or None,
                name=table["table_name"],
                columns=tuple(
                    Column(column["column_name"], column.get("description"))
                    for column in table["columns"]
                ),
                primary_key=tuple(header.get("pk") or ()),
            ),
            personal=any(column["id"] in tagged for column in table["columns"]),
        )
        for header, table in read
    ]


def mount_database(
    mounter: Mounter,
    feature_store: Any,
    tables: Iterable[CatalogTable],
    marks: Marks,
) -> tuple[int, int]:
    """Mount every table of ``tables`` and keep the ``pii`` keyword of its
    feature group in step with its tags; returns (mounted, failed).

    A table that fails is logged and counted and the others go on. Nothing
    is recorded about it, so the next run tries it again. A feature group
    that reads the table but refused a column the source gained still gets
    its keyword: the personal data is in it already.
    """
    mounted = failed = 0
    for found in tables:
        mount = None
        try:
            mount = mounter.mount(found.table)
            _keep_pii(feature_store, mount, found.personal, marks)
        except Exception:
            logger.exception(
                "Could not mount %s; the next ingest tries it again",
                _qualified(found.table),
            )
            failed += 1
            if mount is None:
                _keep_pii_of_existing(mounter, feature_store, found, marks)
            continue
        mounted += 1
    return mounted, failed


def _keep_pii(feature_store: Any, mount: Mount, personal: bool, marks: Marks) -> None:
    ours = marks.ours(mount)
    if personal or ours:
        feature_group = feature_store.get_external_feature_group(
            mount.name, mount.version
        )
        now = mark_pii(feature_group, personal, ours)
        if now != ours:
            marks.record(mount, now)


def _keep_pii_of_existing(
    mounter: Mounter, feature_store: Any, found: CatalogTable, marks: Marks
) -> None:
    try:
        existing = mounter.find(found.table)
        if existing is not None:
            _keep_pii(feature_store, existing, found.personal, marks)
    except Exception:
        logger.exception(
            "Could not keep the pii keyword of %s in step either",
            _qualified(found.table),
        )


def data_source(feature_store: Any, name: str) -> Any:
    """The data source ``name`` of ``feature_store``.

    Raises ``LookupError`` when there is none: the client answers a missing
    name with an empty data source, not an error.
    """
    found = feature_store.get_data_source(name)
    if getattr(found, "storage_connector", None) is None:
        raise LookupError(f"data source {name!r} does not exist in this project")
    return found


def feature_class() -> Callable[..., Any]:
    """The ``hopsworks`` client's feature, which :class:`Mounter` builds."""
    from hsfs.feature import Feature

    return Feature


def mount_source(database_name: str, data_source_name: str) -> tuple[int, int]:
    """The mount step for ``database_name``, read through data source
    ``data_source_name``; returns (mounted, failed).

    Runs with the process's Hopsworks login, in the feature store and with
    the ``describe_tables`` switch of ``ontology.yaml``. Raises what the client
    raises when the feature store or the data source cannot be read, and
    ``LookupError`` when the data source does not exist.
    """
    from auto_ontology.hopsworks.client import feature_store
    from auto_ontology.hopsworks.config import load

    config = load()
    store = feature_store(config.feature_store)
    mounter = Mounter(
        store,
        data_source(store, data_source_name),
        feature_class(),
        describe=config.describe_tables,
    )
    mounted, failed = mount_database(
        mounter, store, catalog_tables(database_name), StoredMarks()
    )
    logger.info(
        "Mounted %d table(s) of %s as feature groups; %d failed and are tried "
        "again by the next ingest",
        mounted,
        database_name,
        failed,
    )
    return mounted, failed


def mount_sources(only: str | None = None) -> None:
    """The mount step for every source, or only for data source ``only``.

    Never raises: a source whose step fails is logged and the others go on.
    A source whose ingest failed in this run is mounted from the catalog it
    has.
    """
    from auto_ontology.connectors.sources import list_sources

    for source in list_sources():
        if only is not None and source["name"] != only:
            continue
        try:
            mount_source(source["database_name"], source["name"])
        except Exception:
            logger.exception(
                "Could not mount the tables of %s", source["database_name"]
            )
