# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A system built with the earlier layout, which is rebuilt, never started
over (plan D30).

The earlier layout kept the ontology in RonDB tables and published a
projection of it as ``relate.db`` beside ``ontology.yaml``. Either one at
generation 0 means the graph store would start empty over an ontology, so
:func:`auto_ontology.store.writer.first_start`, which the app and every job
go through, refuses the system: whichever of them starts first.
"""

from __future__ import annotations

from pathlib import Path

from sqlalchemy import text

#: The schema step that created the RonDB ontology's first table.
LEGACY_STEP = "create:catalog_database"
REBUILD = (
    "Delete the system and build it again: this version keeps the ontology in "
    "a relate store, and an optional model export taken before the upgrade "
    "can be imported into the new system."
)


def legacy_rondb_ontology() -> str | None:
    """Why RonDB holds an ontology of the earlier layout, or ``None``.

    The ontology's tables were created (``schema_version`` records
    :data:`LEGACY_STEP`) and hold a database. Both, because a system built on
    the graph store before the move to it recorded the step and left the
    tables empty; this build declares none of them and creates none.
    """
    from auto_ontology.dal import schema as s
    from auto_ontology.dal.migrations import applied_steps
    from auto_ontology.dal.session import store

    if LEGACY_STEP not in applied_steps():
        return None
    table = f"{s.TABLE_PREFIX}catalog_database"
    if not store().query_read(text(f"SELECT 1 AS found FROM `{table}` LIMIT 1")):
        return None
    return f"RonDB holds the ontology of the earlier layout in {table} and the tables after it"


def earlier_layout(legacy_store: Path) -> str | None:
    """Why the system was built with the earlier layout, or ``None``:
    ``legacy_store``, the projection's ``relate.db``, exists, or RonDB holds
    the ontology (:func:`legacy_rondb_ontology`)."""
    if legacy_store.exists():
        return (
            f"{legacy_store} exists: the system was built with the earlier "
            "layout and keeps its ontology in RonDB tables"
        )
    return legacy_rondb_ontology()
