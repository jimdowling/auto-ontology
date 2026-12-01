# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Reviewing entity resolution: the columns that name a Term's entities, and
the entities with their spellings.

Which spellings a caller sees is
:func:`~auto_ontology.server.authz.may_read_values`: a spelling the caller may
not read is counted and left out, and so is the entity's name unless the
caller may read every spelling, since the name is one of them or a person's.
Whether a spelling is personal data is its column's ``PII`` tag now
(:mod:`auto_ontology.entities.personal`), not only what the row recorded when
it was resolved, and a spelling of a column no longer linked to the Term is
taken for personal data.

The alias rows are the system's feature groups
(:mod:`auto_ontology.hopsworks.entity_aliases`), read and written as the app's
Hopsworks login.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Collection, Iterable, Sequence
from typing import Any

from auto_ontology.dal.entity_columns import list_by_term
from auto_ontology.dal.pii import pii_tagged_column_ids
from auto_ontology.dal.terms import get_slim_term_by_id
from auto_ontology.entities import decisions
from auto_ontology.entities.aliases import AliasKey, AliasRow, AliasStore, EntityType
from auto_ontology.entities.errors import AliasesUnavailable
from auto_ontology.entities.lookup import by_entity, entity_name, spellings
from auto_ontology.entities.personal import CurrentPersonalData, personal_columns
from auto_ontology.hopsworks.identity import Caller
from auto_ontology.server.authz import may_read_values

_lock = threading.Lock()
_store: AliasStore | None = None


def alias_store() -> AliasStore:
    """The system's alias feature groups, opened on first use and kept.
    Raises :class:`~auto_ontology.entities.errors.AliasesUnavailable` when
    the configuration or the Hopsworks login fails, and the store raises it
    when Hopsworks fails a read."""
    global _store
    with _lock:
        if _store is None:
            try:
                from auto_ontology.hopsworks.client import feature_store
                from auto_ontology.hopsworks.config import load
                from auto_ontology.hopsworks.entity_aliases import (
                    HopsworksAliasStore,
                )

                config = load()
                _store = HopsworksAliasStore(
                    feature_store(config.feature_store),
                    system=config.name,
                    prefix=config.feature_group_stem,
                    dimension=config.embedding.dimension,
                )
            except Exception as error:
                raise AliasesUnavailable(str(error)) from error
        return _store


def current(store: AliasStore, kind: EntityType) -> AliasStore:
    """``store`` with each row of ``kind`` flagged personal data as its
    column's ``PII`` tag is now, read from the graph bound to the caller."""
    return CurrentPersonalData(store, personal_columns([kind.term_id]))


def entity_type(term_id: str) -> EntityType | None:
    """The entity type of Term ``term_id``, or ``None`` when no Term has it."""
    term = get_slim_term_by_id(term_id)
    return EntityType(term["id"], term["name"]) if term else None


def entity_columns(term_id: str, states: Iterable[str] | None) -> list[dict[str, Any]]:
    """The NAMES links to ``term_id`` in ``states`` (all when ``None``), each
    with ``pii``: whether its column is tagged ``PII``."""
    links = list_by_term(term_id, states=states)
    personal = pii_tagged_column_ids([link["column_id"] for link in links])
    return [{**link, "pii": link["column_id"] in personal} for link in links]


def _spelling(row: AliasRow) -> dict[str, Any]:
    return {
        "source": row.source,
        "source_version": row.source_version,
        "database_name": row.database_name,
        "schema_name": row.schema_name,
        "table_name": row.table_name,
        "column_name": row.column_name,
        "raw_value": row.raw_value,
        "method": row.method,
        "score": row.score,
        "pii": row.pii,
        "decided_by": row.decided_by,
        "decided_at": row.decided_at,
    }


def view(canonical_id: str, rows: Iterable[AliasRow], caller: Caller) -> dict[str, Any]:
    """Entity ``canonical_id`` of ``rows`` as ``caller`` may see it."""
    members = spellings(rows)
    shown = [row for row in members if may_read_values(caller, personal=row.pii)]
    return {
        "id": canonical_id,
        "name": entity_name(members)
        if members and len(shown) == len(members)
        else None,
        "spellings": [_spelling(row) for row in shown],
        "spelling_count": len(members),
        "withheld": len(members) - len(shown),
    }


def entities_page(
    store: AliasStore, kind: EntityType, caller: Caller, *, skip: int, limit: int
) -> dict[str, Any]:
    """One page of ``kind``'s entities, ordered by name, as ``caller`` may
    see them, with ``total``: how many entities the type has."""
    store = current(store, kind)
    ids, total = store.entity_page(kind, skip=skip, limit=limit)
    grouped = by_entity(store.by_canonical(kind, ids)) if ids else {}
    data = [view(cid, grouped[cid], caller) for cid in ids if cid in grouped]
    return {"data": data, "count": len(data), "total": total}


def merge(
    store: AliasStore,
    kind: EntityType,
    into: str,
    others: Collection[str],
    *,
    caller: Caller,
    name: str | None,
    fence: Callable[[], None],
) -> dict[str, Any]:
    """Join ``others`` to ``into`` as ``caller``'s decision; returns the
    joined entity. The rows written carry their column's ``PII`` tag as it is
    now. Raises ``LookupError``, writing nothing, when one of them has no
    spelling, and what :func:`~auto_ontology.entities.decisions.merge`
    raises, ``fence``'s errors among them."""
    store = current(store, kind)
    pinned = decisions.merge(
        store, kind, into, others, by=caller.username, name=name, fence=fence
    )
    return view(into, pinned, caller)


def split(
    store: AliasStore,
    kind: EntityType,
    canonical_id: str,
    key: AliasKey,
    *,
    caller: Caller,
    into: str | None,
    name: str | None,
    fence: Callable[[], None],
) -> dict[str, Any]:
    """Move spelling ``key`` out of entity ``canonical_id`` as ``caller``'s
    decision, into entity ``into`` or a new one; returns the entity it moved
    into.

    Raises ``LookupError``, writing nothing, when the entity has no such
    spelling, the caller may not read it, or ``into`` has no spelling: a
    spelling the caller may not see cannot be confirmed by guessing it. And
    what :func:`~auto_ontology.entities.decisions.split` raises, ``fence``'s
    errors among them.
    """
    store = current(store, kind)
    row = next(
        (
            found
            for found in store.by_canonical(kind, [canonical_id])
            if found.key == key
        ),
        None,
    )
    if row is None or not may_read_values(caller, personal=row.pii):
        raise LookupError(f"{kind.name} entity {canonical_id} has no such spelling")
    moved = decisions.split(
        store,
        kind,
        canonical_id,
        key,
        by=caller.username,
        into=into,
        name=name,
        fence=fence,
    )
    # Read back without the moved row: the read may not see the write yet.
    joined: Sequence[AliasRow] = (
        [found for found in store.by_canonical(kind, [into]) if found.key != key]
        if into is not None
        else []
    )
    return view(moved.canonical_id, [*joined, moved], caller)
