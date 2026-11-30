# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Which columns name entities, and of which type: the NAMES links.

A link says that the values of a catalog column name real-world things of a
Term, its entity type: ``Customer.Company`` names Customers. Compilation's
model proposes links (:mod:`auto_ontology.semantic.entity_columns`); a person
certifies or rejects them, and entity resolution (:mod:`auto_ontology.jobs.resolve`)
resolves the values of certified links only.

A person's decision is final for the job: a later proposal never changes a
certified or rejected link, and a column that a person certified for one Term
is not proposed for another, nor certified for another
(:class:`~auto_ontology.entities.errors.CertifiedForAnotherTerm`).
"""

from __future__ import annotations

from collections.abc import Collection, Iterable
from typing import Any

from sqlalchemy import Select, and_, select, tuple_

from auto_ontology.dal import ops
from auto_ontology.dal import schema as s
from auto_ontology.dal.session import store, write_transaction
from auto_ontology.dal.types import utcnow
from auto_ontology.entities.errors import CertifiedForAnotherTerm

_names = s.column__names


def _linked() -> Select:
    """Every link with the column, table, schema, database and Term it joins."""
    return select(
        _names.c.column_id,
        s.catalog_column.c.name.label("column_name"),
        s.catalog_column.c.data_type,
        s.catalog_table.c.id.label("table_id"),
        s.catalog_table.c.name.label("table_name"),
        s.catalog_schema.c.name.label("schema_name"),
        s.catalog_database.c.name.label("database_name"),
        _names.c.term_id,
        s.term.c.name.label("term_name"),
        _names.c.state,
        _names.c.proposed_by,
        _names.c.proposer,
        _names.c.reason,
        _names.c.proposed_at,
        _names.c.decided_by,
        _names.c.decided_at,
    ).select_from(
        _names.join(s.catalog_column, s.catalog_column.c.id == _names.c.column_id)
        .join(s.catalog_table, s.catalog_table.c.id == s.catalog_column.c.table_id)
        .join(s.catalog_schema, s.catalog_schema.c.id == s.catalog_table.c.schema_id)
        .join(
            s.catalog_database,
            s.catalog_database.c.id == s.catalog_schema.c.database_id,
        )
        .join(s.term, s.term.c.id == _names.c.term_id)
    )


def _ordered(query: Select) -> Select:
    return query.order_by(
        s.catalog_database.c.name,
        s.catalog_schema.c.name,
        s.catalog_table.c.name,
        s.catalog_column.c.name,
        s.term.c.name,
    )


def get_link(column_id: str, term_id: str) -> dict[str, Any] | None:
    """The link of ``column_id`` to ``term_id`` with its catalog names, or ``None``."""
    rows = store().query_read(
        _linked().where(_names.c.column_id == column_id, _names.c.term_id == term_id)
    )
    return rows[0] if rows else None


def propose(
    column_id: str,
    term_id: str,
    *,
    proposed_by: str = s.NAMES_BY_MODEL,
    proposer: str | None = None,
    reason: str | None = None,
) -> bool:
    """Propose that ``column_id`` names entities of ``term_id``; returns
    whether the proposal was stored.

    A link that is still proposed takes the new proposer, reason and time.
    Nothing is stored when a person has certified or rejected this link, or
    has certified the column for another Term. Raises the driver's integrity
    error when the column or the Term does not exist.
    """
    with write_transaction():
        decided = store().query_read(
            select(_names.c.term_id, _names.c.state)
            .where(
                _names.c.column_id == column_id,
                _names.c.state != s.NAMES_PROPOSED,
            )
            .with_for_update()
        )
        if any(
            row["term_id"] == term_id or row["state"] == s.NAMES_CERTIFIED
            for row in decided
        ):
            return False
        ops.upsert(
            _names,
            {
                "column_id": column_id,
                "term_id": term_id,
                "state": s.NAMES_PROPOSED,
                "proposed_by": proposed_by,
                "proposer": proposer,
                "reason": reason,
                "proposed_at": utcnow(),
            },
            key=["column_id", "term_id"],
            set_=lambda new: {
                "proposed_by": new.proposed_by,
                "proposer": new.proposer,
                "reason": new.reason,
                "proposed_at": new.proposed_at,
            },
        )
    return True


def _decide(column_id: str, term_id: str, state: str, by: str | None) -> dict[str, Any]:
    now = utcnow()
    ops.upsert(
        _names,
        {
            "column_id": column_id,
            "term_id": term_id,
            "state": state,
            "proposed_by": s.NAMES_BY_PERSON,
            "proposer": by,
            "proposed_at": now,
            "decided_by": by,
            "decided_at": now,
        },
        key=["column_id", "term_id"],
        set_=lambda new: {
            "state": new.state,
            "decided_by": new.decided_by,
            "decided_at": new.decided_at,
        },
    )
    link = get_link(column_id, term_id)
    if link is None:
        raise LookupError(f"column {column_id} or Term {term_id} is gone")
    return link


def certify(column_id: str, term_id: str, *, by: str | None) -> dict[str, Any]:
    """Certify that ``column_id`` names entities of ``term_id``, as person
    ``by``; returns the link. A link nobody proposed is created certified.
    Raises :class:`~auto_ontology.entities.errors.CertifiedForAnotherTerm`,
    writing nothing, when the column is certified for another Term, as
    :func:`propose` refuses to propose it, and the driver's integrity error
    when the column or the Term does not exist."""
    with write_transaction():
        elsewhere = store().query_read(
            select(_names.c.term_id)
            .where(
                _names.c.column_id == column_id,
                _names.c.term_id != term_id,
                _names.c.state == s.NAMES_CERTIFIED,
            )
            .with_for_update()
        )
        if elsewhere:
            other = min(row["term_id"] for row in elsewhere)
            raise CertifiedForAnotherTerm(
                f"column {column_id} is certified for Term {other}"
            )
        return _decide(column_id, term_id, s.NAMES_CERTIFIED, by)


def reject(column_id: str, term_id: str, *, by: str | None) -> dict[str, Any]:
    """Reject the link of ``column_id`` to ``term_id``, as person ``by``;
    returns it. A rejected link is kept, so it is never proposed again."""
    return _decide(column_id, term_id, s.NAMES_REJECTED, by)


def withdraw_proposals(table_id: str, keep: Collection[tuple[str, str]] = ()) -> int:
    """Delete the links of ``table_id``'s columns that the model proposed
    and nobody decided, except the ``(column_id, term_id)`` pairs in
    ``keep``; returns how many were deleted."""
    columns = select(s.catalog_column.c.id).where(
        s.catalog_column.c.table_id == table_id
    )
    where = and_(
        _names.c.column_id.in_(columns),
        _names.c.state == s.NAMES_PROPOSED,
        _names.c.proposed_by == s.NAMES_BY_MODEL,
    )
    if keep:
        where = and_(where, tuple_(_names.c.column_id, _names.c.term_id).not_in(keep))
    return len(
        ops.delete_returning(_names, where, [_names.c.column_id, _names.c.term_id])
    )


def list_by_term(
    term_id: str, *, states: Iterable[str] | None = None
) -> list[dict[str, Any]]:
    """The links to ``term_id``, in any state or only in ``states``, ordered
    by database, schema, table and column."""
    query = _linked().where(_names.c.term_id == term_id)
    if states is not None:
        query = query.where(_names.c.state.in_(list(states)))
    return store().query_read(_ordered(query))


def list_for_table(table_id: str) -> list[dict[str, Any]]:
    """The links of ``table_id``'s columns, in any state."""
    return store().query_read(
        _ordered(_linked().where(s.catalog_table.c.id == table_id))
    )


def list_certified() -> list[dict[str, Any]]:
    """Every certified link, ordered by Term name, then database, schema,
    table and column: what entity resolution resolves."""
    return store().query_read(
        _linked()
        .where(_names.c.state == s.NAMES_CERTIFIED)
        .order_by(
            s.term.c.name,
            s.catalog_database.c.name,
            s.catalog_schema.c.name,
            s.catalog_table.c.name,
            s.catalog_column.c.name,
        )
    )


def tables_with_terms(database_name: str) -> list[dict[str, Any]]:
    """The tables of ``database_name`` that represent a Term, each with its
    description and its Terms (``id``, ``name``, ``description``), ordered by
    schema and table name."""
    rows = store().query_read(
        select(
            s.catalog_table.c.id.label("table_id"),
            s.catalog_table.c.name.label("table_name"),
            s.catalog_table.c.description.label("table_description"),
            s.catalog_schema.c.name.label("schema_name"),
            s.term.c.id.label("term_id"),
            s.term.c.name.label("term_name"),
            s.term.c.description.label("term_description"),
        )
        .select_from(
            s.table__term.join(s.term, s.term.c.id == s.table__term.c.term_id)
            .join(s.catalog_table, s.catalog_table.c.id == s.table__term.c.table_id)
            .join(
                s.catalog_schema,
                s.catalog_schema.c.id == s.catalog_table.c.schema_id,
            )
            .join(
                s.catalog_database,
                s.catalog_database.c.id == s.catalog_schema.c.database_id,
            )
        )
        .where(s.catalog_database.c.name == database_name)
        .order_by(s.catalog_schema.c.name, s.catalog_table.c.name, s.term.c.name)
    )
    tables: dict[str, dict[str, Any]] = {}
    for row in rows:
        table = tables.setdefault(
            row["table_id"],
            {
                "table_id": row["table_id"],
                "table_name": row["table_name"],
                "schema_name": row["schema_name"],
                "database_name": database_name,
                "description": row["table_description"],
                "terms": [],
            },
        )
        table["terms"].append(
            {
                "id": row["term_id"],
                "name": row["term_name"],
                "description": row["term_description"],
            }
        )
    return list(tables.values())
