# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Which columns name entities, and of which type, on the relate store.

A link is a ``NAMES`` relationship from a ``Column`` to a ``Term``, its entity
type: ``Customer.Company`` names Customers. There is at most one per column
and Term. Compilation's model proposes links
(:mod:`auto_ontology.semantic.entity_columns`); a person certifies or rejects
them, and entity resolution (:mod:`auto_ontology.jobs.resolve`) resolves the
values of certified links only.

A person's decision is final for the job: a later proposal never changes a
certified or rejected link, and a column that a person certified for one Term
is not proposed for another, nor certified for another
(:class:`~auto_ontology.entities.errors.CertifiedForAnotherTerm`). A
rejected link is kept, never deleted, so the
model does not propose it again; the readers that want live links filter on
``state``. A link goes with its column or its Term.

Provenance: a model's proposal is stamped as the model's, with the model's
name (``proposer``) as ``src_ref``; a certification, a rejection and a
person's proposal as the person's, with their user name.
"""

from __future__ import annotations

from collections.abc import Collection, Iterable
from typing import Any

import relate

from auto_ontology.dal.schema import (
    NAMES_BY_MODEL,
    NAMES_BY_PERSON,
    NAMES_CERTIFIED,
    NAMES_PROPOSED,
    NAMES_REJECTED,
)
from auto_ontology.dal.types import utcnow
from auto_ontology.entities.errors import CertifiedForAnotherTerm
from auto_ontology.store import cypher, graph_schema, provenance
from auto_ontology.store.context import graph_transaction
from auto_ontology.store.provenance import Source

#: The table, schema and database of a bound column ``c``.
_PARENTS = (
    "MATCH (x:Table)-[:CONTAINS]->(c)\n"
    "MATCH (s:Schema)-[:CONTAINS]->(x)\n"
    "MATCH (d:Database)-[:CONTAINS]->(s)\n"
)

#: A link ``r`` from ``c`` to ``t`` with the catalog names around it.
_FIELDS = (
    "c.id AS column_id, c.name AS column_name, c.data_type AS data_type,\n"
    "  x.id AS table_id, x.name AS table_name, s.name AS schema_name,\n"
    "  d.name AS database_name, t.id AS term_id, t.name AS term_name,\n"
    "  r.state AS state, r.proposed_by AS proposed_by, r.proposer AS proposer,\n"
    "  r.reason AS reason, r.proposed_at AS proposed_at,\n"
    "  r.decided_by AS decided_by, r.decided_at AS decided_at"
)

#: The order of a list of links: by catalog path, then Term, then a unique key.
_CATALOG_ORDER = (
    "ORDER BY database_name, schema_name, table_name, column_name, term_name,"
    " term_id, column_id"
)

_LINK = (
    "MATCH (c:Column {id: $column_id})\n"
    f"MATCH (c)-[r:{graph_schema.NAMES}]->(t:Term)\n"
    "WHERE t.id = $term_id\n"
)


def _values(values: dict[str, Any]) -> dict[str, Any]:
    """*values* as a link stores them: bounded, and checked against the SQL
    columns' vocabularies. Raises ``ValueError`` for a state or a proposer
    kind outside them."""
    out = dict(values)
    if "state" in out:
        graph_schema.check_names_state(out["state"])
    if "proposed_by" in out:
        graph_schema.check_names_proposer(out["proposed_by"])
    if "proposer" in out:
        out["proposer"] = graph_schema.encode_names_proposer(out["proposer"])
    if "reason" in out:
        out["reason"] = graph_schema.encode_names_reason(out["reason"])
    return out


def _links_of(column_id: str, term_id: str) -> tuple[list[list[Any]], bool] | None:
    """``[term id, state]`` of every link of the column and whether the Term
    exists, or ``None`` when the column does not."""
    rows = cypher.read(
        "MATCH (c:Column {id: $column_id})\n"
        "OPTIONAL MATCH (t:Term {id: $term_id})\n"
        f"RETURN [(c)-[r:{graph_schema.NAMES}]->(o:Term) | [o.id, r.state]] AS links,\n"
        "  t IS NOT NULL AS term",
        column_id=column_id,
        term_id=term_id,
    )
    return (rows[0]["links"], rows[0]["term"]) if rows else None


def _missing(column_id: str, term_id: str) -> relate.IntegrityError:
    return relate.IntegrityError(
        f"no column {column_id!r} or no Term {term_id!r} to link"
    )


def _write(column_id: str, term_id: str, linked: bool, values: dict[str, Any]) -> None:
    """Change the link, which exists when *linked*, or create it with
    *values*. A change restamps the link only when it changed a value."""
    if linked:
        cypher.write(
            _LINK + cypher.changing("r", "SET r += $values"),
            column_id=column_id,
            term_id=term_id,
            values=values,
        )
        return
    cypher.write(
        "MATCH (c:Column {id: $column_id})\n"
        "MATCH (t:Term {id: $term_id})\n"
        f"CREATE (c)-[r:{graph_schema.NAMES}]->(t) SET r = $props SET r += $prov",
        column_id=column_id,
        term_id=term_id,
        props={name: value for name, value in values.items() if value is not None},
    )


def get_link(column_id: str, term_id: str) -> dict[str, Any] | None:
    """The link of ``column_id`` to ``term_id`` with its catalog names, or ``None``."""
    rows = cypher.read(
        f"{_LINK}{_PARENTS}RETURN {_FIELDS}", column_id=column_id, term_id=term_id
    )
    return rows[0] if rows else None


def propose(
    column_id: str,
    term_id: str,
    *,
    proposed_by: str = NAMES_BY_MODEL,
    proposer: str | None = None,
    reason: str | None = None,
) -> bool:
    """Propose that ``column_id`` names entities of ``term_id``; returns
    whether the proposal was stored.

    A link that is still proposed takes the new proposer, reason and time.
    Nothing is stored when a person has certified or rejected this link, or
    has certified the column for another Term. Raises
    ``relate.IntegrityError``, writing nothing, when the column or the Term
    does not exist, where the link table's foreign keys refused the row, and
    ``ValueError`` for a ``proposed_by`` other than ``model`` or ``person``.
    """
    values = _values(
        {
            "proposed_by": proposed_by,
            "proposer": proposer,
            "reason": reason,
            "proposed_at": utcnow(),
        }
    )
    stamped = Source.MODEL if proposed_by == NAMES_BY_MODEL else Source.PERSON
    with graph_transaction(), provenance.source(stamped, proposer):
        found = _links_of(column_id, term_id)
        if found is None:
            raise _missing(column_id, term_id)
        links, term_exists = found
        if any(
            state != NAMES_PROPOSED and (other == term_id or state == NAMES_CERTIFIED)
            for other, state in links
        ):
            return False
        if not term_exists:
            raise _missing(column_id, term_id)
        linked = any(other == term_id for other, _ in links)
        _write(
            column_id,
            term_id,
            linked,
            values if linked else {"state": NAMES_PROPOSED, **values},
        )
    return True


def _decide(column_id: str, term_id: str, state: str, by: str | None) -> dict[str, Any]:
    now = utcnow()
    with graph_transaction(), provenance.source(Source.PERSON, by):
        found = _links_of(column_id, term_id)
        if found is None:
            raise _missing(column_id, term_id)
        links, term_exists = found
        elsewhere = sorted(
            other
            for other, linked_state in links
            if other != term_id and linked_state == NAMES_CERTIFIED
        )
        if state == NAMES_CERTIFIED and elsewhere:
            raise CertifiedForAnotherTerm(
                f"column {column_id} is certified for Term {elsewhere[0]}"
            )
        if not term_exists:
            raise _missing(column_id, term_id)
        decided = {"state": state, "decided_by": by, "decided_at": now}
        if any(other == term_id for other, _ in links):
            _write(column_id, term_id, True, _values(decided))
        else:
            _write(
                column_id,
                term_id,
                False,
                _values(
                    {
                        **decided,
                        "proposed_by": NAMES_BY_PERSON,
                        "proposer": by,
                        "proposed_at": now,
                    }
                ),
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
    :func:`propose` refuses to propose it, and ``relate.IntegrityError``,
    writing nothing, when the column or the Term does not exist."""
    return _decide(column_id, term_id, NAMES_CERTIFIED, by)


def reject(column_id: str, term_id: str, *, by: str | None) -> dict[str, Any]:
    """Reject the link of ``column_id`` to ``term_id``, as person ``by``;
    returns it. A rejected link is kept, so it is never proposed again.
    Raises ``relate.IntegrityError``, writing nothing, when the column or the
    Term does not exist."""
    return _decide(column_id, term_id, NAMES_REJECTED, by)


def withdraw_proposals(table_id: str, keep: Collection[tuple[str, str]] = ()) -> int:
    """Delete the links of ``table_id``'s columns that the model proposed
    and nobody decided, except the ``(column_id, term_id)`` pairs in
    ``keep``; returns how many were deleted."""
    kept = {tuple(pair) for pair in keep}
    with graph_transaction():
        found = cypher.read(
            "MATCH (x:Table {id: $table_id})\n"
            "MATCH (x)-[:CONTAINS]->(c:Column)\n"
            f"MATCH (c)-[r:{graph_schema.NAMES}]->(t:Term)\n"
            "WHERE r.state = $proposed AND r.proposed_by = $model\n"
            "RETURN c.id AS column_id, t.id AS term_id",
            table_id=table_id,
            proposed=NAMES_PROPOSED,
            model=NAMES_BY_MODEL,
        )
        doomed = [
            row for row in found if (row["column_id"], row["term_id"]) not in kept
        ]
        if doomed:
            cypher.write(
                "UNWIND $rows AS row\n"
                "MATCH (c:Column) WHERE c.id = row.column_id\n"
                f"MATCH (c)-[r:{graph_schema.NAMES}]->(t:Term)\n"
                "WHERE t.id = row.term_id\n"
                "DELETE r",
                rows=doomed,
            )
    return len(doomed)


def list_by_term(
    term_id: str, *, states: Iterable[str] | None = None
) -> list[dict[str, Any]]:
    """The links to ``term_id``, in any state or only in ``states``, ordered
    by database, schema, table and column."""
    where, parameters = "", {}
    if states is not None:
        where = "WHERE r.state IN $states\n"
        parameters["states"] = list(states)
    return cypher.read(
        "MATCH (t:Term {id: $term_id})\n"
        f"MATCH (c:Column)-[r:{graph_schema.NAMES}]->(t)\n"
        f"{where}{_PARENTS}RETURN {_FIELDS}\n{_CATALOG_ORDER}",
        term_id=term_id,
        **parameters,
    )


def list_for_table(table_id: str) -> list[dict[str, Any]]:
    """The links of ``table_id``'s columns, in any state, ordered by column,
    then Term."""
    return cypher.read(
        "MATCH (x:Table {id: $table_id})\n"
        "MATCH (x)-[:CONTAINS]->(c:Column)\n"
        f"MATCH (c)-[r:{graph_schema.NAMES}]->(t:Term)\n"
        "MATCH (s:Schema)-[:CONTAINS]->(x)\n"
        "MATCH (d:Database)-[:CONTAINS]->(s)\n"
        f"RETURN {_FIELDS}\n{_CATALOG_ORDER}",
        table_id=table_id,
    )


def list_certified() -> list[dict[str, Any]]:
    """Every certified link, ordered by Term name, then database, schema,
    table and column: what entity resolution resolves."""
    return cypher.read(
        f"MATCH (c:Column)-[r:{graph_schema.NAMES}]->(t:Term)\n"
        "WHERE r.state = $certified\n"
        f"{_PARENTS}RETURN {_FIELDS}\n"
        "ORDER BY term_name, database_name, schema_name, table_name, column_name,"
        " term_id, column_id",
        certified=NAMES_CERTIFIED,
    )


def tables_with_terms(database_name: str) -> list[dict[str, Any]]:
    """The tables of ``database_name`` that represent a Term, each with its
    own description and its Terms (``id``, ``name``, ``description``),
    ordered by schema and table name, the Terms by name.

    ``table_id`` is the catalog's id, kept through re-ingests: the proposer
    keys what it last asked about a table by it.
    """
    rows = cypher.read(
        "MATCH (d:Database {name: $database_name})\n"
        "MATCH (d)-[:CONTAINS]->(s:Schema)\n"
        "MATCH (s)-[:CONTAINS]->(x:Table)\n"
        "MATCH (x)-[:REPRESENTS]->(t:Term)\n"
        "RETURN x.id AS table_id, x.name AS table_name,\n"
        "  x.description AS table_description, s.name AS schema_name,\n"
        "  t.id AS term_id, t.name AS term_name, t.description AS term_description\n"
        "ORDER BY schema_name, table_name, term_name, term_id",
        database_name=database_name,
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
