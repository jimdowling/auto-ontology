# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What every data-access function on the relate store needs around a statement.

Everything here runs on the graph of the calling context
(:mod:`auto_ontology.store.context`) and opens nothing itself. It carries what
SQL did without being asked and what relate does not forgive:

* a natural-key upsert is a ``MERGE`` on the key (:func:`merge_node`), which
  the key's constraint in :mod:`auto_ontology.store.graph_schema` backs;
* a delete names what goes with the node (:func:`delete_nodes`), where a
  cascading foreign key did;
* a write of many rows is ``UNWIND $rows`` in batches (:func:`write_rows`),
  and so is a read by many ids (:func:`read_rows`);
* a paged read ends its order in a unique key (:func:`page`);
* a property value above :data:`MAX_PROPERTY_BYTES` is refused before the
  write (:func:`write`): relate accepts one of 128 MB and the store then no
  longer opens;
* every node and relationship a write creates gets the five provenance
  properties, and one it changes takes the write's (:func:`stamp`,
  :func:`changing`, :mod:`auto_ontology.store.provenance`).

A statement that writes stamps through ``$prov``, which :func:`write` and
:func:`write_rows` fill with :func:`stamp`: ``SET n += $prov`` on a node it
creates, ``ON CREATE SET r += $prov`` on a relationship it merges, and
:func:`changing` around what it changes::

    write("CREATE (n:Term) SET n = $props SET n += $prov", props=props)
    write(
        "MATCH (n:Term {id: $id}) " + changing("n", "SET n += $values"),
        id=term_id,
        values=values,
    )

Label, relationship type and property names in a statement come from the
schema module or from the calling code, never from a caller's data: Cypher has
no parameters for them.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping, Sequence
from typing import Any

from auto_ontology.store import graph_schema, provenance
from auto_ontology.store.context import graph, origin
from auto_ontology.store.graph_schema import NodeModel

Row = dict[str, Any]

#: Rows per ``UNWIND`` statement. Read at call time, so a test can shrink it.
BATCH = 1000

#: 16 MiB. relate takes a string of 100 MB; at 128 MB the write succeeds, the
#: checkpoint fails and the store is lost. The bound leaves a wide margin and
#: is far above anything the ontology stores.
MAX_PROPERTY_BYTES = 16 * 1024 * 1024


#: What a changed node or relationship takes from ``$prov``: all but ``gen``.
_RESTAMP = "{src: $prov.src, src_ref: $prov.src_ref, at: $prov.at, by: $prov.by}"


class PropertyTooLargeError(ValueError):
    """A value bound for the store is larger than :data:`MAX_PROPERTY_BYTES`."""


class MissingNodeError(LookupError):
    """A write named a node, by id, that the store does not hold."""


def _size(value: Any) -> int:
    if isinstance(value, str):
        # Four bytes is the most a character encodes to: only a string that
        # could be over the bound is encoded to be measured.
        if len(value) * 4 <= MAX_PROPERTY_BYTES:
            return len(value)
        return len(value.encode("utf-8"))
    if isinstance(value, bytes | bytearray):
        return len(value)
    return 8


def _guard(value: Any, path: str) -> None:
    if isinstance(value, Mapping):
        for key, item in value.items():
            _guard(item, f"{path}.{key}")
        return
    if isinstance(value, list | tuple):
        scalars = 0
        for position, item in enumerate(value):
            if isinstance(item, Mapping | list | tuple):
                _guard(item, f"{path}[{position}]")
            else:
                scalars += _size(item)
        size = scalars
    else:
        size = _size(value)
    if size > MAX_PROPERTY_BYTES:
        raise PropertyTooLargeError(
            f"{path} is {size} bytes; the store takes at most "
            f"{MAX_PROPERTY_BYTES} in one property"
        )


def stamp() -> Row:
    """The five provenance properties of a write made now in the calling
    context: its binding's, under the innermost
    :func:`~auto_ontology.store.provenance.source` block.

    Raises :class:`~auto_ontology.store.context.GraphReadOnlyError` in a
    reading request and
    :class:`~auto_ontology.store.context.GraphNotBoundError` without a binding.
    """
    return provenance.values(origin())


def _restamp(variable: str, was: str) -> str:
    return (
        f"SET {variable} += CASE WHEN properties({variable}) <> {was} "
        f"THEN {_RESTAMP} ELSE {{}} END"
    )


def changing(variable: str, clause: str) -> str:
    """Cypher that runs *clause*, the ``SET`` or ``REMOVE`` of a statement on
    the node or relationship *variable*, and restamps it from ``$prov`` when
    *clause* changed any of its properties: ``src``, ``src_ref``, ``at`` and
    ``by`` are the write's, ``gen`` stays. When nothing changed it keeps all
    five.

    Goes where the ``SET`` would: after the ``MATCH`` that binds *variable*,
    before a ``RETURN``.
    """
    was = f"_was_{variable}"
    return (
        f"WITH *, properties({variable}) AS {was}\n{clause}\n{_restamp(variable, was)}"
    )


def _stamped(statement: str, parameters: dict[str, Any]) -> dict[str, Any]:
    if "$prov" in statement and "prov" not in parameters:
        return {**parameters, "prov": stamp()}
    return parameters


def read(statement: str, **parameters: Any) -> list[Row]:
    """Run one statement that reads and return its rows."""
    return graph().read(statement, parameters)


def write(statement: str, **parameters: Any) -> list[Row]:
    """Run one statement that writes and return its rows.

    A statement that names ``$prov`` is given :func:`stamp` as it, unless the
    caller passes ``prov``. Raises :class:`PropertyTooLargeError`, before
    anything is written, when a parameter holds a string, or a list of
    scalars, above :data:`MAX_PROPERTY_BYTES`.
    """
    _guard(parameters, "$")
    return graph().write(statement, _stamped(statement, parameters))


def batches(items: Iterable[Any], size: int | None = None) -> Iterator[list[Any]]:
    """*items* in lists of at most *size* (default :data:`BATCH`)."""
    limit = size or BATCH
    batch: list[Any] = []
    for item in items:
        batch.append(item)
        if len(batch) == limit:
            yield batch
            batch = []
    if batch:
        yield batch


def read_rows(statement: str, rows: Iterable[Any], **parameters: Any) -> list[Row]:
    """Run a reading ``UNWIND $rows AS row ...`` statement over *rows* in
    batches and return all its rows, in batch order.

    An order the statement imposes holds within a batch only.
    """
    found: list[Row] = []
    for batch in batches(rows):
        found.extend(read(statement, rows=batch, **parameters))
    return found


def write_rows(statement: str, rows: Iterable[Any], **parameters: Any) -> list[Row]:
    """Run a writing ``UNWIND $rows AS row ...`` statement over *rows* in
    batches and return all its rows.

    Each batch is a statement of its own: inside ``graph_transaction()`` they
    are one unit, outside it a failure leaves the earlier batches written.
    Every batch gets the same ``$prov``. Raises as :func:`write` does.
    """
    parameters = _stamped(statement, parameters)
    found: list[Row] = []
    for batch in batches(rows):
        found.extend(write(statement, rows=batch, **parameters))
    return found


def merge_node(
    model: NodeModel,
    values: Mapping[str, Any],
    on_match: Mapping[str, Any] | None = None,
) -> str:
    """Create the node *values* describe, or update the one that already has
    its natural key, and return the node's id.

    A new node gets *values*, the model's defaults, the write's provenance
    and, when the model has a parent, the ``CONTAINS`` relationship from it,
    stamped too. An existing node keeps its id and its key and takes
    *on_match*, and the write's provenance but its ``gen`` when that changed
    it. One statement, so the check and the write cannot come apart.

    Raises :class:`MissingNodeError` when the parent named in *values* does
    not exist, and relate's error when a key property is missing.
    """
    create = model.created(values)
    key = {name: create.get(name) for name in model.key}
    update = {
        name: value
        for name, value in model.stored(on_match or {}).items()
        if name not in key and name != "id"
    }
    pattern = ", ".join(f"{name}: $key.{name}" for name in model.key)
    # What the node held before, for the restamp: a MERGE cannot say whether
    # it matched, and ON MATCH SET has already written when a WITH could look.
    lines = [
        f"OPTIONAL MATCH (was:{model.label} {{{pattern}}})",
        "WITH properties(was) AS _was_n",
    ]
    if model.parent is not None:
        parent_label, parent_property = model.parent
        lines.append(f"MATCH (p:{parent_label} {{id: $key.{parent_property}}})")
    lines += [
        f"MERGE (n:{model.label} {{{pattern}}})",
        # One ON CREATE and one ON MATCH: relate 1.4.0 keeps only the last
        # clause of each kind.
        "ON CREATE SET n += $create, n += $prov",
        "ON MATCH SET n += $update",
        _restamp("n", "_was_n"),
    ]
    if model.parent is not None:
        lines.append(
            f"MERGE (p)-[c:{graph_schema.CONTAINS}]->(n) ON CREATE SET c += $prov"
        )
    lines.append("RETURN n.id AS id")
    rows = write("\n".join(lines), key=key, create=create, update=update)
    if not rows:
        parent_label, parent_property = model.parent or ("", "")
        raise MissingNodeError(
            f"no {parent_label} {key.get(parent_property)!r} to hold "
            f"{model.label} {values.get('name')!r}"
        )
    return rows[0]["id"]


def move_node(model: NodeModel, node_id: str, parent_id: str) -> bool:
    """Put the node under *parent_id*: the ``CONTAINS`` relationship and the
    parent id the node keeps, together. A move to another parent restamps the
    node and stamps the new relationship; a move to the parent it has changes
    nothing.

    Returns ``False``, having written nothing, when the node does not exist.
    Raises :class:`MissingNodeError` when the node exists and the parent does
    not, and ``ValueError`` for a model without a parent.
    """
    if model.parent is None:
        raise ValueError(f"{model.label} has no parent")
    parent_label, parent_property = model.parent
    moved = (
        f"OPTIONAL MATCH (q:{parent_label})-[old:{graph_schema.CONTAINS}]->(n)\n"
        "WHERE q <> p\n"
        "DELETE old\n"
        f"SET n.{parent_property} = $parent"
    )
    rows = write(
        f"MATCH (n:{model.label} {{id: $id}})\n"
        f"MATCH (p:{parent_label} {{id: $parent}})\n"
        f"{changing('n', moved)}\n"
        f"MERGE (p)-[c:{graph_schema.CONTAINS}]->(n) ON CREATE SET c += $prov\n"
        "RETURN n.id AS id",
        id=node_id,
        parent=parent_id,
    )
    if rows:
        return True
    if read(f"MATCH (n:{model.label} {{id: $id}}) RETURN n.id AS id", id=node_id):
        raise MissingNodeError(f"no {parent_label} {parent_id!r}")
    return False


def delete_nodes(label: str, ids: Iterable[str]) -> int:
    """Delete the *label* nodes with *ids*, with the nodes they own and every
    relationship of all of them; returns how many *label* nodes went.

    What a node owns is :data:`auto_ontology.store.graph_schema.OWNED`; a node
    reached any other way survives without the relationship. Owned nodes go
    first, :data:`BATCH` nodes per statement. Inside ``graph_transaction()``
    the whole delete is one unit; outside it each statement commits by itself,
    and a failure leaves a parent whose children are partly gone, which the
    same call deletes when run again.
    """
    deleted = 0
    for batch in batches(dict.fromkeys(ids)):
        for relationship, owned in graph_schema.OWNED.get(label, ()):
            children = read(
                "UNWIND $rows AS id\n"
                f"MATCH (n:{label} {{id: id}})\n"
                f"MATCH (n)-[:{relationship}]->(c:{owned})\n"
                "RETURN c.id AS id",
                rows=batch,
            )
            delete_nodes(owned, [row["id"] for row in children])
        rows = write(
            "UNWIND $rows AS id\n"
            f"MATCH (n:{label} {{id: id}})\n"
            "DETACH DELETE n\n"
            "RETURN count(n) AS deleted",
            rows=batch,
        )
        deleted += int(rows[0]["deleted"]) if rows else 0
    return deleted


def nulls_first(expression: str) -> str:
    """``ORDER BY`` keys that sort *expression* ascending with nulls first, as
    MySQL did; Cypher alone puts them last."""
    return f"{expression} IS NOT NULL, {expression}"


def page(
    order: Sequence[str], unique: str, *, skip: int = 0, limit: int | None = None
) -> tuple[str, Row]:
    """The ``ORDER BY ... SKIP ... LIMIT`` clause of a paged read, and its
    parameters.

    *unique* is an expression with one value per row. It is the last key, so
    rows that tie on *order* keep one place and consecutive pages neither
    repeat nor drop a row. ``limit=None`` reads to the end.
    """
    clause = f"ORDER BY {', '.join([*order, unique])} SKIP $page_skip"
    parameters: Row = {"page_skip": int(skip)}
    if limit is not None:
        clause += " LIMIT $page_limit"
        parameters["page_limit"] = int(limit)
    return clause, parameters
