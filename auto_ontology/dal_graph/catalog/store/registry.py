# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What the write path's labels and relationship names mean in the store.

``write.py`` and the parsers hand over a *label* string and a bag of
properties. This module says, per label, which of those properties the store
keeps and how a node is identified, and per relationship whether it is the
containment of a child in its parent or a relationship of its own.

A property the label does not have is dropped, not refused: callers set
properties opportunistically. Identity differs per label: ``Table`` and
``Column`` arrive with a generated ``id``, ``Schema`` with
``(database_name, name)``, ``Database`` with ``name``, and a ``Sql`` is one
node per statement text.

Only labels whose group is ported have an entry. ``Conversation`` is added
with its group's node model.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

from auto_ontology.catalog.constants import Edges, Labels
from auto_ontology.semantic.constants import LABEL_SQL_ATTRIBUTE
from auto_ontology.store import graph_schema
from auto_ontology.store.graph_schema import NodeModel, md5_hex

__all__ = [
    "ENTITIES",
    "LINKS",
    "EntitySpec",
    "LinkSpec",
    "UnknownLabel",
    "UnknownLink",
    "entity_spec",
    "link_spec",
    "md5_hex",
    "projected",
]


@dataclass(frozen=True)
class EntitySpec:
    """Which node model an incoming label maps to, and how a node is identified."""

    #: The label callers send.
    label: str
    model: NodeModel
    #: Supplied property names the node keeps. Anything else is dropped.
    columns: frozenset[str]
    #: Property holding the parent's id, for the catalog hierarchy.
    parent_column: str | None = None
    #: Label of the parent this node hangs off.
    parent_label: str | None = None
    #: Natural key used when the caller matches on something other than ``id``.
    #: ``("name",)`` means "unique by name"; ``("parent", "name")`` means
    #: "unique by name within its parent".
    natural_key: tuple[str, ...] = field(default_factory=tuple)
    #: Natural-key parts that are unique through a stored md5 of the value,
    #: mapped to the derived property holding the hash.
    hashed_keys: Mapping[str, str] = field(default_factory=dict)


def _spec(label: str, **identity: object) -> EntitySpec:
    model = graph_schema.node(label)
    parent_label, parent_column = model.parent or (None, None)
    return EntitySpec(
        label=label,
        model=model,
        columns=frozenset(model.names),
        parent_column=parent_column,
        parent_label=parent_label,
        **identity,
    )


ENTITIES: dict[str, EntitySpec] = {
    Labels.DB: _spec(Labels.DB, natural_key=("name",)),
    Labels.SCHEMA: _spec(Labels.SCHEMA, natural_key=("parent", "name")),
    Labels.TABLE: _spec(Labels.TABLE, natural_key=("parent", "name")),
    Labels.COLUMN: _spec(Labels.COLUMN, natural_key=("parent", "name")),
    Labels.SQL: _spec(
        Labels.SQL,
        natural_key=("sql_full_query",),
        hashed_keys={"sql_full_query": "sql_hash"},
    ),
    Labels.CUSTOM_ANALYSIS: _spec(Labels.CUSTOM_ANALYSIS, natural_key=("name",)),
    # Creating a SqlAttribute stores its statement with `add_query`, as an
    # ingest does, so the attribute reaches the same tables and columns.
    LABEL_SQL_ATTRIBUTE: _spec(LABEL_SQL_ATTRIBUTE, natural_key=("name",)),
}


@dataclass(frozen=True)
class LinkSpec:
    """How one relationship is stored.

    ``is_parent_link`` means it is the containment of the target in the
    source, which the child's node key carries too: writing it is part of
    writing the child, not a relationship written by itself.
    """

    #: The relationship name callers send, and the relationship's type.
    edge_label: str
    from_label: str
    to_label: str
    is_parent_link: bool = False
    #: Supplied properties the relationship keeps.
    property_columns: frozenset[str] = field(default_factory=frozenset)


def _links(*specs: LinkSpec) -> dict[tuple[str, str, str], LinkSpec]:
    return {(spec.edge_label, spec.from_label, spec.to_label): spec for spec in specs}


LINKS: dict[tuple[str, str, str], LinkSpec] = _links(
    LinkSpec(Edges.CONTAINS, Labels.DB, Labels.SCHEMA, is_parent_link=True),
    LinkSpec(Edges.CONTAINS, Labels.SCHEMA, Labels.TABLE, is_parent_link=True),
    LinkSpec(Edges.CONTAINS, Labels.TABLE, Labels.COLUMN, is_parent_link=True),
    LinkSpec(Edges.FOREIGN_KEY, Labels.COLUMN, Labels.COLUMN),
    LinkSpec(
        Edges.JOIN,
        Labels.TABLE,
        Labels.TABLE,
        property_columns=frozenset({"join_columns"}),
    ),
    # Column-level JOIN and UNION, written by query ingestion. `refs`
    # accumulates instead of being overwritten: see `queries._write_link`.
    LinkSpec(
        Edges.JOIN, Labels.COLUMN, Labels.COLUMN, property_columns=frozenset({"refs"})
    ),
    LinkSpec(
        Edges.UNION, Labels.COLUMN, Labels.COLUMN, property_columns=frozenset({"refs"})
    ),
    LinkSpec(Edges.SQL, Labels.SQL, Labels.TABLE),
    LinkSpec(Edges.SQL, Labels.SQL, Labels.COLUMN),
    LinkSpec(Edges.HAS_SQL, Labels.CUSTOM_ANALYSIS, Labels.SQL),
    LinkSpec(Edges.HAS_SQL, LABEL_SQL_ATTRIBUTE, Labels.SQL),
)


class UnknownLabel(KeyError):
    """An incoming label with no node model to map to.

    Raised, not ignored: a silently dropped write is a missing catalog entry
    that only surfaces as an empty page much later.
    """


class UnknownLink(KeyError):
    """A relationship shape the store has nowhere to put."""


def entity_spec(label: str | list[str]) -> EntitySpec:
    """Resolve a label to its spec.

    Accepts a list as well as a string, and uses its first element: callers
    such as ``merge_schema_nodes`` pass a one-element list through unchanged.
    Raises :class:`UnknownLabel` for an empty list and for a label with no
    entry.
    """
    if isinstance(label, list | tuple):
        if not label:
            raise UnknownLabel("empty label list")
        label = label[0]
    try:
        return ENTITIES[label]
    except KeyError:
        raise UnknownLabel(
            f"no node model for label {label!r}; known: {sorted(ENTITIES)}"
        ) from None


def link_spec(edge_label: str, from_label: str, to_label: str) -> LinkSpec:
    """The spec of ``from_label -[edge_label]-> to_label``. Raises
    :class:`UnknownLink` when there is none."""
    try:
        return LINKS[(edge_label, from_label, to_label)]
    except KeyError:
        raise UnknownLink(
            f"no mapping for {from_label} -[{edge_label}]-> {to_label}; "
            f"known: {sorted(LINKS)}"
        ) from None


def projected(label: str, properties: dict) -> dict:
    """The supplied properties the label keeps; the rest are dropped."""
    spec = entity_spec(label)
    return {k: v for k, v in properties.items() if k in spec.columns}
