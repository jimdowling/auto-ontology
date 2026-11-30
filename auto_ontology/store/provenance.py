# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Where each fact in the graph came from, and when (plan D29).

Every node and every relationship the store writes carries five properties:

  src      what established the fact, one of :class:`Source`
  src_ref  where in that source: a feature group and version, a query, a
           model, a file, a rule id, a user; absent when there is no pointer
  at       when the fact was established, a UTC ``datetime``
  by       who wrote it: the job run, the request's operation, or the user
  gen      the operation that first wrote it. A write learns its checkpoint
           only when it publishes; ``ontology_checkpoint.operation_id`` maps
           the operation to it.

A new node or relationship gets all five. A write that changes one keeps its
``gen`` and takes the write's ``src``, ``src_ref``, ``at`` and ``by``; a write
that leaves it as it was changes none of them.

The binding of the calling code (:mod:`auto_ontology.store.context`) gives
``by``, ``gen`` and a default ``src``: a person for a writing request, the
job's kind for a job (:data:`JOB_SOURCES`). :func:`source` overrides ``src``
and ``src_ref`` for a block, around a model call, an import or a rule.
:func:`auto_ontology.store.cypher.stamp` is the five for a write made now.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from enum import StrEnum
from types import MappingProxyType
from typing import Any


class Source(StrEnum):
    """What can establish a fact."""

    SOURCE_CATALOG = "source_catalog"
    SOURCE_COMMENT = "source_comment"
    PLATFORM_INTELLIGENCE = "platform_intelligence"
    MODEL = "model"
    PERSON = "person"
    IMPORT = "import"
    QUERY_HISTORY = "query_history"
    RULE = "rule"
    ENTITY_RESOLUTION = "entity_resolution"


#: The five property names, reserved on every node and relationship.
PROPERTIES = ("src", "src_ref", "at", "by", "gen")

#: The default source of a job's writes, by the job's kind.
JOB_SOURCES: Mapping[str, Source] = MappingProxyType(
    {
        "ingest": Source.SOURCE_CATALOG,
        "compile": Source.MODEL,
        "embed": Source.MODEL,
        "import_model": Source.IMPORT,
        # A reset runs because a person asked for it.
        "reset": Source.PERSON,
        "resolve": Source.ENTITY_RESOLUTION,
    }
)


@dataclass(frozen=True)
class Origin:
    """What a binding gives every stamp: the default source, who writes, and
    the operation."""

    src: Source
    by: str
    gen: str


Override = tuple[Source, str | None]

_override: ContextVar[Override | None] = ContextVar(
    "auto_ontology_provenance_source", default=None
)


def job_source(kind: str) -> Source:
    """The default source of a job of *kind*. Raises ``ValueError`` for a kind
    :data:`JOB_SOURCES` does not name."""
    try:
        return JOB_SOURCES[kind]
    except KeyError:
        raise ValueError(
            f"no job kind {kind!r}: one of {', '.join(sorted(JOB_SOURCES))}"
        ) from None


@contextmanager
def source(src: Source | str, src_ref: str | None = None) -> Iterator[None]:
    """Stamp what the block writes as established by *src*, at *src_ref*.

    The innermost block wins, and work handed to a thread with
    :func:`auto_ontology.store.context.carry` keeps the block it was carried
    from. Raises ``ValueError`` for a *src* that is not a :class:`Source`.
    """
    token = _override.set((Source(src), src_ref))
    try:
        yield
    finally:
        _override.reset(token)


def current() -> Override | None:
    """The innermost :func:`source` block's ``(src, src_ref)``, or ``None``."""
    return _override.get()


@contextmanager
def restored(override: Override | None) -> Iterator[None]:
    """Put back an override :func:`current` returned, for the block."""
    token = _override.set(override)
    try:
        yield
    finally:
        _override.reset(token)


def values(origin: Origin, at: datetime | None = None) -> dict[str, Any]:
    """The five properties of a write by *origin* at *at* (default now),
    under the innermost :func:`source` block."""
    src, src_ref = current() or (origin.src, None)
    return {
        "src": str(src),
        "src_ref": src_ref,
        "at": at or datetime.now(UTC),
        "by": origin.by,
        "gen": origin.gen,
    }


def problems(properties: Mapping[str, Any]) -> list[str]:
    """What is wrong with the provenance in *properties*, one line each:
    a property missing or of the wrong type. Empty when all five are right.

    An absent ``src_ref`` is right: the store drops a property set to null.
    """
    found: list[str] = []
    src = properties.get("src")
    if src not in {member.value for member in Source}:
        found.append(f"src is {src!r}")
    src_ref = properties.get("src_ref")
    if src_ref is not None and not isinstance(src_ref, str):
        found.append(f"src_ref is {src_ref!r}")
    at = properties.get("at")
    if not isinstance(at, datetime) or at.utcoffset() != timedelta(0):
        found.append(f"at is {at!r}, not a UTC datetime")
    for name in ("by", "gen"):
        value = properties.get(name)
        if not isinstance(value, str) or not value:
            found.append(f"{name} is {value!r}")
    return found
