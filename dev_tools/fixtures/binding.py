# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The graph the golden fixtures write and read.

The data-access layer reaches the graph through
:mod:`auto_ontology.store.context`, which has to be bound (switch design, S5).

:func:`bound` binds a job's candidate, as the root conftest binds a test, and
not a write of a running graph service: the goldens are made of calls that
each committed by themselves on RonDB, where they were recorded, with a few
explicit transaction blocks among them, and a job binding is the same on
relate (each statement commits, ``graph_transaction`` commits or rolls back
its block). A service's write is one transaction for its whole block: the
first deliberate failure would leave it good only for rollback, a reset's
batched deletes are refused inside it, and every block would publish. The
candidate is discarded when the block ends, so nothing is left behind to
empty.

:func:`reading` binds the same candidate to read only, for the write golden's
observer: what it reads is what the scenario wrote, and a read that writes
raises.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from auto_ontology.store.testing import SessionLineage


@contextmanager
def bound(session: SessionLineage, holder: str = "golden") -> Iterator[None]:
    """Bind a candidate of ``session`` as an ingest job for the block, and
    discard it when the block ends.

    ``session`` is the test session's lineage (the root conftest's
    ``_graph_session``), whose history is in the migrated RonDB test store.
    ``holder`` is the ``by`` of what the block writes.
    """
    from auto_ontology.store.testing import bound_candidate

    with bound_candidate(session, holder):
        yield


class _CandidateReads:
    """What a reading binding takes of a view: the bound job's reads. It reads
    no accepted generation, so it has no head."""

    head = None

    def __init__(self, read: Any) -> None:
        self.read = read


@contextmanager
def reading() -> Iterator[None]:
    """Bind the graph bound now to read only for the block.

    A write, a transaction block or an effect in the block raises
    :class:`~auto_ontology.store.context.GraphReadOnlyError`. Raises
    :class:`~auto_ontology.store.context.GraphNotBoundError` when nothing is
    bound.
    """
    from auto_ontology.store import context

    view = _CandidateReads(context.graph().read)
    with context.bound_reading(view):  # type: ignore[arg-type]
        yield
