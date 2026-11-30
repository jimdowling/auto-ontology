# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Conversational memory: ingest a chat transcript the way a database is.

The tabular path ingests a schema -- tables and columns -- and embeds one row
per catalog node into ``vdb.data_objects_layer``. This package ingests a
transcript and embeds one row per question/answer pair into ``vdb.conversation``,
under the same ``database_name`` scope. Same machinery, same embed model, same
row shape; a separate collection, so a catalog search and a transcript search
cannot return each other's hits.

    from auto_ontology.conversations import (
        Conversation,
        run_conversation_ingest,
        turns_from_sessions,
    )

    conversation = Conversation(
        conversation_id="42",
        turns=tuple(turns_from_sessions(sessions)),
    )
    run_conversation_ingest(conversation, database_name="beam_100K_42")

Imports are lazy. ``ingest`` pulls in pandas, the DAL and the embed client,
and the parsing half of this package is useful without any of them -- a
caller turning an export into :class:`Turn` objects should not pay for a
database connection it never opens.

**This fork does not offer the transcript tier** (plan D30). Its tables stay
in RonDB, untouched, and scoped a transcript by joining the catalog's
``catalog_database`` by name; the catalog moved to the ontology's graph store
and the tier did not. Every entry point that writes or reads a transcript
(ingest, the semantic graph's build and relate passes, and the store reads
retrieval uses) calls :func:`refuse` first, with the message the chat's
refused ``conversation`` source gives. The parsing half stays usable.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, NoReturn

from auto_ontology.conversations.model import (
    ASSISTANT_ROLES,
    USER_ROLES,
    Conversation,
    Turn,
    turns_from_messages,
    turns_from_sessions,
)

if TYPE_CHECKING:  # pragma: no cover - typing only
    from auto_ontology.conversations.embedding_rows import (
        ConversationEmbeddingRowsOp,
        build_turn_text,
    )
    from auto_ontology.conversations.ingest import (
        ingest_conversation,
        run_conversation_ingest,
    )

#: Why the transcript tier refuses, as the chat's ``conversation`` source and
#: every entry point of the tier say it.
NOT_OFFERED = (
    "This deployment does not offer conversation search: the conversation "
    "transcripts were not moved to the ontology's graph store."
)


class ConversationsNotOffered(RuntimeError):
    """Raised by every entry point of the transcript tier in this fork."""


def refuse() -> NoReturn:
    """Raise :class:`ConversationsNotOffered` with :data:`NOT_OFFERED`."""
    raise ConversationsNotOffered(NOT_OFFERED)


__all__ = [
    "ASSISTANT_ROLES",
    "Conversation",
    "ConversationEmbeddingRowsOp",
    "ConversationsNotOffered",
    "NOT_OFFERED",
    "Turn",
    "USER_ROLES",
    "build_turn_text",
    "ingest_conversation",
    "refuse",
    "run_conversation_ingest",
    "turns_from_messages",
    "turns_from_sessions",
]

_LAZY = {
    "ConversationEmbeddingRowsOp": "auto_ontology.conversations.embedding_rows",
    "build_turn_text": "auto_ontology.conversations.embedding_rows",
    "ingest_conversation": "auto_ontology.conversations.ingest",
    "run_conversation_ingest": "auto_ontology.conversations.ingest",
}


def __getattr__(name: str) -> Any:
    module_name = _LAZY.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from importlib import import_module

    return getattr(import_module(module_name), name)
