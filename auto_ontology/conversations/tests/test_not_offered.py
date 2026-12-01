# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The fork does not offer the transcript tier (plan D30): every entry point
refuses, before it writes, reads or asks a model anything, with the message
the chat's refused ``conversation`` source gives."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any
from unittest import mock

import pytest

from auto_ontology import conversations
from auto_ontology.conversations import ConversationsNotOffered
from auto_ontology.conversations import ingest, store
from auto_ontology.conversations.model import Conversation, Turn
from auto_ontology.conversations.semantic import pipeline
from auto_ontology.conversations.semantic import store as semantic_store

_TRANSCRIPT = Conversation(
    conversation_id="42",
    turns=(Turn(question="q", answer="a", index=0, session_index=0),),
)

ENTRY_POINTS: dict[str, Callable[[], Any]] = {
    "ingest_conversation": lambda: ingest.ingest_conversation(
        _TRANSCRIPT, database_name="memory"
    ),
    "run_conversation_ingest": lambda: ingest.run_conversation_ingest(
        _TRANSCRIPT, database_name="memory"
    ),
    "populate_conversation_graph": lambda: pipeline.populate_conversation_graph(
        database_name="memory", conversation_id="42"
    ),
    "relate_conversation": lambda: pipeline.relate_conversation(
        database_name="memory", conversation_id="42"
    ),
    "fetch_turns": lambda: store.fetch_turns("memory"),
    "turn_count": lambda: store.turn_count("memory"),
    "fetch_nodes": lambda: semantic_store.fetch_nodes("memory"),
    "session_index_by_turn": lambda: semantic_store.session_index_by_turn("memory"),
    "replace_graph": lambda: semantic_store.replace_graph(
        database_name="memory", conversation_id="42", nodes=[], edges=[]
    ),
}


@pytest.mark.parametrize("entry_point", sorted(ENTRY_POINTS))
def test_an_entry_point_refuses_before_it_touches_a_store(entry_point: str) -> None:
    def touched(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("a store or a model was reached")

    with (
        mock.patch.object(store, "store", touched),
        mock.patch.object(semantic_store, "store", touched),
        mock.patch.object(ingest, "write_transaction", touched),
        mock.patch.object(ingest, "upsert_row", touched),
        mock.patch.object(pipeline, "extract_graph", touched),
        pytest.raises(ConversationsNotOffered) as refused,
    ):
        ENTRY_POINTS[entry_point]()
    assert str(refused.value) == conversations.NOT_OFFERED


def test_the_chat_refuses_the_conversation_source_with_the_same_message() -> None:
    from auto_ontology.retrieval.text_to_sql import main

    with pytest.raises(ValueError) as refused:
        main._build_state(
            {"question": "What did we agree?", "connectors": [], "conversation": True}
        )
    assert conversations.NOT_OFFERED in str(refused.value)
