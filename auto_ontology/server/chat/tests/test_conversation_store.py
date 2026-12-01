# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Conversation persistence and ownership: the rows on the test store, the
messages and the analytics in a directory of the test's own."""

from __future__ import annotations

import os
import uuid
from pathlib import Path
from typing import Any

import pytest

from auto_ontology.infra import chat_files

pytestmark = [
    pytest.mark.skipif(not os.environ.get("MYSQL_USER"), reason="MYSQL_* not set"),
    pytest.mark.usefixtures("chat_directory"),
]


def test_a_turn_creates_the_conversation_and_loads_its_history() -> None:
    from auto_ontology.server.chat import conversation_dal as dal

    conversation_id = uuid.uuid4()
    first = dal.prepare_conversation(
        conversation_id=conversation_id,
        user_id="alice",
        question="How many orders?",
        source="app",
    )
    assert first.history == []
    dal.persist_assistant_result(
        conversation_id=conversation_id,
        user_id="alice",
        analytics_id=first.analytics_id,
        response="12",
        sql_code="SELECT COUNT(*) FROM orders",
    )
    second = dal.prepare_conversation(
        conversation_id=conversation_id,
        user_id="alice",
        question="And last week?",
        source="app",
    )
    assert [turn.response for turn in second.history] == ["12"]


def test_another_user_cannot_use_or_see_the_conversation(
    chat_directory: Path,
) -> None:
    from auto_ontology.server.chat import conversation_dal as dal

    conversation_id = uuid.uuid4()
    dal.prepare_conversation(
        conversation_id=conversation_id, user_id="alice", question="q", source="app"
    )
    before = sorted(path.name for path in chat_directory.rglob("*.json"))
    with pytest.raises(dal.ConversationAccessError):
        dal.prepare_conversation(
            conversation_id=conversation_id, user_id="bob", question="q", source="app"
        )
    with pytest.raises(dal.ConversationAccessError):
        dal.persist_assistant_result(
            conversation_id=conversation_id,
            user_id="bob",
            analytics_id="x",
            response="mine",
            sql_code=None,
        )
    with pytest.raises(dal.ConversationAccessError):
        dal.persist_result_message(
            conversation_id=conversation_id,
            user_id="bob",
            content="mine",
            sql_response=None,
        )
    assert dal.add_message(str(conversation_id), "bob", role="user") is None
    assert dal.get_conversation(str(conversation_id), "bob") is None
    assert dal.rename_conversation(str(conversation_id), "bob", "mine now") is None
    assert not dal.delete_conversation(str(conversation_id), "bob")
    # Refused before anything was written.
    assert sorted(path.name for path in chat_directory.rglob("*.json")) == before
    assert dal.conversation_owner(str(conversation_id)) == "alice"


def test_deleting_a_conversation_deletes_its_messages(chat_directory: Path) -> None:
    from auto_ontology.server.chat import conversation_dal as dal

    created = dal.create_conversation("carol", "Revenue")
    assert dal.add_message(
        created["id"], "carol", role="user", content="Revenue in June?"
    )
    assert (
        dal.get_conversation(created["id"], "carol")["messages"][0]["content"]
        == "Revenue in June?"
    )
    directory = chat_directory / "chats" / created["id"]
    assert len(list(directory.iterdir())) == 1
    assert dal.delete_conversation(created["id"], "carol")
    assert not directory.exists()
    assert dal.conversation_owner(created["id"]) is None
    assert not dal.delete_conversation(created["id"], "carol")


SOURCES = {
    "question": "How many orders?",
    "ontology_generation": "checkpoint-20261129T094500Z-ab12",
    "statements": [
        {
            "sql": "SELECT COUNT(*) FROM orders",
            "role": "answer",
            "database": "shop",
            "connection": "shop_pg",
            "engine": "postgres",
            "started_at": "2026-11-29T10:00:05Z",
            "finished_at": "2026-11-29T10:00:06Z",
            "rows": 1,
            "error": None,
            "tables": [],
        }
    ],
    "semantic_query": None,
    "analyses_used": [],
    "models": {"reasoning_llm": "r", "non_reasoning_llm": None, "embedding": None},
    "entity_resolutions": [],
    "started_at": "2026-11-29T10:00:00Z",
    "finished_at": "2026-11-29T10:00:14Z",
}


def test_an_answer_is_stored_with_its_sources_and_read_back() -> None:
    from auto_ontology.server.chat import conversation_dal as dal

    conversation_id = uuid.uuid4()
    first = dal.prepare_conversation(
        conversation_id=conversation_id,
        user_id="dana",
        question="How many orders?",
        source="app",
    )
    dal.persist_assistant_result(
        conversation_id=conversation_id,
        user_id="dana",
        analytics_id=first.analytics_id,
        response="12",
        sql_code="SELECT COUNT(*) FROM orders",
        sources=SOURCES,
    )
    dal.persist_result_message(
        conversation_id=conversation_id,
        user_id="dana",
        content="",
        sql_response='[{"count": 12}]',
    )

    messages = dal.get_conversation(str(conversation_id), "dana")["messages"]
    assert [(m["role"], m["sources"]) for m in messages] == [
        ("user", None),
        ("assistant", SOURCES),
        ("assistant", None),
    ]


def test_a_turn_is_a_file_before_its_conversation_is_touched(
    chat_directory: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The message is kept when its file is, so a process that dies before
    the row is touched leaves a turn that reads back, under the older time."""
    from auto_ontology.server.chat import conversation_dal as dal

    created = dal.create_conversation("erin", "Revenue")

    def died(_conversation_id: str) -> None:
        raise RuntimeError("the process died here")

    monkeypatch.setattr(dal, "_touch", died)
    with pytest.raises(RuntimeError, match="died here"):
        dal.add_message(created["id"], "erin", role="user", content="In June?")
    monkeypatch.undo()

    read = dal.get_conversation(created["id"], "erin")
    assert [message["content"] for message in read["messages"]] == ["In June?"]
    assert read["updated_at"] == created["updated_at"]


def test_a_message_written_while_its_conversation_is_deleted_is_removed(
    chat_directory: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A delete can land between the ownership check and the write: the
    answer of a run still going when its conversation is deleted. The message
    is not kept, as when both were one transaction."""
    from auto_ontology.server.chat import conversation_dal as dal

    conversation_id = uuid.uuid4()
    turn = dal.prepare_conversation(
        conversation_id=conversation_id, user_id="frank", question="q", source="app"
    )
    files = chat_files.files()
    write = files.append_message

    def deleted_meanwhile(conversation: str, **message: Any) -> dict[str, Any]:
        assert dal.delete_conversation(conversation, "frank")
        return write(conversation, **message)

    monkeypatch.setattr(files, "append_message", deleted_meanwhile)
    with pytest.raises(dal.ConversationAccessError):
        dal.persist_assistant_result(
            conversation_id=conversation_id,
            user_id="frank",
            analytics_id=turn.analytics_id,
            response="12",
            sql_code=None,
        )

    assert not (chat_directory / "chats" / str(conversation_id)).exists()
    assert dal.conversation_owner(str(conversation_id)) is None


def test_a_message_written_during_a_delete_goes_with_the_conversation(
    chat_directory: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The other order: the writer checked the row twice before the delete
    took it, and wrote after the delete emptied the directory."""
    from auto_ontology.server.chat import conversation_dal as dal

    created = dal.create_conversation("lena", "Revenue")
    dal.add_message(created["id"], "lena", role="user", content="In June?")
    files = chat_files.files()
    remove = files.remove_conversation
    removed: list[str] = []

    def removing(conversation: str) -> None:
        remove(conversation)
        if not removed:
            files.append_message(conversation, role="assistant", content="late")
        removed.append(conversation)

    monkeypatch.setattr(files, "remove_conversation", removing)
    assert dal.delete_conversation(created["id"], "lena")

    assert not (chat_directory / "chats" / created["id"]).exists()
    assert dal.conversation_owner(created["id"]) is None


def test_a_first_turn_that_cannot_be_written_leaves_no_conversation(
    chat_directory: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from auto_ontology.server.chat import conversation_dal as dal

    files = chat_files.files()

    def refused(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        raise OSError("the mount refused the write")

    monkeypatch.setattr(files, "append_message", refused)
    conversation_id = uuid.uuid4()
    with pytest.raises(OSError, match="refused the write"):
        dal.prepare_conversation(
            conversation_id=conversation_id, user_id="gina", question="q", source="app"
        )
    assert dal.conversation_owner(str(conversation_id)) is None
    assert dal.list_conversations("gina") == []

    # A conversation that was there before the failed turn stays.
    monkeypatch.undo()
    dal.prepare_conversation(
        conversation_id=conversation_id, user_id="gina", question="q", source="app"
    )
    monkeypatch.setattr(files, "append_message", refused)
    with pytest.raises(OSError, match="refused the write"):
        dal.prepare_conversation(
            conversation_id=conversation_id, user_id="gina", question="q2", source="app"
        )
    assert dal.conversation_owner(str(conversation_id)) == "gina"


def test_a_turn_is_persisted_when_only_its_analytics_fail(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The caller persists again after a failure, which would add the answer
    to the transcript twice."""
    from auto_ontology.server.chat import conversation_dal as dal

    conversation_id = uuid.uuid4()
    turn = dal.prepare_conversation(
        conversation_id=conversation_id, user_id="hana", question="q", source="app"
    )

    def refused(*_args: Any, **_kwargs: Any) -> None:
        raise OSError("the mount refused the write")

    monkeypatch.setattr(chat_files.files(), "record_answer", refused)
    dal.persist_assistant_result(
        conversation_id=conversation_id,
        user_id="hana",
        analytics_id=turn.analytics_id,
        response="12",
        sql_code=None,
    )

    messages = dal.get_conversation(str(conversation_id), "hana")["messages"]
    assert [message["content"] for message in messages] == ["q", "12"]
    assert "Could not complete the analytics" in caplog.text


def test_the_history_of_a_long_conversation_reads_its_newest_messages_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from auto_ontology.server.chat import conversation_dal as dal

    created = dal.create_conversation("ivan", "Long")
    for index in range(12):
        dal.add_message(created["id"], "ivan", role="user", content=f"q{index}")
        dal.add_message(
            created["id"], "ivan", role="assistant", content=f"a{index}", sql_code="S"
        )
        dal.add_message(created["id"], "ivan", role="assistant", sql_response="[]")
    everything = dal.get_conversation(created["id"], "ivan")["messages"]
    assert len(everything) == 36

    files = chat_files.files()
    read: list[str] = []
    listing = files.messages

    def counted(conversation: str, *, newest_first: bool = False) -> Any:
        for message in listing(conversation, newest_first=newest_first):
            read.append(message["content"])
            yield message

    monkeypatch.setattr(files, "messages", counted)
    history = dal._history(created["id"])

    assert history == dal._rows_to_history(everything)
    assert [turn.question for turn in history] == ["q7", "q8", "q9", "q10", "q11"]
    # Five exchanges of three messages each, and not the 21 before them.
    assert len(read) == 15


@pytest.mark.parametrize(
    "rows",
    [
        [],
        [("user", "q0", None)],
        [
            ("assistant", "orphan", None),
            ("user", "q0", None),
            ("assistant", "a0", None),
        ],
        [
            ("user", "cancelled", None),
            ("user", "q0", None),
            ("assistant", "a0", None),
            ("assistant", "a second answer", None),
            ("assistant", "", "[]"),
            ("user", "", None),
            ("assistant", "to an empty question", None),
            ("user", "q1", None),
            ("assistant", "Agent failed: no", None),
            ("user", "q2", None),
            ("assistant", "a2", None),
        ],
        [
            message
            for index in range(9)
            for message in (
                ("user", f"q{index}", None),
                ("assistant", "x" * 3000, None),
            )
        ],
    ],
)
def test_the_history_read_from_the_newest_is_the_history_of_all(
    rows: list[tuple[str, str, str | None]],
) -> None:
    from auto_ontology.server.chat import conversation_dal as dal

    created = dal.create_conversation("judy", "Shapes")
    for role, content, sql_response in rows:
        dal.add_message(
            created["id"], "judy", role=role, content=content, sql_response=sql_response
        )
    everything = dal.get_conversation(created["id"], "judy")["messages"]
    assert len(everything) == len(rows)
    assert dal._history(created["id"]) == dal._rows_to_history(everything)


def test_without_chat_files_a_turn_is_refused_and_nothing_is_created() -> None:
    from auto_ontology.server.chat import conversation_dal as dal

    chat_files.install(None)
    conversation_id = uuid.uuid4()
    with pytest.raises(chat_files.ChatFilesNotInstalledError):
        dal.prepare_conversation(
            conversation_id=conversation_id, user_id="kim", question="q", source="app"
        )
    assert dal.conversation_owner(str(conversation_id)) is None
