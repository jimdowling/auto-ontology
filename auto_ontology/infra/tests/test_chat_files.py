# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The chat files in a directory: where each record goes, that a file is
written once, and what a listing reads. Needs no store and no cluster."""

from __future__ import annotations

import json
import os
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from auto_ontology.infra import chat_files
from auto_ontology.infra.chat_files import DirectoryChatFiles

CONVERSATION = "0b0e7a52-6f0c-4c53-9c0a-3f1d1f6b7a11"
OTHER = "5d1f3c9e-2a44-4f0b-8a7e-9e2b6c1d4f22"
NOON = datetime(2026, 11, 30, 12, 0, 0, tzinfo=UTC)


class Clock:
    """A clock a test sets; left alone it moves a microsecond a reading."""

    def __init__(self, start: datetime = NOON) -> None:
        self.at = start

    def __call__(self) -> datetime:
        now = self.at
        self.at += timedelta(microseconds=1)
        return now


@pytest.fixture
def clock() -> Clock:
    return Clock()


@pytest.fixture
def files(tmp_path: Path, clock: Clock) -> DirectoryChatFiles:
    return DirectoryChatFiles(tmp_path / "system", now=clock)


def _microseconds(moment: datetime) -> int:
    return int(moment.timestamp()) * 1_000_000 + moment.microsecond


def _tree(root: Path) -> list[str]:
    return sorted(
        str(path.relative_to(root)) for path in root.rglob("*") if path.is_file()
    )


# ---------------------------------------------------------------------------
# Messages
# ---------------------------------------------------------------------------


def test_a_message_is_one_file_named_by_its_time_and_its_id(
    files: DirectoryChatFiles,
) -> None:
    sources = {"question": "Revenue?", "statements": [{"rows": 1, "error": None}]}
    message = files.append_message(
        CONVERSATION,
        role="assistant",
        content="It was 12 €.",
        sql_code="SELECT sum(amount) FROM payment",
        sources=sources,
    )

    assert list(message) == [
        "id",
        "conversation_id",
        "role",
        "content",
        "sql_code",
        "sql_response",
        "created_at",
        "sources",
    ]
    assert message["created_at"] == NOON and message["created_at"].tzinfo is UTC
    uuid.UUID(message["id"])
    name = f"{_microseconds(NOON):016d}-{message['id']}.json"
    assert _tree(files.root) == [f"chats/{CONVERSATION}/{name}"]
    stored = json.loads((files.root / "chats" / CONVERSATION / name).read_text("utf-8"))
    assert stored == {
        "id": message["id"],
        "conversation_id": CONVERSATION,
        "role": "assistant",
        "content": "It was 12 €.",
        "sql_code": "SELECT sum(amount) FROM payment",
        "sql_response": None,
        "created_at": "2026-11-30T12:00:00+00:00",
        "sources": sources,
    }
    assert list(files.messages(CONVERSATION)) == [message]


def test_a_message_takes_the_defaults_a_row_had(files: DirectoryChatFiles) -> None:
    message = files.append_message(CONVERSATION, role="user")
    assert (
        message["content"],
        message["sql_code"],
        message["sql_response"],
        message["sources"],
    ) == ("", None, None, None)


def test_messages_are_read_in_the_order_of_their_time_then_their_id(
    files: DirectoryChatFiles, clock: Clock
) -> None:
    written = []
    for offset in (3, 1, 2, 1):
        clock.at = NOON + timedelta(seconds=offset)
        written.append(files.append_message(CONVERSATION, role="user", content="q"))
    files.append_message(OTHER, role="user", content="elsewhere")

    expected = sorted(written, key=lambda m: (m["created_at"], m["id"]))
    assert list(files.messages(CONVERSATION)) == expected
    assert list(files.messages(CONVERSATION, newest_first=True)) == expected[::-1]
    assert [m["content"] for m in files.messages(OTHER)] == ["elsewhere"]
    assert list(files.messages(str(uuid.uuid4()))) == []


def test_a_message_is_read_when_the_listing_reaches_it(
    files: DirectoryChatFiles, monkeypatch: pytest.MonkeyPatch
) -> None:
    for index in range(4):
        files.append_message(CONVERSATION, role="user", content=f"q{index}")
    read: list[str] = []
    real = chat_files._read

    def counted(path: Path, *timestamps: str) -> dict[str, Any]:
        read.append(path.name)
        return real(path, *timestamps)

    monkeypatch.setattr(chat_files, "_read", counted)
    newest = files.messages(CONVERSATION, newest_first=True)
    assert next(newest)["content"] == "q3"
    assert len(read) == 1
    assert next(newest)["content"] == "q2"
    assert len(read) == 2


def test_a_file_is_written_under_a_temporary_name_and_renamed_once(
    files: DirectoryChatFiles, monkeypatch: pytest.MonkeyPatch
) -> None:
    renames: list[tuple[Path, Path, str]] = []
    real = os.rename

    def recorded(source: Path, target: Path) -> None:
        # What the temporary file holds when it is renamed is the record.
        renames.append((Path(source), Path(target), Path(source).read_text("utf-8")))
        real(source, target)

    monkeypatch.setattr(chat_files.os, "rename", recorded)
    message = files.append_message(CONVERSATION, role="user", content="q")
    question = files.record_question(user_id="alice", source="app", question="q")
    files.record_answer(question, user_id="alice", response="a", sql=None)

    assert len(renames) == 3
    for source, target, text in renames:
        assert source.parent == target.parent
        assert source.name.startswith(".tmp-") and not source.exists()
        assert target.read_text("utf-8") == text and json.loads(text)
    assert renames[0][1].name.endswith(f"-{message['id']}.json")
    assert not [name for name in _tree(files.root) if ".tmp-" in name]


def test_a_file_is_never_written_again(files: DirectoryChatFiles, clock: Clock) -> None:
    """A HopsFS mount keeps the size of a path it has read: nothing that
    happens to a conversation or a question later touches a file there is."""
    files.append_message(CONVERSATION, role="user", content="q")
    question = files.record_question(user_id="alice", source="app", question="q")
    files.record_answer(question, user_id="alice", response="first", sql=None)
    before = {
        name: ((files.root / name).stat().st_ino, (files.root / name).read_bytes())
        for name in _tree(files.root)
    }
    assert len(before) == 3

    files.append_message(CONVERSATION, role="assistant", content="a")
    files.record_answer(question, user_id="alice", response="second", sql="SELECT 1")
    files.record_question(user_id="alice", source="app", question="another")
    list(files.messages(CONVERSATION))
    files.questions(NOON, 0, None)

    after = {
        name: ((files.root / name).stat().st_ino, (files.root / name).read_bytes())
        for name in before
    }
    assert after == before
    [row] = [r for r in files.questions(NOON, 0, None)[0] if r["question"] == "q"]
    assert row["response"] == "first"


def test_what_is_not_a_message_file_is_not_a_message(
    files: DirectoryChatFiles,
) -> None:
    message = files.append_message(CONVERSATION, role="user", content="q")
    directory = files.root / "chats" / CONVERSATION
    (directory / ".tmp-0123abcd").write_text('{"half": ')
    (directory / "notes.json").write_text("{}")
    (directory / f"12-{message['id']}.json").write_text("{}")
    (directory / "0001764504000000000-not-a-uuid.json").write_text("{}")

    assert list(files.messages(CONVERSATION)) == [message]


@pytest.mark.parametrize(
    "conversation_id",
    [
        "",
        "..",
        "../outside",
        f"../{CONVERSATION}",
        f"{CONVERSATION}/..",
        f"/tmp/{CONVERSATION}",
        CONVERSATION.upper(),
        CONVERSATION + "\n",
        CONVERSATION.replace("-", ""),
        "no-such-id",
    ],
)
def test_only_a_uuid_names_a_conversation_s_directory(
    files: DirectoryChatFiles, tmp_path: Path, conversation_id: str
) -> None:
    kept = files.append_message(CONVERSATION, role="user", content="kept")
    (tmp_path / "outside").mkdir()
    (tmp_path / "outside" / "file").write_text("kept")

    with pytest.raises(ValueError, match="uuid"):
        files.append_message(conversation_id, role="user", content="q")
    with pytest.raises(ValueError, match="uuid"):
        list(files.messages(conversation_id))
    with pytest.raises(ValueError, match="uuid"):
        files.remove_conversation(conversation_id)

    assert list(files.messages(CONVERSATION)) == [kept]
    assert (tmp_path / "outside" / "file").read_text() == "kept"
    assert sorted(path.name for path in tmp_path.iterdir()) == ["outside", "system"]


def test_removing_a_conversation_removes_its_directory_and_no_other(
    files: DirectoryChatFiles,
) -> None:
    files.append_message(CONVERSATION, role="user", content="q")
    files.append_message(CONVERSATION, role="assistant", content="a")
    kept = files.append_message(OTHER, role="user", content="kept")
    question = files.record_question(user_id="alice", source="app", question="q")

    files.remove_conversation(CONVERSATION)

    assert not (files.root / "chats" / CONVERSATION).exists()
    assert list(files.messages(CONVERSATION)) == []
    assert list(files.messages(OTHER)) == [kept]
    assert files.questions(NOON, 0, None)[1] == 1 and question
    files.remove_conversation(CONVERSATION)
    files.remove_conversation(str(uuid.uuid4()))


def test_a_conversation_deleted_while_it_is_read_ends_the_reading(
    files: DirectoryChatFiles,
) -> None:
    for index in range(3):
        files.append_message(CONVERSATION, role="user", content=f"q{index}")
    reading = files.messages(CONVERSATION)
    assert next(reading)["content"] == "q0"
    files.remove_conversation(CONVERSATION)
    assert list(reading) == []


# ---------------------------------------------------------------------------
# Questions
# ---------------------------------------------------------------------------


def test_a_question_is_two_files_in_the_month_it_was_asked_in(
    files: DirectoryChatFiles, clock: Clock
) -> None:
    asked = datetime(2026, 11, 30, 23, 59, 59, 999999, tzinfo=UTC)
    answered = datetime(2026, 12, 1, 0, 0, 5, tzinfo=UTC)
    clock.at = asked
    question = files.record_question(
        user_id="alice", source="cli", question="How many films?"
    )
    clock.at = answered
    files.record_answer(
        question, user_id="alice", response="1000", sql="SELECT count(*) FROM film"
    )

    stem, record_id = question, question.split("-", 1)[1]
    assert stem == f"{_microseconds(asked):016d}-{record_id}"
    uuid.UUID(record_id)
    month = files.root / "analytics" / "2026-11"
    assert _tree(files.root) == [
        f"analytics/2026-11/{stem}.answered.json",
        f"analytics/2026-11/{stem}.asked.json",
    ]
    assert json.loads((month / f"{stem}.asked.json").read_text("utf-8")) == {
        "id": record_id,
        "user_id": "alice",
        "source": "cli",
        "question": "How many films?",
        "question_timestamp": "2026-11-30T23:59:59.999999+00:00",
    }
    # The whole row, so that a listing reads this file alone.
    assert json.loads((month / f"{stem}.answered.json").read_text("utf-8")) == {
        "id": record_id,
        "user_id": "alice",
        "source": "cli",
        "question": "How many films?",
        "question_timestamp": "2026-11-30T23:59:59.999999+00:00",
        "response": "1000",
        "response_timestamp": "2026-12-01T00:00:05+00:00",
        "sql": "SELECT count(*) FROM film",
    }

    rows, total = files.questions(asked, 0, None)
    assert total == 1
    assert rows == [
        {
            "id": record_id,
            "user_id": "alice",
            "source": "cli",
            "question": "How many films?",
            "question_timestamp": asked,
            "response": "1000",
            "response_timestamp": answered,
            "sql": "SELECT count(*) FROM film",
        }
    ]
    assert list(rows[0]) == [
        "id",
        "user_id",
        "source",
        "question",
        "question_timestamp",
        "response",
        "response_timestamp",
        "sql",
    ]


def _asked(
    files: DirectoryChatFiles, clock: Clock, moments: list[datetime]
) -> list[str]:
    ids = []
    for index, moment in enumerate(moments):
        clock.at = moment
        ids.append(
            files.record_question(user_id="alice", source="app", question=f"q{index}")
        )
    return ids


def test_questions_are_listed_newest_first_across_months(
    files: DirectoryChatFiles, clock: Clock
) -> None:
    moments = [
        datetime(2026, 9, 28, 8, tzinfo=UTC),
        datetime(2026, 10, 1, 8, tzinfo=UTC),
        datetime(2026, 10, 31, 23, 59, 59, tzinfo=UTC),
        datetime(2026, 11, 1, 0, 0, 0, tzinfo=UTC),
        datetime(2026, 11, 30, 8, tzinfo=UTC),
    ]
    ids = _asked(files, clock, moments)
    files.record_answer(ids[2], user_id="alice", response="a2", sql=None)

    rows, total = files.questions(datetime(2026, 1, 1, tzinfo=UTC), 0, None)
    assert total == 5
    assert [row["question"] for row in rows] == ["q4", "q3", "q2", "q1", "q0"]
    assert [row["question_timestamp"] for row in rows] == moments[::-1]
    assert [row["response"] for row in rows] == [None, None, "a2", None, None]
    assert [row["response_timestamp"] is None for row in rows] == [
        True,
        True,
        False,
        True,
        True,
    ]
    assert {row["sql"] for row in rows} == {None}


def test_a_listing_is_cut_at_the_moment_asked_for(
    files: DirectoryChatFiles, clock: Clock, monkeypatch: pytest.MonkeyPatch
) -> None:
    since = datetime(2026, 10, 31, 12, tzinfo=UTC)
    _asked(
        files,
        clock,
        [
            datetime(2026, 9, 30, 12, tzinfo=UTC),
            since - timedelta(microseconds=1),
            since,
            since + timedelta(days=20),
        ],
    )
    listed: list[str] = []
    real = chat_files._names

    def recorded(directory: Path) -> list[str]:
        listed.append(directory.name)
        return real(directory)

    monkeypatch.setattr(chat_files, "_names", recorded)
    rows, total = files.questions(since, 0, None)

    assert total == 2
    assert [row["question"] for row in rows] == ["q3", "q2"]
    # A month that ended before the moment is not opened.
    assert listed == ["analytics", "2026-11", "2026-10"]


def test_a_page_reads_its_own_files_and_the_total_comes_from_the_names(
    files: DirectoryChatFiles, clock: Clock, monkeypatch: pytest.MonkeyPatch
) -> None:
    ids = _asked(files, clock, [NOON + timedelta(minutes=n) for n in range(7)])
    # Newest first the page below is questions 4, 3 and 2: one not answered.
    for question in ids[:4]:
        files.record_answer(question, user_id="alice", response="a", sql=None)
    everything, _ = files.questions(NOON, 0, None)
    read: list[str] = []
    real = chat_files._read

    def counted(path: Path, *timestamps: str) -> dict[str, Any]:
        read.append(path.name)
        return real(path, *timestamps)

    monkeypatch.setattr(chat_files, "_read", counted)

    assert files.questions(NOON, 2, 3) == (everything[2:5], 7)
    assert read == [
        f"{ids[4]}.asked.json",
        f"{ids[3]}.answered.json",
        f"{ids[2]}.answered.json",
    ]
    read.clear()
    assert files.questions(NOON, 0, 0) == ([], 7)
    assert files.questions(NOON, 7, 3) == ([], 7)
    assert read == []
    assert files.questions(NOON, 5, None) == (everything[5:], 7)
    assert files.questions(NOON, 6, 10) == (everything[6:], 7)


def test_an_answer_is_recorded_for_who_asked_and_for_nothing_else(
    files: DirectoryChatFiles, tmp_path: Path
) -> None:
    question = files.record_question(user_id="alice", source="app", question="q")
    before = _tree(tmp_path)
    never_asked = f"{_microseconds(NOON):016d}-{uuid.uuid4()}"

    files.record_answer(question, user_id="mallory", response="a", sql=None)
    for unknown in (
        never_asked,
        str(uuid.uuid4()),
        "",
        "analytics",
        f"../../{question}",
        f"{question}/../x",
        question + ".asked.json",
        question.upper(),
        # No date has this many microseconds.
        f"{'9' * 30}-{uuid.uuid4()}",
    ):
        files.record_answer(unknown, user_id="alice", response="a", sql=None)

    assert _tree(tmp_path) == before
    [row] = files.questions(NOON, 0, None)[0]
    assert (row["response"], row["response_timestamp"], row["sql"]) == (
        None,
        None,
        None,
    )


def test_what_is_not_a_question_s_file_is_not_listed(
    files: DirectoryChatFiles,
) -> None:
    question = files.record_question(user_id="alice", source="app", question="q")
    analytics = files.root / "analytics"
    (analytics / "2026-11" / ".tmp-0123abcd").write_text('{"half": ')
    (analytics / "2026-11" / "notes.asked.json").write_text("{}")
    (analytics / "2026-11" / f"{question}.json").write_text("{}")
    (analytics / "archive").mkdir()
    (analytics / "archive" / f"{question}.asked.json").write_text("{}")
    (analytics / "README").write_text("not a month")

    rows, total = files.questions(NOON, 0, None)
    assert total == 1 and [row["question"] for row in rows] == ["q"]


def test_no_question_asked_lists_nothing(files: DirectoryChatFiles) -> None:
    assert files.questions(NOON, 0, None) == ([], 0)
    assert not files.root.exists()


def test_a_moment_without_a_time_zone_is_utc(
    files: DirectoryChatFiles, clock: Clock
) -> None:
    _asked(files, clock, [NOON - timedelta(seconds=1), NOON])
    rows, total = files.questions(NOON.replace(tzinfo=None), 0, None)
    assert total == 1 and [row["question"] for row in rows] == ["q1"]


def test_messages_and_questions_are_all_that_the_directory_holds(
    files: DirectoryChatFiles,
) -> None:
    files.append_message(CONVERSATION, role="user", content="q")
    question = files.record_question(user_id="alice", source="app", question="q")
    files.record_answer(question, user_id="alice", response="a", sql=None)
    files.remove_conversation(OTHER)
    assert sorted(path.name for path in files.root.iterdir()) == ["analytics", "chats"]


# ---------------------------------------------------------------------------
# The process's chat files
# ---------------------------------------------------------------------------


def test_nothing_is_installed_until_the_app_installs_its_chat_files(
    files: DirectoryChatFiles,
) -> None:
    chat_files.install(None)
    with pytest.raises(chat_files.ChatFilesNotInstalledError, match="install"):
        chat_files.files()
    chat_files.install(files)
    try:
        assert chat_files.files() is files
    finally:
        chat_files.install(None)
    with pytest.raises(chat_files.ChatFilesNotInstalledError):
        chat_files.files()
