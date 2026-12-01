# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Chat transcripts and the questions' analytics, as files (plan D50).

A conversation's row stays in RonDB (``conversations``: owner, title, times),
which answers the conversation list and who owns what. What was said, and
what was asked of the system, are files under one directory::

    chats/<conversation id>/<UTC microseconds>-<message id>.json
    analytics/<yyyy-mm>/<UTC microseconds>-<question id>.asked.json
    analytics/<yyyy-mm>/<UTC microseconds>-<question id>.answered.json

A message file holds what a message is: its id, conversation, role, content,
SQL, result rows, creation time and the answer's sources. A question's first
file holds its id, who asked, from where, the question and when; its second
holds that again with the response, its SQL and when, so that a listing
reads one file for a question, answered or not. The month is the UTC month
the question was asked in.

**A file is written once.** It is written under a temporary name in its
directory and renamed, so a name a reader can see is a whole file, and it is
never written again: a HopsFS mount keeps the size of a path it has read
(:mod:`auto_ontology.store.files`). A conversation is deleted with its
directory.

**The files hold answers with data.** Their directory is the system's, in the
owner's home (:func:`auto_ontology.hopsworks.ontology_store.chat_files`),
never the project's copy. Nothing here logs what a file holds.

The app installs its store at start (:func:`install`); everything that reads
or writes a transcript reaches it through :func:`files`.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import uuid
from collections.abc import Callable, Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Protocol

_CHATS = "chats"
_ANALYTICS = "analytics"
_TEMPORARY = ".tmp-"
_ASKED = ".asked.json"
_ANSWERED = ".answered.json"

_UUID = r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}"
_CONVERSATION_ID = re.compile(_UUID)
#: ``<UTC microseconds>-<id>``: a message's file name without ``.json``, and
#: the id of a question. Sixteen digits, which last until the year 2286.
_STEM = re.compile(rf"(\d{{16}})-({_UUID})")
_MONTH = re.compile(r"\d{4}-\d{2}")

_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)


class ChatFilesNotInstalledError(RuntimeError):
    """Nothing told this process where the chat files are."""


class ChatFiles(Protocol):
    """Where the messages of the conversations and the questions' analytics
    are kept. Every method may be called from any thread."""

    def append_message(
        self,
        conversation_id: str,
        *,
        role: str,
        content: str = "",
        sql_code: str | None = None,
        sql_response: str | None = None,
        sources: Any = None,
    ) -> dict[str, Any]:
        """Add a message to the conversation and return it, with its new
        ``id`` and ``created_at``. It is kept once this returns.

        Raises ``ValueError`` for an id that is not a uuid.
        """
        ...

    def messages(
        self, conversation_id: str, *, newest_first: bool = False
    ) -> Iterator[dict[str, Any]]:
        """The conversation's messages, oldest first unless ``newest_first``:
        by creation time, then id. Each is read when the iterator reaches it,
        and a conversation with no message yields none.

        Raises ``ValueError`` for an id that is not a uuid.
        """
        ...

    def remove_conversation(self, conversation_id: str) -> None:
        """Delete every message of the conversation; nothing when it has none.

        Raises ``ValueError`` for an id that is not a uuid.
        """
        ...

    def record_question(self, *, user_id: str, source: str, question: str) -> str:
        """Record that ``user_id`` asked ``question`` now, and return the id
        :meth:`record_answer` takes. It is not the ``id`` :meth:`questions`
        lists the question under."""
        ...

    def record_answer(
        self, question_id: str, *, user_id: str, response: str, sql: str | None
    ) -> None:
        """Record the answer to a question :meth:`record_question` returned
        the id of, answered now.

        Nothing is recorded for an id nobody was given, for a question
        another user asked, or for a question that has its answer.
        """
        ...

    def questions(
        self, since: datetime, skip: int, limit: int | None
    ) -> tuple[list[dict[str, Any]], int]:
        """The questions asked at or after ``since``, newest first, without
        the first ``skip`` and at most ``limit`` of them when it is given; and
        how many were asked since ``since`` in all. A question not answered
        has ``None`` as its ``response``, ``response_timestamp`` and ``sql``.
        A ``since`` without a time zone is taken to be UTC."""
        ...


def _microseconds(moment: datetime) -> int:
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=UTC)
    return (moment - _EPOCH) // timedelta(microseconds=1)


def _stem(moment: datetime, record_id: str) -> str:
    return f"{_microseconds(moment):016d}-{record_id}"


def _month(microseconds: int) -> str:
    return (_EPOCH + timedelta(microseconds=microseconds)).strftime("%Y-%m")


def _write_once(target: Path, record: dict[str, Any]) -> None:
    """Write ``record`` as ``target``, a name the caller knows is new.

    Raises what the file system raises; a temporary file may then be left
    beside ``target``, which no reader takes for a record.
    """
    text = json.dumps(record, ensure_ascii=False)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f"{_TEMPORARY}{uuid.uuid4().hex}")
    temporary.write_text(text, encoding="utf-8")
    os.rename(temporary, target)


def _read(path: Path, *timestamps: str) -> dict[str, Any]:
    record = json.loads(path.read_text(encoding="utf-8"))
    for name in timestamps:
        record[name] = datetime.fromisoformat(record[name])
    return record


def _names(directory: Path) -> list[str]:
    try:
        return os.listdir(directory)
    except FileNotFoundError:
        return []


class DirectoryChatFiles:
    """:class:`ChatFiles` under ``root``, a directory of this machine or of a
    mount, created when the first file is written.

    ``now`` is the clock every time recorded here is read from.
    """

    def __init__(
        self, root: Path, now: Callable[[], datetime] = lambda: datetime.now(UTC)
    ) -> None:
        self.root = root
        self._now = now

    def _conversation(self, conversation_id: str) -> Path:
        # The id is a directory name, and comes from a request.
        if not _CONVERSATION_ID.fullmatch(conversation_id):
            raise ValueError("a conversation id is a uuid")
        return self.root / _CHATS / conversation_id

    def append_message(
        self,
        conversation_id: str,
        *,
        role: str,
        content: str = "",
        sql_code: str | None = None,
        sql_response: str | None = None,
        sources: Any = None,
    ) -> dict[str, Any]:
        directory = self._conversation(conversation_id)
        message = {
            "id": str(uuid.uuid4()),
            "conversation_id": conversation_id,
            "role": role,
            "content": content,
            "sql_code": sql_code,
            "sql_response": sql_response,
            "created_at": self._now(),
            "sources": sources,
        }
        stem = _stem(message["created_at"], message["id"])
        _write_once(
            directory / f"{stem}.json",
            {**message, "created_at": message["created_at"].isoformat()},
        )
        return message

    def messages(
        self, conversation_id: str, *, newest_first: bool = False
    ) -> Iterator[dict[str, Any]]:
        directory = self._conversation(conversation_id)
        found = []
        for name in _names(directory):
            stem = _STEM.fullmatch(name.removesuffix(".json"))
            if stem is not None and name.endswith(".json"):
                found.append((int(stem.group(1)), stem.group(2), name))
        for _, _, name in sorted(found, reverse=newest_first):
            try:
                yield _read(directory / name, "created_at")
            except FileNotFoundError:
                # Deleted since it was listed, with its conversation.
                continue

    def remove_conversation(self, conversation_id: str) -> None:
        try:
            shutil.rmtree(self._conversation(conversation_id))
        except FileNotFoundError:
            pass

    def record_question(self, *, user_id: str, source: str, question: str) -> str:
        asked = self._now()
        record_id = str(uuid.uuid4())
        question_id = _stem(asked, record_id)
        month = self.root / _ANALYTICS / _month(_microseconds(asked))
        _write_once(
            month / f"{question_id}{_ASKED}",
            {
                "id": record_id,
                "user_id": user_id,
                "source": source,
                "question": question,
                "question_timestamp": asked.isoformat(),
            },
        )
        return question_id

    def record_answer(
        self, question_id: str, *, user_id: str, response: str, sql: str | None
    ) -> None:
        # The id names two files, so only the form record_question returns
        # is taken for one.
        stem = _STEM.fullmatch(question_id)
        if stem is None:
            return
        month = self.root / _ANALYTICS / _month(int(stem.group(1)))
        try:
            asked = _read(month / f"{question_id}{_ASKED}")
        except FileNotFoundError:
            return
        answer = month / f"{question_id}{_ANSWERED}"
        if asked["user_id"] != user_id or answer.exists():
            return
        _write_once(
            answer,
            {
                **asked,
                "response": response,
                "response_timestamp": self._now().isoformat(),
                "sql": sql,
            },
        )

    def questions(
        self, since: datetime, skip: int, limit: int | None
    ) -> tuple[list[dict[str, Any]], int]:
        first = _microseconds(since)
        first_month = _month(first)
        asked: list[tuple[int, str, str]] = []
        answered: set[tuple[str, str]] = set()
        months = sorted(
            (name for name in _names(self.root / _ANALYTICS) if _MONTH.fullmatch(name)),
            reverse=True,
        )
        for month in months:
            if month < first_month:
                break
            for name in _names(self.root / _ANALYTICS / month):
                if name.endswith(_ANSWERED):
                    answered.add((month, name.removesuffix(_ANSWERED)))
                    continue
                stem = _STEM.fullmatch(name.removesuffix(_ASKED))
                if stem is None or not name.endswith(_ASKED):
                    continue
                if int(stem.group(1)) >= first:
                    asked.append((int(stem.group(1)), stem.group(0), month))
        asked.sort(reverse=True)
        page = asked[skip:] if limit is None else asked[skip : skip + limit]
        rows = []
        for _, stem, month in page:
            directory = self.root / _ANALYTICS / month
            if (month, stem) in answered:
                row = _read(
                    directory / f"{stem}{_ANSWERED}",
                    "question_timestamp",
                    "response_timestamp",
                )
            else:
                row = _read(directory / f"{stem}{_ASKED}", "question_timestamp")
                row.update(response=None, response_timestamp=None, sql=None)
            rows.append(row)
        return rows, len(asked)


_installed: ChatFiles | None = None


def install(files: ChatFiles | None) -> None:
    """Make ``files`` this process's chat files; ``None`` removes them."""
    global _installed
    _installed = files


def files() -> ChatFiles:
    """This process's chat files.

    Raises :class:`ChatFilesNotInstalledError` before :func:`install`, as in
    a job, which keeps no chat.
    """
    if _installed is None:
        raise ChatFilesNotInstalledError(
            "no chat files are installed: the app installs them at start, "
            "and a test asks for the chat_directory fixture"
        )
    return _installed
