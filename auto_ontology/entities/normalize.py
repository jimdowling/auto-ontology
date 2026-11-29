# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The normalised form of a name, and the blocking keys that pair names up.

Two spellings with one normalised form are one entity without further
evidence, so the form removes only what never tells two entities apart:
case (Unicode NFC and case folding, as term families compare names), the dots
of an acronym (``I.B.M.`` is ``ibm``), punctuation and spacing, a qualifier in
brackets (``Tailspin Toys (Head Office)`` is ``tailspin toys``), a leading
``the``, and legal-form suffixes (``Inc``, ``Corp``, ``GmbH``, ``AB``...) at the
end. Letters and digits are split apart, so ``X100``, ``X-100`` and ``X 100``
agree.

A name compared with another of a different normalised form is only compared
when the two share a blocking key (:func:`blocking_keys`).
"""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass
from functools import cached_property

import regex

#: Legal-form words removed from the end of a name, while a word is left.
LEGAL_FORMS = frozenset(
    {
        "ab",
        "ag",
        "as",
        "asa",
        "bv",
        "co",
        "company",
        "corp",
        "corporation",
        "gmbh",
        "inc",
        "incorporated",
        "kg",
        "kk",
        "limited",
        "llc",
        "llp",
        "lp",
        "ltd",
        "nv",
        "oy",
        "oyj",
        "plc",
        "pty",
        "sa",
        "sarl",
        "sas",
        "se",
        "spa",
        "srl",
    }
)

#: Words an acronym may or may not take a letter from: ``Bank of America`` is
#: ``boa`` or ``ba``.
STOPWORDS = frozenset({"and", "de", "der", "des", "di", "du", "for", "of", "the"})

#: Characters of the run-together name that make a blocking key.
PREFIX = 4

#: Lengths of a one-word name that may be an acronym of a longer one.
MIN_ACRONYM = 3
MAX_ACRONYM = 6

_ACRONYM = regex.compile(r"\b(?:\p{L}\.\s?)+\p{L}\b\.?")
_BRACKETED = regex.compile(r"\([^()]*\)|\[[^\[\]]*\]")
_APOSTROPHES = regex.compile(r"['’`´]")
_LETTER_DIGIT = regex.compile(r"(?<=\p{L})(?=\p{N})|(?<=\p{N})(?=\p{L})")
_WORD = regex.compile(r"[\p{L}\p{N}\p{M}]+")
_DIGITS = regex.compile(r"\p{N}+")


def _fold(text: str) -> str:
    """NFC, case folded, NFC again: folding can decompose a character."""
    return unicodedata.normalize("NFC", unicodedata.normalize("NFC", text).casefold())


def _undot(match: regex.Match[str]) -> str:
    return regex.sub(r"[.\s]", "", match.group(0))


def _words(raw: str) -> tuple[list[str], list[str]]:
    """The folded words of ``raw``, and the same words as written."""
    text = unicodedata.normalize("NFC", raw)
    text = _ACRONYM.sub(_undot, text)
    unbracketed = _BRACKETED.sub(" ", text)
    if _WORD.search(unbracketed):
        text = unbracketed
    text = _LETTER_DIGIT.sub(" ", _APOSTROPHES.sub("", text))
    return _WORD.findall(_fold(text)), _WORD.findall(text)


def _strip(words: list[str]) -> list[str]:
    """``words`` without a leading ``the`` and trailing legal forms, while a
    word is left."""
    words = list(words)
    if len(words) > 1 and words[0] == "the":
        words = words[1:]
    while len(words) > 1 and words[-1] in LEGAL_FORMS:
        words.pop()
    return words


def _initials(words: list[str]) -> set[str]:
    if len(words) < 2:
        return set()
    found = {"".join(word[0] for word in words)}
    content = [word for word in words if word not in STOPWORDS]
    if len(content) >= 2:
        found.add("".join(word[0] for word in content))
    return found


@dataclass(frozen=True)
class Name:
    """A spelling, and the forms it is compared in."""

    raw: str
    #: The words of the normalised form.
    words: tuple[str, ...]
    #: The words before the legal forms and a leading ``the`` were removed.
    full_words: tuple[str, ...]
    #: The name is one word written in capitals or with dots, as ``IBM``
    #: and ``I.B.M.`` are: an acronym, where ``Gap`` may be a word.
    capitals: bool = False

    @property
    def normalised(self) -> str:
        return " ".join(self.words)

    @cached_property
    def plain(self) -> str:
        """The normalised form without accents: for comparing, never stored."""
        return _unaccented(self.normalised)

    @cached_property
    def compact(self) -> str:
        return "".join(self.words)

    @cached_property
    def digits(self) -> tuple[str, ...]:
        """The numbers in the name, in order: two names whose numbers differ
        are two products, models or branches."""
        return tuple(_DIGITS.findall(self.normalised))

    @cached_property
    def acronyms(self) -> frozenset[str]:
        """The initials this name could be abbreviated to, when it has two
        words or more."""
        return frozenset(_initials(list(self.words)) | _initials(list(self.full_words)))

    @property
    def is_acronym(self) -> bool:
        """One word of :data:`MIN_ACRONYM` to :data:`MAX_ACRONYM` letters,
        which may abbreviate a longer name."""
        return (
            len(self.words) == 1
            and MIN_ACRONYM <= len(self.compact) <= MAX_ACRONYM
            and self.compact.isalpha()
        )


def parse(raw: str) -> Name:
    """``raw`` with its normalised words. A name with no letter or digit has
    no words."""
    full, written = _words(raw)
    words = _strip(full)
    capitals = len(words) == 1 and any(
        word.isupper() and _fold(word) == words[0] for word in written
    )
    return Name(raw=raw, words=tuple(words), full_words=tuple(full), capitals=capitals)


def normalise(raw: str) -> str:
    """The normalised form of ``raw``: ``"I.B.M. Corp."`` is ``"ibm"``.
    Empty when ``raw`` has no letter or digit."""
    return parse(raw).normalised


def _unaccented(text: str) -> str:
    return "".join(
        char
        for char in unicodedata.normalize("NFD", text)
        if not unicodedata.category(char).startswith("M")
    )


def blocking_keys(name: Name) -> set[str]:
    """Keys of which two names must share one to be compared: the first and
    the last word, the first :data:`PREFIX` characters run together, the
    sorted words with and without accents, the words run together, and the
    initials of a name of three words or more, which a one-word acronym
    shares (``ibm`` and ``international business machines``)."""
    if not name.words:
        return set()
    keys = {
        f"first:{name.words[0]}",
        f"last:{name.words[-1]}",
        f"prefix:{name.compact[:PREFIX]}",
        f"sorted:{' '.join(sorted(name.words))}",
        f"plain:{' '.join(sorted(name.plain.split()))}",
        f"compact:{name.compact}",
    }
    keys.update(
        f"initials:{acronym}"
        for acronym in name.acronyms
        if MIN_ACRONYM <= len(acronym) <= MAX_ACRONYM
    )
    if name.is_acronym:
        keys.add(f"initials:{name.compact}")
    return keys
