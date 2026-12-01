# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The entities a question mentions: the first phase of the chat (plan D28).

A mention is a span of the question that
:func:`~auto_ontology.entities.lookup.resolve` resolves in an entity type.
Every span of up to :data:`MAX_SPAN_WORDS` words is looked up by its
normalised form, all spans in one read per type; of the spans found, the
longest are kept, none overlapping another. A span may run into a qualifier
in brackets, as the normalised form keeps it: ``Tailspin Toys (Seattle 1)``
is one span, and a store of its own. Then the spans that read like a
name (capitalised, an acronym, a number, or quoted) and overlap no mention
found so far are embedded in one call, at most :data:`MAX_EMBEDDED_SPANS` of
them, and looked up by the nearest stored name.

Nothing here opens a store or an embedder: both are handed in.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import regex

from auto_ontology.entities.aliases import AliasLookup, EntityType
from auto_ontology.entities.lookup import MIN_SIMILARITY, Entity, resolve
from auto_ontology.entities.normalize import normalise

logger = logging.getLogger(__name__)

#: Words in the longest span looked up by its normalised form.
MAX_SPAN_WORDS = 8
#: Spans looked up by embedding per question, at most.
MAX_EMBEDDED_SPANS = 4
#: Entities kept for one mention in one type, the best first.
MAX_ENTITIES = 3

#: ``texts -> one vector per text, or None``.
EmbedMany = Callable[[Sequence[str]], Sequence[Sequence[float] | None]]

#: Words that are never a mention on their own: a span of only these, or of
#: these and numbers, is not looked up, so "how many" never finds a product
#: called "Many".
IGNORED = frozenset(
    """a about after all an and any are as at average be been before being
    between by count day days did do does during each every find first for
    from get give had has have how i if in is it its last least less list
    many me month months more most much my new next no not number of on or
    our over per please show since so some sum tell than that the their them
    then there these they this those to today top total under until us was
    we week weeks were what when where which who whom whose why with without
    year years yesterday you your""".split()
)

#: Lower-case words a name may hold between two capitalised ones; not
#: ``and``, which joins two names more often than it is part of one.
_CONNECTORS = frozenset({"&", "de", "for", "of", "the"})
_OPENING = "\"'“‘«([{<"
#: The brackets of a qualifier, which a span may run into.
_QUALIFIER = "(["
_CLOSING = "\"'”’»)]}>,;:!?"
_BREAKS = frozenset(',;:!?"”’»)]}>')
_POSSESSIVE = regex.compile(r"['’]s$", regex.IGNORECASE)
_QUOTED = regex.compile(
    r"[\"“«]([^\"”»]+)[\"”»]|(?<![\p{L}\p{N}])'([^']+)'(?![\p{L}\p{N}])"
)


@dataclass(frozen=True)
class Span:
    """Words of the question, by character offsets, as written and normalised."""

    start: int
    end: int
    text: str
    form: str

    def overlaps(self, other: Span) -> bool:
        return self.start < other.end and other.start < self.end


@dataclass(frozen=True)
class Mention:
    """A span and the entities of one type it names, best first."""

    span: Span
    entity_type: EntityType
    entities: tuple[Entity, ...]

    @property
    def text(self) -> str:
        return self.span.text


@dataclass
class Found:
    mentions: list[Mention] = field(default_factory=list)
    #: Why the spans that read like names were not looked up by embedding.
    embedding_skipped: str | None = None


@dataclass(frozen=True)
class _Word:
    start: int
    end: int
    text: str
    #: A span may start at this word but not run into it.
    opens: bool
    #: A span may end at this word but not run past it.
    breaks: bool
    #: The first word of the question or of a sentence in it, capitalised
    #: whether or not it is a name.
    first: bool


def _words(question: str) -> list[_Word]:
    words: list[_Word] = []
    ended = True
    for match in regex.finditer(r"\S+", question):
        raw = match.group(0)
        first = ended
        tail = raw.rstrip("\"'”’»)]}>")
        # The dot of an acronym (I.B.M.) ends no sentence.
        ended = tail.endswith(("?", "!")) or (
            tail.endswith(".") and tail.count(".") == 1
        )
        leading = len(raw) - len(raw.lstrip(_OPENING))
        text = raw.strip(_OPENING).rstrip(_CLOSING)
        text = _POSSESSIVE.sub("", text)
        if text.endswith(".") and text.count(".") == 1:
            text = text[:-1]
        if not text:
            continue
        start = match.start() + leading
        qualifier = 0 < leading and all(char in _QUALIFIER for char in raw[:leading])
        words.append(
            _Word(
                start,
                start + len(text),
                text,
                leading > 0 and not qualifier,
                raw[-1] in _BREAKS,
                first,
            )
        )
    return words


def _span(question: str, first: _Word, last: _Word) -> Span:
    """The span from ``first`` to ``last``, with the closing brackets of a
    qualifier it opened."""
    end = last.end
    while (
        end < len(question)
        and question[end] in ")]"
        and sum(question[first.start : end].count(c) for c in _QUALIFIER)
        > sum(question[first.start : end].count(c) for c in ")]")
    ):
        end += 1
    text = question[first.start : end]
    return Span(first.start, end, text, normalise(text))


def _worth_looking_up(form: str) -> bool:
    words = form.split()
    return len(form.replace(" ", "")) >= 2 and not all(
        word in IGNORED or word.isdigit() for word in words
    )


def spans(question: str) -> list[Span]:
    """Every span of up to :data:`MAX_SPAN_WORDS` words worth looking up,
    none running past a comma, a closing quote or the like."""
    words = _words(question)
    found = []
    for first in range(len(words)):
        for index, word in enumerate(words[first : first + MAX_SPAN_WORDS]):
            if index and word.opens:
                break
            span = _span(question, words[first], word)
            if _worth_looking_up(span.form):
                found.append(span)
            if word.breaks:
                break
    return found


def _name_like(word: _Word) -> bool:
    text = word.text
    if text.casefold() in IGNORED:
        return False
    marked = (
        any(char.isdigit() for char in text)
        or "." in text.rstrip(".")
        or any(char.isupper() for char in text[1:])
    )
    return marked or (text[0].isupper() and not word.first)


def name_spans(question: str) -> list[Span]:
    """The spans that read like a name, in question order: the quoted ones,
    and each run of capitalised words, acronyms and numbers, with ``of``,
    ``&`` and the like between two of them."""
    found = []
    for match in _QUOTED.finditer(question):
        group = 1 if match.group(1) is not None else 2
        text = match.group(group).strip()
        if text and _worth_looking_up(normalise(text)):
            found.append(
                Span(match.start(group), match.end(group), text, normalise(text))
            )
    words = _words(question)
    run: list[_Word] = []

    def close() -> None:
        while run and not _name_like(run[-1]):
            run.pop()
        if run:
            span = _span(question, run[0], run[-1])
            if _worth_looking_up(span.form):
                found.append(span)
        run.clear()

    for index, word in enumerate(words):
        following = words[index + 1] if index + 1 < len(words) else None
        if word.opens:
            close()
        if _name_like(word) or (
            run
            and word.text.casefold() in _CONNECTORS
            and following is not None
            and _name_like(following)
        ):
            run.append(word)
            if word.breaks:
                close()
        else:
            close()
    close()
    unique: dict[str, Span] = {}
    for span in sorted(found, key=lambda span: span.start):
        unique.setdefault(span.form, span)
    return list(unique.values())


def _longest_first(found: Sequence[Span]) -> list[Span]:
    chosen: list[Span] = []
    for span in sorted(found, key=lambda s: (-(s.end - s.start), s.start)):
        if not any(span.overlaps(other) for other in chosen):
            chosen.append(span)
    return sorted(chosen, key=lambda span: span.start)


def find_mentions(
    question: str,
    entity_types: Sequence[EntityType],
    store: AliasLookup,
    *,
    embed: EmbedMany | None = None,
    min_similarity: float = MIN_SIMILARITY,
) -> Found:
    """The mentions of entities of ``entity_types`` in ``question``, in
    question order; a span naming entities of two types is two mentions.

    ``embed`` embeds normalised names as the stored ones were embedded; it is
    called at most once, and not at all when no span is left to look up by
    embedding or ``embed`` is ``None``. A failing ``embed`` skips that lookup
    and says so in :attr:`Found.embedding_skipped`. Raises what ``store``
    raises.
    """
    candidates = spans(question)
    forms = sorted({span.form for span in candidates})
    types_of: dict[str, list[EntityType]] = defaultdict(list)
    if forms:
        for entity_type in entity_types:
            for form in {
                row.normalized_value
                for row in store.by_normalised_in(entity_type, forms)
            }:
                types_of[form].append(entity_type)

    found = Found()
    chosen = _longest_first([span for span in candidates if span.form in types_of])
    for span in chosen:
        for entity_type in types_of[span.form]:
            entities = resolve(store, entity_type, span.text)
            if entities:
                found.mentions.append(
                    Mention(span, entity_type, tuple(entities[:MAX_ENTITIES]))
                )

    named = [
        span
        for span in name_spans(question)
        if not any(span.overlaps(other) for other in chosen)
    ][:MAX_EMBEDDED_SPANS]
    if embed is None or not named:
        return found
    try:
        vectors = dict(
            zip(
                [span.form for span in named],
                embed([span.form for span in named]),
                strict=True,
            )
        )
    except Exception as error:
        logger.warning("Could not embed the names in a question", exc_info=True)
        found.embedding_skipped = f"{type(error).__name__}: {error}"[:300]
        return found
    for span in named:
        vector = vectors.get(span.form)
        if not vector:
            continue
        for entity_type in entity_types:
            entities = resolve(
                store,
                entity_type,
                span.text,
                embed=lambda _form, vector=vector: vector,
                min_similarity=min_similarity,
            )
            if entities:
                found.mentions.append(
                    Mention(span, entity_type, tuple(entities[:MAX_ENTITIES]))
                )
    found.mentions.sort(key=lambda mention: mention.span.start)
    return found
