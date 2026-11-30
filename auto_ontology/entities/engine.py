# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Entity resolution of one entity type: which spellings name one thing.

:func:`resolve_type` takes every spelling the type's columns hold, from every
source, and returns an :class:`~auto_ontology.entities.aliases.AliasRow` for
each: the entity it names (``canonical_id``, ``canonical_name``) and how it was
matched. Spellings with one normalised form are one entity. Other names are
compared only within a block (:func:`~auto_ontology.entities.normalize.blocking_keys`)
and scored by :func:`~auto_ontology.entities.pairs.score`; the embedding
decides within the uncertain band, then the model, and what nobody decided
stays apart. Entities are the connected groups of "same" pairs (union-find),
never across types: one call is one type.

Decisions a person made (rows with ``method`` ``person``) are applied last and
are never undone: their spellings keep the entity the person gave them,
wherever the computed groups put them; a new spelling joins the entity most of
its group already names.

Entity ids are stable: a group takes the id most of its spellings had, the
biggest group choosing first; a group with no earlier id gets a new one. The
name of an entity is the latest name a person gave it, else its most frequent
spelling, ties to the shorter and then the alphabetically first.

Personal data: a spelling from a column tagged ``PII`` is never embedded and
never shown to the model, nor is any spelling of the same normalised form.

The engine reads and writes nothing itself: the embedder, the model and the
source rows the model sees come in as callables.
"""

from __future__ import annotations

import logging
import uuid
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime
from typing import Any
from itertools import combinations

import numpy
from rapidfuzz import fuzz, process

from auto_ontology.entities.adjudicate import Candidate
from auto_ontology.entities.aliases import (
    PROVENANCE,
    AliasKey,
    AliasRow,
    ColumnRef,
    cosine,
)
from auto_ontology.entities.normalize import Name, blocking_keys, parse
from auto_ontology.entities.pairs import (
    DIFFERENT,
    METHOD_EMBEDDING,
    METHOD_MODEL,
    METHOD_NORMALISED,
    METHOD_PERSON,
    METHOD_RULE,
    SAME,
    UNSURE,
    Thresholds,
    score,
)

logger = logging.getLogger(__name__)

#: Names in one block, at most; a bigger block is not compared.
MAX_BLOCK = 2000
#: Uncertain pairs of one type the model is asked about per run, at most.
MAX_MODEL_PAIRS = 500

#: ``texts -> one vector per text, or None``.
Embed = Callable[[Sequence[str]], Sequence[Sequence[float] | None]]
#: ``(entity type, pairs) -> one of same, different or unsure per pair``.
Adjudicate = Callable[[str, Sequence[Candidate]], Sequence[str]]
#: ``aliases -> {alias key: {column: value}}`` from one source row of each.
Context = Callable[[Sequence["Alias"]], Mapping[AliasKey, Mapping[str, str]]]

_EDGE_ORDER = {METHOD_RULE: 0, METHOD_EMBEDDING: 1, METHOD_MODEL: 2}


@dataclass(frozen=True)
class Alias:
    """A spelling the source holds in one column, and how many rows have it."""

    ref: ColumnRef
    raw: str
    count: int = 1
    #: The column is tagged as personal data.
    personal: bool = False

    @property
    def key(self) -> AliasKey:
        return (self.ref.source, self.ref.source_version, self.ref.column, self.raw)

    @property
    def location(self) -> tuple[str, str | None, str, str, str]:
        ref = self.ref
        return (ref.database, ref.schema, ref.table, ref.column, self.raw)


@dataclass
class Report:
    """What one type's resolution found."""

    entity_type: str
    values: int = 0
    #: Spellings with no letter or digit, which name nothing.
    skipped: int = 0
    clusters: int = 0
    #: Groups joined, by the method that joined them.
    merges: Counter[str] = field(default_factory=Counter)
    #: Spellings whose entity a person decided.
    decided_by_person: int = 0
    pairs_compared: int = 0
    pairs_to_model: int = 0
    #: Uncertain pairs left apart: the model said different or unsure, was
    #: not asked, or a spelling is personal data.
    pairs_kept_apart: int = 0
    #: Uncertain pairs over :data:`MAX_MODEL_PAIRS`.
    pairs_over_model_limit: int = 0
    blocks_skipped: int = 0

    def line(self) -> str:
        merges = ", ".join(f"{m} {n}" for m, n in sorted(self.merges.items()))
        return (
            f"{self.entity_type}: {self.values} values, {self.clusters} entities, "
            f"merges by method: {merges or 'none'}, "
            f"{self.decided_by_person} decided by a person, "
            f"{self.pairs_to_model} pairs sent to the model, "
            f"{self.pairs_kept_apart} uncertain pairs kept apart"
            + (
                f", {self.pairs_over_model_limit} over the model limit"
                if self.pairs_over_model_limit
                else ""
            )
            + (
                f", {self.blocks_skipped} blocks too big to compare"
                if self.blocks_skipped
                else ""
            )
        )


@dataclass
class Resolution:
    #: One row per spelling resolved; a person's row as it is stored.
    rows: list[AliasRow]
    #: The rows that differ from the stored ones, to write. Never a row a
    #: person decided under the same key.
    changed: list[AliasRow]
    report: Report


@dataclass
class _Node:
    """The spellings of one normalised form."""

    name: Name
    aliases: list[Alias]

    @property
    def personal(self) -> bool:
        return any(alias.personal for alias in self.aliases)

    @property
    def shown(self) -> Alias:
        """The spelling the model sees: the most frequent, then the shorter."""
        return min(self.aliases, key=lambda a: (-a.count, len(a.raw), a.raw))


class _Groups:
    def __init__(self, size: int) -> None:
        self.parent = list(range(size))

    def find(self, item: int) -> int:
        while self.parent[item] != item:
            self.parent[item] = self.parent[self.parent[item]]
            item = self.parent[item]
        return item

    def union(self, left: int, right: int) -> bool:
        left, right = self.find(left), self.find(right)
        if left == right:
            return False
        self.parent[max(left, right)] = min(left, right)
        return True


def _new_id() -> str:
    return str(uuid.uuid4())


def _merge_aliases(aliases: Sequence[Alias]) -> list[Alias]:
    by_key: dict[AliasKey, Alias] = {}
    for alias in aliases:
        seen = by_key.get(alias.key)
        if seen is None:
            by_key[alias.key] = alias
        else:
            by_key[alias.key] = replace(
                seen,
                count=seen.count + alias.count,
                personal=seen.personal or alias.personal,
            )
    return list(by_key.values())


def _matches(texts: list[str], scorer: Callable[..., float], cutoff: float) -> Any:
    """Which of ``texts`` score at least ``cutoff`` against each other."""
    return (
        process.cdist(
            texts,
            texts,
            scorer=scorer,
            score_cutoff=cutoff,
            dtype=numpy.uint8,
        )
        > 0
    )


def _pairs(
    nodes: Sequence[_Node], report: Report, floor: float
) -> set[tuple[int, int]]:
    """The pairs of names sharing a block that :func:`score` could find other
    than different: in an initials block an acronym with every other name,
    elsewhere the pairs whose similarity reaches ``floor`` or one of which
    holds every word of the other. Measured in bulk, so most pairs never
    reach Python."""
    blocks: dict[str, list[int]] = defaultdict(list)
    for index, node in enumerate(nodes):
        for key in blocking_keys(node.name):
            blocks[key].append(index)
    pairs: set[tuple[int, int]] = set()
    cutoff = floor * 100
    for key, members in blocks.items():
        if len(members) < 2:
            continue
        if len(members) > MAX_BLOCK:
            report.blocks_skipped += 1
            continue
        members = sorted(members)
        if key.startswith("initials:"):
            pairs.update(
                (min(short, long), max(short, long))
                for short in members
                if nodes[short].name.is_acronym
                for long in members
                if long != short
            )
            continue
        plain = [nodes[index].name.plain for index in members]
        compact = [nodes[index].name.compact for index in members]
        close = (
            _matches(plain, fuzz.token_sort_ratio, cutoff)
            | _matches(compact, fuzz.ratio, cutoff)
            | _matches(plain, fuzz.token_set_ratio, 100)
        )
        for left, right in zip(*numpy.nonzero(numpy.triu(close, k=1)), strict=True):
            pairs.add((members[left], members[right]))
    return pairs


class _Vectors:
    """Embeddings of normalised forms, asked for once each."""

    def __init__(self, embed: Embed | None) -> None:
        self._embed = embed
        self._known: dict[str, tuple[float, ...] | None] = {}

    def fill(self, texts: Sequence[str]) -> None:
        missing = sorted({text for text in texts if text not in self._known})
        if not missing or self._embed is None:
            return
        try:
            vectors = list(self._embed(missing))
        except Exception:
            logger.warning(
                "Could not embed %d names; they are compared without embeddings",
                len(missing),
                exc_info=True,
            )
            vectors = [None] * len(missing)
        for text, vector in zip(missing, vectors, strict=False):
            self._known[text] = tuple(vector) if vector else None

    def get(self, text: str) -> tuple[float, ...] | None:
        return self._known.get(text)


def _demote_ambiguous_acronyms(
    nodes: Sequence[_Node],
    edges: dict[tuple[int, int], tuple[str, float, bool]],
    unsure: dict[tuple[int, int], float],
    thresholds: Thresholds,
) -> None:
    """An acronym that abbreviates two names which are different from each
    other joins neither by rule: those pairs become uncertain."""
    expansions: dict[int, list[int]] = defaultdict(list)
    for (left, right), (_, _, acronym) in edges.items():
        if acronym:
            short = left if nodes[left].name.is_acronym else right
            expansions[short].append(right if short == left else left)
    for short, longs in expansions.items():
        if len(longs) < 2:
            continue
        if not any(
            score(nodes[a].name, nodes[b].name, thresholds=thresholds).verdict
            == DIFFERENT
            for a, b in combinations(longs, 2)
        ):
            continue
        for long in longs:
            pair = (min(short, long), max(short, long))
            edges.pop(pair, None)
            unsure[pair] = thresholds.different


def _contexts(
    context: Context | None, aliases: Sequence[Alias]
) -> Mapping[AliasKey, Mapping[str, str]]:
    if context is None or not aliases:
        return {}
    try:
        return context(aliases)
    except Exception:
        logger.warning(
            "Could not read the source rows of %d values; the model sees the "
            "names alone",
            len(aliases),
            exc_info=True,
        )
        return {}


def _ask_model(
    entity_type: str,
    nodes: Sequence[_Node],
    pairs: Sequence[tuple[int, int]],
    adjudicate: Adjudicate,
    context: Context | None,
) -> list[bool]:
    shown = {index: nodes[index].shown for pair in pairs for index in pair}
    contexts = _contexts(context, list(shown.values()))
    candidates = [
        Candidate(
            left=shown[left].raw,
            right=shown[right].raw,
            left_context=dict(contexts.get(shown[left].key, {})),
            right_context=dict(contexts.get(shown[right].key, {})),
        )
        for left, right in pairs
    ]
    try:
        verdicts = list(adjudicate(entity_type, candidates))
    except Exception:
        logger.warning(
            "The model could not decide %d pairs of %s; they stay apart",
            len(candidates),
            entity_type,
            exc_info=True,
        )
        verdicts = []
    verdicts += ["unsure"] * (len(candidates) - len(verdicts))
    return [verdict == SAME for verdict in verdicts[: len(candidates)]]


def resolve_type(
    entity_type: str,
    aliases: Sequence[Alias],
    *,
    previous: Sequence[AliasRow] = (),
    embed: Embed | None = None,
    adjudicate: Adjudicate | None = None,
    context: Context | None = None,
    thresholds: Thresholds = Thresholds(),
    max_model_pairs: int = MAX_MODEL_PAIRS,
    decided_at: datetime,
    decided_by: str,
    new_id: Callable[[], str] = _new_id,
) -> Resolution:
    """Resolve the spellings ``aliases`` of ``entity_type`` into entities.

    ``previous`` are the type's stored rows: they keep entity ids stable and
    carry the person's decisions. ``embed`` embeds normalised forms, for the
    uncertain band and the rows' embeddings; ``adjudicate`` is the model and
    ``context`` reads a source row of a value for it. Each may be ``None``,
    and a failure of any of them leaves its pairs undecided rather than
    raising. ``decided_at`` and ``decided_by`` stamp the rows this run writes.
    """
    report = Report(entity_type)
    merged = _merge_aliases(aliases)
    report.values = len(merged)

    by_form: dict[str, _Node] = {}
    for alias in merged:
        name = parse(alias.raw)
        if not name.words:
            report.skipped += 1
            continue
        node = by_form.setdefault(name.normalised, _Node(name, []))
        node.aliases.append(alias)
    nodes = sorted(by_form.values(), key=lambda node: node.name.normalised)

    edges: dict[tuple[int, int], tuple[str, float, bool]] = {}
    unsure: dict[tuple[int, int], float] = {}
    candidate_pairs = _pairs(nodes, report, thresholds.different)
    report.pairs_compared = len(candidate_pairs)
    for left, right in sorted(candidate_pairs):
        found = score(nodes[left].name, nodes[right].name, thresholds=thresholds)
        if found.verdict == SAME:
            edges[(left, right)] = (
                found.method or METHOD_RULE,
                found.score,
                found.acronym,
            )
        elif found.verdict == UNSURE:
            unsure[(left, right)] = found.score

    _demote_ambiguous_acronyms(nodes, edges, unsure, thresholds)

    groups = _Groups(len(nodes))

    def join(pairs: dict[tuple[int, int], tuple[str, float, bool]]) -> None:
        for (left, right), (method, _, _) in sorted(
            pairs.items(), key=lambda item: (_EDGE_ORDER[item[1][0]], item[0])
        ):
            if groups.union(left, right):
                report.merges[method] += 1

    def open_pairs() -> list[tuple[int, int]]:
        """Uncertain pairs not joined through other names, neither personal."""
        return [
            pair
            for pair in sorted(unsure)
            if groups.find(pair[0]) != groups.find(pair[1])
            and not (nodes[pair[0]].personal or nodes[pair[1]].personal)
        ]

    join(edges)
    vectors = _Vectors(embed)
    public = open_pairs()
    vectors.fill([nodes[index].name.normalised for pair in public for index in pair])
    embedded: dict[tuple[int, int], tuple[str, float, bool]] = {}
    for pair in public:
        left_vector = vectors.get(nodes[pair[0]].name.normalised)
        right_vector = vectors.get(nodes[pair[1]].name.normalised)
        if left_vector is None or right_vector is None:
            continue
        found = score(
            nodes[pair[0]].name,
            nodes[pair[1]].name,
            cosine=cosine(left_vector, right_vector),
            thresholds=thresholds,
        )
        if found.verdict == SAME:
            embedded[pair] = (found.method or METHOD_EMBEDDING, found.score, False)
            del unsure[pair]
        else:
            unsure[pair] = found.score
    edges.update(embedded)
    join(embedded)

    asked = sorted(open_pairs(), key=lambda pair: (-unsure[pair], pair))
    if adjudicate is not None and asked:
        report.pairs_over_model_limit = max(0, len(asked) - max_model_pairs)
        asked = asked[:max_model_pairs]
        report.pairs_to_model = len(asked)
        decided: dict[tuple[int, int], tuple[str, float, bool]] = {}
        for pair, same in zip(
            asked,
            _ask_model(entity_type, nodes, asked, adjudicate, context),
            strict=True,
        ):
            if same:
                decided[pair] = (METHOD_MODEL, unsure.pop(pair), False)
        edges.update(decided)
        join(decided)
    report.pairs_kept_apart = sum(
        groups.find(left) != groups.find(right) for left, right in unsure
    )
    for node in nodes:
        if len(node.aliases) > 1:
            report.merges[METHOD_NORMALISED] += len(node.aliases) - 1

    best_edge: dict[int, tuple[str, float]] = {}
    for (left, right), (method, value, _) in edges.items():
        for index in (left, right):
            known = best_edge.get(index)
            if known is None or (_EDGE_ORDER[method], -value) < (
                _EDGE_ORDER[known[0]],
                -known[1],
            ):
                best_edge[index] = (method, value)

    clusters: dict[int, list[int]] = defaultdict(list)
    for index in range(len(nodes)):
        clusters[groups.find(index)].append(index)

    return _finish(
        entity_type,
        nodes,
        list(clusters.values()),
        best_edge,
        previous,
        vectors,
        report,
        decided_at=decided_at,
        decided_by=decided_by,
        new_id=new_id,
    )


def _pin_lookup(
    previous: Sequence[AliasRow],
) -> Callable[[Alias], AliasRow | None]:
    by_key = {row.key: row for row in previous if row.method == METHOD_PERSON}
    by_location = {row.location: row for row in previous if row.method == METHOD_PERSON}

    def pinned(alias: Alias) -> AliasRow | None:
        return by_key.get(alias.key) or by_location.get(alias.location)

    return pinned


def _finish(
    entity_type: str,
    nodes: Sequence[_Node],
    clusters: list[list[int]],
    best_edge: Mapping[int, tuple[str, float]],
    previous: Sequence[AliasRow],
    vectors: _Vectors,
    report: Report,
    *,
    decided_at: datetime,
    decided_by: str,
    new_id: Callable[[], str],
) -> Resolution:
    pinned = _pin_lookup(previous)
    stored = {row.key: row for row in previous}

    clustered = [
        [alias for index in members for alias in nodes[index].aliases]
        for members in clusters
    ]
    clustered.sort(key=lambda members: (-len(members), min(a.key for a in members)))

    entity_of: dict[AliasKey, str] = {}
    taken: set[str] = set()
    for members in clustered:
        votes: Counter[str] = Counter()
        held: set[str] = set()
        pins: set[str] = set()
        for alias in members:
            pin = pinned(alias)
            if pin is not None:
                votes[pin.canonical_id] += 1
                pins.add(pin.canonical_id)
            elif alias.key in stored:
                votes[stored[alias.key].canonical_id] += 1
                held.add(stored[alias.key].canonical_id)
        ranked = sorted(votes, key=lambda cid: (-votes[cid], cid not in held, cid))
        chosen = next((cid for cid in ranked if cid in pins or cid not in taken), None)
        if chosen is None:
            chosen = new_id()
        if chosen not in pins:
            taken.add(chosen)
        for alias in members:
            pin = pinned(alias)
            entity_of[alias.key] = pin.canonical_id if pin is not None else chosen

    names = _names(nodes, entity_of, previous)

    # A spelling of the name's own form matched the name; another took the
    # best pair that joined its form to the entity.
    named_forms = {entity: parse(name).normalised for entity, name in names.items()}
    method_of: dict[AliasKey, tuple[str, float]] = {}
    for index, node in enumerate(nodes):
        for alias in node.aliases:
            if node.name.normalised == named_forms[entity_of[alias.key]]:
                method_of[alias.key] = (METHOD_NORMALISED, 1.0)
            else:
                method_of[alias.key] = best_edge.get(index, (METHOD_NORMALISED, 1.0))

    rows: list[AliasRow] = []
    changed: list[AliasRow] = []
    for node in nodes:
        for alias in node.aliases:
            pin = pinned(alias)
            if pin is not None:
                report.decided_by_person += 1
                # Personal data is the column's tag, not the person's
                # decision: a spelling pinned before its column was tagged
                # is withheld and unembedded from then on.
                if pin.key == alias.key and pin.pii == node.personal:
                    rows.append(pin)
                    continue
                moved = replace(
                    pin,
                    source=alias.ref.source,
                    source_version=alias.ref.source_version,
                    pii=node.personal,
                    embedding=None,
                )
                rows.append(moved)
                changed.append(moved)
                continue
            method, value = method_of[alias.key]
            row = AliasRow(
                source=alias.ref.source,
                source_version=alias.ref.source_version,
                column_name=alias.ref.column,
                raw_value=alias.raw,
                database_name=alias.ref.database,
                schema_name=alias.ref.schema,
                table_name=alias.ref.table,
                entity_type=entity_type,
                canonical_id=entity_of[alias.key],
                canonical_name=names[entity_of[alias.key]],
                normalized_value=node.name.normalised,
                method=method,
                score=value,
                pii=node.personal,
                src=PROVENANCE[method],
                decided_at=decided_at,
                decided_by=decided_by,
            )
            before = stored.get(alias.key)
            if before is not None and before.same_content(row):
                rows.append(before)
                continue
            rows.append(row)
            changed.append(row)

    vectors.fill([row.normalized_value for row in changed if not row.pii])
    embedded = [
        row if row.pii else replace(row, embedding=vectors.get(row.normalized_value))
        for row in changed
    ]
    by_key = {row.key: row for row in embedded}
    rows = [by_key.get(row.key, row) for row in rows]
    report.clusters = len({row.canonical_id for row in rows})
    return Resolution(rows=rows, changed=embedded, report=report)


def _names(
    nodes: Sequence[_Node],
    entity_of: Mapping[AliasKey, str],
    previous: Sequence[AliasRow],
) -> dict[str, str]:
    """The name of each entity: a person's latest, else the most frequent
    spelling, then the shorter, then the alphabetically first."""
    given: dict[str, AliasRow] = {}
    for row in previous:
        if row.method != METHOD_PERSON or not row.canonical_name:
            continue
        known = given.get(row.canonical_id)
        if known is None or row.decided_at > known.decided_at:
            given[row.canonical_id] = row
    counts: dict[str, Counter[str]] = defaultdict(Counter)
    for node in nodes:
        for alias in node.aliases:
            counts[entity_of[alias.key]][alias.raw] += alias.count
    names: dict[str, str] = {}
    for entity, spellings in counts.items():
        if entity in given:
            names[entity] = given[entity].canonical_name
            continue
        names[entity] = min(spellings, key=lambda raw: (-spellings[raw], len(raw), raw))
    return names
