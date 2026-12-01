# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Global search across the catalog and semantic labels, on relate.

One query, ten labels, one ranked list; the RonDB module this replaced, in the
history at the parent of the move, is the specification and its docstrings
give the reasons. In short:

* **A substring match.** A hit has every token in its lowered name, or, when
  descriptions are searched, every token in its lowered description; never
  some of each. Nothing indexes a substring, so a search reads every node of
  the labels it asks for.
* **Synonyms match whole words.** A Term is also a hit when one of its
  synonyms holds every synonym token as a whole word.
* **What is shown is what has a page.** A Term is a hit only when it is
  ``semantic`` and a Table represents it; an attribute only when it is a
  property of such a Term.
* **The filters.** Object types (``View`` is a Table whose ``table_type`` is a
  view's), tags (any of the tag ids, or, with *include_untagged*, no tag at
  all; a label that cannot carry a tag is untagged), and data (database and
  schema ids: Tables and Columns under them, nothing else).

Three reads run the same match: the list (:func:`fetch_global_search`, capped
and ranked), the count (:func:`count_global_search`) and the match a rule
replays (:func:`matching_ids`, uncapped and unranked). Nothing here filters by
zone, as on RonDB.

:func:`matching_ids` is the contract that replaced the RonDB module's
``matching_id_selects``, which returned unexecuted SQL statements (plan D18).

Where it differs from RonDB: lowering and ``CONTAINS`` are relate's Unicode
rules, where MySQL's ``LOWER`` and ``LIKE`` under ``utf8mb4_bin`` differed for
a few characters (``test_search_named_cases`` pins the ones that agree and the
one that does not).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from auto_ontology.catalog.constants import Labels, TableTypes
from auto_ontology.semantic.constants import (
    LABEL_COLUMN_ATTRIBUTE,
    LABEL_PQL_ANALYSIS,
    LABEL_SQL_ATTRIBUTE,
    LABEL_TERM,
    SEMANTIC_SOURCE,
)
from auto_ontology.store import cypher

#: The most hits one list call returns. The count is uncapped.
LIST_LIMIT = 200

#: A Table whose ``table_type`` is a view's: a filter key and a count bucket,
#: not a label.
SEARCH_TYPE_VIEW = "View"

#: A tag as a hit in its own right.
LABEL_TAG = "Tag"

#: Every label searched, in the order the UI tabs them.
_SEARCH_LABELS = (
    Labels.DB,
    Labels.SCHEMA,
    Labels.TABLE,
    Labels.COLUMN,
    Labels.CUSTOM_ANALYSIS,
    LABEL_TERM,
    LABEL_COLUMN_ATTRIBUTE,
    LABEL_SQL_ATTRIBUTE,
    LABEL_PQL_ANALYSIS,
    LABEL_TAG,
)

SEARCH_OBJECT_TYPES = (*_SEARCH_LABELS, SEARCH_TYPE_VIEW)

#: Labels with no description: a search of descriptions reads only the name.
_LABELS_WITHOUT_DESCRIPTION = frozenset({LABEL_TAG})

_VIEW_TYPES = (TableTypes.VIEW, TableTypes.MATERIALIZED_VIEW)

#: Labels that can carry a ``TAGGED`` relationship.
_TAGGABLE = frozenset(
    {
        LABEL_TERM,
        Labels.TABLE,
        Labels.COLUMN,
        LABEL_COLUMN_ATTRIBUTE,
        LABEL_SQL_ATTRIBUTE,
    }
)

#: Labels that live under a schema, which the data filter keeps.
_UNDER_A_SCHEMA = frozenset({Labels.TABLE, Labels.COLUMN})

_ATTRIBUTES = frozenset({LABEL_COLUMN_ATTRIBUTE, LABEL_SQL_ATTRIBUTE})

# Punctuation that separates tokens. `_` is absent: it belongs to identifiers.
_SEPARATORS = (
    "-",
    "\\",
    "/",
    "#",
    "%",
    "*",
    ",",
    '"',
    "$",
    "&",
    "?",
    "!",
    "@",
    "^",
    "<",
    ">",
    "|",
    "+",
    ":",
    ";",
    "~",
    "(",
    ")",
    "{",
    "}",
    "[",
    "]",
)

_WORD_RE = re.compile(r"[a-z0-9]+")


def is_view_table_type(table_type: str | None) -> bool:
    """True when a table's ``table_type`` should surface as a view."""
    return (table_type or "").lower() in {item.lower() for item in _VIEW_TYPES}


def search_object_type(label: str | None, table_type: str | None = None) -> str | None:
    """Map a label (plus optional ``table_type``) to a search type key: the
    label, except ``View`` for a ``Table`` carrying a view ``table_type``."""
    if not label:
        return None
    if label == Labels.TABLE and is_view_table_type(table_type):
        return SEARCH_TYPE_VIEW
    return label


def filter_special_characters(input_string: str) -> str:
    """Replace token separators with spaces."""
    out = input_string
    for char in _SEPARATORS:
        if char in out:
            out = out.replace(char, " ")
    return out


def search_tokens(search_term: str) -> list[str]:
    """The tokens a hit must contain, all of them, lowercased; ``[]`` when
    nothing searchable survives, which every read takes as "match nothing"."""
    cleaned = filter_special_characters(search_term).lower()
    return cleaned.split()


def synonym_word_tokens(search_term: str) -> list[str]:
    """Alphanumeric tokens for whole-word ``Term.synonyms`` matching."""
    cleaned = filter_special_characters(search_term).lower()
    return _WORD_RE.findall(cleaned)


def synonym_matches_tokens(synonym: str, tokens: list[str]) -> bool:
    """True when every token appears as a whole word in *synonym*: the Python
    twin of the match the store runs, for the service to choose which synonyms
    to show."""
    if not tokens:
        return False
    text = synonym.lower()
    return all(
        re.search(rf"(^|[^a-z0-9]){re.escape(tok)}([^a-z0-9]|$)", text) is not None
        for tok in tokens
    )


@dataclass(frozen=True)
class _Search:
    """One query, as every read takes it."""

    tokens: list[str]
    object_types: set[str]
    include_description: bool
    synonym_tokens: list[str]
    tag_ids: list[str]
    include_untagged: bool
    data_ids: list[str]

    def rules_out(self, label: str) -> bool:
        """Whether a filter leaves *label* nothing to match: a tag filter
        without ``(blanks)`` for a label that cannot carry a tag, or a data
        filter for one that does not live under a schema."""
        if self.tag_ids and not self.include_untagged and label not in _TAGGABLE:
            return True
        return bool(self.data_ids) and label not in _UNDER_A_SCHEMA

    def parameters(self) -> dict[str, Any]:
        return {
            "tokens": self.tokens,
            # Tokens are [a-z0-9]+, so a pattern needs no escaping. A full
            # match: the token at the start or after a non-alphanumeric, and
            # at the end or before one.
            "synonym_patterns": [
                f"(?s)(.*[^a-z0-9])?{token}([^a-z0-9].*)?"
                for token in self.synonym_tokens
            ],
            "tag_ids": self.tag_ids,
            "view_types": [item.lower() for item in _VIEW_TYPES],
            "schema_ids": _schemas_under(self.data_ids) if self.data_ids else [],
        }


def _search(
    tokens: list[str],
    object_types: set[str],
    include_description: bool,
    synonym_tokens: list[str] | None,
    tag_ids: list[str] | None,
    include_untagged: bool,
    data_ids: list[str] | None,
) -> _Search:
    return _Search(
        list(tokens),
        set(object_types),
        include_description,
        list(synonym_tokens or []),
        list(tag_ids or []),
        include_untagged,
        list(data_ids or []),
    )


def _schemas_under(data_ids: list[str]) -> list[str]:
    """The ids of the schemas among *data_ids* and of the schemas of the
    databases among them."""
    rows = cypher.read(
        "UNWIND $data AS id MATCH (s:Schema {id: id}) RETURN s.id AS id", data=data_ids
    )
    rows += cypher.read(
        "UNWIND $data AS id MATCH (d:Database {id: id})\n"
        "MATCH (d)-[:CONTAINS]->(s:Schema) RETURN s.id AS id",
        data=data_ids,
    )
    return sorted({row["id"] for row in rows})


def _contains_all(expression: str) -> str:
    return f"all(token IN $tokens WHERE toLower({expression}) CONTAINS token)"


# The far end of a relationship is left without its label where the type
# implies it: relate 1.4.0 plans a labelled end inside EXISTS as a scan of the
# label for every row. On 50,000 columns a tag filter took 680 ms so, 360 ms
# without the label, and 0.6 ms read from the tags (:func:`_branch`).

#: A Term with a synonym holding every synonym token as a whole word.
_SYNONYM_MATCH = (
    "any(synonym IN coalesce(n.synonyms, []) WHERE "
    "all(pattern IN $synonym_patterns WHERE toLower(synonym) =~ pattern))"
)
_TERM_VISIBLE = (
    f"n.source = '{SEMANTIC_SOURCE}' AND EXISTS {{ MATCH ()-[:REPRESENTS]->(n) }}"
)
_ATTRIBUTE_VISIBLE = (
    "EXISTS { MATCH (n)-[:PROPERTY_OF]->(m)\n"
    f"  WHERE m.source = '{SEMANTIC_SOURCE}'\n"
    "  AND EXISTS { MATCH ()-[:REPRESENTS]->(m) } }"
)
_TAGGED = "any(tag_id IN [(n)-[:TAGGED]->(g) | g.id] WHERE tag_id IN $tag_ids)"
_UNTAGGED = "NOT EXISTS { MATCH (n)-[:TAGGED]->() }"
_IS_VIEW = "toLower(coalesce(n.table_type, '')) IN $view_types"
_TERM_CERTIFIED = (
    "CASE WHEN coalesce(n.name_certified, false)"
    " AND coalesce(n.description_certified, false) THEN 'certified'"
    " WHEN coalesce(n.name_certified, false)"
    " OR coalesce(n.description_certified, false) THEN 'partial'"
    " ELSE 'pending' END"
)


def _text_match(label: str, search: _Search) -> str:
    """Every token in the name, or, when asked, every token in the
    description; null, as SQL's ``LIKE`` was, where a missing description
    decides it."""
    match = _contains_all("n.name")
    if not search.include_description or label in _LABELS_WITHOUT_DESCRIPTION:
        return match
    return f"({match} OR {_contains_all('n.description')})"


@dataclass(frozen=True)
class _Branch:
    """One label's part of a search: where the statement starts reading, the
    conditions on its nodes ``n``, and a clause after them."""

    label: str
    start: str
    conditions: list[str]
    after: str = ""

    def matching(self) -> str:
        return f"{self.start}WHERE {' AND '.join(self.conditions)}\n{self.after}"


def _branch(label: str, conditions: list[str], search: _Search) -> _Branch:
    """*label*'s branch with the tag and data filters, read from the fewest
    nodes: the tags' labels when only tags filter, the schemas' tables and
    columns under a data filter, else every node of the label."""
    tags_only = bool(search.tag_ids) and not search.include_untagged
    taggable = label in _TAGGABLE
    if taggable and search.tag_ids and search.include_untagged:
        conditions = [*conditions, f"({_TAGGED} OR {_UNTAGGED})"]
    elif taggable and search.include_untagged:
        conditions = [*conditions, _UNTAGGED]
    if taggable and tags_only:
        start = (
            "UNWIND $tag_ids AS tag_id\n"
            "MATCH (g:Tag {id: tag_id})\n"
            f"MATCH (n:{label})-[:TAGGED]->(g)\n"
            "WITH DISTINCT n\n"
        )
        if not search.data_ids:
            return _Branch(label, start, conditions)
        if label == Labels.TABLE:
            return _Branch(label, start, [*conditions, "n.schema_id IN $schema_ids"])
        return _Branch(
            label,
            start,
            conditions,
            "MATCH (t:Table)-[:CONTAINS]->(n)\nWHERE t.schema_id IN $schema_ids\n",
        )
    if search.data_ids:
        schemas = "UNWIND $schema_ids AS schema_id\nMATCH (s:Schema {id: schema_id})\n"
        if label == Labels.TABLE:
            return _Branch(
                label, schemas + "MATCH (s)-[:CONTAINS]->(n:Table)\n", conditions
            )
        return _Branch(
            label,
            schemas
            + "MATCH (s)-[:CONTAINS]->(t:Table)\nMATCH (t)-[:CONTAINS]->(n:Column)\n",
            conditions,
        )
    return _Branch(label, f"MATCH (n:{label})\n", conditions)


def _views(search: _Search) -> list[str]:
    """Which of the Table and View tabs the Table nodes serve."""
    wants_table = Labels.TABLE in search.object_types
    wants_view = SEARCH_TYPE_VIEW in search.object_types
    if wants_table and wants_view:
        return []
    return [_IS_VIEW if wants_view else f"NOT ({_IS_VIEW})"]


def _branches(search: _Search, *, aliases_folded: bool) -> list[_Branch]:
    """The branch of each label the search reads, in the order of the SQL
    union: every label but Table, then Table for both tabs.

    With *aliases_folded* a Term matched only by a synonym is a hit of the
    Term branch, as the count and the replay read it; without, the list reads
    those Terms apart (:func:`_alias_branch`).
    """
    if not search.tokens or not search.object_types:
        return []
    found: list[_Branch] = []
    for label in _SEARCH_LABELS:
        if label == Labels.TABLE or label not in search.object_types:
            continue
        if search.rules_out(label):
            continue
        match = _text_match(label, search)
        conditions = [match]
        if label == LABEL_TERM:
            if aliases_folded and search.synonym_tokens:
                conditions = [f"(coalesce({match}, false) OR {_SYNONYM_MATCH})"]
            conditions.insert(0, _TERM_VISIBLE)
        elif label in _ATTRIBUTES:
            conditions.insert(0, _ATTRIBUTE_VISIBLE)
        found.append(_branch(label, conditions, search))
    wanted = {Labels.TABLE, SEARCH_TYPE_VIEW} & search.object_types
    if wanted and not search.rules_out(Labels.TABLE):
        conditions = [_text_match(Labels.TABLE, search), *_views(search)]
        found.append(_branch(Labels.TABLE, conditions, search))
    return found


def _alias_branch(search: _Search) -> _Branch | None:
    """The visible Terms reached only by a synonym, or ``None`` when the list
    has no such branch: Terms not asked for, no synonym tokens, or a data
    filter, under which no Term lives."""
    if (
        not search.tokens
        or LABEL_TERM not in search.object_types
        or not search.synonym_tokens
        or bool(search.data_ids)
    ):
        return None
    match = _text_match(LABEL_TERM, search)
    return _branch(
        LABEL_TERM,
        [_TERM_VISIBLE, _SYNONYM_MATCH, f"NOT coalesce({match}, false)"],
        search,
    )


def _ranked(branch: _Branch, search: _Search) -> str:
    """The statement reading *branch*'s hits as ``id``, ``bucket`` and
    ``rank_name``, best first: a name holding every token, then a synonym
    hit, then the rest; then the shorter lowered name, the lowered name in
    code point order, and the id.

    Only the keys go through the sort; :func:`_details` reads the rest of the
    rows kept.
    """
    synonym_hit = (
        _SYNONYM_MATCH
        if branch.label == LABEL_TERM and search.synonym_tokens
        else "null"
    )
    return (
        branch.matching()
        + "WITH n.id AS id,\n"
        + f"  CASE WHEN {_contains_all('n.name')} THEN 0\n"
        + f"    WHEN coalesce({synonym_hit}, false) THEN 1 ELSE 2 END AS bucket,\n"
        + "  toLower(coalesce(n.name, '')) AS rank_name\n"
        + "RETURN id, bucket, rank_name\n"
        + "ORDER BY bucket, size(rank_name), rank_name, id\n"
    )


def _details(label: str) -> str:
    """The rows of *label*'s hits by ``id`` from ``$rows``."""
    term = label == LABEL_TERM
    described = label not in _LABELS_WITHOUT_DESCRIPTION
    return (
        "UNWIND $rows AS id\n"
        f"MATCH (n:{label} {{id: id}})\n"
        "RETURN n.id AS id, n.name AS name,\n"
        f"  {'n.description' if described else 'null'} AS description,\n"
        f"  {'n.table_type' if label == Labels.TABLE else 'null'} AS table_type,\n"
        f"  {_TERM_CERTIFIED if term else 'null'} AS certified,\n"
        f"  {'coalesce(n.certified, false)' if label in _ATTRIBUTES else 'null'}"
        " AS certified_flag,\n"
        f"  {'n.synonyms' if term else 'null'} AS synonyms"
    )


def _rank(row: dict[str, Any]) -> tuple[int, int, str, str]:
    """The order :func:`_ranked` returns, across labels."""
    return (row["bucket"], len(row["rank_name"]), row["rank_name"], row["id"])


def _crumb(row: dict[str, Any], prefix: str, label: str) -> dict[str, Any] | None:
    """One breadcrumb hop, or ``None`` when it has no name."""
    name = row.get(f"{prefix}_name")
    if not name:
        return None
    return {"id": row.get(f"{prefix}_id"), "name": name, "type": label}


#: The ancestors of a Column, Table and Schema hit, by ``id`` from ``$rows``,
#: with the crumb prefixes they return, outermost first.
_CATALOG_CRUMBS = {
    Labels.COLUMN: (
        "UNWIND $rows AS id\n"
        "MATCH (c:Column {id: id})\n"
        "MATCH (t:Table)-[:CONTAINS]->(c)\n"
        "MATCH (s:Schema)-[:CONTAINS]->(t)\n"
        "MATCH (d:Database)-[:CONTAINS]->(s)\n"
        "RETURN id, d.id AS db_id, d.name AS db_name, s.id AS schema_id,\n"
        "  s.name AS schema_name, t.id AS table_id, t.name AS table_name",
        (("db", Labels.DB), ("schema", Labels.SCHEMA), ("table", Labels.TABLE)),
    ),
    Labels.TABLE: (
        "UNWIND $rows AS id\n"
        "MATCH (t:Table {id: id})\n"
        "MATCH (s:Schema)-[:CONTAINS]->(t)\n"
        "MATCH (d:Database)-[:CONTAINS]->(s)\n"
        "RETURN id, d.id AS db_id, d.name AS db_name, s.id AS schema_id,\n"
        "  s.name AS schema_name",
        (("db", Labels.DB), ("schema", Labels.SCHEMA)),
    ),
    Labels.SCHEMA: (
        "UNWIND $rows AS id\n"
        "MATCH (s:Schema {id: id})\n"
        "MATCH (d:Database)-[:CONTAINS]->(s)\n"
        "RETURN id, d.id AS db_id, d.name AS db_name",
        (("db", Labels.DB),),
    ),
}


def _breadcrumbs(ids_by_label: dict[str, list[str]]) -> dict[str, list[dict]]:
    """``{id: crumbs}`` for the Column, Table, Schema and attribute hits.

    An attribute's crumb is the visible Term it is a property of, the
    lowest-id one should there be several. A hit whose chain is incomplete
    has no entry.
    """
    out: dict[str, list[dict]] = {}
    for label, (statement, hops) in _CATALOG_CRUMBS.items():
        for row in cypher.read_rows(statement, ids_by_label.get(label, [])):
            out[row["id"]] = [
                crumb
                for crumb in (_crumb(row, prefix, kind) for prefix, kind in hops)
                if crumb is not None
            ]
    for label in (LABEL_COLUMN_ATTRIBUTE, LABEL_SQL_ATTRIBUTE):
        for row in cypher.read_rows(
            "UNWIND $rows AS id\n"
            f"MATCH (a:{label} {{id: id}})\n"
            "MATCH (a)-[:PROPERTY_OF]->(m:Term)\n"
            f"WHERE m.source = '{SEMANTIC_SOURCE}'\n"
            "  AND EXISTS { MATCH (:Table)-[:REPRESENTS]->(m) }\n"
            "RETURN id, m.id AS term_id, m.name AS term_name\n"
            "ORDER BY id, term_id",
            ids_by_label.get(label, []),
        ):
            if row["id"] in out:
                continue
            crumb = _crumb(row, "term", LABEL_TERM)
            out[row["id"]] = [crumb] if crumb is not None else []
    return out


def _with_breadcrumbs(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The API's hits: each row's ancestors attached and its certification in
    one field, the Term's three states or an attribute's flag."""
    ids_by_label: dict[str, list[str]] = {}
    for row in rows:
        ids_by_label.setdefault(row["label"], []).append(row["id"])
    crumbs = _breadcrumbs(ids_by_label)
    out: list[dict[str, Any]] = []
    for row in rows:
        certified = row["certified"]
        if certified is None:
            certified = row["certified_flag"]
        out.append(
            {
                "id": row["id"],
                "name": row["name"],
                "description": row["description"],
                "label": row["label"],
                "table_type": row["table_type"],
                "certified": certified,
                "breadcrumbs": crumbs.get(row["id"], []),
                "synonyms": row["synonyms"] or [],
            }
        )
    return out


def _labelled(rows: list[dict[str, Any]], label: str) -> list[dict[str, Any]]:
    return [{**row, "label": label} for row in rows]


def fetch_global_search(
    tokens: list[str],
    object_types: set[str],
    *,
    include_description: bool,
    synonym_tokens: list[str] | None = None,
    tag_ids: list[str] | None = None,
    include_untagged: bool = False,
    data_ids: list[str] | None = None,
    limit: int = LIST_LIMIT,
    synonym_limit: int | None = None,
) -> list[dict[str, Any]]:
    """The hits for *tokens*, best first and at most *limit* of them, then
    the Terms reached only by a synonym.

    Each hit is ``id``, ``name``, ``description``, ``label``,
    ``table_type``, ``certified``, ``breadcrumbs`` and ``synonyms``. The first
    part is ranked by a name holding every token, then a synonym hit, then the
    rest; then the shorter lowered name, the lowered name in code point order
    and the id. The Terms reached only by a synonym follow, at most
    *synonym_limit* of them in the same order when it is given, else all of
    them; each id appears once. ``[]`` for no tokens or no object types.
    """
    search = _search(
        tokens,
        object_types,
        include_description,
        synonym_tokens,
        tag_ids,
        include_untagged,
        data_ids,
    )
    branches = _branches(search, aliases_folded=False)
    if not branches:
        return []
    parameters = search.parameters()
    ranked: list[dict[str, Any]] = []
    for branch in branches:
        ranked += _labelled(
            cypher.read(
                _ranked(branch, search) + "LIMIT $limit",
                limit=limit,
                **parameters,
            ),
            branch.label,
        )
    ranked = sorted(ranked, key=_rank)[:limit]

    aliases = _alias_branch(search)
    if aliases is not None:
        statement = _ranked(aliases, search)
        if synonym_limit is None:
            found = cypher.read(statement, **parameters)
        else:
            found = cypher.read(
                statement + "LIMIT $limit", limit=synonym_limit, **parameters
            )
        ranked += _labelled(found, LABEL_TERM)

    seen: set[str] = set()
    unique = [row for row in ranked if not (row["id"] in seen or seen.add(row["id"]))]
    by_label: dict[str, list[str]] = {}
    for row in unique:
        by_label.setdefault(row["label"], []).append(row["id"])
    details = {
        row["id"]: row
        for label, ids in by_label.items()
        for row in cypher.read_rows(_details(label), ids)
    }
    return _with_breadcrumbs(
        [
            {**details[row["id"]], "label": row["label"]}
            for row in unique
            if row["id"] in details
        ]
    )


def count_global_search(
    tokens: list[str],
    object_types: set[str],
    *,
    include_description: bool,
    synonym_tokens: list[str] | None = None,
    tag_ids: list[str] | None = None,
    include_untagged: bool = False,
    data_ids: list[str] | None = None,
) -> dict[str, int]:
    """Hits by search type, uncapped: what :func:`fetch_global_search` would
    return without its caps, a Term reached only by a synonym included.

    A Table counts under ``View`` when its ``table_type`` is a view's. A type
    with no hit is absent. ``{}`` for no tokens or no object types.
    """
    search = _search(
        tokens,
        object_types,
        include_description,
        synonym_tokens,
        tag_ids,
        include_untagged,
        data_ids,
    )
    branches = _branches(search, aliases_folded=True)
    if not branches:
        return {}
    parameters = search.parameters()
    out: dict[str, int] = {}
    for branch in branches:
        table_type = "n.table_type" if branch.label == Labels.TABLE else "null"
        rows = cypher.read(
            branch.matching() + f"RETURN {table_type} AS table_type, count(n) AS hits",
            **parameters,
        )
        for row in rows:
            key = search_object_type(branch.label, row["table_type"])
            if key and row["hits"]:
                out[key] = out.get(key, 0) + int(row["hits"])
    return out


def matching_ids(
    tokens: list[str],
    object_types: set[str],
    *,
    include_description: bool,
    synonym_tokens: list[str] | None = None,
    tag_ids: list[str] | None = None,
    include_untagged: bool = False,
    data_ids: list[str] | None = None,
) -> dict[str, set[str]]:
    """What a rule's search matches now: ``{label: ids}``, uncapped and
    unranked, the hits :func:`count_global_search` counts.

    One key per label the search reads, a label that matched nothing
    included with an empty set; a View is a Table and is under ``Table``.
    Database, Schema and the analysis labels are keys too, for the caller to
    drop. ``{}`` for no tokens or no object types, which a rule replay reads
    as "matches nothing".
    """
    search = _search(
        tokens,
        object_types,
        include_description,
        synonym_tokens,
        tag_ids,
        include_untagged,
        data_ids,
    )
    branches = _branches(search, aliases_folded=True)
    if not branches:
        return {}
    parameters = search.parameters()
    return {
        branch.label: {
            row["id"]
            for row in cypher.read(
                branch.matching() + "RETURN n.id AS id", **parameters
            )
        }
        for branch in branches
    }
