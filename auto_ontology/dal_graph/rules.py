# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Rules: a saved global search, and the tags to apply to what it matches.

A rule is a ``Rule`` node, unique on its ``name_key`` as a tag is, with an
``APPLIES`` relationship to each tag it applies, carrying the ``position`` the
tag was picked in. A tag's name and dates are read through that relationship,
so a renamed tag reads back renamed on every rule applying it, and a deleted
tag leaves every rule that applied it.

The labels a rule applied are ``TAGGED`` relationships carrying its id. They
are found through the tags the rule applies, which every write of a rule's
labels holds to (:func:`auto_ontology.dal_graph.tags.attach_tags_by_rule`).
"""

from __future__ import annotations

from collections import Counter
from typing import Any

from auto_ontology.dal.types import new_id, utcnow
from auto_ontology.dal_graph.tags import (
    PII_TAG_NAME,
    _cascade_pii_off_columns,
    _name_taken,
    existing_tag_ids,
)
from auto_ontology.store import cypher, graph_schema
from auto_ontology.store.context import graph_transaction
from auto_ontology.store.graph_schema import RULE, TAG

_RULE = graph_schema.node(RULE)

#: The labels rule ``$rule_id`` applied, as ``t`` from ``n`` to ``g``.
_LABELS_OF_RULE = (
    "MATCH (rule:Rule {id: $rule_id})\n"
    "MATCH (rule)-[:APPLIES]->(g:Tag)\n"
    "MATCH (n)-[t:TAGGED]->(g)\n"
    "WHERE t.rule_id = $rule_id\n"
)


def _taken(name: str) -> ValueError:
    return ValueError(f"Rule with name {name!r} already exists")


def create_rule(
    *,
    name: str,
    search_term: str,
    text_match_option: str,
    filters: dict[str, Any],
    tags: list[str],
    created_by: str,
) -> str:
    """Store a rule applying the tag ids *tags*, in that order, and return its
    id. The rule and its tags are one statement.

    Raises ``ValueError`` for an empty *tags*, for a tag id given twice, and
    when another rule holds the name's key; and
    :class:`~auto_ontology.store.cypher.MissingNodeError` for a tag id that is
    not a tag. All before anything is written.
    """
    if not tags:
        raise ValueError("A rule must apply at least one tag")
    if _name_taken(name, label=RULE):
        raise _taken(name)
    repeated = [tag_id for tag_id, count in Counter(tags).items() if count > 1]
    if repeated:
        raise ValueError(f"Tag {repeated[0]!r} is applied twice by one rule")
    known = existing_tag_ids(tags)
    missing = [tag_id for tag_id in tags if tag_id not in known]
    if missing:
        raise cypher.MissingNodeError(f"no Tag {missing[0]!r}")

    rule_id = new_id()
    now = utcnow()
    cypher.write(
        "CREATE (r:Rule) SET r = $props SET r += $prov\n"
        "WITH r\n"
        "UNWIND $tags AS tag\n"
        "MATCH (g:Tag {id: tag.id})\n"
        "CREATE (r)-[a:APPLIES {position: tag.position}]->(g) SET a += $prov",
        props=_RULE.created(
            {
                "id": rule_id,
                "name": name,
                "search_term": search_term,
                "text_match_option": text_match_option,
                "filters": filters,
                "created_by": created_by,
                "created": now,
                "modified": now,
            }
        ),
        tags=[
            {"id": tag_id, "position": position} for position, tag_id in enumerate(tags)
        ],
    )
    return rule_id


def _tags_by_rule(rule_ids: list[str]) -> dict[str, list[dict[str, Any]]]:
    """``{rule_id: [{id, name}, ...]}`` in the order each rule's tags were
    picked; a rule applying none has an empty list."""
    tags: dict[str, list[dict[str, Any]]] = {rule_id: [] for rule_id in rule_ids}
    for row in cypher.read_rows(
        "UNWIND $rows AS rule_id\n"
        "MATCH (r:Rule {id: rule_id})\n"
        "MATCH (r)-[a:APPLIES]->(g:Tag)\n"
        "RETURN rule_id, g.id AS id, g.name AS name\n"
        "ORDER BY rule_id, a.position",
        dict.fromkeys(rule_ids),
    ):
        tags[row["rule_id"]].append({"id": row["id"], "name": row["name"]})
    return tags


def _matching(search: str | None) -> tuple[str, dict[str, Any]]:
    """The ``WHERE`` keeping the rules whose name, or the name of a tag they
    apply, contains *search*, ignoring case; nothing for a blank one."""
    if search is None or search.strip() == "":
        return "", {}
    return (
        "WHERE toLower(r.name) CONTAINS toLower($search)\n"
        "  OR EXISTS { MATCH (r)-[:APPLIES]->(g:Tag)\n"
        "    WHERE toLower(g.name) CONTAINS toLower($search) }\n",
        {"search": search.strip()},
    )


def list_rules(
    *, search: str | None = None, skip: int = 0, limit: int | None = None
) -> list[dict[str, Any]]:
    """One page of rules with their ``tags`` (:func:`_tags_by_rule`).

    Ordered by lowered name, then id; *limit* ``None`` reads to the end.
    *search* is as :func:`_matching` reads it, and :func:`count_rules` is the
    size of the whole match.
    """
    where, parameters = _matching(search)
    order, paging = cypher.page(["toLower(r.name)"], "r.id", skip=skip, limit=limit)
    rules = [
        _RULE.row(row["p"])
        for row in cypher.read(
            f"MATCH (r:Rule)\n{where}RETURN properties(r) AS p\n{order}",
            **parameters,
            **paging,
        )
    ]
    if not rules:
        return []
    tags = _tags_by_rule([rule["id"] for rule in rules])
    return [{**rule, "tags": tags[rule["id"]]} for rule in rules]


def count_rules(*, search: str | None = None) -> int:
    """The unpaged size of :func:`list_rules`, from the same filter."""
    where, parameters = _matching(search)
    rows = cypher.read(f"MATCH (r:Rule)\n{where}RETURN count(r) AS total", **parameters)
    return int(rows[0]["total"]) if rows else 0


def update_rule(
    *, rule_id: str, name: str, modified_by: str | None = None
) -> dict[str, Any] | None:
    """Rename a rule and return it with its tags; ``None`` for an unknown id.

    ``modified`` advances and ``modified_by`` is replaced on every rename,
    ``None`` included. Raises ``ValueError`` when another rule holds the
    name's key: the rule's own name, recased, is not taken.
    """
    if _name_taken(name, exclude_id=rule_id, label=RULE):
        raise _taken(name)
    rows = cypher.write(
        "MATCH (r:Rule {id: $id})\n"
        + cypher.changing("r", "SET r += $values")
        + "\nRETURN properties(r) AS p",
        id=rule_id,
        values=_RULE.stored(
            {"name": name, "modified": utcnow(), "modified_by": modified_by}
        ),
    )
    if not rows:
        return None
    return {**_RULE.row(rows[0]["p"]), "tags": _tags_by_rule([rule_id])[rule_id]}


def _delete_tags_left_labelling_nothing(tag_ids: list[str]) -> None:
    """Delete whichever of *tag_ids* no object carries and no rule applies,
    but never the ``PII`` tag, which ingestion finds by name."""
    rows = cypher.read_rows(
        "UNWIND $rows AS id\n"
        "MATCH (g:Tag {id: id})\n"
        "WHERE g.name_key <> $pii\n"
        "  AND NOT EXISTS { (g)<-[:TAGGED]-() }\n"
        "  AND NOT EXISTS { (g)<-[:APPLIES]-() }\n"
        "RETURN g.id AS id",
        tag_ids,
        pii=PII_TAG_NAME.lower(),
    )
    cypher.delete_nodes(TAG, [row["id"] for row in rows])


def delete_rule(rule_id: str, *, keep_tags: bool = False) -> bool:
    """Delete one rule; ``False`` when there is none with that id.

    The labels the rule applied go with it, and so does ``PII`` that columns
    it labelled had carried onto their attributes; then each tag it applied
    that no object carries and no other rule applies is deleted, ``PII``
    excepted. Labels applied by hand stay.

    With *keep_tags* the labels stay instead, handed to the rule's author:
    ``tagged_by`` becomes the rule's ``created_by`` and the ``rule_id`` goes,
    and no tag is deleted. One unit either way.
    """
    with graph_transaction():
        if keep_tags:
            cypher.write(
                _LABELS_OF_RULE
                + cypher.changing(
                    "t", "SET t.rule_id = null, t.tagged_by = rule.created_by"
                ),
                rule_id=rule_id,
            )
            return cypher.delete_nodes(RULE, [rule_id]) > 0

        applied = [
            row["id"]
            for row in cypher.read(
                "MATCH (rule:Rule {id: $rule_id})\n"
                "MATCH (rule)-[:APPLIES]->(g:Tag)\n"
                "RETURN g.id AS id",
                rule_id=rule_id,
            )
        ]
        labelled_columns = cypher.read(
            _LABELS_OF_RULE + "WITH n, g WHERE n:Column\n"
            "RETURN g.id AS tag_id, n.id AS column_id",
            rule_id=rule_id,
        )
        # Before the rule: its labels are found through its APPLIES.
        cypher.write(_LABELS_OF_RULE + "DELETE t", rule_id=rule_id)
        deleted = cypher.delete_nodes(RULE, [rule_id]) > 0
        if deleted:
            _cascade_pii_off_columns(labelled_columns)
            if applied:
                _delete_tags_left_labelling_nothing(applied)
        return deleted
