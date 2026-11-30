# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tag CRUD, and the objects a tag labels.

A label is a ``TAGGED`` relationship from the labelled node to its ``Tag``,
carrying ``tagged`` (when), ``tagged_by`` (the account that applied it) and
``rule_id`` (the rule that applied it instead). There is at most one per
object and tag: a second attach is absorbed, and whichever source labelled
the object first keeps the label.

A tag name is unique on ``name_key``, its lowered name with surrounding spaces
trimmed (:func:`auto_ontology.store.graph_schema.name_key`). A search is a
case-insensitive substring of the name in which ``%`` and ``_`` are plain
characters, where SQL's ``LIKE`` took them as wildcards.

A write a rule makes is stamped :attr:`~auto_ontology.store.provenance.Source.RULE`
with the rule's id. Every other write takes its source from the caller's
binding and :func:`~auto_ontology.store.provenance.source` block: the PII
classifier names itself there as a model.

A rule is replayed on ingest by :func:`remove_labels_no_longer_matched` and
:func:`apply_labels_now_matched`, which take the ids its search matches now
(:func:`auto_ontology.dal_graph.search.matching_ids`).
"""

from __future__ import annotations

import contextlib
from collections.abc import Iterable, Iterator
from typing import Any

from auto_ontology.dal.types import utcnow
from auto_ontology.store import cypher, graph_schema, provenance
from auto_ontology.store.context import graph_transaction
from auto_ontology.store.graph_schema import TAG

#: The tag automatic PII detection attaches. Ingestion finds it by name, so it
#: may be neither deleted nor renamed.
PII_TAG_NAME = "PII"


def is_protected_tag(tag: dict[str, Any]) -> bool:
    """Whether *tag* is system-managed and must keep its name and existence."""
    return str(tag["name"]).strip().lower() == PII_TAG_NAME.lower()


#: ``type`` on a tagged item: which of the five things the label points at.
TARGET_TERM = "term"
TARGET_TABLE = "table"
TARGET_COLUMN = "column"
TARGET_COLUMN_ATTRIBUTE = "column_attribute"
TARGET_SQL_ATTRIBUTE = "sql_attribute"

#: The label of the node each kind names.
_TARGET_LABELS: dict[str, str] = {
    TARGET_TERM: "Term",
    TARGET_TABLE: "Table",
    TARGET_COLUMN: "Column",
    TARGET_COLUMN_ATTRIBUTE: "ColumnAttribute",
    TARGET_SQL_ATTRIBUTE: "SqlAttribute",
}

#: The kinds that are a property of a Term, and taggable only as one.
_ATTRIBUTE_KINDS = frozenset({TARGET_COLUMN_ATTRIBUTE, TARGET_SQL_ATTRIBUTE})

_TAG = graph_schema.node(TAG)

Row = dict[str, Any]


def _target_label(kind: str) -> str:
    """The label *kind* names. Raises ``ValueError`` for a kind that is none
    of the five: a caller's mistake, not a missing object."""
    try:
        return _TARGET_LABELS[kind]
    except KeyError:
        known = ", ".join(sorted(_TARGET_LABELS))
        raise ValueError(
            f"Unknown tag target {kind!r}; expected one of {known}"
        ) from None


def _name_taken(name: str, *, exclude_id: str | None = None, label: str = TAG) -> bool:
    """Whether a *label* node other than *exclude_id* already holds the key of
    *name*.

    Two keys are asked for: the name stripped of all whitespace, as the SQL
    looked it up, and stripped of spaces only, as its unique key held it.
    """
    rows = cypher.read(
        "UNWIND $keys AS key\n"
        f"MATCH (n:{label} {{name_key: key}})\n"
        "WHERE $exclude IS NULL OR n.id <> $exclude\n"
        "RETURN n.id AS id LIMIT 1",
        keys=sorted({name.strip().lower(), graph_schema.name_key(name)}),
        exclude=exclude_id,
    )
    return bool(rows)


def _search(variable: str, search: str | None) -> tuple[str, Row]:
    """The ``WHERE`` of a name search on *variable*, and its parameters;
    nothing for no search or a blank one."""
    if search is None or search.strip() == "":
        return "", {}
    return (
        f"WHERE toLower({variable}.name) CONTAINS toLower($search)\n",
        {"search": search.strip()},
    )


def list_tags(
    *, search: str | None = None, skip: int = 0, limit: int | None = None
) -> list[dict[str, Any]]:
    """One page of tags whose name contains *search*, ignoring case.

    Ordered by lowered name, then id. *limit* ``None`` reads to the end;
    :func:`count_tags` is the size of the whole match.
    """
    where, parameters = _search("g", search)
    order, paging = cypher.page(["toLower(g.name)"], "g.id", skip=skip, limit=limit)
    rows = cypher.read(
        f"MATCH (g:Tag)\n{where}RETURN properties(g) AS p\n{order}",
        **parameters,
        **paging,
    )
    return [_TAG.row(row["p"]) for row in rows]


def count_tags(*, search: str | None = None) -> int:
    """The unpaged size of :func:`list_tags`, from the same filter."""
    where, parameters = _search("g", search)
    rows = cypher.read(f"MATCH (g:Tag)\n{where}RETURN count(g) AS total", **parameters)
    return int(rows[0]["total"]) if rows else 0


def get_tag(tag_id: str) -> dict[str, Any] | None:
    """One tag by id, in the shape the list returns, or ``None``."""
    rows = cypher.read("MATCH (g:Tag {id: $id}) RETURN properties(g) AS p", id=tag_id)
    return _TAG.row(rows[0]["p"]) if rows else None


def get_tag_by_name(name: str) -> dict[str, Any] | None:
    """One tag by its case-insensitive, trimmed name, or ``None``."""
    rows = cypher.read(
        "MATCH (g:Tag {name_key: $key}) RETURN properties(g) AS p",
        key=name.strip().lower(),
    )
    return _TAG.row(rows[0]["p"]) if rows else None


def _new_tag(name: str, created_by: str | None) -> dict[str, Any]:
    now = utcnow()
    tag_id = cypher.merge_node(
        _TAG,
        {"name": name, "created_by": created_by, "created": now, "modified": now},
    )
    created = get_tag(tag_id)
    assert created is not None
    return created


def get_or_create_tag(*, name: str, created_by: str | None = None) -> dict[str, Any]:
    """The tag named *name*, trimmed, created when there is none.

    The lookup and the create are a read and a ``MERGE`` on the name key, so
    a tag that exists is returned without a write.
    """
    normalized_name = name.strip()
    existing = get_tag_by_name(normalized_name)
    if existing is not None:
        return existing
    return _new_tag(normalized_name, created_by)


def existing_tag_ids(tag_ids: list[str]) -> set[str]:
    """Which of *tag_ids* name a tag. An empty list reads nothing."""
    if not tag_ids:
        return set()
    rows = cypher.read_rows(
        "UNWIND $rows AS id MATCH (g:Tag {id: id}) RETURN g.id AS id", tag_ids
    )
    return {row["id"] for row in rows}


#: Every label on tag ``$tag_id``, one row per object of the five kinds as
#: ``n``, ``r`` and its ``type``, which the page and its total both read.
#: Where each object sits is resolved for the page only (:func:`_places`): a
#: Table and a Column always have their ``CONTAINS`` chain, as the foreign
#: keys under them gave RonDB.
_ALL_TARGETS = (
    "MATCH (g:Tag {id: $tag_id})\n"
    "MATCH (n)-[r:TAGGED]->(g)\n"
    "WITH n, r, CASE\n"
    + "".join(
        f"  WHEN n:{label} THEN '{kind}'\n" for kind, label in _TARGET_LABELS.items()
    )
    + "END AS type\n"
    "WHERE type IS NOT NULL\n"
)

#: Where an object of each kind sits, by ``id`` from ``$rows``: its ``path``
#: and the ancestor ids of :data:`_ANCESTORS` it has. An attribute sits under
#: the Term it is a property of, and under nothing when it is one of none.
_PLACES = {
    TARGET_TABLE: (
        "UNWIND $rows AS id\n"
        "MATCH (n:Table {id: id})\n"
        "MATCH (s:Schema)-[:CONTAINS]->(n)\n"
        "MATCH (d:Database)-[:CONTAINS]->(s)\n"
        "RETURN id, d.name + '.' + s.name AS path, d.id AS database_id,\n"
        "  s.id AS schema_id"
    ),
    TARGET_COLUMN: (
        "UNWIND $rows AS id\n"
        "MATCH (n:Column {id: id})\n"
        "MATCH (t:Table)-[:CONTAINS]->(n)\n"
        "MATCH (s:Schema)-[:CONTAINS]->(t)\n"
        "MATCH (d:Database)-[:CONTAINS]->(s)\n"
        "RETURN id, d.name + '.' + s.name + '.' + t.name AS path,\n"
        "  d.id AS database_id, s.id AS schema_id, t.id AS table_id"
    ),
    **{
        kind: (
            "UNWIND $rows AS id\n"
            f"MATCH (n:{_TARGET_LABELS[kind]} {{id: id}})\n"
            "OPTIONAL MATCH (n)-[:PROPERTY_OF]->(m:Term)\n"
            "RETURN id, m.name AS path, m.id AS term_id"
        )
        for kind in (TARGET_COLUMN_ATTRIBUTE, TARGET_SQL_ATTRIBUTE)
    },
}

_ANCESTORS = ("database_id", "schema_id", "table_id", "term_id")


def _places(rows: list[Row]) -> dict[str, Row]:
    """``{id: {path, ancestor ids}}`` for the objects of *rows*; a Term, which
    sits under nothing, is absent."""
    by_kind: dict[str, list[str]] = {}
    for row in rows:
        if row["type"] in _PLACES:
            by_kind.setdefault(row["type"], []).append(row["id"])
    places: dict[str, Row] = {}
    for kind, ids in by_kind.items():
        for place in cypher.read_rows(_PLACES[kind], ids):
            places[place["id"]] = dict(place)
    return places


def list_tag_targets(
    tag_id: str, *, skip: int = 0, limit: int | None = None
) -> list[dict[str, Any]]:
    """One page of the objects carrying *tag_id*, across the five kinds.

    Each row is ``id``, ``name``, ``path``, ``type``, ``tagged``,
    ``tagged_by``, the four ancestor ids (``None`` where the kind has none)
    and ``rule``: ``{id, name}`` of the rule that applied the label, or
    ``None``. Ordered by lowered name, then id; *limit* ``None`` reads to the
    end. An unknown *tag_id* yields ``[]``.
    """
    order, paging = cypher.page(["toLower(name)"], "id", skip=skip, limit=limit)
    rows = cypher.read(
        f"{_ALL_TARGETS}RETURN n.id AS id, n.name AS name, type, r.tagged AS tagged,\n"
        f"  r.tagged_by AS tagged_by, r.rule_id AS rule_id\n{order}",
        tag_id=tag_id,
        **paging,
    )
    places = _places(rows)
    rule_ids = sorted({row["rule_id"] for row in rows if row["rule_id"] is not None})
    rule_names = {
        rule["id"]: rule["name"]
        for rule in cypher.read_rows(
            "UNWIND $rows AS id MATCH (r:Rule {id: id}) RETURN r.id AS id, r.name AS name",
            rule_ids,
        )
    }
    found = []
    for row in rows:
        place = places.get(row["id"], {})
        rule_id = row["rule_id"]
        found.append(
            {
                "id": row["id"],
                "name": row["name"],
                "path": place.get("path"),
                "type": row["type"],
                "tagged": row["tagged"],
                "tagged_by": row["tagged_by"],
                **{name: place.get(name) for name in _ANCESTORS},
                "rule": None
                if rule_id is None
                else {"id": rule_id, "name": rule_names.get(rule_id)},
            }
        )
    return found


def count_tag_targets(tag_id: str) -> int:
    """How many rows :func:`list_tag_targets` holds for *tag_id* unpaged."""
    rows = cypher.read(f"{_ALL_TARGETS}RETURN count(*) AS total", tag_id=tag_id)
    return int(rows[0]["total"]) if rows else 0


def fetch_tags_map(kind: str, item_ids: list[str]) -> dict[str, list[dict[str, Any]]]:
    """``{item_id: [{id, name}, ...]}`` for objects of one *kind*.

    Each list is ordered by lowered tag name, then tag id. An object with no
    tag is absent from the map, and an id given twice is read once. Raises
    ``ValueError`` for an unknown *kind*.
    """
    label = _target_label(kind)
    if not item_ids:
        return {}

    tags: dict[str, list[dict[str, Any]]] = {}
    for row in cypher.read_rows(
        "UNWIND $rows AS item_id\n"
        f"MATCH (n:{label} {{id: item_id}})\n"
        "MATCH (n)-[:TAGGED]->(g:Tag)\n"
        "RETURN item_id, g.id AS id, g.name AS name\n"
        "ORDER BY toLower(g.name), g.id",
        dict.fromkeys(item_ids),
    ):
        tags.setdefault(row["item_id"], []).append(
            {"id": row["id"], "name": row["name"]}
        )
    return tags


def create_tag(*, name: str, created_by: str | None = None) -> dict[str, Any]:
    """Create a tag named *name*, as given, and return it.

    *created_by* ``None`` records nobody, as a job's tag does. Raises
    ``ValueError`` when another tag holds the name's key.
    """
    if _name_taken(name):
        raise ValueError(f"Tag with name {name!r} already exists")
    return _new_tag(name, created_by)


def update_tag(
    *, tag_id: str, name: str, modified_by: str | None = None
) -> dict[str, Any] | None:
    """Rename a tag and return it; ``None`` when no tag has that id.

    ``modified`` advances and ``modified_by`` is replaced on every rename,
    ``None`` included; ``created`` stays. Raises ``ValueError`` when another
    tag holds the name's key: the tag's own name, recased, is not taken.
    """
    if _name_taken(name, exclude_id=tag_id):
        raise ValueError(f"Tag with name {name!r} already exists")
    rows = cypher.write(
        "MATCH (g:Tag {id: $id})\n"
        + cypher.changing("g", "SET g += $values")
        + "\nRETURN properties(g) AS p",
        id=tag_id,
        values=_TAG.stored(
            {"name": name, "modified": utcnow(), "modified_by": modified_by}
        ),
    )
    return _TAG.row(rows[0]["p"]) if rows else None


def delete_tag(tag_id: str) -> bool:
    """Delete a tag with its labels and its place on every rule applying it.
    ``False`` when no tag has that id."""
    return cypher.delete_nodes(TAG, [tag_id]) > 0


def _attribute_without_a_term(kind: str, item_id: str) -> bool:
    """Whether *item_id* is an attribute of *kind* that no Term claims;
    ``False`` for an attribute that is not there."""
    if kind not in _ATTRIBUTE_KINDS:
        return False
    rows = cypher.read(
        f"MATCH (a:{_TARGET_LABELS[kind]} {{id: $id}})\n"
        "RETURN EXISTS { (a)-[:PROPERTY_OF]->(:Term) } AS has_term",
        id=item_id,
    )
    return bool(rows) and not rows[0]["has_term"]


def _require(label: str, ids: Iterable[str]) -> None:
    wanted = list(dict.fromkeys(ids))
    found = {
        row["id"]
        for row in cypher.read_rows(
            f"UNWIND $rows AS id MATCH (n:{label} {{id: id}}) RETURN n.id AS id",
            wanted,
        )
    }
    missing = [node_id for node_id in wanted if node_id not in found]
    if missing:
        raise cypher.MissingNodeError(f"no {label} {missing[0]!r}")


@contextlib.contextmanager
def _as_rule(rule_id: str | None) -> Iterator[None]:
    if rule_id is None:
        yield
        return
    with provenance.source(provenance.Source.RULE, rule_id):
        yield


def insert_labels(
    kind: str,
    tag_ids: list[str],
    item_ids: list[str],
    *,
    tagged_by: str | None = None,
    rule_id: str | None = None,
) -> int:
    """Label every *kind* object in *item_ids* with every tag in *tag_ids*.

    Returns how many labels are new. A tag already on an object keeps its
    label and its source, and is not counted; repeated ids count once. With
    *rule_id* the labels are the rule's, stamped as written by it.

    Raises ``ValueError`` for an unknown *kind* or an empty item id, and
    :class:`~auto_ontology.store.cypher.MissingNodeError` when a tag or an
    object does not exist, both before anything is written. Each batch of
    :data:`~auto_ontology.store.cypher.BATCH` labels is one statement.
    """
    pairs = [
        {"tag": tag_id, "item": item_id}
        for tag_id in dict.fromkeys(tag_ids)
        for item_id in dict.fromkeys(item_ids)
    ]
    if not pairs:
        return 0
    label = _target_label(kind)
    if any(not pair["item"] for pair in pairs):
        raise ValueError(f"A {kind} label needs the id of the object it labels")
    _require(TAG, tag_ids)
    _require(label, item_ids)
    with _as_rule(rule_id):
        rows = cypher.write_rows(
            "UNWIND $rows AS row\n"
            f"MATCH (n:{label} {{id: row.item}})\n"
            "MATCH (g:Tag {id: row.tag})\n"
            "OPTIONAL MATCH (n)-[was:TAGGED]->(g)\n"
            "WITH n, g, was IS NULL AS fresh\n"
            "MERGE (n)-[r:TAGGED]->(g)\n"
            "ON CREATE SET r += $label, r += $prov\n"
            "RETURN count(CASE WHEN fresh THEN 1 END) AS written",
            pairs,
            label={"tagged": utcnow(), "tagged_by": tagged_by, "rule_id": rule_id},
        )
    return sum(int(row["written"]) for row in rows)


def attach_tag(
    *, tag_id: str, kind: str, item_id: str, tagged_by: str | None = None
) -> list[dict[str, Any]] | None:
    """Label the *kind* object *item_id* with *tag_id*, by *tagged_by*.

    Returns the object's tags afterwards, as :func:`fetch_tags_map` orders
    them; labelling it twice is not an error, and keeps the first label's
    source. ``None`` when the tag or the object does not exist.

    Raises ``ValueError`` for an unknown *kind*, an empty *item_id*, and an
    attribute of either kind that is a property of no Term.
    """
    if _attribute_without_a_term(kind, item_id):
        raise ValueError(
            f"{kind} {item_id!r} is not a property of any term, so it cannot be tagged"
        )
    try:
        insert_labels(kind, [tag_id], [item_id], tagged_by=tagged_by)
    except cypher.MissingNodeError:
        return None
    return fetch_tags_map(kind, [item_id]).get(item_id, [])


def attach_tags_by_rule(
    *, rule_id: str, tag_ids: list[str], targets: list[tuple[str, str]]
) -> int:
    """Label every ``(kind, item_id)`` in *targets* with every tag in
    *tag_ids*, as rule *rule_id*, and return how many labels are new.

    *tag_ids* are the rule's own tags: the rule's labels are found through
    them when it is deleted. An object already carrying a tag keeps that
    label and its source. Raises as :func:`insert_labels` does.
    """
    if not tag_ids or not targets:
        return 0

    by_kind: dict[str, list[str]] = {}
    for kind, item_id in targets:
        by_kind.setdefault(kind, []).append(item_id)

    return sum(
        insert_labels(kind, tag_ids, item_ids, rule_id=rule_id)
        for kind, item_ids in by_kind.items()
    )


def apply_labels_now_matched(
    *, rule_id: str, tag_ids: list[str], targets: dict[str, set[str]]
) -> int:
    """Label everything rule *rule_id*'s search matches now with its tags, and
    return how many labels are new.

    The second half of a replay, after :func:`remove_labels_no_longer_matched`
    has run for every rule (``auto_ontology.server.rules.service.reapply_rules``
    says why). *targets* is ``{kind: ids}`` of the kinds of
    :data:`_TARGET_LABELS`, what :func:`auto_ontology.dal_graph.search.matching_ids`
    found; *tag_ids* are the rule's own tags, through which its labels are
    found again. Raises ``ValueError`` for an unknown kind, before anything is
    written. An id that names no object of its kind, and a tag id that names
    no tag, are skipped.

    **Attribution.** A new label carries ``rule_id`` and no ``tagged_by``, and
    is stamped :attr:`~auto_ontology.store.provenance.Source.RULE` with the
    rule's id as ``src_ref`` (plan D29).

    **The count** is labels created. An object already carrying the tag, from
    this rule, another rule or a person, keeps its label, its source and its
    stamp, and is not counted: a replay over an unchanged catalog returns 0
    and writes nothing. Repeats in *tag_ids* are one label.

    **Batches.** Each kind's ids go :data:`~auto_ontology.store.cypher.BATCH`
    to a statement, every tag at once; the batches end when the ids do.
    Outside ``graph_transaction()`` each statement commits by itself, and a
    failure keeps the batches written, which the next replay does not write
    again.
    """
    labels = {kind: _target_label(kind) for kind in targets}
    tags = list(dict.fromkeys(tag_ids))
    if not tags:
        return 0
    label = {"tagged": utcnow(), "tagged_by": None, "rule_id": rule_id}
    written = 0
    with _as_rule(rule_id):
        for kind, ids in targets.items():
            rows = cypher.write_rows(
                "UNWIND $rows AS id\n"
                f"MATCH (n:{labels[kind]} {{id: id}})\n"
                "UNWIND $tags AS tag_id\n"
                "MATCH (g:Tag {id: tag_id})\n"
                "WHERE NOT EXISTS { MATCH (n)-[:TAGGED]->(g) }\n"
                "CREATE (n)-[r:TAGGED]->(g) SET r += $label, r += $prov\n"
                "RETURN count(r) AS written",
                sorted(ids),
                tags=tags,
                label=label,
            )
            written += sum(int(row["written"]) for row in rows)
    return written


#: The labels rule ``$rule_id`` applied, as ``t`` from ``n`` to ``g``, found
#: through the tags the rule applies, with ``n``'s kind as ``kind``.
_RULE_LABELS = (
    "MATCH (rule:Rule {id: $rule_id})\n"
    "MATCH (rule)-[:APPLIES]->(g:Tag)\n"
    "MATCH (n)-[t:TAGGED]->(g)\n"
    "WHERE t.rule_id = $rule_id\n"
    "WITH n, g, CASE\n"
    + "".join(
        f"  WHEN n:{label} THEN '{kind}'\n" for kind, label in _TARGET_LABELS.items()
    )
    + "END AS kind\n"
    "WHERE kind IS NOT NULL\n"
)


def remove_labels_no_longer_matched(
    *, rule_id: str, targets: dict[str, set[str]]
) -> int:
    """Delete rule *rule_id*'s labels on objects its search no longer finds,
    and return how many went.

    The first half of a replay, run for every rule before
    :func:`apply_labels_now_matched` runs for any. *targets* is ``{kind:
    ids}`` as that function takes it. Raises ``ValueError`` for an unknown
    kind, before anything is deleted. A label of the rule stays when its
    object's id is among its kind's ids; every other label carrying the rule's
    id goes, an empty *targets* taking them all. A label a person applied, or
    another rule did, carries no such id and stays.

    Taking ``PII`` off a column also takes it off the column's attributes, as
    the tags API does, stamped as the rule's. One unit with the delete.
    """
    for kind in targets:
        _target_label(kind)
    with graph_transaction(), _as_rule(rule_id):
        labels = cypher.read(
            _RULE_LABELS + "RETURN n.id AS item, g.id AS tag_id, kind",
            rule_id=rule_id,
        )
        stale = [
            row for row in labels if row["item"] not in targets.get(row["kind"], ())
        ]
        by_kind: dict[str, list[Row]] = {}
        for row in stale:
            by_kind.setdefault(row["kind"], []).append(
                {"item": row["item"], "tag": row["tag_id"]}
            )
        for kind, rows in by_kind.items():
            cypher.write_rows(
                "UNWIND $rows AS row\n"
                f"MATCH (n:{_TARGET_LABELS[kind]} {{id: row.item}})\n"
                "MATCH (n)-[t:TAGGED]->(g:Tag)\n"
                "WHERE g.id = row.tag AND t.rule_id = $rule_id\n"
                "DELETE t",
                rows,
                rule_id=rule_id,
            )
        _cascade_pii_off_columns(
            [
                {
                    "tag_id": row["tag_id"],
                    "column_id": row["item"] if row["kind"] == TARGET_COLUMN else None,
                }
                for row in stale
            ]
        )
    return len(stale)


def _cascade_pii_off_columns(deleted: list[dict[str, Any]]) -> None:
    """Drop ``PII`` from the attributes of columns whose ``PII`` label, among
    *deleted* (rows of ``tag_id`` and ``column_id``), a rule just took back.

    Propagated attribute labels carry no ``rule_id``, so nothing that takes
    back a rule's labels reaches them by itself.
    """
    pii_tag = get_tag_by_name(PII_TAG_NAME)
    if pii_tag is None:
        return
    pii_id = str(pii_tag["id"])
    # dal_graph.pii imports this module.
    from auto_ontology.dal_graph.pii import untag_attributes_of_column

    seen: set[str] = set()
    for row in deleted:
        column_id = row["column_id"]
        if row["tag_id"] != pii_id or not column_id or column_id in seen:
            continue
        seen.add(column_id)
        untag_attributes_of_column(column_id, pii_id)


def detach_tag(*, tag_id: str, kind: str, item_id: str) -> list[dict[str, Any]] | None:
    """Take *tag_id* off the *kind* object *item_id*.

    Returns the object's remaining tags, or ``None`` when there was no such
    label to remove: an unknown tag, an unknown object and a pair that was
    never linked are one case. Raises ``ValueError`` for an unknown *kind*.
    """
    label = _target_label(kind)
    rows = cypher.write(
        f"MATCH (n:{label} {{id: $item_id}})\n"
        "MATCH (g:Tag {id: $tag_id})\n"
        "MATCH (n)-[r:TAGGED]->(g)\n"
        "DELETE r\n"
        "RETURN count(r) AS removed",
        item_id=item_id,
        tag_id=tag_id,
    )
    if not rows or not rows[0]["removed"]:
        return None
    return fetch_tags_map(kind, [item_id]).get(item_id, [])
