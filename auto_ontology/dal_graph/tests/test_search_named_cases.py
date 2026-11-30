# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What SQL gave the search group without being asked, held on relate, where
the port differs from it, and the provenance the rule replay stamps.

Each test runs in an ingest job's binding on a new store holding the search
scenario's seed (:mod:`.search_scenario`): ``qk_shop`` and ``qk_archive`` with
their Terms, attributes, analyses and statements.
"""

from __future__ import annotations

import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from auto_ontology.dal_graph import search, tags
from auto_ontology.dal_graph.tests import search_scenario as scenario
from auto_ontology.dal_graph.tests import support
from auto_ontology.store import cypher, graph_schema, provenance
from auto_ontology.store.context import graph
from auto_ontology.store.writer import Writer

Ids = dict[str, str]
EVERY = set(search.SEARCH_OBJECT_TYPES)


@pytest.fixture
def job(tmp_path: Path) -> Iterator[Writer]:
    from auto_ontology.infra.mysql import store_configured

    if not store_configured():
        pytest.skip("MYSQL_* not set: the history and the lease are in RonDB")
    with support.graph_job(tmp_path) as writer:
        support.index_foreign_lookups()
        writer.operation_id = "op-1"
        yield writer


@pytest.fixture
def ids(job: Writer) -> Ids:
    found: Ids = {}
    scenario._seed(scenario.RelateSearchOverlay(), found)
    found["finance"] = tags.create_tag(name="qk Finance")["id"]
    found["pii"] = tags.get_or_create_tag(name=tags.PII_TAG_NAME)["id"]
    return found


def _find(term: str, types: set[str] | None = None, **kwargs: Any) -> list[dict]:
    """Search for *term* as the service does: both token lists from it."""
    return search.fetch_global_search(
        search.search_tokens(term),
        types or EVERY,
        synonym_tokens=search.synonym_word_tokens(term),
        **{"include_description": False, **kwargs},
    )


def _names(rows: list[dict]) -> list[str]:
    return [row["name"] for row in rows]


def _label(item_id: str, tag_id: str) -> dict[str, Any] | None:
    rows = graph().read(
        "MATCH (n {id: $item})-[r:TAGGED]->(:Tag {id: $tag}) RETURN properties(r) AS p",
        {"item": item_id, "tag": tag_id},
    )
    return rows[0]["p"] if rows else None


def _stamp(props: dict[str, Any] | None) -> dict[str, Any]:
    assert props is not None
    return {name: props.get(name) for name in provenance.PROPERTIES}


def _rule(ids: Ids, name: str, tag: str = "finance") -> str:
    from auto_ontology.dal_graph import rules

    return rules.create_rule(
        name=name,
        search_term="qk",
        text_match_option="contains",
        filters={"objects": ["Column"]},
        tags=[ids[tag]],
        created_by="carol",
    )


def _column(ids: Ids, path: str) -> str:
    return ids[f"qk_shop.{path}"]


# ---------------------------------------------------------------------------
# Matching
# ---------------------------------------------------------------------------


def test_a_token_matches_inside_a_word_and_its_wildcards_are_literal(
    ids: Ids,
) -> None:
    assert "qk_total_amount" in _names(_find("otal_amou", {"Column"}))
    # ``_`` is a character: `qk_rateX` has none after `rate`.
    assert _names(_find("qk_rate_", {"Column"})) == ["qk_rate_%"]
    # ``%`` separates tokens, so it is never part of one.
    assert search.search_tokens("qk_rate_%") == ["qk_rate_"]


def test_every_token_is_matched_in_one_field_never_across_two(ids: Ids) -> None:
    """``qk`` and ``paid`` are both in the description of qk_total_amount;
    ``total`` is in its name and ``paid`` only in its description."""
    assert _names(_find("qk paid", {"Column"}, include_description=True)) == [
        "qk_total_amount"
    ]
    assert _find("qk paid", {"Column"}) == []
    assert _find("total paid", {"Column"}, include_description=True) == []


def test_a_tag_has_no_description_to_widen_into(ids: Ids) -> None:
    assert _names(_find("qk finance", {"Tag"}, include_description=True)) == [
        "qk Finance"
    ]
    assert _find("finance qk", {"Tag"})[0]["description"] is None


def test_a_term_with_no_description_is_found_by_a_synonym_alone(
    ids: Ids,
) -> None:
    """SQL's ``coalesce`` was load-bearing: the name not matching and a NULL
    description must read as "the text did not match", or every alias-only
    Term without a description would vanish."""
    found = _find("qk client", {"Term"}, include_description=True)
    assert _names(found) == ["qk Customer"]
    assert found[0]["description"] is None
    counts = search.count_global_search(
        search.search_tokens("qk client"),
        {"Term"},
        include_description=True,
        synonym_tokens=search.synonym_word_tokens("qk client"),
    )
    assert counts == {"Term": 1}


def test_synonyms_match_whole_words_and_every_token_in_one_synonym(
    ids: Ids,
) -> None:
    assert _names(_find("qk unit", {"Term"})) == ["qk Unit Price", "qk Customer"]
    # `uni` is inside `Unit` but is not a word of it.
    assert _names(_find("qk uni", {"Term"})) == ["qk Unit Price"]
    # `sales` and `sale` are different words: qk Revenue's `qk Sales-Total`
    # does not hold `sale`.
    assert _names(_find("qk sale", {"Term"})) == ["qk Order"]
    # Both tokens in one synonym, never one in each.
    assert _find("purchase client", {"Term"}) == []
    assert search.synonym_matches_tokens("qk Business Unit", ["business", "unit"])
    assert not search.synonym_matches_tokens("qk Business Unit", ["uni"])


def test_a_term_is_shown_only_when_semantic_and_represented(ids: Ids) -> None:
    """qk Hidden is represented by no table and qk Imported is not semantic:
    neither has a page, though both carry the synonym `qk Sale`."""
    assert _names(_find("qk", {"Term"})) == [
        "qk Order",
        "qk Ledger",
        "qk Revenue",
        "qk Customer",
        "qk Unit Price",
    ]
    assert _names(_find("qk hidden", {"Term"})) == []


def test_an_attribute_is_shown_only_through_a_visible_term(ids: Ids) -> None:
    found = _find("qk", {"ColumnAttribute", "SqlAttribute"})
    assert sorted(_names(found)) == [
        "qk customer email",
        "qk email domain",
        "qk order total",
        "qk revenue sum",
    ]
    crumbs = {row["name"]: row["breadcrumbs"] for row in found}
    assert crumbs["qk order total"] == [
        {"id": ids["qk Order"], "name": "qk Order", "type": "Term"}
    ]


def test_certification_is_three_states_for_a_term_and_a_flag_for_an_attribute(
    ids: Ids,
) -> None:
    found = {row["name"]: row["certified"] for row in _find("qk", EVERY)}
    assert found["qk Order"] == "certified"
    assert found["qk Customer"] == "partial"
    assert found["qk Unit Price"] == "partial"
    assert found["qk Revenue"] == "pending"
    assert found["qk order total"] is True
    assert found["qk customer email"] is False
    assert found["qk_orders"] is None


def test_a_view_is_a_table_whose_type_is_a_views_in_any_case(ids: Ids) -> None:
    """``VIEW`` and ``materialized view`` are views; ``BASE TABLE`` and no
    type at all are tables."""
    tokens = ["qk"]
    assert search.count_global_search(tokens, {"View"}, include_description=False) == {
        "View": 2
    }
    assert search.count_global_search(tokens, {"Table"}, include_description=False) == {
        "Table": 4
    }
    matched = search.matching_ids(tokens, {"View"}, include_description=False)
    assert matched == {
        "Table": {
            ids["qk_shop.public.qk_order_summary"],
            ids["qk_shop.qk_sales.qk_monthly_orders"],
        }
    }


def test_the_data_filter_takes_database_and_schema_ids_and_nothing_else(
    ids: Ids,
) -> None:
    under = search.matching_ids(
        ["qk"],
        EVERY,
        include_description=False,
        data_ids=[ids["qk_archive"], ids["qk_shop.public.qk_orders"]],
    )
    assert set(under) == {"Table", "Column"}
    assert under["Table"] == {ids["qk_archive.public.qk_orders"]}
    assert len(under["Column"]) == 2
    assert (
        search.matching_ids(
            ["qk"], {"Term"}, include_description=False, data_ids=[ids["qk_archive"]]
        )
        == {}
    )


def test_lowering_is_unicodes_and_differs_from_rondb_for_two_letters(
    job: Writer,
) -> None:
    """MySQL's ``LOWER`` under utf8mb4 agrees with Python and relate on most
    letters and not on two: it lowers a final ``Σ`` to ``σ`` where Unicode
    has ``ς``, and ``İ`` to ``i`` where Unicode has ``i`` and a combining
    dot. The query is lowered by Python on both stores, so on RonDB a name
    typed as stored was not found; on relate it is. Both pinned."""
    from sqlalchemy import delete

    from auto_ontology.dal import schema as s
    from auto_ontology.dal import search as sql_search
    from auto_ontology.dal.session import store

    marker = f"qkuni{uuid.uuid4().hex[:6]}"
    names = [f"{marker} {n}" for n in ("Größe", "ÉCOLE", "straße", "ΟΔΟΣ", "İSTANBUL")]
    for name in names:
        store().query_write(s.catalog_database.insert().values(name=name))
        cypher.merge_node(graph_schema.node("Database"), {"name": name})
    found: dict[str, tuple[list[str], list[str]]] = {}
    try:
        for typed in (
            "größe",
            "école",
            "STRASSE",
            "ΟΔΟΣ",
            "οδοσ",
            "İstanbul",
            "istanbul",
        ):
            tokens = search.search_tokens(f"{marker} {typed}")
            found[typed] = (
                [
                    row["name"][len(marker) + 1 :]
                    for row in sql_search.fetch_global_search(
                        tokens, {"Database"}, include_description=False
                    )
                ],
                [
                    row["name"][len(marker) + 1 :]
                    for row in search.fetch_global_search(
                        tokens, {"Database"}, include_description=False
                    )
                ],
            )
    finally:
        store().query_write(
            delete(s.catalog_database).where(s.catalog_database.c.name.in_(names))
        )
    assert found == {
        "größe": (["Größe"], ["Größe"]),
        "école": (["ÉCOLE"], ["ÉCOLE"]),
        "STRASSE": ([], []),
        "ΟΔΟΣ": ([], ["ΟΔΟΣ"]),
        "οδοσ": (["ΟΔΟΣ"], []),
        "İstanbul": ([], ["İSTANBUL"]),
        "istanbul": (["İSTANBUL"], []),
    }


# ---------------------------------------------------------------------------
# Rank and cap
# ---------------------------------------------------------------------------


def test_the_list_ranks_a_name_hit_then_a_synonym_hit_then_the_rest(
    ids: Ids,
) -> None:
    """Then the shorter lowered name, then the lowered name in code point
    order, then the id: the order SQL's ``ORDER BY`` gave before its
    ``LIMIT``."""
    found = _find(
        "qk order",
        {"Term", "Table", "View", "CustomAnalysis"},
        include_description=True,
    )
    assert _names(found) == [
        "qk Order",
        "qk_orders",
        "qk_orders",
        "qk_order_summary",
        "qk_monthly_orders",
        # Its description matched and so did a synonym.
        "qk Ledger",
        # Only its description matched.
        "qk top customers",
    ]
    twins = [row["id"] for row in found if row["name"] == "qk_orders"]
    assert twins == sorted(twins)


def test_a_name_is_as_long_as_its_characters_not_its_bytes(job: Writer) -> None:
    """MySQL's ``char_length``, not ``length``: ``qké`` is three characters
    and four bytes, so it ranks before ``qkab``."""
    for name in ("qkab", "qké"):
        cypher.merge_node(graph_schema.node("Database"), {"name": name})
    assert _names(_find("qk", {"Database"})) == ["qké", "qkab"]


def test_the_cap_keeps_the_best_ranked_across_labels(ids: Ids) -> None:
    """The cap is taken after the rank over every label, so a label read
    first does not fill the page."""
    capped = _find("qk", {"Column", "Table", "View", "Database"}, limit=4)
    assert _names(capped) == ["qk_day", "qk_name", "qk_shop", "qk_email"]
    whole = _find("qk", {"Column", "Table", "View", "Database"}, limit=1000)
    assert capped == whole[:4]


def test_a_synonym_only_term_is_capped_apart_from_the_page(ids: Ids) -> None:
    found = _find("qk client", EVERY, limit=0, synonym_limit=1)
    assert _names(found) == ["qk Customer"]
    assert _find("qk client", EVERY, limit=0, synonym_limit=0) == []


# ---------------------------------------------------------------------------
# The three reads agree
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "term, kwargs",
    [
        ("qk", {}),
        ("qk", {"include_description": True, "include_untagged": True}),
        ("qk sale", {}),
        ("qk order", {"include_description": True}),
    ],
)
def test_the_match_is_what_the_count_counts_and_what_the_list_lists_uncapped(
    ids: Ids, term: str, kwargs: dict[str, Any]
) -> None:
    arguments = {
        "include_description": False,
        "synonym_tokens": search.synonym_word_tokens(term),
        **kwargs,
    }
    tokens = search.search_tokens(term)
    counts = search.count_global_search(tokens, EVERY, **arguments)
    matched = search.matching_ids(tokens, EVERY, **arguments)
    listed = search.fetch_global_search(tokens, EVERY, limit=10_000, **arguments)
    assert sum(len(found) for found in matched.values()) == sum(counts.values())
    assert {row["id"] for row in listed} == set().union(*matched.values())
    for label, found in matched.items():
        expected = counts.get(label, 0) + (
            counts.get("View", 0) if label == "Table" else 0
        )
        assert len(found) == expected, label


def test_a_query_that_can_match_nothing_reads_nothing(ids: Ids) -> None:
    for read in (
        search.fetch_global_search,
        search.count_global_search,
        search.matching_ids,
    ):
        assert not read([], EVERY, include_description=True)
        assert not read(["qk"], set(), include_description=True)


def test_a_zone_changes_nothing_search_answers(ids: Ids) -> None:
    before = search.matching_ids(["qk"], EVERY, include_description=True)
    scenario.RelateSearchOverlay().zone("qk zone", "schema", ids["qk_shop.public"])
    assert search.matching_ids(["qk"], EVERY, include_description=True) == before


# ---------------------------------------------------------------------------
# What the statements read
# ---------------------------------------------------------------------------


def test_a_search_reads_its_labels_whole_by_contract(job: Writer, ids: Ids) -> None:
    """A substring has no index: the list, the count and the match read every
    node of the labels they search."""
    for read in (
        search.fetch_global_search,
        search.count_global_search,
        search.matching_ids,
    ):
        assert support.scans(
            job, lambda read=read: read(["qk"], {"Column"}, include_description=False)
        ), read.__name__


def test_a_search_filtered_by_tags_alone_or_by_data_reads_from_them(
    job: Writer, ids: Ids
) -> None:
    """Not every node of the label: from the tags' labels, or from the
    schemas' tables and their columns."""
    types = {"Column", "Table", "View", "Term"}
    tags.attach_tag(
        tag_id=ids["finance"],
        kind="column",
        item_id=_column(ids, "public.qk_orders.qk_order_id"),
    )
    for read in (
        search.fetch_global_search,
        search.count_global_search,
        search.matching_ids,
    ):
        for filters in (
            {"tag_ids": [ids["finance"]]},
            {"data_ids": [ids["qk_shop"]]},
            {"tag_ids": [ids["finance"]], "data_ids": [ids["qk_shop.public"]]},
        ):
            assert not support.scans(
                job,
                lambda read=read, filters=filters: read(
                    ["qk"], types, include_description=False, **filters
                ),
            ), (read.__name__, filters)


def test_the_breadcrumbs_and_the_replay_read_by_id(job: Writer, ids: Ids) -> None:
    rule_id = _rule(ids, "qk money")
    column = _column(ids, "public.qk_orders.qk_total_amount")
    calls = {
        "breadcrumbs": lambda: search._breadcrumbs(
            {
                "Column": [column],
                "Table": [ids["qk_shop.public.qk_orders"]],
                "Schema": [ids["qk_shop.public"]],
                "ColumnAttribute": [ids["qk order total"]],
                "SqlAttribute": [ids["qk revenue sum"]],
            }
        ),
        "schemas under": lambda: search._schemas_under([ids["qk_shop"]]),
        "apply": lambda: tags.apply_labels_now_matched(
            rule_id=rule_id, tag_ids=[ids["finance"]], targets={"column": {column}}
        ),
        "remove": lambda: tags.remove_labels_no_longer_matched(
            rule_id=rule_id, targets={}
        ),
    }
    found = {name: support.scans(job, call) for name, call in calls.items()}
    assert {name: scans for name, scans in found.items() if scans} == {}


# ---------------------------------------------------------------------------
# The rule replay
# ---------------------------------------------------------------------------


def test_a_replayed_label_is_the_rules_and_stamped_by_it(job: Writer, ids: Ids) -> None:
    rule_id = _rule(ids, "qk money")
    column = _column(ids, "public.qk_orders.qk_total_amount")
    job.operation_id = "op-2"
    written = tags.apply_labels_now_matched(
        rule_id=rule_id, tag_ids=[ids["finance"]], targets={"column": {column}}
    )
    label = _label(column, ids["finance"])
    assert written == 1
    assert label is not None
    assert label["rule_id"] == rule_id
    assert "tagged_by" not in label
    stamp = _stamp(label)
    assert (stamp["src"], stamp["src_ref"], stamp["gen"]) == ("rule", rule_id, "op-2")


def test_an_object_already_labelled_keeps_its_label_and_is_not_counted(
    job: Writer, ids: Ids
) -> None:
    rule_id = _rule(ids, "qk money")
    other = _rule(ids, "qk other")
    by_hand = _column(ids, "public.qk_orders.qk_total_amount")
    by_other = _column(ids, "public.qk_orders.qk_order_id")
    fresh = _column(ids, "public.qk_orders.qk_customer_id")
    with provenance.source(provenance.Source.PERSON):
        tags.attach_tag(
            tag_id=ids["finance"], kind="column", item_id=by_hand, tagged_by="alice"
        )
    tags.apply_labels_now_matched(
        rule_id=other, tag_ids=[ids["finance"]], targets={"column": {by_other}}
    )
    before = {item: _label(item, ids["finance"]) for item in (by_hand, by_other)}
    job.operation_id = "op-2"

    written = tags.apply_labels_now_matched(
        rule_id=rule_id,
        tag_ids=[ids["finance"], ids["finance"]],
        targets={"column": {by_hand, by_other, fresh}},
    )

    assert written == 1
    assert {item: _label(item, ids["finance"]) for item in before} == before
    assert _label(fresh, ids["finance"])["rule_id"] == rule_id
    assert (
        tags.apply_labels_now_matched(
            rule_id=rule_id,
            tag_ids=[ids["finance"]],
            targets={"column": {by_hand, by_other, fresh}},
        )
        == 0
    )


def test_the_batches_end_when_the_ids_do(
    job: Writer, ids: Ids, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cypher, "BATCH", 2)
    rule_id = _rule(ids, "qk money")
    columns = {
        ids[path]
        for path in ids
        if path.startswith("qk_shop.public.qk_orders.") and path.count(".") == 3
    }
    assert len(columns) == 6
    statements = support._Recording(job)
    from auto_ontology.store import context

    with context.job(statements, "ingest"):  # type: ignore[arg-type]
        written = tags.apply_labels_now_matched(
            rule_id=rule_id, tag_ids=[ids["finance"]], targets={"column": columns}
        )
    assert written == 6
    assert len([q for q, _ in statements.statements if "CREATE" in q]) == 3


def test_ids_and_tags_that_name_nothing_are_skipped(job: Writer, ids: Ids) -> None:
    rule_id = _rule(ids, "qk money")
    column = _column(ids, "public.qk_orders.qk_order_id")
    assert (
        tags.apply_labels_now_matched(
            rule_id=rule_id,
            tag_ids=[scenario.MISSING, ids["finance"]],
            targets={"column": {column, scenario.MISSING}, "term": {scenario.MISSING}},
        )
        == 1
    )
    assert (
        tags.apply_labels_now_matched(
            rule_id=rule_id, tag_ids=[], targets={"column": {column}}
        )
        == 0
    )


def test_an_unknown_kind_raises_before_anything_is_written(
    job: Writer, ids: Ids
) -> None:
    rule_id = _rule(ids, "qk money")
    column = _column(ids, "public.qk_orders.qk_order_id")
    with pytest.raises(ValueError, match="Unknown tag target 'schema'"):
        tags.apply_labels_now_matched(
            rule_id=rule_id,
            tag_ids=[ids["finance"]],
            targets={"column": {column}, "schema": {ids["qk_shop.public"]}},
        )
    assert _label(column, ids["finance"]) is None
    tags.apply_labels_now_matched(
        rule_id=rule_id, tag_ids=[ids["finance"]], targets={"column": {column}}
    )
    with pytest.raises(ValueError, match="Unknown tag target 'database'"):
        tags.remove_labels_no_longer_matched(
            rule_id=rule_id, targets={"database": set()}
        )
    assert _label(column, ids["finance"]) is not None


def test_removal_takes_back_only_the_rules_own_labels(job: Writer, ids: Ids) -> None:
    rule_id = _rule(ids, "qk money")
    other = _rule(ids, "qk other")
    kept = _column(ids, "public.qk_orders.qk_total_amount")
    stale = _column(ids, "public.qk_orders.qk_order_id")
    by_other = _column(ids, "public.qk_orders.qk_customer_id")
    by_hand = _column(ids, "public.qk_customers.qk_name")
    tags.apply_labels_now_matched(
        rule_id=rule_id, tag_ids=[ids["finance"]], targets={"column": {kept, stale}}
    )
    tags.apply_labels_now_matched(
        rule_id=other, tag_ids=[ids["finance"]], targets={"column": {by_other}}
    )
    tags.attach_tag(tag_id=ids["finance"], kind="column", item_id=by_hand)

    assert (
        tags.remove_labels_no_longer_matched(
            rule_id=rule_id, targets={"column": {kept}, "term": set()}
        )
        == 1
    )
    assert _label(stale, ids["finance"]) is None
    assert all(_label(item, ids["finance"]) for item in (kept, by_other, by_hand))
    # A kind the targets leave out has nothing kept.
    assert tags.remove_labels_no_longer_matched(rule_id=rule_id, targets={}) == 1
    assert all(_label(item, ids["finance"]) for item in (by_other, by_hand))


def test_taking_pii_back_cascades_onto_the_attributes_as_the_rule(
    job: Writer, ids: Ids
) -> None:
    from auto_ontology.dal_graph import pii

    rule_id = _rule(ids, "qk pii sweep", tag="pii")
    email = _column(ids, "public.qk_customers.qk_email")
    tags.apply_labels_now_matched(
        rule_id=rule_id, tag_ids=[ids["pii"]], targets={"column": {email}}
    )
    pii.tag_attributes_of_tagged_columns(ids["pii"])
    assert _label(ids["qk customer email"], ids["pii"]) is not None
    job.operation_id = "op-2"

    assert tags.remove_labels_no_longer_matched(rule_id=rule_id, targets={}) == 1

    assert _label(email, ids["pii"]) is None
    assert _label(ids["qk customer email"], ids["pii"]) is None
    attribute = graph().read(
        "MATCH (a:ColumnAttribute {id: $id}) RETURN properties(a) AS p",
        {"id": ids["qk customer email"]},
    )[0]["p"]
    assert attribute["pii_processed"] is False
    assert (attribute["src"], attribute["src_ref"]) == ("rule", rule_id)


def test_a_failed_cascade_keeps_the_label(
    job: Writer, ids: Ids, monkeypatch: pytest.MonkeyPatch
) -> None:
    rule_id = _rule(ids, "qk pii sweep", tag="pii")
    email = _column(ids, "public.qk_customers.qk_email")
    tags.apply_labels_now_matched(
        rule_id=rule_id, tag_ids=[ids["pii"]], targets={"column": {email}}
    )

    def boom(_rows: object) -> None:
        raise RuntimeError("cascade failed")

    monkeypatch.setattr(tags, "_cascade_pii_off_columns", boom)
    with pytest.raises(RuntimeError, match="cascade failed"):
        tags.remove_labels_no_longer_matched(rule_id=rule_id, targets={})
    assert _label(email, ids["pii"]) is not None


def test_a_rules_labels_are_found_through_the_tags_it_applies(
    job: Writer, ids: Ids
) -> None:
    """Differs from RonDB, which found them by ``rule_id`` alone: a label
    written with a tag the rule does not apply, which only a direct call can
    write, is not taken back here (``Rule`` has ``APPLIES`` to its tags)."""
    rule_id = _rule(ids, "qk money")
    column = _column(ids, "public.qk_orders.qk_order_id")
    tags.apply_labels_now_matched(
        rule_id=rule_id, tag_ids=[ids["pii"]], targets={"column": {column}}
    )
    assert tags.remove_labels_no_longer_matched(rule_id=rule_id, targets={}) == 0
    assert _label(column, ids["pii"])["rule_id"] == rule_id
