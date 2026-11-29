# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What SQL gave the governance group without being asked, held on relate,
where the port differs from it, and the provenance its writes stamp.

Each test runs in an ingest job's binding on a new store holding the
scenario's seed (:mod:`.governance_scenario`): ``gov_shop`` with its terms,
attributes and statements.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import relate

from auto_ontology.dal_graph import pii, rules, tags
from auto_ontology.dal_graph.tests import governance_scenario as scenario
from auto_ontology.dal_graph.tests import support
from auto_ontology.store import cypher, graph_schema, provenance
from auto_ontology.store.context import graph, graph_transaction
from auto_ontology.store.writer import Writer

Ids = dict[str, str]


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
    scenario._seed(scenario.RelateGovernanceOverlay(), found)
    return found


def _props(label: str, node_id: str) -> dict[str, Any]:
    return graph().read(
        f"MATCH (n:{label} {{id: $id}}) RETURN properties(n) AS p", {"id": node_id}
    )[0]["p"]


def _label(item_id: str, tag_id: str) -> dict[str, Any] | None:
    rows = graph().read(
        "MATCH (n {id: $item})-[r:TAGGED]->(:Tag {id: $tag}) RETURN properties(r) AS p",
        {"item": item_id, "tag": tag_id},
    )
    return rows[0]["p"] if rows else None


def _stamp(props: dict[str, Any] | None) -> dict[str, Any]:
    assert props is not None
    return {name: props.get(name) for name in provenance.PROPERTIES}


def _rule(name: str, tag_ids: list[str], created_by: str = "carol") -> str:
    return rules.create_rule(
        name=name,
        search_term="x",
        text_match_option="contains",
        filters={"objects": ["Column"]},
        tags=tag_ids,
        created_by=created_by,
    )


# ---------------------------------------------------------------------------
# Names
# ---------------------------------------------------------------------------


def test_a_tag_name_is_unique_on_its_lowered_name_trimmed_of_spaces(
    job: Writer,
) -> None:
    tags.create_tag(name="Finance")
    for taken in (" finance ", "FINANCE", "\tfinance"):
        with pytest.raises(ValueError, match="already exists"):
            tags.create_tag(name=taken)
    # MySQL's TRIM strips spaces only: this name's key keeps its tab, so it
    # is another tag, and taking the same key again is refused by the key.
    tab = tags.create_tag(name="\tbudget")
    assert graph_schema.name_key("\tbudget") == "\tbudget"
    with pytest.raises(ValueError, match="already exists"):
        tags.create_tag(name="\tBUDGET ")
    assert tags.get_tag(tab["id"])["name"] == "\tbudget"


def test_the_key_holds_when_the_check_is_bypassed(job: Writer) -> None:
    tags.create_tag(name="Finance")
    with pytest.raises(relate.IntegrityError):
        graph().write("CREATE (:Tag {id: 'x', name: 'finance', name_key: 'finance'})")
    _rule("Contacts", [tags.get_tag_by_name("finance")["id"]])
    with pytest.raises(relate.IntegrityError):
        graph().write("CREATE (:Rule {id: 'y', name: 'c', name_key: 'contacts'})")


def test_a_tag_and_a_rule_may_take_their_own_name_recased(job: Writer) -> None:
    finance = tags.create_tag(name="finance")
    assert tags.update_tag(tag_id=finance["id"], name="FINANCE")["name"] == "FINANCE"
    rule_id = _rule("contacts", [finance["id"]])
    assert rules.update_rule(rule_id=rule_id, name=" Contacts")["name"] == " Contacts"


def test_a_search_takes_percent_and_underscore_as_plain_characters(
    job: Writer,
) -> None:
    """Differs from RonDB, where ``ilike`` made them wildcards: ``%`` matched
    every tag and ``_`` every non-empty name."""
    for name in ("50% off", "a_b", "axb"):
        tags.create_tag(name=name)
    assert [t["name"] for t in tags.list_tags(search="%")] == ["50% off"]
    assert [t["name"] for t in tags.list_tags(search="_")] == ["a_b"]
    assert tags.count_tags(search="_") == 1
    assert [t["name"] for t in tags.list_tags(search="  A ")] == ["a_b", "axb"]


# ---------------------------------------------------------------------------
# Timestamps and authors
# ---------------------------------------------------------------------------


def test_a_new_tag_was_modified_when_created_and_a_rename_moves_only_modified(
    job: Writer,
) -> None:
    made = tags.create_tag(name="ops", created_by="alice")
    assert made["created"] == made["modified"]
    assert made["modified_by"] is None
    renamed = tags.update_tag(tag_id=made["id"], name="ops", modified_by="bob")
    assert renamed["created"] == made["created"]
    assert renamed["modified"] > made["modified"]
    assert (renamed["created_by"], renamed["modified_by"]) == ("alice", "bob")
    # A rename naming nobody does not credit the last editor.
    assert tags.update_tag(tag_id=made["id"], name="ops")["modified_by"] is None
    assert "modified_by" not in _props("Tag", made["id"])


def test_a_new_rule_was_modified_when_created(job: Writer) -> None:
    tag = tags.create_tag(name="ops")
    rule_id = _rule("r", [tag["id"]])
    [rule] = rules.list_rules()
    assert rule["id"] == rule_id
    assert rule["created"] == rule["modified"]
    assert rule["modified_by"] is None
    assert rule["text_match_option"] == "contains"


# ---------------------------------------------------------------------------
# Labels
# ---------------------------------------------------------------------------


def test_a_label_is_one_per_object_and_tag_and_keeps_its_first_source(
    job: Writer, ids: Ids
) -> None:
    tag = tags.create_tag(name="finance")["id"]
    email = ids["public.customers.email"]
    tags.attach_tag(tag_id=tag, kind="column", item_id=email, tagged_by="alice")
    rule_id = _rule("r", [tag])
    assert (
        tags.attach_tags_by_rule(
            rule_id=rule_id, tag_ids=[tag], targets=[("column", email)] * 2
        )
        == 0
    )
    label = _label(email, tag)
    assert (label["tagged_by"], label.get("rule_id")) == ("alice", None)
    assert graph().read("MATCH ()-[r:TAGGED]->() RETURN count(r) AS n") == [{"n": 1}]


def test_insert_labels_counts_new_labels_once_and_repeats_once(
    job: Writer, ids: Ids
) -> None:
    a, b = (tags.create_tag(name=name)["id"] for name in ("a", "b"))
    items = [ids["public.orders.id"], ids["public.orders.total"]]
    assert tags.insert_labels("column", [a, b, a], [*items, items[0]]) == 4
    assert tags.insert_labels("column", [a, b], items) == 0
    assert tags.insert_labels("bogus", [], items) == 0


def test_a_label_naming_a_missing_object_writes_nothing(
    job: Writer, ids: Ids, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Differs from RonDB, which wrote the batches before the failing one and
    raised its driver's ``IntegrityError``."""
    monkeypatch.setattr(cypher, "BATCH", 1)
    tag = tags.create_tag(name="a")["id"]
    items = [ids["public.orders.id"], scenario.DEAD]
    with pytest.raises(cypher.MissingNodeError):
        tags.insert_labels("column", [tag], items)
    with pytest.raises(cypher.MissingNodeError):
        tags.insert_labels("column", [scenario.DEAD], items[:1])
    assert tags.count_tag_targets(tag) == 0
    assert tags.attach_tag(tag_id=tag, kind="column", item_id=scenario.DEAD) is None


def test_an_empty_id_and_an_unknown_kind_are_refused_before_anything_is_written(
    job: Writer, ids: Ids
) -> None:
    tag = tags.create_tag(name="a")["id"]
    with pytest.raises(ValueError, match="needs the id"):
        tags.insert_labels("column", [tag], [ids["public.orders.id"], ""])
    with pytest.raises(ValueError, match="Unknown tag target"):
        tags.insert_labels("schema", [tag], [ids["public.orders.id"]])
    with pytest.raises(ValueError, match="Unknown tag target"):
        tags.fetch_tags_map("schema", [])
    assert tags.count_tag_targets(tag) == 0


def test_targets_tie_on_name_and_break_on_id_page_by_page(
    job: Writer, ids: Ids
) -> None:
    tag = tags.create_tag(name="a")["id"]
    emails = [ids["public.customers.email"], ids["archive.customers.email"]]
    tags.insert_labels("column", [tag], [*emails, ids["public.customers.id"]])
    tags.insert_labels("table", [tag], [ids["public.customers"]])
    whole = tags.list_tag_targets(tag)
    assert [(row["name"], row["id"]) for row in whole] == sorted(
        (row["name"].lower(), row["id"]) for row in whole
    )
    assert [row["id"] for row in whole if row["name"] == "email"] == sorted(emails)
    paged = [
        row
        for skip in range(0, 5)
        for row in tags.list_tag_targets(tag, skip=skip, limit=1)
    ]
    assert paged == whole
    assert tags.count_tag_targets(tag) == 4


def test_a_target_lists_its_path_and_ancestors_by_kind(job: Writer, ids: Ids) -> None:
    tag = tags.create_tag(name="a")["id"]
    for kind, name in (
        ("column", "archive.customers.email"),
        ("column_attribute", "gov customer email"),
        ("sql_attribute", "gov email domain"),
        ("term", "gov Customer"),
    ):
        tags.insert_labels(kind, [tag], [ids[name]])
    rows = {row["type"]: row for row in tags.list_tag_targets(tag)}
    column = rows["column"]
    assert column["path"] == "gov_shop.archive.customers"
    assert column["table_id"] == ids["archive.customers"]
    assert rows["column_attribute"]["path"] == "gov Customer"
    assert rows["sql_attribute"]["term_id"] == ids["gov Customer"]
    assert rows["term"]["path"] is None and rows["term"]["rule"] is None


def test_an_attribute_label_from_before_the_term_rule_is_still_listed(
    job: Writer, ids: Ids
) -> None:
    """An attribute of no Term cannot be tagged, but one tagged before the
    rule existed is listed, with no path, rather than lost."""
    tag = tags.create_tag(name="a")["id"]
    loose = ids["gov loose note"]
    with pytest.raises(ValueError, match="not a property of any term"):
        tags.attach_tag(tag_id=tag, kind="column_attribute", item_id=loose)
    tags.insert_labels("column_attribute", [tag], [loose])
    [row] = tags.list_tag_targets(tag)
    assert (row["id"], row["path"], row["term_id"]) == (loose, None, None)


def test_deleting_a_tag_takes_its_labels_and_its_place_on_rules(
    job: Writer, ids: Ids
) -> None:
    a, b = (tags.create_tag(name=name)["id"] for name in ("a", "b"))
    rule_id = _rule("r", [a, b])
    tags.insert_labels("column", [a], [ids["public.orders.id"]])
    assert tags.delete_tag(a) and not tags.delete_tag(a)
    [rule] = rules.list_rules()
    assert [tag["id"] for tag in rule["tags"]] == [b]
    assert rule["id"] == rule_id
    assert tags.fetch_tags_map("column", [ids["public.orders.id"]]) == {}


def test_deleting_a_labelled_column_takes_its_labels(job: Writer, ids: Ids) -> None:
    tag = tags.create_tag(name="a")["id"]
    column = ids["public.orders.total"]
    tags.insert_labels("column", [tag], [column])
    cypher.delete_nodes("Column", [column])
    assert tags.count_tag_targets(tag) == 0
    assert tags.get_tag(tag) is not None


def test_a_map_reads_an_id_given_twice_once(job: Writer, ids: Ids) -> None:
    tag = tags.create_tag(name="a")["id"]
    column = ids["public.orders.total"]
    tags.insert_labels("column", [tag], [column])
    assert tags.fetch_tags_map("column", [column, column]) == {
        column: [{"id": tag, "name": "a"}]
    }


def test_labels_written_in_batches_of_one_are_the_same_labels(
    job: Writer, ids: Ids, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cypher, "BATCH", 1)
    tag = tags.create_tag(name="a")["id"]
    columns = [ids[f"public.orders.{name}"] for name in ("id", "total", "note")]
    assert tags.insert_labels("column", [tag], columns) == 3
    assert set(tags.fetch_tags_map("column", columns)) == set(columns)
    assert pii.mark_columns_pii_processed(columns) == 3


# ---------------------------------------------------------------------------
# Rules
# ---------------------------------------------------------------------------


def test_a_rule_reads_its_tags_in_the_order_picked_as_they_are_now(
    job: Writer,
) -> None:
    a, b, c = (tags.create_tag(name=name)["id"] for name in ("a", "b", "c"))
    _rule("r", [c, a, b])
    tags.update_tag(tag_id=a, name="renamed")
    [rule] = rules.list_rules(search="RENAMED")
    assert [tag["name"] for tag in rule["tags"]] == ["c", "renamed", "b"]
    assert rules.count_rules(search="renamed") == 1
    assert rules.list_rules(search="nothing") == []


def test_the_filters_are_json_text_in_the_store(job: Writer) -> None:
    tag = tags.create_tag(name="a")["id"]
    rule_id = _rule("r", [tag])
    assert _props("Rule", rule_id)["filters"] == '{"objects": ["Column"]}'
    assert rules.list_rules()[0]["filters"] == {"objects": ["Column"]}


def test_a_rule_applying_a_tag_twice_or_a_missing_one_is_refused_whole(
    job: Writer,
) -> None:
    """RonDB refused both by a key of ``rule__tag``, with its driver's
    ``IntegrityError``."""
    tag = tags.create_tag(name="a")["id"]
    with pytest.raises(ValueError, match="applied twice"):
        _rule("r", [tag, tag])
    with pytest.raises(cypher.MissingNodeError):
        _rule("r", [tag, scenario.DEAD])
    assert rules.count_rules() == 0
    assert graph().read("MATCH ()-[a:APPLIES]->() RETURN count(a) AS n") == [{"n": 0}]


def test_deleting_a_rule_takes_back_only_its_own_labels(job: Writer, ids: Ids) -> None:
    a, b = (tags.create_tag(name=name)["id"] for name in ("a", "b"))
    by_hand, by_rule = ids["public.orders.id"], ids["public.orders.total"]
    tags.attach_tag(tag_id=a, kind="column", item_id=by_hand, tagged_by="alice")
    rule_id = _rule("r", [a, b])
    tags.attach_tags_by_rule(
        rule_id=rule_id,
        tag_ids=[a, b],
        targets=[("column", by_hand), ("column", by_rule)],
    )
    assert rules.delete_rule(rule_id)
    assert tags.fetch_tags_map("column", [by_hand, by_rule]) == {
        by_hand: [{"id": a, "name": "a"}]
    }
    # b labelled only what the rule did, and no other rule applies it.
    assert tags.get_tag(b) is None and tags.get_tag(a) is not None
    assert not rules.delete_rule(rule_id)


def test_keeping_a_rules_labels_hands_them_to_its_author(job: Writer, ids: Ids) -> None:
    tag = tags.create_tag(name="a")["id"]
    column = ids["public.orders.total"]
    rule_id = _rule("r", [tag], created_by="dave")
    tags.attach_tags_by_rule(
        rule_id=rule_id, tag_ids=[tag], targets=[("column", column)]
    )
    assert rules.delete_rule(rule_id, keep_tags=True)
    label = _label(column, tag)
    assert (label["tagged_by"], label.get("rule_id")) == ("dave", None)
    assert tags.get_tag(tag) is not None
    # A new rule does not adopt the kept label.
    again = _rule("r", [tag])
    assert (
        tags.attach_tags_by_rule(
            rule_id=again, tag_ids=[tag], targets=[("column", column)]
        )
        == 0
    )
    rules.delete_rule(again)
    assert _label(column, tag)["tagged_by"] == "dave"


def test_deleting_a_rule_never_deletes_the_pii_tag(job: Writer, ids: Ids) -> None:
    pii_tag = tags.get_or_create_tag(name=tags.PII_TAG_NAME)["id"]
    rule_id = _rule("r", [pii_tag])
    tags.attach_tags_by_rule(
        rule_id=rule_id,
        tag_ids=[pii_tag],
        targets=[("column", ids["public.orders.note"])],
    )
    assert rules.delete_rule(rule_id)
    assert tags.get_tag(pii_tag) is not None


def test_a_failed_block_rolls_back_the_rule_and_its_labels(
    job: Writer, ids: Ids
) -> None:
    tag = tags.create_tag(name="a")["id"]
    with pytest.raises(scenario.Abort), graph_transaction():
        rule_id = _rule("r", [tag])
        tags.attach_tags_by_rule(
            rule_id=rule_id, tag_ids=[tag], targets=[("table", ids["public.orders"])]
        )
        raise scenario.Abort("after the writes")
    assert rules.count_rules() == 0
    assert tags.count_tag_targets(tag) == 0


# ---------------------------------------------------------------------------
# PII
# ---------------------------------------------------------------------------


def test_pii_reaches_attributes_of_a_term_through_has_attribute_and_sql_only(
    job: Writer, ids: Ids
) -> None:
    pii_tag = tags.get_or_create_tag(name=tags.PII_TAG_NAME)["id"]
    # A semantic key into the email attribute does not make it PII.
    scenario.RelateGovernanceOverlay().semantic_fk(
        ids["public.orders.customer_id"], ids["gov customer email"]
    )
    tags.insert_labels(
        "column",
        [pii_tag],
        [ids["public.orders.customer_id"], ids["public.orders.note"]],
    )
    assert pii.tag_attributes_of_tagged_columns(pii_tag) == (0, 1)
    assert tags.fetch_tags_map("column_attribute", [ids["gov customer email"]]) == {}
    # The loose note attribute has no Term, so it is left unprocessed.
    assert _props("ColumnAttribute", ids["gov loose note"])["pii_processed"] is False
    assert _props("SqlAttribute", ids["gov note digest"])["pii_processed"] is True


def test_a_pii_label_a_person_removed_does_not_come_back(job: Writer, ids: Ids) -> None:
    pii_tag = tags.get_or_create_tag(name=tags.PII_TAG_NAME)["id"]
    tags.insert_labels("column", [pii_tag], [ids["public.customers.email"]])
    assert pii.tag_attributes_of_tagged_columns(pii_tag) == (1, 1)
    tags.detach_tag(
        tag_id=pii_tag, kind="column_attribute", item_id=ids["gov customer email"]
    )
    assert pii.tag_attributes_of_tagged_columns(pii_tag) == (0, 0)


def test_clearing_values_removes_every_profile_property(job: Writer, ids: Ids) -> None:
    pii_tag = tags.get_or_create_tag(name=tags.PII_TAG_NAME)["id"]
    email = ids["public.customers.email"]
    tags.insert_labels("column", [pii_tag], [email])
    assert pii.clear_values_of_pii_columns([email, email]) == 1
    left = _props("Column", email)
    assert not set(left) & {
        "sample_values",
        "distinct_values",
        "is_unique",
        "distinct_ratio",
        "format",
    }
    assert pii.clear_values_of_pii_columns() == 0


def test_without_a_pii_tag_the_pii_reads_are_empty(job: Writer, ids: Ids) -> None:
    column = ids["public.customers.email"]
    assert pii.pii_tagged_column_ids([column]) == set()
    assert pii.clear_values_of_pii_columns() == 0
    assert pii.fetch_attributes_of_pii_columns() == []
    pii.untag_attributes_of_columns_being_deleted([column])
    assert pii.realign_sql_attribute_pii(ids["gov email domain"], None)


# ---------------------------------------------------------------------------
# Provenance (plan D29)
# ---------------------------------------------------------------------------


def test_the_classifiers_tag_and_labels_are_stamped_as_its_model(
    job: Writer, ids: Ids
) -> None:
    email = ids["public.customers.email"]
    with provenance.source(provenance.Source.MODEL, scenario.CLASSIFIER):
        pii_tag = tags.get_or_create_tag(name=tags.PII_TAG_NAME)["id"]
        tags.attach_tag(tag_id=pii_tag, kind="column", item_id=email)
    expected = ("model", scenario.CLASSIFIER, "op-1")
    created = _stamp(_props("Tag", pii_tag))
    assert (created["src"], created["src_ref"], created["gen"]) == expected
    label = _stamp(_label(email, pii_tag))
    assert (label["src"], label["src_ref"], label["gen"]) == expected

    # Found again, and attached again, by a later pass: nothing is written.
    job.operation_id = "op-2"
    assert tags.get_or_create_tag(name=" pii ")["id"] == pii_tag
    tags.attach_tag(tag_id=pii_tag, kind="column", item_id=email)
    assert _stamp(_props("Tag", pii_tag)) == created
    assert _stamp(_label(email, pii_tag)) == label


def test_a_rules_labels_are_stamped_as_the_rule(job: Writer, ids: Ids) -> None:
    tag = tags.create_tag(name="a")["id"]
    rule_id = _rule("r", [tag])
    column = ids["public.orders.total"]
    tags.attach_tags_by_rule(
        rule_id=rule_id, tag_ids=[tag], targets=[("column", column)]
    )
    label = _stamp(_label(column, tag))
    assert (label["src"], label["src_ref"]) == ("rule", rule_id)
    # The rule itself, and what it applies, are the binding's.
    assert _stamp(_props("Rule", rule_id))["src"] == "source_catalog"
    [applies] = graph().read("MATCH ()-[a:APPLIES]->() RETURN properties(a) AS p")
    assert _stamp(applies["p"])["src"] == "source_catalog"


def test_a_rename_restamps_and_keeps_the_first_gen(job: Writer) -> None:
    tag = tags.create_tag(name="a")["id"]
    first = _stamp(_props("Tag", tag))
    job.operation_id = "op-2"
    with provenance.source(provenance.Source.PERSON, "bob"):
        tags.update_tag(tag_id=tag, name="b", modified_by="bob")
    renamed = _stamp(_props("Tag", tag))
    assert (renamed["src"], renamed["src_ref"], renamed["gen"]) == (
        "person",
        "bob",
        "op-1",
    )
    assert renamed["at"] > first["at"]


def test_keeping_a_rules_labels_restamps_them_as_the_deleters(
    job: Writer, ids: Ids
) -> None:
    tag = tags.create_tag(name="a")["id"]
    column = ids["public.orders.total"]
    rule_id = _rule("r", [tag])
    tags.attach_tags_by_rule(
        rule_id=rule_id, tag_ids=[tag], targets=[("column", column)]
    )
    job.operation_id = "op-2"
    with provenance.source(provenance.Source.PERSON, "admin"):
        rules.delete_rule(rule_id, keep_tags=True)
    label = _stamp(_label(column, tag))
    assert (label["src"], label["src_ref"], label["gen"]) == ("person", "admin", "op-1")


# ---------------------------------------------------------------------------
# A read that names what it wants seeks an index
# ---------------------------------------------------------------------------


def _labelled(ids: Ids) -> dict[str, str]:
    """A tag on every kind, ``PII`` on two columns and propagated, and a rule."""
    tag = tags.create_tag(name="finance")["id"]
    pii_tag = tags.get_or_create_tag(name=tags.PII_TAG_NAME)["id"]
    for kind, name in (
        ("term", "gov Customer"),
        ("table", "public.orders"),
        ("column", "public.orders.total"),
        ("column_attribute", "gov customer email"),
        ("sql_attribute", "gov email domain"),
    ):
        tags.insert_labels(kind, [tag], [ids[name]])
    tags.insert_labels(
        "column", [pii_tag], [ids["public.customers.email"], ids["public.orders.note"]]
    )
    rule_id = _rule("r", [tag])
    tags.attach_tags_by_rule(
        rule_id=rule_id, tag_ids=[tag], targets=[("column", ids["public.orders.id"])]
    )
    return {"tag": tag, "pii": pii_tag, "rule": rule_id}


def test_a_read_or_write_by_id_name_or_key_scans_no_label(
    job: Writer, ids: Ids
) -> None:
    made = _labelled(ids)
    tag, pii_tag, rule_id = made["tag"], made["pii"], made["rule"]
    email, note = ids["public.customers.email"], ids["public.orders.note"]
    calls = {
        "get_tag": lambda: tags.get_tag(tag),
        "get_tag_by_name": lambda: tags.get_tag_by_name("finance"),
        "get_or_create_tag": lambda: tags.get_or_create_tag(name="new"),
        "existing_tag_ids": lambda: tags.existing_tag_ids([tag, scenario.DEAD]),
        "list_tag_targets": lambda: tags.list_tag_targets(tag, skip=1, limit=2),
        "count_tag_targets": lambda: tags.count_tag_targets(tag),
        "fetch_tags_map": lambda: tags.fetch_tags_map("column", [email, note]),
        "create_tag": lambda: tags.create_tag(name="other"),
        "update_tag": lambda: tags.update_tag(tag_id=tag, name="money"),
        "attach_tag": lambda: tags.attach_tag(
            tag_id=tag, kind="column_attribute", item_id=ids["gov archived email"]
        ),
        "attach_tags_by_rule": lambda: tags.attach_tags_by_rule(
            rule_id=rule_id, tag_ids=[tag], targets=[("column", note)]
        ),
        "detach_tag": lambda: tags.detach_tag(tag_id=tag, kind="column", item_id=note),
        "pii_tagged_column_ids": lambda: pii.pii_tagged_column_ids([email, note]),
        "fetch_attributes_of_pii_columns": lambda: (
            pii.fetch_attributes_of_pii_columns()
        ),
        "fetch_attributes_of_pii_columns(ids)": lambda: (
            pii.fetch_attributes_of_pii_columns([email])
        ),
        "clear_values_of_pii_columns": lambda: pii.clear_values_of_pii_columns(),
        "mark_columns_pii_processed": lambda: pii.mark_columns_pii_processed([email]),
        "tag_attributes_of_tagged_columns": lambda: (
            pii.tag_attributes_of_tagged_columns(pii_tag)
        ),
        "realign_sql_attribute_pii": lambda: pii.realign_sql_attribute_pii(
            ids["gov email domain"], pii_tag
        ),
        "untag_attributes_of_columns_being_deleted": lambda: (
            pii.untag_attributes_of_columns_being_deleted([note])
        ),
        "create_rule": lambda: _rule("s", [tag]),
        "update_rule": lambda: rules.update_rule(rule_id=rule_id, name="q"),
        "delete_rule": lambda: rules.delete_rule(rule_id),
        "delete_tag": lambda: tags.delete_tag(tag),
    }
    found = {name: support.scans(job, call) for name, call in calls.items()}
    assert {name: scans for name, scans in found.items() if scans} == {}


def test_a_list_of_every_tag_or_rule_is_the_only_read_that_scans(
    job: Writer, ids: Ids
) -> None:
    """The check above can see a scan: these read a whole label by contract."""
    _labelled(ids)
    for read in (tags.list_tags, tags.count_tags, rules.list_rules, rules.count_rules):
        assert support.scans(job, read), read.__name__


# ---------------------------------------------------------------------------
# The surface
# ---------------------------------------------------------------------------


def test_tags_lacks_only_the_two_functions_that_take_sql_statements() -> None:
    from auto_ontology.dal import tags as sql_tags
    from auto_ontology.dal.tests.test_dal_surface import _public_surface

    assert set(_public_surface(sql_tags)) - set(_public_surface(tags)) == {
        "apply_labels_now_matched",
        "remove_labels_no_longer_matched",
    }
