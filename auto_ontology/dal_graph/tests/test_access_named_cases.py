# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Zones, groups and owners on relate: each access rule and each denial, by name.

A mistake here shows up as one member seeing or editing what another may, so
every way a grant can fail to reach, and every id that must not count as an
edit subject, has a test of its own. The rest are what SQL gave without being
asked: a NOT NULL, a unique key, a cascade, and where this port departs from
RonDB on purpose. Each test runs in a job's binding on a new store of its own.
"""

from __future__ import annotations

import uuid
from collections.abc import Iterator
from pathlib import Path

import pytest
import relate
from fastapi import HTTPException, Request

from auto_ontology.dal_graph import groups, owners, users, zones
from auto_ontology.dal_graph import datasources as ds
from auto_ontology.dal_graph.catalog.store import db as catalog_db
from auto_ontology.dal_graph.tests import support
from auto_ontology.hopsworks.identity import Caller
from auto_ontology.server import owners as server_owners
from auto_ontology.store import cypher, graph_schema, provenance
from auto_ontology.store.context import graph
from auto_ontology.store.writer import Writer

MISSING = "00000000-0000-4000-8000-00000000dead"


@pytest.fixture
def job(tmp_path: Path) -> Iterator[Writer]:
    from auto_ontology.infra.mysql import store_configured

    if not store_configured():
        pytest.skip("MYSQL_* not set: the history and the lease are in RonDB")
    with support.graph_job(tmp_path) as writer:
        yield writer


def _node(label: str, **values: object) -> str:
    return cypher.merge_node(graph_schema.node(label), values)


def _other(label: str, **props: object) -> str:
    """A node of another group's label, stamped as that group would."""
    node_id = str(uuid.uuid4())
    # The node keys of the terms group's labels: every part must be set; and
    # the analyses group's NOT NULL flags.
    keys = {
        "Term": {"source": "semantic"},
        "ColumnAttribute": {
            "source": "semantic",
            "source_column": "",
            "term_name": "",
            "table_id": "",
        },
        "SqlAttribute": {"certified": False, "pii_processed": False},
    }.get(label, {})
    with provenance.source(provenance.Source.MODEL, "access-test"):
        cypher.write(
            f"CREATE (n:{label}) SET n = $props SET n += $prov",
            props={"id": node_id, **keys, **props},
        )
    return node_id


@pytest.fixture
def catalog(job: Writer) -> dict[str, str]:
    """Two databases, each with two schemas of two tables, as ``db1.sch1.t1``."""
    ids: dict[str, str] = {}
    for d in (1, 2):
        ids[f"db{d}"] = _node("Database", name=f"db{d}")
        for s in (1, 2):
            schema = _node("Schema", database_id=ids[f"db{d}"], name=f"sch{s}")
            ids[f"db{d}.sch{s}"] = schema
            for t in (1, 2):
                ids[f"db{d}.sch{s}.t{t}"] = _node(
                    "Table", schema_id=schema, name=f"t{t}"
                )
    return ids


def _zone(name: str, *items: str) -> str:
    return zones.create_zone(
        name=name, description=None, color="#fff", item_ids=list(items)
    )["id"]


def _tables(found: dict[str, set[str]] | None) -> set[str]:
    assert found is not None
    return found["table_ids"]


# ---------------------------------------------------------------------------
# What a set of zones grants
# ---------------------------------------------------------------------------


def test_a_database_grant_admits_its_schemas_and_their_tables(
    catalog: dict[str, str],
) -> None:
    got = users.get_accessible_catalog_ids_for_zones([_zone("z", catalog["db1"])])
    assert got == {
        "db_ids": {catalog["db1"]},
        "schema_ids": {catalog["db1.sch1"], catalog["db1.sch2"]},
        "table_ids": {catalog[f"db1.sch{s}.t{t}"] for s in (1, 2) for t in (1, 2)},
    }


def test_a_schema_grant_admits_its_database_and_its_tables(
    catalog: dict[str, str],
) -> None:
    got = users.get_accessible_catalog_ids_for_zones([_zone("z", catalog["db1.sch1"])])
    assert got == {
        "db_ids": {catalog["db1"]},
        "schema_ids": {catalog["db1.sch1"]},
        "table_ids": {catalog["db1.sch1.t1"], catalog["db1.sch1.t2"]},
    }


def test_a_table_grant_does_not_admit_its_sibling_tables(
    catalog: dict[str, str],
) -> None:
    got = users.get_accessible_catalog_ids_for_zones(
        [_zone("z", catalog["db1.sch1.t1"])]
    )
    assert got == {
        "db_ids": {catalog["db1"]},
        "schema_ids": {catalog["db1.sch1"]},
        "table_ids": {catalog["db1.sch1.t1"]},
    }


def test_a_grant_never_reaches_another_database(catalog: dict[str, str]) -> None:
    got = users.get_accessible_catalog_ids_for_zones([_zone("z", catalog["db1"])])
    assert catalog["db2"] not in got["db_ids"]
    assert not {catalog["db2.sch1"], catalog["db2.sch2"]} & got["schema_ids"]
    assert (
        not {catalog[f"db2.sch{s}.t{t}"] for s in (1, 2) for t in (1, 2)}
        & got["table_ids"]
    )


def test_no_zone_an_unknown_zone_and_an_empty_zone_grant_nothing(
    catalog: dict[str, str],
) -> None:
    nothing = {"db_ids": set(), "schema_ids": set(), "table_ids": set()}
    empty = _zone("empty")
    assert users.get_accessible_catalog_ids_for_zones([]) == nothing
    assert users.get_accessible_catalog_ids_for_zones([MISSING]) == nothing
    assert users.get_accessible_catalog_ids_for_zones([empty]) == nothing
    assert users.resolve_accessible_catalog_ids([]) == nothing


def test_none_is_the_whole_catalog_and_a_prior_result_is_returned_as_is(
    catalog: dict[str, str],
) -> None:
    assert users.resolve_accessible_catalog_ids(None) is None
    prior = {"db_ids": set(), "schema_ids": set(), "table_ids": {"sentinel"}}
    assert users.resolve_accessible_catalog_ids(["ignored"], prior) is prior


def test_a_group_or_an_owner_grants_no_catalog_access(catalog: dict[str, str]) -> None:
    """Access is zones only: membership and ownership reach no table."""
    groups.create_group(
        name="g", description=None, color="#000", role="admin", user_ids=["alice"]
    )
    ds.patch_catalog_node(catalog["db1.sch1.t1"], {"owner_id": "alice"})
    nothing = {"db_ids": set(), "schema_ids": set(), "table_ids": set()}
    assert users.get_accessible_catalog_ids_for_zones([]) == nothing
    assert ds.fetch_databases([]) == []


def test_a_member_outside_a_zone_sees_none_of_its_catalog(
    catalog: dict[str, str],
) -> None:
    """The catalog reads scoped by a member's zones show what the zones grant."""
    music = _zone("music", catalog["db2"])
    rentals = _zone("rentals", catalog["db1.sch1.t1"])
    assert [d["name"] for d in ds.fetch_databases([rentals])] == ["db1"]
    assert [d["name"] for d in ds.fetch_databases([music])] == ["db2"]
    assert ds.fetch_schemas_for_database(catalog["db1"], [music]) is None
    listed = ds.fetch_tables_for_schema(catalog["db1.sch1"], zone_ids=[rentals])
    assert [t["id"] for t in listed] == [catalog["db1.sch1.t1"]]


# ---------------------------------------------------------------------------
# Which zones a table shows
# ---------------------------------------------------------------------------


def test_a_viewer_never_sees_a_disabled_zone(catalog: dict[str, str]) -> None:
    retired = _zone("retired", catalog["db1"])
    zones.set_zone_enabled(retired, False)
    assert zones.fetch_table_zones_map([retired]) == {}
    admin = zones.fetch_table_zones_map(None)
    assert {zone["enabled"] for chips in admin.values() for zone in chips} == {False}
    assert set(admin) == {catalog[f"db1.sch{s}.t{t}"] for s in (1, 2) for t in (1, 2)}


def test_a_viewer_sees_only_the_zones_they_are_in(catalog: dict[str, str]) -> None:
    mine = _zone("mine", catalog["db1.sch1.t1"])
    theirs = _zone("theirs", catalog["db1.sch1"])
    seen = zones.fetch_table_zones_map([mine])
    assert {t: [z["id"] for z in chips] for t, chips in seen.items()} == {
        catalog["db1.sch1.t1"]: [mine]
    }
    everyone = zones.fetch_table_zones_map(None)
    assert [z["id"] for z in everyone[catalog["db1.sch1.t1"]]] == [mine, theirs]
    assert [z["id"] for z in everyone[catalog["db1.sch1.t2"]]] == [theirs]


def test_table_ids_never_widen_what_the_zones_allow(catalog: dict[str, str]) -> None:
    mine = _zone("mine", catalog["db1.sch1.t1"])
    _zone("theirs", catalog["db2"])
    asked = [catalog["db1.sch1.t1"], catalog["db2.sch1.t1"], catalog["db1.sch1.t2"]]
    seen = zones.fetch_table_zones_map([mine], table_ids=asked)
    assert list(seen) == [catalog["db1.sch1.t1"]]
    assert zones.fetch_table_zones_map([mine], table_ids=[catalog["db2.sch1.t1"]]) == {}
    assert zones.fetch_table_zones_map([], table_ids=asked) == {}


def test_a_zone_that_covers_a_table_twice_is_listed_once(
    catalog: dict[str, str],
) -> None:
    both = _zone("both", catalog["db1"], catalog["db1.sch1"], catalog["db1.sch1.t1"])
    seen = zones.fetch_table_zones_map([both], table_ids=[catalog["db1.sch1.t1"]])
    assert seen == {
        catalog["db1.sch1.t1"]: [
            {"id": both, "name": "both", "color": "#fff", "enabled": True}
        ]
    }


# ---------------------------------------------------------------------------
# Zone writes
# ---------------------------------------------------------------------------


def test_a_deleted_table_or_schema_takes_its_grant_with_it(
    catalog: dict[str, str],
) -> None:
    """A dangling grant is an access-control bug: the cascade on ``zone_target``."""
    zone = _zone("z", catalog["db1.sch1.t1"], catalog["db2.sch2"])
    catalog_db.delete_table(catalog["db1.sch1.t1"])
    catalog_db.delete_schema(catalog["db2.sch2"])
    assert zones.get_zone_by_id(zone)["items"] == []
    assert users.get_accessible_catalog_ids_for_zones([zone])["table_ids"] == set()
    assert graph().read("MATCH (:Zone)-[r:ZONE_OF]->() RETURN count(r) AS n") == [
        {"n": 0}
    ]


def test_the_name_rule_is_per_database_and_ignores_case_and_spaces(
    catalog: dict[str, str],
) -> None:
    _zone("Sales", catalog["db1.sch1"])
    with pytest.raises(ValueError):
        _zone("  sALES ", catalog["db1.sch2.t1"])
    assert _zone("Sales", catalog["db2"])
    with pytest.raises(ValueError):
        zones.update_zone(
            zone_id=_zone("Other", catalog["db1"]),
            updates={"name": "sales"},
            item_ids=None,
        )


def test_the_name_rule_trims_spaces_as_mysql_did(catalog: dict[str, str]) -> None:
    """The stored key is ``lower(trim(name))``, which strips spaces only; the
    name asked for is stripped of all whitespace. A tab is kept on the one side
    and dropped on the other, as on RonDB."""
    _zone("Tabbed\t", catalog["db1"])
    assert _zone("tabbed", catalog["db1"])
    with pytest.raises(ValueError):
        _zone("Tabbed\t", catalog["db1"])
    _zone("Sales", catalog["db1"])
    with pytest.raises(ValueError):
        _zone("Sales\t", catalog["db1"])


def test_a_name_whose_items_reach_no_database_conflicts_with_every_zone(
    catalog: dict[str, str],
) -> None:
    _zone("Sales", catalog["db1"])
    with pytest.raises(ValueError):
        _zone("sales")
    with pytest.raises(ValueError):
        _zone("sales", MISSING)


def test_replacing_items_keeps_the_stamp_of_an_item_that_stays(
    job: Writer, catalog: dict[str, str]
) -> None:
    job.operation_id = "op-1"
    zone = _zone("z", catalog["db1"], catalog["db2.sch1"])
    job.operation_id = "op-2"
    updated = zones.update_zone(
        zone_id=zone, updates={}, item_ids=[catalog["db2.sch1"], catalog["db2"]]
    )
    assert {i["id"] for i in updated["items"]} == {catalog["db2.sch1"], catalog["db2"]}
    gens = {
        row["id"]: row["gen"]
        for row in graph().read(
            "MATCH (:Zone)-[r:ZONE_OF]->(n) RETURN n.id AS id, r.gen AS gen"
        )
    }
    assert gens == {catalog["db2.sch1"]: "op-1", catalog["db2"]: "op-2"}
    zone_gen = graph().read("MATCH (z:Zone) RETURN z.gen AS gen, z.at AS at")
    assert zone_gen[0]["gen"] == "op-1"


def test_none_items_leave_membership_and_an_empty_list_clears_it(
    catalog: dict[str, str],
) -> None:
    zone = _zone("z", catalog["db1"])
    kept = zones.update_zone(zone_id=zone, updates={"description": "x"}, item_ids=None)
    assert [i["id"] for i in kept["items"]] == [catalog["db1"]]
    assert kept["description"] == "x"
    cleared = zones.update_zone(zone_id=zone, updates={}, item_ids=[])
    assert cleared["items"] == []


def test_create_returns_the_linked_ids_in_the_order_given(
    catalog: dict[str, str],
) -> None:
    given = [catalog["db2.sch1.t1"], MISSING, catalog["db1"], catalog["db2.sch1.t1"]]
    zone = zones.create_zone(name="z", description=None, color="#fff", item_ids=given)
    assert zone["items"] == [catalog["db2.sch1.t1"], catalog["db1"]]
    assert zone["enabled"] is True and zone["label"] == "Zone"


def test_a_missing_zone_reads_as_none(catalog: dict[str, str]) -> None:
    assert zones.get_zone_by_id(MISSING) is None
    assert zones.delete_zone(MISSING) is False
    assert zones.set_zone_enabled(MISSING, False) is None
    assert zones.update_zone(zone_id=MISSING, updates={}, item_ids=[]) is None


def test_a_zone_name_and_enabled_are_not_null(catalog: dict[str, str]) -> None:
    zone = _zone("z", catalog["db1"])
    with pytest.raises(relate.IntegrityError):
        zones.update_zone(zone_id=zone, updates={"name": None}, item_ids=None)
    with pytest.raises(relate.IntegrityError):
        zones.set_zone_enabled(zone, None)  # type: ignore[arg-type]
    assert zones.get_zone_by_id(zone)["name"] == "z"


# ---------------------------------------------------------------------------
# Groups
# ---------------------------------------------------------------------------


def _accounts() -> list[str]:
    return [
        row["id"]
        for row in graph().read("MATCH (a:Account) RETURN a.id AS id ORDER BY a.id")
    ]


def test_an_account_exists_while_a_group_has_it(job: Writer) -> None:
    first = groups.create_group(
        name="first", description=None, color="#000", role="viewer", user_ids=["a", "b"]
    )
    second = groups.create_group(
        name="second", description=None, color="#000", role="viewer", user_ids=["b"]
    )
    assert _accounts() == ["a", "b"]
    groups.update_group(group_id=first["id"], updates={}, user_ids=["c"])
    assert _accounts() == ["b", "c"]
    assert groups.delete_group(second["id"]) is True
    assert _accounts() == ["c"]
    assert groups.delete_group(second["id"]) is False


def test_a_member_of_no_group_belongs_to_none(job: Writer) -> None:
    group = groups.create_group(
        name="g", description=None, color="#000", role="admin", user_ids=["alice"]
    )
    assert groups.groups_for_user("bob") == []
    assert groups.groups_for_user(group["id"]) == []
    assert [g["id"] for g in groups.groups_for_user("alice")] == [group["id"]]
    groups.update_group(group_id=group["id"], updates={}, user_ids=[])
    assert groups.groups_for_user("alice") == []
    assert groups.list_users_and_groups()["users"] == []


def test_a_group_name_collides_case_insensitively(job: Writer) -> None:
    groups.create_group(
        name="Finance", description=None, color="#000", role="admin", user_ids=[]
    )
    with pytest.raises(groups.GroupNameTaken):
        groups.create_group(
            name="  finance ",
            description=None,
            color="#111",
            role="viewer",
            user_ids=[],
        )
    other = groups.create_group(
        name="Legal", description=None, color="#000", role="admin", user_ids=[]
    )
    with pytest.raises(groups.GroupNameTaken):
        groups.update_group(
            group_id=other["id"], updates={"name": "FINANCE"}, user_ids=None
        )
    assert groups.update_group(
        group_id=other["id"], updates={"name": "legal"}, user_ids=None
    )


def test_a_name_race_lost_at_the_node_key_is_still_name_taken(
    job: Writer, monkeypatch: pytest.MonkeyPatch
) -> None:
    groups.create_group(
        name="Finance", description=None, color="#000", role="viewer", user_ids=[]
    )
    monkeypatch.setattr(groups, "_name_taken", lambda name, **kwargs: False)
    with pytest.raises(groups.GroupNameTaken):
        groups.create_group(
            name="FINANCE ",
            description=None,
            color="#111",
            role="viewer",
            user_ids=["x"],
        )
    assert [g["name"] for g in groups.list_groups()] == ["Finance"]
    assert _accounts() == []


def test_a_member_given_twice_is_refused_and_nothing_is_written(job: Writer) -> None:
    """RonDB refused it at the membership's primary key with an IntegrityError;
    here it is a ``ValueError`` before any write."""
    with pytest.raises(ValueError, match="more than once"):
        groups.create_group(
            name="g", description=None, color="#000", role="admin", user_ids=["a", "a"]
        )
    assert groups.list_groups() == []
    group = groups.create_group(
        name="g", description=None, color="#000", role="admin", user_ids=["a"]
    )
    with pytest.raises(ValueError, match="more than once"):
        groups.update_group(
            group_id=group["id"], updates={"color": "#fff"}, user_ids=["b", "b"]
        )
    assert groups.get_group(group["id"])["color"] == "#000"
    assert _accounts() == ["a"]


def test_an_update_names_only_what_a_group_has(job: Writer) -> None:
    """RonDB failed to compile an UPDATE of an unknown column, or wrote an id
    or a creation time; here any key but the four is a ``ValueError``."""
    group = groups.create_group(
        name="g", description=None, color="#000", role="admin", user_ids=[]
    )
    for key in ("id", "created", "nickname"):
        with pytest.raises(ValueError, match="Cannot update"):
            groups.update_group(group_id=group["id"], updates={key: "x"}, user_ids=None)
    with pytest.raises(ValueError, match="Role must be"):
        groups.update_group(
            group_id=group["id"], updates={"role": "owner"}, user_ids=None
        )


def test_updating_a_missing_group_writes_nothing(job: Writer) -> None:
    assert (
        groups.update_group(group_id=MISSING, updates={"color": "#fff"}, user_ids=["u"])
        is None
    )
    assert _accounts() == []


def test_a_group_color_is_not_null(job: Writer) -> None:
    with pytest.raises(relate.IntegrityError):
        groups.create_group(
            name="g",
            description=None,
            color=None,
            role="admin",
            user_ids=[],  # type: ignore[arg-type]
        )
    group = groups.create_group(
        name="g", description=None, color="#000", role="admin", user_ids=[]
    )
    with pytest.raises(relate.IntegrityError):
        groups.update_group(
            group_id=group["id"], updates={"color": None}, user_ids=None
        )


# ---------------------------------------------------------------------------
# Owners and the edit check
# ---------------------------------------------------------------------------


def _request(caller: Caller) -> Request:
    request = Request(
        {"type": "http", "method": "PATCH", "path": "/api/terms/t", "headers": []}
    )
    request.state.caller = caller
    return request


def test_the_owner_of_a_database_schema_table_and_term_is_read(
    catalog: dict[str, str],
) -> None:
    term = _other("Term", name="Customer", owner_id="carol")
    for node_id, owner in (
        (catalog["db1"], "alice"),
        (catalog["db1.sch1"], "bob"),
        (catalog["db1.sch1.t1"], "group-id"),
    ):
        ds.patch_catalog_node(node_id, {"owner_id": owner})
    assert owners.edit_subject(catalog["db1"]) == owners.EditSubject(
        "catalog:edit", "alice"
    )
    assert owners.edit_subject(catalog["db1.sch1"]).owner_id == "bob"
    assert owners.edit_subject(catalog["db1.sch1.t1"]).owner_id == "group-id"
    assert owners.edit_subject(catalog["db1.sch1.t2"]) == owners.EditSubject(
        "catalog:edit", None
    )
    assert owners.edit_subject(term).owner_id == "carol"


def test_an_attribute_or_a_column_is_editable_with_no_owner_consulted(
    catalog: dict[str, str],
) -> None:
    """A SQL attribute keeps an owner the check must not read: its owner would
    otherwise be admitted to edit it."""
    column = _node("Column", table_id=catalog["db1.sch1.t1"], name="c")
    attribute = _other("ColumnAttribute", name="a", owner_id="mallory")
    sql_attribute = _other("SqlAttribute", name="s", owner_id="mallory")
    for node_id in (column, attribute, sql_attribute):
        assert owners.edit_subject(node_id) == owners.EditSubject("catalog:edit", None)


def test_every_node_an_edit_route_writes_is_an_edit_subject(
    catalog: dict[str, str],
) -> None:
    """The routes check an edit only when ``edit_subject`` names the node:
    ``PATCH /api/nodes/{id}`` and the tag target routes are open to readers,
    so a label missing here is an edit a reader makes unchecked."""
    from auto_ontology.dal_graph.datasources import _NODE_LABELS
    from auto_ontology.dal_graph.tags import _TARGET_LABELS

    ids = {
        "Database": catalog["db1"],
        "Schema": catalog["db1.sch1"],
        "Table": catalog["db1.sch1.t1"],
        "Column": _node("Column", table_id=catalog["db1.sch1.t1"], name="c"),
    }
    for label in ("Term", "ColumnAttribute", "SqlAttribute"):
        ids[label] = _other(label, name=label.lower())
    for label in {*_NODE_LABELS, *_TARGET_LABELS.values()}:
        assert owners.edit_subject(ids[label]) is not None, label


def test_a_zone_group_tag_account_or_unknown_id_is_no_edit_subject(
    catalog: dict[str, str],
) -> None:
    zone = _zone("z", catalog["db1"])
    group = groups.create_group(
        name="g", description=None, color="#000", role="admin", user_ids=["alice"]
    )
    tag = _other("Tag", name="PII", name_key="pii", owner_id="alice")
    for node_id in (zone, group["id"], tag, "alice", MISSING, ""):
        assert owners.edit_subject(node_id) is None


def test_a_reader_edits_only_what_they_own_by_name(catalog: dict[str, str]) -> None:
    """Ownership by a group admits none of its members: the check compares
    the stored id with the caller's username."""
    group = groups.create_group(
        name="g", description=None, color="#000", role="viewer", user_ids=["observer"]
    )
    ds.patch_catalog_node(catalog["db1.sch1.t1"], {"owner_id": "observer"})
    ds.patch_catalog_node(catalog["db1.sch1.t2"], {"owner_id": group["id"]})
    observer = _request(Caller("observer", "reader"))
    server_owners.enforce_edit(observer, owners.edit_subject(catalog["db1.sch1.t1"]))
    for refused in ("db1.sch1.t2", "db1.sch2.t1", "db1"):
        with pytest.raises(HTTPException) as raised:
            server_owners.enforce_edit(observer, owners.edit_subject(catalog[refused]))
        assert raised.value.status_code == 403
    with pytest.raises(HTTPException) as raised:
        server_owners.enforce_edit(
            _request(Caller("other", "reader")),
            owners.edit_subject(catalog["db1.sch1.t1"]),
        )
    assert raised.value.status_code == 403


def test_a_deleted_group_leaves_its_id_as_the_owner(catalog: dict[str, str]) -> None:
    group = groups.create_group(
        name="g", description=None, color="#000", role="admin", user_ids=[]
    )
    ds.patch_catalog_node(catalog["db1"], {"owner_id": group["id"]})
    groups.delete_group(group["id"])
    assert owners.edit_subject(catalog["db1"]).owner_id == group["id"]


# ---------------------------------------------------------------------------
# The schema and the plans
# ---------------------------------------------------------------------------


def test_the_access_step_declares_its_constraints(job: Writer) -> None:
    names = {row["name"] for row in graph().read("SHOW CONSTRAINTS")}
    assert {
        "zone_id",
        "zone_name",
        "zone_enabled",
        "user_group_id",
        "user_group_key",
        "user_group_color",
        "user_group_role",
        "account_key",
    } <= names


def test_a_read_by_id_or_key_scans_no_label(
    job: Writer, catalog: dict[str, str]
) -> None:
    support.index_foreign_lookups()
    zone = _zone("z", catalog["db1"], catalog["db2.sch1"], catalog["db2.sch2.t1"])
    group = groups.create_group(
        name="g", description=None, color="#000", role="admin", user_ids=["alice"]
    )
    table = catalog["db1.sch1.t1"]
    point_reads = {
        "get_accessible_catalog_ids_for_zones": lambda: (
            users.get_accessible_catalog_ids_for_zones([zone])
        ),
        "fetch_table_zones_map[viewer]": lambda: zones.fetch_table_zones_map([zone]),
        "fetch_table_zones_map[viewer, tables]": lambda: zones.fetch_table_zones_map(
            [zone], table_ids=[table]
        ),
        "get_zone_by_id": lambda: zones.get_zone_by_id(zone),
        "create_zone": lambda: zones.create_zone(
            name="other", description=None, color="#fff", item_ids=[catalog["db2"]]
        ),
        "update_zone": lambda: zones.update_zone(
            zone_id=zone, updates={"name": "y"}, item_ids=[table]
        ),
        "set_zone_enabled": lambda: zones.set_zone_enabled(zone, False),
        "get_group": lambda: groups.get_group(group["id"]),
        "groups_for_user": lambda: groups.groups_for_user("alice"),
        "create_group": lambda: groups.create_group(
            name="h", description=None, color="#000", role="admin", user_ids=["bob"]
        ),
        "update_group": lambda: groups.update_group(
            group_id=group["id"], updates={"name": "G"}, user_ids=["carol"]
        ),
        "edit_subject": lambda: owners.edit_subject(table),
        "edit_subject[unknown]": lambda: owners.edit_subject(MISSING),
        "delete_group": lambda: groups.delete_group(group["id"]),
        "delete_zone": lambda: zones.delete_zone(zone),
    }
    found = {name: support.scans(job, read) for name, read in point_reads.items()}
    assert {name: scans for name, scans in found.items() if scans} == {}


def test_a_read_of_every_zone_or_group_is_the_only_one_that_scans(
    job: Writer, catalog: dict[str, str]
) -> None:
    _zone("z", catalog["db1"])
    assert support.scans(job, zones.list_zones)
    assert support.scans(job, groups.list_groups)
    assert support.scans(job, lambda: zones.fetch_table_zones_map(None))
