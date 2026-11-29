# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Every read of the access group at the reference size, on relate and on RonDB.

Not collected with the suite. Run it by naming the file, with the suite's
environment:

    uv run pytest auto_ontology/dal_graph/tests/access_timing.py -s -p no:cacheprovider

The catalog is the catalog group's reference one without its keys, joins and
tags (:mod:`.catalog_timing`): 3 databases of 5 schemas of 100 tables of 23
columns, and a term for every fifth table. On it hang 68 zones, one per
database, one per schema and 50 of a single table, named so that each name is
held by about seven zones, and 20 groups of 25 members among 200 accounts.
Each read runs 20 times on each store, after one run that is not counted; the
table prints the median and the worst in milliseconds.
"""

from __future__ import annotations

import importlib
import random
import time
import uuid
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest

from auto_ontology.dal_graph.tests import catalog_timing, support
from auto_ontology.store import cypher, graph_schema

Catalog = dict[str, list[dict[str, Any]]]


def _access(catalog: Catalog, seed: int = 11) -> Catalog:
    rng = random.Random(seed)

    def uid() -> str:
        return str(uuid.UUID(int=rng.getrandbits(128), version=4))

    zones: list[dict[str, Any]] = []
    targets: list[dict[str, Any]] = []
    for kind, rows in (
        ("database", catalog["databases"]),
        ("schema", catalog["schemas"]),
        ("table", rng.sample(catalog["tables"], 50)),
    ):
        for row in rows:
            zone = {
                "id": uid(),
                "name": f"timing zone {len(zones) % 10}",
                "color": "#fff",
                "enabled": True,
            }
            zones.append(zone)
            targets.append({"zone_id": zone["id"], f"{kind}_id": row["id"]})
    accounts = [f"timing-user-{a}" for a in range(200)]
    groups = [
        {
            "id": uid(),
            "name": f"timing group {g}",
            "color": "#000",
            "role": "viewer" if g % 2 else "admin",
        }
        for g in range(20)
    ]
    members = [
        {"group_id": group["id"], "user_id": user_id}
        for group in groups
        for user_id in rng.sample(accounts, 25)
    ]
    return {"zones": zones, "targets": targets, "groups": groups, "members": members}


def _load_relate(catalog: Catalog, access: Catalog) -> None:
    for label, key in (
        ("Database", "databases"),
        ("Schema", "schemas"),
        ("Table", "tables"),
        ("Column", "columns"),
    ):
        model = graph_schema.node(label)
        statement = "UNWIND $rows AS row\n"
        if model.parent is not None:
            statement += f"MATCH (p:{model.parent[0]} {{id: row.{model.parent[1]}}})\n"
        statement += f"CREATE (n:{label}) SET n = row SET n += $prov\n"
        if model.parent is not None:
            statement += "CREATE (p)-[c:CONTAINS]->(n) SET c += $prov"
        cypher.write_rows(statement, [model.created(row) for row in catalog[key]])
    support.index_foreign_lookups()
    cypher.write_rows(
        "UNWIND $rows AS row CREATE (m:Term) SET m = row SET m += $prov",
        catalog["terms"],
    )
    zone = graph_schema.node(graph_schema.ZONE)
    cypher.write_rows(
        "UNWIND $rows AS row CREATE (z:Zone) SET z = row SET z += $prov",
        [zone.created(row) for row in access["zones"]],
    )
    for kind, label in (
        ("database", "Database"),
        ("schema", "Schema"),
        ("table", "Table"),
    ):
        cypher.write_rows(
            "UNWIND $rows AS row MATCH (z:Zone {id: row.zone_id})\n"
            f"MATCH (n:{label} {{id: row.target}})\n"
            "CREATE (z)-[r:ZONE_OF]->(n) SET r += $prov",
            [
                {"zone_id": t["zone_id"], "target": t[f"{kind}_id"]}
                for t in access["targets"]
                if f"{kind}_id" in t
            ],
        )
    group = graph_schema.node(graph_schema.GROUP)
    cypher.write_rows(
        "UNWIND $rows AS row CREATE (g:Group) SET g = row SET g += $prov",
        [group.created(row) for row in access["groups"]],
    )
    cypher.write_rows(
        "UNWIND $rows AS row MATCH (g:Group {id: row.group_id})\n"
        "MERGE (a:Account {id: row.user_id}) ON CREATE SET a += $prov\n"
        "CREATE (g)-[r:HAS_MEMBER]->(a) SET r += $prov",
        access["members"],
    )


def _rondb_rows(catalog: Catalog, access: Catalog) -> list[tuple[Any, list]]:
    from auto_ontology.dal import schema as s

    return [
        (s.catalog_database, catalog["databases"]),
        (s.catalog_schema, catalog["schemas"]),
        (s.catalog_table, catalog["tables"]),
        (s.catalog_column, catalog["columns"]),
        (s.term, catalog["terms"]),
        (s.zone, access["zones"]),
        (
            s.zone_target,
            [
                {
                    "id": str(uuid.uuid4()),
                    "zone_id": target["zone_id"],
                    **{
                        f"{kind}_id": target.get(f"{kind}_id")
                        for kind in ("database", "schema", "table")
                    },
                }
                for target in access["targets"]
            ],
        ),
        (s.user_group, access["groups"]),
        (s.user_group__member, access["members"]),
    ]


def _load_rondb(catalog: Catalog, access: Catalog) -> None:
    from auto_ontology.dal.session import store

    for table, rows in _rondb_rows(catalog, access):
        for batch in cypher.batches(rows, 1000):
            store().query_write(table.insert(), batch)


def _unload_rondb(catalog: Catalog, access: Catalog) -> None:
    """Children first, a batch per transaction, as the catalog timing does."""
    from auto_ontology.dal import schema as s
    from auto_ontology.dal.session import store

    for table, rows, size in (
        (s.user_group, access["groups"], 50),
        (s.zone, access["zones"], 50),
        (s.term, catalog["terms"], 500),
        (s.catalog_column, catalog["columns"], 500),
        (s.catalog_table, catalog["tables"], 500),
        (s.catalog_schema, catalog["schemas"], 500),
        (s.catalog_database, catalog["databases"], 500),
    ):
        for batch in cypher.batches([row["id"] for row in rows], size):
            store().query_write(table.delete().where(table.c.id.in_(batch)))


def _reads(
    catalog: Catalog, access: Catalog, prefix: str
) -> list[tuple[str, Callable[[], Any]]]:
    """``(name, call)`` for every read of the group, on the modules under
    *prefix*: ``auto_ontology.dal`` or ``auto_ontology.dal_graph``."""
    zones = importlib.import_module(f"{prefix}.zones")
    users = importlib.import_module(f"{prefix}.users")
    groups = importlib.import_module(f"{prefix}.groups")
    owners = importlib.import_module(f"{prefix}.owners")
    database_zone = access["zones"][0]["id"]
    schema_zone = access["zones"][3]["id"]
    table_zones = [zone["id"] for zone in access["zones"][18:28]]
    every_zone = [zone["id"] for zone in access["zones"]]
    some_tables = [
        table["id"] for table in catalog["tables"][:: len(catalog["tables"]) // 20]
    ]
    group = access["groups"][0]["id"]
    member = access["members"][0]["user_id"]
    return [
        (
            "get_accessible_catalog_ids_for_zones[database]",
            lambda: users.get_accessible_catalog_ids_for_zones([database_zone]),
        ),
        (
            "get_accessible_catalog_ids_for_zones[schema]",
            lambda: users.get_accessible_catalog_ids_for_zones([schema_zone]),
        ),
        (
            "get_accessible_catalog_ids_for_zones[10 tables]",
            lambda: users.get_accessible_catalog_ids_for_zones(table_zones),
        ),
        (
            "get_accessible_catalog_ids_for_zones[all 68]",
            lambda: users.get_accessible_catalog_ids_for_zones(every_zone),
        ),
        ("fetch_table_zones_map[admin]", lambda: zones.fetch_table_zones_map(None)),
        (
            "fetch_table_zones_map[database+10 tables]",
            lambda: zones.fetch_table_zones_map([database_zone, *table_zones]),
        ),
        (
            "fetch_table_zones_map[database, 21 tables]",
            lambda: zones.fetch_table_zones_map([database_zone], table_ids=some_tables),
        ),
        (
            "fetch_table_zones_map[admin, 21 tables]",
            lambda: zones.fetch_table_zones_map(None, table_ids=some_tables),
        ),
        ("list_zones", zones.list_zones),
        ("get_zone_by_id[database]", lambda: zones.get_zone_by_id(database_zone)),
        ("get_zone_by_id[table]", lambda: zones.get_zone_by_id(table_zones[0])),
        (
            "_zone_name_exists[7 holders]",
            lambda: zones._zone_name_exists(
                "timing zone 3", item_ids=[catalog["databases"][1]["id"]]
            ),
        ),
        ("list_groups", groups.list_groups),
        ("get_group", lambda: groups.get_group(group)),
        ("groups_for_user", lambda: groups.groups_for_user(member)),
        ("list_users_and_groups", groups.list_users_and_groups),
        ("edit_subject[table]", lambda: owners.edit_subject(some_tables[3])),
        (
            "edit_subject[column]",
            lambda: owners.edit_subject(catalog["columns"][-1]["id"]),
        ),
        ("edit_subject[term]", lambda: owners.edit_subject(catalog["terms"][-1]["id"])),
        ("edit_subject[unknown]", lambda: owners.edit_subject(str(uuid.uuid4()))),
    ]


@pytest.fixture
def data() -> Iterator[tuple[Catalog, Catalog]]:
    from auto_ontology.infra.mysql import store_configured

    if not store_configured():
        pytest.skip("MYSQL_* not set")
    catalog = catalog_timing._catalog()
    access = _access(catalog)
    _unload_rondb(catalog, access)
    yield catalog, access
    _unload_rondb(catalog, access)


def test_print_access_read_timings(
    data: tuple[Catalog, Catalog], tmp_path: Path
) -> None:
    catalog, access = data
    started = time.perf_counter()
    _load_rondb(catalog, access)
    rondb_load = time.perf_counter() - started
    rondb = catalog_timing._time(_reads(catalog, access, "auto_ontology.dal"))

    with support.graph_job(tmp_path):
        started = time.perf_counter()
        _load_relate(catalog, access)
        relate_load = time.perf_counter() - started
        counts = support.graph_counts()
        graph = catalog_timing._time(_reads(catalog, access, "auto_ontology.dal_graph"))

    print(f"\nrelate store: {counts[0]} nodes, {counts[1]} relationships")
    print(f"loaded in {relate_load:.1f} s on relate, {rondb_load:.1f} s on RonDB")
    print(f"{'read':48} {'relate med':>10} {'worst':>8} {'RonDB med':>10} {'worst':>8}")
    for name, (median, worst) in graph.items():
        sql_median, sql_worst = rondb[name]
        print(
            f"{name:48} {median:10.2f} {worst:8.2f} {sql_median:10.2f} {sql_worst:8.2f}"
        )
