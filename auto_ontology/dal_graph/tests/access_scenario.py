# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The access group on RonDB and on relate: zones, groups and owners.

An :class:`Implementation` is one of the two stores with the group's modules,
the catalog reads that zones scope, the transaction block, a builder for the
catalog and for the nodes of other groups an owner sits on, and a reader of
everything the scenario made as a
:class:`~dev_tools.fixtures.write_golden.observer.Graph`.

The steps build a small catalog, create, edit, disable and delete zones and
groups, assign owners, and delete a table and a schema a zone grants. After
every step :func:`read_public` asks what each member sees: an admin (no zone
scoping), a member in no zone, a member of an unknown zone, a member of each
zone alone and of all of them, and what the edit check answers for every id.
"""

from __future__ import annotations

import contextlib
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from types import ModuleType
from typing import Any

from auto_ontology.dal_graph.tests.differential import ProvenanceGate, Row
from dev_tools.fixtures.write_golden.normalise import exact, ordered
from dev_tools.fixtures.write_golden.observer import Graph

MISSING = "00000000-0000-4000-8000-00000000dead"

#: ``{database: {schema: {table: columns}}}``.
CATALOG: dict[str, dict[str, dict[str, tuple[str, ...]]]] = {
    "acc_shop": {
        "public": {
            "orders": ("id", "customer_id"),
            "customers": ("id", "email"),
            "staff": ("id",),
        },
        "analytics": {"daily": ("day",)},
    },
    "acc_music": {"main": {"tracks": ("id",), "artists": ("id",)}},
}
DATABASES = tuple(CATALOG)
ZONE_NAMES = (
    "acc Staff area",
    "acc Music",
    "acc Empty",
    "acc Spare",
    "acc Analytics",
    "acc Tabbed\t",
    "acc tabbed",
    "acc Doomed",
)
GROUP_NAMES = ("acc Stewards", "acc stewards", "acc Readers", "acc Doomed")
USERS = ("acc-alice", "acc-bob", "acc-carol", "acc-dave", "acc-erin")
#: Nodes of other groups that carry an owner or must not count as one.
OTHERS: dict[str, tuple[tuple[str, Row], ...]] = {
    "Term": (
        ("acc Order", {"owner_id": "acc-carol", "source": "semantic"}),
        ("acc Customer", {"source": "semantic"}),
    ),
    "ColumnAttribute": (
        (
            "acc email",
            {
                "source_column": "email",
                "term_name": "acc Customer",
                "table_id": "",
                "source": "semantic",
            },
        ),
    ),
    "SqlAttribute": (("acc revenue", {"owner_id": "acc-mallory"}),),
    "Tag": (("acc finance", {}),),
}

#: Properties compared, by kind.
_PROPERTIES: dict[str, tuple[str, ...]] = {
    "Database": ("name", "owner_id"),
    "Schema": ("name", "owner_id"),
    "Table": ("name", "owner_id"),
    "Column": ("name",),
    "Term": ("name", "owner_id"),
    "ColumnAttribute": ("name",),
    "SqlAttribute": ("name", "owner_id"),
    "Tag": ("name",),
    "Zone": ("name", "description", "color", "enabled"),
    "Group": ("name", "description", "color", "role", "created"),
    "Account": (),
}
_PARENT = {"Schema": "database_id", "Table": "schema_id", "Column": "table_id"}


class Abort(RuntimeError):
    """Raised by a step to fail a transaction block from the outside."""


@dataclass
class Implementation:
    """One implementation of the access group, as the scenario drives it."""

    name: str
    zones: ModuleType
    groups: ModuleType
    owners: ModuleType
    users: ModuleType
    #: The catalog reads that zones scope, and ``patch_catalog_node``.
    datasources: ModuleType
    #: ``delete_table`` and ``delete_schema``.
    db: ModuleType
    transaction: Callable[[], contextlib.AbstractContextManager[None]]
    overlay: Any
    read_graph: Callable[[], Graph]
    gate: ProvenanceGate | None = None
    #: Ids the steps made, by the name a later step uses.
    ids: dict[str, str] = field(default_factory=dict)


def _graph(
    nodes: dict[str, list[Row]],
    contains: list[tuple[str, str]],
    links: dict[str, list[tuple[str, str, Row]]],
) -> Graph:
    """A :class:`Graph` from rows that still hold their ids and parent ids."""
    graph = Graph()
    keys: dict[str, str] = {}
    for kind, names in _PROPERTIES.items():
        graph.nodes[kind] = {}
        for row in nodes.get(kind, []):
            if kind in _PARENT:
                key = f"{keys.get(row[_PARENT[kind]], '?')}.{row['name']}"
            elif kind == "Account":
                key = row["id"]
            else:
                key = str(row["name"])
            keys[row["id"]] = key
            graph.nodes[kind][row["id"]] = {name: row.get(name) for name in names}
            graph.identities.append((kind, key, row["id"]))
    graph.links["CONTAINS"] = [(parent, child, {}) for parent, child in contains]
    graph.links.update(links)
    return graph


# ---------------------------------------------------------------------------
# RonDB
# ---------------------------------------------------------------------------


def _where_in(
    table: Any, column: str, values: Sequence[Any], names: Sequence[str] = ()
) -> list[Row]:
    """The rows of *table* whose *column* is among *values*: every column, or
    ``id`` and *names*."""
    from sqlalchemy import select

    from auto_ontology.dal.session import store

    if not values:
        return []
    columns = [table.c[name] for name in ("id", *names)] if names else [table]
    return [
        dict(row)
        for row in store().query_read(
            select(*columns).where(table.c[column].in_(list(values)))
        )
    ]


def _rondb_tables() -> dict[str, Any]:
    from auto_ontology.dal import schema as s

    return {
        "Term": s.term,
        "ColumnAttribute": s.column_attribute,
        "SqlAttribute": s.sql_attribute,
        "Tag": s.tag,
    }


def _rondb_graph() -> Graph:
    """DIRECT TABLE READ of what the scenario made on RonDB."""
    from auto_ontology.dal import schema as s

    databases = _where_in(s.catalog_database, "name", DATABASES)
    schemas = _where_in(s.catalog_schema, "database_id", [r["id"] for r in databases])
    tables = _where_in(s.catalog_table, "schema_id", [r["id"] for r in schemas])
    columns = _where_in(s.catalog_column, "table_id", [r["id"] for r in tables])
    others = {
        kind: _where_in(
            table, "name", [name for name, _ in OTHERS[kind]], _PROPERTIES[kind]
        )
        for kind, table in _rondb_tables().items()
    }
    zones = _where_in(s.zone, "name", ZONE_NAMES)
    targets = _where_in(s.zone_target, "zone_id", [r["id"] for r in zones])
    groups = _where_in(s.user_group, "name", GROUP_NAMES)
    members = _where_in(s.user_group__member, "group_id", [r["id"] for r in groups])
    accounts = [{"id": user_id} for user_id in sorted({r["user_id"] for r in members})]
    return _graph(
        {
            "Database": databases,
            "Schema": schemas,
            "Table": tables,
            "Column": columns,
            **others,
            "Zone": zones,
            "Group": groups,
            "Account": accounts,
        },
        [
            *((r["database_id"], r["id"]) for r in schemas),
            *((r["schema_id"], r["id"]) for r in tables),
            *((r["table_id"], r["id"]) for r in columns),
        ],
        {
            "ZONE_OF": [
                (
                    r["zone_id"],
                    "+".join(
                        v
                        for v in (r["database_id"], r["schema_id"], r["table_id"])
                        if v
                    ),
                    {},
                )
                for r in targets
            ],
            "MEMBER": [(r["group_id"], r["user_id"], {}) for r in members],
        },
    )


class RondbOverlay:
    """The catalog and the nodes of other groups, as rows of their tables."""

    def _insert(self, table: Any, values: Row) -> str:
        from auto_ontology.dal.session import store

        values = {"id": str(uuid.uuid4()), **values}
        store().query_write(table.insert().values(**values))
        return values["id"]

    def node(self, label: str, values: Row) -> str:
        from auto_ontology.dal import schema as s

        table = {
            "Database": s.catalog_database,
            "Schema": s.catalog_schema,
            "Table": s.catalog_table,
            "Column": s.catalog_column,
            **_rondb_tables(),
        }[label]
        return self._insert(table, values)


def clean_rondb() -> None:
    """Delete what a run of the scenario leaves on RonDB, by name."""
    from sqlalchemy import delete

    from auto_ontology.dal import schema as s
    from auto_ontology.dal.session import store

    store().query_write(
        delete(s.catalog_database).where(s.catalog_database.c.name.in_(DATABASES))
    )
    store().query_write(delete(s.zone).where(s.zone.c.name.in_(ZONE_NAMES)))
    store().query_write(
        delete(s.user_group).where(s.user_group.c.name.in_(GROUP_NAMES))
    )
    for kind, table in _rondb_tables().items():
        names = [name for name, _ in OTHERS[kind]]
        store().query_write(delete(table).where(table.c.name.in_(names)))


def rondb() -> Implementation:
    from auto_ontology.catalog.store import db
    from auto_ontology.dal import datasources, groups, owners, users, zones
    from auto_ontology.dal.session import write_transaction

    return Implementation(
        name="rondb",
        zones=zones,
        groups=groups,
        owners=owners,
        users=users,
        datasources=datasources,
        db=db,
        transaction=write_transaction,
        overlay=RondbOverlay(),
        read_graph=_rondb_graph,
    )


# ---------------------------------------------------------------------------
# relate
# ---------------------------------------------------------------------------

_CONTAINS = {("Database", "Schema"), ("Schema", "Table"), ("Table", "Column")}
_TIERS = {"Database", "Schema", "Table"}


def _relate_graph() -> Graph:
    """Every node and relationship of the bound graph, without provenance."""
    from auto_ontology.store import cypher

    nodes: dict[str, list[Row]] = {}
    unexpected_nodes: list[str] = []
    for row in cypher.read(
        "MATCH (n) WHERE NOT n:Ontology RETURN labels(n) AS labels, properties(n) AS p"
    ):
        label = row["labels"][0]
        if label in _PROPERTIES:
            nodes.setdefault(label, []).append(row["p"])
        else:
            unexpected_nodes.append(f"{label}:{row['p'].get('id')}")

    contains: list[tuple[str, str]] = []
    links: dict[str, list[tuple[str, str, Row]]] = {"ZONE_OF": [], "MEMBER": []}
    unexpected: list[tuple[str, str, Row]] = []
    for row in cypher.read(
        "MATCH (a)-[r]->(b)\n"
        "RETURN type(r) AS type, labels(a)[0] AS a, labels(b)[0] AS b,\n"
        "  a.id AS source, b.id AS target"
    ):
        pair = (row["source"], row["target"])
        if row["type"] == "CONTAINS" and (row["a"], row["b"]) in _CONTAINS:
            contains.append(pair)
        elif (row["type"], row["a"]) == ("ZONE_OF", "Zone") and row["b"] in _TIERS:
            links["ZONE_OF"].append((*pair, {}))
        elif (row["type"], row["a"], row["b"]) == ("HAS_MEMBER", "Group", "Account"):
            links["MEMBER"].append((*pair, {}))
        else:
            unexpected.append((*pair, {"type": row["type"]}))

    graph = _graph(nodes, contains, links)
    if unexpected_nodes:
        graph.nodes["UNEXPECTED"] = {name: {} for name in unexpected_nodes}
    if unexpected:
        graph.links["UNEXPECTED"] = unexpected
    return graph


class RelateOverlay:
    """The catalog through the catalog group's node writes, and the nodes of
    other groups stamped as a model's, as those groups will stamp them."""

    def node(self, label: str, values: Row) -> str:
        from auto_ontology.store import cypher, graph_schema, provenance

        if label in {"Database", "Schema", "Table", "Column"}:
            return cypher.merge_node(graph_schema.node(label), values)
        props = {"id": str(uuid.uuid4()), "name": values["name"]}
        # owner_id, and the parts of the terms group's node keys.
        for name in ("owner_id", "source", "source_column", "term_name", "table_id"):
            if values.get(name) is not None:
                props[name] = values[name]
        if label == "Tag":
            props["name_key"] = values["name"].strip().lower()
        if label == "SqlAttribute":
            # The analyses group's NOT NULL flags.
            props |= {"certified": False, "pii_processed": False}
        with provenance.source(provenance.Source.MODEL, "access-overlay"):
            cypher.write(
                f"CREATE (n:{label}) SET n = $props SET n += $prov", props=props
            )
        return props["id"]


def relate() -> Implementation:
    from auto_ontology.dal_graph import datasources, groups, owners, users, zones
    from auto_ontology.dal_graph.catalog.store import db
    from auto_ontology.store.context import graph_transaction

    return Implementation(
        name="relate",
        zones=zones,
        groups=groups,
        owners=owners,
        users=users,
        datasources=datasources,
        db=db,
        transaction=graph_transaction,
        overlay=RelateOverlay(),
        read_graph=_relate_graph,
        gate=ProvenanceGate(),
    )


# ---------------------------------------------------------------------------
# The steps
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Step:
    name: str
    run: Callable[[Implementation], Any]
    #: A step that must raise on both.
    fails: bool = False


STEPS: list[Step] = []


def step(name: str, *, fails: bool = False) -> Callable[[Callable], Callable]:
    def register(run: Callable) -> Callable:
        assert all(known.name != name for known in STEPS), name
        STEPS.append(Step(name, run, fails))
        return run

    return register


@step("catalog.build")
def _(impl: Implementation) -> Any:
    o, ids = impl.overlay, impl.ids
    for database, schemas in CATALOG.items():
        ids[database] = o.node("Database", {"name": database})
        for schema, tables in schemas.items():
            path = f"{database}.{schema}"
            ids[path] = o.node("Schema", {"database_id": ids[database], "name": schema})
            for table, columns in tables.items():
                ids[f"{path}.{table}"] = o.node(
                    "Table", {"schema_id": ids[path], "name": table}
                )
                for column in columns:
                    ids[f"{path}.{table}.{column}"] = o.node(
                        "Column", {"table_id": ids[f"{path}.{table}"], "name": column}
                    )
    for kind, named in OTHERS.items():
        for name, values in named:
            ids[name] = o.node(kind, {"name": name, **values})


def _create_zone(impl: Implementation, key: str, name: str, *items: str) -> Any:
    zone = impl.zones.create_zone(
        name=name,
        description=None,
        color="#111111",
        item_ids=[impl.ids.get(item, item) for item in items],
    )
    impl.ids[key] = zone["id"]
    return zone


@step("zone.create")
def _(impl: Implementation) -> Any:
    return _create_zone(
        impl,
        "zone:staff@shop",
        "acc Staff area",
        "acc_shop.public.staff",
        "acc_shop.analytics",
    )


@step("zone.create.name_taken_in_the_database", fails=True)
def _(impl: Implementation) -> Any:
    return _create_zone(impl, "-", " acc staff AREA ", "acc_shop.public.orders")


@step("zone.create.same_name_in_another_database")
def _(impl: Implementation) -> Any:
    return _create_zone(
        impl, "zone:staff@music", "acc Staff area", "acc_music.main.artists"
    )


@step("zone.create.whole_database_unknown_and_repeated_items")
def _(impl: Implementation) -> Any:
    return _create_zone(
        impl,
        "zone:music",
        "acc Music",
        "acc_music",
        MISSING,
        "acc_music.main.tracks",
        "acc_music",
    )


@step("zone.create.no_items_conflicts_with_every_zone", fails=True)
def _(impl: Implementation) -> Any:
    return _create_zone(impl, "-", "ACC STAFF AREA")


@step("zone.create.no_items")
def _(impl: Implementation) -> Any:
    return _create_zone(impl, "zone:empty", "acc Empty")


@step("zone.create.schema")
def _(impl: Implementation) -> Any:
    return _create_zone(impl, "zone:analytics", "acc Analytics", "acc_shop.analytics")


@step("zone.create.tab_kept_in_the_key")
def _(impl: Implementation) -> Any:
    return _create_zone(impl, "zone:tab", "acc Tabbed\t", "acc_shop")


@step("zone.create.tab_differs_from_no_tab")
def _(impl: Implementation) -> Any:
    return _create_zone(impl, "zone:tabbed", "acc tabbed", "acc_shop")


@step("zone.create.tab_stripped_from_the_name_asked", fails=True)
def _(impl: Implementation) -> Any:
    return _create_zone(impl, "-", "acc Tabbed\t", "acc_shop.public.orders")


@step("zone.edit")
def _(impl: Implementation) -> Any:
    return impl.zones.update_zone(
        zone_id=impl.ids["zone:staff@shop"],
        updates={"description": "Staff records.", "color": "#222222", "enabled": 0},
        item_ids=None,
    )


@step("zone.edit.replace_items")
def _(impl: Implementation) -> Any:
    ids = impl.ids
    return impl.zones.update_zone(
        zone_id=ids["zone:staff@shop"],
        updates={},
        item_ids=[
            ids["acc_shop.public.staff"],
            ids["acc_shop"],
            ids["acc_shop.public.orders"],
        ],
    )


@step("zone.edit.rename_taken_in_its_current_databases", fails=True)
def _(impl: Implementation) -> Any:
    return impl.zones.update_zone(
        zone_id=impl.ids["zone:music"],
        updates={"name": "acc staff area"},
        item_ids=None,
    )


@step("zone.edit.rename_with_no_items_conflicts_with_every_zone", fails=True)
def _(impl: Implementation) -> Any:
    return impl.zones.update_zone(
        zone_id=impl.ids["zone:empty"], updates={"name": "acc Music"}, item_ids=None
    )


@step("zone.edit.rename")
def _(impl: Implementation) -> Any:
    return impl.zones.update_zone(
        zone_id=impl.ids["zone:empty"],
        updates={"name": "acc Spare"},
        item_ids=[MISSING],
    )


@step("zone.edit.same_values")
def _(impl: Implementation) -> Any:
    ids = impl.ids
    return impl.zones.update_zone(
        zone_id=ids["zone:staff@shop"],
        updates={"name": "acc Staff area", "color": "#222222"},
        item_ids=[
            ids["acc_shop.public.orders"],
            ids["acc_shop"],
            ids["acc_shop.public.staff"],
        ],
    )


@step("zone.edit.missing")
def _(impl: Implementation) -> Any:
    return impl.zones.update_zone(
        zone_id=MISSING, updates={"name": "acc Nobody"}, item_ids=None
    )


@step("zone.disable")
def _(impl: Implementation) -> Any:
    return impl.zones.set_zone_enabled(impl.ids["zone:music"], False)


@step("zone.disable.missing")
def _(impl: Implementation) -> Any:
    return impl.zones.set_zone_enabled(MISSING, False)


def _create_group(
    impl: Implementation, name: str, role: str, *users: str, description: str | None
) -> Any:
    group = impl.groups.create_group(
        name=name,
        description=description,
        color="#333333",
        role=role,
        user_ids=list(users),
    )
    impl.ids[f"group:{name.strip().lower()}"] = group["id"]
    return group


@step("group.create")
def _(impl: Implementation) -> Any:
    return _create_group(
        impl,
        "acc Stewards",
        "admin",
        "acc-bob",
        "acc-alice",
        description="Who curates the glossary.",
    )


@step("group.create.name_taken", fails=True)
def _(impl: Implementation) -> Any:
    return _create_group(impl, "acc stewards ", "viewer", description=None)


@step("group.create.unknown_role", fails=True)
def _(impl: Implementation) -> Any:
    return _create_group(impl, "acc Owners", "owner", "acc-alice", description=None)


@step("group.create.second")
def _(impl: Implementation) -> Any:
    return _create_group(
        impl, "acc Readers", "viewer", "acc-alice", "acc-dave", description=None
    )


@step("group.edit")
def _(impl: Implementation) -> Any:
    return impl.groups.update_group(
        group_id=impl.ids["group:acc stewards"],
        updates={"description": "Glossary curators.", "role": "viewer"},
        user_ids=None,
    )


@step("group.edit.replace_members")
def _(impl: Implementation) -> Any:
    return impl.groups.update_group(
        group_id=impl.ids["group:acc stewards"],
        updates={},
        user_ids=["acc-carol", "acc-alice"],
    )


@step("group.edit.rename_taken", fails=True)
def _(impl: Implementation) -> Any:
    return impl.groups.update_group(
        group_id=impl.ids["group:acc readers"],
        updates={"name": "ACC STEWARDS"},
        user_ids=None,
    )


@step("group.edit.rename_to_its_own_name")
def _(impl: Implementation) -> Any:
    return impl.groups.update_group(
        group_id=impl.ids["group:acc stewards"],
        updates={"name": "acc stewards"},
        user_ids=["acc-carol", "acc-alice"],
    )


@step("group.edit.missing")
def _(impl: Implementation) -> Any:
    return impl.groups.update_group(
        group_id=MISSING, updates={"name": "acc Nobody"}, user_ids=["acc-erin"]
    )


@step("owners.assign")
def _(impl: Implementation) -> Any:
    ids, ds = impl.ids, impl.datasources
    for node, owner in (
        ("acc_shop", "acc-alice"),
        ("acc_shop.public", ids["group:acc stewards"]),
        ("acc_shop.public.orders", "acc-bob"),
        ("acc_shop.public.staff", "acc-alice"),
        ("acc_music.main.tracks", "acc-dave"),
    ):
        ds.patch_catalog_node(ids[node], {"owner_id": owner})


@step("owners.clear")
def _(impl: Implementation) -> Any:
    impl.datasources.patch_catalog_node(
        impl.ids["acc_music.main.tracks"], {"owner_id": None}
    )


@step("catalog.delete_table")
def _(impl: Implementation) -> Any:
    impl.db.delete_table(impl.ids["acc_shop.public.staff"])


@step("catalog.delete_schema")
def _(impl: Implementation) -> Any:
    impl.db.delete_schema(impl.ids["acc_shop.analytics"])


@step("group.delete.leaves_what_it_owned")
def _(impl: Implementation) -> Any:
    return impl.groups.delete_group(impl.ids["group:acc stewards"])


@step("group.delete.missing")
def _(impl: Implementation) -> Any:
    return impl.groups.delete_group(MISSING)


@step("zone.delete")
def _(impl: Implementation) -> Any:
    return impl.zones.delete_zone(impl.ids["zone:staff@music"])


@step("zone.delete.missing")
def _(impl: Implementation) -> Any:
    return impl.zones.delete_zone(MISSING)


@step("transaction.rolled_back", fails=True)
def _(impl: Implementation) -> Any:
    with impl.transaction():
        _create_zone(impl, "-", "acc Doomed", "acc_shop")
        _create_group(impl, "acc Doomed", "admin", "acc-erin", description=None)
        impl.zones.set_zone_enabled(impl.ids["zone:tab"], False)
        raise Abort("the block fails after the writes")


@step("zone.enable")
def _(impl: Implementation) -> Any:
    return impl.zones.set_zone_enabled(impl.ids["zone:music"], True)


# ---------------------------------------------------------------------------
# What each member sees after a step
# ---------------------------------------------------------------------------


def _scope(graph: Graph) -> dict[str, list[str]]:
    found: dict[str, list[str]] = {}
    for kind, _, node_id in graph.identities:
        found.setdefault(kind, []).append(node_id)
    return found


def _chips(found: dict[str, list[Row]], tables: set[str], total: bool) -> Any:
    return {
        table_id: ordered(
            chips,
            key=lambda chip: chip["name"],
            tie=(lambda chip: chip["id"]) if total else None,
            what="fetch_table_zones_map",
        )
        for table_id, chips in found.items()
        if table_id in tables
    }


def read_public(impl: Implementation, graph: Graph) -> dict[str, Any]:
    """What each public read of the group, and each catalog read zones scope,
    answers on what the scenario made, under the order it promises.

    A read whose SQL order is not total is compared under that order, and on
    relate also held to the total order its port documents.
    """
    zones, groups, ds = impl.zones, impl.groups, impl.datasources
    total = impl.name == "relate"
    scope = _scope(graph)
    zone_ids = set(scope.get("Zone", []))
    group_ids = set(scope.get("Group", []))
    tables = set(scope.get("Table", []))
    out: dict[str, Any] = {}

    out["list_zones"] = ordered(
        [zone for zone in zones.list_zones() if zone["id"] in zone_ids],
        key=lambda zone: zone["name"],
        tie=(lambda zone: zone["id"]) if total else None,
        what="list_zones",
    )
    out["get_zone_by_id"] = {
        zone_id: zones.get_zone_by_id(zone_id) for zone_id in [*zone_ids, MISSING]
    }

    viewers: dict[str, list[str] | None] = {
        "admin": None,
        "no zone": [],
        "unknown zone": [MISSING],
        "every zone": sorted(zone_ids),
        **{f"zone {zone_id}": [zone_id] for zone_id in zone_ids},
    }
    narrowed = [
        impl.ids.get("acc_shop.public.orders", MISSING),
        impl.ids.get("acc_music.main.tracks", MISSING),
        MISSING,
    ]
    for label, viewer in viewers.items():
        out[f"accessible[{label}]"] = impl.users.resolve_accessible_catalog_ids(viewer)
        out[f"table_zones[{label}]"] = _chips(
            zones.fetch_table_zones_map(viewer), tables, total
        )
        out[f"table_zones narrowed[{label}]"] = _chips(
            zones.fetch_table_zones_map(viewer, table_ids=narrowed), tables, total
        )
        out[f"fetch_databases[{label}]"] = exact(
            [r for r in ds.fetch_databases(viewer) if r["name"] in DATABASES]
        )
        for database_id in scope.get("Database", []):
            out[f"fetch_schemas_for_database[{label}] {database_id}"] = (
                ds.fetch_schemas_for_database(database_id, viewer)
            )
        for schema_id in scope.get("Schema", []):
            out[f"fetch_tables_for_schema[{label}] {schema_id}"] = exact(
                ds.fetch_tables_for_schema(schema_id, zone_ids=viewer)
            )

    stored = graph.nodes.get("Group", {})

    def users_in_order(group: Row | None) -> Row | None:
        """*group* with its members in their promised order, and its creation
        time held to the stored one: the graph compares that, and a timestamp
        first seen in a later step's read is not that step's."""
        if group is None:
            return None
        created = group["created"]
        if created == stored.get(group["id"], {}).get("created"):
            created = "as stored"
        return {**group, "created": created, "users": exact(group["users"])}

    out["list_groups"] = exact(
        [users_in_order(g) for g in groups.list_groups() if g["id"] in group_ids]
    )
    out["get_group"] = {
        group_id: users_in_order(groups.get_group(group_id))
        for group_id in [*group_ids, MISSING]
    }
    out["groups_for_user"] = {
        user: exact(
            [
                users_in_order(g)
                for g in groups.groups_for_user(user)
                if g["id"] in group_ids
            ]
        )
        for user in (*USERS, "acc-nobody")
    }
    directory = groups.list_users_and_groups()
    out["list_users_and_groups"] = {
        "users": exact(
            [
                {**user, "groups": exact([g for g in user["groups"] if g in group_ids])}
                for user in directory["users"]
                if user["id"] in USERS
            ]
        ),
        "groups": exact(
            [users_in_order(g) for g in directory["groups"] if g["id"] in group_ids]
        ),
    }

    every_id = [node_id for found in scope.values() for node_id in found]
    out["edit_subject"] = {
        node_id: impl.owners.edit_subject(node_id) for node_id in [*every_id, MISSING]
    }
    return out
