# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Zones: named grants of catalog databases, schemas and tables.

A zone is a ``Zone`` node with a ``ZONE_OF`` relationship to each database,
schema or table it grants. Deleting a catalog node takes its ``ZONE_OF``
relationships with it, as the cascade on ``zone_target`` did, and leaves the
zone.

Two rules of ``auto_ontology.dal.zones`` hold here:

* **Targets are polymorphic.** Callers pass a flat list of ids; each is looked
  up under the three labels, and an id that names none of them is dropped.
* **Names are unique per database.** Case-insensitively on the trimmed name,
  among the zones that share a database with the zone's items; with no item in
  any database, among all zones. No constraint can state it, so the DAL checks
  it, inside the write's transaction.

``zone_covers_table`` of ``auto_ontology.dal.zones`` is a SQL predicate for
another module's query and has no counterpart here: a caller that needs the
zones covering some tables passes them to :func:`fetch_table_zones_map`.
"""

from __future__ import annotations

from typing import Any

from auto_ontology.dal_graph.users import resolve_accessible_catalog_ids
from auto_ontology.server.zones.utils import format_zone
from auto_ontology.store import cypher, graph_schema
from auto_ontology.store.context import graph_transaction

#: The API's name for each tier, with its label, in the order items are listed.
_TIERS = (
    ("database", graph_schema.DATABASE),
    ("schema", graph_schema.SCHEMA),
    ("table", graph_schema.TABLE),
)
_TIER_OF = {label: tier for tier, label in _TIERS}
_EDITABLE = ("name", "description", "color")


def _classify_items(item_ids: list[str]) -> dict[str, list[str]]:
    """The ids of *item_ids* that name a database, a schema or a table, by
    tier, each once. An id that names none is dropped."""
    found: dict[str, list[str]] = {tier: [] for tier, _ in _TIERS}
    ids = list(dict.fromkeys(item_ids))
    if not ids:
        return found
    for tier, label in _TIERS:
        found[tier] = [
            row["id"]
            for row in cypher.read_rows(
                f"UNWIND $rows AS id MATCH (n:{label} {{id: id}}) RETURN n.id AS id",
                ids,
            )
        ]
    return found


def _databases_for_items(item_ids: list[str]) -> set[str]:
    """The databases the given items belong to, at whatever tier they sit."""
    ids = list(dict.fromkeys(item_ids))
    found: set[str] = set()
    if not ids:
        return found
    for statement in (
        "UNWIND $rows AS id\nMATCH (d:Database {id: id})\nRETURN d.id AS id",
        "UNWIND $rows AS id\n"
        "MATCH (s:Schema {id: id})\n"
        "MATCH (d:Database {id: s.database_id})\n"
        "RETURN d.id AS id",
        "UNWIND $rows AS id\n"
        "MATCH (t:Table {id: id})\n"
        "MATCH (s:Schema {id: t.schema_id})\n"
        "MATCH (d:Database {id: s.database_id})\n"
        "RETURN d.id AS id",
    ):
        found.update(row["id"] for row in cypher.read_rows(statement, ids))
    return found


def _zone_name_exists(
    name: str,
    *,
    exclude_id: str | None = None,
    item_ids: list[str] | None = None,
) -> bool:
    """Whether a conflicting zone name already exists.

    Case-insensitive on the trimmed name. When *item_ids* reach a database,
    only zones with an item in one of those databases conflict; otherwise any
    zone of that name does.
    """
    same_name = [
        row["id"]
        for row in cypher.read(
            "MATCH (z:Zone {name_key: $key}) RETURN z.id AS id",
            key=name.strip().lower(),
        )
        if row["id"] != exclude_id
    ]
    if not same_name:
        return False
    database_ids = _databases_for_items(item_ids or [])
    if not database_ids:
        return True
    return any(
        _databases_for_items(_current_item_ids(zone_id)) & database_ids
        for zone_id in same_name
    )


def _zone_row(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": row["id"],
        "name": row["name"],
        "description": row["description"],
        "color": row["color"],
        "enabled": row["enabled"],
    }


_ZONE_COLUMNS = (
    "z.id AS id, z.name AS name, z.description AS description, "
    "z.color AS color, z.enabled AS enabled"
)


def list_zones() -> list[dict[str, Any]]:
    """Every zone, enabled or not, regardless of the caller's role, ordered by
    name, then id."""
    rows = cypher.read(f"MATCH (z:Zone)\nRETURN {_ZONE_COLUMNS}\nORDER BY z.name, z.id")
    return [format_zone(_zone_row(r)) for r in rows]


def _zone_items(zone_id: str) -> list[dict[str, Any]]:
    """The catalog items a zone points at, databases first, then schemas, then
    tables; by name, then id, within a tier."""
    rows = cypher.read(
        "MATCH (z:Zone {id: $id})\n"
        "MATCH (z)-[:ZONE_OF]->(n)\n"
        "RETURN labels(n)[0] AS label, n.id AS id, n.name AS name",
        id=zone_id,
    )
    order = {tier: position for position, (tier, _) in enumerate(_TIERS)}
    items = [
        {"id": row["id"], "name": row["name"], "label": _TIER_OF[row["label"]]}
        for row in rows
        if row["label"] in _TIER_OF
    ]
    return sorted(items, key=lambda i: (order[i["label"]], i["name"], i["id"]))


def get_zone_by_id(zone_id: str) -> dict[str, Any] | None:
    """One zone with its items, or ``None`` when no zone has the id."""
    rows = cypher.read(
        f"MATCH (z:Zone {{id: $id}})\nRETURN {_ZONE_COLUMNS}", id=zone_id
    )
    if not rows:
        return None
    return format_zone(_zone_row(rows[0]), items=_zone_items(zone_id))


def _current_item_ids(zone_id: str) -> list[str]:
    """Every catalog id this zone currently grants, across all three tiers."""
    return [
        row["id"]
        for row in cypher.read(
            "MATCH (z:Zone {id: $id})\n"
            "MATCH (z)-[:ZONE_OF]->(n)\n"
            "WHERE n:Database OR n:Schema OR n:Table\n"
            "RETURN n.id AS id",
            id=zone_id,
        )
    ]


def _link_items(zone_id: str, item_ids: list[str]) -> list[str]:
    """Point a zone at each item, returning the ids it now points at, in the
    order of *item_ids*, each once.

    A relationship the zone already has is left as it is, stamp included.
    """
    linked: set[str] = set()
    classified = _classify_items(item_ids)
    for tier, label in _TIERS:
        cypher.write_rows(
            "MATCH (z:Zone {id: $zone_id})\n"
            "UNWIND $rows AS id\n"
            f"MATCH (n:{label} {{id: id}})\n"
            f"MERGE (z)-[r:{graph_schema.ZONE_OF}]->(n) ON CREATE SET r += $prov",
            classified[tier],
            zone_id=zone_id,
        )
        linked.update(classified[tier])
    return [item_id for item_id in dict.fromkeys(item_ids) if item_id in linked]


def create_zone(
    *,
    name: str,
    description: str | None,
    color: str,
    item_ids: list[str],
) -> dict[str, Any]:
    """Create a zone, enabled, and point it at catalog items. One unit.

    Returns the zone with ``items`` holding the ids it was linked to, in the
    order given. Raises ``ValueError`` when a zone of the same name already
    exists in the same databases as those items.
    """
    model = graph_schema.node(graph_schema.ZONE)
    with graph_transaction():
        if _zone_name_exists(name, item_ids=item_ids):
            raise ValueError(f"Zone with name {name!r} already exists")
        props = model.created(
            {"name": name, "description": description, "color": color}
        )
        cypher.write("CREATE (z:Zone) SET z = $props SET z += $prov", props=props)
        zone = format_zone(_zone_row(model.row(props)), items=[], enabled=True)
        if item_ids:
            zone["items"] = _link_items(zone["id"], item_ids)
    return zone


def update_zone(
    *,
    zone_id: str,
    updates: dict[str, Any],
    item_ids: list[str] | None,
) -> dict[str, Any] | None:
    """Update a zone's name, description and color, and replace its items.
    One unit. ``None`` when no zone has the id.

    Other keys of *updates* are ignored. *item_ids* ``None`` leaves the items
    alone; a list, the empty one too, is the zone's whole membership. A name
    is checked against the zones of the databases of *item_ids*, or of the
    zone's current items when *item_ids* is ``None``, and raises ``ValueError``
    when taken.
    """
    model = graph_schema.node(graph_schema.ZONE)
    with graph_transaction():
        if not cypher.read("MATCH (z:Zone {id: $id}) RETURN z.id AS id", id=zone_id):
            return None
        if "name" in updates and updates["name"] is not None:
            scope_ids = item_ids if item_ids is not None else _current_item_ids(zone_id)
            if _zone_name_exists(
                updates["name"], exclude_id=zone_id, item_ids=scope_ids
            ):
                raise ValueError(f"Zone with name {updates['name']!r} already exists")
        fields = {key: value for key, value in updates.items() if key in _EDITABLE}
        if fields:
            cypher.write(
                "MATCH (z:Zone {id: $id})\n" + cypher.changing("z", "SET z += $values"),
                id=zone_id,
                values=model.stored(fields),
            )
        if item_ids is not None:
            linked = _link_items(zone_id, item_ids)
            cypher.write(
                "MATCH (z:Zone {id: $id})\n"
                "MATCH (z)-[r:ZONE_OF]->(n)\n"
                "WHERE NOT n.id IN $linked\n"
                "DELETE r",
                id=zone_id,
                linked=linked,
            )
    return get_zone_by_id(zone_id)


def delete_zone(zone_id: str) -> bool:
    """Delete a zone with its ``ZONE_OF`` relationships; ``False`` when no
    zone has the id. What it granted stays."""
    return bool(cypher.delete_nodes(graph_schema.ZONE, [zone_id]))


def set_zone_enabled(zone_id: str, enabled: bool) -> dict[str, Any] | None:
    """Enable or disable a zone and return it, or ``None`` when no zone has
    the id. A disabled zone still lists, and :func:`fetch_table_zones_map`
    shows its chip to an admin only. What it grants is the caller's to leave
    out: zone scoping takes the zone ids it is given."""
    model = graph_schema.node(graph_schema.ZONE)
    rows = cypher.write(
        "MATCH (z:Zone {id: $id})\n"
        + cypher.changing("z", "SET z += $values")
        + "\nRETURN z.id AS id",
        id=zone_id,
        values=model.stored({"enabled": enabled}),
    )
    if not rows:
        return None
    return get_zone_by_id(zone_id)


# ---------------------------------------------------------------------------
# Table -> zones, shared with the semantic reads
# ---------------------------------------------------------------------------


def _tables_of(targets: list[tuple[str, str]]) -> dict[str, set[str]]:
    """``{target id: table ids}`` for ``(label, id)`` targets: a table is its
    own, a schema has its tables, a database its schemas' tables."""
    found: dict[str, set[str]] = {}
    by_label: dict[str, list[str]] = {}
    for label, target_id in targets:
        by_label.setdefault(label, []).append(target_id)
    for target_id in by_label.get(graph_schema.TABLE, []):
        found.setdefault(target_id, set()).add(target_id)
    for label, statement in (
        (
            graph_schema.SCHEMA,
            "UNWIND $rows AS id\n"
            "MATCH (s:Schema {id: id})\n"
            "MATCH (s)-[:CONTAINS]->(t:Table)\n"
            "RETURN id AS target, t.id AS table_id",
        ),
        (
            graph_schema.DATABASE,
            "UNWIND $rows AS id\n"
            "MATCH (d:Database {id: id})\n"
            "MATCH (d)-[:CONTAINS]->(s:Schema)\n"
            "MATCH (s)-[:CONTAINS]->(t:Table)\n"
            "RETURN id AS target, t.id AS table_id",
        ),
    ):
        for row in cypher.read_rows(statement, sorted(set(by_label.get(label, [])))):
            found.setdefault(row["target"], set()).add(row["table_id"])
    return found


#: The zones covering each table of ``$rows``: naming it, its schema, its database.
_COVERING = (
    "UNWIND $rows AS id\n"
    "MATCH (t:Table {id: id})\n"
    "MATCH (z:Zone)-[:ZONE_OF]->(t)\n"
    "RETURN id AS table_id, z.id AS zone_id",
    "UNWIND $rows AS id\n"
    "MATCH (t:Table {id: id})\n"
    "MATCH (s:Schema {id: t.schema_id})\n"
    "MATCH (z:Zone)-[:ZONE_OF]->(s)\n"
    "RETURN id AS table_id, z.id AS zone_id",
    "UNWIND $rows AS id\n"
    "MATCH (t:Table {id: id})\n"
    "MATCH (s:Schema {id: t.schema_id})\n"
    "MATCH (d:Database {id: s.database_id})\n"
    "MATCH (z:Zone)-[:ZONE_OF]->(d)\n"
    "RETURN id AS table_id, z.id AS zone_id",
)


def _covering(
    table_ids: set[str] | None, zone_ids: list[str] | None
) -> dict[str, set[str]]:
    """``{table id: ids of the zones covering it}``.

    With *table_ids*, for those tables, looked up from each table. Otherwise
    for every table a zone of *zone_ids* (``None``: any zone) covers, looked up
    from the zones, which are few where tables are many.
    """
    covering: dict[str, set[str]] = {}
    if table_ids is not None:
        for statement in _COVERING:
            for row in cypher.read_rows(statement, sorted(table_ids)):
                covering.setdefault(row["table_id"], set()).add(row["zone_id"])
        return covering
    if zone_ids is None:
        targets = cypher.read(
            "MATCH (z:Zone)\n"
            "MATCH (z)-[:ZONE_OF]->(n)\n"
            "RETURN z.id AS zone_id, labels(n)[0] AS label, n.id AS target"
        )
    else:
        targets = cypher.read_rows(
            "UNWIND $rows AS id\n"
            "MATCH (z:Zone {id: id})\n"
            "MATCH (z)-[:ZONE_OF]->(n)\n"
            "RETURN id AS zone_id, labels(n)[0] AS label, n.id AS target",
            sorted(set(zone_ids)),
        )
    tables = _tables_of([(row["label"], row["target"]) for row in targets])
    for row in targets:
        for table_id in tables.get(row["target"], ()):
            covering.setdefault(table_id, set()).add(row["zone_id"])
    return covering


def fetch_table_zones_map(
    zone_ids: list[str] | None = None,
    data_ids_by_zone: dict[str, set[str]] | None = None,
    table_ids: list[str] | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """``{table_id: [zone, ...]}`` for every visible table with a zone.

    A zone covers a table it names, or whose schema or database it names;
    each zone is listed once per table, ``{id, name, color, enabled}``, by
    name then id. The keys are in table id order.

    A viewer (*zone_ids* given) sees only the tables those zones reach and,
    on them, only the enabled zones among *zone_ids*. An admin (``None``)
    sees every zone, disabled ones too. *table_ids* is intersected with what
    the zones allow, so it can never widen access. *data_ids_by_zone* is the
    zones' ids as resolved earlier in the request.
    """
    resolved = resolve_accessible_catalog_ids(zone_ids, data_ids_by_zone)

    filter_ids: set[str] | None = None
    if resolved is not None:
        filter_ids = set(resolved["table_ids"])
    if table_ids is not None:
        filter_ids = (
            set(table_ids) if filter_ids is None else filter_ids & set(table_ids)
        )
    if filter_ids is not None and not filter_ids:
        return {}

    covering = _covering(filter_ids if table_ids is not None else None, zone_ids)
    if filter_ids is not None:
        covering = {t: z for t, z in covering.items() if t in filter_ids}
    found = set().union(*covering.values())
    if zone_ids is None:
        shown = sorted(found)
        enabled_only = ""
    else:
        shown = sorted(found & set(zone_ids))
        enabled_only = " AND z.enabled = true"
    zones = {
        zone["id"]: zone
        for zone in cypher.read_rows(
            "UNWIND $rows AS id\n"
            # Not ``{id: id}`` beside a WHERE: relate 1.4.0 then scans the label.
            f"MATCH (z:Zone) WHERE z.id = id{enabled_only}\n"
            "RETURN z.id AS id, z.name AS name, z.color AS color, z.enabled AS enabled",
            shown,
        )
    }

    result: dict[str, list[dict[str, Any]]] = {}
    for table_id in sorted(covering):
        chips = sorted(
            (
                dict(zones[zone_id])
                for zone_id in covering[table_id]
                if zone_id in zones
            ),
            key=lambda zone: (zone["name"], zone["id"]),
        )
        if chips:
            result[table_id] = chips
    return result
