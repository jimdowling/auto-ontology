# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Every read of the governance group at the reference size, on relate and on
RonDB.

Not collected with the suite, like :mod:`.catalog_timing`, whose catalog it
loads: 3 databases of 34,500 columns with 200 tags on 5,000 tables and
columns. On it the governance group adds ``PII`` on 2,000 columns (among them
every column that has an attribute), and 50 rules applying 2 tags each with
1,000 labels between them. Run it by naming the file, with the suite's
environment:

    uv run pytest auto_ontology/dal_graph/tests/governance_timing.py -s -p no:cacheprovider

Each read runs 20 times on each store after one run that is not counted; the
table prints the median and the worst in milliseconds.
"""

from __future__ import annotations

import importlib
import json
import random
import uuid
from collections import Counter
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest

from auto_ontology.dal_graph.tests import catalog_timing, support
from auto_ontology.store import cypher

PII_COLUMNS, RULES, RULE_LABELS = 2_000, 50, 1_000

Catalog = dict[str, list[dict[str, Any]]]


def _governance(catalog: Catalog, seed: int = 11) -> Catalog:
    rng = random.Random(seed)

    def uid() -> str:
        return str(uuid.UUID(int=rng.getrandbits(128), version=4))

    pii = {"id": uid(), "name": "PII"}
    with_attribute = [row["source"] for row in catalog["has_attribute"]]
    others = [c["id"] for c in rng.sample(catalog["columns"], PII_COLUMNS)]
    pii_columns = list(dict.fromkeys([*with_attribute, *others]))[:PII_COLUMNS]
    rules = [
        {
            "id": uid(),
            "name": f"timing rule {r}",
            "search_term": f"col_{r}",
            "text_match_option": "contains",
            "filters": json.dumps({"objects": ["Column"]}),
            "created_by": "timing",
            "tags": [tag["id"] for tag in rng.sample(catalog["tags"], 2)],
        }
        for r in range(RULES)
    ]
    taken = {(row["item"], row["tag"]) for row in catalog["tagged_columns"]}
    rule_labels: list[dict[str, Any]] = []
    while len(rule_labels) < RULE_LABELS:
        rule = rng.choice(rules)
        pair = (rng.choice(catalog["columns"])["id"], rng.choice(rule["tags"]))
        if pair not in taken:
            taken.add(pair)
            rule_labels.append({"item": pair[0], "tag": pair[1], "rule": rule["id"]})
    return {
        "pii": [pii],
        "pii_columns": [{"item": column, "tag": pii["id"]} for column in pii_columns],
        "rules": rules,
        "rule_labels": rule_labels,
    }


def _load_relate(governance: Catalog) -> None:
    cypher.write_rows(
        "UNWIND $rows AS row CREATE (g:Tag) SET g = row SET g += $prov",
        [{**tag, "name_key": tag["name"].lower()} for tag in governance["pii"]],
    )
    cypher.write_rows(
        "UNWIND $rows AS row\n"
        "CREATE (r:Rule) SET r = row.props SET r += $prov\n"
        "WITH r, row UNWIND range(0, size(row.tags) - 1) AS position\n"
        "MATCH (g:Tag {id: row.tags[position]})\n"
        "CREATE (r)-[a:APPLIES {position: position}]->(g) SET a += $prov",
        [
            {
                "props": {
                    **{k: v for k, v in rule.items() if k != "tags"},
                    "name_key": rule["name"].lower(),
                },
                "tags": rule["tags"],
            }
            for rule in governance["rules"]
        ],
    )
    for key in ("pii_columns", "rule_labels"):
        cypher.write_rows(
            "UNWIND $rows AS row MATCH (c:Column {id: row.item})\n"
            "MATCH (g:Tag {id: row.tag})\n"
            "CREATE (c)-[r:TAGGED {rule_id: row.rule}]->(g) SET r += $prov",
            [{"rule": None, **row} for row in governance[key]],
        )


def _load_rondb(governance: Catalog) -> None:
    from auto_ontology.dal import schema as s
    from auto_ontology.dal.session import store

    store().query_write(s.tag.insert(), governance["pii"])
    store().query_write(
        s.rule.insert(),
        [
            {k: v for k, v in rule.items() if k != "tags"}
            for rule in governance["rules"]
        ],
    )
    store().query_write(
        s.rule__tag.insert(),
        [
            {"rule_id": rule["id"], "tag_id": tag_id, "position": position}
            for rule in governance["rules"]
            for position, tag_id in enumerate(rule["tags"])
        ],
    )
    labels = [
        {
            "id": str(uuid.uuid4()),
            "tag_id": row["tag"],
            "column_id": row["item"],
            "rule_id": row.get("rule"),
        }
        for key in ("pii_columns", "rule_labels")
        for row in governance[key]
    ]
    for batch in cypher.batches(labels, 1000):
        store().query_write(s.tag_target.insert(), batch)


def _unload_rondb(governance: Catalog) -> None:
    from auto_ontology.dal import schema as s
    from auto_ontology.dal.session import store

    store().query_write(
        s.rule.delete().where(s.rule.c.id.in_([r["id"] for r in governance["rules"]]))
    )
    store().query_write(s.tag.delete().where(s.tag.c.name_key == "pii"))


def _reads(
    catalog: Catalog, governance: Catalog, prefix: str
) -> list[tuple[str, Callable[[], Any]]]:
    tags = importlib.import_module(f"{prefix}.tags")
    pii = importlib.import_module(f"{prefix}.pii")
    rules = importlib.import_module(f"{prefix}.rules")

    labels = Counter(
        row["tag"]
        for key in ("tagged_tables", "tagged_columns")
        for row in catalog[key]
    )
    busiest = labels.most_common(1)[0][0]
    pii_id = governance["pii"][0]["id"]
    columns = [c["id"] for c in catalog["columns"][:1000]]
    tables = [t["id"] for t in catalog["tables"][:100]]
    pii_columns = [row["item"] for row in governance["pii_columns"][:100]]
    some_tags = [t["id"] for t in catalog["tags"][:10]]
    return [
        ("list_tags (201)", lambda: tags.list_tags()),
        ("list_tags(page of 20)", lambda: tags.list_tags(skip=100, limit=20)),
        ("list_tags(search)", lambda: tags.list_tags(search="TAG 1")),
        ("count_tags", lambda: tags.count_tags()),
        ("get_tag", lambda: tags.get_tag(busiest)),
        ("get_tag_by_name", lambda: tags.get_tag_by_name(" pii ")),
        ("existing_tag_ids(10)", lambda: tags.existing_tag_ids(some_tags)),
        (
            f"list_tag_targets(busiest, {labels[busiest]})",
            lambda: tags.list_tag_targets(busiest),
        ),
        (
            "list_tag_targets(busiest, page of 20)",
            lambda: tags.list_tag_targets(busiest, skip=10, limit=20),
        ),
        ("count_tag_targets(busiest)", lambda: tags.count_tag_targets(busiest)),
        (
            "list_tag_targets(PII, page of 20)",
            lambda: tags.list_tag_targets(pii_id, skip=1000, limit=20),
        ),
        ("count_tag_targets(PII, 2,000)", lambda: tags.count_tag_targets(pii_id)),
        (
            "fetch_tags_map(column, 1,000)",
            lambda: tags.fetch_tags_map("column", columns),
        ),
        ("fetch_tags_map(table, 100)", lambda: tags.fetch_tags_map("table", tables)),
        ("list_rules (50)", lambda: rules.list_rules()),
        ("list_rules(search tag name)", lambda: rules.list_rules(search="tag 17")),
        ("count_rules", lambda: rules.count_rules()),
        (
            "pii_tagged_column_ids(1,000)",
            lambda: pii.pii_tagged_column_ids(columns),
        ),
        (
            "fetch_attributes_of_pii_columns()",
            lambda: pii.fetch_attributes_of_pii_columns(),
        ),
        (
            "fetch_attributes_of_pii_columns(100)",
            lambda: pii.fetch_attributes_of_pii_columns(pii_columns),
        ),
    ]


@pytest.fixture
def loaded() -> Iterator[tuple[Catalog, Catalog]]:
    from auto_ontology.infra.mysql import store_configured

    if not store_configured():
        pytest.skip("MYSQL_* not set")
    catalog = catalog_timing._catalog()
    governance = _governance(catalog)
    _unload_rondb(governance)
    catalog_timing._unload_rondb(catalog)
    yield catalog, governance
    _unload_rondb(governance)
    catalog_timing._unload_rondb(catalog)


def test_print_governance_read_timings(
    loaded: tuple[Catalog, Catalog], tmp_path: Path
) -> None:
    catalog, governance = loaded
    catalog_timing._load_rondb(catalog)
    _load_rondb(governance)
    rondb = catalog_timing._time(_reads(catalog, governance, "auto_ontology.dal"))

    with support.graph_job(tmp_path):
        catalog_timing._load_relate(catalog)
        _load_relate(governance)
        counts = support.graph_counts()
        graph = catalog_timing._time(
            _reads(catalog, governance, "auto_ontology.dal_graph")
        )

    print(f"\nrelate store: {counts[0]} nodes, {counts[1]} relationships")
    print(f"{'read':45} {'relate med':>10} {'worst':>8} {'RonDB med':>10} {'worst':>8}")
    for name, (median, worst) in graph.items():
        sql_median, sql_worst = rondb[name]
        print(
            f"{name:45} {median:10.2f} {worst:8.2f} {sql_median:10.2f} {sql_worst:8.2f}"
        )
