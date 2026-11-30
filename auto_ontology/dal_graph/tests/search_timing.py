# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The search group's reads and the rule replay at the reference size, on
relate and on RonDB.

Not collected with the suite: run it by naming the file, with the suite's
environment:

    uv run pytest auto_ontology/dal_graph/tests/search_timing.py -s -p no:cacheprovider

The catalog is :mod:`.catalog_timing`'s: 3 databases of 500 tables of 23
columns, 200 tags on 5,000 tables and columns, and a Term on every fifth table
with an attribute. On it this adds a fourth database of 500 tables of 34
columns named ``col_x<n>``, so that ``col_`` names 50,000 columns, and one
rule applying one tag. Each read runs 20 times on each store after one run
that is not counted; the table prints the median and the worst in
milliseconds. The replay's three passes (the first, labelling 50,000 columns;
a settled one, writing nothing; one taking every label back) run once each.
"""

from __future__ import annotations

import importlib
import json
import random
import time
import uuid
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest

from auto_ontology.dal_graph.tests import catalog_timing, support
from auto_ontology.store import cypher

Catalog = dict[str, list[dict[str, Any]]]

EXTRA_TABLES, EXTRA_COLUMNS = 500, 34


def _extra(seed: int = 13) -> Catalog:
    """A fourth database, in :func:`catalog_timing._catalog`'s shape, and the
    rule the replay runs."""
    rng = random.Random(seed)

    def uid() -> str:
        return str(uuid.UUID(int=rng.getrandbits(128), version=4))

    out: Catalog = {
        key: []
        for key in (
            "databases",
            "schemas",
            "tables",
            "columns",
            "tags",
            "fks",
            "table_joins",
            "joins",
            "unions",
            "tagged_tables",
            "tagged_columns",
            "terms",
            "attributes",
            "represents",
            "has_attribute",
            "semantic_fk",
        )
    }
    database = {"id": uid(), "name": "timing_db_extra"}
    out["databases"].append(database)
    for s in range(5):
        schema = {"id": uid(), "database_id": database["id"], "name": f"extra_{s}"}
        out["schemas"].append(schema)
        for t in range(EXTRA_TABLES // 5):
            table = {
                "id": uid(),
                "schema_id": schema["id"],
                "name": f"extra_{s}_{t}",
                "table_type": "base table",
            }
            out["tables"].append(table)
            for c in range(EXTRA_COLUMNS):
                out["columns"].append(
                    {
                        "id": uid(),
                        "table_id": table["id"],
                        "name": f"col_x{c}",
                        "ordinal_position": c + 1,
                    }
                )
    out["rules"] = [
        {
            "id": uid(),
            "name": "timing replay",
            "search_term": "col_",
            "text_match_option": "contains",
            "filters": json.dumps({"objects": ["Column"]}),
            "created_by": "timing",
        }
    ]
    return out


def _load_rule_relate(extra: Catalog, tag_id: str) -> None:
    cypher.write_rows(
        "UNWIND $rows AS row\n"
        "CREATE (r:Rule) SET r = row SET r += $prov\n"
        "WITH r MATCH (g:Tag {id: $tag})\n"
        "CREATE (r)-[a:APPLIES {position: 0}]->(g) SET a += $prov",
        [{**rule, "name_key": rule["name"]} for rule in extra["rules"]],
        tag=tag_id,
    )


def _load_rule_rondb(extra: Catalog, tag_id: str) -> None:
    from auto_ontology.dal import schema as s
    from auto_ontology.dal.session import store

    store().query_write(s.rule.insert(), extra["rules"])
    store().query_write(
        s.rule__tag.insert(),
        [
            {"rule_id": rule["id"], "tag_id": tag_id, "position": 0}
            for rule in extra["rules"]
        ],
    )


def _unload_rondb(catalog: Catalog, extra: Catalog) -> None:
    """The rule's labels a batch per transaction first: deleting the rule or
    its tag would cascade to more rows than NDB changes in one."""
    from sqlalchemy import select

    from auto_ontology.dal import schema as s
    from auto_ontology.dal.session import store

    rules = [rule["id"] for rule in extra["rules"]]
    labels = [
        row["id"]
        for row in store().query_read(
            select(s.tag_target.c.id).where(s.tag_target.c.rule_id.in_(rules))
        )
    ]
    for batch in cypher.batches(labels, 1000):
        store().query_write(s.tag_target.delete().where(s.tag_target.c.id.in_(batch)))
    store().query_write(s.rule.delete().where(s.rule.c.id.in_(rules)))
    catalog_timing._unload_rondb(extra)
    catalog_timing._unload_rondb(catalog)


def _reads(catalog: Catalog, prefix: str) -> list[tuple[str, Callable[[], Any]]]:
    search = importlib.import_module(f"{prefix}.search")
    every = set(search.SEARCH_OBJECT_TYPES)
    busiest = catalog["tagged_columns"][0]["tag"]
    database = catalog["databases"][1]["id"]
    schema = catalog["schemas"][7]["id"]

    def read(
        name: str, term: str, types: set[str], **kwargs: Any
    ) -> list[tuple[str, Callable[[], Any]]]:
        arguments = {
            "include_description": False,
            "synonym_tokens": search.synonym_word_tokens(term),
            **kwargs,
        }
        tokens = search.search_tokens(term)
        return [
            (
                f"fetch_global_search({name})",
                lambda: search.fetch_global_search(
                    tokens, types, synonym_limit=20, **arguments
                ),
            ),
            (
                f"count_global_search({name})",
                lambda: search.count_global_search(tokens, types, **arguments),
            ),
            (
                f"matching_ids({name})",
                lambda: search.matching_ids(tokens, types, **arguments),
            ),
        ]

    return [
        *read("col_1, all", "col_1", every),
        *read("col_, columns", "col_", {"Column"}),
        *read("table_3_4, all", "table_3_4", every),
        *read("timing term 5, terms", "timing term 5", {"Term"}),
        *read("column 3., descriptions", "Column 3.", every, include_description=True),
        *read("col_2, a tag", "col_2", every, tag_ids=[busiest]),
        *read("col_2, untagged", "col_2", every, include_untagged=True),
        *read("col_2, a database", "col_2", every, data_ids=[database]),
        *read("col_2, a schema", "col_2", every, data_ids=[schema]),
        *read("nothing matches", "zzz_none", every),
    ]


def _replay(prefix: str, rule_id: str, tag_id: str) -> dict[str, tuple[float, int]]:
    """The rule's three passes, each timed once: ``{pass: (ms, count)}``."""
    search = importlib.import_module(f"{prefix}.search")
    tags = importlib.import_module(f"{prefix}.tags")

    def match() -> dict[str, set[str]]:
        found = search.matching_ids(["col_"], {"Column"}, include_description=False)
        return {"column": found.get("Column", set())}

    found: dict[str, tuple[float, int]] = {}

    def timed(name: str, call: Callable[[], int]) -> None:
        started = time.perf_counter()
        try:
            count: Any = call()
        except Exception as exc:  # noqa: BLE001 - reported in the table
            count = f"{type(exc).__name__}: {str(exc)[:160]}"
        found[name] = ((time.perf_counter() - started) * 1000, count)

    timed("match (50,000 ids)", lambda: len(match()["column"]))
    targets = match()
    timed(
        "remove, first pass",
        lambda: tags.remove_labels_no_longer_matched(rule_id=rule_id, targets=targets),
    )
    timed(
        "apply, first pass",
        lambda: tags.apply_labels_now_matched(
            rule_id=rule_id, tag_ids=[tag_id], targets=targets
        ),
    )
    timed(
        "remove, settled",
        lambda: tags.remove_labels_no_longer_matched(rule_id=rule_id, targets=targets),
    )
    timed(
        "apply, settled",
        lambda: tags.apply_labels_now_matched(
            rule_id=rule_id, tag_ids=[tag_id], targets=targets
        ),
    )
    timed(
        "remove, matching nothing",
        lambda: tags.remove_labels_no_longer_matched(rule_id=rule_id, targets={}),
    )
    return found


@pytest.fixture
def loaded() -> Iterator[tuple[Catalog, Catalog]]:
    from auto_ontology.infra.mysql import store_configured

    if not store_configured():
        pytest.skip("MYSQL_* not set")
    catalog = catalog_timing._catalog()
    extra = _extra()
    _unload_rondb(catalog, extra)
    yield catalog, extra
    _unload_rondb(catalog, extra)


def _print(title: str, graph: dict[str, Any], rondb: dict[str, Any]) -> None:
    print(f"\n{title}")
    print(f"{'read':48} {'relate med':>10} {'worst':>8} {'RonDB med':>10} {'worst':>8}")
    for name, (median, worst) in graph.items():
        sql_median, sql_worst = rondb[name]
        print(
            f"{name:48} {median:10.2f} {worst:8.2f} {sql_median:10.2f} {sql_worst:8.2f}"
        )


def test_print_search_timings(loaded: tuple[Catalog, Catalog], tmp_path: Path) -> None:
    catalog, extra = loaded
    tag_id = catalog["tags"][0]["id"]
    rule_id = extra["rules"][0]["id"]

    catalog_timing._load_rondb(catalog)
    catalog_timing._load_rondb(extra)
    _load_rule_rondb(extra, tag_id)
    rondb = catalog_timing._time(_reads(catalog, "auto_ontology.dal"))
    rondb_replay = _replay("auto_ontology.dal", rule_id, tag_id)

    with support.graph_job(tmp_path):
        catalog_timing._load_relate(catalog)
        catalog_timing._load_relate(extra)
        _load_rule_relate(extra, tag_id)
        counts = support.graph_counts()
        graph = catalog_timing._time(_reads(catalog, "auto_ontology.dal_graph"))
        graph_replay = _replay("auto_ontology.dal_graph", rule_id, tag_id)

    print(f"\nrelate store: {counts[0]} nodes, {counts[1]} relationships")
    _print("reads", graph, rondb)
    print("\nreplay, once each")
    print(f"{'pass':48} {'relate ms':>10} {'count':>8} {'RonDB ms':>10} {'count':>8}")
    for name, (ms, count) in graph_replay.items():
        sql_ms, sql_count = rondb_replay[name]
        print(f"{name:48} {ms:10.0f} {count!s:>8} {sql_ms:10.0f} {sql_count!s:>8}")
