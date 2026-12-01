# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The search group's reads and the rule replay at the reference size,
against thresholds, with the replay's transaction sizes against the WAL cap.

Not collected with the suite: run it by naming the file, with the suite's
environment:

    uv run pytest auto_ontology/dal/tests/search_timing.py -s -p no:cacheprovider

The catalog is :mod:`.catalog_timing`'s: 3 databases of 500 tables of 23
columns, 200 tags on 5,000 tables and columns, and a Term on every fifth table
with an attribute. On it this adds a fourth database of 500 tables of 34
columns named ``col_x<n>``, so that ``col_`` names 50,000 columns, and one
rule applying one tag. Each read runs 20 times after one run that is not
counted; the table prints the median and the worst in milliseconds, and the
test fails when a median is over its threshold in :data:`THRESHOLDS_MS`
(:mod:`.catalog_timing`). The replay's three passes (the first, labelling
50,000 columns; a settled one, writing nothing; one taking every label back)
run once each, each phase in a transaction of its own as the jobs replay a
rule (``server.rules.service``), against :data:`REPLAY_THRESHOLDS_MS`; the
store is opened with a record limit of half relate's 256 MiB cap on one
record, so a phase that commits is under it, and the bytes each phase's
commit added to the write-ahead log are printed.
"""

from __future__ import annotations

import json
import random
import time
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from auto_ontology.dal.tests import catalog_timing, support
from auto_ontology.store import cypher
from auto_ontology.store.writer import Writer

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


def _reads(catalog: Catalog) -> list[tuple[str, Callable[[], Any]]]:
    from auto_ontology.dal import search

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


def _replay(
    job: Writer, rule_id: str, tag_id: str
) -> dict[str, tuple[float, Any, int]]:
    """The rule's three passes, each timed once: ``{pass: (ms, count, WAL
    bytes of its transaction)}``. The match reads, outside a transaction."""
    from auto_ontology.dal import search, tags
    from auto_ontology.store.context import graph_transaction

    def match() -> dict[str, set[str]]:
        found = search.matching_ids(["col_"], {"Column"}, include_description=False)
        return {"column": found.get("Column", set())}

    found: dict[str, tuple[float, Any, int]] = {}

    def timed(name: str, call: Callable[[], int], *, transaction: bool) -> None:
        before = support.wal_bytes(job)
        started = time.perf_counter()
        try:
            if transaction:
                with graph_transaction():
                    count: Any = call()
            else:
                count = call()
        except Exception as exc:  # noqa: BLE001 - reported in the table
            count = f"{type(exc).__name__}: {str(exc)[:160]}"
        elapsed = (time.perf_counter() - started) * 1000
        found[name] = (elapsed, count, support.wal_bytes(job) - before)

    timed("match (50,000 ids)", lambda: len(match()["column"]), transaction=False)
    targets = match()
    timed(
        "remove, first pass",
        lambda: tags.remove_labels_no_longer_matched(rule_id=rule_id, targets=targets),
        transaction=True,
    )
    timed(
        "apply, first pass",
        lambda: tags.apply_labels_now_matched(
            rule_id=rule_id, tag_ids=[tag_id], targets=targets
        ),
        transaction=True,
    )
    timed(
        "remove, settled",
        lambda: tags.remove_labels_no_longer_matched(rule_id=rule_id, targets=targets),
        transaction=True,
    )
    timed(
        "apply, settled",
        lambda: tags.apply_labels_now_matched(
            rule_id=rule_id, tag_ids=[tag_id], targets=targets
        ),
        transaction=True,
    )
    timed(
        "remove, matching nothing",
        lambda: tags.remove_labels_no_longer_matched(rule_id=rule_id, targets={}),
        transaction=True,
    )
    return found


@pytest.fixture
def loaded() -> tuple[Catalog, Catalog]:
    from auto_ontology.infra.mysql import store_configured

    if not store_configured():
        pytest.skip("MYSQL_* not set")
    return catalog_timing._catalog(), _extra()


#: Milliseconds each read's median may take.
THRESHOLDS_MS: dict[str, float] = {
    "fetch_global_search(col_1, all)": 560,
    "count_global_search(col_1, all)": 870,
    "matching_ids(col_1, all)": 330,
    "fetch_global_search(col_, columns)": 780,
    "count_global_search(col_, columns)": 260,
    "matching_ids(col_, columns)": 510,
    "fetch_global_search(table_3_4, all)": 225,
    "count_global_search(table_3_4, all)": 175,
    "matching_ids(table_3_4, all)": 175,
    "fetch_global_search(timing term 5, terms)": 22,
    "count_global_search(timing term 5, terms)": 8.7,
    "matching_ids(timing term 5, terms)": 12,
    "fetch_global_search(column 3., descriptions)": 395,
    "count_global_search(column 3., descriptions)": 320,
    "matching_ids(column 3., descriptions)": 315,
    "fetch_global_search(col_2, a tag)": 5.0,
    "count_global_search(col_2, a tag)": 5.0,
    "matching_ids(col_2, a tag)": 5.0,
    "fetch_global_search(col_2, untagged)": 295,
    "count_global_search(col_2, untagged)": 340,
    "matching_ids(col_2, untagged)": 355,
    "fetch_global_search(col_2, a database)": 160,
    "count_global_search(col_2, a database)": 65,
    "matching_ids(col_2, a database)": 105,
    "fetch_global_search(col_2, a schema)": 54,
    "count_global_search(col_2, a schema)": 15,
    "matching_ids(col_2, a schema)": 25,
    "fetch_global_search(nothing matches)": 290,
    "count_global_search(nothing matches)": 230,
    "matching_ids(nothing matches)": 220,
}
#: Milliseconds each pass of the replay may take, run once.
REPLAY_THRESHOLDS_MS: dict[str, float] = {
    "match (50,000 ids)": 660,
    "remove, first pass": 50.0,
    "apply, first pass": 11400,
    "remove, settled": 1250,
    "apply, settled": 4250,
    "remove, matching nothing": 50000,
}


def test_search_within_its_thresholds(
    loaded: tuple[Catalog, Catalog], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RELATE_WAL_PAYLOAD_LIMIT", str(support.HALF_WAL_CAP))
    catalog, extra = loaded
    tag_id = catalog["tags"][0]["id"]
    rule_id = extra["rules"][0]["id"]

    with support.graph_job(tmp_path) as job:
        catalog_timing._load_relate(catalog)
        catalog_timing._load_relate(extra)
        _load_rule_relate(extra, tag_id)
        support.settle(job)
        counts = support.graph_counts()
        timings = catalog_timing._time(_reads(catalog))
        support.settle(job)
        replay = _replay(job, rule_id, tag_id)

    print(f"\nrelate store: {counts[0]} nodes, {counts[1]} relationships")
    over = support.over_thresholds("search reads", timings, THRESHOLDS_MS)
    print("\nreplay, once each")
    print(f"{'pass':40} {'ms':>9} {'count':>8} {'WAL MiB':>8} {'limit':>9}")
    for name, (ms, count, wal) in replay.items():
        limit = REPLAY_THRESHOLDS_MS.get(name)
        shown = "-" if limit is None else f"{limit:.0f}"
        print(f"{name:40} {ms:9.0f} {count!s:>8} {wal / 2**20:8.1f} {shown:>9}")
        if limit is None or ms > limit:
            over.append(f"replay {name}: {ms:.0f} ms against {shown}")
    largest = max(wal for _, _, wal in replay.values())
    print(
        f"largest replay transaction, from the WAL's size: {largest / 2**20:.1f} "
        f"MiB, {100 * largest / support.WAL_CAP:.1f}% of the 256 MiB cap; every "
        f"phase committed under a record limit of {support.HALF_WAL_CAP // 2**20} MiB"
    )
    assert replay["match (50,000 ids)"][1] == 50_000
    refused = {
        name: count for name, (_, count, _) in replay.items() if isinstance(count, str)
    }
    assert not refused, refused
    assert not over, over
