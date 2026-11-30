# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The terms group's reads at the reference size, against a threshold.

Not collected with the suite: run it by naming the file, with the suite's
environment:

    uv run pytest auto_ontology/dal/tests/terms_timing.py -s -p no:cacheprovider

The catalog is :mod:`.catalog_timing`'s: 3 databases of 500 tables of 23
columns, 17,250 foreign keys, 15,000 column joins, and a Term with an
attribute on every fifth table, which a column of the next table references.
On it this adds a family per schema holding every Term of that schema. Each
read runs 20 times after one run that is not counted; the table prints the
median and the worst in milliseconds, and the test fails when a median is
over its threshold in :data:`THRESHOLDS_MS` (:mod:`.catalog_timing`).
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from auto_ontology.dal.tests import catalog_timing, support
from auto_ontology.dal.tests.catalog_timing import COLUMNS


def _families(catalog: dict[str, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    """``(schema_id, prefix, {term_id: base_name})`` per schema, as rows."""
    tables = {table["id"]: table for table in catalog["tables"]}
    members: dict[str, dict[str, str]] = {}
    for link in catalog["represents"]:
        table = tables[link["source"]]
        members.setdefault(table["schema_id"], {})[link["target"]] = table["name"]
    return [
        {"schema_id": schema_id, "prefix": "table_", "members": found}
        for schema_id, found in members.items()
    ]


def _reads(
    catalog: dict[str, list[dict[str, Any]]],
) -> list[tuple[str, Callable[[], Any]]]:
    """``(name, call)`` for the group's reads."""
    from auto_ontology.dal import attributes, candidates, terms
    from auto_ontology.dal import term_families as families

    database = catalog["databases"][1]["name"]
    term = catalog["terms"][100]["id"]
    other_term = catalog["terms"][101]["id"]
    attribute_ids = [a["id"] for a in catalog["attributes"][:100]]
    position = 5 * 100
    table = catalog["tables"][position]["id"]
    referencing = catalog["columns"][(position + 1) * COLUMNS + 3]["id"]
    owner = catalog["columns"][position * COLUMNS + 1]["id"]
    some_columns = [c["id"] for c in catalog["columns"][9000:9023]]
    some_tables = [t["id"] for t in catalog["tables"][700:710]]
    return [
        ("fetch_all_terms (300)", lambda: terms.fetch_all_terms()),
        ("fetch_all_terms(page)", lambda: terms.fetch_all_terms(skip=100, limit=20)),
        ("count_terms", lambda: terms.count_terms()),
        ("get_full_term_by_id", lambda: terms.get_full_term_by_id(term)),
        ("term_is_in_scope", lambda: terms.term_is_in_scope(term)),
        ("get_term_certification", lambda: terms.get_term_certification(term)),
        ("semantic_layer_calculated", terms.semantic_layer_calculated),
        ("get_term_record_for_table", lambda: terms.get_term_record_for_table(table)),
        (
            "fetch_all_terms_and_attributes (300+300)",
            lambda: terms.fetch_all_terms_and_attributes(),
        ),
        ("fetch_term_zones_map(1)", lambda: terms.fetch_term_zones_map(None, [term])),
        ("fetch_table_schema_map(db)", lambda: terms.fetch_table_schema_map(database)),
        ("fetch_terms_with_sqls", lambda: terms.fetch_terms_with_sqls()),
        (
            "fetch_terms_and_attributes_for_table",
            lambda: terms.fetch_terms_and_attributes_for_table(table),
        ),
        (
            "fetch_term_and_column_attributes_for_embedding",
            lambda: terms.fetch_term_and_column_attributes_for_embedding(term),
        ),
        (
            "fetch_column_attribute_embedding_contexts_by_column_id",
            lambda: terms.fetch_column_attribute_embedding_contexts_by_column_id(owner),
        ),
        (
            "fetch_column_attribute_counts (300)",
            lambda: terms.fetch_column_attribute_counts(),
        ),
        (
            "fetch_column_attributes_by_term_id",
            lambda: terms.fetch_column_attributes_by_term_id(term),
        ),
        (
            "fetch_semantic_coverage(23, 10)",
            lambda: terms.fetch_semantic_coverage(some_columns, some_tables),
        ),
        ("fetch_term_table_pairs (all)", lambda: terms.fetch_term_table_pairs()),
        (
            "fetch_term_table_pairs(db)",
            lambda: terms.fetch_term_table_pairs(database_name=database),
        ),
        ("fetch_related_terms", lambda: terms.fetch_related_terms(term)),
        (
            "fetch_related_terms_counts (all)",
            lambda: terms.fetch_related_terms_counts(),
        ),
        ("find_term_link_path", lambda: terms.find_term_link_path(term, other_term)),
        (
            "fetch_attr_column_contexts(100)",
            lambda: attributes.fetch_attr_column_contexts(
                attribute_ids, database_name=database
            ),
        ),
        (
            "fetch_column_attribute_columns_map(100)",
            lambda: attributes.fetch_column_attribute_columns_map(attribute_ids),
        ),
        (
            "find_unlinked_fk_columns(db, 11,500)",
            lambda: attributes.find_unlinked_fk_columns(database),
        ),
        (
            "fetch_value_key_candidates(db)",
            lambda: attributes.fetch_value_key_candidates(database),
        ),
        (
            "fetch_attributes_to_describe(db)",
            lambda: attributes.fetch_attributes_to_describe(database),
        ),
        (
            "fetch_semantic_fk_ends(db)",
            lambda: attributes.fetch_semantic_fk_ends(database),
        ),
        (
            "fetch_semantic_fk_join_groups(db)",
            lambda: attributes.fetch_semantic_fk_join_groups(database),
        ),
        (
            "column_participates_in_semantic_fk",
            lambda: attributes.column_participates_in_semantic_fk(owner),
        ),
        ("find_join_path", lambda: attributes.find_join_path(referencing, owner)),
        (
            "find_anchor_hub_siblings",
            lambda: attributes.find_anchor_hub_siblings(table),
        ),
        (
            "find_connected_junction_tables(10)",
            lambda: attributes.find_connected_junction_tables(some_tables),
        ),
        (
            "fetch_family_candidates(db)",
            lambda: families.fetch_family_candidates(database),
        ),
        ("fetch_family_edges(db)", lambda: families.fetch_family_edges(database)),
        ("fetch_table_families(db)", lambda: families.fetch_table_families(database)),
        (
            "expand_info(23 columns, 10 tables)",
            lambda: candidates.expand_info(
                [{"id": c, "label": "Column"} for c in some_columns]
                + [{"id": t, "label": "Table"} for t in some_tables]
            ),
        ),
    ]


def _families_relate(rows: list[dict[str, Any]]) -> None:
    from auto_ontology.dal import term_families

    _families_by_database(rows, term_families.replace_term_families)


_SCHEMA_DATABASE: dict[str, str] = {}


def _families_by_database(
    rows: list[dict[str, Any]], replace: Callable[..., int]
) -> None:
    by_database: dict[str, list[tuple[str, str, dict[str, str]]]] = {}
    for row in rows:
        by_database.setdefault(_SCHEMA_DATABASE[row["schema_id"]], []).append(
            (row["schema_id"], row["prefix"], row["members"])
        )
    for database, families in by_database.items():
        replace(database, families)


@pytest.fixture
def catalog() -> dict[str, list[dict[str, Any]]]:
    from auto_ontology.infra.mysql import store_configured

    if not store_configured():
        pytest.skip("MYSQL_* not set")
    built = catalog_timing._catalog()
    names = {database["id"]: database["name"] for database in built["databases"]}
    _SCHEMA_DATABASE.update(
        {schema["id"]: names[schema["database_id"]] for schema in built["schemas"]}
    )
    return built


#: Milliseconds each read's median may take.
THRESHOLDS_MS: dict[str, float] = {
    "fetch_all_terms (300)": 165,
    "fetch_all_terms(page)": 27,
    "count_terms": 6.4,
    "get_full_term_by_id": 5.8,
    "term_is_in_scope": 5.0,
    "get_term_certification": 5.0,
    "semantic_layer_calculated": 5.0,
    "get_term_record_for_table": 5.0,
    "fetch_all_terms_and_attributes (300+300)": 285,
    "fetch_term_zones_map(1)": 9.6,
    "fetch_table_schema_map(db)": 12,
    "fetch_terms_with_sqls": 17,
    "fetch_terms_and_attributes_for_table": 6.0,
    "fetch_term_and_column_attributes_for_embedding": 5.0,
    "fetch_column_attribute_embedding_contexts_by_column_id": 5.0,
    "fetch_column_attribute_counts (300)": 12,
    "fetch_column_attributes_by_term_id": 6.3,
    "fetch_semantic_coverage(23, 10)": 5.4,
    "fetch_term_table_pairs (all)": 70,
    "fetch_term_table_pairs(db)": 58,
    "fetch_related_terms": 5.7,
    "fetch_related_terms_counts (all)": 60,
    "find_term_link_path": 16,
    "fetch_attr_column_contexts(100)": 34,
    "fetch_column_attribute_columns_map(100)": 18,
    "find_unlinked_fk_columns(db, 11,500)": 810,
    "fetch_value_key_candidates(db)": 5.8,
    "fetch_attributes_to_describe(db)": 5.0,
    "fetch_semantic_fk_ends(db)": 32,
    "fetch_semantic_fk_join_groups(db)": 35,
    "column_participates_in_semantic_fk": 5.0,
    "find_join_path": 32,
    "find_anchor_hub_siblings": 5.0,
    "find_connected_junction_tables(10)": 9.7,
    "fetch_family_candidates(db)": 40,
    "fetch_family_edges(db)": 445,
    "fetch_table_families(db)": 11,
    "expand_info(23 columns, 10 tables)": 15,
}


def test_terms_reads_within_their_thresholds(
    catalog: dict[str, list[dict[str, Any]]], tmp_path: Path
) -> None:
    with support.graph_job(tmp_path) as job:
        catalog_timing._load_relate(catalog)
        _families_relate(_families(catalog))
        support.settle(job)
        counts = support.graph_counts()
        timings = catalog_timing._time(_reads(catalog))

    print(f"\nrelate store: {counts[0]} nodes, {counts[1]} relationships")
    over = support.over_thresholds("terms reads", timings, THRESHOLDS_MS)
    assert not over, over
