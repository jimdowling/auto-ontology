<!--
SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Graph leg baseline

The first run of the whole suite with `AUTO_ONTOLOGY_DAL=graph`
(`auto_ontology/_dal_switch.py`), recorded when the leg was added (switch
design, step S2). Every later step that fixes a group below brings its count
down; the leg becomes required once it is green.

Run on 2026-11-30, from 8e52ae44 with S1 and S2 applied, against the local
NDB cluster (`make test-graph`, with `MYSQL_DB=ontology_s12`). The modules in
graph mode were those in `PORTED`, `PARTIAL` and `SPLIT` of `_dal_switch.py`
at that time: datasources, the catalog write path, groups, pii, rules, terms,
attributes, candidates, sql_attributes, custom_analyses, pql_analyses, tags,
users, zones, owners, term_families and the acronyms of settings.

## Counts

| | Graph leg |
|---|---|
| Collected | 4,287, and 3 test modules that do not import |
| Passed | 3,851 |
| Failed | 276 |
| Errors | 130: 127 in fixture setup, 3 test modules |
| Skipped | 33: 31 that compare the port with RonDB (a), and the live Databricks and MySQL connector tests, which the SQL leg skips too |
| Time | 6 min 53 s |

The SQL leg of the same tree collects 4,487, skips the two live connector
tests and passes all the others but one: the analyses differential, which finds a `PII` tag that an earlier test left on
RonDB. It fails the same way on 8e52ae44 without S1 and S2, passes when its
file runs alone, and 15057003 on the ticket branch fixes it.

(a) The differential tests and `test_dal_graph_surface.py` of `dal_graph/`,
which need the RonDB modules under their own names. They run on the SQL leg
only, and are deleted at the switch.

The three test modules that do not import hold 200 tests on the SQL leg:
`dal/tests/test_tags.py` (150), `test_exploration.py` (38) and
`test_users.py` (12).

No test failed through the guard: the graph refused no call that the code
then swallowed.

## Failures by cause

406 in all: 276 failures and 130 errors.

### Missing binding: 141

| Count | Tests | Where | Fixed by |
|---|---|---|---|
| 125 | `dal/tests/test_golden.py` | the module-scoped `live` fixture seeds and captures before any test's binding exists (`test_golden.py:57`) | S5 |
| 2 | `dal/tests/test_golden_writes.py` | the module-scoped replay (`test_golden_writes.py:52`) | S5 |
| 14 | `catalog/tests/test_incremental_ingest.py` | `add_table` runs on the thread pool of `catalog/services/schema.py:81` without `carry()` (`schema.py:25`) | S3 |

### Unported module: 26

| Count | Tests | Cause | Fixed by |
|---|---|---|---|
| 3 | `dal/tests/test_tags.py`, `test_users.py`, `test_exploration.py` (test modules, errors) | they import the SQL-typed `apply_labels_now_matched` and `resolve_table_filter`, and `dal/exploration.py` imports the private `_count_of` and `_terms_count` of `dal.datasources` | S0 group D and E, S4 |
| 7 | `dal/tests/test_dal_surface.py` | exploration does not import (1); owners, settings, tags, term_families, users and zones lack their SQL-typed functions, settings its acronyms, which `dal_graph.acronyms` defines (6) | S0, then S5's `EXPECTED_CHANGES` |
| 7 | `server/rules/tests/test_service.py` | `tags.remove_labels_no_longer_matched` and `apply_labels_now_matched` | S0 group D |
| 7 | `semantic/tests/test_entity_columns.py` (5), `jobs/tests/test_resolve.py` (2) | `dal/entity_columns.py` is on RonDB, and the shared seed (`entities/tests/catalog.py`) inserts rows into RonDB | S0 P1f `NAMES`, S4 |
| 2 | `dal/tests/test_model_interchange.py` | `dal/model_interchange.py` writes RonDB; the catalog read after it goes to the graph, which is empty | S0 group F |

Because `dal/exploration.py` does not import, `server/exploration/service.py`
does not either, and `create_app()` fails in graph mode until exploration is
ported. No test builds the whole app, so this shows only in the three counts
above.

### Compares the port with RonDB in one test: 2

`dal_graph/tests/test_governance_named_cases.py::test_tags_lacks_only_the_two_functions_that_take_sql_statements`
and
`test_analyses_named_cases.py::test_trailing_spaces_matched_on_rondb_and_do_not_on_relate`
call `auto_ontology.dal.<module>` as the RonDB side, which graph mode
replaces with the port. They pass on the SQL leg and go with the differential
harness at the switch.

### The test seeds or inspects RonDB directly: 237

The test writes its fixture rows into RonDB tables with SQL, or reads RonDB
tables to check a write, and calls a function that now reads or writes the
graph. The answer is empty, `None` or a missing key. Three of them also reach
into a SQL module's internals: `attributes.store`, `candidates._NODE_TABLES`
and `terms.upsert`. All are rewritten as builders on the public surface
in S4 (D18 part 4).

| Count | Test module |
|---|---|
| 55 | `dal/tests/test_terms.py` |
| 43 | `dal/tests/test_attributes.py` |
| 28 | `dal/tests/test_datasources_semantic.py` |
| 28 | `dal/tests/test_sql_attributes.py` |
| 15 | `dal/tests/test_analyses.py` |
| 12 | `dal/tests/test_candidates.py` |
| 12 | `dal/tests/test_column_properties.py` |
| 9 | `catalog/store/tests/test_rows_and_links.py` |
| 8 | `dal/tests/test_rules.py` |
| 7 | `dal/tests/test_zones.py` |
| 6 | `dal/tests/test_metadata_batch.py` |
| 5 | `catalog/store/tests/test_review_regressions.py` |
| 4 | `dal/tests/test_term_families.py` |
| 3 | `catalog/store/tests/test_primary_keys.py` |
| 1 | `hopsworks/tests/test_mounting.py` |
| 1 | `hopsworks/tests/test_semantic_suggest.py` |

### Real difference: none found

No failure traced to a function that answers differently on the graph. That
is a statement about this run only: the 237 above hide whatever their tests
would find once they seed through the public surface, and the goldens did not
run.
