<!--
SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Writing the data-access layer on the graph

`auto_ontology/dal/` and `auto_ontology/catalog/store/` reach the ontology,
a relate store, through `store/context.py` and `store/cypher.py` only;
`session`, `ops`, `migrations`, `schema`, `schema_version` and the
configurations and prompts of `settings` are RonDB's operational tables; the
analytics `settings` lists are files (`auto_ontology/infra/chat_files.py`).
Each module was ported from a SQL body, which stays the specification
of what SQL did without being asked: it is in the history at the parent of the
move, and the named cases (`tests/test_*_named_cases.py`) pin each of those
guarantees. When you add or change a function:

1. **Declare the schema in `store/graph_schema.py`.** Add your `NodeModel`s,
   your `OWNED` entries and one `Step` appended to `STEPS`, never an edit of
   an applied one; a renamed or removed label, type or property bumps
   `GRAPH_MODEL`. Index everything your group looks up by id or by key. Never
   declare `src`, `src_ref`, `at`, `by` or `gen`: the module fails to import.
   List a new label, property or relationship type in `store/allowlist.py`
   as allowed or withheld for the project's copy.
2. **Write only through `store/cypher.py`.** `merge_node`, `move_node`,
   `write`, `write_rows`, `delete_nodes`. Reads use `cypher.read` and never
   open a transaction.
3. **Stamp every node and relationship you create or change** (plan D29).
   `merge_node` and `move_node` do it for you. In your own statement:
   - `SET n += $prov` on what it creates; on a `MERGE`,
     `ON CREATE SET r += $prov`.
   - Wrap what it changes in `cypher.changing("n", "SET n += $values")`: it
     restamps only when a property changed, and keeps `gen`.
   - `write` and `write_rows` fill `$prov` from `cypher.stamp()`. Never set
     the five yourself and never call Cypher's `datetime()`.
   - One `ON CREATE SET` and one `ON MATCH SET` per `MERGE`: relate 1.4.0
     keeps only the last clause of each kind.
   - A path whose facts are not the binding's default source says so:
     `with provenance.source(Source.MODEL, model_name):` around a model call,
     `Source.IMPORT` around an import, `Source.RULE` with the rule id. The
     query history does it in `catalog/store/queries.py`.
   - A reset followed by a set restamps what did not change. Write the final
     value once per node instead (`_replace_pks` in
     `catalog/store/schemas.py`).
4. **One `MATCH` clause per hop.** Never a pattern comprehension that changes
   direction twice: relate 1.4.0 walks it from the far end (9.8 s against
   7 ms). Resolve the far side in a second statement, by id.
5. **Make ids, timestamps, hashes and name keys in Python.**
6. **Maps are not properties.** Store them as JSON text.
7. **End every order in a unique key.** MySQL put NULLs first; use
   `cypher.nulls_first`.
8. **Keep MySQL's string rules.** `TRIM` strips spaces only. A binary
   collation means exact, case-sensitive keys. One rule is not kept:
   `utf8mb4_bin` pads, so RonDB's `=` and unique keys ignored trailing
   spaces, and the graph compares exactly
   (`tests/test_analyses_named_cases.py`).
9. **Replace try-insert-catch-duplicate** by `merge_node` or a lookup.
10. **Pin what the graph does without being asked** in a named case, and the
    provenance of each kind of write with `tests/support.ProvenanceGate`, as
    `tests/test_entity_columns_named_cases.py` does: start an operation per
    step (`job.operation_id = ...`) and check the whole graph after it.
11. **Time your reads.** Add them to the group's `tests/*_timing.py` with a
    threshold of about twice their median at the reference size, and to the
    plan test (`test_a_read_by_id_name_or_key_scans_no_label` in
    `tests/test_catalog_named_cases.py`).
12. **Keep the surface.** A change of a public signature regenerates
    `tests/dal_surface.json`
    (`uv run python -m auto_ontology.dal.tests.test_dal_surface`), and a
    change of what a read or a write does shows in the goldens
    (`tests/test_golden.py`, `tests/test_golden_writes.py`), whose
    recordings are the specification.
13. **Carry the binding.** A thread pool that runs store work submits it
    through `context.carry()`, which carries the binding and the
    `provenance.source` block; a call with no binding raises
    `GraphNotBoundError`, which nothing may take for an empty result.

## What relate 1.4.0 does that you would not expect

Found while porting the catalog, governance and access groups from RonDB.

- `MATCH (z:Zone {id: id})` with `id` bound by `UNWIND` plans a label
  scan; `MATCH (z:Zone) WHERE z.id = id` uses the index.
- An index on a relationship property is created and never used: a lookup
  walks every relationship of the type. Reach the far side through a node
  instead.
- A node key and a uniqueness constraint on the same property conflict
  (`ConstraintConflict`), so declare one or the other.
- A second, equivalent uniqueness constraint under another name is a
  silent no-op.
- The items of one `SET` all read the state before the clause:
  `SET n.m = 8, n.m2 = n.m` stores the old `m`.
- `EXPLAIN` shows a `CALL {}` subquery as one opaque operator, so the scan
  check cannot see inside it; prefer one walk to a union subquery.
- A NOT NULL column of the SQL schema becomes an existence constraint in
  your step, and a fixture that makes your nodes must set those properties.
- Deleting k relationships of one node that has about k of them is
  quadratic: 0.4 s for 5,000, 4.7 s for 20,000, whatever the statement's
  form. A hub delete (a rule's labels, a big tag) pays it.
- A labelled far end inside `EXISTS {}` is planned as a scan of that label
  for every row. Start from the small side instead (the tag, the schema).
- Projecting a node through `WITH n, expr` costs about as much as the scan;
  inline the expression. `WITH ... ORDER BY` then `RETURN ... LIMIT` loses
  the top-K: put `ORDER BY ... LIMIT` on the `RETURN`, or sort the keys and
  read the kept rows by id.

## The bindings

| Who | Binding | `src` by default | `by` | `gen` |
|---|---|---|---|---|
| A request that reads | `context.reading(service)` | cannot write | | |
| A request that writes | `context.writing(service, operation_id, by=user)` | `person` | the user, else the operation | the operation |
| A job | `context.job(writer, kind)` | `provenance.JOB_SOURCES[kind]` | the lease holder, the job run | `writer.operation_id`, new after each publish |

`ontology_checkpoint.operation_id` maps a `gen` to the checkpoint that
published it.
