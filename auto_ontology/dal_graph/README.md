<!--
SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Porting a group of `dal/` to the graph

`dal_graph/` holds the data-access layer on relate, with the signatures of
`auto_ontology/dal/`. The catalog group is ported. Port the next group in this
order; each step names the file that holds the precedent.

1. **Read the SQL body and its tests as the spec.** What a function returns,
   raises, orders and defaults is what the SQL did, including what SQL did
   without being asked (`tests/test_catalog_named_cases.py` lists those).
2. **Declare the schema in `store/graph_schema.py`.** Add your `NodeModel`s,
   your `OWNED` entries and one `Step` to `STEPS`. Index everything your group
   looks up by id or by key. Never declare `src`, `src_ref`, `at`, `by` or
   `gen`: the module fails to import.
3. **Write only through `store/cypher.py`.** `merge_node`, `move_node`,
   `write`, `write_rows`, `delete_nodes`. Reads use `cypher.read` and never
   open a transaction.
4. **Stamp every node and relationship you create or change** (plan D29).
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
5. **One `MATCH` clause per hop.** Never a pattern comprehension that changes
   direction twice: relate 1.4.0 walks it from the far end (9.8 s against
   7 ms). Resolve the far side in a second statement, by id.
6. **Make ids, timestamps, hashes and name keys in Python.**
7. **Maps are not properties.** Store them as JSON text.
8. **End every order in a unique key.** MySQL put NULLs first; use
   `cypher.nulls_first`.
9. **Keep MySQL's string rules.** `TRIM` strips spaces only. A binary
   collation means exact, case-sensitive keys. One rule is not kept:
   `utf8mb4_bin` pads, so RonDB's `=` and unique keys ignored trailing
   spaces, and the port compares exactly
   (`tests/test_analyses_named_cases.py` pins both).
10. **Replace try-insert-catch-duplicate** by `merge_node` or a lookup.
11. **Add the module to `PORTED`** in `auto_ontology/_dal_switch.py`: the
    surface test checks it, and `AUTO_ONTOLOGY_DAL=graph` puts it in its
    counterpart's place (`make test-graph`).
12. **Extend the differential harness** (`tests/differential.py`,
    `tests/catalog_scenario.py`): add steps, an `Implementation` and a reader
    of your labels and relationship types, and drop
    `provenance.PROPERTIES` from what the reader compares. Keep
    `gate=ProvenanceGate()` on the relate side and start an operation per
    step (`job.operation_id = ...`), as `test_catalog_differential.py` does.
    Seed three mutations (a write that drops the stamp on create, one that
    drops it on change, one that drops it on a relationship) and extend the
    scenario until each is caught. Revert them.
13. **Time your reads.** Add them to `tests/catalog_timing.py` and the plan
    test (`test_a_read_by_id_name_or_key_scans_no_label`).
14. **List the switch.** Every caller of the group, and every thread pool it
    hands store work to: a pool needs `context.carry()`, which carries the
    binding and the `provenance.source` block.

## What relate 1.4.0 does that you would not expect

Found while porting the catalog, governance and access groups.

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
