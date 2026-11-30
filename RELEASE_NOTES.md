<!--
SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Hopsworks fork: release notes

Upstream's own release notes, including its text-to-SQL benchmarks (BEAVER, BIRD-Interact), are on the [upstream releases page](https://github.com/NVIDIA/auto-ontology/releases). These notes cover what the Hopsworks fork changes and what its changes measure.

## HWORKS-3744: Auto Ontology as a Hopsworks factory

Fork branch `HWORKS-3744`, upstream `v1.3.0` and `main` merged.

### What changed

- **Runs inside a Hopsworks project.** The `ontology` factory builds a system: the API and UI run as one Python app, and ingest, compile, embed, reset, import and resolve run as Hopsworks jobs. Sources are Hopsworks data sources, and identity comes from the Hopsworks app proxy, mapped from the member's project role.
- **The ontology is a relate graph store.** Immutable `checkpoint-<id>` directories in the owner's home, accepted one generation at a time by a history in RonDB; the app and the jobs are writers under a fenced lease. RonDB keeps the operational tables.
- **Members other than the owner read a filtered copy** of each accepted generation under `Resources/ontology/<slug>/graph/`, built from an allowlist that leaves out what an Observer may not see.
- **The vectors are a relate vectors store** beside the graph, derived from it: every object's text is rendered from the graph, and a search drops a hit whose object changed in the caller's generation. Chat workers search the app's copy over a local socket.
- **Restore.** A Data owner lists the retained generations and restores one as a new generation (`hops ontology history`, `hops ontology restore`).
- **Mounting and the semantic layer.** Source tables become external feature groups, and compile publishes each database as a semantic project with suggested questions.
- **Entity resolution.** Columns that name entities are proposed and certified in the app; resolve writes every spelling and the entity it names to online feature groups, and chat finds an entity by any of its spellings.
- **Provenance** on every node and relationship: source, reference, time, who, generation.
- **Compile progress** on the Semantic Compilation settings page: the stage, the tables done and the time running.

### Benchmarks

#### Answers on the example (jim-ontology, OpenAI `gpt-5.4-mini`, `text-embedding-3-small` at 1,024 dimensions)

| Check | Result |
|---|---|
| The five wwi questions, against the source | 5 of 5 |
| Entity resolution on Customer, 80 spellings, 48 entities, against a labelled set | precision 1.0, recall 1.0 (36 of 36 pairs) |
| Loadtest `e2e_ontology` (system build, phases, project copy as an Observer, entity resolution, semantic layer) | 15 of 15 |
| Loadtest `e2e_ontology_lineage` (writers, leases, kills, restore, in separate pods) | 16 of 16 |

#### The store on a cluster (jim-ontology, 2 cores and 4 GiB for the app pod)

| Operation | Median |
|---|---|
| Publish a generation | 1.20 s |
| Verify a checkpoint (download and check) | 0.68 s |
| Upload a checkpoint | 0.43 s |
| Check a checkpoint out | 0.13 s |
| Restore a generation | 1.52 s |
| An edit at the reference size, on an open candidate / as a writer of its own | 2.26 s / 2.74 s |
| A term edit in the app, end to end, edits 10 s apart | 1.50 s (1.37 to 2.00 s) |
| A job's publication until the app serves it | about 1.3 s (0.66 to 2.37 s) |
| The vectors published at a job's publication point | 1.0 to 1.2 s, 17 to 50 ms after the graph |
| The project's copy after an app edit | about 31 s (a 30 s debounce and the build) |
| Upgrade from the feature-group vectors: redeploy to the first answered question | 45 s |

| App pod memory | |
|---|---|
| Idle, after start and six questions | 994 MiB |
| Four questions at once, peak | 2,168 MiB of 4,096 MiB |

#### At the reference size, locally

Reference size: 3 databases of 5 schemas of 100 tables of 23 columns, about 36,800 nodes and 87,900 relationships.

| Operation | Result |
|---|---|
| Vectors store, 36,000 objects at 1,024 dimensions | 205 MB on disk |
| Open it read-only / build its index | 1.35 s / 2.2 s |
| A checked search (the fingerprint check included) | 8 to 40 ms |
| Four searches at once | 44 ms median, 72 ms at the 95th percentile |
| A search from a chat worker over the socket | 0.6 ms more than in the app's process |
| Reconcile with nothing changed / into an empty store | 2.4 to 2.9 s / 12.3 s |
| Import the whole store, statement by statement / in one transaction | 304 s / 1,201 s (86.5 MiB of write-ahead log, 34 percent of relate's cap) |
| Reset one database's semantic layer / catalog | 0.1 s / 1.5 s |
| The largest rule replay transaction | 38.6 MiB of write-ahead log, 15 percent of the cap |

Every read of the data-access layer at the reference size, 20 runs each after one not counted, on fork `e91afd16` with load average 1.2 to 1.5 (`auto_ontology/dal/tests/*_timing.py`). Each read's median is held to a threshold of about twice the largest median measured when the ontology moved to relate; all passed.

| Group | Reads | Median of the medians | 90th percentile | Slowest read |
|---|---:|---:|---:|---|
| Catalog | 41 | 0.3 ms | 28.6 ms | `fetch_schemas_by_ids` of all 34,500 rows, 176 ms |
| Terms | 36 | 2.1 ms | 11.6 ms | `find_unlinked_fk_columns` of a database of 11,500 columns, 159 ms |
| Analyses | 35 | 0.8 ms | 12.6 ms | `fetch_tables_from_sql_attributes` of 50, 27 ms |
| Exploration | 28 | 3.0 ms | 278 ms | `fetch_data_exploration_graph` of a database, 374 ms |
| Governance | 20 | 1.6 ms | 10.6 ms | `pii_tagged_column_ids` of 1,000, 11 ms |
| Access | 20 | 0.6 ms | 5.2 ms | `fetch_table_zones_map` as an admin, 15 ms |
| Search | 30 | 71.7 ms | 144 ms | `fetch_global_search` matching 50,000 columns, 240 ms |

A read in the app's process takes 1.0 ms at the median with no write running (1.2 ms at the 95th percentile).

### Known limits

- Deleting the relationships of one node takes time quadratic in their number in relate 1.4.0: 20,000 take 3.2 s, against 0.74 s to create them.
- Opening and closing a relate store holds Python's interpreter lock (relate issue 1017), so reads in the app's process stall while it publishes: during ten writes a read took 303 ms at the median and 620 ms at the 95th percentile, against 1.0 ms with no write.
- Resolve lists a term's embedding keys by reading the vector feature group, which returns every embedding and at most 10,000 of them.
