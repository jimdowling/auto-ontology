<!--
SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Auto-Ontology

Hopsworks fork of NVIDIA Auto-Ontology: a Vite SPA (`/frontend`) served by the
FastAPI app (`/auto_ontology`), which runs as a Hopsworks Python app, with the
pipeline steps as Hopsworks jobs (`auto_ontology/jobs`). The ontology is a
relate graph store; RonDB holds the operational tables.

This file is for **Auto-Ontology maintainers**. User/partner agent skills live in
`skills/` — start at [`AGENTS.md`](./AGENTS.md).

## Dev Commands

Backend commands run from the repo root:

| Command | Description |
|---|---|
| `uv run uvicorn auto_ontology.server.__main__:create_app --factory --reload --host 127.0.0.1 --port 3001` | Start FastAPI on :3001 with hot reload |
| `uv run python -m auto_ontology.server` | Start FastAPI on :3001 without reload (what the container runs) |
| `make ndb-up` | Start the local MySQL NDB Cluster the tests keep the graph's history and the operational tables in (port 33306) |
| `make test` | The Python suite against it |

The app factory is `create_app()` in `auto_ontology/server/__main__.py` — there is no
`auto_ontology/server/main.py`.

## Frontend Rules

In [`frontend/CLAUDE.md`](./frontend/CLAUDE.md), loaded when working under `frontend/`.

## Backend Rules

- **The ontology is a relate store; RonDB holds the operational tables.** One relate store per system (`auto_ontology/store/`) holds the ontology: the catalog, the semantic layer, tags, rules, zones, groups and acronyms. `auto_ontology/dal/` and `auto_ontology/catalog/store/` reach it through `store/context.py` and `store/cypher.py` only; read `auto_ontology/dal/README.md` before writing one of them. RonDB (MySQL NDB Cluster), through SQLAlchemy Core and `dal/session.py`'s pooled engine, holds what any member or job writes at any moment, outside the ontology's generations: configurations, prompts, one row per chat conversation, the job lease, the history of the graph and of its vectors (`ontology_checkpoint`), the description-suggestion cache, the compile history and the schema steps, plus the conversation transcript tables, which the fork does not offer (`auto_ontology/conversations`, plan D30) and keeps as they were.
- **Chat files.** A chat's messages and the analytics of the questions asked are files under the system directory in the owner's home, `<system dir>/chats/<conversation id>/` and `<system dir>/analytics/<yyyy-mm>/` (`auto_ontology/infra/chat_files.py`, plan D50), never under the project's copy: they hold answers with data. A file is written once, under a temporary name and renamed, and never again. No RonDB transaction covers them, so `server/chat/conversation_dal.py` orders its steps: a message's file, then its conversation's row touched; a conversation's directory deleted, then its row. A test that reaches them asks for the `chat_directory` fixture.
- **Bindings.** Every graph call runs in a binding (`store/context.py`); a call without one raises `GraphNotBoundError`, which no `except` may take for an empty result. An app route gets its binding from `server/graph_binding.py` as `server/route_graph.json` classifies it (`read` pins one accepted generation, `write` takes the service's writer and publishes when the route returns, `manual` binds itself, `none` touches RonDB only); a new route goes in that table, and a test holds every route to it. A job runs in `jobs/runtime.pipeline`, a writer with publication points (`Run.publish`, `Run.discard`). A chat worker reads the generation it was pinned to. A thread pool that does store work submits through `context.carry()`. Effects of a write (embeds, job starts, cache invalidation) go through `context.after_commit`, which runs them once the write is accepted. A statement that fails inside `graph_transaction()` leaves it good only for rollback. Tests are bound to a candidate of the session's graph by the root `conftest.py`, discarded when the test ends; build test data through `dal/tests/builders.py`, never with SQL.
- **Schema changes.** A label, relationship type, property, constraint or index of the graph is a new `Step` appended to `STEPS` in `store/graph_schema.py`, applied when a writer checks the store out (`graph_schema.migrate()`), never an edit to an applied one; a renamed or removed label, type or property bumps `GRAPH_MODEL`. An operational table is declared in `auto_ontology/dal/schema.py` and created, in RonDB memory, through the app-tables API (`app.create_table(..., in_memory=True)`/`alter_table`) by the ordered steps in `auto_ontology/dal/migrations.py`: a change is a new step appended there, never an edit to an applied one. NDB refuses TEXT/BLOB on cascade children, caps a row near 14 KB and a transaction at 32,768 rows, and runs READ COMMITTED; read the comments in `schema.py` and use the helpers in `dal/ops.py` before changing a table.
- **The graph store.** The ontology is immutable `checkpoint-<id>` directories under `<system dir>/relate/graph/` in the owner's home, which the `ontology_checkpoint` history in RonDB accepts one generation at a time. The app (`store/serving.py`) and the jobs (`jobs/runtime.pipeline_writer`) are its writers. A checkpoint is never written again under its name, since a HopsFS mount keeps the old file sizes for a path it has read. Nobody finds the graph by listing the store root, which also holds uploads never accepted: the history names the head, `GET /api/graph` names the generation the app serves, and `auto_ontology.graph.reader` and `hops ontology checkpoint` open what they name. Every other member reads the project's copy under `Resources/ontology/<slug>/graph/`, built from `store/allowlist.py` when a job ends and shortly after an app edit is served; nothing an Observer may not see goes in it, so a label, property or relationship type you add is listed there as allowed or withheld. A system built with the earlier layout (the ontology in RonDB tables, or a `relate.db` projection beside `ontology.yaml`) is refused at start and rebuilt.
- **The vectors.** The ontology's vectors are a second lineage, `<system dir>/relate/vectors/` (`auto_ontology/vectors/`), derived from the graph: one renderer per kind (`vectors/render.py`) makes each object's text and metadata from the bound graph alone, and a search drops a hit whose fingerprint is not the one its object has in the caller's graph. They travel with the graph binding (`vectors/bound.py`): a job holds a vectors candidate beside its graph candidate and publishes it right after the graph at each publication point (`jobs/runtime.py`), the app keeps one copy per pod (`vectors/serving.py`), which its chat workers search over a local socket (`vectors/remote.py`). A write that changes what an object's text reads refreshes it once accepted: `context.after_commit(lambda: vectors.bound.refresh({kind: ids}))`; a renderer change bumps its `version`. Search through `vdb.get_vdb`/`shared_vdb` or the retrievers.
- **The goldens are the specification.** `dal/tests/test_golden.py` and `test_golden_writes.py` replay reads and writes recorded on RonDB before the move; a difference the graph makes on purpose is an entry of `dal/tests/golden/dal_writes_graph_accepted.json` pinned by a named case, never a re-recording. `dal/tests/dal_surface.json` freezes the public signatures. The `dal/tests/*_timing.py` scripts, not collected by default, hold every read at the reference size to a threshold.
- **Identity.** Every request carries the Hopsworks proxy's HMAC-signed `X-Hopsworks-User` headers; `server/authz.py` verifies them and maps the member's project role to `admin`/`editor`/`reader`. Route permissions live in `server/route_permissions.json` (regenerate with `uv run python -m dev_tools.generate_route_permissions`); an unlisted route is admin-only.
- **Formatting/Linting**: Run `uv run ruff check auto_ontology/` and `uv run ruff format auto_ontology/` from repo root before committing.
- **Dependencies**: Managed with `uv`. Add dependencies via `uv add`, not pip. Do not edit `pyproject.toml` manually for deps.
- **API prefix**: All routes under `/api/`, one router per package under `auto_ontology/server/`.
- **Type hints**: Required on all function signatures.
- **Exception handlers**: Use plain `def` (not `async def`) for `@app.exception_handler` functions. They perform no async I/O, so synchronous handlers are preferred.
- **Blocking job starts**: The semantic reset route uses plain `def` so FastAPI dispatches its synchronous Hopsworks jobs API call to a worker thread, not the event loop. Keep that dispatch when modifying the route; scoped and unscoped resets still return the same 202 response.

## Git

- Work happens on a branch named after the Hopsworks JIRA ticket, following the Hopsworks workspace commit convention.

### Opening a PR

**A PR is not done until every GitHub Actions workflow passes.** After opening
one, poll `gh pr checks <number>` until no check is pending, then fix whatever
failed and push again — repeat until the run is green. Report the final state
honestly; do not hand back a PR with unexamined or failing checks.

Run these locally first — they are the same gates CI applies, and catching a
failure here costs seconds instead of a CI round-trip:

| Check | Command | Catches |
|---|---|---|
| Ruff | `uv run ruff check auto_ontology/ && uv run ruff format --check auto_ontology/` | Backend lint/format |
| Pytest | `make ndb-up && make test` | Backend tests |
| OpenAPI | `uv run python -m dev_tools.generate_backend_openapi` | **Stale `docs/openapi/*.json`** |
| Frontend | `cd frontend && npx prettier --check . && pnpm lint && pnpm build` | Format, lint, build |

The OpenAPI one is the easy one to miss: `docs/openapi/backend.json` is
committed, and the spec embeds each route's **docstring**.
Editing a docstring on any `@router` handler — not just changing a signature or
model — makes the committed spec stale and fails "Backend spec is up to date".
Regenerate and commit the result whenever a route's code or docs change.
