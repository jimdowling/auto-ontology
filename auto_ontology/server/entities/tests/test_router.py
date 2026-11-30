# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The entity resolution review routes, through the app's identity check and
route permissions, against the session's store and an alias store in memory."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import time
from collections.abc import Iterator
from datetime import UTC, datetime

import pytest
from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient

from auto_ontology.entities.aliases import ColumnRef, EntityType, MemoryAliasStore
from auto_ontology.entities.engine import Alias, resolve_type
from auto_ontology.entities.tests import catalog as seeded
from auto_ontology.entities.tests.fakes import alias_row
from auto_ontology.hopsworks import identity
from auto_ontology.hopsworks import jobs as hopsworks_jobs
from auto_ontology.server import authz, graph_binding
from auto_ontology.server.entities import router as entities
from auto_ontology.server.entities import service
from auto_ontology.store import lease
from auto_ontology.store.testing import AppGraph

KEY = "app-secret"
OWNER, SCIENTIST, OBSERVER = "owner", "scientist", "observer"


def _signed(username: str) -> dict[str, str]:
    now = int(time.time())
    signature = hmac.new(
        KEY.encode(), f"{username}\n{now}".encode(), hashlib.sha256
    ).hexdigest()
    return {
        "X-Hopsworks-User": username,
        "X-Hopsworks-User-Time": str(now),
        "X-Hopsworks-User-Signature": signature,
    }


@pytest.fixture(autouse=True)
def require_store() -> None:
    if not os.environ.get("MYSQL_USER"):
        pytest.skip("MYSQL_* not set")


@pytest.fixture(autouse=True)
def jobs(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    started: list[str] = []

    def start(step: str, args: str | None = None) -> bool:
        started.append(step)
        return True

    monkeypatch.setattr(hopsworks_jobs, "start_pipeline_job", start)
    return started


@pytest.fixture
def catalog() -> Iterator[seeded.Catalog]:
    found = seeded.seed()
    yield found
    seeded.drop(found)


@pytest.fixture
def customer(catalog: seeded.Catalog) -> EntityType:
    return EntityType(catalog.terms["Customer"], catalog.term_name("Customer"))


@pytest.fixture
def aliases(
    catalog: seeded.Catalog, customer: EntityType, monkeypatch: pytest.MonkeyPatch
) -> MemoryAliasStore:
    """The Customer's spellings in the columns the model proposed for it:
    a spelling of a column linked to no Term is withheld from everyone."""
    from auto_ontology.dal import entity_columns as ec

    for column in ("accounts.name", "accounts.contact_name", "customers.company"):
        ec.propose(catalog.columns[column], customer.term_id)
    crm, billing = catalog.database("crm"), catalog.database("billing")
    store = MemoryAliasStore()
    store.write(
        customer,
        [
            alias_row("IBM", "e-ibm", "IBM", database=crm),
            alias_row(
                "International Business Machines Corp.",
                "e-ibm",
                "IBM",
                database=billing,
                schema="main",
                table="customers",
                column="company",
            ),
            alias_row("Apple Inc", "e-apple", "Apple Inc", database=crm),
            alias_row(
                "Apple",
                "e-apple",
                "Apple Inc",
                database=billing,
                schema="main",
                table="customers",
                column="company",
            ),
            alias_row(
                "Jo Smith",
                "e-jo",
                "Jo Smith",
                database=crm,
                column="contact_name",
                pii=True,
            ),
            alias_row(
                "J. Smith",
                "e-jo",
                "Jo Smith",
                database=billing,
                schema="main",
                table="customers",
                column="company",
            ),
        ],
    )
    monkeypatch.setattr(service, "alias_store", lambda: store)
    return store


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.setenv(identity.KEY_ENV, KEY)
    monkeypatch.delenv("ONTOLOGY_DEV_USER", raising=False)
    roles = {OWNER: "admin", SCIENTIST: "editor", OBSERVER: "reader"}
    monkeypatch.setattr(identity.member_roles, "role", roles.get)
    app = FastAPI(dependencies=[Depends(authz.authorize)])
    app.add_middleware(authz.IdentityMiddleware)
    app.include_router(entities.router, prefix="/api")
    return TestClient(app)


def _post(client: TestClient, path: str, user: str, body: dict | None = None):
    return client.post(path, json=body or {}, headers=_signed(user))


def test_certify_and_reject_are_a_persons_decisions(
    client: TestClient, catalog: seeded.Catalog, jobs: list[str]
) -> None:
    term = catalog.terms["Customer"]
    name, status = catalog.columns["accounts.name"], catalog.columns["accounts.status"]

    certified = _post(
        client, f"/api/terms/{term}/entity-columns/{name}/certify", SCIENTIST
    )
    # A certified column's values are resolved now, not at the next compile.
    assert jobs == ["resolve"]
    rejected = _post(client, f"/api/terms/{term}/entity-columns/{status}/reject", OWNER)
    assert jobs == ["resolve"]

    assert certified.status_code == 200, certified.text
    link = certified.json()["data"]
    assert (link["state"], link["decided_by"], link["pii"]) == (
        "certified",
        SCIENTIST,
        False,
    )
    assert link["decided_at"] is not None
    assert rejected.json()["data"]["state"] == "rejected"

    listed = client.get(
        f"/api/terms/{term}/entity-columns?state=certified", headers=_signed(OBSERVER)
    )
    assert [row["column_name"] for row in listed.json()["data"]] == ["name"]
    everything = client.get(
        f"/api/terms/{term}/entity-columns", headers=_signed(OBSERVER)
    ).json()
    assert {row["column_name"]: row["state"] for row in everything["data"]} == {
        "name": "certified",
        "status": "rejected",
    }


def test_a_column_certified_for_one_term_is_refused_for_another(
    client: TestClient, catalog: seeded.Catalog
) -> None:
    customer, client_term = catalog.terms["Customer"], catalog.terms["Client"]
    name = catalog.columns["accounts.name"]
    _post(client, f"/api/terms/{customer}/entity-columns/{name}/certify", SCIENTIST)

    refused = _post(
        client, f"/api/terms/{client_term}/entity-columns/{name}/certify", SCIENTIST
    )

    assert refused.status_code == 409, refused.text
    listed = client.get(
        f"/api/terms/{client_term}/entity-columns", headers=_signed(OBSERVER)
    )
    assert listed.json()["data"] == []


def test_a_person_may_propose_a_column_once(
    client: TestClient, catalog: seeded.Catalog
) -> None:
    term = catalog.terms["Customer"]
    contact = catalog.columns["accounts.contact_name"]
    path = f"/api/terms/{term}/entity-columns"

    proposed = _post(
        client, path, SCIENTIST, {"column_id": contact, "reason": "who we call"}
    )

    assert proposed.status_code == 200, proposed.text
    link = proposed.json()["data"]
    assert (link["state"], link["proposed_by"], link["proposer"], link["pii"]) == (
        "proposed",
        "person",
        SCIENTIST,
        True,
    )
    _post(client, f"{path}/{contact}/reject", SCIENTIST)
    assert _post(client, path, SCIENTIST, {"column_id": contact}).status_code == 409


def test_a_reader_reads_but_may_not_decide(
    client: TestClient,
    catalog: seeded.Catalog,
    customer: EntityType,
    aliases: MemoryAliasStore,
) -> None:
    term = catalog.terms["Customer"]
    name = catalog.columns["accounts.name"]

    assert (
        client.get(
            f"/api/terms/{term}/entity-columns", headers=_signed(OBSERVER)
        ).status_code
        == 200
    )
    for path, body in [
        (f"/api/terms/{term}/entity-columns/{name}/certify", None),
        (f"/api/terms/{term}/entity-columns/{name}/reject", None),
        (f"/api/terms/{term}/entity-columns", {"column_id": name}),
        (f"/api/terms/{term}/entities/merge", {"into": "e-ibm", "others": ["e-apple"]}),
        (
            f"/api/terms/{term}/entities/e-apple/split",
            {
                "source": f"{catalog.database('crm')}.public.accounts",
                "source_version": 0,
                "column_name": "name",
                "raw_value": "Apple Inc",
            },
        ),
    ]:
        assert _post(client, path, OBSERVER, body).status_code == 403, path
    assert all(row.method != "person" for row in aliases.read(customer))


def test_an_id_nothing_has_answers_404_and_writes_nothing(
    client: TestClient,
    catalog: seeded.Catalog,
    customer: EntityType,
    aliases: MemoryAliasStore,
) -> None:
    term = catalog.terms["Customer"]
    name = catalog.columns["accounts.name"]
    # A table's id is something the edit check knows, but not a Term.
    table = catalog.tables["accounts"]

    for missing in ("no-such-term", table):
        assert (
            client.get(
                f"/api/terms/{missing}/entity-columns", headers=_signed(SCIENTIST)
            ).status_code
            == 404
        )
        assert (
            client.get(
                f"/api/terms/{missing}/entities", headers=_signed(SCIENTIST)
            ).status_code
            == 404
        )
        assert (
            _post(
                client, f"/api/terms/{missing}/entity-columns/{name}/certify", OWNER
            ).status_code
            == 404
        )
    assert (
        _post(
            client, f"/api/terms/{term}/entity-columns/no-such-column/certify", OWNER
        ).status_code
        == 404
    )
    assert (
        _post(
            client,
            f"/api/terms/{term}/entities/merge",
            OWNER,
            {"into": "e-ibm", "others": ["no-such-entity"]},
        ).status_code
        == 404
    )
    assert (
        _post(
            client,
            f"/api/terms/{term}/entities/no-such-entity/split",
            OWNER,
            {
                "source": "x",
                "source_version": 0,
                "column_name": "name",
                "raw_value": "IBM",
            },
        ).status_code
        == 404
    )
    assert (
        client.get(
            f"/api/terms/{term}/entity-columns?state=maybe", headers=_signed(OWNER)
        ).status_code
        == 422
    )
    assert all(row.method != "person" for row in aliases.read(customer))


def test_a_reader_sees_entities_and_counts_never_a_value(
    client: TestClient, catalog: seeded.Catalog, aliases: MemoryAliasStore
) -> None:
    term = catalog.terms["Customer"]

    response = client.get(f"/api/terms/{term}/entities", headers=_signed(OBSERVER))

    assert response.status_code == 200, response.text
    page = response.json()
    assert (page["total"], page["count"]) == (3, 3)
    assert [
        (e["id"], e["name"], e["spellings"], e["spelling_count"], e["withheld"])
        for e in page["data"]
    ] == [
        ("e-apple", None, [], 2, 2),
        ("e-ibm", None, [], 2, 2),
        ("e-jo", None, [], 2, 2),
    ]
    text = json.dumps(page)
    for value in ("Apple", "IBM", "International", "Smith"):
        assert value not in text


def test_personal_spellings_are_withheld_from_a_member_who_may_not_read_them(
    client: TestClient, catalog: seeded.Catalog, aliases: MemoryAliasStore
) -> None:
    term = catalog.terms["Customer"]

    page = client.get(
        f"/api/terms/{term}/entities?limit=2&skip=1", headers=_signed(OWNER)
    ).json()

    assert (page["total"], page["count"]) == (3, 2)
    ibm, jo = page["data"]
    assert ibm["name"] == "IBM"
    assert [
        (s["raw_value"], s["method"], s["decided_by"]) for s in ibm["spellings"]
    ] == [
        ("International Business Machines Corp.", "normalised", "test"),
        ("IBM", "normalised", "test"),
    ]
    # Personal data is withheld from every member: its name may be one of them.
    assert (jo["name"], jo["spelling_count"], jo["withheld"]) == (None, 2, 1)
    assert [s["raw_value"] for s in jo["spellings"]] == ["J. Smith"]
    assert "Jo Smith" not in json.dumps(page)


def test_merge_and_split_are_a_persons_and_survive_a_resolve_run(
    client: TestClient,
    catalog: seeded.Catalog,
    customer: EntityType,
    aliases: MemoryAliasStore,
) -> None:
    term = catalog.terms["Customer"]
    crm = catalog.database("crm")

    merged = _post(
        client,
        f"/api/terms/{term}/entities/merge",
        SCIENTIST,
        {"into": "e-ibm", "others": ["e-apple", "e-ibm"], "name": "IBM Group"},
    )
    assert merged.status_code == 200, merged.text
    entity = merged.json()["data"]
    assert (entity["id"], entity["name"], entity["spelling_count"]) == (
        "e-ibm",
        "IBM Group",
        4,
    )
    assert {(s["method"], s["decided_by"]) for s in entity["spellings"]} == {
        ("person", SCIENTIST)
    }

    split = _post(
        client,
        f"/api/terms/{term}/entities/e-ibm/split",
        OWNER,
        {
            "source": f"{crm}.public.accounts",
            "source_version": 0,
            "column_name": "name",
            "raw_value": "Apple Inc",
        },
    )
    assert split.status_code == 200, split.text
    moved = split.json()["data"]
    assert moved["id"] != "e-ibm"
    assert moved["name"] == "Apple Inc"
    assert [(s["raw_value"], s["decided_by"]) for s in moved["spellings"]] == [
        ("Apple Inc", OWNER)
    ]

    # The resolve job's next run over the same spellings: the rules alone
    # would put IBM and Apple apart and both Apples together.
    previous = aliases.read(customer)
    resolution = resolve_type(
        customer.name,
        [
            Alias(
                ColumnRef(
                    row.database_name,
                    row.schema_name,
                    row.table_name,
                    row.column_name,
                    row.source,
                    row.source_version,
                ),
                row.raw_value,
                personal=row.pii,
            )
            for row in previous
        ],
        previous=previous,
        decided_at=datetime.now(UTC),
        decided_by="resolve#2",
    )
    aliases.write(customer, resolution.changed)

    entity_of = {row.raw_value: row.canonical_id for row in aliases.read(customer)}
    assert entity_of["Apple"] == entity_of["IBM"] == "e-ibm"
    assert entity_of["Apple Inc"] == moved["id"]
    names = {row.raw_value: row.canonical_name for row in aliases.read(customer)}
    assert names["IBM"] == "IBM Group"


def test_a_spelling_a_member_may_not_read_cannot_be_split_by_guessing_it(
    client: TestClient,
    catalog: seeded.Catalog,
    customer: EntityType,
    aliases: MemoryAliasStore,
) -> None:
    term = catalog.terms["Customer"]

    response = _post(
        client,
        f"/api/terms/{term}/entities/e-jo/split",
        OWNER,
        {
            "source": f"{catalog.database('crm')}.public.accounts",
            "source_version": 0,
            "column_name": "contact_name",
            "raw_value": "Jo Smith",
        },
    )

    assert response.status_code == 404
    assert {row.canonical_id for row in aliases.by_canonical(customer, ["e-jo"])} == {
        "e-jo"
    }
    assert all(row.method != "person" for row in aliases.read(customer))


def test_entities_answer_503_when_the_aliases_cannot_be_opened(
    client: TestClient, catalog: seeded.Catalog, monkeypatch: pytest.MonkeyPatch
) -> None:
    def unavailable() -> MemoryAliasStore:
        raise service.AliasesUnavailable("no Hopsworks login")

    monkeypatch.setattr(service, "alias_store", unavailable)

    response = client.get(
        f"/api/terms/{catalog.terms['Customer']}/entities", headers=_signed(OWNER)
    )

    assert response.status_code == 503
    assert "no Hopsworks login" not in response.json()["detail"]


def _tag_pii(column_id: str) -> None:
    from auto_ontology.dal.tags import (
        PII_TAG_NAME,
        TARGET_COLUMN,
        attach_tag,
        get_or_create_tag,
    )

    tag = get_or_create_tag(name=PII_TAG_NAME)
    attach_tag(tag_id=tag["id"], kind=TARGET_COLUMN, item_id=column_id)


def test_a_column_tagged_after_resolution_is_withheld_at_once(
    client: TestClient,
    catalog: seeded.Catalog,
    customer: EntityType,
    aliases: MemoryAliasStore,
) -> None:
    from auto_ontology.dal import entity_columns as ec

    term = catalog.terms["Customer"]
    name = catalog.columns["accounts.name"]
    ec.certify(name, term, by="ada")
    path = f"/api/terms/{term}/entities"
    shown = client.get(path, headers=_signed(OWNER)).json()
    assert "Apple Inc" in json.dumps(shown)

    # The rows still say the column is not personal data: no resolve ran.
    _tag_pii(name)
    page = client.get(path, headers=_signed(OWNER)).json()

    entities = {entity["id"]: entity for entity in page["data"]}
    assert (entities["e-apple"]["name"], entities["e-apple"]["withheld"]) == (None, 1)
    assert [s["raw_value"] for s in entities["e-ibm"]["spellings"]] == [
        "International Business Machines Corp."
    ]
    for value in ("Apple Inc", '"IBM"'):
        assert value not in json.dumps(page)
    split = _post(
        client,
        f"{path}/e-apple/split",
        OWNER,
        {
            "source": f"{catalog.database('crm')}.public.accounts",
            "source_version": 0,
            "column_name": "name",
            "raw_value": "Apple Inc",
        },
    )
    assert split.status_code == 404
    # A person's decision writes the rows back as personal data.
    merged = _post(
        client, f"{path}/merge", SCIENTIST, {"into": "e-ibm", "others": ["e-apple"]}
    )
    assert merged.status_code == 200, merged.text
    assert {
        row.raw_value
        for row in aliases.read(customer)
        if row.pii and row.method == "person"
    } == {"IBM", "Apple Inc"}


def test_a_spelling_whose_column_link_went_is_withheld_from_everyone(
    client: TestClient,
    catalog: seeded.Catalog,
    customer: EntityType,
    aliases: MemoryAliasStore,
) -> None:
    from auto_ontology.dal import entity_columns as ec

    path = f"/api/terms/{catalog.terms['Customer']}/entities"
    assert "Apple Inc" in json.dumps(client.get(path, headers=_signed(OWNER)).json())

    # The rows outlive the link: no resolve ran since it went.
    ec.withdraw_proposals(catalog.tables["accounts"])
    page = client.get(path, headers=_signed(OWNER)).json()

    entities = {entity["id"]: entity for entity in page["data"]}
    assert [s["raw_value"] for s in entities["e-ibm"]["spellings"]] == [
        "International Business Machines Corp."
    ]
    assert (entities["e-apple"]["name"], entities["e-apple"]["withheld"]) == (None, 1)
    assert "Apple Inc" not in json.dumps(page) and '"IBM"' not in json.dumps(page)


def test_a_merge_refuses_409_when_a_spelling_was_decided_after_its_read(
    client: TestClient,
    catalog: seeded.Catalog,
    customer: EntityType,
    aliases: MemoryAliasStore,
) -> None:
    from dataclasses import replace

    read = aliases.by_canonical
    meanwhile: list[str] = []

    def then_split(entity_type: EntityType, ids: object) -> list:
        rows = read(entity_type, ids)
        if not meanwhile:
            meanwhile.append("split")
            (apple,) = [r for r in rows if r.raw_value == "Apple"]
            MemoryAliasStore.write(
                aliases,
                customer,
                [replace(apple, canonical_id="e-new", method="person")],
            )
        return rows

    aliases.by_canonical = then_split  # type: ignore[method-assign]

    response = _post(
        client,
        f"/api/terms/{catalog.terms['Customer']}/entities/merge",
        SCIENTIST,
        {"into": "e-ibm", "others": ["e-apple"]},
    )

    assert response.status_code == 409, response.text
    rows = {row.raw_value: row for row in aliases.read(customer)}
    assert rows["Apple"].canonical_id == "e-new"
    assert rows["IBM"].method == "normalised"


def test_entities_answer_503_when_hopsworks_fails_a_read(
    client: TestClient,
    catalog: seeded.Catalog,
    customer: EntityType,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from auto_ontology.hopsworks.entity_aliases import HopsworksAliasStore
    from auto_ontology.hopsworks.tests.alias_fakes import (
        ClientError,
        Feature,
        FeatureStore,
        Marks,
    )

    fs = FeatureStore()
    store = HopsworksAliasStore(
        fs,
        system="sales",
        prefix="sales",
        dimension=64,
        feature=Feature,
        embedding_index=lambda name, dimension: (name, dimension),
        marks=Marks(),
    )
    monkeypatch.setattr(service, "alias_store", lambda: store)
    term = catalog.terms["Customer"]
    assert (
        client.get(f"/api/terms/{term}/entities", headers=_signed(OWNER)).json()["data"]
        == []
    )

    fs.failure = fs.listing_failure = ClientError(503)

    for response in (
        client.get(f"/api/terms/{term}/entities", headers=_signed(OWNER)),
        _post(
            client,
            f"/api/terms/{term}/entities/merge",
            OWNER,
            {"into": "e-ibm", "others": ["e-apple"]},
        ),
    ):
        assert response.status_code == 503, response.text
        assert "HTTP 503" not in response.json()["detail"]


# ---------------------------------------------------------------------------
# Merge and split hold the writer lease
# ---------------------------------------------------------------------------


@pytest.fixture
def served(
    app_graph: AppGraph, monkeypatch: pytest.MonkeyPatch
) -> Iterator[tuple[TestClient, seeded.Catalog, MemoryAliasStore]]:
    """The routes as the app serves them: from ``app_graph``'s accepted
    generation, which holds the catalog, through the route table's
    bindings."""
    monkeypatch.setenv(identity.KEY_ENV, KEY)
    monkeypatch.delenv("ONTOLOGY_DEV_USER", raising=False)
    roles = {OWNER: "admin", SCIENTIST: "editor", OBSERVER: "reader"}
    monkeypatch.setattr(identity.member_roles, "role", roles.get)
    with app_graph.seed():
        found = seeded.seed()
    kind = EntityType(found.terms["Customer"], found.term_name("Customer"))
    crm = found.database("crm")
    store = MemoryAliasStore()
    store.write(
        kind,
        [
            alias_row("IBM", "e-ibm", "IBM", database=crm),
            alias_row("Apple Inc", "e-apple", "Apple Inc", database=crm),
        ],
    )
    monkeypatch.setattr(service, "alias_store", lambda: store)
    app = FastAPI(
        dependencies=[
            Depends(authz.authorize),
            Depends(graph_binding.bind_graph, scope="function"),
        ]
    )
    app.add_middleware(authz.IdentityMiddleware)
    graph_binding.register_handlers(app)
    graph_binding.install(
        app, app_graph.service, lease_name=app_graph.lease_name, holder="app"
    )
    app.include_router(entities.router, prefix="/api")
    with TestClient(app) as served_client:
        yield served_client, found, store
    seeded.drop(found)


def test_merge_and_split_wait_for_no_resolve_run_and_check_the_edit_first(
    served: tuple[TestClient, seeded.Catalog, MemoryAliasStore],
    app_graph: AppGraph,
) -> None:
    client, found, store = served
    term = found.terms["Customer"]
    merge = (
        f"/api/terms/{term}/entities/merge",
        {"into": "e-ibm", "others": ["e-apple"]},
    )
    split = (
        f"/api/terms/{term}/entities/e-apple/split",
        {
            "source": f"{found.database('crm')}.public.accounts",
            "source_version": 0,
            "column_name": "name",
            "raw_value": "Apple Inc",
        },
    )

    with lease.held(app_graph.lease_name, "resolve#7@job", poll_seconds=0.05):
        for path, body in (merge, split):
            refused = _post(client, path, SCIENTIST, body)
            assert refused.status_code == 423, refused.text
            assert refused.json()["holder"] == "resolve#7@job"
            assert _post(client, path, OBSERVER, body).status_code == 403
        # Reading is never refused.
        listed = client.get(f"/api/terms/{term}/entities", headers=_signed(OWNER))
        assert listed.status_code == 200
    rows = [row for stored in store.rows.values() for row in stored.values()]
    assert all(row.method != "person" for row in rows)

    merged = _post(client, merge[0], SCIENTIST, merge[1])
    assert merged.status_code == 200, merged.text
    rows = [row for stored in store.rows.values() for row in stored.values()]
    assert {row.method for row in rows} == {"person"}


def test_a_merge_whose_lease_was_taken_over_before_its_write_writes_nothing(
    served: tuple[TestClient, seeded.Catalog, MemoryAliasStore],
    app_graph: AppGraph,
) -> None:
    from auto_ontology.dal import schema as s
    from auto_ontology.dal.session import store as rondb
    from auto_ontology.store import _db

    client, found, store = served
    read = store.by_canonical
    taken: list[lease.Lease] = []

    def then_taken_over(entity_type: EntityType, ids: object) -> list:
        rows = read(entity_type, ids)
        if not taken:
            # The app's write stalled past its lease, and a resolve run took it.
            rondb().query_write(
                s.job_lease.update()
                .where(s.job_lease.c.name == app_graph.lease_name)
                .values(expires_at=_db.after(-5))
            )
            taken.append(lease.acquire(app_graph.lease_name, "resolve#8@job"))
        return rows

    store.by_canonical = then_taken_over  # type: ignore[method-assign]
    try:
        refused = _post(
            client,
            f"/api/terms/{found.terms['Customer']}/entities/merge",
            SCIENTIST,
            {"into": "e-ibm", "others": ["e-apple"]},
        )
    finally:
        for held in taken:
            held.release()

    assert refused.status_code == 423, refused.text
    assert refused.json()["holder"] == "resolve#8@job"
    rows = [row for stored in store.rows.values() for row in stored.values()]
    assert all(row.method != "person" for row in rows)
