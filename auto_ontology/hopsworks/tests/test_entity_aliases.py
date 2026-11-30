# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The alias feature groups, against a fake of the ``hopsworks`` client."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import pandas as pd
import pytest

from auto_ontology.entities.aliases import (
    AliasRow,
    EntityType,
    alias_feature_group,
    owner_of,
    owner_phrase,
    term_key,
    vector_feature_group,
)
from auto_ontology.entities.errors import AliasesUnavailable
from auto_ontology.hopsworks.entity_aliases import (
    COLUMNS,
    KEY,
    AliasIngestionError,
    HopsworksAliasStore,
    record_of,
)
from auto_ontology.hopsworks.tests.alias_fakes import (
    ClientError,
    Feature,
    FeatureStore,
    Marks,
)

CUSTOMER = EntityType("term-1", "Customer")
NOW = datetime(2026, 11, 29, 12, tzinfo=UTC)
ALIASES = alias_feature_group(CUSTOMER, "sales")
VECTORS = vector_feature_group(CUSTOMER, "sales")


def _row(raw: str, **changes: Any) -> AliasRow:
    values: dict[str, Any] = {
        "source": "accounts",
        "source_version": 1,
        "column_name": "name",
        "raw_value": raw,
        "database_name": "crm",
        "schema_name": "public",
        "table_name": "accounts",
        "entity_type": "Customer",
        "canonical_id": "e-1",
        "canonical_name": "IBM",
        "normalized_value": "ibm",
        "method": "normalised",
        "score": 1.0,
        "pii": False,
        "src": "entity_resolution",
        "decided_at": NOW,
        "decided_by": "resolve#1",
        "embedding": (1.0, 0.0),
    }
    values.update(changes)
    return AliasRow(**values)


@pytest.fixture
def fs() -> FeatureStore:
    return FeatureStore()


@pytest.fixture
def store(fs: FeatureStore) -> HopsworksAliasStore:
    return HopsworksAliasStore(
        fs,
        system="sales",
        prefix="sales",
        dimension=2,
        feature=Feature,
        embedding_index=lambda name, dimension: ("index", name, dimension),
        marks=Marks(),
    )


def test_nothing_is_created_until_a_row_is_written(fs, store) -> None:
    assert store.read(CUSTOMER) == []
    assert store.by_normalised(CUSTOMER, "ibm") == []
    assert store.delete(CUSTOMER, [("accounts", 1, "name", "IBM")]) == 0
    store.mark_pii(CUSTOMER, True)
    assert fs.created == []


def test_the_feature_groups_of_a_type(fs, store) -> None:
    store.write(CUSTOMER, [_row("IBM")])

    aliases, vectors = fs.created
    assert (aliases["name"], aliases["version"]) == (ALIASES, 1)
    assert aliases["primary_key"] == [
        "source",
        "source_version",
        "column_name",
        "raw_value",
    ]
    assert aliases["online_enabled"] is True
    assert "embedding_index" not in aliases, "its rows stay in the online table"
    types = {f.name: (f.type, f.online_type) for f in aliases["features"]}
    assert types["raw_value"] == ("string", "varchar(255)")
    assert types["source_version"] == ("int", None)
    assert types["decided_at"] == ("timestamp", None)
    assert list(types) == list(COLUMNS)
    assert (vectors["name"], vectors["primary_key"]) == (VECTORS, ["normalized_value"])
    assert vectors["embedding_index"] == ("index", f"{VECTORS}_1", 2)
    types = {f.name: (f.type, f.online_type) for f in vectors["features"]}
    assert types == {
        "normalized_value": ("string", "varchar(255)"),
        "embedding": ("array<float>", None),
    }


def test_a_spelling_of_several_words_and_an_id_are_found(fs, store) -> None:
    store.write(
        CUSTOMER,
        [
            _row(
                "Fabrikam Retail (Fresno 20)",
                canonical_id="0b5e2a1c-9f1d-4a43-8c1e-2f6f6c1d7a10",
                normalized_value="fabrikam retail fresno 20",
            ),
            _row("O'Brien: Ltd \\ Co", normalized_value="obrien ltd co"),
        ],
    )

    found = store.by_normalised(CUSTOMER, "fabrikam retail fresno 20")
    assert [row.raw_value for row in found] == ["Fabrikam Retail (Fresno 20)"]
    by_id = store.by_canonical(CUSTOMER, ["0b5e2a1c-9f1d-4a43-8c1e-2f6f6c1d7a10"])
    assert [row.raw_value for row in by_id] == ["Fabrikam Retail (Fresno 20)"]
    assert (
        "WHERE `canonical_id` IN ('0b5e2a1c-9f1d-4a43-8c1e-2f6f6c1d7a10')"
        in (fs.queries[-1])
    )
    (quoted,) = store.by_normalised(CUSTOMER, "obrien ltd co")
    assert quoted.raw_value == "O'Brien: Ltd \\ Co"


def test_a_form_with_personal_data_loses_its_vector(fs, store) -> None:
    store.write(CUSTOMER, [_row("IBM")])
    vectors = fs.groups[(VECTORS, 1)]
    assert vectors.frame["normalized_value"].tolist() == ["ibm"]

    store.write(CUSTOMER, [_row("Ibm", pii=True, embedding=None)])

    assert vectors.frame["normalized_value"].tolist() == []
    assert store.nearest(CUSTOMER, [1.0, 0.0], k=5) == []


def test_rows_round_trip(fs, store) -> None:
    rows = [
        _row("IBM"),
        _row("I.B.M.", method="person", src="person", decided_by="ada"),
        _row(
            "Jo Smith",
            schema_name=None,
            pii=True,
            embedding=None,
            normalized_value="jo smith",
        ),
    ]

    assert store.write(CUSTOMER, rows) == 3

    group = fs.groups[(ALIASES, 1)]
    assert group.write_options["wait_for_online_ingestion"] is True
    vectors = fs.groups[(VECTORS, 1)]
    assert vectors.frame["normalized_value"].tolist() == ["ibm"]
    assert str(vectors.frame["embedding"][0].dtype) == "float32"
    read = {row.raw_value: row for row in store.read(CUSTOMER)}
    assert fs.queries == [
        f"SELECT {', '.join(f'`{c}`' for c in COLUMNS)} FROM `{ALIASES}_1`"
    ]
    assert read["I.B.M."].method == "person" and read["I.B.M."].decided_by == "ada"
    assert read["Jo Smith"].schema_name is None and read["Jo Smith"].pii
    assert read["IBM"].embedding is None, "the SQL read leaves the vectors out"
    found = {row.raw_value: row for row in store.by_canonical(CUSTOMER, ["e-1"])}
    assert found["IBM"].decided_at == NOW
    assert {row.raw_value for row in store.by_normalised(CUSTOMER, "ibm")} == {
        "IBM",
        "I.B.M.",
    }


def test_delete_by_key(fs, store) -> None:
    store.write(CUSTOMER, [_row("IBM"), _row("I.B.M.")])

    assert store.delete(CUSTOMER, [("accounts", 1, "name", "IBM")]) == 1

    group = fs.groups[(ALIASES, 1)]
    assert list(group.removed[0].columns) == list(KEY)
    assert [row.raw_value for row in store.read(CUSTOMER)] == ["I.B.M."]


def test_a_failed_ingestion_raises(fs, store) -> None:
    store.write(CUSTOMER, [_row("IBM")])
    fs.groups[(ALIASES, 1)].statuses = ["FAILED"]

    with pytest.raises(AliasIngestionError):
        store.write(CUSTOMER, [_row("I.B.M.")])


def test_nearest_by_cosine(store) -> None:
    store.write(
        CUSTOMER,
        [
            _row("IBM"),
            _row("I.B.M."),
            _row("Apple", embedding=(0.0, 1.0), normalized_value="apple"),
            _row("Jo", embedding=None, normalized_value="jo"),
        ],
    )

    hits = store.nearest(CUSTOMER, [1.0, 0.1], k=5)

    assert sorted(row.raw_value for row, _ in hits[:2]) == ["I.B.M.", "IBM"]
    assert hits[2][0].raw_value == "Apple"
    assert hits[0][1] == pytest.approx(0.995, abs=0.001)
    assert hits[0][0].embedding == (1.0, 0.0)


def test_the_pii_keyword_is_kept_in_step_and_only_ours_removed(fs, store) -> None:
    store.write(CUSTOMER, [_row("IBM")])
    group = fs.groups[(ALIASES, 1)]

    store.mark_pii(CUSTOMER, True)
    assert group.keywords == ["sales", "pii"]
    store.mark_pii(CUSTOMER, False)
    assert group.keywords == ["sales"]
    group.keywords = ["pii"]
    store.mark_pii(CUSTOMER, False)
    assert group.keywords == ["pii"], "a keyword a person set stays"


def test_spellings_of_several_forms_are_found_in_one_read(fs, store) -> None:
    assert store.by_normalised_in(CUSTOMER, ["ibm"]) == []
    store.write(
        CUSTOMER,
        [
            _row("IBM"),
            _row("Apple", canonical_id="e-2", normalized_value="apple"),
            _row("Pear", canonical_id="e-3", normalized_value="pear"),
        ],
    )

    found = store.by_normalised_in(CUSTOMER, ["ibm", "apple", "litware"])

    assert sorted(row.raw_value for row in found) == ["Apple", "IBM"]
    assert store.by_normalised_in(CUSTOMER, []) == []


def test_a_page_of_entities_is_ordered_by_name_without_case(fs, store) -> None:
    assert store.entity_page(CUSTOMER, skip=0, limit=10) == ([], 0)
    store.write(
        CUSTOMER,
        [
            _row("IBM"),
            _row("I.B.M."),
            _row("apple", canonical_id="e-2", canonical_name="apple"),
            _row("Zeta", canonical_id="e-3", canonical_name="Zeta"),
            _row("Beta", canonical_id="e-4", canonical_name="Beta"),
        ],
    )

    assert store.entity_page(CUSTOMER, skip=0, limit=2) == (["e-2", "e-4"], 4)
    assert store.entity_page(CUSTOMER, skip=2, limit=2) == (["e-1", "e-3"], 4)
    assert "LIMIT 2 OFFSET 2" in fs.queries[-2]


def _store(
    fs: FeatureStore, prefix: str, marks: Marks | None = None
) -> HopsworksAliasStore:
    """Another process's store of system ``prefix``; ``marks`` as the
    project's record of the keywords it set, which every process shares."""
    return HopsworksAliasStore(
        fs,
        system=prefix.replace("_", "-"),
        prefix=prefix,
        dimension=2,
        feature=Feature,
        embedding_index=lambda name, dimension: ("index", name, dimension),
        marks=marks or Marks(),
    )


def test_terms_whose_names_normalise_alike_keep_their_rows_apart(fs, store) -> None:
    spaced = EntityType("term-a", "Cost Center")
    hyphenated = EntityType("term-b", "Cost-Center")

    store.write(spaced, [_row("Finance", normalized_value="finance")])
    store.write(hyphenated, [_row("Legal", normalized_value="legal")])

    assert len({created["name"] for created in fs.created}) == 4
    assert [row.raw_value for row in store.read(spaced)] == ["Finance"]
    assert [row.raw_value for row in store.read(hyphenated)] == ["Legal"]


def test_systems_whose_stem_and_term_join_alike_keep_their_rows_apart(fs) -> None:
    sales, sales_eu = _store(fs, "sales"), _store(fs, "sales_eu")
    eu_customer = EntityType("term-a", "eu customer")
    customer = EntityType("term-b", "customer")

    sales.write(eu_customer, [_row("IBM")])
    sales_eu.write(customer, [_row("Apple", normalized_value="apple")])

    assert [row.raw_value for row in sales.read(eu_customer)] == ["IBM"]
    assert [row.raw_value for row in sales_eu.read(customer)] == ["Apple"]
    # Teardown tells a system's groups from another's by the description.
    owners = {
        created["name"]: owner_of(created["description"]) for created in fs.created
    }
    assert owners == {
        alias_feature_group(eu_customer, "sales"): ("sales", "term-a"),
        vector_feature_group(eu_customer, "sales"): ("sales", "term-a"),
        alias_feature_group(customer, "sales_eu"): ("sales-eu", "term-b"),
        vector_feature_group(customer, "sales_eu"): ("sales-eu", "term-b"),
    }


def test_a_renamed_term_keeps_its_groups(fs, store) -> None:
    store.write(CUSTOMER, [_row("IBM")])

    renamed = EntityType(CUSTOMER.term_id, "Client")
    fresh = _store(fs, "sales")
    found = fresh.by_normalised(renamed, "ibm")
    fresh.write(renamed, [_row("I.B.M.")])

    assert [row.raw_value for row in found] == ["IBM"]
    assert {created["name"] for created in fs.created} == {ALIASES, VECTORS}
    assert sorted(row.raw_value for row in fresh.read(renamed)) == ["I.B.M.", "IBM"]
    assert [hit.raw_value for hit, _ in fresh.nearest(renamed, [1.0, 0.0], k=1)]


def test_the_descriptions_name_the_system_and_the_term_whatever_its_length(
    fs, store
) -> None:
    long = EntityType("term-9", "Customer of the northern region " * 12)
    store.write(long, [_row("IBM")])

    for created in fs.created:
        description = created["description"]
        assert len(description) <= 256
        assert "ontology system sales; term term-9: " in description
        assert owner_of(description) == ("sales", "term-9")


def test_a_failing_feature_store_is_not_an_absent_group(fs, store) -> None:
    store.write(CUSTOMER, [_row("IBM")])
    other = _store(fs, "sales")

    fs.failure = fs.listing_failure = ClientError(503)
    with pytest.raises(AliasesUnavailable):
        other.read(CUSTOMER)
    with pytest.raises(AliasesUnavailable):
        other.by_normalised(CUSTOMER, "ibm")
    with pytest.raises(AliasesUnavailable):
        other.nearest(CUSTOMER, [1.0, 0.0], k=1)

    # The backend's answer that the group does not exist reads as no rows.
    fs.failure, fs.listing_failure = ClientError(404, 270009), None
    assert other.read(EntityType("term-2", "Supplier")) == []


def test_a_failing_query_is_not_an_empty_result(fs, store) -> None:
    store.write(CUSTOMER, [_row("IBM")])

    def down(*args: Any, **kwargs: Any) -> None:
        raise ClientError(500)

    fs.sql = down
    with pytest.raises(AliasesUnavailable):
        store.read(CUSTOMER)
    with pytest.raises(AliasesUnavailable):
        store.entity_page(CUSTOMER, skip=0, limit=5)


def test_vectors_are_dropped_by_form(fs, store) -> None:
    assert store.drop_vectors(CUSTOMER, ["ibm"]) == 0
    store.write(
        CUSTOMER,
        [_row("IBM"), _row("Apple", embedding=(0.0, 1.0), normalized_value="apple")],
    )

    assert store.drop_vectors(CUSTOMER, ["ibm"]) == 1

    assert fs.groups[(VECTORS, 1)].frame["normalized_value"].tolist() == ["apple"]
    assert [row.raw_value for row in store.read(CUSTOMER)] == ["IBM", "Apple"]


def test_a_systems_stores_come_from_one_listing_never_another_systems(
    fs, store
) -> None:
    eu_customer = EntityType("term-2", "eu customer")
    store.write(CUSTOMER, [_row("IBM")])
    # sales_eu's groups begin with "sales_" too.
    _store(fs, "sales_eu").write(eu_customer, [_row("Contoso")])
    _store(fs, "crm").write(EntityType("term-3", "Supplier"), [_row("Fabrikam")])

    listings = fs.listings
    assert store.stored() == {term_key(CUSTOMER.term_id): ALIASES}
    assert fs.listings == listings + 1


def test_clearing_a_store_removes_its_rows_and_their_vectors(fs, store) -> None:
    store.write(
        CUSTOMER,
        [
            _row("IBM", method="person", src="person"),
            _row("Jo Smith", pii=True, embedding=None, normalized_value="jo smith"),
            _row("Apple", embedding=(0.0, 1.0), normalized_value="apple"),
        ],
    )
    marks = Marks()
    _store(fs, "sales", marks).mark_pii(CUSTOMER, True)
    other = _store(fs, "sales", marks)

    assert other.clear(term_key(CUSTOMER.term_id)) == 3

    assert other.read(CUSTOMER) == []
    assert fs.groups[(VECTORS, 1)].frame.empty
    assert fs.groups[(ALIASES, 1)].keywords == ["sales"]
    assert other.clear(term_key(CUSTOMER.term_id)) == 0
    assert other.clear(term_key("no-such-term")) == 0


def test_rows_and_their_vectors_go_to_the_online_store_only(fs, store) -> None:
    # The fake refuses an insert that would reach the offline store too.
    store.write(CUSTOMER, [_row("IBM")])

    for name in (ALIASES, VECTORS):
        group = fs.groups[(name, 1)]
        assert len(group.frame) == 1
        assert group.write_options["start_offline_materialization"] is False


def _planted(fs: FeatureStore, name: str, description: str, raw: str) -> None:
    """A group of ``name`` that this store did not make, holding one row."""
    group = fs.get_or_create_feature_group(
        name=name,
        version=1,
        features=[Feature(c, "string") for c in COLUMNS],
        primary_key=list(KEY),
        description=description,
    )
    group.insert(
        pd.DataFrame([{**record_of(_row(raw)), "source_version": 1}]).astype(
            {"source_version": "int32"}
        ),
        storage="online",
        write_options={},
    )


def test_a_listed_group_is_taken_only_when_its_description_names_the_term(
    fs, store
) -> None:
    key = term_key(CUSTOMER.term_id)
    # Named as CUSTOMER's under an earlier name, as another Term's whose id
    # hashes to the same key would be, and as another system's.
    _planted(
        fs,
        f"sales_client_{key}_entity_alias",
        f"Entity aliases of {owner_phrase('sales', 'term-77')}: the spellings",
        "Contoso",
    )
    _planted(
        fs,
        f"sales_supplier_{key}_entity_alias",
        f"Entity aliases of {owner_phrase('sales-eu', CUSTOMER.term_id)}: x",
        "Fabrikam",
    )

    assert store.read(CUSTOMER) == []
    store.write(CUSTOMER, [_row("IBM")])
    assert [row.raw_value for row in store.read(CUSTOMER)] == ["IBM"]
    assert store.stored() == {key: ALIASES}


def test_a_group_made_before_descriptions_named_an_owner_still_serves(fs) -> None:
    _planted(
        fs,
        ALIASES,
        "Entity aliases of ontology system sales: the spellings in its sources "
        "of the entities of Term Customer (term-1), and the entity each names",
        "IBM",
    )
    store = _store(fs, "sales")

    assert [row.raw_value for row in store.read(CUSTOMER)] == ["IBM"]
    assert store.stored() == {term_key(CUSTOMER.term_id): ALIASES}
    assert _store(fs, "sales_eu").stored() == {}


def test_a_group_of_the_name_that_another_term_owns_is_refused(fs) -> None:
    _planted(
        fs,
        ALIASES,
        f"Entity aliases of {owner_phrase('sales', 'term-77')}: the spellings",
        "Contoso",
    )

    with pytest.raises(AliasesUnavailable):
        _store(fs, "sales").read(CUSTOMER)


def test_vector_keys_are_the_vector_groups_own(fs, store) -> None:
    assert store.vector_keys(CUSTOMER) == set()
    store.write(
        CUSTOMER,
        [_row("IBM"), _row("Apple", embedding=(0.0, 1.0), normalized_value="apple")],
    )
    store.delete(CUSTOMER, [("accounts", 1, "name", "Apple")])

    assert store.vector_keys(CUSTOMER) == {"ibm", "apple"}

    fs.groups[(VECTORS, 1)].read_failure = ClientError(503)
    with pytest.raises(AliasesUnavailable):
        store.vector_keys(CUSTOMER)


def test_clearing_removes_every_vector_whatever_rows_are_left(fs, store) -> None:
    store.write(
        CUSTOMER,
        [_row("IBM"), _row("Apple", embedding=(0.0, 1.0), normalized_value="apple")],
    )
    # An earlier clear removed the rows and stopped before the vectors.
    store.delete(
        CUSTOMER, [("accounts", 1, "name", "IBM"), ("accounts", 1, "name", "Apple")]
    )

    assert store.clear(term_key(CUSTOMER.term_id)) == 0

    assert fs.groups[(VECTORS, 1)].frame.empty


def test_a_system_whose_stem_is_too_long_for_a_name_still_has_its_groups(fs) -> None:
    slug = "sales-ontology-of-the-northern-region-west"
    stem = slug.replace("-", "_")
    store = HopsworksAliasStore(
        fs,
        system=slug,
        prefix=stem,
        dimension=2,
        feature=Feature,
        embedding_index=lambda name, dimension: ("index", name, dimension),
        marks=Marks(),
    )

    store.write(CUSTOMER, [_row("IBM")])

    assert [row.raw_value for row in store.read(CUSTOMER)] == ["IBM"]
    for created in fs.created:
        assert len(created["name"]) <= 63
        assert owner_of(created["description"]) == (slug, CUSTOMER.term_id)
    assert store.stored() == {
        term_key(CUSTOMER.term_id): alias_feature_group(CUSTOMER, stem)
    }
