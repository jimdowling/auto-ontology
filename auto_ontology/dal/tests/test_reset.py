# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Per-database reset.

Destructive code, so the tests are written the paranoid way round: every one of
them asserts what **survives**, not only what goes. A delete that removes too
much passes any "is it gone?" assertion.

Two behaviour changes get their own tests, because both are the kind that would
otherwise be discovered by a user:

* **Deletes never cross a database.** Ownership points downward within one
  database, so a reset cannot reach another's data -- including through a Term
  the two share.
* **A scoped reset misses ``PqlAnalysis``.** Nothing connects one to a
  database, so there is no scope to match it by -- and a scoped reset silently
  wiping every predictive analysis in the deployment would be worse.

The vectors are a store on local disk with an embedder that answers at once
(:mod:`auto_ontology.vectors.tests.support`): a reset reconciles them with
the graph it leaves.

**The unscoped variants delete every database in the store.** They are not
scoped to a test fixture by construction — ``delete_all_data(None)`` means
every database — which the store of a test can afford: it is the test's own
candidate, discarded when the test ends.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest

from auto_ontology.dal import reset as r
from auto_ontology.dal.attributes import fetch_attr_column_contexts
from auto_ontology.dal.custom_analyses import get_custom_analysis_by_id
from auto_ontology.dal.datasources import fetch_node_properties_by_id
from auto_ontology.dal.pql_analyses import get_pql_analysis_by_id
from auto_ontology.dal.sql_attributes import get_sql_attribute_by_id
from auto_ontology.dal.term_families import fetch_table_families, replace_term_families
from auto_ontology.dal.terms import fetch_terms_by_ids
from auto_ontology.dal.tests.builders import Ontology
from auto_ontology.store import context
from auto_ontology.vectors.bound import LocalVectors, reconcile
from auto_ontology.vectors.store import VectorsStore
from auto_ontology.vectors.tests.support import SPACE, FakeEmbedder, LocalStore


def _exists(label: str, node_id: str) -> bool:
    """Whether the *label* node *node_id* is there."""
    if label in ("Database", "Schema", "Table", "Column"):
        return fetch_node_properties_by_id(node_id, label) is not None
    if label == "Term":
        return bool(fetch_terms_by_ids([node_id]))
    if label == "ColumnAttribute":
        return node_id in fetch_attr_column_contexts([node_id], database_name=None)
    if label == "SqlAttribute":
        return get_sql_attribute_by_id(node_id) is not None
    if label == "CustomAnalysis":
        return get_custom_analysis_by_id(node_id) is not None
    if label == "PqlAnalysis":
        return get_pql_analysis_by_id(node_id) is not None
    raise ValueError(label)


class Database:
    """One database with a table, a column, and its own semantic nodes."""

    def __init__(self, ontology: Ontology, label: str) -> None:
        self.ontology = ontology
        self.prefix = ontology.prefix
        self.name = f"{self.prefix}-{label}"
        self.id = ontology.database(self.name)
        self.schema = ontology.schema(self.id)
        self.table = ontology.table(self.schema, "orders", columns=("id",))
        self.column = ontology.column_of(self.table, "id")

    def term(self, label: str) -> str:
        return self.ontology.term(f"{self.prefix}-{label}", represents=[self.table])

    def column_attribute(self, label: str) -> str:
        """An attribute of the table's ``id`` column, of a Term of its own."""
        return self.ontology.attribute(
            f"{self.prefix}-{label}",
            term_id=self.term(f"{label}-term"),
            column_id=self.column,
        )


@pytest.fixture
def world(ontology: Ontology) -> tuple[str, Callable[[str], Database]]:
    return ontology.prefix, lambda label: Database(ontology, label)


# --------------------------------------------------------------------------
# The cascade
# --------------------------------------------------------------------------


def test_deleting_a_database_takes_its_whole_catalog(world) -> None:
    """Schemas, tables and columns go with the database row.

    This is what modelling CONTAINS as a parent FK bought — and it means a child
    table added later cannot be forgotten here.
    """
    _, make = world
    database = make("shop")

    r.delete_data_layer(database.name)

    assert not _exists("Database", database.id)
    assert not _exists("Schema", database.schema)
    assert not _exists("Table", database.table)
    assert not _exists("Column", database.column)


def test_deleting_one_database_leaves_the_other_alone(world) -> None:
    _, make = world
    shop, warehouse = make("shop"), make("warehouse")

    r.delete_data_layer(shop.name)

    assert not _exists("Database", shop.id)
    assert _exists("Database", warehouse.id)
    assert _exists("Column", warehouse.column)


# --------------------------------------------------------------------------
# the deletes are narrower than the traversal was
# --------------------------------------------------------------------------


def test_a_term_shared_with_another_database_survives(world, ontology) -> None:
    """B1, and the reason it is a *fix* rather than a regression.

    `subgraphNodes` walked from the Database to a shared Term and onward into
    the other database's tables — so resetting one database could delete
    another's data. A Term that both databases represent belongs to both, and a
    reset of one must leave it standing.
    """
    prefix, make = world
    shop, warehouse = make("shop"), make("warehouse")
    shared = ontology.term(
        f"{prefix}-Product", represents=[shop.table, warehouse.table]
    )
    own = shop.term("Order")

    r.delete_semantic_layer(shop.name)

    assert _exists("Term", shared), "a shared Term must not be deleted"
    assert not _exists("Term", own)
    assert _exists("Column", warehouse.column)


def test_an_analysis_spanning_two_databases_survives(world, ontology) -> None:
    """Same rule, reached through SQL rather than REPRESENTS."""
    prefix, make = world
    shop, warehouse = make("shop"), make("warehouse")
    analysis = ontology.custom_analysis(
        f"{prefix}-cross-database", tables=[shop.table, warehouse.table]
    )

    r.delete_semantic_layer(shop.name)

    assert _exists("CustomAnalysis", analysis)


def test_a_single_database_analysis_does_not_survive(world, ontology) -> None:
    """The control for the test above: without the second link, it goes.

    Without this, "survives" could just mean the delete never matched anything.
    """
    prefix, make = world
    shop = make("shop")
    analysis = ontology.custom_analysis(f"{prefix}-local", tables=[shop.table])

    r.delete_semantic_layer(shop.name)

    assert not _exists("CustomAnalysis", analysis)


def test_a_sql_attribute_is_scoped_the_same_way(world, ontology) -> None:
    prefix, make = world
    shop, warehouse = make("shop"), make("warehouse")
    local = ontology.sql_attribute(f"{prefix}-local", tables=[shop.table])
    crossing = ontology.sql_attribute(
        f"{prefix}-crossing", tables=[shop.table, warehouse.table]
    )

    r.delete_semantic_layer(shop.name)

    assert not _exists("SqlAttribute", local)
    assert _exists("SqlAttribute", crossing)


def test_a_term_family_goes_with_its_database(world, ontology) -> None:
    """Deleting the Terms would only cascade the links, leaving empty families.

    Our family's member is a Term the other database shares, which the reset
    keeps: the family is read through it, from the other database's table.
    """
    prefix, make = world
    shop, warehouse = make("shop"), make("warehouse")
    shared = ontology.term(f"{prefix}-Room", represents=[shop.table, warehouse.table])
    replace_term_families(shop.name, [(shop.schema, "OLD", {shared: "R"})])
    replace_term_families(
        warehouse.name, [(warehouse.schema, "OLD", {warehouse.term("Stock"): "S"})]
    )
    families = {row["family_id"] for row in fetch_table_families(warehouse.name)}
    assert len(families) == 2

    r.delete_semantic_layer(shop.name)

    left = {row["family_id"] for row in fetch_table_families(warehouse.name)}
    assert len(left) == 1, "our family must go and theirs stay"
    assert left < families


def test_a_column_attribute_goes_with_its_table(world) -> None:
    """Owned outright by one table, so no all-or-nothing question arises."""
    _, make = world
    shop, warehouse = make("shop"), make("warehouse")
    ours = shop.column_attribute("order-id")
    theirs = warehouse.column_attribute("stock-id")

    r.delete_semantic_layer(shop.name)

    assert not _exists("ColumnAttribute", ours)
    assert _exists("ColumnAttribute", theirs)


# --------------------------------------------------------------------------
# the scoped gap, preserved
# --------------------------------------------------------------------------


def test_a_scoped_reset_does_not_touch_pql_analyses(world, ontology) -> None:
    """B2. Preserved deliberately, and asserted so it cannot change by accident.

    A PqlAnalysis is never attached to a database, so no scope selects it. Deleting every predictive analysis in the deployment during a
    *scoped* reset would be a worse surprise than leaving them.
    """
    prefix, make = world
    shop = make("shop")
    analysis = ontology.pql_analysis(f"{prefix}-churn", pql="PREDICT x")

    r.delete_semantic_layer(shop.name)

    assert _exists("PqlAnalysis", analysis)


def test_an_unscoped_reset_does_remove_them(world, ontology) -> None:
    """Matching on label alone reached nodes orphaned from every Database."""
    prefix, make = world
    make("shop")
    analysis = ontology.pql_analysis(f"{prefix}-churn", pql="PREDICT x")

    r.delete_semantic_layer(None)
    assert not _exists("PqlAnalysis", analysis)


# --------------------------------------------------------------------------
# Layer separation and ordering
# --------------------------------------------------------------------------


def test_the_semantic_reset_leaves_the_catalog_standing(world) -> None:
    _, make = world
    shop = make("shop")
    shop.term("Order")

    r.delete_semantic_layer(shop.name)

    assert _exists("Database", shop.id)
    assert _exists("Table", shop.table)
    assert _exists("Column", shop.column)


def test_delete_all_data_removes_the_semantic_rows_too(world) -> None:
    """Order matters: semantic rows are identified *through* the catalog.

    Delete the catalog first and the links are already gone, so the semantic
    pass would find nothing to scope and leave every Term behind. This is the
    test that fails if the two calls are ever swapped.
    """
    _, make = world
    shop = make("shop")
    term = shop.term("Order")
    attribute = shop.column_attribute("order-id")

    result = r.delete_all_data(shop.name)

    assert not _exists("Term", term)
    assert not _exists("ColumnAttribute", attribute)
    assert not _exists("Database", shop.id)
    assert result.database_name == shop.name


def test_a_reset_deletes_the_vectors_of_what_it_removed_and_says_how_many(
    world, tmp_path: Path
) -> None:
    _, make = world
    shop, warehouse = make("shop"), make("warehouse")
    shop.column_attribute("order-id")
    kept = warehouse.term("Stock")
    store = LocalStore(tmp_path / "vectors")
    try:
        vectors = LocalVectors(VectorsStore.on(store), FakeEmbedder(), SPACE)
        with context.with_vectors(vectors):
            reconcile()
            before = set(vectors.store.fingerprints())

            result = r.delete_all_data(shop.name)

        after = set(vectors.store.fingerprints())
    finally:
        store.close()

    gone = before - after
    assert shop.table in gone and shop.column in gone
    assert {warehouse.table, warehouse.column, kept} <= after
    # Its Table and Column, and the attribute with its Term.
    assert (result.data_rows, result.semantic_rows) == (2, 2)
    assert result.data_rows + result.semantic_rows == len(gone)


def test_without_vectors_a_reset_deletes_none(world) -> None:
    _, make = world
    shop = make("shop")

    result = r.delete_all_data(shop.name)

    assert (result.data_rows, result.semantic_rows) == (0, 0)


def test_resetting_a_database_that_does_not_exist_is_harmless(world) -> None:
    _, make = world
    shop = make("shop")

    r.delete_all_data(f"{shop.prefix}-no-such-database")

    assert _exists("Database", shop.id)
