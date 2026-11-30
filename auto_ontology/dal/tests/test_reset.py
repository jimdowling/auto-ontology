# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Per-database reset.

Destructive code, so the tests are written the paranoid way round: every one of
them asserts what **survives**, not only what goes. A delete that removes too
much passes any "is it gone?" assertion.

Two behaviour changes get their own tests, because both are the kind that would
otherwise be discovered by a user:

* **Deletes never cross a database.** Foreign keys point downward within one
  database, so a reset cannot reach another's data -- including through a Term
  the two share.
* **A scoped reset misses ``PqlAnalysis``.** Nothing connects one to a
  database, so there is no scope to match it by -- and a scoped reset silently
  wiping every predictive analysis in the deployment would be worse.

The batching the RonDB reset needs is in ``test_reset_sql_only.py``.

The vector side is stubbed. These tests are about which rows the store keeps,
and a real embedding round trip would only add a way for them to fail for an
unrelated reason.

**The unscoped variants run inside a rolled-back transaction.** They are not
scoped to a test fixture by construction — ``delete_all_data(None)`` means every
database in the store — so run directly they delete the shared Pagila/Chinook
catalog every other test suite depends on. That is not hypothetical: the first
version of this file did exactly that. :func:`_rolled_back` contains them.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager

import pytest

from auto_ontology._dal_switch import graph_mode
from auto_ontology.dal import reset as r
from auto_ontology.dal.attributes import fetch_attr_column_contexts
from auto_ontology.dal.custom_analyses import get_custom_analysis_by_id
from auto_ontology.dal.datasources import fetch_node_properties_by_id
from auto_ontology.dal.pql_analyses import get_pql_analysis_by_id
from auto_ontology.dal.sql_attributes import get_sql_attribute_by_id
from auto_ontology.dal.term_families import fetch_table_families, replace_term_families
from auto_ontology.dal.terms import fetch_terms_by_ids
from auto_ontology.dal.tests.builders import Ontology


class _Rollback(Exception):
    """Sentinel: unwinds :func:`write_transaction` without reporting a failure."""


@contextmanager
def _rolled_back() -> Iterator[None]:
    """Run a destructive block and undo it, on the SQL leg.

    ``write_transaction`` commits on a clean exit and rolls back on any
    exception, so raising at the end of the block is what makes this work. The
    assertions inside still see the deletion: they are in the same transaction.
    On the graph leg the store is the test's own candidate, discarded when it
    ends, and a reset refuses to run inside a transaction block.
    """
    if graph_mode():
        yield
        return
    from auto_ontology.dal.session import write_transaction

    try:
        with write_transaction():
            yield
            raise _Rollback
    except _Rollback:
        pass


class _StubVdb:
    def __init__(self) -> None:
        self.deleted_all = 0
        self.deleted_databases: list[str] = []

    def delete_all(self) -> int:
        self.deleted_all += 1
        return 7

    def delete_by_database(self, database_name: str) -> list[str]:
        self.deleted_databases.append(database_name)
        return ["a", "b", "c"]


#: The data-tier collections besides the catalog's: a reset that leaves one
#: out keeps answering searches for rows the cascade removed.
CONVERSATION_VDBS = (
    "get_conversation_vdb",
    "get_conversation_semantic_vdb",
    "get_one_hop_path_vdb",
)


@pytest.fixture(autouse=True)
def stub_vdbs(monkeypatch):
    data, semantic = _StubVdb(), _StubVdb()
    monkeypatch.setattr(r, "get_data_vdb", lambda: data)
    monkeypatch.setattr(r, "get_semantic_vdb", lambda: semantic)
    stubs = {"data": data, "semantic": semantic}
    for factory in CONVERSATION_VDBS:
        stub = stubs[factory] = _StubVdb()
        monkeypatch.setattr(r, factory, lambda stub=stub: stub)
    return stubs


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

    with _rolled_back():
        r.delete_semantic_layer(None)
        assert not _exists("PqlAnalysis", analysis)

    # And on the SQL leg the rollback really did put it back: otherwise this
    # file would be quietly wiping the shared fixture again.
    assert _exists("PqlAnalysis", analysis) is not graph_mode()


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


def test_the_result_reports_pgvector_rows_from_both_layers(world, stub_vdbs) -> None:
    _, make = world
    shop = make("shop")

    result = r.delete_all_data(shop.name)

    # Three from each data-tier collection: the catalog's and the three
    # conversation ones.
    assert result.data_rows == 3 * 4
    assert result.semantic_rows == 3
    assert stub_vdbs["data"].deleted_databases == [shop.name]
    assert stub_vdbs["semantic"].deleted_databases == [shop.name]
    for factory in CONVERSATION_VDBS:
        assert stub_vdbs[factory].deleted_databases == [shop.name], factory


def test_an_unscoped_reset_clears_both_collections(world, stub_vdbs) -> None:
    """`delete_all` rather than a per-database filter — a different call.

    Getting this wrong would leave every embedding in place after a full wipe,
    and nothing in the store would show it.
    """
    _, make = world
    make("shop")

    with _rolled_back():
        result = r.delete_all_data(None)
        assert result.data_rows == 7 * 4

    assert stub_vdbs["data"].deleted_all == 1
    assert stub_vdbs["semantic"].deleted_all == 1
    assert stub_vdbs["data"].deleted_databases == []
    for factory in CONVERSATION_VDBS:
        assert stub_vdbs[factory].deleted_all == 1, factory


def test_resetting_a_database_that_does_not_exist_is_harmless(world) -> None:
    _, make = world
    shop = make("shop")

    r.delete_all_data(f"{shop.prefix}-no-such-database")

    assert _exists("Database", shop.id)
