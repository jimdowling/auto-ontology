# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SQL-only: the Term tests that write RonDB rows no public function writes,
deleted at the move (S9).

Each needs a state only SQL makes: a Term of another source than
``semantic``, which nothing in the fork writes; a concurrent insert forced
between the name check and the upsert of the RonDB module, which the graph's
one writer cannot have (the qualification is pinned by
``dal_graph/tests/test_terms_named_cases.py::test_a_name_another_table_owns_is_qualified_then_by_the_table_id``);
and a value the ``generation_status_value`` CHECK constraint refuses.
"""

from __future__ import annotations

import pytest

from auto_ontology._dal_switch import graph_mode

if graph_mode():
    pytest.skip(
        "SQL-only: RonDB rows no public function writes", allow_module_level=True
    )

from auto_ontology.dal import schema as s  # noqa: E402
from auto_ontology.dal import terms as t  # noqa: E402
from auto_ontology.dal.session import store  # noqa: E402
from auto_ontology.dal.tests.builders import Ontology  # noqa: E402
from auto_ontology.dal.types import new_id  # noqa: E402
from auto_ontology.infra.mysql import store_configured  # noqa: E402
from auto_ontology.semantic.constants import SEMANTIC_SOURCE  # noqa: E402

pytestmark = pytest.mark.skipif(not store_configured(), reason="MYSQL_* not set")


@pytest.fixture
def orders(ontology: Ontology) -> str:
    """The table ``orders`` of a database named by the prefix."""
    schema = ontology.schema(ontology.database(ontology.prefix))
    return ontology.table(schema, "orders", columns=("id",))


@pytest.fixture
def raw_terms(ontology: Ontology):
    """Term ids written with SQL, deleted again with SQL."""
    made: list[str] = []
    yield made
    store().query_write(s.term.delete().where(s.term.c.id.in_(made)))
    store().query_write(
        s.term.delete().where(s.term.c.name.like(f"{ontology.prefix}%"))
    )


def test_a_non_semantic_term_is_not_in_the_list(
    ontology: Ontology, orders: str, raw_terms: list[str]
) -> None:
    ontology.term(f"{ontology.prefix}-Order", represents=[orders])
    imported = new_id()
    raw_terms.append(imported)
    store().query_write(
        s.term.insert().values(
            id=imported, name=f"{ontology.prefix}-Imported", source="model_interchange"
        )
    )
    store().query_write(
        s.table__term.insert().values(table_id=orders, term_id=imported)
    )

    names = {
        row["name"]
        for row in t.fetch_all_terms()
        if row["name"].startswith(ontology.prefix)
    }
    assert names == {f"{ontology.prefix}-Order"}


def test_upsert_table_term_moves_on_when_another_compiler_takes_the_name(
    ontology: Ontology, orders: str, raw_terms: list[str], monkeypatch
) -> None:
    """The name is read free, then taken by a concurrent writer before the insert.

    The insert must not share that writer's Term; it qualifies the name instead.
    """
    proposed = f"{ontology.prefix}-Record"
    real_upsert = t.upsert

    def racing(table, values, **kwargs):
        if table is s.term and values["name"] == proposed:
            store().query_write(
                s.term.insert().values(
                    id=new_id(), name=proposed, source=SEMANTIC_SOURCE
                )
            )
        return real_upsert(table, values, **kwargs)

    monkeypatch.setattr(t, "upsert", racing)
    result = t.upsert_table_term(proposed, "orders", orders)

    assert result is not None
    assert result[1] == f"{proposed} ({ontology.prefix}.public.orders)"


def test_generation_status_accepts_only_known_values(
    ontology: Ontology, orders: str
) -> None:
    term_id, _ = t.upsert_table_term(f"{ontology.prefix}-Orders", "d", orders)

    with pytest.raises(Exception, match="generation_status_value"):
        store().query_write(
            s.term.update()
            .where(s.term.c.id == term_id)
            .values(generation_status="maybe")
        )
