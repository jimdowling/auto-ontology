# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SQL-only: the tag tests that write past the data-access layer, to show
that a RonDB index or constraint holds where the layer's own check was not
asked, and that SQLAlchemy's ``onupdate`` stamps any write it issues.

relate holds the same rules with keys of its own, pinned in
``dal_graph/tests/test_governance_named_cases.py``
(``test_the_key_holds_when_the_check_is_bypassed``,
``test_a_label_is_one_per_object_and_tag_and_keeps_its_first_source``).
Deleted at the move (S9), with the RonDB tables.
"""

from __future__ import annotations

import uuid

import pytest

from auto_ontology._dal_switch import graph_mode

if graph_mode():
    pytest.skip("SQL-only: RonDB indexes and constraints", allow_module_level=True)

from sqlalchemy.exc import IntegrityError  # noqa: E402

from auto_ontology.dal import schema as s  # noqa: E402
from auto_ontology.dal.session import store  # noqa: E402
from auto_ontology.dal.tags import (  # noqa: E402
    create_tag,
    delete_tag,
    list_tags,
)
from auto_ontology.dal.tests.builders import Ontology  # noqa: E402


@pytest.fixture(scope="module", autouse=True)
def require_store():
    from auto_ontology.infra.mysql import store_configured

    if not store_configured():
        pytest.skip("MYSQL_* not set")


@pytest.fixture
def prefix():
    """A name prefix unique to this test, and the tags named with it deleted
    again."""
    value = f"t-{uuid.uuid4().hex[:8]}"
    yield value
    for tag in list_tags(search=value):
        delete_tag(tag["id"])


def test_the_index_rejects_a_duplicate_the_check_never_saw(prefix) -> None:
    """The half that holds under a race: insert straight past ``create_tag``.

    Two concurrent creates can both pass the duplicate check before either
    inserts. This is that window, forced, and what makes it safe is the index,
    not the check.
    """
    create_tag(name=f"{prefix}-pii")

    with pytest.raises(IntegrityError):
        store().query_write(s.tag.insert().values(name=f"{prefix}-PII  "))


def test_an_update_advances_modified_and_leaves_created(prefix) -> None:
    """``onupdate`` is SQLAlchemy-side, so it only fires for DAL-issued writes.

    Pinned against a bare UPDATE rather than through ``update_tag``, because
    the column's contract is that *any* write the DAL issues gets the timestamp
    without naming it, which is what the next field added here will rely on.
    """
    tag = create_tag(name=f"{prefix}-pii")

    store().query_write(
        s.tag.update().where(s.tag.c.id == tag["id"]).values(name=f"{prefix}-gdpr")
    )

    updated = next(row for row in list_tags() if row["id"] == tag["id"])
    assert updated["created"] == tag["created"]
    assert updated["modified"] > tag["modified"]


def test_the_index_rejects_a_rename_the_check_never_saw(prefix) -> None:
    """The half that holds when two renames race, as ``create_tag`` has too.

    Bypassing the check the way a lost race does: the duplicate reaches the
    UPDATE, and ``uq_tag_name_lower`` is what turns it into the same
    ``ValueError`` the check raises.
    """
    create_tag(name=f"{prefix}-pii")
    other = create_tag(name=f"{prefix}-gdpr")

    with pytest.raises(IntegrityError):
        store().query_write(
            s.tag.update().where(s.tag.c.id == other["id"]).values(name=f"{prefix}-PII")
        )


@pytest.fixture
def shop(prefix: str, ontology: Ontology) -> dict[str, str]:
    """A table with a column, a Term of it, and an attribute of each kind
    that is a property of the Term."""
    database = ontology.database(prefix)
    table = ontology.table(
        ontology.schema(database, "shop"), "orders", columns=("total",)
    )
    column = ontology.column_of(table, "total")
    term = ontology.term(f"{prefix}-Order", represents=[table])
    return {
        "table": table,
        "column": column,
        "term": term,
        "second_term": ontology.term(f"{prefix}-Purchase", represents=[table]),
        "column_attribute": ontology.attribute(
            f"{prefix}-order-total", term_id=term, column_id=column
        ),
        "sql_attribute": ontology.sql_attribute(
            f"{prefix}-revenue", term_id=term, columns=[column]
        ),
    }


@pytest.mark.parametrize(
    ("link_table", "attribute"),
    [
        (s.column_attribute__term, "column_attribute"),
        (s.sql_attribute__term, "sql_attribute"),
    ],
)
def test_an_attribute_cannot_be_a_property_of_two_terms(
    shop, link_table, attribute
) -> None:
    """What lets ``_attribute_term`` join instead of deduplicate.

    Both link tables key on ``(attribute_id, term_id)``, which on its own would
    admit a second Term -- and then the join would list one tagged attribute
    once per Term, when one tag on one object is one row. The unique constraint
    on ``attribute_id`` is what refuses it, on both kinds alike.
    """
    with pytest.raises(IntegrityError, match="attribute_id"):
        store().query_write(
            link_table.insert().values(
                attribute_id=shop[attribute], term_id=shop["second_term"]
            )
        )


def test_the_same_object_cannot_carry_a_tag_twice(prefix, shop) -> None:
    """One of the unique constraints, which need NULLs to be distinct."""
    tag = create_tag(name=f"{prefix}-pii")["id"]
    store().query_write(
        s.tag_target.insert().values(tag_id=tag, table_id=shop["table"])
    )

    with pytest.raises(IntegrityError):
        store().query_write(
            s.tag_target.insert().values(tag_id=tag, table_id=shop["table"])
        )
