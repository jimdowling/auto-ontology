# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SQL-only: the RonDB side of suggested custom analyses, the migration step
that added their columns and the checks that hold their vocabulary. The step
is retired and the table removed at the move (switch design S9), and this file
is deleted with them; the graph's constraints are pinned in
``dal_graph/tests/test_analyses_named_cases.py``."""

from __future__ import annotations

import uuid
from collections.abc import Iterator

import pytest

from auto_ontology._dal_switch import graph_mode

if graph_mode():
    pytest.skip(
        "SQL-only: the custom_analysis table, deleted at the move",
        allow_module_level=True,
    )

from sqlalchemy import delete, text  # noqa: E402
from sqlalchemy.exc import DBAPIError  # noqa: E402

from auto_ontology.dal import migrations  # noqa: E402
from auto_ontology.dal import schema as s  # noqa: E402
from auto_ontology.dal.session import store  # noqa: E402

STEP = "alter:custom_analysis:suggestions"


@pytest.fixture(scope="module", autouse=True)
def require_schema() -> None:
    from auto_ontology.infra.mysql import store_configured

    if not store_configured():
        pytest.skip("MYSQL_* not set")


@pytest.fixture
def database() -> Iterator[str]:
    """A database name of this test's own; its analyses are removed after it."""
    name = f"db_{uuid.uuid4().hex[:8]}"
    yield name
    store().query_write(
        delete(s.custom_analysis).where(s.custom_analysis.c.name.like(f"%{name}%"))
    )


def test_the_step_adds_its_columns_after_the_create() -> None:
    by_id = {step.id: step for step in migrations.steps()}
    create = by_id["create:custom_analysis"].sql
    alter = by_id[STEP].sql
    for added in ("origin", "state", "structured_query"):
        assert f"`{added}`" not in create and f" {added} " not in create
        assert f"ADD COLUMN `{added}`" in alter
    assert "ck_custom_analysis_origin_value" in alter
    assert "ck_custom_analysis_state_value" in alter


def test_the_step_is_applied_and_the_table_has_its_columns() -> None:
    assert STEP in migrations.applied_steps()
    columns = {
        row["COLUMN_NAME"]: row
        for row in store().query_read(
            text(
                "SELECT COLUMN_NAME, IS_NULLABLE, COLUMN_DEFAULT "
                "FROM information_schema.COLUMNS "
                "WHERE TABLE_SCHEMA = DATABASE() AND TABLE_NAME = :table"
            ).bindparams(table=s.custom_analysis.name)
        )
    }
    assert columns["origin"]["IS_NULLABLE"] == "NO"
    assert columns["state"]["IS_NULLABLE"] == "NO"
    assert columns["structured_query"]["IS_NULLABLE"] == "YES"


@pytest.mark.parametrize(
    "values", [{"origin": "robot"}, {"state": "maybe"}], ids=["origin", "state"]
)
def test_the_checks_refuse_a_value_outside_the_vocabulary(
    database: str, values: dict[str, str]
) -> None:
    with pytest.raises(DBAPIError):
        store().query_write(
            s.custom_analysis.insert().values(
                id=str(uuid.uuid4()), name=f"bad {database}", **values
            )
        )
