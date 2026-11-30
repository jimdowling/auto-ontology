# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The ontology tests build and read their data through the public surface
(plan D18, part 4), so that they run on RonDB and on relate alike.

No test of an ontology module calls ``store()``, an ``insert`` or an
``insert_returning``/``upsert`` of ``dal.ops``, or names an ontology table of
``dal.schema``. Three kinds of file are outside the rule:

- the SQL-only files, ``test_*_sql_only.py``: tests of a function whose
  arguments or result are SQL and which the switch deletes (switch design,
  section 1), deleted with it;
- the tests of the operational modules, which stay on RonDB;
- the goldens and the surface test, which other steps own.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

_PACKAGE = Path(__file__).resolve().parents[2]
_DAL_TESTS = _PACKAGE / "dal" / "tests"

#: Tests of the modules that stay on RonDB, and of the oracles.
_OUTSIDE = {
    _DAL_TESTS / name
    for name in (
        "test_session.py",
        "test_close_store.py",
        "test_schema_version.py",
        "test_migration_revision.py",
        "test_settings.py",
        "test_golden.py",
        "test_golden_writes.py",
        "test_dal_surface.py",
        "test_fixtures_use_the_public_surface.py",
    )
}

#: Tables of ``dal.schema`` that are not the ontology's: operational ones and
#: the conversation transcripts (plan D30), which stay on RonDB.
_NOT_ONTOLOGY = frozenset(
    {
        "semantic_compilation_history",
        "vector_row",
        "conversations",
        "messages",
        "prompts",
        "configurations",
        "conversation_analytics",
        "job_lease",
        "ontology_checkpoint",
        "schema_version",
        "conversation",
        "conversation_node",
        "conversation_edge",
    }
)

#: Writers of ``dal.ops`` that take tables.
_SQL_WRITERS = frozenset({"insert_returning", "upsert", "update_returning"})


def _ontology_tables() -> frozenset[str]:
    from sqlalchemy import Table

    from auto_ontology.dal import schema as s

    return frozenset(
        name
        for name, value in vars(s).items()
        if isinstance(value, Table) and name not in _NOT_ONTOLOGY
    )


def _files() -> list[Path]:
    files = [
        *sorted(_DAL_TESTS.glob("*.py")),
        *sorted((_PACKAGE / "catalog" / "store" / "tests").glob("*.py")),
        _PACKAGE / "catalog" / "tests" / "catalog_inspector.py",
    ]
    return [
        path
        for path in files
        if path not in _OUTSIDE and not path.name.endswith("_sql_only.py")
    ]


def _schema_names(tree: ast.Module) -> tuple[set[str], set[str]]:
    """The names ``dal.schema`` is bound to in *tree*, and the table names
    imported from it directly."""
    modules: set[str] = set()
    tables: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == "auto_ontology.dal":
            modules |= {
                alias.asname or alias.name
                for alias in node.names
                if alias.name == "schema"
            }
        elif (
            isinstance(node, ast.ImportFrom)
            and node.module == "auto_ontology.dal.schema"
        ):
            tables |= {alias.asname or alias.name for alias in node.names}
        elif isinstance(node, ast.Import):
            modules |= {
                alias.asname
                for alias in node.names
                if alias.name == "auto_ontology.dal.schema" and alias.asname
            }
    return modules, tables


def _violations(path: Path, ontology_tables: frozenset[str]) -> list[str]:
    tree = ast.parse(path.read_text(), filename=str(path))
    schema_modules, imported = _schema_names(tree)
    found = [
        (0, f"imports the table {name} from dal.schema")
        for name in imported & ontology_tables
    ]
    for node in ast.walk(tree):
        line = getattr(node, "lineno", 0)
        if (
            isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Name)
            and node.value.id in schema_modules
            and node.attr in ontology_tables
        ):
            found.append((line, f"names the ontology table {node.attr}"))
        if not isinstance(node, ast.Call):
            continue
        callee = node.func
        name = (
            callee.attr
            if isinstance(callee, ast.Attribute)
            else callee.id
            if isinstance(callee, ast.Name)
            else None
        )
        if name == "store" and not node.args:
            found.append((line, "calls store()"))
        elif name == "insert" or name in _SQL_WRITERS:
            found.append((line, f"calls {name}()"))
    return [f"{path.name}:{line} {what}" for line, what in sorted(found)]


@pytest.mark.parametrize("path", _files(), ids=lambda path: path.name)
def test_no_ontology_test_reaches_rondb_directly(path: Path) -> None:
    assert _violations(path, _ontology_tables()) == []


def test_the_rule_sees_what_it_forbids(tmp_path: Path) -> None:
    sample = tmp_path / "test_sample.py"
    sample.write_text(
        "from auto_ontology.dal import schema as s\n"
        "from auto_ontology.dal.ops import insert_returning\n"
        "from auto_ontology.dal.schema import tag\n"
        "from auto_ontology.dal.session import store\n"
        "store().query_write(s.term.insert().values(name='x'))\n"
        "insert_returning(s.zone, {}, [])\n"
        "s.schema_version\n"
    )

    assert _violations(sample, _ontology_tables()) == [
        "test_sample.py:0 imports the table tag from dal.schema",
        "test_sample.py:5 calls insert()",
        "test_sample.py:5 calls store()",
        "test_sample.py:5 names the ontology table term",
        "test_sample.py:6 calls insert_returning()",
        "test_sample.py:6 names the ontology table zone",
    ]
