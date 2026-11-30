# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Test fixtures built through the public surface of the data-access layer
(plan D18, part 4).

Every builder writes through a public function of ``auto_ontology.dal`` or
``auto_ontology.catalog.store``, so the same fixture lands on RonDB and, with
``AUTO_ONTOLOGY_DAL=graph``, on relate (:mod:`auto_ontology._dal_switch`).
The ids it returns are what the store made.

A state no single public function makes is reached the way the product
reaches it, with the function that makes it named at the builder:

  a Term that represents no table
                  the Term is made on a table that is then deleted
                  (``catalog.store.db.delete_table``)
  a Term that represents several tables, a table-level join
                  a model import (``model_interchange.apply_import_model``),
                  their only writer
  an attribute no column has
                  the attribute is merged onto a column that is then deleted
                  (``catalog.store.db.delete_columns_batch``), as a re-ingest
                  that drops a column leaves it
  a semantic foreign key left out of join paths
                  another column of the same table is chosen as the join
                  default (``attributes.set_semantic_fk_join_default``) and
                  then deleted

:class:`Ontology` records what it built. On the SQL leg, whose database
outlives the test, :meth:`Ontology.close` deletes it again through the
public deletes; on the graph leg the test's candidate is discarded unread
(root ``conftest.py``), so there is nothing to delete.
"""

from __future__ import annotations

import uuid
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from auto_ontology._dal_switch import graph_mode
from auto_ontology.catalog.constants import Labels, Props
from auto_ontology.catalog.model.node import CatalogNode
from auto_ontology.dal.types import new_id

#: The label of a SqlAttribute node, as the services write it.
SQL_ATTRIBUTE = "SqlAttribute"
#: What a builder gives a column when the test names no type.
DEFAULT_DATATYPE = "text"


def _own_statement(name: str) -> str:
    quoted = name.replace("'", "''")
    return f"SELECT '{quoted}' AS name"


def unique_prefix(stem: str = "b") -> str:
    """A name prefix no other test uses: ``<stem>-<8 hex digits>``."""
    return f"{stem}-{uuid.uuid4().hex[:8]}"


@dataclass(frozen=True)
class CatalogPath:
    """Where a catalog node sits, by name: what the import document and the
    foreign-key frame name it by."""

    label: str
    name: str
    parent: str | None
    database: str
    schema: str | None = None
    table: str | None = None


@dataclass
class Ontology:
    """One test's ontology, built through the public functions.

    Every method takes ids and returns the id of what it made. ``prefix`` is
    for the test to name things by; the builders never add it.
    """

    prefix: str = field(default_factory=unique_prefix)
    _paths: dict[str, CatalogPath] = field(default_factory=dict)
    _columns: dict[tuple[str, str], str] = field(default_factory=dict)
    _term_names: dict[str, str] = field(default_factory=dict)
    _databases: list[str] = field(default_factory=list)
    _made: dict[str, list[str]] = field(default_factory=dict)

    # ------------------------------------------------------------------
    # The catalog: catalog.store.rows.upsert_row, as ingestion writes it
    # ------------------------------------------------------------------

    def database(self, name: str, **properties: Any) -> str:
        """A database named *name*; *properties* are its other columns
        (``dialect``, ``description``, ``connection``...)."""
        from auto_ontology.catalog.store.rows import upsert_row

        database_id = upsert_row(
            Labels.DB, {"name": name}, {"id": new_id(), "name": name, **properties}
        )
        self._paths[database_id] = CatalogPath(Labels.DB, name, None, name)
        self._databases.append(name)
        return database_id

    def schema(self, database_id: str, name: str = "public", **properties: Any) -> str:
        from auto_ontology.catalog.store.rows import upsert_row

        schema_id = upsert_row(
            Labels.SCHEMA,
            {"name": name},
            {"id": new_id(), "name": name, **properties},
            parent_id=database_id,
        )
        database = self._paths[database_id].database
        self._paths[schema_id] = CatalogPath(
            Labels.SCHEMA, name, database_id, database, schema=name
        )
        return schema_id

    def table(
        self,
        schema_id: str,
        name: str,
        *,
        columns: Sequence[str] = (),
        **properties: Any,
    ) -> str:
        """A table, and *columns* in it at positions 1, 2, ...; *properties*
        are its other columns (``pk``, ``table_type``, ``description``,
        ``is_junction_table``...)."""
        from auto_ontology.catalog.store.rows import upsert_row

        new = {"id": new_id(), "name": name, **properties}
        table_id = upsert_row(Labels.TABLE, {"id": new["id"]}, new, parent_id=schema_id)
        schema = self._paths[schema_id]
        self._paths[table_id] = CatalogPath(
            Labels.TABLE,
            name,
            schema_id,
            schema.database,
            schema=schema.name,
            table=name,
        )
        for position, column in enumerate(columns, start=1):
            self.column(table_id, column, ordinal_position=position)
        return table_id

    def column(self, table_id: str, name: str, **properties: Any) -> str:
        """A column; *properties* are its other columns (``ordinal_position``,
        ``data_type``, ``description``, ``sample_values``, ``is_unique``...)."""
        from auto_ontology.catalog.store.rows import upsert_row

        new = {"id": new_id(), "name": name, **properties}
        column_id = upsert_row(
            Labels.COLUMN, {"id": new["id"]}, new, parent_id=table_id
        )
        table = self._paths[table_id]
        self._paths[column_id] = CatalogPath(
            Labels.COLUMN,
            name,
            table_id,
            table.database,
            schema=table.schema,
            table=table.name,
        )
        self._columns[(table_id, name)] = column_id
        return column_id

    def column_of(self, table_id: str, name: str) -> str:
        """The id of the column *name* this ontology built in *table_id*."""
        return self._columns[(table_id, name)]

    def path(self, node_id: str) -> CatalogPath:
        """Where a catalog node this ontology built sits."""
        return self._paths[node_id]

    def adopt_database(self, name: str) -> None:
        """Delete the database *name*, which the code under test made, with
        what this ontology built (:meth:`close`)."""
        self._databases.append(name)

    def foreign_key(self, source_column_id: str, target_column_id: str) -> None:
        """A declared foreign key, as ingestion records one
        (``catalog.store.schemas.add_fks``). Both columns are in one
        database."""
        from datetime import UTC, datetime

        from auto_ontology.catalog.store.schemas import add_fks

        source, target = self._paths[source_column_id], self._paths[target_column_id]
        frame = pd.DataFrame(
            [
                {
                    "table_schema": source.schema,
                    "table_name": source.table,
                    "column_name": source.name,
                    "referenced_schema": target.schema,
                    "referenced_table": target.table,
                    "referenced_column": target.name,
                }
            ]
        )
        add_fks(frame, datetime.now(UTC), source.database)

    def _node(self, node_id: str) -> CatalogNode:
        path = self._paths[node_id]
        return CatalogNode(
            name=path.name,
            label=path.label,
            props={"name": path.name},
            existing_id=node_id,
            match_props={"id": node_id},
        )

    def statement(
        self,
        sql: str,
        *,
        tables: Iterable[str] = (),
        columns: Iterable[str] = (),
        owner: CatalogNode | None = None,
    ) -> str:
        """A SQL statement that references *tables* and *columns*, written as
        query ingestion and the services write one
        (``catalog.store.queries.add_query``), and had by *owner* when given.
        Returns the statement's id."""
        from auto_ontology.catalog.store.queries import add_query

        statement_id = new_id()
        node = CatalogNode(
            name=f"query_{statement_id}",
            label=Labels.SQL,
            props={
                "name": f"query_{statement_id}",
                "sql_full_query": sql,
                "total_counter": 1,
            },
            existing_id=statement_id,
            match_props={"sql_full_query": sql},
        )
        edges: list[tuple[CatalogNode, CatalogNode, dict]] = []
        if owner is not None:
            edges.append((owner, node, {Props.ANALYSIS_ID: owner.get_id()}))
        for referenced in (*tables, *columns):
            edges.append((node, self._node(referenced), {Props.SQL_ID: statement_id}))
        add_query(edges)
        return statement_id

    def table_join(
        self, source_table_id: str, target_table_id: str, join_columns: list[dict]
    ) -> None:
        """A table-level join, which only a model import writes."""
        self._import(
            {
                "databases": self._catalog_document([source_table_id, target_table_id]),
                "joins": [
                    {
                        "source_table_id": source_table_id,
                        "target_table_id": target_table_id,
                        "join_columns": join_columns,
                    }
                ],
            },
            {},
        )

    def column_join(
        self, left_column_id: str, right_column_id: str, *, statement_id: str
    ) -> None:
        """A column-level join a statement observed, as query ingestion
        writes it."""
        from auto_ontology.catalog.store.queries import add_query

        left, right = self._paths[left_column_id], self._paths[right_column_id]
        condition = f"{left.table}.{left.name} = {right.table}.{right.name}"
        add_query(
            [
                (
                    self._node(left_column_id),
                    self._node(right_column_id),
                    {Props.JOIN: True, "refs": [f"{statement_id}|{condition}"]},
                )
            ]
        )

    # ------------------------------------------------------------------
    # Terms and attributes
    # ------------------------------------------------------------------

    def term(
        self,
        name: str,
        *,
        represents: Sequence[str] = (),
        description: str | None = None,
        synonyms: list[str] | None = None,
        fallback_reason: str | None = None,
    ) -> str:
        """A compilation Term named *name* representing the tables
        *represents*.

        One table: ``terms.upsert_table_term``, as compilation writes it.
        None: the same, on a table made for it and then deleted
        (``catalog.store.db.delete_table``), which leaves the Term. Several:
        a model import, the only writer of a Term several tables represent;
        the Term is ``generated``, with no synonyms.
        """
        if len(represents) > 1:
            assert synonyms is None and fallback_reason is None, (
                "a Term of several tables is imported: no synonyms or fallback"
            )
            term_id = self._imported_term(name, description, represents)
        else:
            table_id = represents[0] if represents else self._scratch_table(name)
            from auto_ontology.dal.terms import upsert_table_term

            made = upsert_table_term(
                name,
                description,  # type: ignore[arg-type]
                table_id,
                synonyms=synonyms,
                fallback_reason=fallback_reason,
            )
            assert made is not None, f"no table {table_id}"
            term_id, persisted = made
            assert persisted == name.strip(), f"{name!r} was stored as {persisted!r}"
            if not represents:
                self._drop_scratch_table(table_id)
        self._term_names[term_id] = name.strip()
        return term_id

    def _scratch_table(self, name: str) -> str:
        """A table to hang a Term on, in the last schema built, or in a
        database of its own when there is none."""
        schemas = [i for i, path in self._paths.items() if path.label == Labels.SCHEMA]
        if schemas:
            schema_id = schemas[-1]
        else:
            database_id = self.database(f"{self.prefix}-scratch")
            schema_id = self.schema(database_id)
        return self.table(schema_id, f"{name}-scratch")

    def _drop_scratch_table(self, table_id: str) -> None:
        from auto_ontology.catalog.store.db import delete_table

        schema = self._paths[table_id].parent
        delete_table(table_id)
        del self._paths[table_id]
        database = self._paths[schema].database  # type: ignore[index]
        if database == f"{self.prefix}-scratch":
            from auto_ontology.dal.reset import delete_data_layer

            delete_data_layer(database)

    def _import(
        self, data_layer: dict[str, Any], semantic_layer: dict[str, Any]
    ) -> None:
        """Apply a model document, without replacing anything."""
        from auto_ontology.dal.model_interchange import apply_import_model
        from auto_ontology.server.model_interchange.schemas import (
            AutoOntologyModelDocument,
        )

        document = {"data_layer": data_layer, "semantic_layer": semantic_layer}
        apply_import_model(
            AutoOntologyModelDocument.model_validate(document), replace=False
        )

    def _imported_term(
        self, name: str, description: str | None, represents: Sequence[str]
    ) -> str:
        from auto_ontology.dal.terms import fetch_all_terms

        self._import(
            {"databases": self._catalog_document(represents)},
            {
                "terms": [
                    {
                        "id": new_id(),
                        "name": name,
                        "description": description or "",
                        "represents": list(represents),
                    }
                ]
            },
        )
        found = [row for row in fetch_all_terms(search=name) if row["name"] == name]
        assert len(found) == 1, f"imported term {name!r}: {found}"
        return found[0]["id"]

    def _catalog_document(self, table_ids: Iterable[str]) -> list[dict[str, Any]]:
        """The databases, schemas and tables of *table_ids* as an import
        document names them: by their live ids, so the import finds them and
        writes nothing to them."""
        databases: dict[str, dict[str, dict[str, Any]]] = {}
        for table_id in table_ids:
            table = self._paths[table_id]
            schema_id = table.parent
            assert schema_id is not None
            schema = self._paths[schema_id]
            database_id = schema.parent
            assert database_id is not None
            schemas = databases.setdefault(database_id, {})
            entry = schemas.setdefault(
                schema_id,
                {
                    "id": schema_id,
                    "name": schema.name,
                    "database_name": schema.database,
                    "tables": [],
                },
            )
            entry["tables"].append({"id": table_id, "name": table.name})
        return [
            {"id": database_id, "schemas": list(schemas.values())}
            for database_id, schemas in databases.items()
        ]

    def term_name(self, term_id: str) -> str:
        return self._term_names[term_id]

    def attribute(
        self,
        name: str,
        *,
        term_id: str,
        column_id: str,
        description: str | None = None,
        datatype: str = DEFAULT_DATATYPE,
    ) -> str:
        """A ColumnAttribute of *term_id* that the column *column_id* has, as
        compilation merges one (``attributes.merge_column_attribute``)."""
        from auto_ontology.dal.attributes import merge_column_attribute

        column = self._paths[column_id]
        assert column.parent is not None
        attribute_id = merge_column_attribute(
            term_name=self._term_names[term_id],
            table_id=column.parent,
            source_column=column.name,
            attr_name=name,
            datatype=datatype,
            description=description,
        )
        assert attribute_id is not None, f"no column {column_id} or term {term_id}"
        return attribute_id

    def orphan_attribute(
        self,
        name: str,
        *,
        term_id: str,
        table_id: str,
        description: str | None = None,
        referred_by: Sequence[str] = (),
    ) -> str:
        """A ColumnAttribute of *term_id* that no column has: merged onto a
        column of *table_id* made for it, which is then deleted, as a
        re-ingest that drops a column leaves its attribute.

        The columns *referred_by* refer to it (:meth:`semantic_fk`), linked
        while its column still places it in their database."""
        from auto_ontology.catalog.store.db import delete_columns_batch

        scratch = self.column(table_id, f"{name}-dropped")
        attribute_id = self.attribute(
            name, term_id=term_id, column_id=scratch, description=description
        )
        for column_id in referred_by:
            self.semantic_fk(column_id, attribute_id)
        delete_columns_batch([scratch])
        return attribute_id

    def termless_attribute(
        self,
        name: str,
        *,
        column_id: str,
        description: str | None = None,
        term_name: str | None = None,
    ) -> str:
        """A ColumnAttribute of no Term that the column *column_id* has.

        Its Term, named *term_name* when given, is made on a table of another
        database, whose semantic reset (``reset.delete_semantic_layer``)
        takes the Term and leaves the attribute, which belongs to its
        column's database; that database's catalog is then deleted
        (``reset.delete_data_layer``). The attribute keeps the Term's name as
        its ``term_name``.
        """
        from auto_ontology.dal.reset import delete_data_layer, delete_semantic_layer

        other = unique_prefix("termless")
        schema_id = self.schema(self.database(other))
        term_id = self.term(
            term_name or f"{other}-term", represents=[self.table(schema_id, other)]
        )
        attribute_id = self.attribute(
            name, term_id=term_id, column_id=column_id, description=description
        )
        delete_semantic_layer(other)
        delete_data_layer(other)
        return attribute_id

    def semantic_fk(
        self, column_id: str, attribute_id: str, *, use_in_join_paths: bool = True
    ) -> None:
        """The column *column_id* refers to the attribute *attribute_id*
        (``attributes.merge_semantic_fk``).

        Left out of join paths: a second column of the same table also
        refers to the attribute, is made the join default
        (``attributes.set_semantic_fk_join_default``) and is deleted, which
        leaves this one unselected.
        """
        from auto_ontology.dal.attributes import (
            merge_semantic_fk,
            set_semantic_fk_join_default,
        )

        assert merge_semantic_fk(column_id, attribute_id), "across databases"
        if use_in_join_paths:
            return
        from auto_ontology.catalog.store.db import delete_columns_batch

        table_id = self._paths[column_id].parent
        assert table_id is not None
        scratch = self.column(table_id, f"{self._paths[column_id].name}-dropped")
        assert merge_semantic_fk(scratch, attribute_id)
        set_semantic_fk_join_default(table_id, attribute_id, scratch)
        delete_columns_batch([scratch])

    def _columns_document(self, column_ids: Iterable[str]) -> list[dict[str, Any]]:
        """:meth:`_catalog_document` of the tables of *column_ids*, each
        listing those of its columns, by their live ids."""
        column_ids = list(dict.fromkeys(column_ids))
        tables = [self._paths[column_id].parent for column_id in column_ids]
        databases = self._catalog_document(dict.fromkeys(tables))  # type: ignore[arg-type]
        for database in databases:
            for schema in database["schemas"]:
                for table in schema["tables"]:
                    table["columns"] = [
                        {"id": column_id, "name": self._paths[column_id].name}
                        for column_id, owner in zip(column_ids, tables, strict=True)
                        if owner == table["id"]
                    ]
        return databases

    def imported_foreign_key(
        self, source_column_id: str, target_column_id: str
    ) -> None:
        """A foreign key as a model import writes it
        (``model_interchange.apply_import_model``): the one writer that
        records a key whose two columns are in different databases."""
        self._import(
            {
                "databases": self._columns_document(
                    [source_column_id, target_column_id]
                ),
                "foreign_keys": [
                    {
                        "source_column_id": source_column_id,
                        "target_column_id": target_column_id,
                    }
                ],
            },
            {},
        )

    def represent(self, term_id: str, table_ids: Sequence[str]) -> None:
        """*table_ids* represent the existing Term *term_id* too: a model
        import naming the Term with them, the only writer that links a Term
        to a further table. Its links to other tables stay."""
        self._import(
            {"databases": self._catalog_document(table_ids)},
            {
                "terms": [
                    {
                        "id": term_id,
                        "name": self._term_names[term_id],
                        "represents": list(table_ids),
                    }
                ]
            },
        )

    def attribute_on(self, attribute_id: str, *, term_id: str, column_id: str) -> None:
        """The column *column_id* has the existing attribute *attribute_id*
        too: a model import naming the attribute on that column, the only
        writer that gives an attribute a second column."""
        from auto_ontology.dal.terms import get_full_term_by_id

        table_id = self._paths[column_id].parent
        term = get_full_term_by_id(term_id)
        assert term is not None, term_id
        represented = [row["id"] for row in term["tables"] if row["id"] == table_id]
        self._import(
            {"databases": self._columns_document([column_id])},
            {
                "terms": [
                    {
                        "id": term_id,
                        "name": self._term_names[term_id],
                        "represents": represented,
                        "columns_attributes": [
                            {"id": attribute_id, "column_id": column_id}
                        ],
                    }
                ]
            },
        )

    def imported_attribute(
        self, name: str, *, term_id: str, column_id: str, term_name: str
    ) -> str:
        """A new ColumnAttribute of *term_id* on *column_id*, written by a
        model import whose document calls the Term *term_name*: re-importing
        an export taken before the Term was renamed leaves that name in the
        attribute's ``term_name``. *column_id* has no other attribute."""
        from auto_ontology.dal.attributes import find_column_attribute_by_column_id
        from auto_ontology.dal.terms import get_full_term_by_id

        table_id = self._paths[column_id].parent
        term = get_full_term_by_id(term_id)
        assert term is not None, term_id
        represented = [row["id"] for row in term["tables"] if row["id"] == table_id]
        self._import(
            {"databases": self._columns_document([column_id])},
            {
                "terms": [
                    {
                        "id": term_id,
                        "name": term_name,
                        "represents": represented,
                        "columns_attributes": [
                            {"id": new_id(), "name": name, "column_id": column_id}
                        ],
                    }
                ]
            },
        )
        attribute_id = find_column_attribute_by_column_id(column_id)
        assert attribute_id is not None, column_id
        return attribute_id

    def update_catalog(self, node_id: str, **properties: Any) -> None:
        """Set *properties* on a catalog node this ontology built, as a
        re-ingest that matched it by id does (``catalog.store.rows.upsert_row``
        with ``on_match``): a rename, a profile."""
        from dataclasses import replace

        from auto_ontology.catalog.store.rows import upsert_row

        path = self._paths[node_id]
        upsert_row(path.label, {"id": node_id}, {}, on_match=properties)
        if "name" in properties:
            self._paths[node_id] = replace(path, name=properties["name"])

    def rewrite_sql_attribute(
        self,
        attribute_id: str,
        expression: str,
        *,
        tables: Iterable[str] = (),
        columns: Iterable[str] = (),
    ) -> None:
        """Give the SqlAttribute *attribute_id* the statement *expression*,
        which references *tables* and *columns*, in place of its own: what
        ``server.sql_attributes.service.update_sql_attribute`` writes for a
        new expression (``sql_attributes.detach_existing_sql_edges``, then
        ``catalog.store.queries.add_query``), without the parse."""
        from auto_ontology.dal.sql_attributes import (
            detach_existing_sql_edges,
            update_sql_attribute,
        )

        detach_existing_sql_edges(attribute_id)
        owner = CatalogNode(
            name=attribute_id,
            label=SQL_ATTRIBUTE,
            props={},
            existing_id=attribute_id,
            match_props={"id": attribute_id},
        )
        self.statement(expression, tables=tables, columns=columns, owner=owner)
        update_sql_attribute(attribute_id, expression=expression)

    def certify_term(self, term_id: str) -> None:
        from auto_ontology.dal.terms import update_term

        assert update_term(term_id, name_certified=True, description_certified=True)

    def certify_attribute(self, attribute_id: str, term_id: str) -> None:
        from auto_ontology.dal.attributes import update_column_attribute

        assert update_column_attribute(attribute_id, term_id, certified=True)

    # ------------------------------------------------------------------
    # SQL attributes and analyses, as their services write them
    # ------------------------------------------------------------------

    def sql_attribute(
        self,
        name: str,
        *,
        expression: str | None = None,
        term_id: str | None = None,
        tables: Iterable[str] = (),
        columns: Iterable[str] = (),
        source: str | None = "manual",
        description: str | None = None,
        statement: str | None = None,
        **properties: Any,
    ) -> str:
        """A SqlAttribute with its statement *expression*, which references
        *tables* and *columns*, linked to *term_id* when given: what
        ``server.sql_attributes.service.create_sql_attribute`` writes, without
        the parse and the embedding. *statement*, when given, is the text of
        the statement instead, as an edit of the expression alone leaves it.

        A statement is one node per text, so two owners of one *expression*
        share it and its references; the default is a text of the
        attribute's own."""
        from auto_ontology.dal.sql_attributes import find_attr_by_name, link_to_term

        expression = expression or _own_statement(name)

        node = CatalogNode(
            name=name,
            label=SQL_ATTRIBUTE,
            props={
                "name": name,
                "description": description,
                "expression": expression,
                "source": source,
                **properties,
            },
            match_props={"name": name},
        )
        self.statement(
            statement or expression, tables=tables, columns=columns, owner=node
        )
        found = find_attr_by_name(name, exclude_id=None)
        assert found is not None, name
        attribute_id = found["id"]
        if term_id is not None:
            link_to_term(attribute_id, term_id)
        self._made.setdefault("sql_attributes", []).append(attribute_id)
        return attribute_id

    def custom_analysis(
        self,
        name: str,
        *,
        sql: str | None = None,
        tables: Iterable[str] = (),
        columns: Iterable[str] = (),
        description: str | None = None,
        **properties: Any,
    ) -> str:
        """A CustomAnalysis with its statement *sql*, which references
        *tables* and *columns*: what
        ``server.custom_analyses.service.create_custom_analysis`` writes,
        without the parse and the embedding. As for :meth:`sql_attribute`,
        the default *sql* is the analysis's own."""
        from auto_ontology.dal.custom_analyses import find_analysis_by_name

        sql = sql or _own_statement(name)

        node = CatalogNode(
            name=name,
            label=Labels.CUSTOM_ANALYSIS,
            props={"name": name, "description": description, **properties},
            match_props={"name": name},
        )
        self.statement(sql, tables=tables, columns=columns, owner=node)
        found = find_analysis_by_name(name, exclude_id=None)
        assert found is not None, name
        self._made.setdefault("custom_analyses", []).append(found["id"])
        return found["id"]

    def pql_analysis(self, name: str, *, pql: str, description: str = "") -> str:
        from auto_ontology.dal.pql_analyses import upsert_pql_analysis_node

        analysis_id = new_id()
        upsert_pql_analysis_node(analysis_id, name, description, pql)
        self._made.setdefault("pql_analyses", []).append(analysis_id)
        return analysis_id

    # ------------------------------------------------------------------
    # Governance and access
    # ------------------------------------------------------------------

    def tag(self, name: str, *, created_by: str | None = None) -> str:
        from auto_ontology.dal.tags import create_tag

        tag_id = create_tag(name=name, created_by=created_by)["id"]
        self._made.setdefault("tags", []).append(tag_id)
        return tag_id

    def label(
        self, tag_id: str, kind: str, item_id: str, *, by: str | None = None
    ) -> None:
        """*tag_id* on the *kind* object *item_id*, by a person."""
        from auto_ontology.dal.tags import attach_tag

        assert attach_tag(tag_id=tag_id, kind=kind, item_id=item_id, tagged_by=by)

    def rule(
        self,
        name: str,
        *,
        tags: list[str],
        search_term: str = "",
        text_match_option: str = "contains",
        filters: dict[str, Any] | None = None,
        created_by: str = "tester",
    ) -> str:
        from auto_ontology.dal.rules import create_rule

        rule_id = create_rule(
            name=name,
            search_term=search_term,
            text_match_option=text_match_option,
            filters=filters or {},
            tags=tags,
            created_by=created_by,
        )
        self._made.setdefault("rules", []).append(rule_id)
        return rule_id

    def zone(
        self,
        name: str,
        *,
        items: list[str],
        description: str | None = None,
        color: str = "#000000",
        enabled: bool = True,
    ) -> str:
        from auto_ontology.dal.zones import create_zone, set_zone_enabled

        zone_id = create_zone(
            name=name, description=description, color=color, item_ids=items
        )["id"]
        if not enabled:
            set_zone_enabled(zone_id, False)
        self._made.setdefault("zones", []).append(zone_id)
        return zone_id

    def group(
        self,
        name: str,
        *,
        users: list[str],
        role: str = "viewer",
        description: str | None = None,
        color: str = "#000000",
    ) -> str:
        from auto_ontology.dal.groups import create_group

        group_id = create_group(
            name=name, description=description, color=color, role=role, user_ids=users
        )["id"]
        self._made.setdefault("groups", []).append(group_id)
        return group_id

    def acronym(self, name: str, description: str = "") -> str:
        from auto_ontology.dal.settings import create_acronym

        acronym_id = create_acronym(name, description)["id"]
        self._made.setdefault("acronyms", []).append(acronym_id)
        return acronym_id

    # ------------------------------------------------------------------
    # Clean-up
    # ------------------------------------------------------------------

    def close(self) -> None:
        """Delete what this ontology built, on the SQL leg: what lives outside
        a database, then every database with both its layers
        (``reset.delete_all_data``), then the Terms it made that no table
        represents any longer (:meth:`_sweep_terms`)."""
        if graph_mode():
            return
        from auto_ontology.dal import (
            custom_analyses,
            groups,
            pql_analyses,
            reset,
            rules,
            settings,
            sql_attributes,
            tags,
            zones,
        )

        deletes = {
            "rules": rules.delete_rule,
            "tags": tags.delete_tag,
            "zones": zones.delete_zone,
            "groups": groups.delete_group,
            "acronyms": settings.delete_acronym,
            "sql_attributes": sql_attributes.delete_sql_attribute_node,
            "custom_analyses": custom_analyses.delete_custom_analysis_node,
            "pql_analyses": pql_analyses.delete_pql_analysis_node,
        }
        for kind, delete in deletes.items():
            for made_id in self._made.get(kind, ()):
                delete(made_id)
        for name in dict.fromkeys(self._databases):
            reset.delete_all_data(name)
        self._sweep_terms()

    def _sweep_terms(self) -> None:
        """Delete the Terms this ontology made that are still there.

        A reset deletes a Term with the database whose tables represent it,
        and nothing deletes one that no table represents: one made so, or
        whose tables a test deleted. Such Terms are made to represent a table
        of a database of their own by a model import, and go with that
        database. Left behind, any of them answers
        ``terms.semantic_layer_calculated`` for every later test.
        """
        from auto_ontology.dal.reset import delete_all_data
        from auto_ontology.dal.terms import get_slim_term_by_id

        left = [term for term in self._term_names if get_slim_term_by_id(term)]
        if not left:
            return
        name = f"{self.prefix}-sweep"
        table = self.table(self.schema(self.database(name)), "sweep")
        for term_id in left:
            self.represent(term_id, [table])
        delete_all_data(name)


def built(prefix: str | None = None) -> Iterator[Ontology]:
    """An :class:`Ontology`, closed when the generator ends: the body of a
    fixture (``yield from built()``)."""
    ontology = Ontology(prefix or unique_prefix())
    try:
        yield ontology
    finally:
        ontology.close()
