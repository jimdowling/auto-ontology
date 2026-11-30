# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The model interchange's scenario: what its differential test runs on both
stores.

On the two fixture catalogs and the semantic layer :data:`.layers.SETUP`
builds, pagila is exported, and the export imported back as the import route
and job drive it: with one of everything a document can add (a table, a key,
a join, a Term representing it and a table outside the document, an
attribute, a semantic key, a SQL attribute and an analysis); the same
document exported afresh and imported again, which creates nothing; one that
changes a join's columns and every semantic key's join-path choice; one with
a broken reference; one that replaces, leaving out a Term, a SQL attribute
and an analysis; the document with every id and name rewritten, as another
deployment's export, into a database of its own; then three that fail part
way: a Term whose name is taken, a SQL attribute that does not parse after
one that does, and the same inside one transaction. Every export the steps
take is compared as YAML.
"""

from __future__ import annotations

import itertools
from typing import Any

from auto_ontology.dal_graph.tests.catalog_scenario import PAGILA, Names
from auto_ontology.dal_graph.tests.layers import (
    COPY,
    DIALECTS,
    SETUP,
    LayersImplementation,
    column,
    steps,
    table,
)

STORES = "SELECT count(DISTINCT store_id) AS f_stores FROM staff"
PER_STORE = (
    "SELECT store_id, count(staff_id) AS f_per_store FROM staff GROUP BY store_id"
)
ADDRESSES = "SELECT count(address_id) AS f_addresses FROM address"
BROKEN = "SELECT f_no_such_column FROM customer"
INSIDE = "SELECT count(city_id) AS f_cities FROM city"


def export(impl: LayersImplementation, names: Names, database: str) -> Any:
    """The native document for one database, as the export route assembles
    it."""
    mi = impl.model_interchange
    database_ids = [names.database(database)]
    mi.validate_database_ids(database_ids)
    return mi.assemble_export_document(
        mi.fetch_export_rows(database_ids),
        dialect_by_db_name=dict(DIALECTS),
        sql_column_resolver=mi.make_cached_sql_column_resolver(),
    )


def imported(
    impl: LayersImplementation, document: Any, *, replace: bool, embed: bool = False
) -> Any:
    """``apply_import_model`` as the service calls it, and the rows it buffered
    for embedding."""
    from auto_ontology.server.model_interchange.embed import ImportEmbedBuffer

    for statement in _statements(document):
        impl.base.statements.add(statement)
    buffer = ImportEmbedBuffer() if embed else None
    summary = impl.model_interchange.apply_import_model(
        document, replace=replace, embed_buffer=buffer
    )
    if buffer is None:
        return summary
    return {
        "summary": summary,
        "data_rows": buffer.data_rows,
        "semantic_rows": buffer.semantic_rows,
    }


def _statements(document: Any) -> list[str]:
    layer = document.semantic_layer
    return [
        *(
            attribute.sql
            for key in ("manual", "table", "sql", "bridge_table")
            for attribute in getattr(layer.sql_attributes, key)
        ),
        *(analysis.sql for analysis in layer.custom_analyses),
    ]


def _public(document: Any) -> Any:
    return next(
        schema
        for database in document.data_layer.databases
        for schema in database.schemas
        if schema.name == "public"
    )


def with_additions(impl: LayersImplementation, names: Names, document: Any) -> Any:
    """*document* plus one of everything a document can carry."""
    from auto_ontology.server.model_interchange import schemas as m

    _public(document).tables.append(
        m.ModelTable(
            id="f-doc-table-loyalty",
            name="f_loyalty_tier",
            description="Which tier a customer is in.",
            pk=["customer_id"],
            type="base table",
            columns=[
                m.ModelColumn(
                    id="f-doc-column-customer",
                    name="customer_id",
                    type="integer",
                    is_nullable=False,
                    is_unique=True,
                ),
                m.ModelColumn(
                    id="f-doc-column-tier",
                    name="tier",
                    description="gold, silver or bronze.",
                    type="text",
                    sample_values=["gold", "silver"],
                ),
            ],
        )
    )
    document.data_layer.foreign_keys.append(
        m.ModelForeignKey(
            source_column_id="f-doc-column-customer",
            target_column_id=column(names, PAGILA, "customer_id", "customer"),
        )
    )
    document.data_layer.joins.append(
        m.ModelJoin(
            source_table_id="f-doc-table-loyalty",
            target_table_id=table(names, PAGILA, "customer"),
            join_columns=[{"source": "customer_id", "target": "customer_id"}],
        )
    )
    for term in document.semantic_layer.terms:
        if term.name == "f Customer":
            # An object the store already has is found, not rewritten.
            term.description = "Changed in the document only."
    document.semantic_layer.terms.append(
        m.ModelTerm(
            id="f-doc-term-loyalty",
            name="f Loyalty",
            description="How loyal a customer is.",
            represents=["f-doc-table-loyalty", "f-doc-table-elsewhere"],
            columns_attributes=[
                m.ModelColumnAttribute(
                    id="f-doc-attribute-tier",
                    name="f loyalty tier",
                    description="The tier itself.",
                    column_id="f-doc-column-tier",
                )
            ],
        )
    )
    document.semantic_layer.semantic_fks.append(
        m.ModelSemanticFk(
            column_attribute_id="f-doc-attribute-tier",
            column_id=column(names, PAGILA, "active", "customer"),
            use_in_join_paths=False,
        )
    )
    document.semantic_layer.sql_attributes.manual.append(
        m.ModelSqlAttribute(
            id="f-doc-sql-attribute-stores",
            name="f stores served",
            description="How many stores have customers.",
            sql=STORES,
            term_id="f-doc-term-loyalty",
        )
    )
    document.semantic_layer.custom_analyses.append(
        m.ModelCustomAnalysis(
            id="f-doc-analysis-staff",
            name="f staff per store",
            description="Head count by store.",
            sql=PER_STORE,
            sql_column_is=[column(names, PAGILA, "store_id", "staff")],
        )
    )
    return document


def reid(document: Any, seed: str, database: str) -> Any:
    """*document* with every id and every semantic name rewritten, as an
    export from another deployment, into *database*. The new ids follow
    names, never the old ids, which differ from store to store."""
    counter = itertools.count(1)
    mapping: dict[str, str] = {}

    def new(old: str) -> str:
        return mapping.setdefault(old, f"{seed}-{next(counter)}")

    def renamed(name: str) -> str:
        return f"f {seed} {name.removeprefix('f ')}"

    for found in sorted(
        document.data_layer.databases,
        key=lambda found: found.schemas[0].database_name if found.schemas else "",
    ):
        found.id = new(found.id)
        for schema in found.schemas:
            schema.id = new(schema.id)
            schema.database_name = database
            for table_ in schema.tables:
                table_.id = new(table_.id)
                for column_ in table_.columns:
                    column_.id = new(column_.id)
    for fk in document.data_layer.foreign_keys:
        fk.source_column_id = new(fk.source_column_id)
        fk.target_column_id = new(fk.target_column_id)
    for join in document.data_layer.joins:
        join.source_table_id = new(join.source_table_id)
        join.target_table_id = new(join.target_table_id)
    layer = document.semantic_layer
    for term in layer.terms:
        term.id = new(term.id)
        term.name = renamed(term.name)
        term.represents = [new(table_id) for table_id in term.represents]
        for attribute in sorted(term.columns_attributes, key=lambda a: a.name):
            attribute.id = new(attribute.id)
            attribute.column_id = new(attribute.column_id)
            attribute.name = renamed(attribute.name)
    for fk in layer.semantic_fks:
        fk.column_id = new(fk.column_id)
        fk.column_attribute_id = new(fk.column_attribute_id)
    for key in ("manual", "table", "sql", "bridge_table"):
        for attribute in getattr(layer.sql_attributes, key):
            attribute.id = new(attribute.id)
            attribute.name = renamed(attribute.name)
            attribute.term_id = new(attribute.term_id)
            attribute.sql_column_is = [new(c) for c in attribute.sql_column_is]
    for analysis in layer.custom_analyses:
        analysis.id = new(analysis.id)
        analysis.name = renamed(analysis.name)
        analysis.sql_column_is = [new(c) for c in analysis.sql_column_is]
    return document


def _new_table(document: Any, name: str) -> None:
    from auto_ontology.server.model_interchange import schemas as m

    _public(document).tables.append(
        m.ModelTable(
            id=f"f-doc-table-{name}",
            name=name,
            columns=[m.ModelColumn(id=f"f-doc-column-{name}", name="id")],
        )
    )


_IMPORTS, _step = steps()


@_step("export.pagila")
def _(impl: LayersImplementation, names: Names, data: dict[str, Any]) -> Any:
    return export(impl, names, PAGILA)


@_step("export.unknown_database", fails=True)
def _(impl: LayersImplementation, names: Names, data: dict[str, Any]) -> Any:
    from auto_ontology.dal_graph.tests.layers import MISSING

    impl.model_interchange.validate_database_ids([MISSING])


@_step("import.merge")
def _(impl: LayersImplementation, names: Names, data: dict[str, Any]) -> Any:
    document = with_additions(impl, names, export(impl, names, PAGILA))
    return imported(impl, document, replace=False, embed=True)


@_step("import.merge.same_document_again")
def _(impl: LayersImplementation, names: Names, data: dict[str, Any]) -> Any:
    # Exported afresh, so what the first import created is named by its live
    # id now and still has to be found, not created.
    return imported(impl, export(impl, names, PAGILA), replace=False)


@_step("import.changes_a_join_and_a_join_path")
def _(impl: LayersImplementation, names: Names, data: dict[str, Any]) -> Any:
    document = export(impl, names, PAGILA)
    for join in document.data_layer.joins:
        join.join_columns = [*join.join_columns, {"source": "f", "target": "f"}]
    for fk in document.semantic_layer.semantic_fks:
        fk.use_in_join_paths = not fk.use_in_join_paths
    return imported(impl, document, replace=False)


@_step("import.broken_reference", fails=True)
def _(impl: LayersImplementation, names: Names, data: dict[str, Any]) -> Any:
    from auto_ontology.server.model_interchange import schemas as m

    document = export(impl, names, PAGILA)
    document.data_layer.foreign_keys.append(
        m.ModelForeignKey(
            source_column_id="f-doc-column-nowhere",
            target_column_id=column(names, PAGILA, "customer_id", "customer"),
        )
    )
    document.semantic_layer.terms.append(
        m.ModelTerm(id="f-doc-term-never", name="f Never written", represents=[])
    )
    return imported(impl, document, replace=False)


@_step("import.replace")
def _(impl: LayersImplementation, names: Names, data: dict[str, Any]) -> Any:
    document = export(impl, names, PAGILA)
    layer = document.semantic_layer
    layer.terms = [term for term in layer.terms if term.name != "f Rental"]
    layer.sql_attributes.manual = [
        attribute
        for attribute in layer.sql_attributes.manual
        if attribute.name != "f film rentals"
    ]
    layer.custom_analyses = [
        analysis for analysis in layer.custom_analyses if analysis.name != "f spend"
    ]
    for term in layer.terms:
        if term.name == "f Customer":
            # The payload says which document tables represent a Term.
            term.represents = [
                table_id
                for table_id in term.represents
                if table_id != table(names, PAGILA, "customer")
            ] + [table(names, PAGILA, "address")]
    return imported(impl, document, replace=True)


@_step("import.another_deployments_export")
def _(impl: LayersImplementation, names: Names, data: dict[str, Any]) -> Any:
    document = reid(export(impl, names, PAGILA), "copy", COPY)
    return imported(impl, document, replace=True, embed=True)


@_step("export.copy")
def _(impl: LayersImplementation, names: Names, data: dict[str, Any]) -> Any:
    return export(impl, names, COPY)


@_step("import.a_taken_term_name", fails=True)
def _(impl: LayersImplementation, names: Names, data: dict[str, Any]) -> Any:
    from auto_ontology.server.model_interchange import schemas as m

    document = export(impl, names, COPY)
    # Written before the Term fails, and kept: the import is not one
    # transaction outside one.
    _new_table(document, "f_written_first")
    document.semantic_layer.terms.append(
        m.ModelTerm(id="f-doc-term-taken", name="f Film", represents=[])
    )
    return imported(impl, document, replace=False)


@_step("import.a_statement_that_does_not_parse", fails=True)
def _(impl: LayersImplementation, names: Names, data: dict[str, Any]) -> Any:
    from auto_ontology.server.model_interchange import schemas as m

    document = export(impl, names, COPY)
    term = document.semantic_layer.terms[0].id
    document.semantic_layer.sql_attributes.manual += [
        m.ModelSqlAttribute(
            id="f-doc-sql-attribute-addresses",
            name="f addresses",
            sql=ADDRESSES,
            term_id=term,
        ),
        m.ModelSqlAttribute(
            id="f-doc-sql-attribute-broken", name="f broken", sql=BROKEN, term_id=term
        ),
    ]
    return imported(impl, document, replace=False)


@_step("import.inside_one_transaction", fails=True)
def _(impl: LayersImplementation, names: Names, data: dict[str, Any]) -> Any:
    from auto_ontology.server.model_interchange import schemas as m

    document = export(impl, names, COPY)
    _new_table(document, "f_never_written")
    term = document.semantic_layer.terms[0].id
    document.semantic_layer.sql_attributes.manual += [
        m.ModelSqlAttribute(
            id="f-doc-sql-attribute-cities", name="f cities", sql=INSIDE, term_id=term
        ),
        m.ModelSqlAttribute(
            id="f-doc-sql-attribute-broken-again",
            name="f broken again",
            sql=BROKEN,
            term_id=term,
        ),
    ]
    with impl.base.transaction():
        return imported(impl, document, replace=False)


@_step("export.copy.after_the_failures")
def _(impl: LayersImplementation, names: Names, data: dict[str, Any]) -> Any:
    return export(impl, names, COPY)


@_step("reset.everything.copy")
def _(impl: LayersImplementation, names: Names, data: dict[str, Any]) -> Any:
    return impl.reset.delete_all_data(COPY)


STEPS = [*SETUP, *_IMPORTS]
