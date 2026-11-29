# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A two-source catalog on the test store for entity columns: ``crm`` with an
``accounts`` table that represents a Customer Term, ``billing`` with a
``customers`` table that represents a Client Term, a contact name tagged
``PII``. Names carry a suffix of their own, so tests share the store."""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field

from auto_ontology.dal import schema as s
from auto_ontology.dal.session import store

COLUMNS = {
    "accounts": [
        ("account_id", "varchar(32)"),
        ("name", "varchar(200)"),
        ("country", "varchar(64)"),
        ("status", "varchar(16)"),
        ("contact_name", "varchar(200)"),
        ("employees", "integer"),
    ],
    "customers": [
        ("customer_id", "integer"),
        ("company", "varchar(200)"),
        ("city", "varchar(64)"),
    ],
}


@dataclass
class Catalog:
    suffix: str
    databases: dict[str, str] = field(default_factory=dict)
    tables: dict[str, str] = field(default_factory=dict)
    #: ``"<table>.<column>"`` to column id.
    columns: dict[str, str] = field(default_factory=dict)
    terms: dict[str, str] = field(default_factory=dict)

    def database(self, name: str) -> str:
        return f"{name}_{self.suffix}"

    def term_name(self, name: str) -> str:
        return f"{name} {self.suffix}"


def _insert(table, **values) -> None:
    store().query_write(table.insert().values(**values))


def seed() -> Catalog:
    catalog = Catalog(uuid.uuid4().hex[:8])
    layout = {
        "crm": ("public", "accounts", "Customer", "Companies that buy from us."),
        "billing": ("main", "customers", "Client", "Who invoices are sent to."),
    }
    for source, (schema, table, term, description) in layout.items():
        database_id = f"{source}-{catalog.suffix}"
        schema_id = f"{database_id}-{schema}"
        table_id = f"{database_id}-{table}"
        catalog.databases[source] = database_id
        catalog.tables[table] = table_id
        _insert(
            s.catalog_database,
            id=database_id,
            name=catalog.database(source),
            dialect="sqlite",
        )
        _insert(s.catalog_schema, id=schema_id, database_id=database_id, name=schema)
        _insert(s.catalog_table, id=table_id, schema_id=schema_id, name=table)
        for position, (column, data_type) in enumerate(COLUMNS[table], start=1):
            column_id = f"{table_id}-{column}"
            catalog.columns[f"{table}.{column}"] = column_id
            _insert(
                s.catalog_column,
                id=column_id,
                table_id=table_id,
                name=column,
                data_type=data_type,
                ordinal_position=position,
                sample_values='["Contoso Ltd", "IBM"]'
                if column in ("name", "company")
                else None,
            )
        term_id = f"term-{term}-{catalog.suffix}"
        catalog.terms[term] = term_id
        _insert(
            s.term,
            id=term_id,
            name=catalog.term_name(term),
            description=description,
        )
        _insert(s.table__term, table_id=table_id, term_id=term_id)

    from auto_ontology.dal.tags import (
        PII_TAG_NAME,
        TARGET_COLUMN,
        attach_tag,
        get_or_create_tag,
    )

    pii = get_or_create_tag(name=PII_TAG_NAME)
    attach_tag(
        tag_id=pii["id"],
        kind=TARGET_COLUMN,
        item_id=catalog.columns["accounts.contact_name"],
    )
    return catalog


def drop(catalog: Catalog) -> None:
    store().query_write(
        s.catalog_database.delete().where(
            s.catalog_database.c.id.in_(list(catalog.databases.values()))
        )
    )
    store().query_write(
        s.term.delete().where(s.term.c.id.in_(list(catalog.terms.values())))
    )
    store().query_write(
        s.configurations.delete().where(
            s.configurations.c.key.in_(
                [f"entity_columns_asked:{table}" for table in catalog.tables.values()]
            )
        )
    )
