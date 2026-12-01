# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A two-source catalog on the test's graph for entity columns: ``crm`` with
an ``accounts`` table that represents a Customer Term, ``billing`` with a
``customers`` table that represents a Client Term, a contact name tagged
``PII``. Built through the public surface (:mod:`auto_ontology.dal.tests.builders`);
names carry a suffix of their own."""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field

from auto_ontology.dal.tests.builders import Ontology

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
#: Columns whose sample values the seed records.
SAMPLED = ("name", "company")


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


def seed() -> Catalog:
    catalog = Catalog(uuid.uuid4().hex[:8])
    ontology = Ontology(catalog.suffix)
    layout = {
        "crm": ("public", "accounts", "Customer", "Companies that buy from us."),
        "billing": ("main", "customers", "Client", "Who invoices are sent to."),
    }
    for source, (schema, table, term, description) in layout.items():
        database_id = ontology.database(catalog.database(source), dialect="sqlite")
        table_id = ontology.table(ontology.schema(database_id, schema), table)
        catalog.databases[source] = database_id
        catalog.tables[table] = table_id
        for position, (column, data_type) in enumerate(COLUMNS[table], start=1):
            sampled = (
                {"sample_values": '["Contoso Ltd", "IBM"]'} if column in SAMPLED else {}
            )
            catalog.columns[f"{table}.{column}"] = ontology.column(
                table_id,
                column,
                data_type=data_type,
                ordinal_position=position,
                **sampled,
            )
        catalog.terms[term] = ontology.term(
            catalog.term_name(term), represents=[table_id], description=description
        )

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
    """Delete what the seed's tests left in RonDB: the configurations that
    record a table was asked about. The graph goes with the test's
    candidate."""
    from auto_ontology.dal import schema as s
    from auto_ontology.dal.session import store

    store().query_write(
        s.configurations.delete().where(
            s.configurations.c.key.in_(
                [f"entity_columns_asked:{table}" for table in catalog.tables.values()]
            )
        )
    )
