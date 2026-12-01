# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Orchestration for native Auto Ontology and Apache Ossie model YAML export/import."""

from __future__ import annotations

import io
import logging
import zipfile
from collections import Counter
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml
from ossie_nvidia_auto_ontology import (
    AutoOntologyConversionError,
    convert_auto_ontology_to_ossie,
    convert_auto_ontology_to_ossie_ontology,
    convert_ossie_to_auto_ontology,
)

from auto_ontology.connectors import get_connectors
from auto_ontology.dal import model_interchange as dal
from auto_ontology.vectors import bound as bound_vectors
from auto_ontology.server.model_interchange.schemas import (
    ExportRequest,
    AutoOntologyModelDocument,
    ModelFormat,
)

logger = logging.getLogger(__name__)

_AUTO_ONTOLOGY_ROOT_KEYS = frozenset(AutoOntologyModelDocument.model_fields)
# The files of an Ossie export with its ontology. The mapping references the
# other two by these names, relative to itself.
OSSIE_EXPORT_FILES = ("semantic_model.yaml", "ontology.yaml", "mapping.yaml")


def _dialect_by_database_name() -> dict[str, str]:
    """SQL dialects keyed by catalog database name, from the live connectors.

    The dialect is informational in an export, so a database whose connector
    cannot be built is exported without one rather than failing the export.
    """
    try:
        connectors = get_connectors()
    except Exception as exc:
        logger.warning(
            "Could not build the connectors (%s); exporting no dialects", exc
        )
        return {}
    return {
        str(connector.database_name): str(connector.dialect)
        for connector in connectors
        if getattr(connector, "database_name", None)
        and getattr(connector, "dialect", None)
    }


def detect_model_format(payload: Mapping[str, Any]) -> ModelFormat:
    """Tell an Apache Ossie document apart from a native Auto Ontology one.

    Only a root holding Auto Ontology's own keys is read as native. Anything
    else goes to the Ossie converter, which rejects what it cannot read; read
    as native, it would validate as an empty document, and an import with
    ``replace`` would then wipe the catalog.
    """
    if _AUTO_ONTOLOGY_ROOT_KEYS.intersection(payload):
        return ModelFormat.AUTO_ONTOLOGY
    return ModelFormat.OSSIE


def _table_id_by_column_id(document: AutoOntologyModelDocument) -> dict[str, str]:
    """Map every catalog column id to the id of the table that owns it."""
    return {
        column.id: table.id
        for database in document.data_layer.databases
        for schema in database.schemas
        for table in schema.tables
        for column in table.columns
    }


def _project_terms_onto_one_table(
    document: AutoOntologyModelDocument,
) -> AutoOntologyModelDocument:
    """Narrow every term down to a single represented table.

    An Ossie dataset is backed by exactly one table, while a Auto Ontology term may
    represent several. Until the converter can split such a term into one
    dataset per table, the export keeps the table carrying most of the term's
    column attributes and drops the attributes belonging to the others, so
    that no field ends up referencing a column the dataset does not have.
    """
    table_of_column = _table_id_by_column_id(document)
    projected = document.model_copy(deep=True)
    for term in projected.semantic_layer.terms:
        if len(term.represents) <= 1:
            continue
        attributes_per_table = Counter(
            table_of_column.get(attribute.column_id, "")
            for attribute in term.columns_attributes
        )
        kept_table_id = max(term.represents, key=lambda t: attributes_per_table[t])
        dropped = [t for t in term.represents if t != kept_table_id]
        term.represents = [kept_table_id]
        term.columns_attributes = [
            attribute
            for attribute in term.columns_attributes
            if table_of_column.get(attribute.column_id) == kept_table_id
        ]
        logger.warning(
            "Term %r represents %d tables; exporting only table %s to Ossie "
            "and dropping %s",
            term.name,
            len(dropped) + 1,
            kept_table_id,
            ", ".join(dropped),
        )

    kept_attribute_ids = {
        attribute.id
        for term in projected.semantic_layer.terms
        for attribute in term.columns_attributes
    }
    projected.semantic_layer.semantic_fks = [
        semantic_fk
        for semantic_fk in projected.semantic_layer.semantic_fks
        if semantic_fk.column_attribute_id in kept_attribute_ids
    ]
    return projected


def _dump_yaml(document: AutoOntologyModelDocument) -> str:
    return yaml.safe_dump(
        document.model_dump(mode="python"),
        sort_keys=False,
        default_flow_style=False,
    )


def _validate_ossie_metric_names(document: AutoOntologyModelDocument) -> None:
    """Reject custom analyses that Ossie's global metric namespace cannot hold."""
    counts = Counter(
        analysis.name for analysis in document.semantic_layer.custom_analyses
    )
    duplicates = [
        f"{name!r} ({count})" for name, count in counts.items() if name and count > 1
    ]
    if duplicates:
        raise AutoOntologyConversionError(
            "Cannot export custom analyses with duplicate names as Apache Ossie "
            f"metrics: {', '.join(duplicates)}"
        )


def _export_document(request: ExportRequest) -> AutoOntologyModelDocument:
    """Assemble the native model document for the databases *request* scopes."""
    database_ids = request.databases
    dal.validate_database_ids(database_ids)
    rows = dal.fetch_export_rows(database_ids)
    return dal.assemble_export_document(
        rows,
        dialect_by_db_name=_dialect_by_database_name(),
        sql_column_resolver=dal.make_cached_sql_column_resolver(),
    )


def _ossie_source(document: AutoOntologyModelDocument) -> str:
    """Return the native YAML the Ossie converter reads for *document*."""
    _validate_ossie_metric_names(document)
    return _dump_yaml(_project_terms_onto_one_table(document))


def export_model(request: ExportRequest) -> str:
    """Export the scoped model document as a YAML string in *request.format*."""
    document = _export_document(request)
    if request.format is ModelFormat.OSSIE:
        return convert_auto_ontology_to_ossie(_ossie_source(document))
    return _dump_yaml(document)


def export_ossie_documents(request: ExportRequest) -> bytes:
    """Export the scoped model as a zip of three Apache Ossie documents.

    The semantic model is the one ``export_model`` returns in the Ossie format.
    The ontology holds the terms as concepts, and the mapping populates it from
    the semantic model, referencing both by their names in the zip.
    """
    source = _ossie_source(_export_document(request))
    semantic_model_file, ontology_file, mapping_file = OSSIE_EXPORT_FILES
    ontology, mapping = convert_auto_ontology_to_ossie_ontology(
        source,
        semantic_model_iri=f"./{semantic_model_file}",
        ontology_iri=f"./{ontology_file}",
    )
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(semantic_model_file, convert_auto_ontology_to_ossie(source))
        archive.writestr(ontology_file, ontology)
        archive.writestr(mapping_file, mapping)
    return buffer.getvalue()


def import_model(
    yaml_text: str,
    *,
    replace: bool = True,
    embed: bool = True,
) -> dict[str, Any]:
    """Validate and apply a YAML model document in either supported format,
    and with ``embed`` bring the vectors up to date with it
    (:func:`embed_imported`)."""
    document, source_format = read_document(yaml_text)
    summary = apply_document(document, replace=replace)
    summary["format"] = source_format.value
    if embed:
        summary["embeddings"] = embed_imported()
    return summary


def read_document(yaml_text: str) -> tuple[AutoOntologyModelDocument, ModelFormat]:
    """The native model document a YAML file in either supported format
    holds, and the format it was in. Reads no store.

    Raises ``ValueError`` when the YAML is not a mapping, pydantic's
    ``ValidationError`` when it is not a model document, and
    :class:`AutoOntologyConversionError` when an Ossie document cannot be
    converted.
    """
    payload = yaml.safe_load(yaml_text)
    if not isinstance(payload, dict):
        raise ValueError("YAML document must deserialize to a mapping")
    source_format = detect_model_format(payload)
    if source_format is ModelFormat.OSSIE:
        version = str(payload.get("version", "")).strip()
        if version.split(".")[:2] == ["0", "2"]:
            raise AutoOntologyConversionError(
                f"Ossie version {version!r} requires migration. Convert it to native "
                "Auto Ontology YAML with the 0.2-compatible converter, then import "
                "the converted file. See docs/ossie-interchange.md."
            )
        payload = yaml.safe_load(convert_ossie_to_auto_ontology(yaml_text))
    return AutoOntologyModelDocument.model_validate(payload), source_format


def apply_document(
    document: AutoOntologyModelDocument, *, replace: bool
) -> dict[str, Any]:
    """Write ``document`` into the store; returns the import's summary. The
    vectors are :func:`embed_imported`'s."""
    return dal.apply_import_model(document, replace=replace)


def embed_imported() -> dict[str, Any]:
    """Bring the vectors up to date with what an import wrote, once it is
    accepted: a reconciliation of every kind, since a replacing import
    deletes too. ``{"pending": True}`` where no vectors are bound."""
    found = bound_vectors.reconcile()
    if found is None:
        return {"pending": True}
    return {
        "embedded": found.embedded,
        "failed": found.failed,
        "deleted": found.deleted,
    }


def document_size(document: AutoOntologyModelDocument) -> int:
    """How many objects importing ``document`` writes: databases, schemas,
    tables, columns, keys and joins, Terms with their attributes and
    semantic keys, SQL attributes and analyses."""
    data = document.data_layer
    semantic = document.semantic_layer
    tables = [
        table
        for database in data.databases
        for schema in database.schemas
        for table in schema.tables
    ]
    return (
        len(data.databases)
        + sum(len(database.schemas) for database in data.databases)
        + len(tables)
        + sum(len(table.columns) for table in tables)
        + len(data.foreign_keys)
        + len(data.joins)
        + len(semantic.terms)
        + sum(len(term.columns_attributes) for term in semantic.terms)
        + len(semantic.semantic_fks)
        + document_statements(document)
    )


def document_statements(document: AutoOntologyModelDocument) -> int:
    """How many SQL statements importing ``document`` parses against the
    catalog: one per SQL attribute and analysis."""
    semantic = document.semantic_layer
    return sum(
        len(getattr(semantic.sql_attributes, source))
        for source in type(semantic.sql_attributes).model_fields
    ) + len(semantic.custom_analyses)


class ImportJobUnavailable(RuntimeError):
    """The system directory is not on HopsFS, where the import job reads."""


class ImportJobActive(RuntimeError):
    """An import job is already queued or running."""


#: Under the system directory: the documents handed to the import job.
IMPORTS = "imports"


def start_import_job(yaml_text: str, *, replace: bool) -> dict[str, Any]:
    """Hand ``yaml_text`` to the import job, which imports and embeds it as a
    writer of its own; returns ``{"job": "started", "file": ...}``, the file
    named by its path in the project.

    The document is written to a new file under the system directory's
    ``imports``, which is kept for the job to read. Raises
    :class:`ImportJobUnavailable` when the system directory is not on HopsFS,
    :class:`ImportJobActive`, removing the file, when an import job is queued
    or running, and what starting a job raises.
    """
    import shlex

    from auto_ontology.dal.types import new_id
    from auto_ontology.hopsworks.jobs import start_pipeline_job
    from auto_ontology.hopsworks.ontology_store import system_directory

    hopsfs = Path("/hopsfs")
    directory = system_directory() / IMPORTS
    if not directory.is_relative_to(hopsfs):
        raise ImportJobUnavailable(
            f"{directory} is not on HopsFS, where the import job reads"
        )
    directory.mkdir(parents=True, exist_ok=True)
    local = directory / f"{new_id()}.yaml"
    local.write_text(yaml_text, encoding="utf-8")
    project_path = str(local.relative_to(hopsfs))
    args = f"--file {shlex.quote(project_path)}" + ("" if replace else " --merge")
    try:
        started = start_pipeline_job("import", args)
    except BaseException:
        local.unlink(missing_ok=True)
        raise
    if not started:
        local.unlink(missing_ok=True)
        raise ImportJobActive("An import job is already queued or running")
    return {"job": "started", "file": project_path}
