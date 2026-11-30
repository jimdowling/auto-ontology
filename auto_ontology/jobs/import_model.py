# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Import a model export (native or Apache Ossie YAML) from a project file.

For exports too large to upload through the app's import page in one request:
the YAML is read from the project path given with ``--file``, applied, and
embedded. ``--merge`` keeps existing definitions the file does not mention,
instead of replacing them.

With the ontology on relate the import is all or nothing through the job's
candidate (plan D30): it is applied statement by statement, stamped as
imported from the file, published once, and embedded after the publication;
an import that fails publishes nothing. With the ontology in RonDB the graph
job is started afterwards.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any

from auto_ontology.hopsworks.jobs import start_graph_job
from auto_ontology.jobs.runtime import pipeline

if TYPE_CHECKING:
    from auto_ontology.server.model_interchange.embed import ImportEmbedBuffer

logger = logging.getLogger(__name__)


def _read(path: str) -> str:
    local = Path(path)
    if not local.is_file():
        local = Path("/hopsfs") / path
    if not local.is_file():
        from auto_ontology.hopsworks.client import login

        local = Path(login().get_dataset_api().download(path, "/tmp", overwrite=True))
    return local.read_text(encoding="utf-8")


def apply_model(
    yaml_text: str, *, replace: bool
) -> tuple[dict[str, Any], ImportEmbedBuffer]:
    """:func:`auto_ontology.server.model_interchange.service.import_model`
    without its embedding: the summary, and what is to be embedded once the
    import is accepted (:func:`~auto_ontology.server.model_interchange.embed.flush_import_embeddings`).
    Raises what ``import_model`` raises."""
    import yaml
    from ossie_nvidia_auto_ontology import (
        AutoOntologyConversionError,
        convert_ossie_to_auto_ontology,
    )

    from auto_ontology.dal import model_interchange
    from auto_ontology.server.model_interchange.embed import ImportEmbedBuffer
    from auto_ontology.server.model_interchange.schemas import (
        AutoOntologyModelDocument,
        ModelFormat,
    )
    from auto_ontology.server.model_interchange.service import detect_model_format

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
    document = AutoOntologyModelDocument.model_validate(payload)
    buffer = ImportEmbedBuffer()
    summary = model_interchange.apply_import_model(
        document, replace=replace, embed_buffer=buffer
    )
    summary["format"] = source_format.value
    return summary, buffer


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="import")
    parser.add_argument(
        "--file", required=True, help="project-relative path of the YAML"
    )
    parser.add_argument("--merge", action="store_true")
    args = parser.parse_args(argv)
    from auto_ontology.server.model_interchange.embed import flush_import_embeddings
    from auto_ontology.server.model_interchange.service import import_model
    from auto_ontology.store import provenance
    from auto_ontology.store.provenance import Source

    yaml_text = _read(args.file)
    with pipeline("import_model") as run:
        if run.publishes:
            with provenance.source(Source.IMPORT, args.file):
                summary, buffer = apply_model(yaml_text, replace=not args.merge)
            run.publish(f"the import of {args.file}")
            summary["embeddings"] = flush_import_embeddings(buffer)
        else:
            summary = import_model(yaml_text, replace=not args.merge, embed=True)
    logger.info("Imported %s: %s", args.file, summary)
    if not run.publishes:
        start_graph_job()
    return 0
