# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Import a model export (native or Apache Ossie YAML) from a project file.

For exports too large to upload through the app's import page in one request:
the YAML is read from the project path given with ``--file``, applied, and
embedded. ``--merge`` keeps existing definitions the file does not mention,
instead of replacing them.

The import is all or nothing through the job's candidates (plan D30): it is
applied statement by statement, stamped as imported from the file, its
vectors are reconciled with the candidate, and both are published once; an
import that fails publishes nothing.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

from auto_ontology.jobs.runtime import JOB_LEASE_WAIT_SECONDS, pipeline

logger = logging.getLogger(__name__)


def _read(path: str) -> str:
    local = Path(path)
    if not local.is_file():
        local = Path("/hopsfs") / path
    if not local.is_file():
        from auto_ontology.hopsworks.client import login

        local = Path(login().get_dataset_api().download(path, "/tmp", overwrite=True))
    return local.read_text(encoding="utf-8")


def apply_model(yaml_text: str, *, replace: bool) -> dict[str, Any]:
    """:func:`auto_ontology.server.model_interchange.service.import_model`
    without its embedding: the summary. Raises what ``import_model``
    raises."""
    import yaml
    from ossie_nvidia_auto_ontology import (
        AutoOntologyConversionError,
        convert_ossie_to_auto_ontology,
    )

    from auto_ontology.dal import model_interchange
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
    summary = model_interchange.apply_import_model(document, replace=replace)
    summary["format"] = source_format.value
    return summary


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="import")
    parser.add_argument(
        "--file", required=True, help="project-relative path of the YAML"
    )
    parser.add_argument("--merge", action="store_true")
    args = parser.parse_args(argv)
    from auto_ontology.server.model_interchange.service import embed_imported
    from auto_ontology.store import provenance
    from auto_ontology.store.provenance import Source

    yaml_text = _read(args.file)
    with pipeline("import_model", JOB_LEASE_WAIT_SECONDS) as run:
        with provenance.source(Source.IMPORT, args.file):
            summary = apply_model(yaml_text, replace=not args.merge)
        summary["embeddings"] = embed_imported()
        run.publish(f"the import of {args.file}")
    logger.info("Imported %s: %s", args.file, summary)
    return 0
