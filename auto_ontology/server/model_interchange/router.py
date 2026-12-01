# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""HTTP routes for native Auto Ontology and Apache Ossie model YAML export/import."""

from __future__ import annotations

from typing import Any

import anyio
from fastapi import APIRouter, File, HTTPException, Query, Request, UploadFile
from fastapi.responses import JSONResponse, Response
from ossie_nvidia_auto_ontology import AutoOntologyConversionError
from pydantic import ValidationError

from auto_ontology.dal.model_interchange import (
    ModelImportValidationError,
    UnknownDatabaseIdsError,
)
from auto_ontology.server import graph_binding
from auto_ontology.vectors import bound as bound_vectors
from auto_ontology.server.model_interchange import service
from auto_ontology.server.model_interchange.schemas import ExportRequest, ModelFormat
from auto_ontology.server.responses import ModelImportResponse

router = APIRouter()


class YamlResponse(Response):
    """Declares the export's media type so the spec doesn't also claim JSON."""

    media_type = "application/x-yaml"


@router.post(
    "/model/export",
    response_class=YamlResponse,
    responses={
        200: {
            "content": {
                "application/x-yaml": {"schema": {"type": "string"}},
                "application/zip": {"schema": {"type": "string", "format": "binary"}},
            },
            "description": (
                "Auto Ontology model YAML, or with include_ontology a zip of the "
                "Apache Ossie semantic model, ontology and mapping, sent as a file "
                "attachment"
            ),
        }
    },
)
def export_model(body: ExportRequest) -> Response:
    """Export the scoped catalog + semantic model as a YAML attachment.

    With ``include_ontology``, the Apache Ossie export is a zip that also holds
    the terms as an Ossie ontology and the mapping onto the semantic model.
    """
    try:
        if body.include_ontology:
            content: str | bytes = service.export_ossie_documents(body)
            media_type, filename = "application/zip", "ossie-model.zip"
        else:
            content = service.export_model(body)
            media_type = "application/x-yaml"
            filename = f"{body.format.value}-model.yaml"
    except UnknownDatabaseIdsError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except AutoOntologyConversionError as exc:
        raise HTTPException(
            status_code=422,
            detail=f"Cannot express this model as Apache Ossie YAML: {exc}",
        ) from exc
    return Response(
        content=content,
        media_type=media_type,
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


#: The heaviest import the app makes within a request, as one write of its
#: graph; a heavier document goes to the import job. An import's weight is
#: its objects (:func:`service.document_size`) with each SQL statement
#: counting :data:`STATEMENT_WEIGHT` times, since a statement is parsed
#: against the catalog. Measured locally on 2026-11-30, one transaction and
#: its publish: weight 4,500 took 4.6 s, 6,000 4.7 s, 9,000 14.3 s, 11,900
#: 16.7 s and 13,400 32.9 s, the time growing faster than the weight.
IMPORT_IN_REQUEST_LIMIT = 6_000
STATEMENT_WEIGHT = 50


@router.post(
    "/model/import",
    response_model=ModelImportResponse,
    responses={
        202: {
            "model": ModelImportResponse,
            "description": (
                "The document is too large to import within a request: the "
                "import job imports it, and the summary names the job's file"
            ),
        }
    },
)
async def import_model(
    request: Request,
    file: UploadFile | None = File(default=None),
    replace: bool = Query(default=True),
    embed: bool = Query(default=True),
) -> Any:
    """Import a native Auto Ontology or Apache Ossie model YAML file or raw YAML body.

    The import is all or nothing, and a document too large to import within
    a request is handed to the import job instead, which imports and embeds
    it: 202, with ``job``, ``file``, ``objects`` and ``format`` in the
    summary; 409 when an import job is already queued or running. With
    ``embed`` the response waits for the vectors of what was imported and
    reports them under ``embeddings``; without, they are built after the
    response and ``embeddings`` says they are pending.
    """
    if file is not None:
        raw = await file.read()
    else:
        raw = await request.body()

    if not raw:
        raise HTTPException(
            status_code=422,
            detail="Provide YAML as a multipart 'file' upload or raw request body",
        )

    try:
        yaml_text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise HTTPException(status_code=422, detail="YAML must be UTF-8") from exc

    return await anyio.to_thread.run_sync(_import, request, yaml_text, replace, embed)


def _import(
    request: Request, yaml_text: str, replace: bool, embed: bool
) -> dict[str, Any] | JSONResponse:
    try:
        document, source_format = service.read_document(yaml_text)
        objects = service.document_size(document)
        weight = objects + (STATEMENT_WEIGHT - 1) * service.document_statements(
            document
        )
        if weight > IMPORT_IN_REQUEST_LIMIT:
            return _hand_to_job(yaml_text, replace, source_format, objects)
        with graph_binding.writing(request):
            summary = service.apply_document(document, replace=replace)
            if embed:
                graph_binding.after_commit(
                    lambda: summary.update(embeddings=service.embed_imported())
                )
            else:
                graph_binding.after_commit(bound_vectors.reconcile_soon)
    except ValidationError as exc:
        raise HTTPException(status_code=422, detail=exc.errors()) from exc
    except AutoOntologyConversionError as exc:
        raise HTTPException(
            status_code=422,
            detail=f"Cannot read this file as Apache Ossie YAML: {exc}",
        ) from exc
    except ModelImportValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except UnknownDatabaseIdsError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    summary["format"] = source_format.value
    summary.setdefault("embeddings", {"pending": True})
    return {"success": True, "summary": summary}


def _hand_to_job(
    yaml_text: str, replace: bool, source_format: ModelFormat, objects: int
) -> JSONResponse:
    try:
        handed = service.start_import_job(yaml_text, replace=replace)
    except service.ImportJobActive as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except service.ImportJobUnavailable as exc:
        raise HTTPException(
            status_code=413,
            detail=(
                f"The document's {objects} objects are more than the app "
                f"imports within a request, and the import job cannot read it: "
                f"{exc}"
            ),
        ) from exc
    summary = {**handed, "objects": objects, "format": source_format.value}
    return JSONResponse(status_code=202, content={"success": True, "summary": summary})
