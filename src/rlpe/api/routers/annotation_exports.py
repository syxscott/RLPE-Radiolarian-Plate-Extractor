"""Read-only annotation export and validation API routes."""

from __future__ import annotations

import io
import json
import logging
import re
import zipfile
from contextlib import closing
from pathlib import Path
from typing import Annotated
from urllib.parse import quote

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import Response
from pydantic import BaseModel, ConfigDict

from ...annotation.citation import citation_for_document
from ...annotation.db import load_events, load_state, open_db
from ...annotation.documents import (
    DocumentNotFoundError,
    get_db_path,
    get_document_pdf_path,
    get_document_record,
)
from ...annotation.export import export_csv_bundle, export_jsonl, export_xlsx
from ...annotation.image_export import build_image_zip
from ...annotation.models import AnnotationState, ValidationIssue
from ...annotation.naming import sanitize_author_year
from ...annotation.package_export import build_full_zip
from ...annotation.rlpe_adapter import to_rlpe_records
from ...annotation.validation import validate_state
from ..security import require_api_key

router = APIRouter()
logger = logging.getLogger(__name__)

_JSONL_MEDIA_TYPE = "application/x-ndjson"
_XLSX_MEDIA_TYPE = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
_ZIP_MEDIA_TYPE = "application/zip"
_EXPORT_FORMATS = {"jsonl", "csv", "xlsx", "images", "full"}


class RLPEExportRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    document_id: str


class AnnotationValidationResponse(BaseModel):
    document_id: str
    revision: int
    issues: list[ValidationIssue]


class CitationResponse(BaseModel):
    author_year: str | None
    authors: list[str]
    year: str | None
    source: str


def _load_document_state(document_id: str) -> AnnotationState:
    with closing(open_db(get_db_path())) as conn:
        document = conn.execute(
            "SELECT 1 FROM documents WHERE id = ?",
            (document_id,),
        ).fetchone()
        if document is None:
            raise HTTPException(status_code=404, detail="document not found")
        return load_state(conn, document_id)


def _load_source_paper(document_id: str) -> str:
    with closing(open_db(get_db_path())) as conn:
        row = conn.execute(
            "SELECT filename FROM documents WHERE id = ?",
            (document_id,),
        ).fetchone()
    if row is None:
        raise HTTPException(status_code=404, detail="document not found")
    return Path(row["filename"]).stem


def _export_full_document(
    document_id: str,
    author_year: str | None,
) -> Response:
    try:
        with closing(open_db(get_db_path())) as conn, conn:
            conn.execute("BEGIN")
            document = get_document_record(document_id, conn=conn)
            state = load_state(conn, document_id)
            events = load_events(conn, document_id)
        pdf_path = get_document_pdf_path(document_id)
    except DocumentNotFoundError as exc:
        raise HTTPException(status_code=404, detail="document not found") from exc

    source_paper = Path(str(document["filename"])).stem
    normalized_author = _resolve_author_year(pdf_path, source_paper, author_year)
    try:
        content = build_full_zip(
            state,
            pdf_path,
            metadata=document,
            events=events,
            author_year=normalized_author,
            source_paper=source_paper,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return _download_response(content, _ZIP_MEDIA_TYPE, f"{source_paper}.zip")


def _download_response(content: bytes, media_type: str, filename: str) -> Response:
    fallback = re.sub(r"[^A-Za-z0-9._-]", "_", filename) or "download"
    disposition = f'attachment; filename="{fallback}"'
    if fallback != filename:
        disposition += f"; filename*=UTF-8''{quote(filename, safe='')}"
    return Response(
        content=content,
        media_type=media_type,
        headers={"Content-Disposition": disposition},
    )


def _jsonl_download(content: str, filename: str) -> Response:
    return _download_response(content.encode("utf-8"), _JSONL_MEDIA_TYPE, filename)


def _resolve_author_year(pdf_path: Path | None, filename: str, author_year: str | None) -> str:
    explicit = sanitize_author_year(author_year)
    if explicit:
        return explicit
    if pdf_path is not None:
        try:
            citation = citation_for_document(pdf_path, filename)
            extracted = sanitize_author_year(str(citation.get("author_year") or ""))
            if extracted:
                return extracted
        except Exception:
            logger.warning("Citation extraction failed for %s", pdf_path, exc_info=True)
    return sanitize_author_year(filename) or "unknown"


@router.get(
    "/annotations/export",
    response_class=Response,
    responses={
        200: {
            "description": "Annotation export",
            "content": {
                _JSONL_MEDIA_TYPE: {"schema": {"type": "string", "format": "binary"}},
                _ZIP_MEDIA_TYPE: {"schema": {"type": "string", "format": "binary"}},
                _XLSX_MEDIA_TYPE: {"schema": {"type": "string", "format": "binary"}},
            },
        }
    },
)
def export_annotations(
    document_id: str,
    format: Annotated[
        str, Query(json_schema_extra={"enum": ["jsonl", "csv", "xlsx", "images", "full"]})
    ],
    author_year: str | None = None,
    _auth: None = Depends(require_api_key),
):
    if format not in _EXPORT_FORMATS:
        raise HTTPException(
            status_code=400,
            detail="format must be one of: jsonl, csv, xlsx, images, full",
        )

    if format == "full":
        return _export_full_document(document_id, author_year)

    state = _load_document_state(document_id)
    source_paper = _load_source_paper(document_id)
    try:
        pdf_path = get_document_pdf_path(document_id)
    except DocumentNotFoundError:
        pdf_path = None
    normalized_author = _resolve_author_year(pdf_path, source_paper, author_year)
    if format == "jsonl":
        return _jsonl_download(
            export_jsonl(
                state,
                source_paper=source_paper,
                author_year=normalized_author,
                pdf_path=pdf_path,
            ),
            "annotations.jsonl",
        )
    if format == "csv":
        output = io.BytesIO()
        with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            bundle = export_csv_bundle(
                state,
                source_paper=source_paper,
                author_year=normalized_author,
                pdf_path=pdf_path,
            )
            for filename, content in sorted(bundle.items()):
                archive.writestr(filename, content.encode("utf-8"))
        return _download_response(output.getvalue(), _ZIP_MEDIA_TYPE, "annotations-csv.zip")
    if format == "images":
        if pdf_path is None:
            raise HTTPException(status_code=404, detail="document not found")
        content = build_image_zip(
            state,
            pdf_path,
            author_year=normalized_author,
            source_paper=source_paper,
        )
        return _download_response(content, _ZIP_MEDIA_TYPE, f"{source_paper}.zip")
    try:
        content = export_xlsx(
            state,
            source_paper=source_paper,
            author_year=normalized_author,
            pdf_path=pdf_path,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return _download_response(
        content,
        _XLSX_MEDIA_TYPE,
        "annotations.xlsx",
    )


@router.get(
    "/annotations/documents/{document_id}/validation",
    response_model=AnnotationValidationResponse,
)
def get_annotation_validation(
    document_id: str,
    _auth: None = Depends(require_api_key),
):
    state = _load_document_state(document_id)
    return AnnotationValidationResponse(
        document_id=state.document_id,
        revision=state.revision,
        issues=validate_state(state),
    )


@router.post(
    "/annotations/export/rlpe",
    response_class=Response,
    responses={
        200: {
            "description": "RLPE annotation export",
            "content": {_JSONL_MEDIA_TYPE: {"schema": {"type": "string", "format": "binary"}}},
        }
    },
)
def export_rlpe_annotations(
    payload: RLPEExportRequest,
    _auth: None = Depends(require_api_key),
):
    state = _load_document_state(payload.document_id)
    source_paper = _load_source_paper(payload.document_id)
    lines = [
        json.dumps(record, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n"
        for record in to_rlpe_records(state, source_paper=source_paper)
    ]
    return _jsonl_download("".join(lines), "annotations-rlpe.jsonl")


@router.get(
    "/annotations/documents/{document_id}/citation",
    response_model=CitationResponse,
)
def get_document_citation(
    document_id: str,
    _auth: None = Depends(require_api_key),
):
    filename = _load_source_paper(document_id)
    try:
        pdf_path = get_document_pdf_path(document_id)
    except DocumentNotFoundError:
        author_year = sanitize_author_year(filename) or None
        return CitationResponse(
            author_year=author_year,
            authors=[],
            year=None,
            source="filename" if author_year else "pdf_text",
        )
    return CitationResponse(**citation_for_document(pdf_path, filename))
