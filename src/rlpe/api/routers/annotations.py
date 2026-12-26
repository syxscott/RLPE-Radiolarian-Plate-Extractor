"""Annotation document and event API routes."""

from __future__ import annotations

import asyncio
from contextlib import closing

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from pydantic import ConfigDict, model_validator

from ...annotation.db import apply_event, load_state, open_db
from ...annotation.documents import (
    DocumentNotFoundError,
    InvalidPDFError,
    PageNotFoundError,
    PagePayload,
    get_db_path,
    get_document_metadata,
    get_document_pdf_path,
    render_page_payload,
    store_pdf_without_pipeline,
)
from ...annotation.models import (
    AnnotationDocumentState,
    AnnotationEvent,
    ApplyResult,
    _contains_nonfinite_number,
)
from ...annotation.validation import ensure_utf8_encodable
from ..security import require_api_key

router = APIRouter()


class AnnotationEventIn(AnnotationEvent):
    """API request model matching the persisted annotation event schema."""

    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    @model_validator(mode="after")
    def _validate_utf8_text(self) -> AnnotationEventIn:
        try:
            ensure_utf8_encodable(self.model_dump(), field="annotation event")
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return self


@router.post("/annotations/documents")
async def upload_document(
    file: UploadFile = File(...),
    _auth: None = Depends(require_api_key),
):
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="only PDF is supported")
    try:
        document_id = await store_pdf_without_pipeline(file)
    except InvalidPDFError as exc:
        raise HTTPException(status_code=400, detail="invalid PDF") from exc
    metadata = await asyncio.to_thread(get_document_metadata, document_id)
    return {
        "document_id": document_id,
        "title": metadata["title"],
        "filename": metadata["filename"],
    }


@router.get("/annotations/documents/{document_id}/pages/{page_no}", response_model=PagePayload)
def get_page(
    document_id: str,
    page_no: int,
    _auth: None = Depends(require_api_key),
):
    try:
        return render_page_payload(document_id, page_no)
    except (DocumentNotFoundError, PageNotFoundError) as exc:
        raise HTTPException(status_code=404, detail="document or page not found") from exc


@router.get(
    "/annotations/documents/{document_id}/file",
    response_class=Response,
    responses={
        200: {
            "description": "PDF document",
            "content": {
                "application/pdf": {"schema": {"type": "string", "format": "binary"}}
            },
        }
    },
)
def get_document_file(
    document_id: str,
    _auth: None = Depends(require_api_key),
):
    try:
        path = get_document_pdf_path(document_id)
    except DocumentNotFoundError as exc:
        raise HTTPException(status_code=404, detail="document not found") from exc
    return FileResponse(path, media_type="application/pdf")


@router.post("/annotations/events", response_model=ApplyResult)
def append_event(
    event: AnnotationEventIn,
    _auth: None = Depends(require_api_key),
):
    if _contains_nonfinite_number(event.payload):
        raise HTTPException(status_code=422, detail="payload must contain only finite numbers")
    with closing(open_db(get_db_path())) as conn:
        result = apply_event(
            conn,
            event,
            event.base_revision,
            allow_missing_document=False,
        )
    if result.error == "document_not_found":
        raise HTTPException(status_code=404, detail="document not found")
    if result.error in {"aggregate_already_exists", "aggregate_not_found"}:
        return JSONResponse(status_code=409, content=result.model_dump())
    return result


@router.get("/annotations/documents/{document_id}", response_model=AnnotationDocumentState)
def get_document(
    document_id: str,
    _auth: None = Depends(require_api_key),
):
    with closing(open_db(get_db_path())) as conn:
        document = conn.execute(
            "SELECT 1 FROM documents WHERE id = ?",
            (document_id,),
        ).fetchone()
        if document is None:
            raise HTTPException(status_code=404, detail="document not found")
        state = load_state(conn, document_id)
    metadata = get_document_metadata(document_id)
    return AnnotationDocumentState(
        **state.model_dump(),
        title=metadata["title"],
        filename=metadata["filename"],
    )
