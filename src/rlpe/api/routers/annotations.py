"""Annotation document and event API routes."""

from __future__ import annotations

import asyncio
import os
import shutil
import tempfile
from contextlib import closing
from pathlib import Path

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from pydantic import BaseModel, ConfigDict, Field, model_validator

from ...annotation import documents as annotation_documents
from ...annotation.db import (
    BatchEventError,
    apply_event,
    apply_events_batch,
    load_state,
    open_db,
)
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
from ...annotation.package_import import ImportReport, import_package
from ...annotation.package_validation import PackageValidationError, validate_package
from ...annotation.validation import ensure_utf8_encodable
from .. import _compat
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


class AnnotationBatchIn(BaseModel):
    """API request model for an atomic same-document event batch."""

    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)
    events: list[AnnotationEventIn] = Field(min_length=1)

    @model_validator(mode="after")
    def _validate_batch(self) -> AnnotationBatchIn:
        document_id = self.events[0].document_id
        if any(event.document_id != document_id for event in self.events):
            raise HTTPException(
                status_code=422,
                detail="all events must belong to the same document",
            )
        if any(_contains_nonfinite_number(event.payload) for event in self.events):
            raise HTTPException(
                status_code=422,
                detail="payload must contain only finite numbers",
            )
        return self


class AnnotationBatchResult(BaseModel):
    ok: bool
    revision: int
    results: list[ApplyResult]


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
            "content": {"application/pdf": {"schema": {"type": "string", "format": "binary"}}},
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


@router.post("/annotations/events/batch", response_model=AnnotationBatchResult)
def append_events_batch(
    batch: AnnotationBatchIn,
    _auth: None = Depends(require_api_key),
):
    document_id = batch.events[0].document_id
    with closing(open_db(get_db_path())) as conn:
        try:
            results = apply_events_batch(
                conn,
                batch.events,
                expected_revision=batch.events[0].base_revision,
                allow_missing_document=False,
            )
        except BatchEventError as exc:
            result = exc.result
            if result.error == "document_not_found":
                raise HTTPException(status_code=404, detail="document not found") from exc
            return JSONResponse(status_code=409, content=result.model_dump())
        revision = load_state(conn, document_id).revision
    return AnnotationBatchResult(ok=True, revision=revision, results=results)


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


def _import_temp_root() -> Path:
    configured = (
        os.environ.get("RLPE_API_TEST_TMP", "").strip()
        or os.environ.get("RLPE_TMP_DIR", "").strip()
    )
    if configured:
        root = Path(configured).expanduser()
    elif os.name == "nt":
        root = Path(r"D:\rlpe_out")
    else:
        root = Path(tempfile.gettempdir())
    root.mkdir(parents=True, exist_ok=True)
    return root


@router.post("/annotations/import", response_model=ImportReport)
async def import_annotation_package(
    file: UploadFile = File(...),
    _auth: None = Depends(require_api_key),
):
    request_dir = Path(tempfile.mkdtemp(prefix="rlpe-import-", dir=_import_temp_root()))
    try:
        zip_path = request_dir / "package.zip"
        extract_dir = request_dir / "extracted"
        max_size_mb = _compat.MAX_UPLOAD_SIZE_MB
        max_size = max_size_mb * 1024 * 1024
        total = 0
        with zip_path.open("wb") as output:
            while chunk := await file.read(1024 * 1024):
                total += len(chunk)
                if total > max_size:
                    raise HTTPException(
                        status_code=413,
                        detail=f"File exceeds {max_size_mb} MB limit.",
                    )
                output.write(chunk)

        def _run_import() -> ImportReport:
            package = validate_package(zip_path, extract_dir)
            return import_package(
                package,
                annotation_documents.get_db_path(),
                annotation_documents.get_documents_dir(),
            )

        try:
            report = await asyncio.to_thread(_run_import)
        except PackageValidationError as exc:
            raise HTTPException(
                status_code=400,
                detail=f"{exc.code}: {exc.detail}",
            ) from exc
    finally:
        shutil.rmtree(request_dir, ignore_errors=True)

    if report.status == "rejected":
        return JSONResponse(status_code=409, content=report.model_dump())
    return report
