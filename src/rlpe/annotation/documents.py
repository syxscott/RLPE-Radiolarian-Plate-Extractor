"""PDF storage and page rendering for the annotation workspace."""

from __future__ import annotations

import asyncio
import base64
import re
import sqlite3
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

from fastapi import HTTPException, UploadFile
from pydantic import BaseModel, ConfigDict

from .. import file_store
from ..api import _compat
from .db import open_db
from .title import extract_pdf_title

_DOCUMENT_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_RENDER_SCALE = 1.5


class DocumentNotFoundError(LookupError):
    """The requested annotation document does not exist."""


class PageNotFoundError(LookupError):
    """The requested page number is outside the document."""


class InvalidPDFError(ValueError):
    """The uploaded file cannot be opened as a PDF."""


class PagePayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    document_id: str
    page_no: int
    width: int
    height: int
    rotation: int
    image_url: str
    text_spans: list[dict[str, Any]]
    ocr_spans: list[dict[str, Any]]
    text_layer_status: Literal["text", "ocr"]


def get_db_path() -> Path:
    """Return the annotation event-store path inside the API work directory."""
    return _compat.WORK_DIR / "_annotations" / "annotations.db"


def get_documents_dir() -> Path:
    """Return the directory holding annotation-only PDF files."""
    return _compat.WORK_DIR / "_annotations" / "documents"


async def store_pdf_without_pipeline(file: UploadFile) -> str:
    """Validate and store a PDF without creating or scheduling an RLPE job."""
    documents_dir = get_documents_dir()
    documents_dir.mkdir(parents=True, exist_ok=True)
    document_id = str(uuid.uuid4())
    temp_path = documents_dir / f".{document_id}.part"
    final_path = documents_dir / f"{document_id}.pdf"

    max_size_mb = _compat.MAX_UPLOAD_SIZE_MB
    max_size = max_size_mb * 1024 * 1024
    total = 0

    try:
        with temp_path.open("wb") as output:
            while chunk := await file.read(1024 * 1024):
                total += len(chunk)
                if total > max_size:
                    raise HTTPException(
                        status_code=413,
                        detail=f"File exceeds {max_size_mb} MB limit.",
                    )
                output.write(chunk)

        filename = Path(file.filename or "document.pdf").name

        def _finalize() -> None:
            page_count = validate_pdf_path(temp_path)
            digest = file_store.sha256_file(temp_path)
            try:
                title = extract_pdf_title(temp_path, filename)
            except Exception:
                title = filename
            temp_path.replace(final_path)
            now = datetime.now(UTC).isoformat()
            with closing(open_db(get_db_path())) as conn, conn:
                conn.execute(
                    """
                    INSERT INTO documents
                        (id, filename, title, sha256, page_count, revision,
                         created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?, 0, ?, ?)
                    """,
                    (document_id, filename, title, digest, page_count, now, now),
                )

        with ThreadPoolExecutor(max_workers=1) as executor:
            finalize_future = executor.submit(_finalize)

            async def _await_finalize() -> None:
                await asyncio.wrap_future(finalize_future)

            finalize_task = asyncio.create_task(_await_finalize())
            try:
                await asyncio.shield(finalize_task)
            except asyncio.CancelledError:
                while not finalize_future.done():
                    try:
                        await asyncio.shield(asyncio.wrap_future(finalize_future))
                    except asyncio.CancelledError:
                        continue
                    except BaseException:
                        break
                if finalize_future.done() and not finalize_future.cancelled():
                    try:
                        finalize_future.exception()
                    except BaseException:
                        pass
                with closing(open_db(get_db_path())) as conn, conn:
                    conn.execute("DELETE FROM documents WHERE id = ?", (document_id,))
                raise
        return document_id
    except BaseException:
        temp_path.unlink(missing_ok=True)
        final_path.unlink(missing_ok=True)
        raise


def set_document_title(document_id: str, title: str) -> None:
    """Persist the human-readable title without changing the event revision."""
    now = datetime.now(UTC).isoformat()
    with closing(open_db(get_db_path())) as conn, conn:
        conn.execute(
            "UPDATE documents SET title = ?, updated_at = ? WHERE id = ?",
            (title, now, document_id),
        )


def _get_document_record(conn: sqlite3.Connection, document_id: str) -> dict[str, Any]:
    row = conn.execute(
        "SELECT * FROM documents WHERE id = ?",
        (document_id,),
    ).fetchone()
    if row is None:
        raise DocumentNotFoundError(document_id)
    return dict(row)


def get_document_record(
    document_id: str,
    *,
    conn: sqlite3.Connection | None = None,
) -> dict[str, Any]:
    """Return all stored document columns, optionally within a caller's transaction."""
    if conn is not None:
        return _get_document_record(conn, document_id)
    with closing(open_db(get_db_path())) as conn:
        return _get_document_record(conn, document_id)


def get_document_metadata(document_id: str) -> dict[str, Any]:
    """Return document metadata, lazily backfilling titles for legacy rows."""
    with closing(open_db(get_db_path())) as conn:
        row = conn.execute(
            "SELECT filename, title, page_count FROM documents WHERE id = ?",
            (document_id,),
        ).fetchone()
    if row is None:
        raise DocumentNotFoundError(document_id)

    filename = str(row["filename"] or "document.pdf")
    title = str(row["title"] or "").strip()
    if not title:
        try:
            title = extract_pdf_title(get_document_pdf_path(document_id), filename)
        except Exception:
            title = filename
        set_document_title(document_id, title)
    return {
        "document_id": document_id,
        "title": title,
        "filename": filename,
        "page_count": int(row["page_count"]),
    }


def get_document_pdf_path(document_id: str) -> Path:
    """Return the stored PDF path for a known annotation document."""
    if not _DOCUMENT_ID_RE.fullmatch(document_id):
        raise DocumentNotFoundError(document_id)

    with closing(open_db(get_db_path())) as conn:
        row = conn.execute("SELECT id FROM documents WHERE id = ?", (document_id,)).fetchone()
    if row is None:
        raise DocumentNotFoundError(document_id)

    path = get_documents_dir() / f"{document_id}.pdf"
    if not path.is_file():
        raise DocumentNotFoundError(document_id)
    return path


def render_page_payload(document_id: str, page_no: int) -> PagePayload:
    """Render one 1-based PDF page and return its text and OCR layers."""
    import pymupdf

    pdf_path = get_document_pdf_path(document_id)
    with pymupdf.open(str(pdf_path)) as doc:
        if page_no < 1 or page_no > doc.page_count:
            raise PageNotFoundError(page_no)
        page = doc.load_page(page_no - 1)
        matrix = pymupdf.Matrix(_RENDER_SCALE, _RENDER_SCALE)
        pixmap = page.get_pixmap(matrix=matrix, colorspace=pymupdf.csRGB, alpha=False)
        text_spans = _text_spans(page, matrix, pymupdf)
        is_scanned = not text_spans and bool(page.get_images(full=True))
        ocr_spans = _ocr_spans(pixmap) if is_scanned else []

        return PagePayload(
            document_id=document_id,
            page_no=page_no,
            width=pixmap.width,
            height=pixmap.height,
            rotation=page.rotation,
            image_url=(
                "data:image/png;base64," + base64.b64encode(pixmap.tobytes("png")).decode("ascii")
            ),
            text_spans=text_spans,
            ocr_spans=ocr_spans,
            text_layer_status="ocr" if is_scanned else "text",
        )


def validate_pdf_path(path: Path) -> int:
    """Return a PDF page count or raise InvalidPDFError for unusable files."""
    import pymupdf

    try:
        with pymupdf.open(stream=path.read_bytes(), filetype="pdf") as doc:
            if not doc.is_pdf or doc.needs_pass or doc.page_count < 1:
                raise InvalidPDFError("invalid PDF")
            return int(doc.page_count)
    except InvalidPDFError:
        raise
    except Exception as exc:
        raise InvalidPDFError("invalid PDF") from exc


def _text_spans(page: Any, matrix: Any, pymupdf: Any) -> list[dict[str, Any]]:
    spans: list[dict[str, Any]] = []
    for word in page.get_text("words", sort=True):
        bbox = pymupdf.Rect(word[:4]) * page.rotation_matrix * matrix
        spans.append(
            {
                "text": str(word[4]),
                "bbox": [round(float(value), 2) for value in bbox],
            }
        )
    return spans


@lru_cache(maxsize=1)
def get_ocr_backend() -> Any:
    """Lazily create the existing OCR backend for scanned annotation pages."""
    from .._ocr.backend import OCRBackend

    return OCRBackend(use_gpu=False, isolated=True)


def _ocr_spans(pixmap: Any) -> list[dict[str, Any]]:
    import numpy as np

    image = np.frombuffer(pixmap.samples, dtype=np.uint8).reshape(
        pixmap.height, pixmap.width, pixmap.n
    )
    spans: list[dict[str, Any]] = []
    for token in get_ocr_backend().recognize(image):
        span = token.to_dict()
        # OCRToken uses [x, y, width, height]; API spans use corner coordinates.
        x0, y0, width, height = span["bbox"]
        span["bbox"] = [x0, y0, x0 + width, y0 + height]
        spans.append(span)
    return spans
