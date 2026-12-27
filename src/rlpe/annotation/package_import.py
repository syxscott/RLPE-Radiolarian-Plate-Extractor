"""Import validated annotation ZIP packages into the event store."""

from __future__ import annotations

import re
import shutil
import sqlite3
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict

from .. import file_store
from .db import _apply_event_in_transaction, load_events, load_state, open_db
from .documents import InvalidPDFError, validate_pdf_path
from .models import AnnotationDocumentState, AnnotationState
from .package_manifest import canonical_json, content_digest
from .package_validation import ValidatedPackage

_DOCUMENT_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_COUNT_FIELDS = ("specimen_cards", "evidence", "geo_contexts", "regions", "text_anchors")


class ImportReport(BaseModel):
    """Outcome of importing a validated package into the annotation store."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["imported", "skipped", "rejected"]
    document_id: str
    revision: int
    counts: dict[str, int]
    detail: str | None = None


class _ImportRejected(Exception):
    """Internal signal used to roll back and report a rejected import."""


def import_package(package: ValidatedPackage, db_path: Path, documents_dir: Path) -> ImportReport:
    """Import a validated package, skipping or rejecting conflicting documents."""
    db_path = Path(db_path)
    documents_dir = Path(documents_dir)
    document_id = str(package.document["id"])
    package_counts = _state_counts(package.state)
    if not _DOCUMENT_ID_RE.fullmatch(document_id):
        return ImportReport(
            status="rejected",
            document_id=document_id,
            revision=package.state.revision,
            counts=package_counts,
            detail="invalid document_id",
        )
    try:
        with closing(open_db(db_path)) as conn:
            row = conn.execute(
                "SELECT * FROM documents WHERE id = ?",
                (document_id,),
            ).fetchone()
            if row is not None:
                return _import_existing(conn, row, package, document_id, documents_dir)
            return _import_new(conn, package, document_id, documents_dir)
    except Exception as exc:
        return ImportReport(
            status="rejected",
            document_id=document_id,
            revision=package.state.revision,
            counts=package_counts,
            detail=f"import failed: {exc}",
        )


def _import_existing(
    conn: sqlite3.Connection,
    row: sqlite3.Row,
    package: ValidatedPackage,
    document_id: str,
    documents_dir: Path,
) -> ImportReport:
    state = load_state(conn, document_id)
    events = load_events(conn, document_id)
    counts = _state_counts(state)
    revision = int(row["revision"])
    pdf_path = documents_dir / f"{document_id}.pdf"
    if not pdf_path.is_file():
        return ImportReport(
            status="rejected",
            document_id=document_id,
            revision=revision,
            counts=counts,
            detail=f"existing document {document_id!r} PDF is missing",
        )
    try:
        validate_pdf_path(pdf_path)
        pdf_sha256 = file_store.sha256_file(pdf_path)
    except (InvalidPDFError, OSError) as exc:
        return ImportReport(
            status="rejected",
            document_id=document_id,
            revision=revision,
            counts=counts,
            detail=f"existing document {document_id!r} PDF is unreadable: {exc}",
        )
    try:
        document_row = dict(row)
        state_document = AnnotationDocumentState.model_validate(
            {
                **state.model_dump(mode="json"),
                "filename": document_row["filename"],
                "title": document_row["title"],
            }
        )
        state_json = canonical_json(state_document.model_dump(mode="json"))
        events_jsonl = "".join(
            canonical_json(event.model_dump(mode="json")) + "\n" for event in events
        )
        existing_digest = content_digest(state_json, events_jsonl, pdf_sha256)
    except (OSError, TypeError, ValueError) as exc:
        return ImportReport(
            status="rejected",
            document_id=document_id,
            revision=revision,
            counts=counts,
            detail=f"existing document {document_id!r} cannot be digested: {exc}",
        )
    if existing_digest == package.content_sha256:
        return ImportReport(
            status="skipped",
            document_id=document_id,
            revision=revision,
            counts=counts,
        )
    return ImportReport(
        status="rejected",
        document_id=document_id,
        revision=revision,
        counts=counts,
        detail=f"document {document_id!r} already exists with different content",
    )


def _import_new(
    conn: sqlite3.Connection,
    package: ValidatedPackage,
    document_id: str,
    documents_dir: Path,
) -> ImportReport:
    counts = _state_counts(package.state)
    manifest_counts = package.manifest.get("counts")
    if manifest_counts is not None and manifest_counts != counts:
        return ImportReport(
            status="rejected",
            document_id=document_id,
            revision=package.state.revision,
            counts=counts,
            detail="manifest counts do not match package state",
        )
    part_path = documents_dir / f".{document_id}.part"
    final_path = documents_dir / f"{document_id}.pdf"
    transaction_started = False
    installed = False
    try:
        documents_dir.mkdir(parents=True, exist_ok=True)
        conn.execute("BEGIN IMMEDIATE")
        transaction_started = True
        existing = conn.execute(
            "SELECT 1 FROM documents WHERE id = ?",
            (document_id,),
        ).fetchone()
        if existing is not None:
            raise _ImportRejected(f"document {document_id!r} was created concurrently")
        now = datetime.now(UTC).isoformat()
        conn.execute(
            """
            INSERT INTO documents
                (id, filename, title, sha256, page_count, revision,
                 created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, 0, ?, ?)
            """,
            (
                document_id,
                str(package.document["filename"]),
                str(package.document["title"]),
                str(package.document["sha256"]),
                int(package.document["page_count"]),
                now,
                now,
            ),
        )
        expected_revision = 0
        for event in package.events:
            result = _apply_event_in_transaction(
                conn,
                event,
                expected_revision,
                allow_missing_document=False,
            )
            if not result.ok:
                raise _ImportRejected(f"event {event.event_id!r} rejected: {result.error}")
            expected_revision = result.revision
        if expected_revision != package.state.revision:
            raise _ImportRejected(
                f"replayed revision {expected_revision} does not match package "
                f"revision {package.state.revision}"
            )
        replayed = load_state(conn, document_id)
        if replayed.revision != package.state.revision or replayed.model_dump(
            mode="json"
        ) != package.state.model_dump(mode="json"):
            raise _ImportRejected("replayed state does not match package state")
        _install_pdf(package, part_path, final_path)
        installed = True
        conn.commit()
        transaction_started = False
        return ImportReport(
            status="imported",
            document_id=document_id,
            revision=expected_revision,
            counts=counts,
        )
    except _ImportRejected as exc:
        _safe_rollback(conn, transaction_started)
        _cleanup_installed(final_path if installed else None, part_path)
        return ImportReport(
            status="rejected",
            document_id=document_id,
            revision=package.state.revision,
            counts=counts,
            detail=str(exc),
        )
    except Exception as exc:
        _safe_rollback(conn, transaction_started)
        _cleanup_installed(final_path if installed else None, part_path)
        return ImportReport(
            status="rejected",
            document_id=document_id,
            revision=package.state.revision,
            counts=counts,
            detail=f"import failed: {exc}",
        )
    finally:
        part_path.unlink(missing_ok=True)


def _install_pdf(
    package: ValidatedPackage,
    part_path: Path,
    final_path: Path,
) -> None:
    part_path.unlink(missing_ok=True)
    try:
        shutil.copyfile(package.pdf_path, part_path)
        page_count = validate_pdf_path(part_path)
        digest = file_store.sha256_file(part_path)
        if digest != package.document["sha256"]:
            raise InvalidPDFError("installed PDF digest does not match package")
        if page_count != int(package.document["page_count"]):
            raise InvalidPDFError("installed PDF page count does not match package")
        part_path.replace(final_path)
    except BaseException:
        part_path.unlink(missing_ok=True)
        raise


def _safe_rollback(conn: sqlite3.Connection, transaction_started: bool) -> None:
    if not transaction_started:
        return
    try:
        conn.rollback()
    except Exception:
        pass


def _cleanup_installed(final_path: Path | None, part_path: Path) -> None:
    try:
        if final_path is not None:
            final_path.unlink(missing_ok=True)
        part_path.unlink(missing_ok=True)
    except OSError:
        pass


def _state_counts(state: AnnotationState) -> dict[str, int]:
    return {field: len(getattr(state, field)) for field in _COUNT_FIELDS}
