from __future__ import annotations

import hashlib
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any

import pymupdf
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
pytest.importorskip("pydantic")

from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from rlpe.annotation import documents, package_import  # noqa: E402
from rlpe.annotation.db import apply_event, load_events, load_state, open_db  # noqa: E402
from rlpe.annotation.documents import InvalidPDFError, validate_pdf_path  # noqa: E402
from rlpe.annotation.models import AnnotationEvent  # noqa: E402
from rlpe.annotation.package_export import build_full_zip  # noqa: E402
from rlpe.annotation.package_import import ImportReport, import_package  # noqa: E402
from rlpe.annotation.package_validation import validate_package  # noqa: E402
from rlpe.api import _compat, security  # noqa: E402
from rlpe.api.routers import annotations  # noqa: E402
from tests.test_annotation_package_validation import make_valid_package  # noqa: E402


def _region_event(
    *,
    document_id: str = "doc1",
    event_id: str = "e1",
    base_revision: int = 0,
    timestamp: str = "2026-12-26T00:00:00Z",
) -> AnnotationEvent:
    return AnnotationEvent(
        event_id=event_id,
        document_id=document_id,
        aggregate_type="region",
        aggregate_id="r1",
        operation="create",
        payload={"page_id": "p1", "normalized_bbox": [0.1, 0.1, 0.2, 0.2]},
        base_revision=base_revision,
        timestamp=timestamp,
    )


def _make_package(
    root: Path,
    *,
    document_id: str,
    events: list[AnnotationEvent],
    filename: str = "paper.pdf",
    title: str = "Paper",
) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    pdf_path = root / "paper.pdf"
    with pymupdf.open() as doc:
        doc.new_page(width=612, height=792)
        doc.save(pdf_path)
    conn = open_db(root / "build.db")
    try:
        for index, event in enumerate(events):
            result = apply_event(conn, event, index)
            assert result.ok, result.error
        state = load_state(conn, document_id)
        stored_events = load_events(conn, document_id)
    finally:
        conn.close()
    data = build_full_zip(
        state,
        pdf_path,
        metadata={
            "document_id": document_id,
            "filename": filename,
            "title": title,
            "page_count": 1,
        },
        events=stored_events,
        author_year="Author2026",
        source_paper="Paper",
    )
    zip_path = root / "package.zip"
    zip_path.write_bytes(data)
    return zip_path


def _pdf_sha256(path: Path) -> str | None:
    if not path.is_file():
        return None
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _snapshot(db_path: Path, documents_dir: Path, document_id: str) -> dict[str, Any]:
    with closing(open_db(db_path)) as conn:
        row = conn.execute(
            "SELECT * FROM documents WHERE id = ?",
            (document_id,),
        ).fetchone()
        events = conn.execute(
            """
            SELECT event_id, document_id, aggregate_type, aggregate_id, operation,
                   payload_json, base_revision, timestamp
            FROM annotation_events
            WHERE document_id = ?
            ORDER BY id
            """,
            (document_id,),
        ).fetchall()
        state = load_state(conn, document_id)
    return {
        "document": dict(row) if row is not None else None,
        "events": [dict(event) for event in events],
        "state": state.model_dump(mode="json"),
        "pdf_sha256": _pdf_sha256(documents_dir / f"{document_id}.pdf"),
        "part_exists": (documents_dir / f".{document_id}.part").exists(),
    }


def test_import_new_package_verifies_database_events_state_and_pdf(tmp_path: Path):
    zip_path = make_valid_package(tmp_path / "package", revision=2)
    package = validate_package(zip_path, tmp_path / "unpacked")
    db_path = tmp_path / "annotations.db"
    documents_dir = tmp_path / "documents"

    report = import_package(package, db_path, documents_dir)

    assert isinstance(report, ImportReport)
    assert report.status == "imported"
    assert report.document_id == "doc1"
    assert report.revision == 2
    assert report.counts == package.manifest["counts"]
    assert report.detail is None

    snapshot = _snapshot(db_path, documents_dir, "doc1")
    document = snapshot["document"]
    assert document is not None
    assert document["filename"] == "paper.pdf"
    assert document["title"] == "Paper"
    assert document["sha256"] == package.document["sha256"]
    assert document["page_count"] == 1
    assert document["revision"] == 2
    assert [event["event_id"] for event in snapshot["events"]] == ["e1", "e2"]
    assert snapshot["state"] == package.state.model_dump(mode="json")
    assert snapshot["pdf_sha256"] == package.document["sha256"]
    assert validate_pdf_path(documents_dir / "doc1.pdf") == 1
    assert not (documents_dir / ".doc1.part").exists()
    assert sorted(entry.name for entry in documents_dir.iterdir()) == ["doc1.pdf"]


def test_import_new_package_then_skip_identical(tmp_path: Path):
    zip_path = make_valid_package(tmp_path / "package", revision=1)
    package = validate_package(zip_path, tmp_path / "unpacked")
    db_path = tmp_path / "annotations.db"
    documents_dir = tmp_path / "documents"

    first = import_package(package, db_path, documents_dir)
    assert first.status == "imported"
    assert first.revision == 1
    before = _snapshot(db_path, documents_dir, "doc1")

    second = import_package(package, db_path, documents_dir)

    assert second.status == "skipped"
    assert second.document_id == "doc1"
    assert second.revision == 1
    assert second.counts == package.manifest["counts"]
    after = _snapshot(db_path, documents_dir, "doc1")
    assert after == before


def test_valid_conflict_returns_rejected_without_changing_existing_document(tmp_path: Path):
    zip_rev1 = make_valid_package(tmp_path / "rev1", revision=1)
    zip_rev2 = make_valid_package(tmp_path / "rev2", revision=2)
    package_rev1 = validate_package(zip_rev1, tmp_path / "unpacked1")
    package_rev2 = validate_package(zip_rev2, tmp_path / "unpacked2")
    db_path = tmp_path / "annotations.db"
    documents_dir = tmp_path / "documents"

    imported = import_package(package_rev1, db_path, documents_dir)
    assert imported.status == "imported"
    before = _snapshot(db_path, documents_dir, "doc1")

    rejected = import_package(package_rev2, db_path, documents_dir)

    assert rejected.status == "rejected"
    assert rejected.document_id == "doc1"
    assert rejected.detail
    after = _snapshot(db_path, documents_dir, "doc1")
    assert after == before
    assert after["document"]["revision"] == 1
    assert len(after["events"]) == 1
    assert after["pdf_sha256"] == package_rev1.document["sha256"]
    assert not (documents_dir / ".doc1.part").exists()


def test_event_id_conflict_with_other_document_rejects_whole_package(tmp_path: Path):
    zip_doc1 = make_valid_package(tmp_path / "doc1", revision=1)
    package_doc1 = validate_package(zip_doc1, tmp_path / "unpacked1")
    db_path = tmp_path / "annotations.db"
    documents_dir = tmp_path / "documents"
    assert import_package(package_doc1, db_path, documents_dir).status == "imported"
    before_doc1 = _snapshot(db_path, documents_dir, "doc1")

    zip_doc2 = _make_package(
        tmp_path / "doc2",
        document_id="doc2",
        events=[_region_event(document_id="doc2", event_id="e1")],
    )
    package_doc2 = validate_package(zip_doc2, tmp_path / "unpacked2")

    rejected = import_package(package_doc2, db_path, documents_dir)

    assert rejected.status == "rejected"
    assert rejected.document_id == "doc2"
    assert rejected.detail
    assert "e1" in rejected.detail or "event_id_conflict" in rejected.detail
    assert _snapshot(db_path, documents_dir, "doc1") == before_doc1
    doc2 = _snapshot(db_path, documents_dir, "doc2")
    assert doc2["document"] is None
    assert doc2["events"] == []
    assert doc2["pdf_sha256"] is None
    assert not (documents_dir / "doc2.pdf").exists()
    assert not (documents_dir / ".doc2.part").exists()


def test_pdf_install_failure_rolls_back_without_partial_rows_or_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    zip_path = make_valid_package(tmp_path / "package", revision=1)
    package = validate_package(zip_path, tmp_path / "unpacked")
    db_path = tmp_path / "annotations.db"
    documents_dir = tmp_path / "documents"

    def fail_validate(_path: Path) -> int:
        raise InvalidPDFError("invalid PDF")

    monkeypatch.setattr(package_import, "validate_pdf_path", fail_validate)

    report = import_package(package, db_path, documents_dir)

    assert report.status == "rejected"
    assert report.detail
    snapshot = _snapshot(db_path, documents_dir, "doc1")
    assert snapshot["document"] is None
    assert snapshot["events"] == []
    assert snapshot["pdf_sha256"] is None
    assert not (documents_dir / "doc1.pdf").exists()
    assert not (documents_dir / ".doc1.part").exists()
    if documents_dir.exists():
        assert list(documents_dir.iterdir()) == []


def test_missing_source_pdf_rolls_back_without_partial_state(tmp_path: Path):
    zip_path = make_valid_package(tmp_path / "package", revision=1)
    package = validate_package(zip_path, tmp_path / "unpacked")
    db_path = tmp_path / "annotations.db"
    documents_dir = tmp_path / "documents"
    broken = package.__class__(
        root=package.root,
        manifest=package.manifest,
        state=package.state,
        document=package.document,
        events=package.events,
        pdf_path=tmp_path / "missing.pdf",
        content_sha256=package.content_sha256,
    )

    report = import_package(broken, db_path, documents_dir)

    assert report.status == "rejected"
    snapshot = _snapshot(db_path, documents_dir, "doc1")
    assert snapshot["document"] is None
    assert snapshot["events"] == []
    assert snapshot["pdf_sha256"] is None
    assert not (documents_dir / "doc1.pdf").exists()
    assert not (documents_dir / ".doc1.part").exists()


def test_database_commit_failure_rolls_back_and_removes_installed_pdf(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    zip_path = make_valid_package(tmp_path / "package", revision=1)
    package = validate_package(zip_path, tmp_path / "unpacked")
    db_path = tmp_path / "annotations.db"
    documents_dir = tmp_path / "documents"
    real_open_db = open_db

    class FailingCommitConnection:
        def __init__(self, connection: sqlite3.Connection) -> None:
            self._connection = connection

        def __getattr__(self, name: str) -> Any:
            return getattr(self._connection, name)

        def commit(self) -> None:
            raise sqlite3.OperationalError("simulated commit failure")

    monkeypatch.setattr(
        package_import,
        "open_db",
        lambda path: FailingCommitConnection(real_open_db(path)),
    )

    report = import_package(package, db_path, documents_dir)

    monkeypatch.setattr(package_import, "open_db", real_open_db)
    assert report.status == "rejected"
    assert report.detail
    snapshot = _snapshot(db_path, documents_dir, "doc1")
    assert snapshot["document"] is None
    assert snapshot["events"] == []
    assert snapshot["pdf_sha256"] is None
    assert not (documents_dir / "doc1.pdf").exists()
    assert not (documents_dir / ".doc1.part").exists()


def test_validate_pdf_path_rejects_invalid_pdf(tmp_path: Path):
    bad = tmp_path / "bad.pdf"
    bad.write_bytes(b"not a pdf")
    with pytest.raises(InvalidPDFError):
        validate_pdf_path(bad)


@pytest.fixture
def api_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    db_path = tmp_path / "annotations.db"
    documents_dir = tmp_path / "documents"
    api_tmp = tmp_path / "api_tmp"
    monkeypatch.setattr(documents, "get_db_path", lambda: db_path)
    monkeypatch.setattr(documents, "get_documents_dir", lambda: documents_dir)
    monkeypatch.setattr(annotations, "get_db_path", lambda: db_path)
    monkeypatch.setattr(_compat, "RESULT_CACHE", {})
    monkeypatch.delenv("RLPE_API_KEY", raising=False)
    monkeypatch.setenv("RLPE_API_TEST_TMP", str(api_tmp))
    app = FastAPI()
    app.add_middleware(security._UploadSizeLimitMiddleware)
    app.include_router(annotations.router)
    return TestClient(app), db_path, documents_dir, api_tmp


def _post_import(client: TestClient, content: bytes, filename: str = "package.zip", **kwargs: Any):
    return client.post(
        "/annotations/import",
        files={"file": (filename, content, "application/zip")},
        **kwargs,
    )


def test_import_api_imports_skips_conflicts_and_cleans_temp_dirs(api_env, tmp_path: Path):
    client, db_path, documents_dir, api_tmp = api_env
    zip_rev1 = make_valid_package(tmp_path / "api_rev1", revision=1)
    zip_rev2 = make_valid_package(tmp_path / "api_rev2", revision=2)
    bytes_rev1 = zip_rev1.read_bytes()
    bytes_rev2 = zip_rev2.read_bytes()

    first = _post_import(client, bytes_rev1)
    assert first.status_code == 200, first.text
    first_payload = first.json()
    assert first_payload["status"] == "imported"
    assert first_payload["document_id"] == "doc1"
    assert first_payload["revision"] == 1
    assert first_payload["counts"] == {
        "specimen_cards": 0,
        "evidence": 0,
        "geo_contexts": 0,
        "regions": 1,
        "text_anchors": 0,
    }
    installed = _snapshot(db_path, documents_dir, "doc1")
    assert installed["document"]["revision"] == 1
    assert len(installed["events"]) == 1
    assert installed["pdf_sha256"] is not None
    assert not api_tmp.exists() or list(api_tmp.iterdir()) == []

    second = _post_import(client, bytes_rev1)
    assert second.status_code == 200, second.text
    assert second.json()["status"] == "skipped"
    assert _snapshot(db_path, documents_dir, "doc1") == installed
    assert not api_tmp.exists() or list(api_tmp.iterdir()) == []

    conflict = _post_import(client, bytes_rev2)
    assert conflict.status_code == 409, conflict.text
    conflict_payload = conflict.json()
    assert conflict_payload["status"] == "rejected"
    assert conflict_payload["detail"]
    assert _snapshot(db_path, documents_dir, "doc1") == installed
    assert not api_tmp.exists() or list(api_tmp.iterdir()) == []


def test_import_api_rejects_corrupt_package_without_residue(api_env, tmp_path: Path):
    client, db_path, documents_dir, api_tmp = api_env

    response = _post_import(client, b"this is not a zip archive")

    assert response.status_code == 400, response.text
    detail = response.json()["detail"]
    assert "invalid_zip" in detail
    assert _snapshot(db_path, documents_dir, "doc1")["document"] is None
    assert docs_rows(db_path) == []
    assert not documents_dir.exists() or list(documents_dir.iterdir()) == []
    assert not api_tmp.exists() or list(api_tmp.iterdir()) == []


def docs_rows(db_path: Path) -> list[dict[str, Any]]:
    with closing(open_db(db_path)) as conn:
        return [dict(row) for row in conn.execute("SELECT * FROM documents").fetchall()]


def test_import_api_requires_api_key_when_configured(
    api_env, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    client, db_path, documents_dir, _ = api_env
    zip_rev1 = make_valid_package(tmp_path / "api_key_pkg", revision=1)
    content = zip_rev1.read_bytes()
    monkeypatch.setenv("RLPE_API_KEY", "secret")

    missing = _post_import(client, content)
    assert missing.status_code == 403

    wrong = _post_import(client, content, headers={"X-API-Key": "wrong"})
    assert wrong.status_code == 403

    valid = _post_import(client, content, headers={"X-API-Key": "secret"})
    assert valid.status_code == 200, valid.text
    assert valid.json()["status"] == "imported"
    assert _snapshot(db_path, documents_dir, "doc1")["document"]["revision"] == 1
