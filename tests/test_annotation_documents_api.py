from __future__ import annotations

import asyncio
import base64
import io
import os
import threading
from contextlib import closing
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
pytest.importorskip("pydantic")
pytest.importorskip("pymupdf")

from fastapi import FastAPI, HTTPException, UploadFile  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from rlpe._ocr.tokens import OCRToken  # noqa: E402
from rlpe.annotation import documents  # noqa: E402
from rlpe.annotation.db import open_db  # noqa: E402
from rlpe.api import _compat, security  # noqa: E402
from rlpe.api.routers import annotations, jobs  # noqa: E402

PDF_FIXTURE = Path("data/pdfs/feng2007.pdf")


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    db_path = tmp_path / "annotations.db"
    documents_dir = tmp_path / "documents"
    monkeypatch.setattr(documents, "get_db_path", lambda: db_path)
    monkeypatch.setattr(annotations, "get_db_path", lambda: db_path)
    monkeypatch.setattr(documents, "get_documents_dir", lambda: documents_dir)
    monkeypatch.setattr(_compat, "RESULT_CACHE", {})

    app = FastAPI()
    app.add_middleware(security._UploadSizeLimitMiddleware)
    app.include_router(annotations.router)
    app.include_router(jobs.router)
    return TestClient(app)


def upload_pdf(client: TestClient, content: bytes, filename: str = "paper.pdf"):
    return client.post(
        "/annotations/documents",
        files={"file": (filename, content, "application/pdf")},
    )


def upload_pdf_ok(client: TestClient, content: bytes, filename: str = "paper.pdf") -> str:
    response = upload_pdf(client, content, filename)
    assert response.status_code == 200, response.text
    return response.json()["document_id"]


def image_only_pdf_bytes() -> bytes:
    import pymupdf

    doc = pymupdf.open()
    page = doc.new_page(width=200, height=200)
    pixmap = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 200, 200), False)
    pixmap.clear_with(255)
    page.insert_image(page.rect, stream=pixmap.tobytes("png"))
    try:
        return doc.tobytes()
    finally:
        doc.close()


def test_production_app_registers_annotation_document_routes() -> None:
    from rlpe.api.app import app

    expected_paths = {
        "/annotations/documents",
        "/annotations/documents/{document_id}/pages/{page_no}",
        "/annotations/documents/{document_id}/file",
    }
    assert expected_paths.issubset({route.path for route in app.routes})

    sandbox = Path(os.environ["RLPE_API_TEST_TMP"]).resolve()
    assert _compat.WORK_DIR.resolve().is_relative_to(sandbox)


def test_upload_pdf_does_not_create_job(client: TestClient) -> None:
    pdf = PDF_FIXTURE
    response = client.post(
        "/annotations/documents",
        files={"file": (pdf.name, pdf.read_bytes(), "application/pdf")},
    )

    assert response.status_code == 200
    assert response.json()["document_id"]
    assert client.get("/jobs").json() == []


def test_upload_returns_pdf_title_instead_of_uuid_filename(client: TestClient) -> None:
    import pymupdf

    doc = pymupdf.open()
    page = doc.new_page(width=300, height=300)
    page.insert_text((72, 72), "Ignored heading", fontsize=12)
    doc.set_metadata({"title": "A Real Paper Title"})
    content = doc.tobytes()
    doc.close()

    response = upload_pdf(client, content, filename="r_5c0551a7-aab2-41d5-ab35-d1a48913fe41.pdf")
    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["title"] == "A Real Paper Title"
    assert payload["filename"] == "r_5c0551a7-aab2-41d5-ab35-d1a48913fe41.pdf"


def test_document_state_returns_persisted_title_and_filename(client: TestClient) -> None:
    response = upload_pdf(client, PDF_FIXTURE.read_bytes(), filename="paper.pdf")
    assert response.status_code == 200, response.text
    uploaded = response.json()

    state = client.get(f"/annotations/documents/{uploaded['document_id']}")
    assert state.status_code == 200, state.text
    payload = state.json()
    assert payload["title"] == uploaded["title"]
    assert payload["filename"] == "paper.pdf"


def test_document_state_backfills_title_for_legacy_rows(client: TestClient) -> None:
    response = upload_pdf(client, PDF_FIXTURE.read_bytes(), filename="legacy.pdf")
    assert response.status_code == 200, response.text
    uploaded = response.json()
    conn = open_db(documents.get_db_path())
    try:
        conn.execute("UPDATE documents SET title = ? WHERE id = ?", ("", uploaded["document_id"]))
        conn.commit()
    finally:
        conn.close()

    state = client.get(f"/annotations/documents/{uploaded['document_id']}")
    assert state.status_code == 200, state.text
    assert state.json()["title"] == uploaded["title"]
    conn = open_db(documents.get_db_path())
    try:
        stored = conn.execute(
            "SELECT title FROM documents WHERE id = ?", (uploaded["document_id"],)
        ).fetchone()
        assert stored["title"] == uploaded["title"]
    finally:
        conn.close()


def test_upload_persists_title_atomically_without_followup_update(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(*args, **kwargs):
        raise AssertionError("set_document_title must not be called during upload")

    monkeypatch.setattr(documents, "set_document_title", fail)
    monkeypatch.setattr(annotations, "set_document_title", fail, raising=False)

    response = upload_pdf(client, PDF_FIXTURE.read_bytes(), filename="paper.pdf")

    assert response.status_code == 200, response.text
    payload = response.json()
    conn = open_db(documents.get_db_path())
    try:
        row = conn.execute(
            "SELECT title FROM documents WHERE id = ?", (payload["document_id"],)
        ).fetchone()
    finally:
        conn.close()
    assert row["title"] == payload["title"]


def test_open_db_migrates_legacy_title_column_concurrently(tmp_path: Path) -> None:
    import sqlite3
    import threading

    path = tmp_path / "legacy.db"
    legacy = sqlite3.connect(path)
    try:
        legacy.executescript(
            """
            CREATE TABLE documents (
                id TEXT PRIMARY KEY,
                filename TEXT NOT NULL,
                sha256 TEXT NOT NULL,
                page_count INTEGER NOT NULL,
                revision INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            """
        )
        legacy.commit()
    finally:
        legacy.close()

    barrier = threading.Barrier(8)
    errors: list[BaseException] = []

    def open_once() -> None:
        try:
            barrier.wait(timeout=5)
            conn = open_db(path)
            try:
                columns = {row["name"] for row in conn.execute("PRAGMA table_info(documents)")}
                assert "title" in columns
            finally:
                conn.close()
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=open_once) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)

    assert all(not thread.is_alive() for thread in threads)
    assert errors == []


def test_invalid_pdf_returns_400(client: TestClient, tmp_path: Path) -> None:
    pdf = tmp_path / "invalid.pdf"
    pdf.write_bytes(b"%PDF-1.4\nminimal")

    response = client.post(
        "/annotations/documents",
        files={"file": (pdf.name, pdf.read_bytes(), "application/pdf")},
    )

    assert response.status_code == 400
    conn = open_db(documents.get_db_path())
    try:
        assert conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0] == 0
    finally:
        conn.close()
    assert list(documents.get_documents_dir().glob("*.pdf")) == []


def test_non_pdf_extension_returns_400(client: TestClient) -> None:
    response = upload_pdf(client, b"not a pdf", filename="paper.txt")

    assert response.status_code == 400
    assert response.json()["detail"] == "only PDF is supported"


def test_annotation_upload_middleware_rejects_oversized_request(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[object] = []

    async def unexpected_store(file: UploadFile) -> str:
        calls.append(file)
        return "unexpected"

    monkeypatch.setattr(annotations, "store_pdf_without_pipeline", unexpected_store)
    monkeypatch.setattr(_compat, "MAX_UPLOAD_SIZE_MB", 1)

    response = upload_pdf(client, b"x" * (2 * 1024 * 1024))

    assert response.status_code == 413
    assert response.json()["detail"] == "File exceeds 1 MB limit."
    assert calls == []
    assert list(documents.get_documents_dir().glob("*")) == []


def test_store_pdf_enforces_size_limit_and_cleans_partial_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    documents_dir = tmp_path / "documents"
    monkeypatch.setattr(documents, "get_documents_dir", lambda: documents_dir)
    monkeypatch.setattr(_compat, "MAX_UPLOAD_SIZE_MB", 1)
    upload = UploadFile(
        file=io.BytesIO(b"x" * (1024 * 1024 + 1)),
        filename="large.pdf",
    )

    with pytest.raises(HTTPException) as exc_info:
        asyncio.run(documents.store_pdf_without_pipeline(upload))

    assert exc_info.value.status_code == 413
    assert exc_info.value.detail == "File exceeds 1 MB limit."
    assert list(documents_dir.iterdir()) == []


def test_page_payload_contains_png_dimensions_and_word_spans(client: TestClient) -> None:
    document_id = upload_pdf_ok(client, PDF_FIXTURE.read_bytes())

    response = client.get(f"/annotations/documents/{document_id}/pages/1")

    assert response.status_code == 200
    payload = response.json()
    assert {
        "document_id",
        "page_no",
        "width",
        "height",
        "rotation",
        "image_url",
        "text_spans",
        "ocr_spans",
        "text_layer_status",
    }.issubset(payload)
    assert payload["document_id"] == document_id
    assert payload["page_no"] == 1
    assert payload["width"] > 0
    assert payload["height"] > 0
    assert payload["rotation"] == 0
    assert payload["image_url"].startswith("data:image/png;base64,")
    assert base64.b64decode(payload["image_url"].split(",", 1)[1]).startswith(b"\x89PNG\r\n\x1a\n")
    assert payload["text_spans"]
    assert all(
        isinstance(span["text"], str) and len(span["bbox"]) == 4 for span in payload["text_spans"]
    )
    assert payload["ocr_spans"] == []
    assert payload["text_layer_status"] == "text"


def test_scanned_page_ocr_backend_uses_isolated_mode() -> None:
    documents.get_ocr_backend.cache_clear()
    try:
        backend = documents.get_ocr_backend()
        assert backend.isolated is True
        assert backend.use_gpu is False
    finally:
        documents.get_ocr_backend.cache_clear()


def test_scanned_page_uses_existing_ocr_backend(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[object] = []

    class FakeOCRBackend:
        def recognize(self, image):
            calls.append(image)
            return [OCRToken(text="SCANNED", confidence=0.9, bbox=(1, 2, 30, 20))]

    fake = FakeOCRBackend()
    monkeypatch.setattr(documents, "get_ocr_backend", lambda: fake, raising=False)
    document_id = upload_pdf_ok(client, image_only_pdf_bytes())

    response = client.get(f"/annotations/documents/{document_id}/pages/1")

    assert response.status_code == 200
    payload = response.json()
    assert payload["text_spans"] == []
    assert payload["text_layer_status"] == "ocr"
    assert payload["ocr_spans"][0]["text"] == "SCANNED"
    assert payload["ocr_spans"][0]["bbox"] == [1, 2, 31, 22]
    assert len(calls) == 1


def test_file_endpoint_streams_original_pdf(client: TestClient) -> None:
    pdf_bytes = PDF_FIXTURE.read_bytes()
    document_id = upload_pdf_ok(client, pdf_bytes)

    response = client.get(f"/annotations/documents/{document_id}/file")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("application/pdf")
    assert response.content == pdf_bytes


def test_missing_document_and_page_return_404(client: TestClient) -> None:
    assert client.get("/annotations/documents/missing/file").status_code == 404
    assert client.get("/annotations/documents/missing/pages/1").status_code == 404

    document_id = upload_pdf_ok(client, PDF_FIXTURE.read_bytes())
    assert client.get(f"/annotations/documents/{document_id}/pages/9999").status_code == 404


def test_upload_middleware_allows_multipart_overhead_for_exact_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from fastapi import FastAPI, File, UploadFile

    app = FastAPI()
    app.add_middleware(security._UploadSizeLimitMiddleware)

    @app.post("/annotations/documents")
    async def probe(file: UploadFile = File(...)) -> dict[str, int]:
        content = await file.read()
        return {"size": len(content)}

    monkeypatch.setattr(_compat, "MAX_UPLOAD_SIZE_MB", 1)
    content = b"x" * (1024 * 1024)

    response = TestClient(app).post(
        "/annotations/documents",
        files={"file": ("paper.pdf", content, "application/pdf")},
    )

    assert response.status_code == 200, response.text
    assert response.json()["size"] == len(content)


def test_annotation_upload_accepts_pdf_at_exact_size_limit(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(_compat, "MAX_UPLOAD_SIZE_MB", 2)
    pdf = PDF_FIXTURE.read_bytes()
    target = 2 * 1024 * 1024
    assert len(pdf) <= target
    padded = pdf + b"\n%" + b"x" * (target - len(pdf) - 2)

    response = upload_pdf(client, padded, filename="exact.pdf")

    assert response.status_code == 200, response.text
    assert response.json()["document_id"]


def test_jobs_upload_accepts_file_at_exact_size_limit(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import threading

    monkeypatch.setattr(_compat, "MAX_UPLOAD_SIZE_MB", 1)
    monkeypatch.setattr(_compat, "UPLOAD_DIR", tmp_path / "uploads")
    (tmp_path / "uploads").mkdir()
    monkeypatch.setattr(_compat, "RESULT_LOCK", threading.Lock())
    monkeypatch.setattr(_compat, "RESULT_CACHE", {})
    monkeypatch.setattr(_compat, "_run_job", lambda *args, **kwargs: None)

    response = client.post(
        "/jobs/upload",
        files={"file": ("exact.pdf", b"x" * (1024 * 1024), "application/pdf")},
    )

    assert response.status_code == 200, response.text
    assert response.json()["job_id"]


def test_cancelled_upload_does_not_leave_database_row_without_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "annotations.db"
    documents_dir = tmp_path / "documents"
    monkeypatch.setattr(documents, "get_db_path", lambda: db_path)
    monkeypatch.setattr(documents, "get_documents_dir", lambda: documents_dir)

    real_open_db = documents.open_db
    db_started = threading.Event()
    insert_committed = threading.Event()
    release_db = threading.Event()
    db_calls = []

    def blocked_open_db(path):
        db_calls.append(path)
        is_finalize = len(db_calls) == 1
        if is_finalize:
            db_started.set()
            if not release_db.wait(timeout=5):
                raise RuntimeError("timed out waiting to release database insert")
        conn = real_open_db(path)
        if is_finalize:
            conn.set_trace_callback(
                lambda statement: insert_committed.set()
                if statement.strip().upper() == "COMMIT"
                else None
            )
        return conn

    monkeypatch.setattr(documents, "open_db", blocked_open_db)
    upload = UploadFile(
        file=io.BytesIO(PDF_FIXTURE.read_bytes()),
        filename="cancel.pdf",
    )

    async def scenario() -> None:
        task = asyncio.create_task(documents.store_pdf_without_pipeline(upload))
        assert await asyncio.to_thread(db_started.wait, 5)

        task.cancel()
        await asyncio.sleep(0)
        task.cancel()
        await asyncio.sleep(0)
        release_db.set()
        assert await asyncio.to_thread(insert_committed.wait, 5)
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(scenario())

    assert list(documents_dir.iterdir()) == []
    with closing(open_db(db_path)) as conn:
        assert conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0] == 0


def test_cancelled_upload_waits_for_thread_when_finalize_task_is_also_cancelled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "annotations.db"
    documents_dir = tmp_path / "documents"
    monkeypatch.setattr(documents, "get_db_path", lambda: db_path)
    monkeypatch.setattr(documents, "get_documents_dir", lambda: documents_dir)

    real_create_task = asyncio.create_task
    real_open_db = documents.open_db
    finalize_tasks = []
    db_started = threading.Event()
    insert_committed = threading.Event()
    release_db = threading.Event()
    db_calls = []

    def tracked_create_task(coro, *args, **kwargs):
        task = real_create_task(coro, *args, **kwargs)
        finalize_tasks.append(task)
        return task

    def blocked_open_db(path):
        db_calls.append(path)
        is_finalize = len(db_calls) == 1
        if is_finalize:
            db_started.set()
            if not release_db.wait(timeout=5):
                raise RuntimeError("timed out waiting to release database insert")
        conn = real_open_db(path)
        if is_finalize:
            conn.set_trace_callback(
                lambda statement: insert_committed.set()
                if statement.strip().upper() == "COMMIT"
                else None
            )
        return conn

    monkeypatch.setattr(documents.asyncio, "create_task", tracked_create_task)
    monkeypatch.setattr(documents, "open_db", blocked_open_db)
    upload = UploadFile(
        file=io.BytesIO(PDF_FIXTURE.read_bytes()),
        filename="double-cancel.pdf",
    )

    async def scenario() -> None:
        task = real_create_task(documents.store_pdf_without_pipeline(upload))
        assert await asyncio.to_thread(db_started.wait, 5)
        assert len(finalize_tasks) == 1
        finalize_task = finalize_tasks[0]

        task.cancel()
        finalize_task.cancel()
        for _ in range(10):
            await asyncio.sleep(0)
        release_db.set()
        assert await asyncio.to_thread(insert_committed.wait, 5)
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(scenario())

    assert list(documents_dir.iterdir()) == []
    with closing(open_db(db_path)) as conn:
        assert conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0] == 0
