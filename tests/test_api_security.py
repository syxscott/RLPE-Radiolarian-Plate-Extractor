"""Regression tests for upload envelope limits at the API boundary."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
httpx = pytest.importorskip("httpx")
pytest.importorskip("pydantic")
pytest.importorskip("pymupdf")

from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from rlpe.annotation import documents  # noqa: E402
from rlpe.api import _compat, security  # noqa: E402
from rlpe.api.routers import annotations, jobs  # noqa: E402

_MIB = 1024 * 1024
_BOUNDARY = "rlpe-upload-boundary"


def _pdf_with_exact_size(size: int) -> bytes:
    import pymupdf

    doc = pymupdf.open()
    page = doc.new_page(width=200, height=200)
    page.insert_text((72, 72), "Upload boundary regression")
    try:
        content = doc.tobytes()
    finally:
        doc.close()

    # Keep the PDF syntactically valid while padding a comment before %%EOF.
    eof = content.rfind(b"%%EOF")
    assert eof >= 0 and len(content) + 3 <= size
    padding = size - len(content)
    return content[:eof] + b"% " + b"x" * (padding - 3) + b"\n" + content[eof:]


def _multipart_body(content: bytes, filename: str = "boundary.pdf") -> bytes:
    return (
        (
            f"--{_BOUNDARY}\r\n"
            f'Content-Disposition: form-data; name="file"; filename="{filename}"\r\n'
            "Content-Type: application/pdf\r\n\r\n"
        ).encode("ascii")
        + content
        + f"\r\n--{_BOUNDARY}--\r\n".encode("ascii")
    )


def _post_pdf(
    client: TestClient,
    route: str,
    content: bytes,
    *,
    chunked: bool,
    filename: str = "boundary.pdf",
):
    if not chunked:
        return client.post(
            route,
            files={"file": (filename, content, "application/pdf")},
        )
    body = _multipart_body(content, filename)
    midpoint = len(body) // 2
    return client.post(
        route,
        content=iter((body[:midpoint], body[midpoint:])),
        headers={"Content-Type": f"multipart/form-data; boundary={_BOUNDARY}"},
    )


@pytest.fixture
def upload_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    uploads = tmp_path / "uploads"
    work = tmp_path / "work"
    document_dir = tmp_path / "documents"
    for directory in (uploads, work, document_dir):
        directory.mkdir()

    monkeypatch.setattr(_compat, "MAX_UPLOAD_SIZE_MB", 1)
    monkeypatch.setattr(_compat, "UPLOAD_DIR", uploads)
    monkeypatch.setattr(_compat, "WORK_DIR", work)
    monkeypatch.setattr(_compat, "RESULT_CACHE", {})
    monkeypatch.setattr(_compat, "_run_job", lambda *args, **kwargs: None)
    monkeypatch.setattr(documents, "get_db_path", lambda: tmp_path / "annotations.db")
    monkeypatch.setattr(documents, "get_documents_dir", lambda: document_dir)
    monkeypatch.setattr(annotations, "get_db_path", lambda: tmp_path / "annotations.db")

    app = FastAPI()
    app.add_middleware(security._UploadSizeLimitMiddleware)
    app.include_router(jobs.router)
    app.include_router(annotations.router)
    return TestClient(app)


@pytest.mark.parametrize("route", ["/jobs/upload", "/annotations/documents"])
@pytest.mark.parametrize("chunked", [False, True], ids=["content-length", "chunked"])
def test_pdf_exactly_at_file_limit_is_accepted(upload_client, route: str, chunked: bool) -> None:
    response = _post_pdf(upload_client, route, _pdf_with_exact_size(_MIB), chunked=chunked)

    assert response.status_code == 200, response.text
    if route == "/jobs/upload":
        stored = list(_compat.UPLOAD_DIR.glob("*.pdf"))
    else:
        stored = list(documents.get_documents_dir().glob("*.pdf"))
    assert len(stored) == 1
    assert stored[0].stat().st_size == _MIB


@pytest.mark.parametrize("route", ["/jobs/upload", "/annotations/documents"])
@pytest.mark.parametrize("chunked", [False, True], ids=["content-length", "chunked"])
def test_pdf_one_byte_over_file_limit_is_still_rejected(
    upload_client, route: str, chunked: bool
) -> None:
    response = _post_pdf(upload_client, route, _pdf_with_exact_size(_MIB + 1), chunked=chunked)

    assert response.status_code == 413, response.text
    assert response.json()["detail"] == "File exceeds 1 MB limit."
    if route == "/jobs/upload":
        assert list(_compat.UPLOAD_DIR.iterdir()) == []
    else:
        assert list(documents.get_documents_dir().iterdir()) == []


@pytest.mark.parametrize("route", ["/jobs/upload", "/annotations/documents"])
def test_pdf_at_limit_with_long_filename_is_accepted(upload_client, route: str) -> None:
    filename = "x" * 200 + ".pdf"

    response = _post_pdf(
        upload_client, route, _pdf_with_exact_size(_MIB), chunked=True, filename=filename
    )

    assert response.status_code == 200, response.text


@pytest.mark.parametrize("route", ["/jobs/upload", "/annotations/documents"])
def test_overlong_filename_is_metadata_error_not_file_size_error(upload_client, route: str) -> None:
    response = _post_pdf(
        upload_client,
        route,
        _pdf_with_exact_size(_MIB),
        chunked=False,
        filename="x" * (70 * 1024) + ".pdf",
    )

    assert response.status_code == 400, response.text
    assert "filename" in response.json()["detail"].lower()
    assert "File exceeds" not in response.json()["detail"]
    assert list(_compat.UPLOAD_DIR.iterdir()) == []
    assert list(documents.get_documents_dir().iterdir()) == []


def test_multipart_envelope_allowance_remains_bounded(upload_client) -> None:
    # The file is small; an oversized form field is a metadata error, not a file-size error.
    body = (
        f"--{_BOUNDARY}\r\n"
        'Content-Disposition: form-data; name="file"; filename="boundary.pdf"\r\n'
        "Content-Type: application/pdf\r\n\r\n"
    ).encode("ascii") + b"%PDF-1.4\n"
    body += (
        (f'\r\n--{_BOUNDARY}\r\nContent-Disposition: form-data; name="options"\r\n\r\n').encode(
            "ascii"
        )
        + b"x" * (2 * _MIB)
        + f"\r\n--{_BOUNDARY}--\r\n".encode("ascii")
    )

    response = upload_client.post(
        "/jobs/upload",
        content=body,
        headers={"Content-Type": f"multipart/form-data; boundary={_BOUNDARY}"},
    )

    assert response.status_code == 400, response.text
    assert "form field" in response.json()["detail"].lower()
    assert list(_compat.UPLOAD_DIR.iterdir()) == []


async def _probe_non_multipart_limit(
    path: str, content_type: str, body: bytes, *, chunk_size: int = 64 * 1024
) -> tuple[int | None, int]:
    messages = []
    received_bytes = 0
    offset = 0

    async def downstream(scope, receive, send):
        while True:
            message = await receive()
            if message["type"] == "http.disconnect" or not message.get("more_body", False):
                break
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"ok"})

    async def receive():
        nonlocal received_bytes, offset
        if offset >= len(body):
            return {"type": "http.disconnect"}
        chunk = body[offset : offset + chunk_size]
        offset += len(chunk)
        received_bytes += len(chunk)
        return {
            "type": "http.request",
            "body": chunk,
            "more_body": offset < len(body),
        }

    async def send(message):
        messages.append(message)

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": path,
        "raw_path": path.encode("ascii"),
        "query_string": b"",
        "root_path": "",
        "headers": [
            (b"content-type", content_type.encode("ascii")),
            (b"content-length", str(len(body)).encode("ascii")),
        ],
        "client": ("127.0.0.1", 12345),
        "server": ("testserver", 80),
    }
    try:
        await security._UploadSizeLimitMiddleware(downstream)(scope, receive, send)
    except security._RequestBodyTooLarge:
        pass
    status = next(
        (message["status"] for message in messages if message["type"] == "http.response.start"),
        None,
    )
    return status, received_bytes


@pytest.mark.parametrize(
    ("route", "content_type"),
    [
        ("/annotations/events", "application/json"),
        ("/jobs/upload", "application/x-www-form-urlencoded"),
    ],
)
def test_non_multipart_requests_over_limit_return_413(
    upload_client, route: str, content_type: str
) -> None:
    body = b"x" * (2 * _MIB)
    midpoint = len(body) // 2

    response = upload_client.post(
        route,
        content=iter((body[:midpoint], body[midpoint:])),
        headers={"Content-Type": content_type},
    )

    assert response.status_code == 413, response.text


@pytest.mark.parametrize(
    ("path", "content_type", "limit"),
    [
        ("/annotations/events", "application/json", _MIB),
        ("/jobs/upload", "application/x-www-form-urlencoded", _MIB + 64 * 1024),
    ],
    ids=["annotation-json", "upload-raw-envelope"],
)
def test_non_multipart_body_limit_bounds_underlying_receive(
    monkeypatch: pytest.MonkeyPatch, path: str, content_type: str, limit: int
) -> None:
    monkeypatch.setattr(_compat, "MAX_UPLOAD_SIZE_MB", 1)

    status, received_bytes = asyncio.run(
        _probe_non_multipart_limit(path, content_type, b"x" * (limit + 1))
    )

    assert status == 413
    assert received_bytes <= limit + 64 * 1024


@pytest.mark.parametrize(
    ("path", "content_type", "limit"),
    [
        ("/annotations/events", "application/json", _MIB),
        ("/jobs/upload", "application/x-www-form-urlencoded", _MIB + 64 * 1024),
    ],
    ids=["annotation-json", "upload-raw-envelope"],
)
def test_non_multipart_body_at_limit_reaches_downstream(
    monkeypatch: pytest.MonkeyPatch, path: str, content_type: str, limit: int
) -> None:
    monkeypatch.setattr(_compat, "MAX_UPLOAD_SIZE_MB", 1)

    status, received_bytes = asyncio.run(
        _probe_non_multipart_limit(path, content_type, b"x" * limit)
    )

    assert status == 200
    assert received_bytes == limit


def test_rlpe_export_body_limit_bounds_underlying_receive(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(_compat, "MAX_UPLOAD_SIZE_MB", 1)

    status, received_bytes = asyncio.run(
        _probe_non_multipart_limit(
            "/annotations/export/rlpe", "application/json", b"x" * (_MIB + 1)
        )
    )

    assert status == 413
    assert received_bytes <= _MIB + 64 * 1024


def test_annotation_events_multipart_header_does_not_bypass_body_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(_compat, "MAX_UPLOAD_SIZE_MB", 1)
    body = b"--rlpe-events--\r\n" + b"x" * _MIB

    status, received_bytes = asyncio.run(
        _probe_non_multipart_limit(
            "/annotations/events",
            "multipart/form-data; boundary=rlpe-events",
            body,
        )
    )

    assert status == 413
    assert received_bytes <= _MIB + 64 * 1024


@pytest.mark.parametrize("path", ["/jobs/upload", "/annotations/documents", "/annotations/import"])
def test_upload_epilogue_cannot_bypass_body_limit(
    monkeypatch: pytest.MonkeyPatch, path: str
) -> None:
    monkeypatch.setattr(_compat, "MAX_UPLOAD_SIZE_MB", 1)
    body = b"--rlpe-upload--\r\n" + b"x" * (2 * _MIB)

    status, received_bytes = asyncio.run(
        _probe_non_multipart_limit(
            path,
            "multipart/form-data; boundary=rlpe-upload",
            body,
        )
    )

    assert status == 413
    assert received_bytes <= _MIB + 128 * 1024


def test_import_upload_body_over_limit_is_rejected_before_buffering(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(_compat, "MAX_UPLOAD_SIZE_MB", 1)
    body = (
        (
            f"--{_BOUNDARY}\r\n"
            'Content-Disposition: form-data; name="file"; filename="package.zip"\r\n'
            "Content-Type: application/zip\r\n\r\n"
        ).encode("ascii")
        + b"x" * (2 * _MIB)
        + f"\r\n--{_BOUNDARY}--\r\n".encode("ascii")
    )

    status, received_bytes = asyncio.run(
        _probe_non_multipart_limit(
            "/annotations/import",
            f"multipart/form-data; boundary={_BOUNDARY}",
            body,
        )
    )

    assert status == 413
    assert received_bytes <= _MIB + 128 * 1024


@pytest.mark.parametrize("route", ["/jobs/upload", "/annotations/documents"])
def test_pdf_at_limit_with_large_options_and_many_empty_fields_is_accepted(
    upload_client, route: str
) -> None:
    options = "{}" + " " * (40 * 1024 - 2)
    fields = [
        ("file", ("boundary.pdf", _pdf_with_exact_size(_MIB), "application/pdf")),
        ("options", (None, options)),
    ]
    fields.extend((f"extra_{index}", (None, "")) for index in range(300))

    response = upload_client.post(route, files=fields)

    assert response.status_code == 200, response.text
