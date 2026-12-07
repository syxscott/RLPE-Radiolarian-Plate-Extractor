"""Regression coverage for the 2026-12-05 API audit fixes."""

from __future__ import annotations

import asyncio
import json
import sys
import threading
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
pytest.importorskip("pydantic")

from fastapi.testclient import TestClient  # noqa: E402
from pydantic import ValidationError  # noqa: E402


@pytest.fixture
def app_module(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    monkeypatch.setenv("RLPE_API_TEST_TMP", str(tmp_path / "api"))
    monkeypatch.setenv("RLPE_API_KEY", "unit-test-key")
    monkeypatch.setenv("RLPE_HOST", "127.0.0.1")
    for mod_name in list(sys.modules):
        if mod_name == "rlpe.api.app" or mod_name.startswith("rlpe.api."):
            sys.modules.pop(mod_name, None)
    import rlpe.api.app as app_mod

    return app_mod


@pytest.fixture
def client(app_module) -> TestClient:
    return TestClient(app_module.app, headers={"X-API-Key": "unit-test-key"})


def _seed_done_job(app_module, job_id: str = "job-1") -> None:
    app_module.RESULT_CACHE[job_id] = {
        "job_id": job_id,
        "status": "done",
        "detail": "finished",
        "created_at": "2026-12-05T00:00:00",
        "filename": "paper.pdf",
        "progress": 100,
        "result": [
            {
                "paper_id": "paper-1",
                "figure_id": "fig-1",
                "panel_id": "panel-1",
                "species": "Genus species",
                "confidence": 0.9,
                "metadata": {},
            }
        ],
    }


def test_fallback_get_does_not_deadlock_on_non_reentrant_lock(app_module) -> None:
    result: dict[str, object] = {}

    def call_get() -> None:
        result.update(app_module.get_llm_fallback("missing-job", _auth=None))

    worker = threading.Thread(target=call_get, daemon=True)
    worker.start()
    worker.join(timeout=1.0)
    assert not worker.is_alive(), "GET /jobs/{id}/llm-fallback deadlocked"
    assert result == {"status": "none", "job_id": "missing-job"}


@pytest.mark.parametrize(
    "path",
    [
        "/results",
        "/jobs/job-1/result",
        "/jobs/job-1/export.xlsx",
        "/system/llm-status",
    ],
)
def test_sensitive_read_endpoints_require_api_key(app_module, client, path: str) -> None:
    _seed_done_job(app_module)
    unauthenticated = TestClient(app_module.app)
    assert unauthenticated.get(path).status_code == 403


def test_sensitive_read_endpoints_accept_valid_api_key(app_module, client, monkeypatch) -> None:
    _seed_done_job(app_module)
    import rlpe.exporters.xlsx as xlsx
    import rlpe.llm_settings as llm_settings

    monkeypatch.setattr(
        llm_settings, "settings_path", lambda home=None: Path(app_module.WORK_DIR) / "missing.json"
    )
    monkeypatch.setattr(xlsx, "write_xlsx", lambda *args, **kwargs: b"test-xlsx")

    assert client.get("/results").status_code == 200
    assert client.get("/jobs/job-1/result").status_code == 200
    assert client.get("/jobs/job-1/export.xlsx").status_code == 200
    assert client.get("/system/llm-status").status_code == 200


def test_health_and_system_info_remain_public(app_module) -> None:
    unauthenticated = TestClient(app_module.app)
    assert unauthenticated.get("/health").status_code == 200
    assert unauthenticated.get("/system/info").status_code == 200


def test_chunked_multipart_upload_is_aborted_before_full_body_is_consumed(app_module) -> None:
    boundary = "audit-boundary"
    payload = b"%PDF-1.4\n" + b"x" * (3 * 1024 * 1024)
    body = (
        (
            f"--{boundary}\r\n"
            'Content-Disposition: form-data; name="file"; filename="large.pdf"\r\n'
            "Content-Type: application/pdf\r\n\r\n"
        ).encode()
        + payload
        + f"\r\n--{boundary}--\r\n".encode()
    )
    chunks = [body[i : i + 64 * 1024] for i in range(0, len(body), 64 * 1024)]
    served_bytes = 0
    app_module.MAX_UPLOAD_SIZE_MB = 1

    scope = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.3"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": "/jobs/upload",
        "raw_path": b"/jobs/upload",
        "query_string": b"",
        "root_path": "",
        "headers": [
            (b"content-type", f"multipart/form-data; boundary={boundary}".encode()),
            (b"x-api-key", b"unit-test-key"),
        ],
        "client": ("127.0.0.1", 12345),
        "server": ("testserver", 80),
    }

    async def receive():
        nonlocal served_bytes
        if chunks:
            chunk = chunks.pop(0)
            served_bytes += len(chunk)
            return {"type": "http.request", "body": chunk, "more_body": bool(chunks)}
        return {"type": "http.disconnect"}

    messages: list[dict] = []

    async def capture(message):
        messages.append(message)

    async def exercise():
        await app_module.app(scope, receive, capture)

    asyncio.run(exercise())
    status = next(m["status"] for m in messages if m["type"] == "http.response.start")
    response_body = b"".join(
        m.get("body", b"") for m in messages if m["type"] == "http.response.body"
    )
    assert status == 413, (status, response_body)
    assert served_bytes < len(body), "oversized multipart body was fully consumed before rejection"


def test_sse_closes_immediately_for_queued_timeout(app_module) -> None:
    app_module.RESULT_CACHE["queued-job"] = {
        "job_id": "queued-job",
        "status": "queued_timeout",
        "detail": "queue full",
        "progress": 0,
    }

    async def exercise():
        response = await app_module.stream_job_progress("queued-job")
        first = await anext(response.body_iterator)
        try:
            await asyncio.wait_for(anext(response.body_iterator), timeout=0.2)
        except StopAsyncIteration:
            closed = True
        else:
            closed = False
        return first, closed

    first, closed = asyncio.run(exercise())
    assert json.loads(first.removeprefix("data: ").strip())["status"] == "queued_timeout"
    assert closed, "SSE did not treat queued_timeout as terminal"


def test_websocket_closes_immediately_for_queued_timeout(app_module) -> None:
    app_module.RESULT_CACHE["queued-job"] = {
        "job_id": "queued-job",
        "status": "queued_timeout",
        "detail": "queue full",
        "progress": 0,
    }

    class FakeWebSocket:
        def __init__(self):
            self.sent = []
            self.closed = []
            self.headers = {"x-api-key": "unit-test-key"}

        async def accept(self, subprotocol=None):
            return None

        async def send_json(self, payload):
            self.sent.append(payload)

        async def close(self, code, reason=None):
            self.closed.append(code)

    websocket = FakeWebSocket()

    async def exercise():
        await asyncio.wait_for(
            app_module.websocket_job_progress(websocket, "queued-job"), timeout=0.2
        )

    asyncio.run(exercise())
    assert websocket.sent[0]["status"] == "queued_timeout"
    assert websocket.closed == [1000]


def test_manifest_reads_outbound_policy_from_extra(app_module) -> None:
    cfg = type("Config", (), {"extra": {"data_outbound_policy": "api_redacted"}})()
    assert app_module._manifest_data_outbound_policy(cfg) == "api_redacted"


@pytest.mark.parametrize("value", ["../outside-cache", "/tmp/outside-cache"])
def test_paleodb_cache_dir_cannot_escape_work_dir(app_module, tmp_path: Path, value: str) -> None:
    if value.startswith("/tmp"):
        value = str(tmp_path / "outside-cache")
    with pytest.raises(ValidationError):
        app_module.JobOptions(paleodb_cache_dir=value)


def test_paleodb_cache_dir_inside_work_dir_is_normalized(app_module) -> None:
    inside = Path(app_module.WORK_DIR) / "paleodb-cache"
    options = app_module.JobOptions(paleodb_cache_dir=str(inside))
    assert Path(options.paleodb_cache_dir) == inside.resolve()
