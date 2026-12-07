"""Regression coverage for job-read API authentication (2026-12-05 audit)."""

from __future__ import annotations

import base64
import sys
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
pytest.importorskip("pydantic")

from fastapi.testclient import TestClient  # noqa: E402
from starlette.websockets import WebSocketDisconnect  # noqa: E402

_API_KEY = "unit-test-key"
_WS_AUTH_PROTOCOL = "rlpe-api-key"
_JOB_READ_PATHS = [
    "/jobs",
    "/jobs/job-1/status",
    "/jobs/job-1/stream",
]


@pytest.fixture
def app_module(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    monkeypatch.setenv("RLPE_API_TEST_TMP", str(tmp_path / "api"))
    monkeypatch.setenv("RLPE_API_KEY", _API_KEY)
    monkeypatch.setenv("RLPE_HOST", "127.0.0.1")
    for mod_name in list(sys.modules):
        if mod_name == "rlpe.api.app" or mod_name.startswith("rlpe.api."):
            sys.modules.pop(mod_name, None)
    import rlpe.api.app as app_mod

    app_mod.RESULT_CACHE["job-1"] = {
        "job_id": "job-1",
        "status": "done",
        "detail": "finished",
        "created_at": "2026-12-05T00:00:00",
        "filename": "paper.pdf",
        "progress": 100,
        "result": [],
    }
    return app_mod


@pytest.fixture
def client(app_module) -> TestClient:
    return TestClient(app_module.app, headers={"X-API-Key": _API_KEY})


def _ws_protocols(api_key: str) -> list[str]:
    token = base64.urlsafe_b64encode(api_key.encode("utf-8")).decode("ascii").rstrip("=")
    return [_WS_AUTH_PROTOCOL, token]


@pytest.mark.parametrize("path", _JOB_READ_PATHS)
@pytest.mark.parametrize("headers", [{}, {"X-API-Key": "wrong-key"}], ids=["missing", "wrong"])
def test_job_read_routes_reject_missing_or_wrong_key(app_module, path: str, headers: dict) -> None:
    response = TestClient(app_module.app).get(path, headers=headers)
    assert response.status_code == 403


@pytest.mark.parametrize("path", _JOB_READ_PATHS)
def test_job_read_routes_accept_valid_key(app_module, client: TestClient, path: str) -> None:
    response = client.get(path)
    assert response.status_code == 200
    if path == "/jobs":
        assert response.json()[0]["filename"] == "paper.pdf"
    elif path.endswith("/status"):
        assert response.json()["filename"] == "paper.pdf"
    else:
        assert response.headers["content-type"].startswith("text/event-stream")
        assert '"filename": "paper.pdf"' in response.text


def test_health_and_system_info_remain_public(app_module) -> None:
    unauthenticated = TestClient(app_module.app)
    assert unauthenticated.get("/health").status_code == 200
    assert unauthenticated.get("/system/info").status_code == 200


@pytest.mark.parametrize("path", _JOB_READ_PATHS)
@pytest.mark.parametrize("headers", [{}, {"X-API-Key": "stale-key"}], ids=["missing", "stale"])
def test_job_read_routes_keep_loopback_no_key_behavior(
    app_module, monkeypatch: pytest.MonkeyPatch, path: str, headers: dict
) -> None:
    monkeypatch.delenv("RLPE_API_KEY", raising=False)
    response = TestClient(app_module.app).get(path, headers=headers)
    assert response.status_code == 200


@pytest.mark.parametrize(
    "protocols",
    [None, _ws_protocols("wrong-key")],
    ids=["missing", "wrong"],
)
def test_websocket_rejects_missing_or_wrong_key(app_module, protocols: list[str] | None) -> None:
    with pytest.raises(WebSocketDisconnect) as exc_info:
        with TestClient(app_module.app).websocket_connect(
            "/ws/jobs/job-1", subprotocols=protocols
        ) as websocket:
            websocket.receive_json()
    assert exc_info.value.code == 1008


def test_websocket_accepts_valid_key_subprotocol(app_module) -> None:
    with TestClient(app_module.app).websocket_connect(
        "/ws/jobs/job-1", subprotocols=_ws_protocols(_API_KEY)
    ) as websocket:
        assert websocket.accepted_subprotocol == _WS_AUTH_PROTOCOL
        payload = websocket.receive_json()
    assert payload["job_id"] == "job-1"
    assert payload["filename"] == "paper.pdf"


def test_websocket_does_not_accept_key_from_url_query(app_module) -> None:
    with pytest.raises(WebSocketDisconnect) as exc_info:
        with TestClient(app_module.app).websocket_connect(
            f"/ws/jobs/job-1?api_key={_API_KEY}"
        ) as websocket:
            websocket.receive_json()
    assert exc_info.value.code == 1008


def test_websocket_accepts_non_token_key_via_subprotocol(
    app_module, monkeypatch: pytest.MonkeyPatch
) -> None:
    api_key = "key with spaces,汉字"
    monkeypatch.setenv("RLPE_API_KEY", api_key)
    with TestClient(app_module.app).websocket_connect(
        "/ws/jobs/job-1", subprotocols=_ws_protocols(api_key)
    ) as websocket:
        assert websocket.accepted_subprotocol == _WS_AUTH_PROTOCOL
        assert websocket.receive_json()["status"] == "done"


def test_websocket_keeps_loopback_no_key_behavior(
    app_module, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("RLPE_API_KEY", raising=False)
    with TestClient(app_module.app).websocket_connect("/ws/jobs/job-1") as websocket:
        payload = websocket.receive_json()
    assert payload["job_id"] == "job-1"
