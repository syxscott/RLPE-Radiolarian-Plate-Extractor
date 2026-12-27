from __future__ import annotations

import json
from contextlib import closing
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
pytest.importorskip("pydantic")

from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from rlpe.annotation import documents  # noqa: E402
from rlpe.annotation.db import apply_event, open_db  # noqa: E402
from rlpe.annotation.models import AnnotationEvent  # noqa: E402
from rlpe.api.routers import annotations  # noqa: E402


@pytest.fixture
def db_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / "annotations.db"
    monkeypatch.setattr(documents, "get_db_path", lambda: path)
    monkeypatch.setattr(annotations, "get_db_path", lambda: path, raising=False)
    return path


@pytest.fixture
def client(db_path: Path) -> TestClient:
    app = FastAPI()
    app.include_router(annotations.router)
    return TestClient(app)


@pytest.fixture
def document_id(db_path: Path) -> str:
    document_id = "doc1"
    with closing(open_db(db_path)) as conn, conn:
        conn.execute(
            """
            INSERT INTO documents
                (id, filename, sha256, page_count, revision, created_at, updated_at)
            VALUES (?, ?, ?, ?, 0, ?, ?)
            """,
            (document_id, "paper.pdf", "digest", 1, "2026-12-24T10:00:00Z", "2026-12-24T10:00:00Z"),
        )
    return document_id


def event_payload(document_id: str, **updates: object) -> dict[str, object]:
    payload: dict[str, object] = {
        "event_id": "e1",
        "document_id": document_id,
        "aggregate_type": "specimen_card",
        "aggregate_id": "s1",
        "operation": "create",
        "base_revision": 0,
        "payload": {"page_id": "p1", "region_id": "r1", "rank": "species"},
        "timestamp": "2026-12-24T10:00:00Z",
    }
    payload.update(updates)
    return payload


def event_count(db_path: Path) -> int:
    with closing(open_db(db_path)) as conn:
        return int(conn.execute("SELECT COUNT(*) FROM annotation_events").fetchone()[0])


def test_create_event_then_read_full_state(
    client: TestClient, document_id: str, db_path: Path
) -> None:
    response = client.post("/annotations/events", json=event_payload(document_id))

    assert response.status_code == 200
    assert response.json() == {
        "ok": True,
        "revision": 1,
        "aggregate_id": "s1",
        "error": None,
    }

    state_response = client.get(f"/annotations/documents/{document_id}")
    assert state_response.status_code == 200
    state = state_response.json()
    assert set(state) == {
        "document_id",
        "revision",
        "title",
        "filename",
        "specimen_cards",
        "evidence",
        "geo_contexts",
        "regions",
        "text_anchors",
    }
    assert state["document_id"] == document_id
    assert state["title"] == "paper.pdf"
    assert state["filename"] == "paper.pdf"
    assert state["revision"] == 1
    assert state["specimen_cards"]["s1"]["rank"] == "species"
    assert state["evidence"] == {}
    assert event_count(db_path) == 1


def test_stale_revision_is_rejected_without_appending(
    client: TestClient, document_id: str, db_path: Path
) -> None:
    first = client.post("/annotations/events", json=event_payload(document_id))
    assert first.json()["ok"] is True

    stale = client.post(
        "/annotations/events",
        json=event_payload(document_id, event_id="e2", base_revision=0),
    )

    assert stale.status_code == 200
    assert stale.json() == {
        "ok": False,
        "revision": 1,
        "aggregate_id": "s1",
        "error": "stale_revision",
    }
    state = client.get(f"/annotations/documents/{document_id}").json()
    assert state["revision"] == 1
    assert state["specimen_cards"]["s1"]["rank"] == "species"
    assert event_count(db_path) == 1


def test_duplicate_event_id_is_idempotent(
    client: TestClient, document_id: str, db_path: Path
) -> None:
    payload = event_payload(document_id)
    first = client.post("/annotations/events", json=payload)
    duplicate = client.post("/annotations/events", json=payload)

    assert first.status_code == 200
    assert duplicate.status_code == 200
    assert duplicate.json() == first.json()
    state = client.get(f"/annotations/documents/{document_id}").json()
    assert state["revision"] == 1
    assert state["specimen_cards"]["s1"]["rank"] == "species"
    assert event_count(db_path) == 1


def test_unknown_document_state_returns_404(client: TestClient, document_id: str) -> None:
    assert client.get(f"/annotations/documents/{document_id}").status_code == 200

    response = client.get("/annotations/documents/missing")

    assert response.status_code == 404
    assert response.json() == {"detail": "document not found"}


def test_unknown_document_event_returns_404_without_creating_document(
    client: TestClient, document_id: str, db_path: Path
) -> None:
    response = client.post("/annotations/events", json=event_payload("missing"))

    assert response.status_code == 404
    assert response.json() == {"detail": "document not found"}
    assert event_count(db_path) == 0
    with closing(open_db(db_path)) as conn:
        count = conn.execute("SELECT COUNT(*) FROM documents WHERE id = 'missing'").fetchone()[0]
    assert count == 0


@pytest.mark.parametrize("number", ["1e400", "-1e400", "NaN", "Infinity", "-Infinity"])
def test_event_payload_recursively_rejects_nonfinite_numbers(
    client: TestClient, document_id: str, db_path: Path, number: str
) -> None:
    payload = event_payload(document_id)
    payload["payload"] = {"nested": [{"value": "NONFINITE"}]}
    body = json.dumps(payload).replace('"NONFINITE"', number)

    response = client.post(
        "/annotations/events",
        content=body,
        headers={"content-type": "application/json"},
    )

    assert response.status_code == 422
    assert event_count(db_path) == 0


def test_deeply_nested_nonfinite_payload_returns_422(
    client: TestClient, document_id: str, db_path: Path
) -> None:
    payload = event_payload(document_id)
    payload["payload"] = {"nested": "NONFINITE"}
    body = json.dumps(payload).replace('"NONFINITE"', "[" * 600 + "NaN" + "]" * 600)

    with TestClient(client.app, raise_server_exceptions=False) as strict_client:
        response = strict_client.post(
            "/annotations/events",
            content=body,
            headers={"content-type": "application/json"},
        )

    assert response.status_code == 422, response.text
    assert event_count(db_path) == 0


@pytest.mark.parametrize("operation", ["update", "delete"])
def test_missing_aggregate_update_or_delete_returns_409_then_create_succeeds(
    client: TestClient, document_id: str, db_path: Path, operation: str
) -> None:
    missing = client.post(
        "/annotations/events",
        json=event_payload(
            document_id,
            event_id="e-missing",
            operation=operation,
            payload={} if operation == "delete" else {"rank": "species"},
        ),
    )

    assert missing.status_code == 409, missing.text
    assert missing.json() == {
        "ok": False,
        "revision": 0,
        "aggregate_id": "s1",
        "error": "aggregate_not_found",
    }
    assert event_count(db_path) == 0
    state = client.get(f"/annotations/documents/{document_id}").json()
    assert state["revision"] == 0
    assert state["specimen_cards"] == {}

    created = client.post("/annotations/events", json=event_payload(document_id))

    assert created.status_code == 200, created.text
    assert created.json()["revision"] == 1
    assert event_count(db_path) == 1


def test_duplicate_create_returns_409_without_advancing_revision(
    client: TestClient, document_id: str, db_path: Path
) -> None:
    first = client.post("/annotations/events", json=event_payload(document_id))
    assert first.status_code == 200, first.text

    duplicate = client.post(
        "/annotations/events",
        json=event_payload(document_id, event_id="e2", base_revision=1),
    )

    assert duplicate.status_code == 409, duplicate.text
    assert duplicate.json() == {
        "ok": False,
        "revision": 1,
        "aggregate_id": "s1",
        "error": "aggregate_already_exists",
    }
    state = client.get(f"/annotations/documents/{document_id}").json()
    assert state["revision"] == 1
    assert state["specimen_cards"]["s1"]["rank"] == "species"
    assert event_count(db_path) == 1


@pytest.mark.parametrize(
    "payload",
    [
        {"nested": [{"text": "\ud800"}]},
        {"\ud800": ["value"]},
    ],
    ids=["nested-value", "object-key"],
)
def test_event_payload_with_lone_surrogate_returns_422(
    client: TestClient, document_id: str, db_path: Path, payload: dict
) -> None:
    body = json.dumps(event_payload(document_id, payload=payload))

    with TestClient(client.app, raise_server_exceptions=False) as strict_client:
        response = strict_client.post(
            "/annotations/events",
            content=body,
            headers={"content-type": "application/json"},
        )

    assert response.status_code == 422, response.text
    assert event_count(db_path) == 0


def test_storage_rejects_lone_surrogate_with_clear_utf8_value_error(
    document_id: str, db_path: Path
) -> None:
    event = AnnotationEvent(**event_payload(document_id, payload={"nested": [{"text": "\ud800"}]}))

    with closing(open_db(db_path)) as conn:
        with pytest.raises(ValueError, match="UTF-8"):
            apply_event(conn, event, 0, allow_missing_document=False)

    assert event_count(db_path) == 0


def test_batch_applies_two_events_and_advances_revision_twice(
    client: TestClient, document_id: str, db_path: Path
) -> None:
    response = client.post(
        "/annotations/events/batch",
        json={
            "events": [
                event_payload(document_id, event_id="e1", aggregate_id="s1", base_revision=0),
                event_payload(document_id, event_id="e2", aggregate_id="s2", base_revision=1),
            ]
        },
    )

    assert response.status_code == 200, response.text
    assert response.json() == {
        "ok": True,
        "revision": 2,
        "results": [
            {"ok": True, "revision": 1, "aggregate_id": "s1", "error": None},
            {"ok": True, "revision": 2, "aggregate_id": "s2", "error": None},
        ],
    }
    state = client.get(f"/annotations/documents/{document_id}").json()
    assert state["revision"] == 2
    assert set(state["specimen_cards"]) == {"s1", "s2"}
    assert event_count(db_path) == 2


def test_batch_stale_second_event_rolls_back_first_event(
    client: TestClient, document_id: str, db_path: Path
) -> None:
    response = client.post(
        "/annotations/events/batch",
        json={
            "events": [
                event_payload(document_id, event_id="e1", aggregate_id="s1", base_revision=0),
                event_payload(document_id, event_id="e2", aggregate_id="s2", base_revision=5),
            ]
        },
    )

    assert response.status_code == 409, response.text
    assert response.json() == {
        "ok": False,
        "revision": 1,
        "aggregate_id": "s2",
        "error": "stale_revision",
    }
    state = client.get(f"/annotations/documents/{document_id}").json()
    assert state["revision"] == 0
    assert state["specimen_cards"] == {}
    assert event_count(db_path) == 0


def test_batch_rejects_events_for_different_documents(
    client: TestClient, document_id: str, db_path: Path
) -> None:
    response = client.post(
        "/annotations/events/batch",
        json={
            "events": [
                event_payload(document_id, event_id="e1", aggregate_id="s1", base_revision=0),
                event_payload("doc2", event_id="e2", aggregate_id="s2", base_revision=1),
            ]
        },
    )

    assert response.status_code == 422, response.text
    assert event_count(db_path) == 0


@pytest.mark.parametrize("number", ["1e400", "-1e400", "NaN", "Infinity", "-Infinity"])
def test_batch_payload_recursively_rejects_nonfinite_numbers(
    client: TestClient, document_id: str, db_path: Path, number: str
) -> None:
    first = event_payload(document_id, event_id="e1", aggregate_id="s1", base_revision=0)
    second = event_payload(document_id, event_id="e2", aggregate_id="s2", base_revision=1)
    second["payload"] = {"nested": [{"value": "NONFINITE"}]}
    body = json.dumps({"events": [first, second]}).replace('"NONFINITE"', number)

    response = client.post(
        "/annotations/events/batch",
        content=body,
        headers={"content-type": "application/json"},
    )

    assert response.status_code == 422, response.text
    assert event_count(db_path) == 0


def test_batch_rejects_empty_event_list(client: TestClient, db_path: Path) -> None:
    response = client.post("/annotations/events/batch", json={"events": []})

    assert response.status_code == 422, response.text
    assert event_count(db_path) == 0


def test_batch_unknown_document_returns_404_without_creating_document(
    client: TestClient, db_path: Path
) -> None:
    response = client.post(
        "/annotations/events/batch",
        json={"events": [event_payload("missing")]},
    )

    assert response.status_code == 404, response.text
    assert response.json() == {"detail": "document not found"}
    assert event_count(db_path) == 0
    with closing(open_db(db_path)) as conn:
        count = conn.execute("SELECT COUNT(*) FROM documents WHERE id = 'missing'").fetchone()[0]
    assert count == 0
