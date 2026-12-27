from __future__ import annotations

import uuid
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
pytest.importorskip("pydantic")

from fastapi.testclient import TestClient  # noqa: E402

from rlpe.annotation import documents  # noqa: E402
from rlpe.annotation.db import apply_event, load_state, open_db  # noqa: E402
from rlpe.annotation.models import AnnotationEvent  # noqa: E402
from rlpe.annotation.table_definitions import TableDefinition  # noqa: E402
from rlpe.annotation.table_definitions_data import TABLE_DEFINITIONS  # noqa: E402

TABLES_PATH = "/annotations/documents/{document_id}/tables"


@pytest.fixture
def client() -> TestClient:
    from rlpe.api.app import app

    return TestClient(app)


def _insert_document(document_id: str) -> Path:
    db_path = documents.get_db_path()
    timestamp = "2026-12-26T10:00:00Z"
    with closing(open_db(db_path)) as conn, conn:
        conn.execute(
            """
            INSERT INTO documents
                (id, filename, sha256, page_count, revision, created_at, updated_at)
            VALUES (?, ?, ?, ?, 0, ?, ?)
            """,
            (document_id, "paper.pdf", f"digest-{document_id}", 20, timestamp, timestamp),
        )
    return db_path


def _seed_cards(db_path: Path, document_id: str, cards: dict[str, dict[str, str]]) -> None:
    with closing(open_db(db_path)) as conn:
        for revision, (specimen_id, card) in enumerate(cards.items(), start=1):
            event = AnnotationEvent(
                event_id=f"event-{document_id}-{specimen_id}",
                document_id=document_id,
                aggregate_type="specimen_card",
                aggregate_id=specimen_id,
                operation="create",
                base_revision=revision - 1,
                payload={"page_id": "p4", "region_id": f"region-{specimen_id}", **card},
                timestamp="2026-12-26T10:00:00Z",
            )
            result = apply_event(
                conn,
                event,
                expected_revision=revision - 1,
                allow_missing_document=False,
            )
            assert result.ok, result.error


def _expected_table(table: TableDefinition) -> dict[str, Any]:
    return {
        "table_id": table.table_id,
        "title": table.title,
        "pages": list(table.pages),
        "columns": [
            {
                "key": column.key,
                "label": column.label,
                "bboxes": {str(page_no): list(bbox) for page_no, bbox in column.bboxes.items()},
            }
            for column in table.columns
        ],
        "rows": [
            {
                "source_label": row.source_label,
                "page_no": row.page_no,
                "bbox": list(row.bbox),
                "match_key": row.match_key,
            }
            for row in table.rows
        ],
        "legend": table.legend,
    }


def _business_snapshot(db_path: Path, document_id: str) -> dict[str, Any]:
    with closing(open_db(db_path)) as conn:
        return {
            "document_count": conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0],
            "event_count": conn.execute("SELECT COUNT(*) FROM annotation_events").fetchone()[0],
            "state": load_state(conn, document_id).model_dump(),
        }


def test_tables_endpoint_returns_all_four_complete_definitions(client: TestClient) -> None:
    document_id = str(uuid.uuid4())
    _insert_document(document_id)

    response = client.get(TABLES_PATH.format(document_id=document_id))

    assert response.status_code == 200, response.text
    payload = response.json()
    assert set(payload) == {"tables", "matches", "pending"}
    assert payload["tables"] == [_expected_table(table) for table in TABLE_DEFINITIONS]
    assert payload["matches"] == {}
    all_source_labels = {row.source_label for table in TABLE_DEFINITIONS for row in table.rows}
    assert set(payload["pending"]) == all_source_labels
    assert len(payload["pending"]) == len(all_source_labels)


def test_tables_endpoint_returns_404_for_unknown_document(client: TestClient) -> None:
    response = client.get(TABLES_PATH.format(document_id=uuid.uuid4()))

    assert response.status_code == 404
    assert response.json() == {"detail": "document not found"}


def test_tables_endpoint_requires_api_key(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    document_id = str(uuid.uuid4())
    _insert_document(document_id)
    monkeypatch.setenv("RLPE_API_KEY", "secret")
    path = TABLES_PATH.format(document_id=document_id)

    assert client.get(path).status_code == 403
    assert client.get(path, headers={"X-API-Key": "wrong"}).status_code == 403
    assert client.get(path, headers={"X-API-Key": "secret"}).status_code == 200


def test_tables_endpoint_reports_unique_duplicate_and_pending_matches(
    client: TestClient,
) -> None:
    document_id = str(uuid.uuid4())
    db_path = _insert_document(document_id)
    _seed_cards(
        db_path,
        document_id,
        {
            "card-1": {"genus": "Deflandrecyrtium", "species": "burnabyense"},
            "card-2": {"genus": "Deflandrecyrtium", "species": "burnabyense"},
            "card-3": {"genus": "Capnodoce", "species": "anapetes"},
            "card-4": {"genus": "Capnuchosphaera", "species": "schenki"},
            "card-5": {"genus": "Karnospongella", "species": "capricornis"},
        },
    )

    response = client.get(TABLES_PATH.format(document_id=document_id))

    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["matches"] == {
        "Deflandrecyrtium burnabyense Carter n. sp.": ["card-1", "card-2"],
        "Deflandrecyrtium burnabyense Carter n.sp.": ["card-1", "card-2"],
        "Capnodoce anapetes De Wever": ["card-3"],
    }
    all_source_labels = {row.source_label for table in TABLE_DEFINITIONS for row in table.rows}
    assert set(payload["pending"]) == all_source_labels - {"Capnodoce anapetes De Wever"}
    assert len(payload["pending"]) == len(all_source_labels) - 1
    assert "Capnuchosphaera schenki Blome" in payload["pending"]
    assert "Karnospongella aff. capricornis Bragin" in payload["pending"]
    assert "Capnuchosphaera colemani Blome" in payload["pending"]


def test_tables_endpoint_does_not_write_business_state(client: TestClient) -> None:
    document_id = str(uuid.uuid4())
    db_path = _insert_document(document_id)
    _seed_cards(
        db_path,
        document_id,
        {"card-1": {"genus": "Capnodoce", "species": "anapetes"}},
    )
    before = _business_snapshot(db_path, document_id)

    response = client.get(TABLES_PATH.format(document_id=document_id))

    assert response.status_code == 200, response.text
    assert _business_snapshot(db_path, document_id) == before


def test_tables_route_is_registered_and_invalid_ids_follow_existing_conventions(
    client: TestClient,
) -> None:
    from rlpe.api.app import app

    assert TABLES_PATH in {getattr(route, "path", None) for route in app.routes}
    for path, expected_status in (
        ("/annotations/documents//tables", 405),
        ("/annotations/documents/%20/tables", 404),
        ("/annotations/documents/not%2Fa%2Fdocument/tables", 405),
    ):
        sibling_path = path.replace("/tables", "/file")
        assert client.get(sibling_path).status_code == expected_status
        assert client.get(path).status_code == expected_status


def test_tables_openapi_declares_response_model_and_api_key_header() -> None:
    from rlpe.api.app import app

    paths = app.openapi()["paths"]
    operation = paths[TABLES_PATH]["get"]
    schema = operation["responses"]["200"]["content"]["application/json"]["schema"]
    assert schema["$ref"].endswith("/TableDefinitionsResponse")
    assert any(
        parameter["in"] == "header" and parameter["name"] == "X-API-Key"
        for parameter in operation["parameters"]
    )
    response_schema = app.openapi()["components"]["schemas"]["TableDefinitionsResponse"]
    assert set(response_schema["properties"]) == {"tables", "matches", "pending"}
