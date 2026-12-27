from __future__ import annotations

import csv
import io
import json
import zipfile
from contextlib import closing
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
pytest.importorskip("pydantic")
pytest.importorskip("xlsxwriter")
pytest.importorskip("openpyxl")

from fastapi.testclient import TestClient  # noqa: E402
from openpyxl import load_workbook  # noqa: E402

from rlpe.annotation import documents  # noqa: E402
from rlpe.annotation.db import apply_event, load_state, open_db  # noqa: E402
from rlpe.annotation.models import AnnotationEvent  # noqa: E402
from rlpe.annotation.rlpe_adapter import to_rlpe_records  # noqa: E402
from rlpe.api import _compat  # noqa: E402
from rlpe.api.app import app as production_app  # noqa: E402
from rlpe.api.routers import annotation_exports  # noqa: E402

TIMESTAMP = "2026-12-24T10:00:00Z"


@pytest.fixture
def db_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(_compat, "WORK_DIR", tmp_path)
    monkeypatch.delenv("RLPE_API_KEY", raising=False)
    return documents.get_db_path()


@pytest.fixture
def client(db_path: Path) -> TestClient:
    return TestClient(production_app)


@pytest.fixture
def document_id(db_path: Path) -> str:
    document_id = "doc1"
    events = [
        (
            "e-region",
            "region",
            "r1",
            {
                "page_id": "p1",
                "geometry_type": "rectangle",
                "geometry_json": {"type": "rectangle"},
                "normalized_bbox": [0.1, 0.2, 0.3, 0.4],
                "pdf_bbox": [10, 20, 30, 40],
                "bbox": [1, 2, 11, 22],
            },
        ),
        (
            "e-context",
            "geo_context",
            "g1",
            {
                "sample": "S7",
                "formation": "Example Formation",
                "country": "加拿大",
                "region": "British Columbia",
                "longitude": -131.5,
                "latitude": 53.2,
                "stage": "卡尼阶Carnian",
                "notes": "共享地质上下文",
            },
        ),
        (
            "e-specimen",
            "specimen_card",
            "s1",
            {
                "page_id": "p1",
                "region_id": "r1",
                "paper_id": "paper1",
                "figure_id": "fig1",
                "panel_id": "A",
                "source_page": 2,
                "family": "Family",
                "genus": "Genus",
                "species": "one",
                "figure_label": "Figure 4",
                "specimen_number": "1",
                "geo_context_id": "g1",
                "notes": "待核对, specimen",
            },
        ),
        (
            "e-evidence",
            "evidence",
            "evidence1",
            {
                "specimen_id": "s1",
                "source_kind": "region",
                "region_id": "r1",
                "data_type": "age_range",
                "value_json": {"start": 100, "end": 90, "unit": "Ma"},
            },
        ),
    ]
    with closing(open_db(db_path)) as conn, conn:
        conn.execute(
            """
            INSERT INTO documents
                (id, filename, sha256, page_count, revision, created_at, updated_at)
            VALUES (?, ?, ?, ?, 0, ?, ?)
            """,
            (document_id, "paper.pdf", "digest", 1, TIMESTAMP, TIMESTAMP),
        )
    for revision, (event_id, aggregate_type, aggregate_id, payload) in enumerate(events):
        event = AnnotationEvent(
            event_id=event_id,
            document_id=document_id,
            aggregate_type=aggregate_type,
            aggregate_id=aggregate_id,
            operation="create",
            payload=payload,
            base_revision=revision,
            timestamp=TIMESTAMP,
        )
        with closing(open_db(db_path)) as conn:
            result = apply_event(conn, event, revision)
        assert result.ok is True
    return document_id


def test_get_document_record_returns_raw_document_columns(document_id: str) -> None:
    record = documents.get_document_record(document_id)

    assert set(record) == {
        "id",
        "filename",
        "title",
        "sha256",
        "page_count",
        "revision",
        "created_at",
        "updated_at",
    }
    assert record["id"] == document_id
    assert record["filename"] == "paper.pdf"
    assert record["title"] == ""
    assert record["sha256"] == "digest"
    assert record["page_count"] == 1
    assert record["revision"] == 4
    assert documents.get_document_metadata(document_id) == {
        "document_id": document_id,
        "title": "paper.pdf",
        "filename": "paper.pdf",
        "page_count": 1,
    }


def append_update(db_path: Path, document_id: str, payload: dict) -> int:
    event = AnnotationEvent(
        event_id="update-specimen",
        document_id=document_id,
        aggregate_type="specimen_card",
        aggregate_id="s1",
        operation="update",
        payload=payload,
        base_revision=4,
        timestamp=TIMESTAMP,
    )
    with closing(open_db(db_path)) as conn:
        result = apply_event(conn, event, 4)
    assert result.ok is True
    return result.revision


def append_region_update(
    db_path: Path, document_id: str, payload: dict, expected_revision: int
) -> int:
    event = AnnotationEvent(
        event_id="update-region",
        document_id=document_id,
        aggregate_type="region",
        aggregate_id="r1",
        operation="update",
        payload=payload,
        base_revision=expected_revision,
        timestamp=TIMESTAMP,
    )
    with closing(open_db(db_path)) as conn:
        result = apply_event(conn, event, expected_revision)
    assert result.ok is True
    return result.revision


def exported_image_filename(response, export_format: str) -> str | None:
    assert response.status_code == 200, response.text
    if export_format == "jsonl":
        return json.loads(response.content.decode("utf-8").splitlines()[0])["image_filename"]
    if export_format == "csv":
        with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
            rows = list(csv.DictReader(io.StringIO(archive.read("specimens.csv").decode("utf-8"))))
        return rows[0]["image_filename"] or None
    if export_format == "xlsx":
        workbook = load_workbook(io.BytesIO(response.content), read_only=True)
        try:
            rows = list(workbook["specimens"].iter_rows(values_only=True))
            names = rows[0]
            return rows[1][names.index("image_filename")]
        finally:
            workbook.close()
    with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
        rows = list(csv.DictReader(io.StringIO(archive.read("manifest.csv").decode("utf-8"))))
    return rows[0]["filename"] or None


def test_jsonl_export_returns_canonical_download(client: TestClient, document_id: str) -> None:
    response = client.get(
        "/annotations/export",
        params={"document_id": document_id, "format": "jsonl"},
    )

    assert response.status_code == 200, response.text
    assert response.headers["content-type"].startswith("application/x-ndjson")
    assert response.headers["content-disposition"] == 'attachment; filename="annotations.jsonl"'
    rows = [json.loads(line) for line in response.content.decode("utf-8").splitlines()]
    assert len(rows) == 1
    row = rows[0]
    assert row["document_id"] == document_id
    assert row["revision"] == 4
    assert row["specimen_id"] == "s1"
    assert row["region"]["bbox"] == [1, 2, 11, 22]
    assert row["geo_context"]["sample"] == "S7"
    assert row["source_paper"] == "paper"
    assert row["family"] == "Family"
    assert row["genus"] == "Genus"
    assert row["species"] == "one"
    assert row["figure_label"] == "Figure 4"
    assert row["specimen_number"] == "1"
    assert row["evidence"][0]["evidence_id"] == "evidence1"
    assert row["evidence"][0]["page_id"] == "p1"


def test_csv_export_returns_zip_with_three_tables(client: TestClient, document_id: str) -> None:
    response = client.get(
        "/annotations/export",
        params={"document_id": document_id, "format": "csv"},
    )

    assert response.status_code == 200, response.text
    assert response.headers["content-type"].startswith("application/zip")
    assert response.headers["content-disposition"] == 'attachment; filename="annotations-csv.zip"'
    with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
        assert set(archive.namelist()) == {
            "specimens.csv",
            "evidence.csv",
            "geo_contexts.csv",
        }
        specimens = list(csv.DictReader(io.StringIO(archive.read("specimens.csv").decode("utf-8"))))
        evidence = list(csv.DictReader(io.StringIO(archive.read("evidence.csv").decode("utf-8"))))
        contexts = list(
            csv.DictReader(io.StringIO(archive.read("geo_contexts.csv").decode("utf-8")))
        )

    assert specimens[0]["specimen_id"] == "s1"
    assert specimens[0]["notes"] == "待核对, specimen"
    assert evidence[0]["evidence_id"] == "evidence1"
    assert json.loads(evidence[0]["value_json"])["start"] == 100
    assert contexts[0]["geo_context_id"] == "g1"
    assert contexts[0]["sample"] == "S7"
    assert contexts[0]["country"] == "加拿大"
    assert contexts[0]["region"] == "British Columbia"
    assert contexts[0]["stage"] == "卡尼阶Carnian"
    assert specimens[0]["source_paper"] == "paper"


def test_xlsx_export_returns_three_sheet_workbook(client: TestClient, document_id: str) -> None:
    response = client.get(
        "/annotations/export",
        params={"document_id": document_id, "format": "xlsx"},
    )

    assert response.status_code == 200, response.text
    assert response.headers["content-type"].startswith(
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    )
    assert response.headers["content-disposition"] == 'attachment; filename="annotations.xlsx"'
    workbook = load_workbook(io.BytesIO(response.content), read_only=True)
    try:
        assert workbook.sheetnames == ["specimens", "evidence", "geo_contexts"]
        assert workbook["specimens"].cell(row=2, column=3).value == "s1"
        assert workbook["evidence"].cell(row=2, column=2).value == "evidence1"
        assert workbook["geo_contexts"].cell(row=2, column=7).value == "S7"
    finally:
        workbook.close()


def test_xlsx_export_rejects_overlong_cell_with_400(
    client: TestClient, document_id: str, db_path: Path
) -> None:
    append_update(db_path, document_id, {"notes": "x" * 32768})

    response = client.get(
        "/annotations/export",
        params={"document_id": document_id, "format": "xlsx"},
    )

    assert response.status_code == 400, response.text
    assert "32767" in response.json()["detail"]


def test_xlsx_export_rejects_unrepresentable_number_with_400(
    client: TestClient, document_id: str, db_path: Path
) -> None:
    event = AnnotationEvent(
        event_id="huge-longitude",
        document_id=document_id,
        aggregate_type="geo_context",
        aggregate_id="g1",
        operation="update",
        payload={"longitude": 10**400},
        base_revision=4,
        timestamp=TIMESTAMP,
    )
    with closing(open_db(db_path)) as conn:
        result = apply_event(conn, event, 4)
    assert result.ok is True

    with TestClient(client.app, raise_server_exceptions=False) as strict_client:
        response = strict_client.get(
            "/annotations/export",
            params={"document_id": document_id, "format": "xlsx"},
        )

    assert response.status_code == 400, response.text
    assert "numeric range" in response.json()["detail"]


def test_xlsx_export_rejects_inexact_large_integer_with_400(
    client: TestClient, document_id: str, db_path: Path
) -> None:
    value = 9007199254740993
    append_update(db_path, document_id, {"notes": value})

    jsonl_response = client.get(
        "/annotations/export",
        params={"document_id": document_id, "format": "jsonl"},
    )
    assert jsonl_response.status_code == 200, jsonl_response.text
    assert json.loads(jsonl_response.content.decode("utf-8").splitlines()[0])["notes"] == value

    csv_response = client.get(
        "/annotations/export",
        params={"document_id": document_id, "format": "csv"},
    )
    assert csv_response.status_code == 200, csv_response.text
    with zipfile.ZipFile(io.BytesIO(csv_response.content)) as archive:
        rows = list(csv.DictReader(io.StringIO(archive.read("specimens.csv").decode("utf-8"))))
    assert rows[0]["notes"] == str(value)

    with TestClient(client.app, raise_server_exceptions=False) as strict_client:
        response = strict_client.get(
            "/annotations/export",
            params={"document_id": document_id, "format": "xlsx"},
        )

    assert response.status_code == 400, response.text
    detail = response.json()["detail"]
    assert "cannot be represented exactly" in detail
    assert str(value) in detail


@pytest.mark.parametrize("source_page", ["9" * 5000, "p" + "9" * 5000], ids=["decimal", "prefixed"])
def test_rlpe_export_preserves_overlong_page_id(
    client: TestClient, document_id: str, db_path: Path, source_page: str
) -> None:
    append_update(db_path, document_id, {"source_page": source_page})

    with TestClient(client.app, raise_server_exceptions=False) as strict_client:
        response = strict_client.post("/annotations/export/rlpe", json={"document_id": document_id})

    assert response.status_code == 200, response.text
    record = json.loads(response.content.decode("utf-8"))
    diagnostic = record["metadata"]["llm_diagnostic"]
    assert diagnostic["source_page"] == source_page
    assert record["metadata"]["page_index"] is None


def test_rlpe_export_uses_adapter_without_writing_files(
    client: TestClient, document_id: str, db_path: Path
) -> None:
    before_files = {
        path.relative_to(db_path.parent) for path in db_path.parent.rglob("*") if path.is_file()
    }
    with closing(open_db(db_path)) as conn:
        expected = to_rlpe_records(load_state(conn, document_id), source_paper="paper")

    response = client.post("/annotations/export/rlpe", json={"document_id": document_id})

    assert response.status_code == 200, response.text
    assert response.headers["content-type"].startswith("application/x-ndjson")
    assert response.headers["content-disposition"] == (
        'attachment; filename="annotations-rlpe.jsonl"'
    )
    records = [json.loads(line) for line in response.content.decode("utf-8").splitlines()]
    assert records == expected
    assert records[0]["metadata"]["llm_diagnostic"]["source"] == "annotation"
    assert records[0]["paper_id"] == "paper"
    assert records[0]["species"] == "Genus one"
    assert records[0]["bbox"] == [1, 2, 11, 22]
    assert records[0]["image_verified"] is False
    after_files = {
        path.relative_to(db_path.parent) for path in db_path.parent.rglob("*") if path.is_file()
    }
    assert after_files == before_files


def test_validation_returns_revision_and_no_issues_for_valid_state(
    client: TestClient, document_id: str
) -> None:
    response = client.get(f"/annotations/documents/{document_id}/validation")

    assert response.status_code == 200, response.text
    assert response.json() == {
        "document_id": document_id,
        "revision": 4,
        "issues": [],
    }


def test_validation_serializes_full_issue_objects(
    client: TestClient, document_id: str, db_path: Path
) -> None:
    append_update(db_path, document_id, {"geo_context_snapshot": {"stage": "侏罗纪Jurassic"}})

    response = client.get(f"/annotations/documents/{document_id}/validation")

    assert response.status_code == 200, response.text
    assert response.json() == {
        "document_id": document_id,
        "revision": 5,
        "issues": [
            {
                "code": "invalid_stage",
                "message": "stage must be a Permian or Triassic stage label",
                "aggregate_id": "s1",
                "field": "stage",
            }
        ],
    }


@pytest.mark.parametrize("export_format", ["jsonl", "csv", "xlsx", "images", "full"])
def test_export_unknown_document_returns_404(client: TestClient, export_format: str) -> None:
    response = client.get(
        "/annotations/export",
        params={"document_id": "missing", "format": export_format},
    )

    assert response.status_code == 404
    assert response.json() == {"detail": "document not found"}


def test_validation_unknown_document_returns_404(client: TestClient) -> None:
    response = client.get("/annotations/documents/missing/validation")

    assert response.status_code == 404
    assert response.json() == {"detail": "document not found"}


def test_rlpe_export_unknown_document_returns_404(client: TestClient) -> None:
    response = client.post("/annotations/export/rlpe", json={"document_id": "missing"})

    assert response.status_code == 404
    assert response.json() == {"detail": "document not found"}


def test_export_invalid_format_returns_400(client: TestClient, document_id: str) -> None:
    response = client.get(
        "/annotations/export",
        params={"document_id": document_id, "format": "xml"},
    )

    assert response.status_code == 400
    assert response.json() == {"detail": "format must be one of: jsonl, csv, xlsx, images, full"}


@pytest.mark.parametrize(
    ("method", "path", "body"),
    [
        ("GET", "/annotations/export?document_id=doc1&format=jsonl", None),
        ("GET", "/annotations/documents/doc1/validation", None),
        ("POST", "/annotations/export/rlpe", {"document_id": "doc1"}),
    ],
)
def test_export_endpoints_require_api_key(
    client: TestClient,
    document_id: str,
    monkeypatch: pytest.MonkeyPatch,
    method: str,
    path: str,
    body: dict | None,
) -> None:
    monkeypatch.setenv("RLPE_API_KEY", "secret")

    missing_key = client.request(method, path, json=body)
    wrong_key = client.request(method, path, json=body, headers={"X-API-Key": "wrong"})
    valid_key = client.request(method, path, json=body, headers={"X-API-Key": "secret"})

    assert missing_key.status_code == 403
    assert wrong_key.status_code == 403
    assert valid_key.status_code == 200


def write_test_pdf(path: Path, lines: list[str]) -> None:
    import pymupdf

    doc = pymupdf.open()
    page = doc.new_page(width=400, height=400)
    page.draw_rect(pymupdf.Rect(50, 50, 150, 150), color=(1, 0, 0), fill=(1, 0, 0))
    y = 300
    for line in lines:
        page.insert_text((72, y), line)
        y += 18
    doc.save(str(path))
    doc.close()


@pytest.mark.parametrize(
    ("filename", "expected"),
    [
        ("paper.zip", 'attachment; filename="paper.zip"'),
        (
            'a"b;c%d\r\n.zip',
            "attachment; filename=\"a_b_c_d__.zip\"; filename*=UTF-8''a%22b%3Bc%25d%0D%0A.zip",
        ),
    ],
    ids=["safe-ascii", "quotes-semicolon-percent-controls"],
)
def test_download_response_builds_safe_content_disposition(filename: str, expected: str) -> None:
    response = annotation_exports._download_response(b"data", "application/zip", filename)

    header = response.headers["content-disposition"]
    assert header == expected
    assert "\r" not in header
    assert "\n" not in header
    header.encode("ascii")


def test_full_export_returns_zip_with_manifest_events_and_source_pdf(
    client: TestClient, document_id: str
) -> None:
    pdf_path = documents.get_documents_dir() / f"{document_id}.pdf"
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    write_test_pdf(pdf_path, [])

    response = client.get(
        "/annotations/export",
        params={
            "document_id": document_id,
            "format": "full",
            "author_year": "Carter&Orchard2013",
        },
    )

    assert response.status_code == 200, response.text
    assert response.headers["content-type"].startswith("application/zip")
    assert response.headers["content-disposition"] == 'attachment; filename="paper.zip"'
    with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
        names = set(archive.namelist())
        assert {
            "paper/manifest.json",
            "paper/data/state.json",
            "paper/data/events.jsonl",
            "paper/source/paper.pdf",
        }.issubset(names)
        manifest = json.loads(archive.read("paper/manifest.json"))
        events = [
            json.loads(line)
            for line in archive.read("paper/data/events.jsonl").decode("utf-8").splitlines()
        ]
        assert archive.read("paper/source/paper.pdf") == pdf_path.read_bytes()

    assert manifest["document_id"] == document_id
    assert manifest["filename"] == "paper.pdf"
    assert manifest["page_count"] == 1
    assert manifest["revision"] == 4
    assert [event["event_id"] for event in events] == [
        "e-region",
        "e-context",
        "e-specimen",
        "e-evidence",
    ]


def test_full_export_with_non_ascii_filename_returns_rfc5987_header(
    client: TestClient, document_id: str, db_path: Path
) -> None:
    pdf_path = documents.get_documents_dir() / f"{document_id}.pdf"
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    write_test_pdf(pdf_path, [])
    with closing(open_db(db_path)) as conn, conn:
        conn.execute(
            "UPDATE documents SET filename = ? WHERE id = ?",
            ("论文.pdf", document_id),
        )

    with TestClient(client.app, raise_server_exceptions=False) as strict_client:
        response = strict_client.get(
            "/annotations/export",
            params={
                "document_id": document_id,
                "format": "full",
                "author_year": "Carter&Orchard2013",
            },
        )

    assert response.status_code == 200, response.text
    assert response.headers["content-type"].startswith("application/zip")
    assert response.headers["content-disposition"] == (
        "attachment; filename=\"__.zip\"; filename*=UTF-8''%E8%AE%BA%E6%96%87.zip"
    )
    with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
        assert "论文/source/论文.pdf" in archive.namelist()


def test_full_export_uses_one_sqlite_snapshot_during_concurrent_update(
    client: TestClient,
    document_id: str,
    db_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pdf_path = documents.get_documents_dir() / f"{document_id}.pdf"
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    write_test_pdf(pdf_path, [])
    with closing(open_db(db_path)) as conn:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.commit()

    snapshots: list[tuple[str, int | None, bool]] = []
    real_get_document_record = annotation_exports.get_document_record
    real_load_state = annotation_exports.load_state
    real_load_events = annotation_exports.load_events

    def tracked_get_document_record(requested_id: str, *, conn=None):
        snapshots.append(
            (
                "document",
                id(conn) if conn is not None else None,
                bool(conn is not None and conn.in_transaction),
            )
        )
        if conn is None:
            return real_get_document_record(requested_id)
        return real_get_document_record(requested_id, conn=conn)

    def tracked_load_state(conn, requested_id: str):
        snapshots.append(("state", id(conn), conn.in_transaction))
        return real_load_state(conn, requested_id)

    def tracked_load_events(conn, requested_id: str):
        snapshots.append(("events", id(conn), conn.in_transaction))
        append_update(db_path, requested_id, {"notes": "concurrent update"})
        return real_load_events(conn, requested_id)

    monkeypatch.setattr(annotation_exports, "get_document_record", tracked_get_document_record)
    monkeypatch.setattr(annotation_exports, "load_state", tracked_load_state)
    monkeypatch.setattr(annotation_exports, "load_events", tracked_load_events)

    response = client.get(
        "/annotations/export",
        params={
            "document_id": document_id,
            "format": "full",
            "author_year": "Carter&Orchard2013",
        },
    )

    assert response.status_code == 200, response.text
    with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
        manifest = json.loads(archive.read("paper/manifest.json"))
        state = json.loads(archive.read("paper/data/state.json"))
        events = [
            json.loads(line)
            for line in archive.read("paper/data/events.jsonl").decode("utf-8").splitlines()
        ]
    with closing(open_db(db_path)) as conn:
        assert load_state(conn, document_id).revision == 5

    assert manifest["revision"] == 4
    assert state["revision"] == 4
    assert len(events) == 4
    assert {label for label, _, _ in snapshots} == {"document", "state", "events"}
    assert len({conn_id for _, conn_id, _ in snapshots}) == 1
    assert all(in_transaction for _, _, in_transaction in snapshots)


def test_full_export_rejects_unsafe_filename_with_400(
    client: TestClient, document_id: str, db_path: Path
) -> None:
    pdf_path = documents.get_documents_dir() / f"{document_id}.pdf"
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    write_test_pdf(pdf_path, [])
    with closing(open_db(db_path)) as conn, conn:
        conn.execute("UPDATE documents SET filename = ? WHERE id = ?", ("..", document_id))

    response = client.get(
        "/annotations/export",
        params={
            "document_id": document_id,
            "format": "full",
            "author_year": "Carter&Orchard2013",
        },
    )

    assert response.status_code == 400, response.text
    assert response.json() == {"detail": "metadata filename must include a file name"}


def test_full_export_without_source_pdf_returns_404(client: TestClient, document_id: str) -> None:
    response = client.get(
        "/annotations/export",
        params={"document_id": document_id, "format": "full"},
    )

    assert response.status_code == 404, response.text
    assert response.json() == {"detail": "document not found"}


def test_citation_endpoint_returns_extracted_author_year(
    client: TestClient, document_id: str
) -> None:
    pdf_path = documents.get_documents_dir() / f"{document_id}.pdf"
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    write_test_pdf(
        pdf_path,
        [
            "INTERCALIBRATION OF CONODONT AND RADIOLARIAN FAUNAS",
            "ELIZABETH S. CARTER1 AND MICHAEL J. ORCHARD2",
            "Tanner, L.H., eds., 2013, The Triassic System. Bulletin 61.",
        ],
    )

    response = client.get(f"/annotations/documents/{document_id}/citation")

    assert response.status_code == 200, response.text
    assert response.json()["author_year"] == "Carter&Orchard2013"
    assert response.json()["source"] == "pdf_text"


def test_citation_endpoint_falls_back_to_filename(client: TestClient, document_id: str) -> None:
    response = client.get(f"/annotations/documents/{document_id}/citation")

    assert response.status_code == 200, response.text
    assert response.json()["author_year"] == "paper"
    assert response.json()["source"] == "filename"


def test_export_without_author_year_uses_citation_for_images_and_tables(
    client: TestClient, document_id: str
) -> None:
    pdf_path = documents.get_documents_dir() / f"{document_id}.pdf"
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    write_test_pdf(
        pdf_path,
        [
            "INTERCALIBRATION OF CONODONT AND RADIOLARIAN FAUNAS",
            "ELIZABETH S. CARTER1 AND MICHAEL J. ORCHARD2",
            "Tanner, L.H., eds., 2013, The Triassic System. Bulletin 61.",
        ],
    )
    expected = "Genus_one_Carter&Orchard2013_fig4_01.png"

    images = client.get(
        "/annotations/export", params={"document_id": document_id, "format": "images"}
    )
    assert images.status_code == 200, images.text
    with zipfile.ZipFile(io.BytesIO(images.content)) as archive:
        assert expected in archive.namelist()
        rows = list(csv.DictReader(io.StringIO(archive.read("manifest.csv").decode("utf-8"))))
    assert rows[0]["author_year"] == "Carter&Orchard2013"
    assert rows[0]["filename"] == expected

    for export_format in ("jsonl", "csv", "xlsx"):
        response = client.get(
            "/annotations/export",
            params={"document_id": document_id, "format": export_format},
        )
        assert exported_image_filename(response, export_format) == expected


def test_explicit_author_year_skips_citation_extraction(
    client: TestClient, document_id: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    pdf_path = documents.get_documents_dir() / f"{document_id}.pdf"
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    write_test_pdf(pdf_path, [])

    def fail_citation(*args, **kwargs):
        raise AssertionError("explicit author_year must skip citation extraction")

    monkeypatch.setattr(annotation_exports, "citation_for_document", fail_citation)
    response = client.get(
        "/annotations/export",
        params={
            "document_id": document_id,
            "format": "images",
            "author_year": "Explicit2020",
        },
    )

    assert response.status_code == 200, response.text
    with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
        assert "Genus_one_Explicit2020_fig4_01.png" in archive.namelist()


def test_citation_failure_falls_back_without_blocking_export(
    client: TestClient, document_id: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    pdf_path = documents.get_documents_dir() / f"{document_id}.pdf"
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    write_test_pdf(pdf_path, [])

    def fail_citation(*args, **kwargs):
        raise RuntimeError("citation failed")

    monkeypatch.setattr(annotation_exports, "citation_for_document", fail_citation)
    response = client.get(
        "/annotations/export", params={"document_id": document_id, "format": "images"}
    )

    assert response.status_code == 200, response.text
    with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
        assert "Genus_one_paper_fig4_01.png" in archive.namelist()


def test_export_author_year_falls_back_to_unknown_when_stem_is_empty(
    client: TestClient, document_id: str, db_path: Path
) -> None:
    pdf_path = documents.get_documents_dir() / f"{document_id}.pdf"
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    write_test_pdf(pdf_path, [])
    with closing(open_db(db_path)) as conn, conn:
        conn.execute("UPDATE documents SET filename = ? WHERE id = ?", (" .pdf", document_id))

    response = client.get(
        "/annotations/export", params={"document_id": document_id, "format": "jsonl"}
    )

    assert exported_image_filename(response, "jsonl") == "Genus_one_unknown_fig4_01.png"


@pytest.mark.parametrize(
    ("normalized_bbox", "expected_filename"),
    [
        ([0.1, 0.2, 0.3, 0.4], "Genus_one_paper_fig4_01.png"),
        ([0.5, 0.5, 0.1, 0.1], None),
    ],
)
def test_tabular_image_filename_matches_zip_geometry_fallback(
    client: TestClient,
    document_id: str,
    db_path: Path,
    normalized_bbox: list[float],
    expected_filename: str | None,
) -> None:
    pdf_path = documents.get_documents_dir() / f"{document_id}.pdf"
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    write_test_pdf(pdf_path, [])
    with closing(open_db(db_path)) as conn:
        revision = load_state(conn, document_id).revision
    append_region_update(
        db_path,
        document_id,
        {"pdf_bbox": [500, 500, 600, 600], "normalized_bbox": normalized_bbox},
        revision,
    )

    images = client.get(
        "/annotations/export", params={"document_id": document_id, "format": "images"}
    )
    assert images.status_code == 200, images.text
    with zipfile.ZipFile(io.BytesIO(images.content)) as archive:
        names = set(archive.namelist())
        rows = list(csv.DictReader(io.StringIO(archive.read("manifest.csv").decode("utf-8"))))
    assert rows[0]["filename"] == (expected_filename or "")
    assert rows[0]["status"] == ("exported" if expected_filename else "skipped")
    if expected_filename is None:
        assert names == {"manifest.csv"}
    else:
        assert expected_filename in names

    for export_format in ("jsonl", "csv", "xlsx"):
        response = client.get(
            "/annotations/export",
            params={"document_id": document_id, "format": export_format},
        )
        assert exported_image_filename(response, export_format) == expected_filename


def test_image_export_returns_zip_with_manifest(client: TestClient, document_id: str) -> None:
    pdf_path = documents.get_documents_dir() / f"{document_id}.pdf"
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    write_test_pdf(pdf_path, [])

    response = client.get(
        "/annotations/export",
        params={
            "document_id": document_id,
            "format": "images",
            "author_year": "Carter&Orchard2013",
        },
    )

    assert response.status_code == 200, response.text
    assert response.headers["content-type"].startswith("application/zip")
    assert response.headers["content-disposition"] == 'attachment; filename="paper.zip"'
    with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
        names = set(archive.namelist())
        assert "Genus_one_Carter&Orchard2013_fig4_01.png" in names
        assert "manifest.csv" in names
        rows = list(csv.DictReader(io.StringIO(archive.read("manifest.csv").decode("utf-8"))))
    assert rows[0]["specimen_id"] == "s1"
    assert rows[0]["status"] == "exported"


def test_jsonl_export_accepts_author_year(client: TestClient, document_id: str) -> None:
    response = client.get(
        "/annotations/export",
        params={
            "document_id": document_id,
            "format": "jsonl",
            "author_year": "Carter&Orchard2013",
        },
    )

    assert response.status_code == 200, response.text
    row = json.loads(response.content.decode("utf-8").splitlines()[0])
    assert row["image_filename"] == "Genus_one_Carter&Orchard2013_fig4_01.png"


@pytest.mark.parametrize("export_format", ["jsonl", "csv", "xlsx", "rlpe"])
@pytest.mark.parametrize("bad_ref", [["r1"], {"id": "r1"}], ids=["list", "dict"])
def test_exports_treat_non_string_references_as_missing(
    client: TestClient,
    document_id: str,
    db_path: Path,
    export_format: str,
    bad_ref,
) -> None:
    events = [
        (
            "bad-specimen-refs",
            "specimen_card",
            "s1",
            "update",
            {"region_id": bad_ref, "geo_context_id": bad_ref},
            4,
        ),
        (
            "bad-evidence-refs",
            "evidence",
            "evidence1",
            "update",
            {"region_id": bad_ref, "text_anchor_id": bad_ref},
            5,
        ),
        (
            "bad-specimen-evidence",
            "evidence",
            "evidence-bad-specimen",
            "create",
            {"specimen_id": bad_ref, "region_id": bad_ref},
            6,
        ),
    ]
    for event_id, aggregate_type, aggregate_id, operation, payload, revision in events:
        event = AnnotationEvent(
            event_id=event_id,
            document_id=document_id,
            aggregate_type=aggregate_type,
            aggregate_id=aggregate_id,
            operation=operation,
            payload=payload,
            base_revision=revision,
            timestamp=TIMESTAMP,
        )
        with closing(open_db(db_path)) as conn:
            result = apply_event(conn, event, revision)
        assert result.ok is True

    with TestClient(client.app, raise_server_exceptions=False) as strict_client:
        if export_format == "rlpe":
            response = strict_client.post(
                "/annotations/export/rlpe", json={"document_id": document_id}
            )
        else:
            response = strict_client.get(
                "/annotations/export",
                params={"document_id": document_id, "format": export_format},
            )

    assert response.status_code == 200, response.text
    if export_format == "jsonl":
        row = json.loads(response.content.decode("utf-8").splitlines()[0])
        assert row["region_id"] is None
        assert row["region"] is None
        assert row["geo_context_id"] is None
        assert row["geo_context"] is None
        evidence = {item["evidence_id"]: item for item in row["evidence"]}
        assert evidence["evidence1"]["region_id"] is None
        assert evidence["evidence1"]["text_anchor_id"] is None
    elif export_format == "csv":
        with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
            specimens = list(
                csv.DictReader(io.StringIO(archive.read("specimens.csv").decode("utf-8")))
            )
            evidence_rows = list(
                csv.DictReader(io.StringIO(archive.read("evidence.csv").decode("utf-8")))
            )
        assert specimens[0]["region_id"] == ""
        assert specimens[0]["geo_context_id"] == ""
        evidence = {row["evidence_id"]: row for row in evidence_rows}
        assert evidence["evidence1"]["region_id"] == ""
        assert evidence["evidence1"]["text_anchor_id"] == ""
        assert evidence["evidence-bad-specimen"]["specimen_id"] == ""
    elif export_format == "xlsx":
        workbook = load_workbook(io.BytesIO(response.content), read_only=True, data_only=True)
        try:
            specimen_rows = list(workbook["specimens"].iter_rows(values_only=True))
            specimen_headers = specimen_rows[0]
            specimen = dict(zip(specimen_headers, specimen_rows[1], strict=True))
            assert specimen["region_id"] is None
            assert specimen["geo_context_id"] is None
            evidence_rows = list(workbook["evidence"].iter_rows(values_only=True))
            evidence_headers = evidence_rows[0]
            evidence = {
                values[evidence_headers.index("evidence_id")]: dict(
                    zip(evidence_headers, values, strict=True)
                )
                for values in evidence_rows[1:]
            }
            assert evidence["evidence1"]["region_id"] is None
            assert evidence["evidence1"]["text_anchor_id"] is None
            assert evidence["evidence-bad-specimen"]["specimen_id"] is None
        finally:
            workbook.close()
    else:
        record = json.loads(response.content.decode("utf-8"))
        diagnostic = record["metadata"]["llm_diagnostic"]
        assert diagnostic["region_id"] is None
        assert diagnostic["region"] is None
        assert diagnostic["geo_context_id"] is None
        assert diagnostic["geo_context"] is None
        evidence = {item["evidence_id"]: item for item in diagnostic["evidence"]}
        assert evidence["evidence1"]["region_id"] is None
        assert evidence["evidence1"]["text_anchor_id"] is None
