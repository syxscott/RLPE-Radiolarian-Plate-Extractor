from __future__ import annotations

import csv
import io
import json
import os
import struct
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pymupdf
import pytest

from rlpe.annotation.models import AnnotationEvent, AnnotationState
from rlpe.annotation.package_export import build_full_zip
from rlpe.annotation.package_manifest import canonical_json, content_digest, sha256_bytes

ROOT = "paper"
PDF_PATH = f"{ROOT}/source/paper.pdf"
STATE_PATH = f"{ROOT}/data/state.json"
EVENTS_PATH = f"{ROOT}/data/events.jsonl"


def _make_fixture(root: Path, revision: int = 1):
    root.mkdir(parents=True, exist_ok=True)
    pdf_path = root / "paper.pdf"
    with pymupdf.open() as doc:
        doc.new_page(width=612, height=792)
        doc.save(pdf_path)
    state = AnnotationState(
        document_id="doc1",
        revision=revision,
        specimen_cards={
            "s1": {
                "page_id": "p1",
                "region_id": "r1",
                "genus": "Genus",
                "species": "species",
                "figure_label": "FIGURE 4",
                "specimen_number": "1",
            }
        },
        regions={"r1": {"page_id": "p1", "normalized_bbox": [0.1, 0.1, 0.2, 0.2]}},
    )
    events = [
        AnnotationEvent(
            event_id="e1",
            document_id="doc1",
            aggregate_type="region",
            aggregate_id="r1",
            operation="create",
            payload=state.regions["r1"],
            base_revision=0,
            timestamp="2026-12-26T00:00:00Z",
        )
    ]
    if revision == 2:
        state.regions["r2"] = {"page_id": "p1", "normalized_bbox": [0.3, 0.3, 0.4, 0.4]}
        events.append(
            AnnotationEvent(
                event_id="e2",
                document_id="doc1",
                aggregate_type="region",
                aggregate_id="r2",
                operation="create",
                payload=state.regions["r2"],
                base_revision=1,
                timestamp="2026-12-26T00:00:01Z",
            )
        )
    return pdf_path, state, events


def _build_fixture_zip(root: Path, revision: int = 1) -> bytes:
    pdf_path, state, events = _make_fixture(root, revision)
    return build_full_zip(
        state,
        pdf_path,
        metadata={
            "document_id": "doc1",
            "filename": "paper.pdf",
            "title": "Paper",
            "page_count": 1,
        },
        events=events,
        author_year="Author2026",
        source_paper="Paper",
    )


def make_valid_package(root: Path, *, revision: int = 1) -> Path:
    assert revision in {1, 2}
    zip_path = root / "package.zip"
    zip_path.write_bytes(_build_fixture_zip(root, revision))
    return zip_path


def _png_size(data: bytes) -> tuple[int, int]:
    return struct.unpack(">II", data[16:24])


def _record_temporary_directories(monkeypatch):
    import rlpe.annotation.package_export as package_export

    real_temporary_directory = package_export.TemporaryDirectory
    calls = []

    def record(*args, **kwargs):
        temporary_directory = real_temporary_directory(*args, **kwargs)
        calls.append({"dir": kwargs.get("dir"), "path": Path(temporary_directory.name)})
        return temporary_directory

    monkeypatch.setattr(package_export, "TemporaryDirectory", record)
    return calls


def test_load_events_uses_database_id_order_and_filters_document(tmp_path: Path):
    from rlpe.annotation.db import apply_event, load_events, open_db

    conn = open_db(tmp_path / "annotations.db")
    try:
        first = AnnotationEvent(
            event_id="z-first",
            document_id="doc1",
            aggregate_type="region",
            aggregate_id="r1",
            operation="create",
            payload={"page_id": "p1", "normalized_bbox": [0.1, 0.1, 0.2, 0.2]},
            base_revision=0,
            timestamp="2026-12-26T00:00:00Z",
        )
        second = first.model_copy(
            update={
                "event_id": "a-second",
                "aggregate_id": "r2",
                "payload": {"page_id": "p1", "normalized_bbox": [0.3, 0.3, 0.4, 0.4]},
                "base_revision": 1,
                "timestamp": "2026-12-26T00:00:01Z",
            }
        )
        other = first.model_copy(
            update={"event_id": "other", "document_id": "doc2", "base_revision": 0}
        )
        assert apply_event(conn, first, 0).ok
        assert apply_event(conn, second, 1).ok
        assert apply_event(conn, other, 0).ok

        assert load_events(conn, "doc1") == [first, second]
        assert load_events(conn, "missing") == []
    finally:
        conn.close()


def test_full_zip_contains_authoritative_and_derived_files(tmp_path: Path):
    data = _build_fixture_zip(tmp_path)

    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        names = set(archive.namelist())
        assert {
            f"{ROOT}/manifest.json",
            f"{ROOT}/manifest.csv",
            PDF_PATH,
            STATE_PATH,
            EVENTS_PATH,
            f"{ROOT}/data/annotations.jsonl",
            f"{ROOT}/data/annotations-rlpe.jsonl",
            f"{ROOT}/data/specimens.csv",
            f"{ROOT}/data/evidence.csv",
            f"{ROOT}/data/geo_contexts.csv",
            f"{ROOT}/data/annotations.xlsx",
            f"{ROOT}/data/validation.json",
        }.issubset(names)
        manifest = json.loads(archive.read(f"{ROOT}/manifest.json"))
        assert manifest["revision"] == 1
        assert manifest["counts"]["specimen_cards"] == 1
        assert manifest["counts"]["regions"] == 1
        assert manifest["images"][0]["page_no"] == 1
        assert len(manifest["images"][0]["pixel_bbox"]) == 4
        assert archive.testzip() is None


def test_full_zip_state_events_and_content_digest_round_trip(tmp_path: Path):
    pdf_path, state, events = _make_fixture(tmp_path)
    data = build_full_zip(
        state,
        pdf_path,
        metadata={
            "document_id": "doc1",
            "filename": "paper.pdf",
            "title": "Paper",
            "page_count": 1,
        },
        events=events,
        author_year="Author2026",
        source_paper="Paper",
    )

    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        state_bytes = archive.read(STATE_PATH)
        events_bytes = archive.read(EVENTS_PATH)
        pdf_bytes = archive.read(PDF_PATH)
        manifest = json.loads(archive.read(f"{ROOT}/manifest.json"))

    state_document = json.loads(state_bytes)
    state_text = state_bytes.decode("utf-8")
    events_text = events_bytes.decode("utf-8")
    event_rows = [json.loads(line) for line in events_text.splitlines()]
    assert state_bytes == canonical_json(state_document).encode("utf-8")
    assert state_document["document_id"] == "doc1"
    assert state_document["filename"] == "paper.pdf"
    assert state_document["title"] == "Paper"
    assert state_document["revision"] == 1
    assert event_rows == [event.model_dump(mode="json") for event in events]
    assert events_text == "".join(canonical_json(row) + "\n" for row in event_rows)
    assert manifest["pdf_sha256"] == sha256_bytes(pdf_bytes)
    assert manifest["content_sha256"] == content_digest(
        state_text, events_text, sha256_bytes(pdf_bytes)
    )


def test_full_zip_records_every_payload_file_hash_and_csv_mirror(tmp_path: Path):
    data = _build_fixture_zip(tmp_path)

    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        names = set(archive.namelist())
        manifest = json.loads(archive.read(f"{ROOT}/manifest.json"))
        entries = {entry["path"]: entry for entry in manifest["files"]}
        assert len(entries) == len(manifest["files"])
        assert set(entries) == names - {f"{ROOT}/manifest.json", f"{ROOT}/manifest.csv"}
        for path, entry in entries.items():
            payload = archive.read(path)
            assert entry["size"] == len(payload)
            assert entry["sha256"] == sha256_bytes(payload)

        csv_rows = list(
            csv.DictReader(io.StringIO(archive.read(f"{ROOT}/manifest.csv").decode("utf-8")))
        )
        assert [row["path"] for row in csv_rows] == [entry["path"] for entry in manifest["files"]]
        assert [row["sha256"] for row in csv_rows] == [
            entry["sha256"] for entry in manifest["files"]
        ]


def test_full_zip_image_metadata_matches_png_and_pdf_geometry(tmp_path: Path):
    data = _build_fixture_zip(tmp_path)

    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        manifest = json.loads(archive.read(f"{ROOT}/manifest.json"))
        image = manifest["images"][0]
        image_path = f"{ROOT}/images/{image['filename']}"
        width, height = _png_size(archive.read(image_path))

    assert image["specimen_id"] == "s1"
    assert image["region_id"] == "r1"
    assert image["normalized_bbox"] == pytest.approx([0.1, 0.1, 0.2, 0.2])
    assert image["pdf_bbox"] == pytest.approx([61.2, 633.6, 122.4, 712.8])
    assert image["pixel_bbox"] == [0.0, 0.0, float(width), float(height)]
    assert set(manifest["geometry_schema"]) == {"normalized_bbox", "pdf_bbox", "pixel_bbox"}


def test_full_zip_uses_metadata_filename_for_root_and_source_arcname(tmp_path: Path):
    pdf_path, state, events = _make_fixture(tmp_path)
    stored_pdf = tmp_path / "document_id.pdf"
    pdf_path.rename(stored_pdf)

    data = build_full_zip(
        state,
        stored_pdf,
        metadata={
            "document_id": "doc1",
            "filename": "archive/Paper Title.pdf",
            "title": "Paper",
            "page_count": 1,
        },
        events=events,
        author_year="Author2026",
        source_paper="Paper",
    )

    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        names = set(archive.namelist())
        assert "Paper Title/manifest.json" in names
        assert "Paper Title/source/Paper Title.pdf" in names
        assert not any(name.startswith("document_id/") for name in names)
        assert archive.read("Paper Title/source/Paper Title.pdf") == stored_pdf.read_bytes()
        manifest = json.loads(archive.read("Paper Title/manifest.json"))
        state_document = json.loads(archive.read("Paper Title/data/state.json"))

    assert manifest["filename"] == "Paper Title.pdf"
    assert state_document["filename"] == "Paper Title.pdf"


@pytest.mark.parametrize(
    "filename",
    [
        "",
        ".",
        "..",
        "/",
        "\\",
        "...pdf",
        "..pdf",
        "paper.pdf ",
        "paper.pdf.",
        "paper .pdf",
        "paper..pdf",
        "CON.pdf",
        "prn.txt",
        "AUX.pdf",
        "NUL",
        "NUL.txt",
        "COM1.pdf",
        "LPT9.log",
        "bad:name.pdf",
        "bad<name.pdf",
        "bad>name.pdf",
        'bad"name.pdf',
        "bad|name.pdf",
        "bad?name.pdf",
        "bad*name.pdf",
        "bad\x00name.pdf",
        "bad\nname.pdf",
        "bad\tname.pdf",
        "bad\x1fname.pdf",
    ],
)
def test_full_zip_rejects_unsafe_metadata_filename(tmp_path: Path, filename: str):
    pdf_path, state, events = _make_fixture(tmp_path)

    with pytest.raises(ValueError, match="metadata filename"):
        build_full_zip(
            state,
            pdf_path,
            metadata={
                "document_id": "doc1",
                "filename": filename,
                "title": "Paper",
                "page_count": 1,
            },
            events=events,
            author_year="Author2026",
            source_paper="Paper",
        )


@pytest.mark.parametrize(
    ("filename", "root"),
    [
        (
            "Carter & Orchard 2013 Carnian-Norian.pdf",
            "Carter & Orchard 2013 Carnian-Norian",
        ),
        ("中文 文件名 2013.pdf", "中文 文件名 2013"),
    ],
)
def test_full_zip_allows_unicode_and_internal_spaces(tmp_path: Path, filename: str, root: str):
    pdf_path, state, events = _make_fixture(tmp_path)

    data = build_full_zip(
        state,
        pdf_path,
        metadata={
            "document_id": "doc1",
            "filename": filename,
            "title": "Paper",
            "page_count": 1,
        },
        events=events,
        author_year="Author2026",
        source_paper="Paper",
    )

    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        names = set(archive.namelist())
        manifest = json.loads(archive.read(f"{root}/manifest.json"))
        state_document = json.loads(archive.read(f"{root}/data/state.json"))

    assert f"{root}/source/{filename}" in names
    assert manifest["filename"] == filename
    assert state_document["filename"] == filename


def test_full_zip_image_metadata_uses_normalized_fallback_for_out_of_bounds_pdf_bbox(
    tmp_path: Path,
):
    pdf_path, state, events = _make_fixture(tmp_path)
    state.regions["r1"]["pdf_bbox"] = [1000, 1000, 1100, 1100]

    data = build_full_zip(
        state,
        pdf_path,
        metadata={
            "document_id": "doc1",
            "filename": "paper.pdf",
            "title": "Paper",
            "page_count": 1,
        },
        events=events,
        author_year="Author2026",
        source_paper="Paper",
    )

    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        manifest = json.loads(archive.read(f"{ROOT}/manifest.json"))

    assert manifest["images"][0]["pdf_bbox"] == pytest.approx([61.2, 633.6, 122.4, 712.8])


def test_full_zip_image_metadata_handles_huge_integer_bbox_without_overflow(tmp_path: Path):
    pdf_path, state, events = _make_fixture(tmp_path)
    huge = 10**1000
    state.regions["r1"]["pdf_bbox"] = [huge, huge, huge + 1, huge + 1]

    data = build_full_zip(
        state,
        pdf_path,
        metadata={
            "document_id": "doc1",
            "filename": "paper.pdf",
            "title": "Paper",
            "page_count": 1,
        },
        events=events,
        author_year="Author2026",
        source_paper="Paper",
    )

    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        manifest = json.loads(archive.read(f"{ROOT}/manifest.json"))

    assert manifest["images"][0]["pdf_bbox"] == pytest.approx([61.2, 633.6, 122.4, 712.8])


def test_full_zip_image_metadata_derives_normalized_bbox_from_actual_clip(tmp_path: Path):
    pdf_path, state, events = _make_fixture(tmp_path)
    state.regions["r1"]["pdf_bbox"] = [50, 50, 150, 150]

    data = build_full_zip(
        state,
        pdf_path,
        metadata={
            "document_id": "doc1",
            "filename": "paper.pdf",
            "title": "Paper",
            "page_count": 1,
        },
        events=events,
        author_year="Author2026",
        source_paper="Paper",
    )

    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        manifest = json.loads(archive.read(f"{ROOT}/manifest.json"))

    assert manifest["images"][0]["normalized_bbox"] == pytest.approx(
        [50 / 612, 642 / 792, 150 / 612, 742 / 792]
    )
    assert manifest["images"][0]["pdf_bbox"] == pytest.approx([50, 50, 150, 150])


def test_full_zip_streams_png_paths_instead_of_bytes(tmp_path: Path, monkeypatch):
    original_writestr = zipfile.ZipFile.writestr

    def reject_png_writestr(archive, name, data, *args, **kwargs):
        filename = name.filename if isinstance(name, zipfile.ZipInfo) else name
        assert not str(filename).endswith(".png"), "PNG entries must be streamed from disk"
        return original_writestr(archive, name, data, *args, **kwargs)

    monkeypatch.setattr(zipfile.ZipFile, "writestr", reject_png_writestr)

    data = _build_fixture_zip(tmp_path)

    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        assert any(name.endswith(".png") for name in archive.namelist())


@pytest.mark.skipif(os.name != "nt", reason="Windows-only D drive default")
def test_full_zip_temp_dir_defaults_to_d_drive(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("RLPE_API_TEST_TMP", raising=False)
    monkeypatch.delenv("RLPE_TMP_DIR", raising=False)
    calls = _record_temporary_directories(monkeypatch)

    _build_fixture_zip(tmp_path)

    assert len(calls) == 1
    assert Path(calls[0]["dir"]) == Path(r"D:\rlpe_out")
    assert Path(calls[0]["dir"]).is_dir()
    assert not calls[0]["path"].exists()


def test_full_zip_temp_dir_uses_system_temp_on_non_windows(tmp_path: Path, monkeypatch):
    import tempfile

    import rlpe.annotation.package_export as package_export

    system_temp_root = tmp_path / "system-temp"
    system_temp_root.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(system_temp_root))
    monkeypatch.setattr(package_export, "os", SimpleNamespace(name="posix", environ={}))
    calls = _record_temporary_directories(monkeypatch)

    _build_fixture_zip(tmp_path)

    assert len(calls) == 1
    assert calls[0]["dir"] is None
    assert calls[0]["path"].parent == system_temp_root
    assert not calls[0]["path"].exists()


@pytest.mark.parametrize("env_name", ["RLPE_API_TEST_TMP", "RLPE_TMP_DIR"])
def test_full_zip_temp_dir_uses_environment_override(tmp_path: Path, monkeypatch, env_name: str):
    monkeypatch.delenv("RLPE_API_TEST_TMP", raising=False)
    monkeypatch.delenv("RLPE_TMP_DIR", raising=False)
    configured_root = tmp_path / "configured-temp" / env_name.lower()
    monkeypatch.setenv(env_name, str(configured_root))
    calls = _record_temporary_directories(monkeypatch)

    _build_fixture_zip(tmp_path)

    assert len(calls) == 1
    assert Path(calls[0]["dir"]) == configured_root
    assert configured_root.is_dir()
    assert not calls[0]["path"].exists()


def test_full_zip_temp_dir_prefers_api_override_and_cleans_up_on_error(tmp_path: Path, monkeypatch):
    api_root = tmp_path / "api-temp"
    fallback_root = tmp_path / "fallback-temp"
    monkeypatch.setenv("RLPE_API_TEST_TMP", str(api_root))
    monkeypatch.setenv("RLPE_TMP_DIR", str(fallback_root))
    calls = _record_temporary_directories(monkeypatch)
    _, state, events = _make_fixture(tmp_path)

    with pytest.raises(pymupdf.FileNotFoundError):
        build_full_zip(
            state,
            tmp_path / "missing.pdf",
            metadata={
                "document_id": "doc1",
                "filename": "missing.pdf",
                "title": "Paper",
                "page_count": 1,
            },
            events=events,
            author_year="Author2026",
            source_paper="Paper",
        )

    assert len(calls) == 1
    assert Path(calls[0]["dir"]) == api_root
    assert api_root.is_dir()
    assert not fallback_root.exists()
    assert not calls[0]["path"].exists()


@pytest.mark.parametrize("revision", [1, 2])
def test_make_valid_package_produces_self_consistent_manifest(tmp_path: Path, revision: int):
    zip_path = make_valid_package(tmp_path / "package", revision=revision)

    with zipfile.ZipFile(zip_path) as archive:
        manifest = json.loads(archive.read(f"{ROOT}/manifest.json"))
        state_bytes = archive.read(STATE_PATH)
        events_bytes = archive.read(EVENTS_PATH)
        pdf_bytes = archive.read(PDF_PATH)

    assert manifest["revision"] == revision
    assert manifest["counts"]["regions"] == revision
    assert len(events_bytes.decode("utf-8").splitlines()) == revision
    assert manifest["content_sha256"] == content_digest(
        state_bytes.decode("utf-8"),
        events_bytes.decode("utf-8"),
        sha256_bytes(pdf_bytes),
    )
