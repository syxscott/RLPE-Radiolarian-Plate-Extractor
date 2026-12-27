from __future__ import annotations

import copy
import csv
import io
import json
import stat
import struct
import warnings
import zipfile
import zlib
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pymupdf
import pytest

import rlpe.annotation.package_validation as package_validation
from rlpe.annotation.db import apply_event, load_events, load_state, open_db
from rlpe.annotation.models import AnnotationEvent, AnnotationState
from rlpe.annotation.package_export import build_full_zip
from rlpe.annotation.package_manifest import canonical_json, content_digest, sha256_bytes
from rlpe.annotation.package_validation import (
    PackageValidationError,
    ValidatedPackage,
    validate_package,
)

ROOT = "paper"


def _region_event(
    event_id: str = "e1",
    base_revision: int = 0,
    timestamp: str = "2026-12-26T00:00:00Z",
) -> AnnotationEvent:
    return AnnotationEvent(
        event_id=event_id,
        document_id="doc1",
        aggregate_type="region",
        aggregate_id="r1",
        operation="create",
        payload={"page_id": "p1", "normalized_bbox": [0.1, 0.1, 0.2, 0.2]},
        base_revision=base_revision,
        timestamp=timestamp,
    )


def _card_event(
    event_id: str = "e2",
    base_revision: int = 1,
    timestamp: str = "2026-12-26T00:00:01Z",
) -> AnnotationEvent:
    return AnnotationEvent(
        event_id=event_id,
        document_id="doc1",
        aggregate_type="specimen_card",
        aggregate_id="s1",
        operation="create",
        payload={
            "page_id": "p1",
            "region_id": "r1",
            "genus": "Genus",
            "species": "species",
            "figure_label": "FIGURE 4",
            "specimen_number": "1",
        },
        base_revision=base_revision,
        timestamp=timestamp,
    )


def _two_step_events() -> list[AnnotationEvent]:
    return [_region_event(), _card_event()]


def _full_events() -> list[AnnotationEvent]:
    return [
        _region_event(),
        _card_event(),
        AnnotationEvent(
            event_id="e3",
            document_id="doc1",
            aggregate_type="specimen_card",
            aggregate_id="s1",
            operation="update",
            payload={"note": "revised"},
            base_revision=2,
            timestamp="2026-12-26T00:00:02Z",
        ),
        AnnotationEvent(
            event_id="e4",
            document_id="doc1",
            aggregate_type="evidence",
            aggregate_id="ev1",
            operation="create",
            payload={"specimen_id": "s1", "field": "value", "value": "42"},
            base_revision=3,
            timestamp="2026-12-26T00:00:03Z",
        ),
        AnnotationEvent(
            event_id="e5",
            document_id="doc1",
            aggregate_type="geo_context",
            aggregate_id="g1",
            operation="create",
            payload={"page_id": "p1", "formation": "Bed A"},
            base_revision=4,
            timestamp="2026-12-26T00:00:04Z",
        ),
        AnnotationEvent(
            event_id="e6",
            document_id="doc1",
            aggregate_type="geo_context",
            aggregate_id="g1",
            operation="delete",
            payload={},
            base_revision=5,
            timestamp="2026-12-26T00:00:05Z",
        ),
        AnnotationEvent(
            event_id="e7",
            document_id="doc1",
            aggregate_type="text_anchor",
            aggregate_id="t1",
            operation="create",
            payload={"page_id": "p1", "text": "species description"},
            base_revision=6,
            timestamp="2026-12-26T00:00:06Z",
        ),
    ]


def _build_package(
    root: Path,
    events: list[AnnotationEvent],
    *,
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
        state = load_state(conn, "doc1")
        stored_events = load_events(conn, "doc1")
    finally:
        conn.close()
    data = build_full_zip(
        state,
        pdf_path,
        metadata={
            "document_id": "doc1",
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


def make_valid_package(root: Path, *, revision: int = 1) -> Path:
    """Build a self-consistent complete ZIP package with revision 0, 1 or 2."""
    assert revision in {0, 1, 2}
    if revision == 0:
        events: list[AnnotationEvent] = []
    elif revision == 1:
        events = [_region_event()]
    else:
        events = _two_step_events()
    return _build_package(root, events)


@pytest.fixture(scope="module")
def base_package(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("base")
    return make_valid_package(root / "pkg", revision=2)


def _read_entries(zip_path: Path) -> dict[str, bytes]:
    with zipfile.ZipFile(zip_path) as archive:
        return {
            info.filename: archive.read(info) for info in archive.infolist() if not info.is_dir()
        }


def _write_entries(zip_path: Path, entries: dict[str, bytes]) -> Path:
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, data in entries.items():
            archive.writestr(name, data)
    return zip_path


def _manifest_csv_bytes(files: list[dict[str, Any]]) -> bytes:
    output = io.StringIO(newline="")
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(["path", "size", "sha256"])
    for entry in files:
        writer.writerow([entry["path"], entry["size"], entry["sha256"]])
    return output.getvalue().encode("utf-8")


def _manifest_path(entries: dict[str, bytes]) -> str:
    candidates = [name for name in entries if name.endswith("/manifest.json")]
    assert len(candidates) == 1, candidates
    return candidates[0]


def _rebuild_package(
    src: Path,
    dst: Path,
    *,
    replace: dict[str, bytes | None] | None = None,
    sync_manifest: bool = True,
    sync_content: bool = True,
    manifest_edit: Callable[[dict[str, Any]], None] | None = None,
    root_override: str | None = None,
) -> Path:
    entries = _read_entries(src)
    for name, data in (replace or {}).items():
        if data is None:
            entries.pop(name, None)
        else:
            entries[name] = data
    manifest_name = _manifest_path(entries)
    root = manifest_name.rsplit("/", 1)[0]
    manifest = json.loads(entries[manifest_name].decode("utf-8"))
    if sync_manifest:
        pdf_name = f"{root}/source/{manifest['filename']}"
        if pdf_name in entries:
            manifest["pdf_sha256"] = sha256_bytes(entries[pdf_name])
        kept = []
        for entry in manifest["files"]:
            payload = entries.get(entry["path"])
            if payload is None:
                continue
            kept.append(
                {
                    "path": entry["path"],
                    "size": len(payload),
                    "sha256": sha256_bytes(payload),
                }
            )
        manifest["files"] = kept
        if sync_content:
            state_name = f"{root}/data/state.json"
            events_name = f"{root}/data/events.jsonl"
            if state_name in entries and events_name in entries:
                manifest["content_sha256"] = content_digest(
                    entries[state_name].decode("utf-8"),
                    entries[events_name].decode("utf-8"),
                    manifest["pdf_sha256"],
                )
        entries[f"{root}/manifest.csv"] = _manifest_csv_bytes(manifest["files"])
    if manifest_edit is not None:
        manifest_edit(manifest)
    if root_override is not None and root_override != root:
        for entry in manifest["files"]:
            if entry["path"].startswith(f"{root}/"):
                entry["path"] = f"{root_override}{entry['path'][len(root) :]}"
        entries[f"{root}/manifest.csv"] = _manifest_csv_bytes(manifest["files"])
        entries = {
            (
                f"{root_override}{name[len(root) :]}" if name.startswith(f"{root}/") else name
            ): payload
            for name, payload in entries.items()
        }
        manifest_name = f"{root_override}/manifest.json"
    entries[manifest_name] = canonical_json(manifest).encode("utf-8")
    return _write_entries(dst, entries)


def _mutate(src: Path, tmp_path: Path, **kwargs: Any) -> Path:
    return _rebuild_package(src, tmp_path / "mutated" / "bad.zip", **kwargs)


def _state_bytes(zip_path: Path, edit: Callable[[dict[str, Any]], None]) -> bytes:
    entries = _read_entries(zip_path)
    state = json.loads(entries[f"{ROOT}/data/state.json"].decode("utf-8"))
    edit(state)
    return canonical_json(state).encode("utf-8")


def _events_bytes(zip_path: Path, edit: Callable[[list[dict[str, Any]]], None]) -> bytes:
    entries = _read_entries(zip_path)
    lines = entries[f"{ROOT}/data/events.jsonl"].decode("utf-8").splitlines()
    rows = [json.loads(line) for line in lines]
    edit(rows)
    return "".join(canonical_json(row) + "\n" for row in rows).encode("utf-8")


def _png_size(zip_path: Path, image_filename: str) -> tuple[int, int]:
    entries = _read_entries(zip_path)
    data = entries[f"{ROOT}/images/{image_filename}"]
    return struct.unpack(">II", data[16:24])


def _expect_error(zip_path: Path, extract_dir: Path, code: str) -> PackageValidationError:
    with pytest.raises(PackageValidationError) as excinfo:
        validate_package(zip_path, extract_dir)
    error = excinfo.value
    assert error.code == code, error.detail
    assert code in str(error)
    assert error.detail in str(error)
    return error


def test_validates_consistent_package(base_package: Path, tmp_path: Path):
    extract_dir = tmp_path / "out"
    package = validate_package(base_package, extract_dir)

    assert isinstance(package, ValidatedPackage)
    assert package.root == (extract_dir / ROOT).resolve()
    assert package.root.is_dir()
    assert package.manifest["document_id"] == "doc1"
    assert package.manifest["revision"] == 2
    assert package.manifest["filename"] == "paper.pdf"
    assert package.manifest["counts"]["specimen_cards"] == 1
    assert package.manifest["counts"]["regions"] == 1
    assert isinstance(package.state, AnnotationState)
    assert package.state.document_id == "doc1"
    assert package.state.revision == 2
    assert set(package.state.specimen_cards) == {"s1"}
    assert set(package.state.regions) == {"r1"}
    assert not hasattr(package.state, "filename")
    assert package.document == {
        "id": "doc1",
        "filename": "paper.pdf",
        "title": "Paper",
        "sha256": package.manifest["pdf_sha256"],
        "page_count": 1,
    }
    assert [event.event_id for event in package.events] == ["e1", "e2"]
    assert [event.base_revision for event in package.events] == [0, 1]
    assert all(isinstance(event, AnnotationEvent) for event in package.events)
    assert package.pdf_path == package.root / "source" / "paper.pdf"
    assert package.pdf_path.is_file()
    assert sha256_bytes(package.pdf_path.read_bytes()) == package.manifest["pdf_sha256"]
    state_text = (package.root / "data" / "state.json").read_text(encoding="utf-8")
    events_text = (package.root / "data" / "events.jsonl").read_text(encoding="utf-8")
    expected_digest = content_digest(state_text, events_text, package.manifest["pdf_sha256"])
    assert package.content_sha256 == package.manifest["content_sha256"] == expected_digest


def test_validates_revision_one_package_without_images(tmp_path: Path):
    zip_path = _build_package(tmp_path / "pkg", [_region_event()])
    package = validate_package(zip_path, tmp_path / "out")

    assert package.state.revision == 1
    assert package.state.specimen_cards == {}
    assert package.manifest["images"] == []
    assert len(package.events) == 1
    assert package.document["page_count"] == 1


def test_validates_package_with_all_aggregate_types_and_event_replay(tmp_path: Path):
    zip_path = _build_package(tmp_path / "pkg", _full_events())
    package = validate_package(zip_path, tmp_path / "out")

    assert package.state.revision == 7
    assert len(package.events) == 7
    card = package.state.specimen_cards["s1"]
    assert card["note"] == "revised"
    assert card["created_at"] == "2026-12-26T00:00:01Z"
    assert card["updated_at"] == "2026-12-26T00:00:02Z"
    assert package.state.evidence["ev1"]["value"] == "42"
    assert package.state.evidence["ev1"]["created_at"] == "2026-12-26T00:00:03Z"
    assert package.state.geo_contexts == {}
    assert package.state.text_anchors["t1"]["text"] == "species description"
    assert package.manifest["counts"] == {
        "specimen_cards": 1,
        "evidence": 1,
        "geo_contexts": 0,
        "regions": 1,
        "text_anchors": 1,
    }


def test_rejects_non_empty_extract_dir_and_preserves_content(base_package: Path, tmp_path: Path):
    extract_dir = tmp_path / "out"
    extract_dir.mkdir()
    (extract_dir / "stale.txt").write_text("old", encoding="utf-8")

    _expect_error(base_package, extract_dir, "invalid_extract_dir")

    assert sorted(item.name for item in extract_dir.iterdir()) == ["stale.txt"]
    assert (extract_dir / "stale.txt").read_text(encoding="utf-8") == "old"


def test_accepts_existing_empty_extract_dir(base_package: Path, tmp_path: Path):
    extract_dir = tmp_path / "out"
    extract_dir.mkdir()

    package = validate_package(base_package, extract_dir)

    assert extract_dir.is_dir()
    assert package.root == (extract_dir / ROOT).resolve()
    assert (package.root / "manifest.json").is_file()
    assert (package.root / "data" / "state.json").is_file()


def test_cleans_existing_empty_extract_dir_on_validation_failure(
    base_package: Path, tmp_path: Path
):
    bad = _mutate(
        base_package,
        tmp_path,
        replace={f"{ROOT}/data/validation.json": None},
        sync_manifest=False,
    )
    extract_dir = tmp_path / "out"
    extract_dir.mkdir()

    _expect_error(bad, extract_dir, "missing_required_file")

    assert extract_dir.is_dir()
    assert list(extract_dir.iterdir()) == []


def test_removes_newly_created_extract_dir_on_validation_failure(
    base_package: Path, tmp_path: Path
):
    bad = _mutate(
        base_package,
        tmp_path,
        replace={f"{ROOT}/data/validation.json": None},
        sync_manifest=False,
    )
    extract_dir = tmp_path / "out"

    _expect_error(bad, extract_dir, "missing_required_file")

    assert not extract_dir.exists()


def test_rejects_extract_dir_that_is_a_file(base_package: Path, tmp_path: Path):
    extract_dir = tmp_path / "out"
    extract_dir.write_text("keep", encoding="utf-8")

    _expect_error(base_package, extract_dir, "invalid_extract_dir")

    assert extract_dir.is_file()
    assert extract_dir.read_text(encoding="utf-8") == "keep"


def test_rejects_path_traversal(tmp_path: Path):
    zip_path = tmp_path / "bad.zip"
    with zipfile.ZipFile(zip_path, "w") as archive:
        archive.writestr("../escape.txt", "bad")
    _expect_error(zip_path, tmp_path / "out", "unsafe_member_path")
    assert not (tmp_path / "escape.txt").exists()


def test_rejects_minimal_invalid_archive_like_brief_snippet(tmp_path: Path):
    zip_path = tmp_path / "bad.zip"
    with zipfile.ZipFile(zip_path, "w") as archive:
        archive.writestr("package/manifest.json", "{}")
        archive.writestr("package/data/state.json", "{}")
    with pytest.raises(PackageValidationError):
        validate_package(zip_path, tmp_path / "out")


@pytest.mark.parametrize(
    "member",
    [
        "/abs.txt",
        "C:/evil.txt",
        "C:\\evil.txt",
        "\\\\server\\share\\file.txt",
        "../escape.txt",
        "paper/../../escape.txt",
        "..\\escape.txt",
        "paper/./state.json",
    ],
)
def test_rejects_unsafe_member_paths(tmp_path: Path, member: str):
    zip_path = tmp_path / "bad.zip"
    with zipfile.ZipFile(zip_path, "w") as archive:
        archive.writestr(zipfile.ZipInfo(member), b"bad")
    _expect_error(zip_path, tmp_path / "out", "unsafe_member_path")


def test_rejects_symlink_member(tmp_path: Path):
    zip_path = tmp_path / "symlink.zip"
    with zipfile.ZipFile(zip_path, "w") as archive:
        archive.writestr(f"{ROOT}/manifest.json", b"{}")
        info = zipfile.ZipInfo(f"{ROOT}/link.txt")
        info.create_system = 3
        info.external_attr = (stat.S_IFLNK | 0o777) << 16
        archive.writestr(info, "target")
    _expect_error(zip_path, tmp_path / "out", "symlink_member")


def test_rejects_encrypted_member(tmp_path: Path):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr(f"{ROOT}/manifest.json", b"{}")
    data = bytearray(buffer.getvalue())
    index = data.find(b"PK\x01\x02")
    assert index != -1
    data[index + 8] |= 0x01
    zip_path = tmp_path / "encrypted.zip"
    zip_path.write_bytes(bytes(data))

    _expect_error(zip_path, tmp_path / "out", "encrypted_member")


def test_rejects_duplicate_member(tmp_path: Path):
    zip_path = tmp_path / "duplicate.zip"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        with zipfile.ZipFile(zip_path, "w") as archive:
            archive.writestr(f"{ROOT}/manifest.json", b"{}")
            archive.writestr(f"{ROOT}/manifest.json", b"{}")
    _expect_error(zip_path, tmp_path / "out", "duplicate_member")


def test_rejects_duplicate_member_case_insensitive(tmp_path: Path):
    zip_path = tmp_path / "duplicate-case.zip"
    with zipfile.ZipFile(zip_path, "w") as archive:
        archive.writestr(f"{ROOT}/data/state.json", b"{}")
        archive.writestr(f"{ROOT.upper()}/DATA/STATE.JSON", b"{}")
    _expect_error(zip_path, tmp_path / "out", "duplicate_member")


def test_rejects_too_many_members(base_package: Path, tmp_path: Path, monkeypatch):
    monkeypatch.setattr(package_validation, "MAX_MEMBERS", 3)
    _expect_error(base_package, tmp_path / "out", "too_many_members")


def test_rejects_archive_too_large(base_package: Path, tmp_path: Path, monkeypatch):
    monkeypatch.setattr(package_validation, "MAX_ARCHIVE_BYTES", 16)
    _expect_error(base_package, tmp_path / "out", "archive_too_large")


def test_rejects_extracted_too_large(base_package: Path, tmp_path: Path, monkeypatch):
    monkeypatch.setattr(package_validation, "MAX_EXTRACTED_BYTES", 100)
    _expect_error(base_package, tmp_path / "out", "extracted_too_large")


def test_rejects_invalid_zip_bytes(tmp_path: Path):
    zip_path = tmp_path / "broken.zip"
    zip_path.write_bytes(b"not a zip archive")
    _expect_error(zip_path, tmp_path / "out", "invalid_zip")


def test_rejects_missing_archive_file(tmp_path: Path):
    _expect_error(tmp_path / "missing.zip", tmp_path / "out", "invalid_zip")


def test_rejects_extract_dir_containing_archive(base_package: Path, tmp_path: Path):
    _expect_error(base_package, base_package.parent, "invalid_extract_dir")
    assert base_package.is_file()


def test_rejects_archive_without_root_manifest(tmp_path: Path):
    zip_path = _write_entries(
        tmp_path / "flat.zip",
        {"manifest.json": b"{}", "data/state.json": b"{}"},
    )
    _expect_error(zip_path, tmp_path / "out", "invalid_package_layout")


def test_rejects_root_directory_not_matching_pdf_stem(base_package: Path, tmp_path: Path):
    bad = _mutate(base_package, tmp_path, root_override="wrong")
    _expect_error(bad, tmp_path / "out", "invalid_package_layout")


def test_rejects_missing_required_file(base_package: Path, tmp_path: Path):
    bad = _mutate(
        base_package,
        tmp_path,
        replace={f"{ROOT}/data/validation.json": None},
        sync_manifest=False,
    )
    _expect_error(bad, tmp_path / "out", "missing_required_file")


def test_rejects_missing_manifest_csv(base_package: Path, tmp_path: Path):
    bad = _mutate(
        base_package,
        tmp_path,
        replace={f"{ROOT}/manifest.csv": None},
        sync_manifest=False,
    )
    _expect_error(bad, tmp_path / "out", "missing_required_file")


def test_rejects_manifest_csv_mismatch(base_package: Path, tmp_path: Path):
    entries = _read_entries(base_package)
    lines = entries[f"{ROOT}/manifest.csv"].decode("utf-8").splitlines(keepends=True)
    tampered = "".join(lines[:-1]).encode("utf-8")
    bad = _mutate(
        base_package,
        tmp_path,
        replace={f"{ROOT}/manifest.csv": tampered},
        sync_manifest=False,
    )
    _expect_error(bad, tmp_path / "out", "manifest_csv_mismatch")


def test_rejects_unsupported_format_version(base_package: Path, tmp_path: Path):
    bad = _mutate(
        base_package,
        tmp_path,
        manifest_edit=lambda manifest: manifest.update(format_version=2),
    )
    _expect_error(bad, tmp_path / "out", "unsupported_format_version")


def test_rejects_invalid_manifest_structure(base_package: Path, tmp_path: Path):
    entries = _read_entries(base_package)
    entries[f"{ROOT}/manifest.json"] = b"{}"
    bad = _write_entries(tmp_path / "mutated" / "bad.zip", entries)
    _expect_error(bad, tmp_path / "out", "invalid_manifest")


def test_rejects_manifest_with_non_finite_number(base_package: Path, tmp_path: Path):
    entries = _read_entries(base_package)
    entries[f"{ROOT}/manifest.json"] = b'{"format_version": NaN}'
    bad = _write_entries(tmp_path / "mutated" / "bad.zip", entries)
    _expect_error(bad, tmp_path / "out", "invalid_manifest")


def test_rejects_manifest_files_missing_state_entry(base_package: Path, tmp_path: Path):
    def remove_state(manifest: dict[str, Any]) -> None:
        manifest["files"] = [
            entry for entry in manifest["files"] if entry["path"] != f"{ROOT}/data/state.json"
        ]

    bad = _mutate(base_package, tmp_path, manifest_edit=remove_state)
    _expect_error(bad, tmp_path / "out", "invalid_manifest")


def test_rejects_size_mismatch(base_package: Path, tmp_path: Path):
    def bump_size(manifest: dict[str, Any]) -> None:
        manifest["files"][0]["size"] = manifest["files"][0]["size"] + 1

    bad = _mutate(base_package, tmp_path, manifest_edit=bump_size)
    _expect_error(bad, tmp_path / "out", "size_mismatch")


def test_rejects_hash_mismatch(base_package: Path, tmp_path: Path):
    entries = _read_entries(base_package)
    original = entries[f"{ROOT}/data/validation.json"]
    tampered = original[:-1] + b" "
    assert len(tampered) == len(original)
    bad = _mutate(
        base_package,
        tmp_path,
        replace={f"{ROOT}/data/validation.json": tampered},
        sync_manifest=False,
    )
    _expect_error(bad, tmp_path / "out", "hash_mismatch")


def test_rejects_pdf_sha256_mismatch(base_package: Path, tmp_path: Path):
    bad = _mutate(
        base_package,
        tmp_path,
        manifest_edit=lambda manifest: manifest.update(pdf_sha256="0" * 64),
    )
    _expect_error(bad, tmp_path / "out", "hash_mismatch")


def test_rejects_unexpected_member(base_package: Path, tmp_path: Path):
    bad = _mutate(
        base_package,
        tmp_path,
        replace={f"{ROOT}/notes.txt": b"extra"},
        sync_manifest=True,
    )
    _expect_error(bad, tmp_path / "out", "unexpected_member")


def test_rejects_file_outside_package_root(base_package: Path, tmp_path: Path):
    bad = _mutate(
        base_package,
        tmp_path,
        replace={"outside.txt": b"extra"},
        sync_manifest=True,
    )
    _expect_error(bad, tmp_path / "out", "unexpected_member")


def test_rejects_source_pdf_filename_mismatch(base_package: Path, tmp_path: Path):
    bad = _mutate(
        base_package,
        tmp_path,
        manifest_edit=lambda manifest: manifest.update(filename="paper.PDF"),
    )
    _expect_error(bad, tmp_path / "out", "missing_required_file")


def test_rejects_content_sha256_mismatch(base_package: Path, tmp_path: Path):
    bad = _mutate(
        base_package,
        tmp_path,
        sync_content=False,
        manifest_edit=lambda manifest: manifest.update(content_sha256="0" * 64),
    )
    _expect_error(bad, tmp_path / "out", "content_sha256_mismatch")


def test_rejects_invalid_pdf(base_package: Path, tmp_path: Path):
    bad = _mutate(
        base_package,
        tmp_path,
        replace={f"{ROOT}/source/paper.pdf": b"not a pdf"},
    )
    _expect_error(bad, tmp_path / "out", "invalid_pdf")


def test_rejects_encrypted_pdf(base_package: Path, tmp_path: Path):
    with pymupdf.open() as doc:
        doc.new_page(width=612, height=792)
        encrypted = doc.tobytes(
            encryption=pymupdf.PDF_ENCRYPT_AES_256,
            owner_pw="owner",
            user_pw="user",
        )
    bad = _mutate(
        base_package,
        tmp_path,
        replace={f"{ROOT}/source/paper.pdf": encrypted},
    )
    _expect_error(bad, tmp_path / "out", "invalid_pdf")


def test_rejects_page_count_mismatch(base_package: Path, tmp_path: Path):
    bad = _mutate(
        base_package,
        tmp_path,
        manifest_edit=lambda manifest: manifest.update(page_count=2),
    )
    _expect_error(bad, tmp_path / "out", "page_count_mismatch")


def test_rejects_non_finite_state_number(base_package: Path, tmp_path: Path):
    text = (
        '{"document_id":"doc1","evidence":{},"filename":"paper.pdf","geo_contexts":{},'
        '"regions":{"r1":{"page_id":"p1","value":NaN}},"revision":2,"specimen_cards":{},'
        '"text_anchors":{},"title":"Paper"}'
    )
    bad = _mutate(
        base_package,
        tmp_path,
        replace={f"{ROOT}/data/state.json": text.encode("utf-8")},
    )
    _expect_error(bad, tmp_path / "out", "invalid_state")


def test_rejects_manifest_revision_mismatch_with_state(base_package: Path, tmp_path: Path):
    bad = _mutate(
        base_package,
        tmp_path,
        manifest_edit=lambda manifest: manifest.update(revision=3),
    )
    _expect_error(bad, tmp_path / "out", "state_mismatch")


def test_rejects_manifest_counts_mismatch(base_package: Path, tmp_path: Path):
    def edit_counts(manifest: dict[str, Any]) -> None:
        manifest["counts"]["specimen_cards"] = 0

    bad = _mutate(base_package, tmp_path, manifest_edit=edit_counts)
    _expect_error(bad, tmp_path / "out", "count_mismatch")


def test_rejects_manifest_document_id_mismatch(base_package: Path, tmp_path: Path):
    bad = _mutate(
        base_package,
        tmp_path,
        manifest_edit=lambda manifest: manifest.update(document_id="doc2"),
    )
    _expect_error(bad, tmp_path / "out", "state_mismatch")


def test_rejects_state_filename_mismatch(base_package: Path, tmp_path: Path):
    payload = _state_bytes(base_package, lambda state: state.update(filename="other.pdf"))
    bad = _mutate(base_package, tmp_path, replace={f"{ROOT}/data/state.json": payload})
    _expect_error(bad, tmp_path / "out", "state_mismatch")


def test_rejects_state_title_mismatch(base_package: Path, tmp_path: Path):
    payload = _state_bytes(base_package, lambda state: state.update(title="Other"))
    bad = _mutate(base_package, tmp_path, replace={f"{ROOT}/data/state.json": payload})
    _expect_error(bad, tmp_path / "out", "state_mismatch")


def test_rejects_state_diverging_from_replayed_events(base_package: Path, tmp_path: Path):
    payload = _state_bytes(
        base_package,
        lambda state: state["specimen_cards"]["s1"].update(genus="Different"),
    )
    bad = _mutate(base_package, tmp_path, replace={f"{ROOT}/data/state.json": payload})
    _expect_error(bad, tmp_path / "out", "state_mismatch")


def test_rejects_missing_last_event(base_package: Path, tmp_path: Path):
    payload = _events_bytes(base_package, lambda rows: rows.pop())
    bad = _mutate(base_package, tmp_path, replace={f"{ROOT}/data/events.jsonl": payload})
    _expect_error(bad, tmp_path / "out", "stale_event_chain")


def test_rejects_base_revision_gap(base_package: Path, tmp_path: Path):
    payload = _events_bytes(base_package, lambda rows: rows[1].update(base_revision=0))
    bad = _mutate(base_package, tmp_path, replace={f"{ROOT}/data/events.jsonl": payload})
    _expect_error(bad, tmp_path / "out", "stale_event_chain")


def test_rejects_duplicate_event_id(base_package: Path, tmp_path: Path):
    payload = _events_bytes(base_package, lambda rows: rows[1].update(event_id="e1"))
    bad = _mutate(base_package, tmp_path, replace={f"{ROOT}/data/events.jsonl": payload})
    _expect_error(bad, tmp_path / "out", "duplicate_event_id")


def test_rejects_create_of_existing_aggregate(base_package: Path, tmp_path: Path):
    def duplicate_create(rows: list[dict[str, Any]]) -> None:
        rows[1].update(
            aggregate_type="region",
            aggregate_id="r1",
            operation="create",
            payload={"page_id": "p1", "normalized_bbox": [0.3, 0.3, 0.4, 0.4]},
        )

    payload = _events_bytes(base_package, duplicate_create)
    bad = _mutate(base_package, tmp_path, replace={f"{ROOT}/data/events.jsonl": payload})
    _expect_error(bad, tmp_path / "out", "stale_event_chain")


def test_rejects_update_of_missing_aggregate(base_package: Path, tmp_path: Path):
    def update_missing(rows: list[dict[str, Any]]) -> None:
        rows[1].update(
            aggregate_type="region",
            aggregate_id="r9",
            operation="update",
            payload={"normalized_bbox": [0.3, 0.3, 0.4, 0.4]},
        )

    payload = _events_bytes(base_package, update_missing)
    bad = _mutate(base_package, tmp_path, replace={f"{ROOT}/data/events.jsonl": payload})
    _expect_error(bad, tmp_path / "out", "stale_event_chain")


def test_rejects_unsupported_aggregate_type(base_package: Path, tmp_path: Path):
    payload = _events_bytes(base_package, lambda rows: rows[1].update(aggregate_type="bogus"))
    bad = _mutate(base_package, tmp_path, replace={f"{ROOT}/data/events.jsonl": payload})
    _expect_error(bad, tmp_path / "out", "stale_event_chain")


def test_rejects_event_document_id_mismatch(base_package: Path, tmp_path: Path):
    payload = _events_bytes(base_package, lambda rows: rows[1].update(document_id="doc2"))
    bad = _mutate(base_package, tmp_path, replace={f"{ROOT}/data/events.jsonl": payload})
    _expect_error(bad, tmp_path / "out", "state_mismatch")


def test_rejects_non_finite_event_payload(base_package: Path, tmp_path: Path):
    line = (
        '{"aggregate_id":"r1","aggregate_type":"region","base_revision":0,'
        '"document_id":"doc1","event_id":"e1","operation":"create",'
        '"payload":{"value":NaN},"timestamp":"2026-12-26T00:00:00Z"}\n'
    )
    bad = _mutate(
        base_package,
        tmp_path,
        replace={f"{ROOT}/data/events.jsonl": line.encode("utf-8")},
    )
    _expect_error(bad, tmp_path / "out", "invalid_events")


def test_rejects_pixel_bbox_out_of_bounds(base_package: Path, tmp_path: Path):
    entries = _read_entries(base_package)
    manifest = json.loads(entries[f"{ROOT}/manifest.json"].decode("utf-8"))
    width, height = _png_size(base_package, manifest["images"][0]["filename"])

    def overflow(image_manifest: dict[str, Any]) -> None:
        image_manifest["images"][0]["pixel_bbox"] = [0.0, 0.0, float(width + 5), float(height)]

    bad = _mutate(base_package, tmp_path, manifest_edit=overflow)
    _expect_error(bad, tmp_path / "out", "pixel_bbox_out_of_bounds")


def test_rejects_non_positive_pixel_bbox(base_package: Path, tmp_path: Path):
    bad = _mutate(
        base_package,
        tmp_path,
        manifest_edit=lambda manifest: manifest["images"][0].update(
            pixel_bbox=[10.0, 10.0, 10.0, 20.0]
        ),
    )
    _expect_error(bad, tmp_path / "out", "pixel_bbox_out_of_bounds")


def test_rejects_normalized_bbox_mismatch(base_package: Path, tmp_path: Path):
    bad = _mutate(
        base_package,
        tmp_path,
        manifest_edit=lambda manifest: manifest["images"][0].update(
            normalized_bbox=[0.11, 0.1, 0.2, 0.2]
        ),
    )
    _expect_error(bad, tmp_path / "out", "image_geometry_mismatch")


def test_rejects_normalized_bbox_out_of_range(base_package: Path, tmp_path: Path):
    bad = _mutate(
        base_package,
        tmp_path,
        manifest_edit=lambda manifest: manifest["images"][0].update(
            normalized_bbox=[0.1, 0.1, 1.5, 0.2]
        ),
    )
    _expect_error(bad, tmp_path / "out", "image_geometry_mismatch")


def test_rejects_pdf_bbox_mismatch(base_package: Path, tmp_path: Path):
    bad = _mutate(
        base_package,
        tmp_path,
        manifest_edit=lambda manifest: manifest["images"][0].update(
            pdf_bbox=[60.0, 633.6, 122.4, 712.8]
        ),
    )
    _expect_error(bad, tmp_path / "out", "image_geometry_mismatch")


def test_rejects_page_no_mismatch(base_package: Path, tmp_path: Path):
    bad = _mutate(
        base_package,
        tmp_path,
        manifest_edit=lambda manifest: manifest["images"][0].update(page_no=2),
    )
    _expect_error(bad, tmp_path / "out", "image_geometry_mismatch")


def test_rejects_unknown_specimen_id(base_package: Path, tmp_path: Path):
    bad = _mutate(
        base_package,
        tmp_path,
        manifest_edit=lambda manifest: manifest["images"][0].update(specimen_id="s9"),
    )
    _expect_error(bad, tmp_path / "out", "image_geometry_mismatch")


def test_rejects_unknown_region_id(base_package: Path, tmp_path: Path):
    bad = _mutate(
        base_package,
        tmp_path,
        manifest_edit=lambda manifest: manifest["images"][0].update(region_id="r9"),
    )
    _expect_error(bad, tmp_path / "out", "image_geometry_mismatch")


def test_rejects_duplicate_image_filename(base_package: Path, tmp_path: Path):
    def duplicate(manifest: dict[str, Any]) -> None:
        manifest["images"].append(copy.deepcopy(manifest["images"][0]))

    bad = _mutate(base_package, tmp_path, manifest_edit=duplicate)
    _expect_error(bad, tmp_path / "out", "duplicate_image")


def test_rejects_unregistered_image(base_package: Path, tmp_path: Path):
    bad = _mutate(
        base_package,
        tmp_path,
        manifest_edit=lambda manifest: manifest.update(images=[]),
    )
    _expect_error(bad, tmp_path / "out", "unregistered_image")


def test_rejects_unregistered_extra_image_file(base_package: Path, tmp_path: Path):
    bad = _mutate(
        base_package,
        tmp_path,
        replace={f"{ROOT}/images/extra.png": b"\x89PNG\r\n\x1a\n"},
        sync_manifest=True,
    )
    _expect_error(bad, tmp_path / "out", "unregistered_image")


def test_rejects_missing_image_file(base_package: Path, tmp_path: Path):
    entries = _read_entries(base_package)
    manifest = json.loads(entries[f"{ROOT}/manifest.json"].decode("utf-8"))
    png_path = f"{ROOT}/images/{manifest['images'][0]['filename']}"
    bad = _mutate(base_package, tmp_path, replace={png_path: None}, sync_manifest=True)
    _expect_error(bad, tmp_path / "out", "missing_required_file")


def test_rejects_corrupt_png(base_package: Path, tmp_path: Path):
    entries = _read_entries(base_package)
    manifest = json.loads(entries[f"{ROOT}/manifest.json"].decode("utf-8"))
    png_path = f"{ROOT}/images/{manifest['images'][0]['filename']}"
    bad = _mutate(
        base_package,
        tmp_path,
        replace={png_path: b"not a png"},
        sync_manifest=True,
    )
    _expect_error(bad, tmp_path / "out", "invalid_image")


def test_make_valid_package_helper_is_self_consistent(tmp_path: Path):
    zero = make_valid_package(tmp_path / "zero", revision=0)
    first = make_valid_package(tmp_path / "one", revision=1)
    second = make_valid_package(tmp_path / "two", revision=2)
    package_zero = validate_package(zero, tmp_path / "out0")
    package_one = validate_package(first, tmp_path / "out1")
    package_two = validate_package(second, tmp_path / "out2")
    assert package_zero.state.revision == 0
    assert package_one.state.revision == 1
    assert package_two.state.revision == 2
    assert package_two.state.specimen_cards.keys() == {"s1"}
    assert package_one.content_sha256 != package_two.content_sha256


def _corrupt_stored_member(zip_path: Path, target_name: str) -> None:
    data = bytearray(zip_path.read_bytes())
    offset = 0
    while True:
        index = data.find(b"PK\x03\x04", offset)
        if index == -1:
            break
        name_length = int.from_bytes(data[index + 26 : index + 28], "little")
        extra_length = int.from_bytes(data[index + 28 : index + 30], "little")
        compressed_size = int.from_bytes(data[index + 18 : index + 22], "little")
        name_start = index + 30
        name = data[name_start : name_start + name_length].decode("utf-8")
        data_start = name_start + name_length + extra_length
        if name == target_name and compressed_size > 0:
            data[data_start] ^= 0xFF
        offset = data_start + max(compressed_size, 0)
        if offset <= index:
            offset = index + 4
    zip_path.write_bytes(bytes(data))


def _make_crc_failing_zip(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_STORED) as archive:
        archive.writestr(f"{ROOT}/manifest.json", b"{}")
        archive.writestr(f"{ROOT}/data/bad.txt", b"hello")
    _corrupt_stored_member(path, f"{ROOT}/data/bad.txt")
    return path


def _rewrite_png_dimensions(data: bytes, width: int, height: int) -> bytes:
    raw = bytearray(data)
    assert raw[12:16] == b"IHDR"
    raw[16:20] = width.to_bytes(4, "big")
    raw[20:24] = height.to_bytes(4, "big")
    crc = zlib.crc32(bytes(raw[12:29])) & 0xFFFFFFFF
    raw[29:33] = crc.to_bytes(4, "big")
    return bytes(raw)


def test_validates_revision_zero_package_with_empty_events(tmp_path: Path):
    zip_path = make_valid_package(tmp_path / "pkg0", revision=0)
    package = validate_package(zip_path, tmp_path / "out")

    assert package.state.revision == 0
    assert package.state.specimen_cards == {}
    assert package.state.regions == {}
    assert package.events == []
    assert package.manifest["revision"] == 0
    assert package.manifest["images"] == []
    assert (package.root / "data" / "events.jsonl").read_bytes() == b""


def test_rejects_validation_json_trailing_space_alias_attack(base_package: Path, tmp_path: Path):
    entries = _read_entries(base_package)
    alias = f"{ROOT}/data/validation.json "
    entries[alias] = b"{}"
    manifest_name = _manifest_path(entries)
    manifest = json.loads(entries[manifest_name].decode("utf-8"))
    manifest["files"].append({"path": alias, "size": 2, "sha256": sha256_bytes(b"{}")})
    entries[f"{ROOT}/manifest.csv"] = _manifest_csv_bytes(manifest["files"])
    entries[manifest_name] = canonical_json(manifest).encode("utf-8")
    bad = _write_entries(tmp_path / "mutated" / "bad.zip", entries)

    _expect_error(bad, tmp_path / "out", "unsafe_member_path")


@pytest.mark.parametrize(
    "member",
    [
        f"{ROOT}/data/validation.json ",
        f"{ROOT}/data/state.json.",
        f"{ROOT}/data/state.json ",
        f"{ROOT}/images/extra.png ",
        f"{ROOT}/data./state.json",
        f"{ROOT} /data/state.json",
    ],
)
def test_rejects_member_components_with_trailing_dot_or_space(tmp_path: Path, member: str):
    zip_path = tmp_path / "alias.zip"
    with zipfile.ZipFile(zip_path, "w") as archive:
        archive.writestr(zipfile.ZipInfo(f"{ROOT}/manifest.json"), b"{}")
        archive.writestr(zipfile.ZipInfo(member), b"{}")
    _expect_error(zip_path, tmp_path / "out", "unsafe_member_path")


@pytest.mark.parametrize(
    "member",
    [
        f"{ROOT}/data/NUL",
        f"{ROOT}/data/NUL.txt",
        f"{ROOT}/data/con.pdf",
        f"{ROOT}/data/COM1.txt",
        f"{ROOT}/data/LPT9",
        f"{ROOT}/data/AUX .txt",
        f"{ROOT}/data/PRN.log",
    ],
)
def test_rejects_windows_reserved_device_member_names(tmp_path: Path, member: str):
    zip_path = tmp_path / "reserved.zip"
    with zipfile.ZipFile(zip_path, "w") as archive:
        archive.writestr(zipfile.ZipInfo(f"{ROOT}/manifest.json"), b"{}")
        archive.writestr(zipfile.ZipInfo(member), b"{}")
    _expect_error(zip_path, tmp_path / "out", "unsafe_member_path")


@pytest.mark.parametrize("alias", ["paper.pdf ", "NUL.pdf", "CON", "bad?.pdf", "aux.txt"])
def test_rejects_unsafe_manifest_filename_aliases(base_package: Path, tmp_path: Path, alias: str):
    bad = _mutate(
        base_package,
        tmp_path,
        manifest_edit=lambda manifest: manifest.update(filename=alias),
    )
    _expect_error(bad, tmp_path / "out", "invalid_manifest")


@pytest.mark.parametrize("alias", ["NUL.png", "image.png ", "bad?.png", "COM1"])
def test_rejects_unsafe_image_filename_aliases(base_package: Path, tmp_path: Path, alias: str):
    def edit(manifest: dict[str, Any]) -> None:
        manifest["images"][0]["filename"] = alias

    bad = _mutate(base_package, tmp_path, manifest_edit=edit)
    _expect_error(bad, tmp_path / "out", "invalid_manifest")


def test_rejects_manifest_files_trailing_space_alias(base_package: Path, tmp_path: Path):
    def append_alias(manifest: dict[str, Any]) -> None:
        manifest["files"].append(
            {
                "path": f"{ROOT}/data/validation.json ",
                "size": 2,
                "sha256": sha256_bytes(b"{}"),
            }
        )

    bad = _mutate(base_package, tmp_path, manifest_edit=append_alias)
    _expect_error(bad, tmp_path / "out", "invalid_manifest")


def test_rejects_manifest_files_reserved_device_name(base_package: Path, tmp_path: Path):
    def append_reserved(manifest: dict[str, Any]) -> None:
        manifest["files"].append(
            {"path": f"{ROOT}/data/NUL.txt", "size": 0, "sha256": sha256_bytes(b"")}
        )

    bad = _mutate(base_package, tmp_path, manifest_edit=append_reserved)
    _expect_error(bad, tmp_path / "out", "invalid_manifest")


def test_rejects_manifest_files_normalized_duplicate_path(base_package: Path, tmp_path: Path):
    def append_duplicate(manifest: dict[str, Any]) -> None:
        existing = manifest["files"][0]
        manifest["files"].append(
            {
                "path": existing["path"].replace("state.json", "STATE.JSON"),
                "size": existing["size"],
                "sha256": existing["sha256"],
            }
        )

    bad = _mutate(base_package, tmp_path, manifest_edit=append_duplicate)
    _expect_error(bad, tmp_path / "out", "invalid_manifest")


@pytest.mark.parametrize(
    "relative",
    [
        "data/annotations.jsonl",
        "data/annotations-rlpe.jsonl",
        "data/specimens.csv",
        "data/evidence.csv",
        "data/geo_contexts.csv",
        "data/annotations.xlsx",
        "data/validation.json",
    ],
)
def test_rejects_consistently_removed_derived_file(
    base_package: Path, tmp_path: Path, relative: str
):
    bad = _mutate(
        base_package,
        tmp_path,
        replace={f"{ROOT}/{relative}": None},
        sync_manifest=True,
    )
    _expect_error(bad, tmp_path / "out", "missing_required_file")


@pytest.mark.parametrize("relative", ["data/annotations.jsonl", "data/validation.json"])
def test_rejects_unlisted_derived_file(base_package: Path, tmp_path: Path, relative: str):
    target = f"{ROOT}/{relative}"

    def drop_entry(manifest: dict[str, Any]) -> None:
        manifest["files"] = [entry for entry in manifest["files"] if entry["path"] != target]

    bad = _mutate(base_package, tmp_path, manifest_edit=drop_entry)
    _expect_error(bad, tmp_path / "out", "invalid_manifest")


def test_cleans_new_extract_dir_after_mid_extraction_failure(tmp_path: Path):
    zip_path = _make_crc_failing_zip(tmp_path / "crc.zip")
    extract_dir = tmp_path / "out"

    _expect_error(zip_path, extract_dir, "invalid_zip")

    assert not extract_dir.exists()


def test_cleans_existing_empty_extract_dir_after_mid_extraction_failure(tmp_path: Path):
    zip_path = _make_crc_failing_zip(tmp_path / "crc.zip")
    extract_dir = tmp_path / "out"
    extract_dir.mkdir()

    _expect_error(zip_path, extract_dir, "invalid_zip")

    assert extract_dir.is_dir()
    assert list(extract_dir.iterdir()) == []


def test_png_dimensions_streams_without_reading_whole_file(
    base_package: Path, tmp_path: Path, monkeypatch
):
    entries = _read_entries(base_package)
    manifest = json.loads(entries[f"{ROOT}/manifest.json"].decode("utf-8"))
    filename = manifest["images"][0]["filename"]
    png_path = tmp_path / filename
    png_path.write_bytes(entries[f"{ROOT}/images/{filename}"])
    width, height = _png_size(base_package, filename)

    def forbid_read_bytes(self):
        raise AssertionError("_png_dimensions must not call Path.read_bytes")

    monkeypatch.setattr(Path, "read_bytes", forbid_read_bytes)
    assert package_validation._png_dimensions(png_path) == (width, height)


def test_validate_package_never_reads_png_whole_file(
    base_package: Path, tmp_path: Path, monkeypatch
):
    original_read_bytes = Path.read_bytes

    def guarded_read_bytes(self):
        if self.suffix.lower() == ".png":
            raise AssertionError("PNG files must not be read with Path.read_bytes")
        return original_read_bytes(self)

    monkeypatch.setattr(Path, "read_bytes", guarded_read_bytes)
    package = validate_package(base_package, tmp_path / "out")
    assert package.pdf_path.is_file()


def _png_variant(base_package: Path, mode: str) -> bytes:
    entries = _read_entries(base_package)
    manifest = json.loads(entries[f"{ROOT}/manifest.json"].decode("utf-8"))
    filename = manifest["images"][0]["filename"]
    data = entries[f"{ROOT}/images/{filename}"]
    if mode == "truncated":
        return data[:30]
    if mode == "bad_crc":
        raw = bytearray(data)
        index = raw.find(b"IDAT")
        assert index != -1
        raw[index + 4] ^= 0xFF
        return bytes(raw)
    if mode == "trailing":
        return data + b"\x00"
    if mode == "missing_iend":
        return data[:-12]
    raise AssertionError(mode)


@pytest.mark.parametrize("mode", ["truncated", "bad_crc", "trailing", "missing_iend"])
def test_rejects_structurally_corrupt_png(base_package: Path, tmp_path: Path, mode: str):
    entries = _read_entries(base_package)
    manifest = json.loads(entries[f"{ROOT}/manifest.json"].decode("utf-8"))
    filename = manifest["images"][0]["filename"]
    png_path = f"{ROOT}/images/{filename}"
    bad = _mutate(
        base_package,
        tmp_path,
        replace={png_path: _png_variant(base_package, mode)},
        sync_manifest=True,
    )
    _expect_error(bad, tmp_path / "out", "invalid_image")


@pytest.mark.parametrize("edit_name", ["wrong_value", "extra_key", "missing_key", "not_object"])
def test_rejects_geometry_schema_mismatch(base_package: Path, tmp_path: Path, edit_name: str):
    def edit(manifest: dict[str, Any]) -> None:
        if edit_name == "wrong_value":
            manifest["geometry_schema"]["pixel_bbox"] = "wrong"
        elif edit_name == "extra_key":
            manifest["geometry_schema"]["viewport_bbox"] = "extra"
        elif edit_name == "missing_key":
            manifest["geometry_schema"].pop("pdf_bbox")
        else:
            manifest["geometry_schema"] = []

    bad = _mutate(base_package, tmp_path, manifest_edit=edit)
    _expect_error(bad, tmp_path / "out", "invalid_manifest")


def test_rejects_non_canonical_manifest(base_package: Path, tmp_path: Path):
    entries = _read_entries(base_package)
    manifest_name = _manifest_path(entries)
    manifest = json.loads(entries[manifest_name].decode("utf-8"))
    entries[manifest_name] = json.dumps(manifest, indent=2).encode("utf-8")
    bad = _write_entries(tmp_path / "mutated" / "bad.zip", entries)

    _expect_error(bad, tmp_path / "out", "invalid_manifest")


def test_rejects_duplicate_keys_in_manifest(base_package: Path, tmp_path: Path):
    entries = _read_entries(base_package)
    entries[_manifest_path(entries)] = b'{"format_version":1,"format_version":1}'
    bad = _write_entries(tmp_path / "mutated" / "bad.zip", entries)

    _expect_error(bad, tmp_path / "out", "invalid_manifest")


def test_rejects_duplicate_keys_in_state(base_package: Path, tmp_path: Path):
    duplicate_state = b'{"document_id":"doc1","document_id":"doc2"}'
    bad = _mutate(
        base_package,
        tmp_path,
        replace={f"{ROOT}/data/state.json": duplicate_state},
    )
    _expect_error(bad, tmp_path / "out", "invalid_state")


def test_rejects_duplicate_keys_in_events(base_package: Path, tmp_path: Path):
    duplicate_event = b'{"event_id":"e1","event_id":"e1"}\n'
    bad = _mutate(
        base_package,
        tmp_path,
        replace={f"{ROOT}/data/events.jsonl": duplicate_event},
    )
    _expect_error(bad, tmp_path / "out", "invalid_events")


def test_rejects_forged_png_dimensions(base_package: Path, tmp_path: Path):
    entries = _read_entries(base_package)
    manifest = json.loads(entries[f"{ROOT}/manifest.json"].decode("utf-8"))
    filename = manifest["images"][0]["filename"]
    png_path = f"{ROOT}/images/{filename}"
    width, height = _png_size(base_package, filename)
    forged_width = width + 2
    forged_height = height + 2
    forged = _rewrite_png_dimensions(entries[png_path], forged_width, forged_height)

    def edit(manifest_data: dict[str, Any]) -> None:
        manifest_data["images"][0]["pixel_bbox"] = [
            0.0,
            0.0,
            float(forged_width),
            float(forged_height),
        ]

    bad = _mutate(base_package, tmp_path, replace={png_path: forged}, manifest_edit=edit)
    _expect_error(bad, tmp_path / "out", "image_geometry_mismatch")


def test_cleanup_runs_on_base_exception(base_package: Path, tmp_path: Path, monkeypatch):
    def raise_interrupt(*args: Any, **kwargs: Any) -> Any:
        raise KeyboardInterrupt

    monkeypatch.setattr(package_validation, "_validate_extracted", raise_interrupt)
    extract_dir = tmp_path / "out"
    with pytest.raises(KeyboardInterrupt):
        validate_package(base_package, extract_dir)
    assert not extract_dir.exists()
