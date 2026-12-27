from __future__ import annotations

from dataclasses import fields

import pytest

from rlpe.annotation.package_manifest import (
    ARCHIVE_FORMAT_VERSION,
    FileEntry,
    ImageLocation,
    PackageManifest,
    canonical_json,
    content_digest,
    sha256_bytes,
)


def test_archive_format_version_is_one():
    assert ARCHIVE_FORMAT_VERSION == 1


def test_manifest_dataclasses_match_public_contract():
    file_entry = FileEntry(path="Paper/data/state.json", size=123, sha256="b" * 64)
    image_location = ImageLocation(
        filename="image.png",
        specimen_id="s1",
        page_no=1,
        region_id="r1",
        normalized_bbox=(0.1, 0.2, 0.3, 0.4),
        pdf_bbox=(10.0, 20.0, 30.0, 40.0),
        pixel_bbox=(0.0, 0.0, 100.0, 200.0),
    )
    manifest = PackageManifest(
        format_version=ARCHIVE_FORMAT_VERSION,
        exported_at="2026-12-26T00:00:00Z",
        document_id="doc1",
        filename="paper.pdf",
        title="Paper",
        pdf_sha256="a" * 64,
        page_count=1,
        revision=1,
        counts={"specimen_cards": 1},
        files=(file_entry,),
        content_sha256="c" * 64,
        geometry_schema={"normalized_bbox": "normalized"},
        images=(image_location,),
    )

    assert [field.name for field in fields(FileEntry)] == ["path", "size", "sha256"]
    assert [field.name for field in fields(ImageLocation)] == [
        "filename",
        "specimen_id",
        "page_no",
        "region_id",
        "normalized_bbox",
        "pdf_bbox",
        "pixel_bbox",
    ]
    assert [field.name for field in fields(PackageManifest)] == [
        "format_version",
        "exported_at",
        "document_id",
        "filename",
        "title",
        "pdf_sha256",
        "page_count",
        "revision",
        "counts",
        "files",
        "content_sha256",
        "geometry_schema",
        "images",
    ]
    assert manifest.files == (file_entry,)
    assert manifest.images == (image_location,)


def test_canonical_json_is_sorted_and_compact():
    assert canonical_json({"b": 2, "a": 1}) == '{"a":1,"b":2}'


def test_canonical_json_preserves_unicode():
    assert canonical_json({"标题": "放射虫"}) == '{"标题":"放射虫"}'


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_canonical_json_rejects_nonfinite_numbers(value):
    with pytest.raises(ValueError):
        canonical_json({"nested": [value]})


@pytest.mark.parametrize(
    ("data", "expected"),
    [
        (b"", "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"),
        (b"abc", "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"),
        ("放射虫".encode(), "7d80e8b2bfa7cf3b72bf68aaaacd5ab355ad62411d7bca7ae2ad68a540dc504a"),
    ],
)
def test_sha256_bytes_matches_known_vectors(data, expected):
    assert sha256_bytes(data) == expected


def test_content_digest_matches_design_formula():
    digest = content_digest('{"revision":1}', "e1\n", "a" * 64)

    assert digest == "3d6480a8149c6a1f16f2278b2afa22280fcc45796bea0a329811749f7b633036"


def test_content_digest_is_deterministic():
    first = content_digest('{"revision":1}', "e1\n", "a" * 64)
    second = content_digest('{"revision":1}', "e1\n", "a" * 64)

    assert first == second
    assert len(first) == 64


def test_content_digest_changes_with_each_authoritative_input():
    baseline = content_digest('{"revision":1}', "e1\n", "a" * 64)

    assert content_digest('{"revision":2}', "e1\n", "a" * 64) != baseline
    assert content_digest('{"revision":1}', "e2\n", "a" * 64) != baseline
    assert content_digest('{"revision":1}', "e1\n", "b" * 64) != baseline
