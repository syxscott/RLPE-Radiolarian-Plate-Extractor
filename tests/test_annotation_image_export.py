import csv
import io
import json
import struct
import zipfile
from pathlib import Path

import pytest

from rlpe.annotation.export import export_jsonl
from rlpe.annotation.image_export import build_image_zip, manifest_csv
from rlpe.annotation.models import AnnotationState
from rlpe.annotation.naming import SpecimenImagePlan


def write_pdf(path: Path, *, rotation: int = 0) -> None:
    import pymupdf

    doc = pymupdf.open()
    page = doc.new_page(width=400, height=200)
    page.draw_rect(pymupdf.Rect(0, 0, 200, 100), fill=(1, 0, 0))
    page.draw_rect(pymupdf.Rect(200, 0, 400, 100), fill=(0, 1, 0))
    page.draw_rect(pymupdf.Rect(0, 100, 200, 200), fill=(0, 0, 1))
    page.draw_rect(pymupdf.Rect(200, 100, 400, 200), fill=(1, 1, 0))
    if rotation:
        page.set_rotation(rotation)
    doc.save(str(path))
    doc.close()


def make_state(region_id: str = "r1") -> AnnotationState:
    return AnnotationState(
        document_id="doc1",
        revision=1,
        specimen_cards={
            "s1": {
                "page_id": "p1",
                "region_id": region_id,
                "family": "F",
                "genus": "Pylostephanidium",
                "species": "longispinosum",
                "figure_label": "Plate 1",
                "specimen_number": "1",
                "image_verified": False,
            }
        },
        regions={
            "r1": {
                "page_id": "p1",
                "normalized_bbox": [0.125, 0.125, 0.375, 0.375],
                "pdf_bbox": [50, 50, 150, 150],
            }
        },
    )


def png_size(data: bytes) -> tuple[int, int]:
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    return struct.unpack(">II", data[16:24])


@pytest.mark.parametrize("prefix", ["=", "+", "-", "@", "\t", "\r", "\n", "＝"])
def test_manifest_csv_escapes_formula_like_text(prefix):
    value = f"{prefix}=1+1" if prefix in "\t\r\n" else f"{prefix}1+1"
    plan = SpecimenImagePlan(
        specimen_id=value,
        page_no=1,
        region_id="r1",
        filename="specimen.png",
        genus=value,
        species="sp",
        author_year="Author2020",
        plate_part="plate1",
        sequence="01",
        sequence_auto=False,
        status="exported",
    )

    rows = list(csv.DictReader(io.StringIO(manifest_csv([plan]))))

    assert rows[0]["specimen_id"] == f"'{value}"
    assert rows[0]["genus"] == f"'{value}"


def test_image_zip_contains_cropped_png_and_manifest(tmp_path: Path):
    pdf_path = tmp_path / "paper.pdf"
    write_pdf(pdf_path)

    data = build_image_zip(make_state(), pdf_path, author_year="Carter&Orchard2013")

    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        names = set(archive.namelist())
        filename = "Pylostephanidium_longispinosum_Carter&Orchard2013_plate1_01.png"
        assert names == {filename, "manifest.csv"}
        assert png_size(archive.read(filename)) == (300, 300)
        rows = list(csv.DictReader(io.StringIO(archive.read("manifest.csv").decode("utf-8"))))

    assert rows == [
        {
            "specimen_id": "s1",
            "page_no": "1",
            "region_id": "r1",
            "filename": filename,
            "genus": "Pylostephanidium",
            "species": "longispinosum",
            "author_year": "Carter&Orchard2013",
            "plate_part": "plate1",
            "sequence": "01",
            "sequence_auto": "false",
            "status": "exported",
            "warnings": "",
        }
    ]


def test_subpixel_bbox_is_skipped_without_crashing_export(tmp_path: Path):
    pdf_path = tmp_path / "paper.pdf"
    write_pdf(pdf_path)
    state = make_state()
    state.regions["r1"] = {"page_id": "p1", "pdf_bbox": [10, 10, 10.0001, 10.0001]}

    data = build_image_zip(state, pdf_path, author_year="Author2020")

    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        assert archive.namelist() == ["manifest.csv"]
        rows = list(csv.DictReader(io.StringIO(archive.read("manifest.csv").decode("utf-8"))))
    assert rows[0]["status"] == "skipped"
    assert rows[0]["filename"] == ""
    assert "invalid_bbox" in rows[0]["warnings"]

    row = json.loads(export_jsonl(state, pdf_path=pdf_path, author_year="Author2020"))
    assert row["image_filename"] is None


def test_skipped_specimen_appears_in_manifest_only(tmp_path: Path):
    pdf_path = tmp_path / "paper.pdf"
    write_pdf(pdf_path)

    data = build_image_zip(make_state(region_id="missing"), pdf_path, author_year="Author2020")

    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        assert archive.namelist() == ["manifest.csv"]
        rows = list(csv.DictReader(io.StringIO(archive.read("manifest.csv").decode("utf-8"))))

    assert rows[0]["status"] == "skipped"
    assert rows[0]["filename"] == ""
    assert "missing_region" in rows[0]["warnings"]


@pytest.mark.parametrize(
    ("rotation", "expected_corners"),
    [
        (0, ((0, 255, 0), (0, 255, 0), (255, 255, 0), (255, 255, 0))),
        (90, ((255, 255, 0), (0, 255, 0), (255, 255, 0), (0, 255, 0))),
        (180, ((255, 255, 0), (255, 255, 0), (0, 255, 0), (0, 255, 0))),
        (270, ((0, 255, 0), (255, 255, 0), (0, 255, 0), (255, 255, 0))),
    ],
)
def test_rotated_non_square_page_crops_unrotated_pdf_bbox(
    tmp_path: Path, rotation: int, expected_corners: tuple
):
    import pymupdf

    pdf_path = tmp_path / "rotated.pdf"
    write_pdf(pdf_path, rotation=rotation)
    state = make_state()
    state.regions["r1"]["pdf_bbox"] = [250, 50, 350, 150]

    data = build_image_zip(state, pdf_path, author_year="Author2020")

    filename = "Pylostephanidium_longispinosum_Author2020_plate1_01.png"
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        png = archive.read(filename)
    assert png_size(png) == (300, 300)
    pixmap = pymupdf.Pixmap(png)
    assert (
        pixmap.pixel(30, 30),
        pixmap.pixel(270, 30),
        pixmap.pixel(30, 270),
        pixmap.pixel(270, 270),
    ) == expected_corners

    row = json.loads(export_jsonl(state, pdf_path=pdf_path, author_year="Author2020"))
    assert row["image_filename"] == filename


@pytest.mark.parametrize(
    ("normalized_bbox", "expected_filename"),
    [
        ([0.1, 0.2, 0.3, 0.4], "Pylostephanidium_longispinosum_Author2020_plate1_01.png"),
        ([0.5, 0.5, 0.1, 0.1], None),
    ],
)
def test_out_of_bounds_pdf_bbox_falls_back_to_normalized_for_zip_and_jsonl(
    tmp_path: Path, normalized_bbox: list[float], expected_filename: str | None
):
    pdf_path = tmp_path / "paper.pdf"
    write_pdf(pdf_path)
    state = make_state()
    state.regions["r1"]["pdf_bbox"] = [500, 500, 600, 600]
    state.regions["r1"]["normalized_bbox"] = normalized_bbox

    data = build_image_zip(state, pdf_path, author_year="Author2020")

    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        names = set(archive.namelist())
        rows = list(csv.DictReader(io.StringIO(archive.read("manifest.csv").decode("utf-8"))))
        if expected_filename is not None:
            assert expected_filename in names
            assert png_size(archive.read(expected_filename)) == (240, 120)
    assert rows[0]["filename"] == (expected_filename or "")
    assert rows[0]["status"] == ("exported" if expected_filename else "skipped")

    row = json.loads(export_jsonl(state, pdf_path=pdf_path, author_year="Author2020"))
    assert row["image_filename"] == expected_filename


def test_huge_pdf_bbox_falls_back_to_normalized_bbox(tmp_path: Path):
    pdf_path = tmp_path / "paper.pdf"
    write_pdf(pdf_path)
    state = make_state()
    state.regions["r1"]["pdf_bbox"] = [0, 0, 10**400, 10**400]

    data = build_image_zip(state, pdf_path, author_year="Author2020")

    filename = "Pylostephanidium_longispinosum_Author2020_plate1_01.png"
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        assert filename in archive.namelist()
        assert png_size(archive.read(filename)) == (300, 150)
        rows = list(csv.DictReader(io.StringIO(archive.read("manifest.csv").decode("utf-8"))))
    assert rows[0]["status"] == "exported"
    assert rows[0]["filename"] == filename


def test_long_case_variant_filenames_remain_unique_in_zip(tmp_path: Path):
    pdf_path = tmp_path / "paper.pdf"
    write_pdf(pdf_path)
    state = make_state()
    state.specimen_cards = {
        "s1": {
            "page_id": "p1",
            "region_id": "r1",
            "genus": "G" * 300,
            "species": "one",
            "figure_label": "Plate 1",
            "specimen_number": "1",
        },
        "s2": {
            "page_id": "p1",
            "region_id": "r2",
            "genus": "G" * 300,
            "species": "one",
            "figure_label": "Plate 1",
            "specimen_number": "1",
        },
    }
    state.regions = {
        "r1": {
            "page_id": "p1",
            "normalized_bbox": [0.1, 0.1, 0.2, 0.2],
            "pdf_bbox": [10, 10, 20, 20],
        },
        "r2": {
            "page_id": "p1",
            "normalized_bbox": [0.3, 0.1, 0.4, 0.2],
            "pdf_bbox": [30, 10, 40, 20],
        },
    }

    data = build_image_zip(state, pdf_path, author_year="Author2020")

    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        filenames = [name for name in archive.namelist() if name != "manifest.csv"]
        assert len(filenames) == 2
        assert len({name.casefold() for name in filenames}) == 2
        assert all(len(name.encode("utf-16-le")) // 2 <= 255 for name in filenames)
        assert archive.testzip() is None
        rows = list(csv.DictReader(io.StringIO(archive.read("manifest.csv").decode("utf-8"))))
    assert all("filename_truncated" in row["warnings"] for row in rows)
    assert any("duplicate_suffix" in row["warnings"] for row in rows)
