import csv
import io
import json
import os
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


def record_temporary_directories(monkeypatch):
    import rlpe.annotation.image_export as image_export

    real_temporary_directory = image_export.TemporaryDirectory
    calls = []

    def record(*args, **kwargs):
        temporary_directory = real_temporary_directory(*args, **kwargs)
        calls.append({"dir": kwargs.get("dir"), "path": Path(temporary_directory.name)})
        return temporary_directory

    monkeypatch.setattr(image_export, "TemporaryDirectory", record)
    return calls


def test_crop_region_image_returns_pixel_bbox_matching_png():
    import pymupdf

    from rlpe.annotation.image_export import crop_region_image

    with pymupdf.open() as doc:
        doc.new_page(width=612, height=792)
        image = crop_region_image(doc, 1, {"normalized_bbox": [0.1, 0.2, 0.3, 0.4]})

    assert image is not None
    assert png_size(image.png) == (image.width, image.height)
    assert image.pixel_bbox == (0.0, 0.0, float(image.width), float(image.height))


def test_crop_region_image_rejects_invalid_page_and_region():
    import pymupdf

    from rlpe.annotation.image_export import crop_region_image

    region = {"normalized_bbox": [0.1, 0.2, 0.3, 0.4]}
    with pymupdf.open() as doc:
        doc.new_page(width=612, height=792)
        assert crop_region_image(doc, 0, region) is None
        assert crop_region_image(doc, 2, region) is None
        assert crop_region_image(doc, 1, {"normalized_bbox": [0.5, 0.5, 0.1, 0.1]}) is None


def test_build_image_assets_pairs_successful_crops_with_final_plans(tmp_path: Path):
    from rlpe.annotation.image_export import build_image_assets

    pdf_path = tmp_path / "paper.pdf"
    write_pdf(pdf_path)
    output_dir = tmp_path / "assets"

    assets, plans = build_image_assets(make_state(), pdf_path, output_dir, author_year="Author2020")

    assert len(plans) == 1
    assert len(assets) == 1
    asset = assets[0]
    filename = "Pylostephanidium_longispinosum_Author2020_plate1_01.png"
    assert asset.plan == plans[0]
    assert asset.plan.filename == filename
    assert set(vars(asset)) == {"plan", "png_path", "width", "height", "pixel_bbox"}
    assert asset.png_path == output_dir / filename
    assert png_size(asset.png_path.read_bytes()) == (asset.width, asset.height)
    assert (asset.width, asset.height) == (300, 300)
    assert asset.pixel_bbox == (0.0, 0.0, 300.0, 300.0)


def test_build_image_assets_keeps_skipped_plans_without_assets(tmp_path: Path):
    from rlpe.annotation.image_export import build_image_assets

    pdf_path = tmp_path / "paper.pdf"
    write_pdf(pdf_path)

    assets, plans = build_image_assets(
        make_state(region_id="missing"), pdf_path, tmp_path / "assets"
    )

    assert assets == []
    assert len(plans) == 1
    assert plans[0].status == "skipped"
    assert plans[0].filename is None
    assert "missing_region" in plans[0].warnings


def test_build_image_zip_streams_png_paths_instead_of_bytes(tmp_path: Path, monkeypatch):
    pdf_path = tmp_path / "paper.pdf"
    write_pdf(pdf_path)
    original_writestr = zipfile.ZipFile.writestr

    def reject_png_writestr(archive, name, data, *args, **kwargs):
        filename = name.filename if isinstance(name, zipfile.ZipInfo) else name
        assert not str(filename).endswith(".png"), "PNG entries must be streamed from disk"
        return original_writestr(archive, name, data, *args, **kwargs)

    monkeypatch.setattr(zipfile.ZipFile, "writestr", reject_png_writestr)

    data = build_image_zip(make_state(), pdf_path, author_year="Author2020")

    filename = "Pylostephanidium_longispinosum_Author2020_plate1_01.png"
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        assert archive.namelist() == [filename, "manifest.csv"]
        assert png_size(archive.read(filename)) == (300, 300)


@pytest.mark.skipif(os.name != "nt", reason="Windows-only D drive default")
def test_build_image_zip_temp_dir_defaults_to_d_drive(tmp_path: Path, monkeypatch):
    pdf_path = tmp_path / "paper.pdf"
    write_pdf(pdf_path)
    monkeypatch.delenv("RLPE_API_TEST_TMP", raising=False)
    monkeypatch.delenv("RLPE_TMP_DIR", raising=False)
    calls = record_temporary_directories(monkeypatch)

    build_image_zip(make_state(), pdf_path, author_year="Author2020")

    assert len(calls) == 1
    assert calls[0]["dir"] is not None
    temp_root = Path(calls[0]["dir"])
    assert temp_root == Path(r"D:\rlpe_out")
    assert temp_root.drive.lower() == "d:"
    assert temp_root.is_dir()
    assert not calls[0]["path"].exists()


def test_build_image_zip_temp_dir_uses_system_temp_on_non_windows(tmp_path: Path, monkeypatch):
    import tempfile
    from types import SimpleNamespace

    import rlpe.annotation.image_export as image_export

    pdf_path = tmp_path / "paper.pdf"
    write_pdf(pdf_path)
    system_temp_root = tmp_path / "system-temp"
    system_temp_root.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(system_temp_root))
    monkeypatch.setattr(image_export, "os", SimpleNamespace(name="posix", environ={}))
    calls = record_temporary_directories(monkeypatch)

    build_image_zip(make_state(), pdf_path, author_year="Author2020")

    assert len(calls) == 1
    assert calls[0]["dir"] is None
    assert calls[0]["path"].parent == system_temp_root
    assert not calls[0]["path"].exists()


@pytest.mark.parametrize("env_name", ["RLPE_API_TEST_TMP", "RLPE_TMP_DIR"])
def test_build_image_zip_temp_dir_uses_environment_override(
    tmp_path: Path, monkeypatch, env_name: str
):
    pdf_path = tmp_path / "paper.pdf"
    write_pdf(pdf_path)
    monkeypatch.delenv("RLPE_API_TEST_TMP", raising=False)
    monkeypatch.delenv("RLPE_TMP_DIR", raising=False)
    configured_root = tmp_path / "configured-temp" / env_name.lower()
    monkeypatch.setenv(env_name, str(configured_root))
    calls = record_temporary_directories(monkeypatch)

    build_image_zip(make_state(), pdf_path, author_year="Author2020")

    assert len(calls) == 1
    assert Path(calls[0]["dir"]) == configured_root
    assert configured_root.is_dir()
    assert not calls[0]["path"].exists()


def test_build_image_zip_temp_dir_prefers_api_override_and_cleans_up_on_error(
    tmp_path: Path, monkeypatch
):
    import pymupdf

    api_root = tmp_path / "api-temp"
    fallback_root = tmp_path / "fallback-temp"
    monkeypatch.setenv("RLPE_API_TEST_TMP", str(api_root))
    monkeypatch.setenv("RLPE_TMP_DIR", str(fallback_root))
    calls = record_temporary_directories(monkeypatch)

    with pytest.raises(pymupdf.FileNotFoundError):
        build_image_zip(make_state(), tmp_path / "missing.pdf")

    assert len(calls) == 1
    assert Path(calls[0]["dir"]) == api_root
    assert api_root.is_dir()
    assert not fallback_root.exists()
    assert not calls[0]["path"].exists()


def test_pdf_bbox_uses_pdf_bottom_left_origin(tmp_path: Path):
    import pymupdf

    pdf_path = tmp_path / "paper.pdf"
    write_pdf(pdf_path)
    state = make_state()
    state.regions["r1"]["pdf_bbox"] = [250, 20, 350, 60]

    data = build_image_zip(state, pdf_path, author_year="Author2020")

    filename = "Pylostephanidium_longispinosum_Author2020_plate1_01.png"
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        png = archive.read(filename)
    assert png_size(png) == (300, 120)
    pixmap = pymupdf.Pixmap(png)
    assert pixmap.pixel(30, 30) == (255, 255, 0)
    assert pixmap.pixel(270, 90) == (255, 255, 0)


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
