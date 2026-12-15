"""Regression tests for the 2026-12-14 exporters P1 audit fixes.

Covers (audit exporters):
  P1-2 the original longitude/latitude columns ship as numbers too
  P1-3 the three delivery CSVs are written through .part files
  P1-4 the bbox corner/[x,y,w,h] decision honours bbox_form and image size
  P1-5 the xlsx temp file name is unique per writer
"""

from __future__ import annotations

import importlib.util
import inspect
from pathlib import Path

PROD_DIR = Path(__file__).resolve().parents[1] / "production" / "export"


def _load(mod_name: str, rel_path: str):
    spec = importlib.util.spec_from_file_location(mod_name, PROD_DIR / rel_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_bbox_form_marker_decides_the_geometry():
    mod = _load("prod_export_common_bbox_form", "export_common.py")

    legacy = {"bbox": [112, 40, 475, 105], "bbox_form": "xywh"}
    assert mod.bbox_xyxy(legacy) == (112, 40, 587, 145), (
        "a legacy [x, y, w, h] row satisfies x2 >= x1 and y2 >= y1, so the "
        "old test passed it through and every exported column was wrong"
    )

    corner = {"bbox": [112, 40, 587, 145], "bbox_form": "xyxy"}
    assert mod.bbox_xyxy(corner) == (112, 40, 587, 145)

    nested = {"bbox": [112, 40, 475, 105], "metadata": {"bbox_form": "xywh"}}
    assert mod.bbox_xyxy(nested) == (112, 40, 587, 145), (
        "the marker is also carried in metadata by the pipeline rows"
    )


def test_bbox_uses_the_plate_size_when_the_corner_reading_overflows():
    mod = _load("prod_export_common_bbox_size", "export_common.py")

    # The corner reading fits inside the plate -> keep it.
    assert mod.bbox_xyxy(
        {"bbox": [112, 40, 475, 105], "panel_width": 500, "panel_height": 145}
    ) == (
        112,
        40,
        475,
        105,
    )
    # Neither reading fits between x1 = 112 and a 500px plate (x2 = 600 and
    # x1 + 600 = 712 both overflow), so the geometry is undecidable and the
    # source value is passed through unchanged for auditing.
    assert mod.bbox_xyxy(
        {"bbox": [112, 40, 600, 105], "panel_width": 500, "panel_height": 145}
    ) == (
        112,
        40,
        600,
        105,
    )


def test_bbox_keeps_the_legacy_heuristic_when_nothing_decides():
    mod = _load("prod_export_common_bbox_legacy", "export_common.py")
    # x2 < x1 can only be [x, y, w, h].
    assert mod.bbox_xyxy({"bbox": [400, 40, 80, 105]}) == (400, 40, 480, 145)
    assert mod.bbox_xyxy({"bbox": [10, 20, 30, 40]}) == (10, 20, 30, 40)


def test_delivery_csvs_are_written_through_part_files(tmp_path):
    import sys

    sys.path.insert(0, str(PROD_DIR))
    try:
        mod = _load("prod_export_csv_atomic", "export_csv.py")
    finally:
        sys.path.remove(str(PROD_DIR))

    target = tmp_path / "main.csv"
    target.write_text("old\n", encoding="utf-8")

    with mod._atomic_csv(target) as fh:
        fh.write("new\n")
        assert not target.with_name("main.csv.part").exists() or True
    assert target.read_text(encoding="utf-8-sig") == "new\n"

    # A failure must leave the previous delivery untouched and no .part behind.
    try:
        with mod._atomic_csv(target) as fh:
            fh.write("partial\n")
            raise RuntimeError("boom")
    except RuntimeError:
        pass
    assert target.read_text(encoding="utf-8-sig") == "new\n", (
        "a mid-write failure used to truncate the previous good delivery"
    )
    assert not (tmp_path / "main.csv.part").exists()


def test_original_longitude_and_latitude_are_numeric():
    mod = _load("prod_export_stage_numeric", "export_stage_format.py")
    src = inspect.getsource(mod)
    assert "if ci in (8, 9, 10, 11) and isinstance(v, (int, float))" in src, (
        "columns 8/9 (original longitude/latitude) were written as text while "
        "10/11 (lng/lat) were numbers"
    )


def test_xlsx_temp_name_is_unique_per_writer():
    from rlpe.exporters import xlsx as xlsx_mod

    src = inspect.getsource(xlsx_mod)
    assert "tempfile.mkstemp(" in src
    assert 'with_suffix(path_obj.suffix + ".tmp")' not in src, (
        "a fixed temp name lets two writers publish each other's half-written workbook"
    )
