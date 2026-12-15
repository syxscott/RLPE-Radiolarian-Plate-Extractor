"""Regression tests for the 2026-12-14 audit, P2 group ``exporters``.

Covers: one shared ``image_name`` for both delivery writers (P2-6), a NaN
``needs_review`` no longer counting as "needs review" (P2-7), and the geology
sheet merging papers the top-level collection omits (P2-8).
"""

from __future__ import annotations

import importlib.util
import io
import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PROD_DIR = ROOT / "production" / "export"
_SRC = ROOT / "src"
for _p in (str(_SRC), str(PROD_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from rlpe.exporters import xlsx as xl  # noqa: E402


def _load(mod_name: str, rel_path: str):
    spec = importlib.util.spec_from_file_location(mod_name, PROD_DIR / rel_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


LONG_CJK = "图" * 120  # 360 UTF-8 bytes


class TestSharedImageName:
    """P2-6: CSV and xlsx must name the same image the same way."""

    def test_both_writers_import_the_shared_helper(self) -> None:
        for name in ("export_csv.py", "export_xlsx.py"):
            src = (PROD_DIR / name).read_text(encoding="utf-8")
            assert "def image_name(" not in src, f"{name} must not re-implement image_name"
        for name in ("export_csv.py", "export_xlsx.py"):
            src = (PROD_DIR / name).read_text(encoding="utf-8")
            assert "image_name" in src, f"{name} must still use image_name"

    def test_short_name_is_unchanged(self) -> None:
        ec = _load("prod_ec_short", "export_common.py")
        assert (
            ec.image_name({"paper_id": "P1", "panel_path": "/tmp/panel_1.png"}) == "P1__panel_1.png"
        )

    def test_missing_panel_path_is_empty(self) -> None:
        ec = _load("prod_ec_empty", "export_common.py")
        assert ec.image_name({"paper_id": "P1", "panel_path": ""}) == ""
        assert ec.image_name({"paper_id": "P1"}) == ""

    def test_long_cjk_name_fits_the_byte_budget(self) -> None:
        ec = _load("prod_ec_long", "export_common.py")
        row = {"paper_id": "P1", "panel_path": "/tmp/" + LONG_CJK + ".png"}
        name = ec.image_name(row)
        assert len(name.encode("utf-8")) <= 200, (
            "the promise is a byte budget; slicing the stem by characters let a "
            "Chinese name stay far past it"
        )
        assert name.startswith("P1__") and name.endswith(".png")

    def test_csv_and_xlsx_agree_on_the_long_name(self) -> None:
        csv_mod = _load("prod_csv_img", "export_csv.py")
        xlsx_mod = _load("prod_xlsx_img", "export_xlsx.py")
        row = {"paper_id": "P1", "panel_path": "/tmp/" + LONG_CJK + ".png"}
        assert csv_mod.image_name(row) == xlsx_mod.image_name(row)

    def test_truncation_keeps_names_unique(self) -> None:
        ec = _load("prod_ec_uniq", "export_common.py")
        a = ec.image_name({"paper_id": "P1", "panel_path": "/a/" + LONG_CJK + ".png"})
        b = ec.image_name({"paper_id": "P1", "panel_path": "/b/" + LONG_CJK + ".png"})
        assert a != b, "two different images must not collapse onto one file name"


class TestNeedsReviewFlag:
    """P2-7: NaN is the documented CLEAN state, so it must not flag a row."""

    @pytest.mark.parametrize("value", [float("nan"), None, False, 0.0, "", "nan", "NaN", "False"])
    def test_clean_values(self, value) -> None:
        assert xl._truthy_flag(value) is False

    @pytest.mark.parametrize("value", [True, 1, 1.5, "True", "yes", ["reason"]])
    def test_review_values(self, value) -> None:
        assert xl._truthy_flag(value) is True

    def test_nan_row_renders_identically_to_a_clean_row(self) -> None:
        nan_panel = {
            "paper_id": "P1",
            "panel_id": "1",
            "metadata": {"needs_review": float("nan")},
        }
        clean_panel = {
            "paper_id": "P1",
            "panel_id": "1",
            "metadata": {"needs_review": False},
        }
        assert xl._row_for_panel(nan_panel) == xl._row_for_panel(clean_panel)


class TestGeologySheetMerge:
    """P2-8: a partial top-level collection must not hide panel links."""

    def _geology_paper_ids(self, run_output: dict) -> list[str]:
        from openpyxl import load_workbook

        data = xl.write_xlsx(run_output)
        assert data, "write_xlsx must return bytes in memory mode"
        wb = load_workbook(io.BytesIO(data))
        ws = wb["geology_contexts"]
        return [row[0] for row in ws.iter_rows(min_row=2, values_only=True) if row[0]]

    def _run_output(self) -> dict:
        return {
            "panels": [
                {"paper_id": "A", "panel_id": "1", "metadata": {}},
                {
                    "paper_id": "B",
                    "panel_id": "1",
                    "metadata": {"geology_links": [{"section_type": "outcrop", "locality": "L2"}]},
                },
            ],
            "geology_contexts": [{"paper_id": "A", "section_type": "core", "locality": "L1"}],
            "localities": [],
            "paleo_coordinates": [],
        }

    def test_omitted_paper_is_appended(self) -> None:
        ids = self._geology_paper_ids(self._run_output())
        assert "A" in ids, "the canonical top-level rows must survive"
        assert "B" in ids, (
            "paper B only has panel-level links; dropping it leaves the geology "
            "sheet disagreeing with the panels sheet"
        )

    def test_full_coverage_is_unchanged(self) -> None:
        run_output = self._run_output()
        run_output["geology_contexts"] = [
            {"paper_id": "A", "section_type": "core", "locality": "L1"},
            {"paper_id": "B", "section_type": "outcrop", "locality": "L2"},
        ]
        ids = self._geology_paper_ids(run_output)
        assert sorted(ids) == ["A", "B"]

    def test_empty_top_level_collection_still_uses_panel_links(self) -> None:
        run_output = self._run_output()
        run_output["geology_contexts"] = []
        ids = self._geology_paper_ids(run_output)
        assert ids == ["B"]
