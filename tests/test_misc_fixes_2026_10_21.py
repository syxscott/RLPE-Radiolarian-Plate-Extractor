"""Regression tests for the 13 verified bugs fixed on 2026-10-21.

One test per bug; each test fails against the pre-fix code and passes
after the fix.

  B1  image_label_check: OCR label (int) compared against the predicted
      panel_id (str) -> the hit rate was structurally 0.
  B2  image_label_check: ``int("7a")`` raised ValueError and aborted the
      whole image-label check.
  B3  opendataloader_extractor: a literal 0x08 byte in the ICS-age regex
      made every match impossible.
  B4  geology_extraction: a literal 0x08 byte in the region->country
      fallback regex made the whole fallback table dead.
  B5  export: the summary-XLSX path had no formula-injection guard.
  B6  config_io: ``"no"`` / ``"off"`` were parsed as True.
  B7  env_loader: unquoted .env values were escape-decoded.
  B8  geology_extraction: multi-word formation names lost their leading
      word.
  B9  range_chart_extractor: a string ``formations`` value was exploded
      into single characters.
  B10 export: the internal ``__rlpe_flattened__`` flag leaked into the
      delivered CSV / JSON / JSONL.
  B11 geo_coords: DMS minutes / seconds were not range-checked.
  B12 converters: ``normalized_name`` kept an empty ``()`` residue.
  B13 gui/main_window: the retry handler never restored the failed job's
      output directory.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


class _FakeReader:
    """Minimal stand-in for an EasyOCR reader (returns fixed tokens)."""

    def __init__(self, tokens: list[str]) -> None:
        self._tokens = list(tokens)

    def readtext(self, arr):  # noqa: ANN001 - mirror the EasyOCR signature
        return [(None, tok, 0.9) for tok in self._tokens]


def _make_panel_image(tmp_path: Path) -> Path:
    from PIL import Image

    img = tmp_path / "panel_01.png"
    Image.new("RGB", (40, 20), "white").save(img)
    return img


def _no_backspace_bytes(path: Path) -> bool:
    return b"\x08" not in path.read_bytes()


# ---------------------------------------------------------------------------
# B1 / B2 — image_label_check
# ---------------------------------------------------------------------------


def test_b1_label_check_hit_rate_is_not_structurally_zero(tmp_path: Path) -> None:
    """B1: ``first`` (int) was compared against ``pred_label`` (str), so
    ``n_image_label_match`` was always 0 and the match rate always 0.0."""
    from rlpe.evaluation.image_label_check import run_image_label_check

    img = _make_panel_image(tmp_path)
    preds = [
        {
            "paper_id": "p1",
            "figure_id": "f1",
            "panel_id": "3",
            "panel_path": str(img),
        }
    ]
    out = run_image_label_check(preds, tmp_path, reader=_FakeReader(["3"]))

    assert out["aggregate"]["n_image_label_match"] == 1, out["aggregate"]
    assert out["aggregate"]["image_label_match_rate"] == 1.0, out["aggregate"]


def test_b2_label_check_non_numeric_token_does_not_crash(tmp_path: Path) -> None:
    """B2: ``int(tok.rstrip(...))`` raised ValueError on "7a" and killed
    the whole check. The token must be skipped instead."""
    from rlpe.evaluation.image_label_check import run_image_label_check

    img = _make_panel_image(tmp_path)

    # "7a" alone: no crash, no match (the token is not a pure number).
    preds = [
        {
            "paper_id": "p1",
            "figure_id": "f1",
            "panel_id": "7a",
            "panel_path": str(img),
        }
    ]
    out = run_image_label_check(preds, tmp_path, reader=_FakeReader(["7a"]))
    assert out["aggregate"]["n_image_label_match"] == 0, out["aggregate"]

    # Mixed tokens: the unparseable one is skipped, the numeric one is
    # still used for the comparison.
    preds2 = [
        {
            "paper_id": "p1",
            "figure_id": "f1",
            "panel_id": "3",
            "panel_path": str(img),
        }
    ]
    out2 = run_image_label_check(preds2, tmp_path, reader=_FakeReader(["3", "7a"]))
    assert out2["aggregate"]["n_image_label_match"] == 1, out2["aggregate"]


# ---------------------------------------------------------------------------
# B3 / B4 — the literal 0x08 (backspace) bytes
# ---------------------------------------------------------------------------


def test_b3_geology_content_signals_age_regex_matches() -> None:
    """B3: the ICS-age regex carried a literal 0x08 byte instead of the
    ``\\b`` word boundary, so it never matched and every age signal was
    lost."""
    from rlpe.opendataloader_extractor import _geology_content_signals

    assert _geology_content_signals("The Albian-Aptian interval yields radiolarians") >= 1
    assert _geology_content_signals("no geology whatsoever here") == 0
    assert _no_backspace_bytes(_SRC / "rlpe" / "opendataloader_extractor.py")


def test_b4_geology_region_to_country_fallback_is_live() -> None:
    """B4: the region->country fallback regex carried literal 0x08 bytes,
    so the whole fallback table was dead and ``country`` stayed empty."""
    from rlpe.geology_extraction import extract_geology_from_sections

    records = extract_geology_from_sections(
        [
            {
                "title": "Geological setting",
                "text": "The samples were collected in western Sicily.",
                "section_type": "geological_setting",
            }
        ]
    )
    assert records, "no geology record was produced"
    assert any(r.country == "Italy" for r in records), [r.country for r in records]
    assert _no_backspace_bytes(_SRC / "rlpe" / "geology_extraction.py")


# ---------------------------------------------------------------------------
# B5 / B10 — export
# ---------------------------------------------------------------------------


def test_b5_export_summary_xlsx_escapes_formula_injection(tmp_path: Path) -> None:
    """B5: the summary-XLSX writer had no formula-injection guard, so a
    species name starting with "=" was stored as an Excel formula."""
    from openpyxl import load_workbook

    from rlpe.export import export_summary_xlsx

    path = tmp_path / "summary.xlsx"
    export_summary_xlsx(
        [{"paper_id": "p1", "species": "=cmd|'/c calc'!A1", "metadata": {}}],
        path,
    )

    ws = load_workbook(path)["species_geology_summary"]
    header = [c.value for c in ws[1]]
    cell = ws.cell(row=2, column=header.index("species") + 1)
    assert cell.data_type != "f", f"species cell is an Excel formula: {cell.value!r}"
    assert cell.value.startswith("'"), cell.value


def test_b10_export_does_not_leak_flatten_sentinel(tmp_path: Path) -> None:
    """B10: the internal ``__rlpe_flattened__`` flag leaked into the
    delivered CSV header and into every JSON / JSONL object."""
    from rlpe.export import export_csv, export_json, export_jsonl

    rows = [{"paper_id": "p1", "species": "G sp.", "metadata": {"latitude": 1.5}}]

    csv_path = tmp_path / "out.csv"
    export_csv(rows, csv_path)
    header = csv_path.read_text(encoding="utf-8-sig").splitlines()[0]
    assert "__rlpe_flattened__" not in header, header

    jsonl_path = tmp_path / "out.jsonl"
    export_jsonl(rows, jsonl_path)
    obj = json.loads(jsonl_path.read_text(encoding="utf-8").strip())
    assert "__rlpe_flattened__" not in obj, obj
    assert obj["latitude"] == 1.5, obj

    json_path = tmp_path / "out.json"
    export_json(rows, json_path)
    parsed = json.loads(json_path.read_text(encoding="utf-8"))
    assert "__rlpe_flattened__" not in parsed[0], parsed[0]


# ---------------------------------------------------------------------------
# B6 — config_io boolean coercion
# ---------------------------------------------------------------------------


def test_b6_config_io_bool_rejects_negative_literals() -> None:
    """B6: ``"no"`` / ``"off"`` fell through to ``bool(value)`` and were
    parsed as True, silently enabling a disabled flag."""
    from rlpe.config_io import _coerce

    assert _coerce("save_intermediate", "no", True) is False
    assert _coerce("save_intermediate", "off", True) is False
    assert _coerce("save_intermediate", "NO", True) is False
    assert _coerce("save_intermediate", "false", True) is False
    assert _coerce("save_intermediate", "0", True) is False
    assert _coerce("save_intermediate", "yes", False) is True
    assert _coerce("save_intermediate", "on", False) is True
    assert _coerce("save_intermediate", "true", False) is True
    # Non-string inputs are unaffected.
    assert _coerce("save_intermediate", True, False) is True
    assert _coerce("save_intermediate", False, True) is False


# ---------------------------------------------------------------------------
# B7 — env_loader quoting
# ---------------------------------------------------------------------------


def test_b7_env_loader_only_decodes_escapes_in_quoted_values(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """B7: escape decoding ran on unquoted values too, so ``FOO=a\\nb``
    became a real newline in the environment variable."""
    from rlpe.env_loader import load_env_file

    env_file = tmp_path / ".env"
    env_file.write_text(
        'RLPE_TEST_UNQUOTED=a\\nb\nRLPE_TEST_QUOTED="a\\nb"\n',
        encoding="utf-8",
    )
    monkeypatch.delenv("RLPE_TEST_UNQUOTED", raising=False)
    monkeypatch.delenv("RLPE_TEST_QUOTED", raising=False)

    assert load_env_file(env_file) == 2
    # Unquoted: the backslash sequence is kept verbatim.
    assert os.environ["RLPE_TEST_UNQUOTED"] == "a\\nb"
    # Quoted: the escape sequence is decoded.
    assert os.environ["RLPE_TEST_QUOTED"] == "a\nb"


# ---------------------------------------------------------------------------
# B8 — geology formation names
# ---------------------------------------------------------------------------


def test_b8_geology_multiword_formation_name_is_preserved() -> None:
    """B8: the rank regexes captured a single capitalised token, so
    "Rosso Ammonitico Formation" was truncated to "Ammonitic ..."."""
    from rlpe.geology_extraction import _FORMATION_RE, extract_geology_from_sections

    matches = [m.group(1) for m in _FORMATION_RE.finditer("the Rosso Ammonitico Formation")]
    assert matches == ["Rosso Ammonitico Formation"], matches

    records = extract_geology_from_sections(
        [
            {
                "title": "Geological setting",
                "text": "The Rosso Ammonitico Formation is siliceous limestone.",
                "section_type": "geological_setting",
            }
        ]
    )
    formations = [r.formation for r in records if r.formation]
    assert "Rosso Ammonitico Formation" in formations, formations


# ---------------------------------------------------------------------------
# B9 — range chart formations
# ---------------------------------------------------------------------------


def test_b9_range_chart_formations_string_is_not_split_per_character() -> None:
    """B9: ``list(sec["formations"])`` exploded a string value into one
    character per element."""
    from rlpe.range_chart_extractor import _parse_extraction_response

    from_string = _parse_extraction_response(
        parsed={"sections": [{"name": "S1", "formations": "Talung Formation, Yinkeng Formation"}]},
        paper_id="p1",
        figure_id="f1",
    )
    assert from_string.sections[0].formations == [
        "Talung Formation",
        "Yinkeng Formation",
    ], from_string.sections[0].formations

    from_list = _parse_extraction_response(
        parsed={
            "sections": [{"name": "S1", "formations": ["Talung Formation", "Yinkeng Formation"]}]
        },
        paper_id="p1",
        figure_id="f1",
    )
    assert from_list.sections[0].formations == [
        "Talung Formation",
        "Yinkeng Formation",
    ], from_list.sections[0].formations


# ---------------------------------------------------------------------------
# B11 — geo coordinate validation
# ---------------------------------------------------------------------------


def test_b11_geo_coords_rejects_out_of_range_minutes_and_seconds() -> None:
    """B11: minutes / seconds >= 60 were accepted, shifting the position
    by up to ~180 km without any diagnostic."""
    from rlpe.geo_coords import parse_all_coordinates, parse_coordinate

    illegal = "35°72'00\"N 110°18'00\"E"
    assert parse_coordinate(illegal) is None
    assert parse_all_coordinates(illegal) == []

    legal = "35°42'12\"N 110°18'00\"E"
    coord = parse_coordinate(legal)
    assert coord is not None
    assert coord.latitude == pytest.approx(35.70, abs=0.01)
    assert coord.longitude == pytest.approx(110.30, abs=0.01)


# ---------------------------------------------------------------------------
# B12 — species-name normalisation
# ---------------------------------------------------------------------------


def test_b12_converter_normalized_name_drops_empty_parens() -> None:
    """B12: removing the ICZN "?" marker left an empty "()" behind in
    ``normalized_name``."""
    from rlpe.converters import _normalize_dwc_name

    normalized = _normalize_dwc_name("Acaeniotyle (?) sp.")
    assert normalized is not None
    assert "()" not in normalized, normalized
    assert normalized == "Acaeniotyle sp", normalized

    # A bracket pair that still has content is kept.
    kept = _normalize_dwc_name("Acaeniotyle (cf. foorii)")
    assert kept == "Acaeniotyle (cf. foorii)", kept


# ---------------------------------------------------------------------------
# B13 — GUI retry restores the output directory
# ---------------------------------------------------------------------------


def _import_main_window():
    """Import the GUI main-window module, skipping when the GUI stack is absent."""
    try:
        import rlpe.gui.main_window as mw
    except ImportError as exc:  # pragma: no cover - GUI deps missing
        pytest.skip(f"GUI dependencies unavailable: {exc}")
    return mw


class _LineEdit:
    def __init__(self) -> None:
        self.value = ""

    def setText(self, text: str) -> None:
        self.value = text


class _RunTab:
    def __init__(self) -> None:
        self._out_edit = _LineEdit()
        self.pdf_path = None
        self.settings = None
        self.started = False

    def _set_pdf_path(self, path: Path) -> None:
        self.pdf_path = path

    def apply_settings(self, settings: dict) -> None:
        self.settings = settings

    def _on_start(self) -> None:
        self.started = True


def test_b13_gui_retry_restores_output_dir(tmp_path: Path) -> None:
    """B13: the retry handler restored the PDF and the settings but not
    the output directory, so the retried job landed in the wrong folder."""
    mw = _import_main_window()

    pdf = tmp_path / "paper.pdf"
    pdf.write_bytes(b"%PDF-1.4\n")
    out_root = tmp_path / "run_out"
    job = SimpleNamespace(
        job_id="job-1",
        pdf_path=str(pdf),
        output_dir=str(out_root / "work"),
        settings={"ocr_backend": "paddle"},
        rows=[],
    )
    window = SimpleNamespace(
        _jobs_tab=SimpleNamespace(_jobs={"job-1": job}),
        _run_tab=_RunTab(),
        _tabs=SimpleNamespace(setCurrentIndex=lambda index: None),
    )

    mw.MainWindow._on_retry(window, "job-1")

    assert window._run_tab._out_edit.value == str(out_root), window._run_tab._out_edit.value
    assert window._run_tab.started is True
    assert window._run_tab.pdf_path == pdf
    assert window._run_tab.settings == {"ocr_backend": "paddle"}


def test_b13_gui_retry_export_root_derivation(tmp_path: Path) -> None:
    """B13: the export root is recovered from every recorded
    ``JobRecord.output_dir`` shape (GUI job / batch / on-disk scan)."""
    mw = _import_main_window()

    assert mw._retry_export_root(str(tmp_path / "r" / "work")) == str(tmp_path / "r")
    assert mw._retry_export_root(str(tmp_path / "r" / "work" / "output")) == str(tmp_path / "r")
    assert mw._retry_export_root(str(tmp_path / "r" / "output")) == str(tmp_path / "r")
    assert mw._retry_export_root("") == ""
