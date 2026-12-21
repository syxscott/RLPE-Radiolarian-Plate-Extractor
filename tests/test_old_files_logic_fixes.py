"""Regression tests for old-file logic fixes (2026-12 review).

Covers:
- GROBID figure caption dedup now shared with tei.get_figure_caption
- GROBID TEI paper metadata leaf-element title/journal resolution
- Gemma batch postprocess refusal / reasoning / error-gating parity
- config_io round-trip of previously dropped PipelineConfig fields and
  structured validation errors
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from defusedxml.ElementTree import fromstring as _fromstring
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rlpe.config import PipelineConfig
from rlpe.config_io import load_config, save_config
from rlpe.gemma_postprocess import GemmaRuntime, batch_gemma_postprocess_rows
from rlpe.grobid import extract_figure_caption, parse_paper_metadata_from_tei

_TEI_NS = "http://www.tei-c.org/ns/1.0"


# ---------------------------------------------------------------------------
# GROBID / TEI captions
# ---------------------------------------------------------------------------


def test_grobid_extract_figure_caption_dedups_repeated_grobid_fields() -> None:
    fig = _fromstring(
        f"<figure xmlns='{_TEI_NS}'>"
        "<head>Fig. 1 Radiolarians</head>"
        "<figDesc>Fig. 1 Radiolarians</figDesc>"
        "<note>Fig. 1 Radiolarians</note>"
        "<label>Fig. 1</label>"
        "</figure>"
    )
    ns = {"tei": _TEI_NS}
    assert extract_figure_caption(fig, ns) == "Fig. 1 Radiolarians Fig. 1"


def test_grobid_extract_figure_caption_falls_back_to_full_text() -> None:
    fig = _fromstring(f"<figure xmlns='{_TEI_NS}'><p>Only paragraph</p></figure>")
    ns = {"tei": _TEI_NS}
    assert extract_figure_caption(fig, ns) == "Only paragraph"


# ---------------------------------------------------------------------------
# GROBID metadata leaf elements
# ---------------------------------------------------------------------------


def test_grobid_metadata_prefers_article_title_over_leading_journal_title() -> None:
    xml = (
        f"<TEI xmlns='{_TEI_NS}'>"
        "<teiHeader><fileDesc><titleStmt>"
        "<title level='j'>Journal of Micropalaeontology</title>"
        "<title type='article'>A new radiolarian</title>"
        "</titleStmt></fileDesc></teiHeader>"
        "<text><body><p>Body</p></body></text></TEI>"
    )
    meta = parse_paper_metadata_from_tei(xml)
    assert meta.title == "A new radiolarian"
    assert meta.journal == "Journal of Micropalaeontology"


def test_grobid_metadata_reads_journal_from_monogr_leaf() -> None:
    xml = (
        f"<TEI xmlns='{_TEI_NS}'>"
        "<teiHeader><fileDesc><titleStmt>"
        "<title type='article'>A new radiolarian</title>"
        "</titleStmt></fileDesc>"
        "<sourceDesc><monogr>"
        "<title level='j'>Marine Micropaleontology</title>"
        "</monogr></sourceDesc></teiHeader>"
        "<text><body><p>Body</p></body></text></TEI>"
    )
    meta = parse_paper_metadata_from_tei(xml)
    assert meta.title == "A new radiolarian"
    assert meta.journal == "Marine Micropaleontology"


# ---------------------------------------------------------------------------
# Gemma batch parity with per-match writer
# ---------------------------------------------------------------------------


class _Backend:
    def __init__(self, result: dict) -> None:
        self.result = result
        self.calls = 0

    def infer_panel(self, **kwargs) -> dict:
        self.calls += 1
        return dict(self.result)


def _runtime(result: dict) -> GemmaRuntime:
    return GemmaRuntime(backend=_Backend(result), backend_name="test")


def _panel(tmp_path: Path) -> Path:
    path = tmp_path / "panel.png"
    Image.new("RGB", (4, 4), "white").save(path)
    return path


def _row(tmp_path: Path, species: str = "Genus species") -> dict:
    return {
        "panel_path": str(_panel(tmp_path)),
        "species": species,
        "caption_snippet": "Plate 1",
        "metadata": {},
    }


def test_batch_gemma_low_conf_refusal_marks_rejected_not_fallback(tmp_path: Path) -> None:
    runtime = _runtime(
        {
            "species": "Not a radiolarian",
            "confidence": 0.2,
            "is_radiolarian": False,
            "reasoning": "header crop",
        }
    )
    out = batch_gemma_postprocess_rows(runtime, [_row(tmp_path)], prompt_lang="en")

    assert out[0]["llm_rejected_non_radiolarian"] is True
    assert "gemma_fallback" not in out[0]
    assert out[0]["gemma_reasoning"] == "header crop"


def test_batch_gemma_high_conf_refusal_sets_reasoning(tmp_path: Path) -> None:
    runtime = _runtime(
        {
            "species": "Not a radiolarian",
            "confidence": 0.95,
            "is_radiolarian": False,
            "reasoning": "page footer",
        }
    )
    out = batch_gemma_postprocess_rows(runtime, [_row(tmp_path)], prompt_lang="en")

    assert out[0]["species"] is None
    assert out[0]["llm_rejected_non_radiolarian"] is True
    assert out[0]["gemma_reasoning"] == "page footer"


def test_batch_gemma_ignores_stale_error_on_success(tmp_path: Path) -> None:
    runtime = _runtime(
        {
            "species": "Genus species",
            "confidence": 0.95,
            "is_radiolarian": True,
            "error": "stale raw_text echo",
        }
    )
    out = batch_gemma_postprocess_rows(runtime, [_row(tmp_path)], prompt_lang="en")

    assert out[0]["gemma_used"] is True
    assert "gemma_error" not in out[0]


# ---------------------------------------------------------------------------
# config_io round-trip and validation
# ---------------------------------------------------------------------------


def test_save_load_round_trips_previously_dropped_fields(tmp_path: Path) -> None:
    cfg = PipelineConfig(
        pdf_dir=tmp_path / "pdfs",
        work_dir=tmp_path / "work",
        max_regions_per_caption=7,
        od_ocr_zoom=1.5,
        yolo_device="cpu",
        llm_morphology_max_species_per_paper=12,
        llm_morphology_max_context_chars=4200,
        llm_morphology_min_caption_chars=64,
        llm_match_batch_size=4,
        llm_per_panel_batch_size=3,
        image_decode_cache_mb=0,
        stream_rows=True,
    )
    path = tmp_path / "config.json"
    save_config(cfg, path)
    loaded = load_config(path)

    assert loaded.max_regions_per_caption == 7
    assert loaded.od_ocr_zoom == 1.5
    assert loaded.yolo_device == "cpu"
    assert loaded.llm_morphology_max_species_per_paper == 12
    assert loaded.llm_morphology_max_context_chars == 4200
    assert loaded.llm_morphology_min_caption_chars == 64
    assert loaded.llm_match_batch_size == 4
    assert loaded.llm_per_panel_batch_size == 3
    assert loaded.image_decode_cache_mb == 0
    assert loaded.stream_rows is True


def test_save_config_syncs_extra_promoted_keys_to_typed_values(tmp_path: Path) -> None:
    cfg = PipelineConfig(
        pdf_dir=tmp_path / "pdfs",
        work_dir=tmp_path / "work",
        extra={"od_ocr_zoom": 1.25},
    )
    assert cfg.od_ocr_zoom == 1.25
    # Simulate the CLI overriding the typed field after construction.
    cfg.od_ocr_zoom = 2.5
    path = tmp_path / "config.json"
    save_config(cfg, path)

    loaded = load_config(path)
    assert loaded.od_ocr_zoom == 2.5


def test_load_config_missing_required_path_raises_value_error(tmp_path: Path) -> None:
    path = tmp_path / "bad.json"
    path.write_text(json.dumps({"work_dir": str(tmp_path / "work")}), encoding="utf-8")

    with pytest.raises(ValueError, match="missing required field 'pdf_dir'"):
        load_config(path)


def test_load_config_rejects_non_string_path(tmp_path: Path) -> None:
    path = tmp_path / "bad.json"
    path.write_text(
        json.dumps({"pdf_dir": 123, "work_dir": str(tmp_path / "work")}),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="must be a string path"):
        load_config(path)


def test_load_config_rejects_non_object_extra(tmp_path: Path) -> None:
    path = tmp_path / "bad.json"
    path.write_text(
        json.dumps(
            {
                "pdf_dir": str(tmp_path / "pdfs"),
                "work_dir": str(tmp_path / "work"),
                "extra": [],
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="must be a JSON object"):
        load_config(path)


# ---------------------------------------------------------------------------
# Crossref cache single-flight + duplicate-request guard
# ---------------------------------------------------------------------------


def test_crossref_journal_concurrent_callers_wait_for_inflight_fetch(monkeypatch) -> None:
    import threading
    import time

    from rlpe import paper_metadata_cleanup as pmc

    pmc._CROSSREF_CACHE.clear()
    pmc._CROSSREF_INFLIGHT.clear()
    started = threading.Event()
    release = threading.Event()
    calls: list[str] = []

    class _Resp:
        status_code = 200

        def json(self) -> dict:
            return {"message": {"container-title": ["Concurrent Journal"]}}

    def fake_get(url, timeout):
        calls.append(url)
        started.set()
        release.wait(5)
        return _Resp()

    monkeypatch.setattr("requests.get", fake_get)
    results: list[str | None] = []

    def worker() -> None:
        results.append(pmc._crossref_get_journal("10.1234/concurrent-doi"))

    first = threading.Thread(target=worker)
    first.start()
    assert started.wait(5)
    second = threading.Thread(target=worker)
    second.start()
    time.sleep(0.05)
    release.set()
    first.join(5)
    second.join(5)

    assert results == ["Concurrent Journal", "Concurrent Journal"]
    assert len(calls) == 1
    pmc._CROSSREF_CACHE.clear()
    pmc._CROSSREF_INFLIGHT.clear()


def test_cleanup_metadata_skips_duplicate_journal_request_when_work_exists(monkeypatch) -> None:
    from rlpe import paper_metadata_cleanup as pmc

    monkeypatch.setattr(
        pmc,
        "_crossref_get_work",
        lambda doi, *, timeout_sec=5.0: {
            "journal": "Basin Research",
            "title": "ignored",
            "year": 2021,
            "authors": ["Xiao Liang"],
            "volume": "33",
            "issue": "4",
            "pages": "2383-2410",
        },
    )

    def fail_journal(*args, **kwargs):
        raise AssertionError("enrich_journal must not re-query Crossref for the same DOI")

    monkeypatch.setattr(pmc, "_crossref_get_journal", fail_journal)

    cleaned, _reasons = pmc.cleanup_paper_metadata(
        {
            "paper_id": "liang2021",
            "title": "A late Permian-Triassic trench-slope basin",
            "authors": [],
            "year": None,
            "journal": None,
            "doi": "10.1111/bre.12561",
        }
    )
    assert cleaned["journal"] == "Basin Research"
