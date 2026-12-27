"""Behavioral coverage for region preparation, segmentation and enrichment."""

from __future__ import annotations

import json
import threading
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
from PIL import Image

from rlpe._ocr.tokens import OCRToken
from rlpe.pipeline import RadiolarianPipeline
from rlpe.scale_bar import ScaleInfo
from rlpe.semantic_engine import CaptionPair, PanelBox, PlateClassification
from rlpe.types import CaptionRecord, FigureRegion, MatchResult, PanelCandidate


def _png(path: Path) -> Path:
    Image.new("RGB", (40, 40), "white").save(path)
    return path


def _caption(text: str = "Fig. 1. 1. Emiluvia orea") -> CaptionRecord:
    return CaptionRecord(paper_id="p1", figure_id="f1", caption=text, figure_number="1")


def _region(tmp_path: Path) -> FigureRegion:
    crop = _png(tmp_path / "region.png")
    return FigureRegion(page_index=1, bbox=(0, 0, 40, 40), crop_path=str(crop), region_id="r1")


def _pipeline(tmp_path: Path, **extra) -> RadiolarianPipeline:
    pipe = object.__new__(RadiolarianPipeline)
    pipe.config = SimpleNamespace(extra=dict(extra), save_intermediate=False)
    pipe.config.manifests_dir = lambda: tmp_path / "manifests"
    pipe.config.panels_dir = lambda: tmp_path / "panels"
    pipe.services = SimpleNamespace(
        config=pipe.config,
        semantic_engine=None,
        llm_runtime=None,
        ocr_backend=None,
        panel_segmenter=None,
        taxon_recognizer=None,
    )
    pipe._seg_lock = threading.Lock()
    pipe._llm_lock_if_needed = lambda: nullcontext()
    return pipe


def _match(panel_id: str = "1") -> MatchResult:
    return MatchResult(
        paper_id="p1",
        figure_id="f1",
        panel_id=panel_id,
        species="Emiluvia orea",
        panel_path=None,
        bbox=[0, 0, 10, 10],
        confidence=0.8,
        label_text=panel_id,
        metadata={},
    )


def test_process_region_returns_llm_first_results_without_classical_work(tmp_path):
    pipe = _pipeline(tmp_path)
    rows = [{"panel_id": "1"}]
    pipe._try_llm_first_region = MagicMock(return_value=rows)
    pipe._prepare_llm_region_stages = MagicMock()

    out = pipe._process_region(
        paper_id="p1",
        figure_id="f1",
        caption=_caption(),
        region_img=object(),
        region=_region(tmp_path),
        figure_index=1,
        section_links={},
        grobid_sections=[],
        knowledge_graph=None,
        best_page_index=1,
    )

    assert out is rows
    pipe._prepare_llm_region_stages.assert_not_called()


def test_process_region_returns_empty_when_stages_reject_plate(tmp_path):
    pipe = _pipeline(tmp_path)
    pipe._try_llm_first_region = MagicMock(return_value=None)
    pipe._prepare_llm_region_stages = MagicMock(return_value=None)

    out = pipe._process_region(
        paper_id="p1",
        figure_id="f1",
        caption=_caption(),
        region_img=object(),
        region=_region(tmp_path),
        figure_index=1,
        section_links={},
        grobid_sections=[],
        knowledge_graph=None,
        best_page_index=1,
    )

    assert out == []


def test_prepare_llm_region_stages_runs_three_stages(tmp_path):
    pipe = _pipeline(tmp_path)
    pairs = [CaptionPair(labels=["1"], species="Emiluvia orea")]
    boxes = [PanelBox(panel_id="1", bbox=(0, 0, 10, 10))]
    engine = SimpleNamespace(
        _stage_enabled=lambda stage: True,
        parse_caption=MagicMock(return_value=pairs),
        classify_plate=MagicMock(return_value=PlateClassification(panel_count_estimate=1)),
        segment_panels=MagicMock(return_value=boxes),
    )
    pipe.semantic_engine = engine

    out = pipe._prepare_llm_region_stages(
        paper_id="p1",
        figure_id="f1",
        caption=_caption(),
        region_img=_region(tmp_path).crop_path,
        region=_region(tmp_path),
        best_page_index=1,
    )

    assert out[0] == pairs
    assert out[1].is_radiolarian_plate is True
    assert out[2] == boxes
    assert out[3]["stage1_pairs"] == 1
    assert out[3]["stage3_panels"][0]["panel_id"] == "1"


def test_prepare_llm_region_stages_uses_prefetched_pairs(tmp_path):
    pipe = _pipeline(tmp_path)
    pairs = [CaptionPair(labels=["1"], species="Emiluvia orea")]
    engine = SimpleNamespace(
        _stage_enabled=lambda stage: stage == 1,
        parse_caption=MagicMock(),
    )
    pipe.semantic_engine = engine

    out = pipe._prepare_llm_region_stages(
        paper_id="p1",
        figure_id="f1",
        caption=_caption(),
        region_img=_region(tmp_path).crop_path,
        region=_region(tmp_path),
        best_page_index=1,
        prefetched_pairs=pairs,
    )

    assert out[0] is pairs
    engine.parse_caption.assert_not_called()


def test_prepare_llm_region_stages_rejects_weak_caption_and_saves_manifest(tmp_path):
    pipe = _pipeline(tmp_path)
    pipe.config.save_intermediate = True
    engine = SimpleNamespace(
        _stage_enabled=lambda stage: stage == 2,
        classify_plate=MagicMock(
            return_value=PlateClassification(is_radiolarian_plate=False, reasoning="diagram")
        ),
    )
    pipe.semantic_engine = engine
    pipe._try_range_chart_bridge = MagicMock()

    out = pipe._prepare_llm_region_stages(
        paper_id="p1",
        figure_id="f1",
        caption=_caption("Fig. 1"),
        region_img=_region(tmp_path).crop_path,
        region=_region(tmp_path),
        best_page_index=1,
    )

    assert out is None
    pipe._try_range_chart_bridge.assert_called_once()
    manifest = pipe.config.manifests_dir() / "p1" / "f1.json"
    assert json.loads(manifest.read_text(encoding="utf-8"))["llm_rejected"] is True


def test_prepare_llm_region_stages_overrides_rejection_with_strong_caption(tmp_path):
    pipe = _pipeline(tmp_path)
    pipe.config.extra["stage2_caption_override"] = True
    engine = SimpleNamespace(
        _stage_enabled=lambda stage: stage == 2,
        classify_plate=MagicMock(
            return_value=PlateClassification(is_radiolarian_plate=False, reasoning="diagram")
        ),
    )
    pipe.semantic_engine = engine
    pipe._try_range_chart_bridge = MagicMock()

    out = pipe._prepare_llm_region_stages(
        paper_id="p1",
        figure_id="f1",
        caption=_caption("Fig. 1; Fig. 2; Fig. 3. 1. Emiluvia orea"),
        region_img=_region(tmp_path).crop_path,
        region=_region(tmp_path),
        best_page_index=1,
    )

    assert out is not None
    assert out[3]["stage2_overridden"] is True


def test_prepare_llm_region_stages_falls_back_on_engine_error(tmp_path):
    pipe = _pipeline(tmp_path)
    engine = SimpleNamespace(
        _stage_enabled=lambda stage: True,
        parse_caption=MagicMock(side_effect=RuntimeError("parser down")),
    )
    pipe.semantic_engine = engine

    out = pipe._prepare_llm_region_stages(
        paper_id="p1",
        figure_id="f1",
        caption=_caption(),
        region_img=_region(tmp_path).crop_path,
        region=_region(tmp_path),
        best_page_index=1,
    )

    assert out == ([], None, [], {})


def test_segment_and_ocr_region_uses_llm_panels_when_classical_is_empty(tmp_path, monkeypatch):
    pipe = _pipeline(tmp_path)
    pipe.segmenter = SimpleNamespace(
        segment_image=MagicMock(return_value=[]), last_diagnostics={"status": "empty"}
    )
    pipe.ocr = SimpleNamespace(recognize=MagicMock(return_value=[]))
    pipe.taxon = SimpleNamespace(predict=MagicMock(return_value=[]))
    monkeypatch.setattr("rlpe.pipeline.count_expected_panels_from_caption", lambda _c: 1)
    monkeypatch.setattr("rlpe.pipeline.normalize_ocr_tokens", lambda tokens: tokens)
    monkeypatch.setattr("rlpe.pipeline.extract_scale_from_caption", lambda _c: ScaleInfo())
    monkeypatch.setattr("rlpe.pipeline.extract_scale_from_ocr_text", lambda _t: ScaleInfo())
    monkeypatch.setattr("rlpe.pipeline.detect_scale_bar_length_px", lambda _i: None)
    monkeypatch.setattr(
        "rlpe.pipeline.merge_scale_info", lambda *_a, **_kw: ScaleInfo(source="test")
    )
    boxes = [PanelBox(panel_id="7", bbox=(1, 2, 10, 10), visible_label="7")]

    panels, tokens, taxa, scale, diag = pipe._segment_and_ocr_region(
        paper_id="p1",
        figure_id="f1",
        caption=_caption(),
        region_img=np.zeros((40, 40, 3), dtype=np.uint8),
        region=_region(tmp_path),
        figure_index=1,
        best_page_index=1,
        llm_panels=boxes,
        llm_diag={},
    )

    assert panels[0].panel_id == "7"
    assert panels[0].metadata["method"] == "llm_stage3"
    assert tokens == [] and taxa == []
    assert scale.source == "test"
    assert diag["status"] == "ok"


def test_segment_and_ocr_region_creates_full_region_fallback(tmp_path, monkeypatch):
    pipe = _pipeline(tmp_path)
    pipe.segmenter = SimpleNamespace(segment_image=MagicMock(return_value=[]), last_diagnostics={})
    pipe.ocr = SimpleNamespace(recognize=MagicMock(return_value=[]))
    pipe.taxon = SimpleNamespace(predict=MagicMock(return_value=[]))
    monkeypatch.setattr("rlpe.pipeline.count_expected_panels_from_caption", lambda _c: None)
    monkeypatch.setattr("rlpe.pipeline.normalize_ocr_tokens", lambda tokens: tokens)
    monkeypatch.setattr("rlpe.pipeline.extract_scale_from_caption", lambda _c: ScaleInfo())
    monkeypatch.setattr("rlpe.pipeline.extract_scale_from_ocr_text", lambda _t: ScaleInfo())
    monkeypatch.setattr("rlpe.pipeline.detect_scale_bar_length_px", lambda _i: None)
    monkeypatch.setattr(
        "rlpe.pipeline.merge_scale_info", lambda *_a, **_kw: ScaleInfo(source="test")
    )

    panels, *_ = pipe._segment_and_ocr_region(
        paper_id="p1",
        figure_id="f1",
        caption=_caption(),
        region_img=np.zeros((40, 40, 3), dtype=np.uint8),
        region=_region(tmp_path),
        figure_index=1,
        best_page_index=1,
        llm_panels=[],
        llm_diag={},
    )

    assert panels[0].bbox == (0, 0, 40, 40)
    assert panels[0].metadata["fallback"] == "full_region_panel"


def test_crop_and_ocr_panels_clips_bbox_and_uses_label_ocr(tmp_path):
    pipe = _pipeline(tmp_path)
    token = OCRToken(text="7", confidence=0.9, bbox=(0, 0, 5, 5), token_type="label")
    pipe.ocr = SimpleNamespace(
        recognize_panel=MagicMock(return_value=[token]),
        recognize_panel_label=MagicMock(return_value=[token]),
    )
    panel = PanelCandidate(panel_id="P1", bbox=(-5, -5, 20, 20), score=0.8, metadata={})
    region = _region(tmp_path)

    pipe._crop_and_ocr_panels(
        [panel],
        np.zeros((40, 40, 3), dtype=np.uint8),
        "p1",
        "f1",
        1,
        "r2_",
        region,
    )

    assert panel.bbox == (0, 0, 15, 15)
    assert panel.panel_id == "7"
    assert panel.metadata["panel_id_source"] == "image_ocr"
    assert panel.metadata["caption_panel_id"] == "P1"
    assert Path(panel.image_path).name == "r2_panel_01.png"
    assert Path(panel.image_path).is_file()


def test_crop_and_ocr_panels_skips_empty_and_survives_ocr_errors(tmp_path):
    pipe = _pipeline(tmp_path)
    pipe.ocr = SimpleNamespace(
        recognize_panel=MagicMock(side_effect=RuntimeError("ocr down")),
        recognize_panel_label=MagicMock(side_effect=RuntimeError("label down")),
    )
    empty = PanelCandidate(panel_id="P1", bbox=(100, 100, 10, 10), score=0.1, metadata={})
    valid = PanelCandidate(panel_id="P2", bbox=(0, 0, 10, 10), score=0.8, metadata={})

    pipe._crop_and_ocr_panels(
        [empty, valid],
        np.zeros((40, 40, 3), dtype=np.uint8),
        "p1",
        "f1",
        1,
        "",
        _region(tmp_path),
    )

    assert empty.image_path is None
    assert valid.image_path is not None
    assert valid.panel_id == "P2"


def test_match_and_enrich_classical_attaches_caption_geology(tmp_path, monkeypatch):
    pipe = _pipeline(tmp_path)
    matches = [_match("1")]
    monkeypatch.setattr("rlpe.pipeline.match_panels", lambda *_a, **_kw: matches)
    monkeypatch.setattr(
        "rlpe.pipeline._panel_level_captions",
        lambda _text, _ids: ({"1": "1. Emiluvia orea, Campanian"}, True),
    )
    monkeypatch.setattr(
        "rlpe.geology_extraction.link_panels_to_geology",
        lambda *_a, **_kw: {"1": [{"label": "caption", "age": "Campanian"}]},
    )
    pipe._filter_classical_hallucinations = lambda rows, *_a: rows

    out = pipe._match_and_enrich_classical(
        paper_id="p1",
        figure_id="f1",
        caption=_caption(),
        region_img=np.zeros((40, 40, 3), dtype=np.uint8),
        region=_region(tmp_path),
        figure_index=1,
        section_links={"Emiluvia orea": [{"label": "section", "age": "Maastrichtian"}]},
        grobid_sections=[],
        knowledge_graph=None,
        best_page_index=1,
        llm_caption_pairs=[CaptionPair(labels=["1"], species="Emiluvia orea")],
        llm_plate_cls=None,
        llm_diag={},
        panels=[],
        ocr_tokens=[],
        taxon_entities=[],
        merged_scale=ScaleInfo(value=10.0, unit="um"),
        seg_diag={},
    )

    assert out[0]["metadata"]["geology_scope"] == "panel_caption"
    assert out[0]["metadata"]["geology_links"][0]["label"] == "caption"
    assert out[0]["metadata"]["scale_bar"]["value"] == 10.0
    assert out[0]["caption_pairs"][0]["species"] == "Emiluvia orea"


def test_match_and_enrich_classical_skips_stage4_for_placeholder(tmp_path, monkeypatch):
    pipe = _pipeline(tmp_path)
    matches = [_match("1")]
    monkeypatch.setattr("rlpe.pipeline.match_panels", lambda *_a, **_kw: matches)
    monkeypatch.setattr("rlpe.pipeline._panel_level_captions", lambda *_a: ({}, False))
    pipe.semantic_engine = SimpleNamespace(_stage_enabled=lambda stage: stage == 4)
    pipe._apply_llm_stage4 = MagicMock()
    pipe._filter_classical_hallucinations = lambda rows, *_a: rows

    out = pipe._match_and_enrich_classical(
        paper_id="p1",
        figure_id="f1",
        caption=_caption("Auto-generated figure for page 1"),
        region_img=np.zeros((40, 40, 3), dtype=np.uint8),
        region=_region(tmp_path),
        figure_index=1,
        section_links={},
        grobid_sections=[],
        knowledge_graph=None,
        best_page_index=1,
        llm_caption_pairs=[],
        llm_plate_cls=None,
        llm_diag={},
        panels=[],
        ocr_tokens=[],
        taxon_entities=[],
        merged_scale=ScaleInfo(),
        seg_diag={},
    )

    pipe._apply_llm_stage4.assert_not_called()
    assert "stage4_skipped" in out[0]["metadata"]["llm_diagnostic"]
