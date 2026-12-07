"""Regression tests for the 2026-12-05 export/image audit fixes."""

from __future__ import annotations

import csv
import io
import json
import sys
import types
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from rlpe.evaluation import (
    EvaluationReport,
    GoldPanel,
    compare_before_after,
    evaluate,
    load_predictions_jsonl,
    write_json_report,
    write_markdown_report,
)
from rlpe.evaluation.gold import load_gold_dir, match_panel, write_gold
from rlpe.export import copy_assets
from rlpe.exporters import write_csv, write_dwca_zip, write_ml_split, write_parquet
from rlpe.exporters.analysis import CSV_COLUMNS, AnalysisOptions
from rlpe.exporters.archive import DwCAOptions, _occurrence_row
from rlpe.exporters.xlsx import write_xlsx
from rlpe.morphology_locator import locate_morphology_context
from rlpe.ocr import OCRBackend, OCRToken
from rlpe.ocr_corrections import apply_corrections
from rlpe.provenance import build_provenance
from rlpe.scale_bar import extract_scale_from_ocr_text
from rlpe.schema_models import (
    PanelMetadata,
    PanelRecord,
    ProvenanceRecord,
    RunOutput,
)
from rlpe.segmentation import PanelSegmenter, SegmentationConfig
from rlpe.types import PanelCandidate


def _panel(
    *,
    paper_id: str = "p1",
    figure_id: str = "f1",
    panel_id: str | None = "1",
    species: str | None = "Genus species",
    confidence: float = 0.8,
) -> PanelRecord:
    return PanelRecord(
        paper_id=paper_id,
        figure_id=figure_id,
        panel_id=panel_id,
        species=species,
        confidence=confidence,
        panel_path="panel.png",
        bbox=[0, 0, 10, 10],
        metadata=PanelMetadata(
            panel_score=0.5,
            ocr_count=1,
            taxon_count=1,
            figure_number="1",
            page_index=1,
            matcher_used=True,
            matcher_type="heuristic",
            matcher_conf=confidence,
            caption_pairs_used=True,
            extraction_source="test",
        ),
    )


def _run(panels: list[PanelRecord] | None = None) -> RunOutput:
    return RunOutput(
        provenance=ProvenanceRecord(**build_provenance().to_dict()),
        panels=panels if panels is not None else [_panel()],
    )


def _pred(panel_id: str | None = "1", species: str | None = "Genus species", **extra):
    return {
        "paper_id": "p1",
        "figure_id": "f1",
        "panel_id": panel_id,
        "species": species,
        "metadata": {"matcher_type": "heuristic"},
        **extra,
    }


def _assert_fsync_failure_preserves_old(tmp_path, monkeypatch, target, invoke):
    target.write_bytes(b"OLD-GOOD")
    monkeypatch.setattr(
        "rlpe.export.os.fsync", lambda _fd: (_ for _ in ()).throw(RuntimeError("disk full"))
    )
    with pytest.raises(RuntimeError, match="disk full"):
        invoke()
    assert target.read_bytes() == b"OLD-GOOD"


def test_analysis_csv_is_atomic(tmp_path, monkeypatch):
    target = tmp_path / "out.csv"
    _assert_fsync_failure_preserves_old(
        tmp_path, monkeypatch, target, lambda: write_csv(_run(), target)
    )


def test_analysis_parquet_is_atomic(tmp_path, monkeypatch):
    pytest.importorskip("pyarrow")
    target = tmp_path / "out.parquet"
    _assert_fsync_failure_preserves_old(
        tmp_path, monkeypatch, target, lambda: write_parquet(_run(), target)
    )


def test_ml_jsonl_is_atomic(tmp_path, monkeypatch):
    target = tmp_path / "train.jsonl"
    _assert_fsync_failure_preserves_old(
        tmp_path, monkeypatch, target, lambda: write_ml_split(_run(), tmp_path)
    )


def test_dwca_zip_is_atomic(tmp_path, monkeypatch):
    target = tmp_path / "out.zip"
    _assert_fsync_failure_preserves_old(
        tmp_path, monkeypatch, target, lambda: write_dwca_zip(_run(), target)
    )


def test_json_report_is_atomic(tmp_path, monkeypatch):
    target = tmp_path / "report.json"
    _assert_fsync_failure_preserves_old(
        tmp_path, monkeypatch, target, lambda: write_json_report(EvaluationReport(), target)
    )


def test_markdown_report_is_atomic(tmp_path, monkeypatch):
    target = tmp_path / "report.md"
    _assert_fsync_failure_preserves_old(
        tmp_path, monkeypatch, target, lambda: write_markdown_report(EvaluationReport(), target)
    )


def test_gold_jsonl_is_atomic(tmp_path, monkeypatch):
    target = tmp_path / "gold.jsonl"
    _assert_fsync_failure_preserves_old(
        tmp_path,
        monkeypatch,
        target,
        lambda: write_gold([GoldPanel("p1", "f1", "1", "Genus species")], target),
    )


def test_dwca_meta_and_occurrence_share_options_and_are_formula_safe(tmp_path):
    target = tmp_path / "custom.zip"
    run = _run([_panel(species="=cmd|'/c calc'!A1")])
    opts = DwCAOptions(
        encoding="utf-16",
        fields_terminated_by="|",
        lines_terminated_by="\r\n",
        fields_enclosed_by='"',
    )
    write_dwca_zip(run, target, options=opts)
    with zipfile.ZipFile(target) as zf:
        meta_text = zf.read("meta.xml").decode("utf-16")
        occurrence = zf.read("occurrence.txt").decode("utf-16")
    root = ET.fromstring(meta_text)
    core = root.find("{http://rs.tdwg.org/dwc/text/}core")
    assert core is not None
    assert core.attrib["encoding"].lower() == "utf-16"
    assert core.attrib["fieldsTerminatedBy"] == "|"
    assert core.attrib["linesTerminatedBy"] == "\r\n"
    assert core.attrib["fieldsEnclosedBy"] == '"'
    rows = list(csv.DictReader(io.StringIO(occurrence), delimiter="|", quotechar='"'))
    assert rows[0]["scientificName"] == "'=cmd|'/c calc'!A1"


def test_occurrence_id_escapes_colon_ambiguity():
    left = _occurrence_row(_panel(paper_id="a:b", figure_id="c", panel_id="d"))
    right = _occurrence_row(_panel(paper_id="a", figure_id="b:c", panel_id="d"))
    assert left["occurrenceID"] != right["occurrenceID"]


def test_load_predictions_jsonl_keeps_confidence(tmp_path):
    path = tmp_path / "pred.jsonl"
    path.write_text(json.dumps(_pred(confidence=0.37)) + "\n", encoding="utf-8")
    assert load_predictions_jsonl(path)[0]["confidence"] == 0.37


def test_missing_panel_or_figure_id_counts_as_fp():
    gold = [GoldPanel("p1", "f1", "1", "Genus species")]
    preds = [
        _pred(panel_id=None, species="Wrong one"),
        _pred(figure_id=None, species="Wrong two"),
    ]
    report = evaluate(preds, gold)
    assert report.papers["p1"].panel_match == 0
    assert report.papers["p1"].species_fp == 2
    assert report.papers["p1"].species_fn == 1


def test_synthetic_rows_are_filtered_even_with_species():
    pred = _pred(species="Synthetic species")
    pred["metadata"]["matcher_type"] = "synthetic-fallback"
    report = evaluate([pred], [GoldPanel("p1", "f1", "1", "Genus species")])
    assert report.papers["p1"].n_pred_panels == 0
    assert report.papers["p1"].species_fp == 0


@pytest.mark.parametrize(("gold_label", "pred_label"), [("Ø", "O"), ("Æ", "AE")])
def test_unicode_panel_labels_match_ascii_ocr(gold_label, pred_label):
    gold = GoldPanel("p1", "f1", gold_label, "Genus species")
    assert match_panel(gold, "p1", pred_label)


def test_evaluate_normalizes_leading_zero_panel_ids():
    report = evaluate(
        [_pred(panel_id="01")],
        [GoldPanel("p1", "f1", "1", "Genus species")],
    )
    assert report.papers["p1"].species_tp == 1


def test_ocr_cache_hit_does_not_reuse_previous_image_tokens():
    from rlpe.pipeline import RadiolarianPipeline

    pipe = object.__new__(RadiolarianPipeline)
    pipe._plate_ocr_tokens_cache = {}
    pipe._pass0_diag_by_fig = {}
    pipe.config = SimpleNamespace(extra={})
    pipe.ocr = SimpleNamespace(
        backend="easyocr",
        recognize_panel=lambda image, bbox: [OCRToken("2", 0.9, (40, 40, 10, 10))],
    )
    pipe._plate_ocr_tokens_cache_put(("p1", "f1"), [OCRToken("1", 0.9, (40, 40, 10, 10))])
    segment = PanelCandidate(panel_id=None, bbox=(0, 0, 100, 100), score=0.9)
    assignments = pipe._ocr_printed_panel_assignments(
        np.zeros((100, 100, 3), dtype=np.uint8),
        [segment],
        {2},
        cache_key=("p1", "f1"),
    )
    assert 2 in assignments


def test_xlsx_uses_top_level_geology_contexts(tmp_path):
    from openpyxl import load_workbook

    payload = _run().model_dump()
    payload["panels"][0]["metadata"]["geology_links"] = [
        {"geology_context_id": "old", "formation": "OLD"}
    ]
    payload["geology_contexts"] = [{"geology_context_id": "new", "formation": "NEW"}]
    target = tmp_path / "out.xlsx"
    write_xlsx(payload, str(target))
    ws = load_workbook(target, read_only=True)["geology_contexts"]
    values = list(ws.values)
    assert values[1][1] == "new"
    assert values[1][10] == "NEW"


def test_copy_assets_preserves_same_basename(tmp_path):
    src_a = tmp_path / "a"
    src_b = tmp_path / "b"
    dst = tmp_path / "dst"
    src_a.mkdir()
    src_b.mkdir()
    (src_a / "panel.png").write_bytes(b"A")
    (src_b / "panel.png").write_bytes(b"B")
    rows = copy_assets(
        [{"panel_path": str(src_a / "panel.png")}, {"panel_path": str(src_b / "panel.png")}],
        dst,
    )
    paths = [Path(row["panel_path"]) for row in rows]
    assert paths[0] != paths[1]
    assert paths[0].read_bytes() == b"A"
    assert paths[1].read_bytes() == b"B"


def test_copy_assets_repeated_identical_export_is_idempotent(tmp_path):
    src = tmp_path / "panel.png"
    dst = tmp_path / "dst"
    src.write_bytes(b"same")

    first = copy_assets([{"panel_path": str(src)}], dst)
    second = copy_assets([{"panel_path": str(src)}], dst)

    assert Path(first[0]["panel_path"]) == Path(second[0]["panel_path"])
    assert [p.name for p in dst.iterdir()] == ["panel.png"]


def test_copy_assets_changed_content_does_not_overwrite_existing(tmp_path):
    src = tmp_path / "panel.png"
    dst = tmp_path / "dst"
    src.write_bytes(b"old")
    first = copy_assets([{"panel_path": str(src)}], dst)
    src.write_bytes(b"new")
    second = copy_assets([{"panel_path": str(src)}], dst)

    assert Path(first[0]["panel_path"]).read_bytes() == b"old"
    assert Path(second[0]["panel_path"]).read_bytes() == b"new"
    assert Path(first[0]["panel_path"]) != Path(second[0]["panel_path"])

    third = copy_assets([{"panel_path": str(src)}], dst)

    assert Path(third[0]["panel_path"]) == Path(second[0]["panel_path"])
    assert sorted(p.name for p in dst.iterdir()) == ["panel.png", "panel_2.png"]


def test_load_gold_dir_preserves_explicit_caption_parsed(tmp_path):
    (tmp_path / "gold.jsonl").write_text(
        json.dumps({"paper_id": "p1", "figure_id": "f1", "panel_id": "1", "species": "A"})
        + "\n"
        + json.dumps(
            {
                "paper_id": "p1",
                "figure_id": "f1",
                "panel_id": "2",
                "species": "B",
                "source": "caption-parsed",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    panels = load_gold_dir(tmp_path, default_source="manual")
    assert [p.source for p in panels] == ["manual", "caption-parsed"]


def test_compare_before_after_uses_normalize_species():
    rows = [{"paper_id": "p1", "figure_id": "f1", "panel_id": "1", "species": "Genus II"}]
    gold = [{**rows[0], "species": "Genus 2"}]
    result = compare_before_after(rows, rows, gold)
    assert result["match_acc_before"] == 1.0
    assert result["match_acc_after"] == 1.0


def test_empty_parquet_preserves_columns(tmp_path):
    pytest.importorskip("pyarrow")
    import pyarrow.parquet as pq

    target = tmp_path / "empty.parquet"
    assert write_parquet(_run([]), target) == 0
    assert pq.read_table(target).column_names == CSV_COLUMNS


def test_paddleocr_27_receives_use_gpu(tmp_path, monkeypatch):
    calls = []

    class FakePaddleOCR:
        def __init__(self, use_gpu=None, lang=None, use_angle_cls=None, **kwargs):
            if use_gpu is None:
                raise ValueError("2.7 requires use_gpu")
            calls.append({"use_gpu": use_gpu, "lang": lang, "use_angle_cls": use_angle_cls})
            self.kwargs = kwargs

    fake_module = types.ModuleType("paddleocr")
    fake_module.PaddleOCR = FakePaddleOCR
    monkeypatch.setitem(sys.modules, "paddleocr", fake_module)
    monkeypatch.setitem(sys.modules, "easyocr", None)
    backend = OCRBackend(backend="paddleocr", use_gpu=False, lang="en")
    assert backend._lazy_init() is not None
    assert calls == [{"use_gpu": False, "lang": "en", "use_angle_cls": True}]


@pytest.mark.parametrize(("lang", "expected"), [("ko", "korean"), ("fr", "french")])
def test_paddle_language_mappings(lang, expected):
    assert OCRBackend(backend="paddleocr", lang=lang)._paddle_lang() == expected


def test_scale_ocr_continues_after_out_of_range_first_candidate():
    info = extract_scale_from_ocr_text("scale bar 99999 mm; scale bar 50 um")
    assert info.value == 50
    assert info.unit == "um"


def test_morphology_sp_anchor_matches_without_period():
    sections = [
        {
            "section_id": "s1",
            "section_type": "systematic_paleontology",
            "title": "Systematic Paleontology",
            "text": "Genus sp Description: test 180-220 µm long.",
        }
    ]
    ctx = locate_morphology_context("Genus sp.", sections)
    assert ctx is not None
    assert ctx["section_id"] == "s1"


def test_watershed_masks_subframe_background(monkeypatch):
    binary = np.zeros((40, 60), dtype=np.uint8)
    binary[5:35, 5:25] = 255
    binary[5:35, 24:35] = 255
    binary[36:39, 50:58] = 255
    seen = {}

    def capture_watershed(image, markers):
        seen["background"] = int(markers[37, 51])
        seen["other_component"] = int(markers[10, 54])
        return cv2_watershed(image, markers)

    import cv2

    cv2_watershed = cv2.watershed
    monkeypatch.setattr(cv2, "watershed", capture_watershed)
    PanelSegmenter._watershed_split_cc(
        np.zeros((40, 60), dtype=np.uint8), binary, (0, 0, 60, 40), min_seed_area=1
    )
    assert seen == {"background": -1, "other_component": -1}


def test_sam2_initialization_failure_is_not_retried(monkeypatch):
    calls = []
    build = types.ModuleType("sam2.build_sam")
    predictor = types.ModuleType("sam2.sam2_image_predictor")

    def fail_build(*args, **kwargs):
        calls.append(1)
        raise RuntimeError("bad checkpoint")

    build.build_sam2 = fail_build
    predictor.SAM2ImagePredictor = object
    monkeypatch.setitem(sys.modules, "sam2", types.ModuleType("sam2"))
    monkeypatch.setitem(sys.modules, "sam2.build_sam", build)
    monkeypatch.setitem(sys.modules, "sam2.sam2_image_predictor", predictor)
    segmenter = PanelSegmenter(SegmentationConfig(use_sam2=True))
    assert segmenter._lazy_init_sam2() is None
    assert segmenter._lazy_init_sam2() is None
    assert len(calls) == 1


def test_sam2_box_prompt_uses_inclusive_bbox():
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    image[10:30, 20:50] = 255
    segmenter = PanelSegmenter(SegmentationConfig(use_sam2=False, grid_size=2))
    _points, boxes = segmenter._generate_sam2_prompts(image)
    assert (20.0, 10.0, 51.0, 31.0) in boxes


def test_sam2_inference_failure_is_logged(monkeypatch, caplog):
    class BrokenPredictor:
        def set_image(self, image):
            raise RuntimeError("inference boom")

    segmenter = PanelSegmenter(SegmentationConfig(use_sam2=False))
    monkeypatch.setattr(segmenter, "_segment_with_opencv", lambda image: ["fallback"])
    with caplog.at_level("WARNING", logger="rlpe.segmentation"):
        assert segmenter._segment_with_sam2(
            np.zeros((10, 10, 3), dtype=np.uint8), BrokenPredictor()
        ) == ["fallback"]
    assert "inference boom" in caplog.text


def test_ocr_correction_does_not_turn_f1_into_ll():
    assert apply_corrections("F1") == "F1"
    assert apply_corrections("Genus F1") == "Genus F1"
