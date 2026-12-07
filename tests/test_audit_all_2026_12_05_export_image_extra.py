"""Extra regressions for export/OCR audit findings not covered by the first pass."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from openpyxl import load_workbook
from PIL import Image

from rlpe.evaluation.image_label_check import run_image_label_check
from rlpe.exporters.analysis import _to_analysis_row
from rlpe.exporters.xlsx import write_xlsx
from rlpe.ocr import OCRBackend
from rlpe.schema_models import PanelMetadata, PanelRecord
from rlpe.segmentation import PanelSegmenter, SegmentationConfig


def _panel(**kwargs) -> PanelRecord:
    return PanelRecord(
        paper_id=kwargs.get("paper_id", "p1"),
        figure_id=kwargs.get("figure_id", "f1"),
        panel_id=kwargs.get("panel_id", "1"),
        species=kwargs.get("species", "Genus species"),
        confidence=0.8,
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
            matcher_conf=0.8,
            caption_pairs_used=True,
            extraction_source="test",
        ),
    )


def test_analysis_occurrence_id_escapes_colon_ambiguity():
    left = _to_analysis_row(_panel(paper_id="a:b", figure_id="c", panel_id="d"))
    right = _to_analysis_row(_panel(paper_id="a", figure_id="b:c", panel_id="d"))
    assert left["occurrenceID"] != right["occurrenceID"]


def test_xlsx_locality_accepts_gui_locality_key(tmp_path):
    target = tmp_path / "out.xlsx"
    write_xlsx(
        {
            "panels": [],
            "localities": [{"paper_id": "p1", "locality": "Méouge"}],
            "paleo_coordinates": [],
        },
        str(target),
    )
    ws = load_workbook(target, read_only=True)["localities"]
    values = list(ws.values)
    assert values[1][2] == "Méouge"


def test_sam2_mask_bbox_includes_last_row_and_column():
    segmenter = PanelSegmenter(SegmentationConfig(use_sam2=False, min_area=1))
    mask = np.ones((11, 11), dtype=bool)
    candidates = segmenter._masks_to_candidates(
        np.stack([mask]), np.array([0.99]), method="sam2-box"
    )
    assert candidates[0].bbox == (0, 0, 11, 11)


def test_paddleocr_3_ndarray_polygons_are_normalized():
    result = {
        "rec_texts": ["7a"],
        "rec_scores": [0.95],
        "dt_polys": [np.array([[1, 2], [3, 2], [3, 4], [1, 4]], dtype=np.float32)],
    }
    out = OCRBackend._normalize_paddle_result(result)
    assert len(out) == 1
    assert out[0][1] == "7a"


def test_image_label_alpha_suffix_matches(tmp_path):
    image = tmp_path / "panel.png"
    Image.new("RGB", (20, 20), "white").save(image)

    class Reader:
        def readtext(self, _arr):
            return [([0, 0, 1, 1], "7a", 0.99)]

    stats = run_image_label_check(
        [{"paper_id": "p1", "figure_id": "f1", "panel_id": "7a", "panel_path": str(image)}],
        tmp_path,
        reader=Reader(),
    )
    assert stats["papers"]["p1"]["n_image_label_match"] == 1


def test_image_label_cache_hit_uses_cached_tokens(tmp_path):
    first = tmp_path / "first.png"
    second = tmp_path / "second.png"
    Image.new("RGB", (20, 20), "white").save(first)
    Image.new("RGB", (20, 20), "black").save(second)
    cache_path = tmp_path / "cache.json"
    stat = second.stat()
    cache_path.write_text(
        json.dumps({str(second): [stat.st_size, stat.st_mtime_ns, ["7"]]}),
        encoding="utf-8",
    )

    class Reader:
        def readtext(self, _arr):
            return [([0, 0, 1, 1], "100µm", 0.99), ([2, 2, 1, 1], "5", 0.99)]

    preds = [
        {"paper_id": "p1", "figure_id": "f1", "panel_id": "5", "panel_path": str(first)},
        {"paper_id": "p1", "figure_id": "f1", "panel_id": "7", "panel_path": str(second)},
    ]
    stats = run_image_label_check(preds, tmp_path, reader=Reader(), cache_path=cache_path)
    assert stats["papers"]["p1"]["n_image_label_match"] == 2


def test_image_label_cache_preserves_separate_scale_unit(tmp_path):
    image = tmp_path / "panel.png"
    Image.new("RGB", (20, 20), "white").save(image)
    cache_path = tmp_path / "cache.json"

    class Reader:
        def readtext(self, _arr):
            return [
                ([0, 0, 1, 1], "5", 0.99),
                ([2, 2, 1, 1], "100", 0.99),
                ([3, 3, 1, 1], "µm", 0.99),
            ]

    preds = [{"paper_id": "p1", "figure_id": "f1", "panel_id": "5", "panel_path": str(image)}]
    first = run_image_label_check(preds, tmp_path, reader=Reader(), cache_path=cache_path)
    second = run_image_label_check(preds, tmp_path, reader=Reader(), cache_path=cache_path)

    assert first["papers"]["p1"]["n_image_label_match"] == 1
    assert second["papers"]["p1"]["n_image_label_match"] == 1
    assert second["aggregate"]["n_cache_hits"] == 1
