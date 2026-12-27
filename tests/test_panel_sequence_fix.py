"""Regression tests for evidence-based panel sequence recovery."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from rlpe.pipeline import RadiolarianPipeline
from rlpe.semantic_engine import PanelBox
from rlpe.types import PanelCandidate


def _token(text: str, confidence: float, bbox):
    return SimpleNamespace(text=text, confidence=confidence, bbox=bbox)


def _pipeline_with_ocr(tokens):
    pipe = RadiolarianPipeline.__new__(RadiolarianPipeline)
    pipe.config = SimpleNamespace(extra={}, panels_dir=lambda: None)
    pipe._pass0_diag_by_fig = {}
    pipe._plate_ocr_tokens_cache_get = lambda *a, **k: None
    pipe._plate_ocr_tokens_cache_put = lambda *a, **k: None
    pipe._plate_ocr_image_hash = lambda image: "hash"
    pipe.ocr = SimpleNamespace(
        backend="easyocr",
        recognize_panel=lambda *a, **k: list(tokens),
        recognize_panel_label=lambda *a, **k: [],
    )
    return pipe


def test_partial_printed_number_ocr_is_not_discarded():
    pipe = _pipeline_with_ocr([_token("1", 0.95, (10, 10, 20, 20))])
    segmented = [
        PanelCandidate(panel_id=None, bbox=(0, 0, 100, 100), score=0.9),
        PanelCandidate(panel_id=None, bbox=(0, 100, 100, 100), score=0.9),
        PanelCandidate(panel_id=None, bbox=(0, 200, 100, 100), score=0.9),
    ]

    assignments = pipe._ocr_printed_panel_assignments(
        np.zeros((300, 100, 3), dtype=np.uint8),
        segmented,
        {1, 2, 3},
        cache_key=("paper", "fig"),
    )

    assert 1 in assignments
    assert assignments[1][2] == "1"
    assert pipe._pass0_diag_by_fig["fig"]["labels"] == [1]


def test_bbox_recovery_prefers_llm_visible_labels_over_rank(tmp_path):
    pipe = RadiolarianPipeline.__new__(RadiolarianPipeline)
    pipe.config = SimpleNamespace(
        extra={},
        panels_dir=lambda: tmp_path,
    )
    pipe.segmenter = SimpleNamespace(
        _segment_with_opencv=lambda image: [
            PanelCandidate(panel_id=None, bbox=(0, 0, 50, 50), score=0.9)
        ]
    )
    pipe._pass0_diag_by_fig = {}
    pipe._plate_ocr_tokens_cache_get = lambda *a, **k: None
    pipe._plate_ocr_tokens_cache_put = lambda *a, **k: None
    pipe._plate_ocr_image_hash = lambda image: "hash"
    pipe.ocr = SimpleNamespace(
        backend="easyocr",
        recognize_panel=lambda *a, **k: [],
        recognize_panel_label=lambda *a, **k: [],
    )
    rows = [
        {"panel_id": "1", "species": "Genus one", "metadata": {}},
        {"panel_id": "2", "species": "Genus two", "metadata": {}},
    ]
    llm_panels = [
        PanelBox(panel_id="1", bbox=(10, 10, 30, 30), visible_label="1", confidence=0.95),
        PanelBox(panel_id="2", bbox=(60, 60, 30, 30), visible_label="2", confidence=0.95),
    ]

    pipe._recover_bboxes_via_segmentation(
        rows,
        np.zeros((100, 100, 3), dtype=np.uint8),
        "paper",
        "fig",
        llm_panels=llm_panels,
    )

    assert rows[0]["bbox"] == [10, 10, 40, 40]
    assert rows[1]["bbox"] == [60, 60, 90, 90]
    assert rows[0]["metadata"]["association_method"] == "llm_visible_label"
    assert rows[1]["metadata"]["association_method"] == "llm_visible_label"
    assert "printed_panel_id" not in rows[0]["metadata"]
    assert rows[0]["metadata"]["llm_visible_label"] == "1"


def test_stage3_overwrites_only_unverified_positional_rows():
    from rlpe._pipeline.detection_stage3 import _stage3_should_overwrite

    assert _stage3_should_overwrite({"metadata": {}}) is True
    assert _stage3_should_overwrite(
        {"panel_path": "/old.png", "metadata": {"association_method": "positional_fallback"}}
    ) is True
    assert _stage3_should_overwrite(
        {"panel_path": "/old.png", "metadata": {"association_method": "printed_number_ocr"}}
    ) is False


def test_bbox_recovery_does_not_rank_pair_after_ocr_failure(tmp_path):
    pipe = RadiolarianPipeline.__new__(RadiolarianPipeline)
    pipe.config = SimpleNamespace(extra={}, panels_dir=lambda: tmp_path)
    pipe.segmenter = SimpleNamespace(
        _segment_with_opencv=lambda image: [
            PanelCandidate(panel_id=None, bbox=(0, 0, 50, 50), score=0.9),
            PanelCandidate(panel_id=None, bbox=(0, 50, 50, 50), score=0.9),
        ]
    )
    pipe._pass0_diag_by_fig = {}
    pipe._plate_ocr_tokens_cache_get = lambda *a, **k: None
    pipe._plate_ocr_tokens_cache_put = lambda *a, **k: None
    pipe._plate_ocr_image_hash = lambda image: "hash"

    def _fail_ocr(*args, **kwargs):
        raise RuntimeError("OCR crashed")

    pipe.ocr = SimpleNamespace(
        backend="easyocr",
        recognize_panel=_fail_ocr,
        recognize_panel_label=lambda *a, **k: [],
    )
    rows = [
        {"panel_id": "1", "species": "Genus one", "metadata": {}},
        {"panel_id": "2", "species": "Genus two", "metadata": {}},
    ]

    pipe._recover_bboxes_via_segmentation(
        rows,
        np.zeros((100, 100, 3), dtype=np.uint8),
        "paper",
        "fig",
    )

    assert all(row.get("bbox") is None for row in rows)
    assert all("panel_label_unresolved" in row["metadata"]["review_reasons"] for row in rows)


def test_bbox_recovery_leaves_unmatched_rows_unresolved_when_llm_panels_exist(tmp_path):
    pipe = RadiolarianPipeline.__new__(RadiolarianPipeline)
    pipe.config = SimpleNamespace(extra={}, panels_dir=lambda: tmp_path)
    pipe.segmenter = SimpleNamespace(
        _segment_with_opencv=lambda image: [
            PanelCandidate(panel_id=None, bbox=(0, 0, 50, 50), score=0.9),
            PanelCandidate(panel_id=None, bbox=(0, 50, 50, 50), score=0.9),
        ]
    )
    pipe._pass0_diag_by_fig = {}
    pipe._plate_ocr_tokens_cache_get = lambda *a, **k: None
    pipe._plate_ocr_tokens_cache_put = lambda *a, **k: None
    pipe._plate_ocr_image_hash = lambda image: "hash"
    def _unexpected_ocr(*args, **kwargs):
        raise AssertionError("OCR assignment must not run when LLM panels exist")

    pipe._ocr_printed_panel_assignments = _unexpected_ocr
    pipe.ocr = SimpleNamespace(backend="easyocr")
    rows = [
        {"panel_id": "1", "species": "Genus one", "metadata": {}},
        {"panel_id": "2", "species": "Genus two", "metadata": {}},
    ]
    llm_panels = [
        PanelBox(panel_id="1", bbox=(0, 0, 50, 50), visible_label="1", confidence=0.95)
    ]

    pipe._recover_bboxes_via_segmentation(
        rows,
        np.zeros((100, 100, 3), dtype=np.uint8),
        "paper",
        "fig",
        llm_panels=llm_panels,
    )

    assert rows[0]["bbox"] == [0, 0, 50, 50]
    assert rows[1].get("bbox") is None
    assert "panel_label_unresolved" in rows[1]["metadata"]["review_reasons"]


def test_bbox_recovery_skips_opencv_ocr_when_llm_panels_exist(tmp_path):
    pipe = RadiolarianPipeline.__new__(RadiolarianPipeline)
    pipe.config = SimpleNamespace(extra={}, panels_dir=lambda: tmp_path)
    pipe.segmenter = SimpleNamespace(
        _segment_with_opencv=lambda image: [
            PanelCandidate(panel_id=None, bbox=(0, 0, 50, 50), score=0.9),
            PanelCandidate(panel_id=None, bbox=(0, 50, 50, 50), score=0.9),
        ]
    )
    pipe._pass0_diag_by_fig = {}
    pipe._plate_ocr_tokens_cache_get = lambda *a, **k: None
    pipe._plate_ocr_tokens_cache_put = lambda *a, **k: None
    pipe._plate_ocr_image_hash = lambda image: "hash"

    def _unexpected_ocr(*args, **kwargs):
        raise AssertionError("OCR assignment must not run when LLM panels exist")

    pipe._ocr_printed_panel_assignments = _unexpected_ocr
    pipe.ocr = SimpleNamespace(backend="easyocr")
    rows = [
        {"panel_id": "1", "species": "Genus one", "metadata": {}},
        {"panel_id": "2", "species": "Genus two", "metadata": {}},
    ]
    llm_panels = [
        PanelBox(panel_id="P1", bbox=(0, 0, 50, 50), visible_label="1", confidence=0.95),
        PanelBox(panel_id="P2", bbox=(0, 50, 50, 50), visible_label="2", confidence=0.95),
    ]

    pipe._recover_bboxes_via_segmentation(
        rows,
        np.zeros((100, 100, 3), dtype=np.uint8),
        "paper",
        "fig",
        llm_panels=llm_panels,
    )

    assert rows[0]["bbox"] == [0, 0, 50, 50]
    assert rows[1]["bbox"] == [0, 50, 50, 100]


def test_bbox_recovery_skips_opencv_segmentation_when_llm_panels_exist(tmp_path):
    pipe = RadiolarianPipeline.__new__(RadiolarianPipeline)
    pipe.config = SimpleNamespace(extra={}, panels_dir=lambda: tmp_path)

    def _unexpected_open_cv(image):
        raise AssertionError("OpenCV segmentation must not run when LLM panels exist")

    pipe.segmenter = SimpleNamespace(_segment_with_opencv=_unexpected_open_cv)
    pipe._pass0_diag_by_fig = {}
    pipe._plate_ocr_tokens_cache_get = lambda *a, **k: None
    pipe._plate_ocr_tokens_cache_put = lambda *a, **k: None
    pipe._plate_ocr_image_hash = lambda image: "hash"
    pipe._ocr_printed_panel_assignments = lambda *a, **k: {}
    pipe.ocr = SimpleNamespace(backend="easyocr")
    rows = [
        {"panel_id": "1", "species": "Genus one", "metadata": {}},
        {"panel_id": "2", "species": "Genus two", "metadata": {}},
    ]
    llm_panels = [
        PanelBox(panel_id="P1", bbox=(0, 0, 50, 50), visible_label="1", confidence=0.95),
    ]

    pipe._recover_bboxes_via_segmentation(
        rows,
        np.zeros((100, 100, 3), dtype=np.uint8),
        "paper",
        "fig",
        llm_panels=llm_panels,
    )

    assert rows[0]["bbox"] == [0, 0, 50, 50]
    assert rows[1].get("bbox") is None


def test_specimen_panel_dedup_is_off_by_default():
    from rlpe._pipeline.finalize_filter import _dedup_enabled

    assert _dedup_enabled(SimpleNamespace(extra={})) is False
    assert _dedup_enabled(SimpleNamespace(extra={"dedup_species_panels": True})) is True


def test_bbox_recovery_can_disable_rank_fallback(tmp_path):
    pipe = RadiolarianPipeline.__new__(RadiolarianPipeline)
    pipe.config = SimpleNamespace(extra={}, panels_dir=lambda: tmp_path)
    pipe.segmenter = SimpleNamespace(
        _segment_with_opencv=lambda image: [
            PanelCandidate(panel_id=None, bbox=(0, 0, 50, 50), score=0.9),
            PanelCandidate(panel_id=None, bbox=(0, 50, 50, 50), score=0.9),
        ]
    )
    pipe._pass0_diag_by_fig = {}
    pipe._plate_ocr_tokens_cache_get = lambda *a, **k: None
    pipe._plate_ocr_tokens_cache_put = lambda *a, **k: None
    pipe._plate_ocr_image_hash = lambda image: "hash"
    pipe.ocr = SimpleNamespace(
        backend="easyocr",
        recognize_panel=lambda *a, **k: [],
        recognize_panel_label=lambda *a, **k: [],
    )
    rows = [
        {"panel_id": "1", "species": "Genus one", "metadata": {}},
        {"panel_id": "2", "species": "Genus two", "metadata": {}},
    ]

    pipe._recover_bboxes_via_segmentation(
        rows,
        np.zeros((100, 100, 3), dtype=np.uint8),
        "paper",
        "fig",
        allow_rank_fallback=False,
    )

    assert all(row.get("bbox") is None for row in rows)
    assert all("panel_label_unresolved" in row["metadata"]["review_reasons"] for row in rows)


def test_ocr_worker_crash_marks_read_failed_when_no_tokens_survive():
    pipe = _pipeline_with_ocr([])
    pipe.ocr.crash_count = 0

    def _crashed_empty_read(*args, **kwargs):
        pipe.ocr.crash_count += 1
        return []

    pipe.ocr.recognize_panel = _crashed_empty_read
    segmented = [
        PanelCandidate(panel_id=None, bbox=(0, 0, 50, 50), score=0.9),
        PanelCandidate(panel_id=None, bbox=(0, 50, 50, 50), score=0.9),
    ]

    assignments = pipe._ocr_printed_panel_assignments(
        np.zeros((100, 100, 3), dtype=np.uint8),
        segmented,
        {1, 2},
        cache_key=("paper", "fig"),
    )

    assert assignments == {}
    assert pipe._pass0_diag_by_fig["fig"]["read_failed"] is True


def test_corner_ocr_failure_marks_read_failed():
    pipe = _pipeline_with_ocr([])
    def _fail_corner(*args, **kwargs):
        raise RuntimeError("corner OCR crashed")

    pipe.ocr.recognize_panel_label = _fail_corner
    segmented = [
        PanelCandidate(panel_id=None, bbox=(0, 0, 50, 50), score=0.9),
        PanelCandidate(panel_id=None, bbox=(0, 50, 50, 50), score=0.9),
    ]

    assignments = pipe._ocr_printed_panel_assignments(
        np.zeros((100, 100, 3), dtype=np.uint8),
        segmented,
        {1, 2},
        cache_key=("paper", "fig"),
    )

    assert assignments == {}
    assert pipe._pass0_diag_by_fig["fig"]["read_failed"] is True


def test_recovery_ocr_exception_marks_read_failed(tmp_path):
    pipe = RadiolarianPipeline.__new__(RadiolarianPipeline)
    pipe.config = SimpleNamespace(extra={}, panels_dir=lambda: tmp_path)
    pipe.segmenter = SimpleNamespace(
        _segment_with_opencv=lambda image: [
            PanelCandidate(panel_id=None, bbox=(0, 0, 50, 50), score=0.9),
            PanelCandidate(panel_id=None, bbox=(0, 50, 50, 50), score=0.9),
        ]
    )
    pipe._pass0_diag_by_fig = {}
    pipe._plate_ocr_tokens_cache_get = lambda *a, **k: None
    pipe._plate_ocr_tokens_cache_put = lambda *a, **k: None
    pipe._plate_ocr_image_hash = lambda image: "hash"
    pipe.ocr = SimpleNamespace(backend="easyocr")

    def _fail_assignments(*args, **kwargs):
        raise RuntimeError("OCR assignment crashed")

    pipe._ocr_printed_panel_assignments = _fail_assignments
    rows = [
        {"panel_id": "1", "species": "Genus one", "metadata": {}},
        {"panel_id": "2", "species": "Genus two", "metadata": {}},
    ]

    pipe._recover_bboxes_via_segmentation(
        rows,
        np.zeros((100, 100, 3), dtype=np.uint8),
        "paper",
        "fig",
    )

    assert pipe._pass0_diag_by_fig["fig"]["read_failed"] is True
    assert all(row.get("bbox") is None for row in rows)
