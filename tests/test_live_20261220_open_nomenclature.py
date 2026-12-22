from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
pytest.importorskip("cv2")

from rlpe.semantic_engine import caption_nomenclature_strength_for_label

CAP = (
    "Fig. 6 Middle Jurassic radiolarians from the Omama Complex. "
    "(1) Striatojaponocapsa sp. cf. S. plicarum (Yao). (2–20, 22, 23, 25–28) Closed nassellarian."
)


def test_caption_strength_cf_detected_for_label():
    species, strength = caption_nomenclature_strength_for_label(CAP, "1")
    assert strength == "cf."
    assert "sp. cf." in (species or "").lower()


def test_caption_strength_none_for_plain_species():
    _, strength = caption_nomenclature_strength_for_label(
        "Fig. 8 (1) Yaocapsa mastoidea (Yao).", "1"
    )
    assert strength == "none"


def test_llm_first_preserves_cf_from_caption(tmp_path):
    from rlpe.config import PipelineConfig

    with (
        patch("rlpe.pipeline.GrobidClient"),
        patch("rlpe.pipeline.OCRBackend"),
        patch("rlpe.pipeline.TaxonRecognizer"),
        patch("rlpe.pipeline.PanelSegmenter"),
    ):
        cfg = PipelineConfig(pdf_dir=tmp_path, work_dir=tmp_path / "work")
        cfg.extra["use_llm_first"] = True
        from rlpe.pipeline import RadiolarianPipeline

        pipe = RadiolarianPipeline(cfg)
    from rlpe.types import CaptionRecord, FigureRegion

    backend = MagicMock()
    backend.backend_name = "test_llm"
    backend.infer_panel.return_value = {
        "fallback_used": False,
        "panels": [{"label": "1", "species": "Striatojaponocapsa plicarum", "confidence": 0.98}],
    }
    runtime = MagicMock()
    runtime.backend = backend
    pipe.gemma_runtime = runtime
    cap = CaptionRecord(
        paper_id="test", figure_id="fig6", caption=CAP, entities=[], figure_number="6", page_index=6
    )
    region = FigureRegion(
        page_index=6, bbox=(0, 0, 100, 100), crop_path="x.png", score=0.9, region_id="r1"
    )
    mock_img = MagicMock()
    with patch("rlpe.pipeline.cv2") as mock_cv2, patch("PIL.Image") as mock_pil:
        mock_cv2.cvtColor.return_value = MagicMock()
        mock_pil.fromarray.return_value = mock_img
        rows = pipe._llm_first_extract(
            paper_id="p",
            figure_id="f6",
            caption=cap,
            region_img=MagicMock(shape=(100, 100, 3)),
            region=region,
            figure_index=1,
        )
    assert rows, "expected at least one row"
    row = rows[0]
    assert "sp. cf." in row["species"].lower(), row["species"]
    assert row["confidence"] <= 0.55
    assert row["metadata"]["open_nomenclature_strength"] == "cf."
