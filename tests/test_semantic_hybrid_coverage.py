"""Coverage for the LLM-first/caption hybrid region path."""

from __future__ import annotations

from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from rlpe.pipeline import RadiolarianPipeline
from rlpe.semantic_engine import CaptionPair, PanelBox
from rlpe.types import CaptionRecord, FigureRegion


def _caption(text: str = "Fig. 1. 1. Emiluvia orea; 2. Stichocapsa antiqua.") -> CaptionRecord:
    return CaptionRecord(paper_id="p1", figure_id="f1", caption=text, figure_number="1")


def _region() -> FigureRegion:
    return FigureRegion(page_index=1, bbox=(0, 0, 100, 100), region_id="r1")


def _row(panel_id: str, species: str | None) -> dict:
    return {
        "paper_id": "p1",
        "figure_id": "f1",
        "panel_id": panel_id,
        "species": species,
        "panel_path": None,
        "bbox": None,
        "confidence": 0.8,
        "label_text": panel_id,
        "metadata": {},
    }


def _pipeline(
    rows, *, use_llm_first: bool = True, runtime=True, engine=None
) -> RadiolarianPipeline:
    pipe = object.__new__(RadiolarianPipeline)
    pipe.config = SimpleNamespace(extra={"use_llm_first": use_llm_first}, llm_stage3_enabled=False)
    pipe.services = SimpleNamespace(
        config=pipe.config,
        llm_runtime=SimpleNamespace(backend=object(), backend_name="fake") if runtime else None,
        semantic_engine=engine,
    )
    pipe._llm_first_extract = MagicMock(return_value=deepcopy(rows))
    pipe._enrich_llm_first_results = MagicMock(side_effect=lambda values, **_kwargs: values)
    pipe._recover_bboxes_via_segmentation = MagicMock(
        side_effect=lambda values, *_a, **_kwargs: values
    )
    return pipe


def _run(pipe, caption=None, *, prefetched_pairs=None):
    return pipe._try_llm_first_region(
        paper_id="p1",
        figure_id="f1",
        caption=caption or _caption(),
        region_img=np.zeros((10, 10, 3), dtype=np.uint8),
        region=_region(),
        figure_index=1,
        section_links={},
        grobid_sections=[{"page_index": 1, "text": "Same-page context"}],
        best_page_index=1,
        prefetched_pairs=prefetched_pairs,
    )


def test_llm_first_disabled_returns_none_without_extracting():
    pipe = _pipeline([], use_llm_first=False)
    assert _run(pipe) is None
    pipe._llm_first_extract.assert_not_called()


def test_llm_first_without_runtime_returns_none():
    pipe = _pipeline([], runtime=False)
    assert _run(pipe) is None
    pipe._llm_first_extract.assert_not_called()


def test_llm_first_extractor_none_falls_back_to_classical():
    pipe = _pipeline(None)
    assert _run(pipe) is None
    pipe._enrich_llm_first_results.assert_not_called()


def test_complete_llm_rows_skip_hybrid_but_keep_context_plumbing():
    rows = [_row("1", "Emiluvia orea"), _row("2", "Stichocapsa antiqua")]
    pipe = _pipeline(rows)

    out = _run(pipe)

    assert len(out) == 2
    assert [r["species"] for r in out] == ["Emiluvia orea", "Stichocapsa antiqua"]
    assert out[0]["caption_pairs"][0]["labels"] == ["1"]
    assert out[0]["page_context_snippet"] == "Same-page context"
    pipe._enrich_llm_first_results.assert_called_once()
    pipe._recover_bboxes_via_segmentation.assert_called_once()


def test_hybrid_fills_missing_species_and_adds_truncated_panel():
    pipe = _pipeline([_row("1", None)])

    out = _run(pipe)

    assert [r["panel_id"] for r in out] == ["1", "2"]
    assert out[0]["species"] == "Emiluvia orea"
    assert out[0]["confidence"] == pytest.approx(0.7)
    assert out[0]["metadata"]["species_source"] == "regex_caption_hybrid"
    assert out[0]["metadata"]["confidence_source"] == "caption_parser_hybrid"
    assert out[1]["species"] == "Stichocapsa antiqua"
    assert out[1]["metadata"]["panel_id_source"] == "caption"
    assert out[1]["metadata"]["panel_count"] == 2
    assert out[1]["panel_index"] == 2


def test_hybrid_adds_caption_panels_missing_from_llm_output():
    caption = _caption("Fig. 1. 1. Emiluvia orea; 2. Stichocapsa antiqua; 3. Theocapsa demo.")
    pipe = _pipeline([_row("1", "Emiluvia orea"), _row("2", "Stichocapsa antiqua")])

    out = _run(pipe, caption)

    assert [r["panel_id"] for r in out] == ["1", "2", "3"]
    assert out[-1]["species"] == "Theocapsa demo"
    assert out[-1]["caption_snippet"].startswith("Fig. 1.")


def test_hybrid_rejects_invalid_caption_species(monkeypatch):
    monkeypatch.setattr(
        "rlpe.semantic_engine._regex_parse_caption",
        lambda _text: [CaptionPair(labels=["1"], species="Foreman species")],
    )
    pipe = _pipeline([_row("1", None)])

    out = _run(pipe, _caption("Fig. 1. 1. Foreman species"))

    assert out[0]["species"] is None
    assert out[0]["metadata"]["hybrid_species_rejected"] == "Foreman species"


def test_hybrid_uses_prefetched_pairs_when_regex_is_empty(monkeypatch):
    monkeypatch.setattr("rlpe.semantic_engine._regex_parse_caption", lambda _text: [])
    engine = SimpleNamespace(parse_caption=MagicMock())
    pipe = _pipeline([_row("1", None)], engine=engine)
    pairs = [CaptionPair(labels=["1"], species="Emiluvia orea", confidence=0.8)]

    out = _run(pipe, prefetched_pairs=pairs)

    assert out[0]["species"] == "Emiluvia orea"
    assert out[0]["metadata"]["species_source"] == "caption_parser_hybrid"
    engine.parse_caption.assert_not_called()


def test_hybrid_uses_llm_caption_parser_when_prefetch_absent(monkeypatch):
    monkeypatch.setattr("rlpe.semantic_engine._regex_parse_caption", lambda _text: [])
    engine = SimpleNamespace(
        parse_caption=MagicMock(
            return_value=[CaptionPair(labels=["1"], species="Emiluvia orea", confidence=0.8)]
        )
    )
    pipe = _pipeline([_row("1", None)], engine=engine)
    pipe._llm_call_with_fallback = MagicMock(side_effect=lambda fn, *a, **kw: fn(*a, **kw))

    out = _run(pipe)

    assert out[0]["species"] == "Emiluvia orea"
    engine.parse_caption.assert_called_once()


def test_hallucination_filter_drops_non_continuous_unknown_labels():
    pipe = _pipeline(
        [
            _row("1", "Emiluvia orea"),
            _row("2", "Stichocapsa antiqua"),
            _row("9", "Invented taxon"),
        ]
    )

    out = _run(pipe, _caption("Fig. 1. 1. Emiluvia orea"))

    assert [r["panel_id"] for r in out] == ["1"]
    recovered_rows = pipe._recover_bboxes_via_segmentation.call_args.args[0]
    assert [r["panel_id"] for r in recovered_rows] == ["1"]


def test_hallucination_filter_keeps_continuous_labels_when_caption_parse_is_incomplete():
    pipe = _pipeline(
        [
            _row("1", "Emiluvia orea"),
            _row("2", None),
            _row("3", None),
        ]
    )

    out = _run(pipe, _caption("Fig. 1. 1. Emiluvia orea"))

    assert [r["panel_id"] for r in out] == ["1", "2", "3"]
    assert out[1]["metadata"]["needs_review"] is True
    assert out[2]["metadata"]["needs_review"] is True


def test_post_hybrid_dedup_survives_invalid_panel_id():
    pipe = _pipeline([_row("1", None), _row("", None)])

    out = _run(pipe, _caption("Fig. 1. 1. Emiluvia orea"))

    assert [r["panel_id"] for r in out] == ["1"]


def test_llm_first_uses_stage3_panels_for_bbox_recovery(monkeypatch):
    engine = SimpleNamespace(
        segment_panels=MagicMock(
            return_value=[
                PanelBox(panel_id="P1", bbox=(10, 10, 30, 30), visible_label="1", confidence=0.95)
            ]
        )
    )
    pipe = _pipeline([_row("1", "Emiluvia orea")], engine=engine)
    pipe.config.llm_stage3_enabled = True
    pipe.segmenter = SimpleNamespace(_segment_with_opencv=lambda image: [])
    pipe._ocr_printed_panel_assignments = MagicMock(
        side_effect=AssertionError("OCR pre-pass must not run when Stage 3 panels exist")
    )
    monkeypatch.setattr("rlpe._pipeline.semantic_llm_hybrid._compat.Image.fromarray", lambda image: image)

    _run(pipe)

    engine.segment_panels.assert_called_once()
    pipe._ocr_printed_panel_assignments.assert_not_called()
    kwargs = pipe._recover_bboxes_via_segmentation.call_args.kwargs
    assert kwargs["llm_panels"] == engine.segment_panels.return_value
    assert pipe._recover_bboxes_via_segmentation.call_args.args[0][0]["metadata"]["llm_diagnostic"][
        "stage3_panels"
    ][0]["visible_label"] == "1"
