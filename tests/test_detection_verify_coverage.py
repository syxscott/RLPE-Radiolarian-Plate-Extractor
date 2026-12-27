"""Branch coverage for panel-pairing OCR read-back verification."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from rlpe._ocr.tokens import OCRToken
from rlpe.pipeline import RadiolarianPipeline


def _pipeline(*, enabled=True, tokens=None, image=True) -> RadiolarianPipeline:
    pipe = object.__new__(RadiolarianPipeline)
    pipe.config = SimpleNamespace(extra={"verify_panel_readback": enabled}, use_gpu=False)
    pipe.services = SimpleNamespace(
        config=pipe.config,
        ocr_backend=SimpleNamespace(
            backend="stub",
            recognize_panel=MagicMock(return_value=[]),
            recognize_panel_label=MagicMock(return_value=[]),
        ),
    )
    pipe._readback_ocr_fallback = False
    pipe._plate_ocr_tokens_cache = {
        ("p1", "f1"): {
            "tokens": tokens or [],
            "image_hash": "hash",
            "image": np.zeros((200, 200, 3), dtype=np.uint8) if image else None,
        }
    }
    return pipe


def _token(text: str, x: int, y: int) -> OCRToken:
    return OCRToken(text=text, confidence=0.9, bbox=(x, y, 10, 10))


def _row(panel_id: str, bbox, path: str | None = None) -> dict:
    return {
        "paper_id": "p1",
        "figure_id": "f1",
        "panel_id": panel_id,
        "species": "Emiluvia orea",
        "panel_path": path or f"/missing/{panel_id}.png",
        "bbox": bbox,
        "metadata": {},
    }


def test_verify_panel_pairings_disabled_or_empty_is_noop():
    pipe = _pipeline(enabled=False)
    rows = [_row("1", [0, 0, 100, 100])]
    assert pipe._verify_panel_pairings(rows, "p1") is rows
    pipe.ocr.recognize_panel.assert_not_called()
    assert _pipeline()._verify_panel_pairings([], "p1") == []


def test_verify_panel_pairings_skips_figures_without_digits():
    pipe = _pipeline(tokens=[_token("legend", 10, 10)])
    rows = [_row("1", [0, 0, 100, 100]), _row("2", [100, 0, 200, 100])]
    assert pipe._verify_panel_pairings(rows, "p1") is rows
    assert all("needs_review" not in row["metadata"] for row in rows)


def test_verify_panel_pairings_confirms_matching_digit():
    pipe = _pipeline(tokens=[_token("1", 10, 10)])
    rows = [_row("1", [0, 0, 100, 100]), _row("2", [100, 0, 200, 100])]
    pipe._verify_panel_pairings(rows, "p1")
    assert rows[0]["metadata"]["association_method"] == "printed_number_ocr_readback"


def test_verify_panel_pairings_swaps_transposed_crops():
    pipe = _pipeline(tokens=[_token("2", 10, 10), _token("1", 110, 10)])
    rows = [
        _row("1", [0, 0, 100, 100], "/missing/one.png"),
        _row("2", [100, 0, 200, 100], "/missing/two.png"),
    ]
    pipe._verify_panel_pairings(rows, "p1")

    assert rows[0]["panel_path"] == "/missing/two.png"
    assert rows[1]["panel_path"] == "/missing/one.png"
    assert rows[0]["bbox"] == [100, 0, 200, 100]
    assert rows[1]["bbox"] == [0, 0, 100, 100]
    assert all(row["metadata"]["association_method"] == "readback_swap" for row in rows)


def test_verify_panel_pairings_flags_label_mismatch():
    pipe = _pipeline(tokens=[_token("3", 10, 10)])
    rows = [_row("1", [0, 0, 100, 100]), _row("2", [100, 0, 200, 100])]
    pipe._verify_panel_pairings(rows, "p1")
    assert rows[0]["metadata"]["needs_review"] is True
    assert "panel_label_mismatch" in rows[0]["metadata"]["review_reasons"]


def test_verify_panel_pairings_flags_chart_fragment():
    pipe = _pipeline(tokens=[_token("alpha", 10, 10), _token("beta", 30, 10), _token("1", 190, 10)])
    rows = [_row("1", [0, 0, 100, 100]), _row("2", [100, 0, 200, 100])]
    pipe._verify_panel_pairings(rows, "p1")
    assert rows[0]["species"] is None
    assert "non_micrograph_crop_readback" in rows[0]["metadata"]["review_reasons"]


def test_verify_panel_pairings_flags_unclaimed_printed_digits():
    pipe = _pipeline(tokens=[_token("1", 10, 10), _token("2", 110, 10), _token("3", 10, 110)])
    rows = [_row("1", [0, 0, 100, 100]), _row("2", [100, 0, 200, 100])]
    pipe._verify_panel_pairings(rows, "p1")
    assert any(
        reason.startswith("panels_missing(") for reason in rows[0]["metadata"]["review_reasons"]
    )


def test_verify_panel_pairings_ignores_non_numeric_panel_ids():
    pipe = _pipeline(tokens=[_token("1", 10, 10)])
    rows = [_row("A", [0, 0, 100, 100]), _row("B", [100, 0, 200, 100])]
    pipe._verify_panel_pairings(rows, "p1")
    assert all("association_method" not in row["metadata"] for row in rows)
    assert all(
        all(reason.startswith("panels_missing(") for reason in row["metadata"]["review_reasons"])
        for row in rows
    )


def test_verify_panel_pairings_uses_fallback_ocr_when_primary_has_no_digits(monkeypatch):
    pipe = _pipeline(tokens=[], image=True)
    fallback = SimpleNamespace(recognize_panel=MagicMock(return_value=[_token("1", 10, 10)]))
    pipe._readback_ocr_fallback = fallback
    rows = [_row("1", [0, 0, 100, 100]), _row("2", [100, 0, 200, 100])]
    pipe._plate_ocr_tokens_cache[("p1", "f1")]["tokens"] = None

    pipe._verify_panel_pairings(rows, "p1")

    fallback.recognize_panel.assert_called_once()
    assert rows[0]["metadata"]["association_method"] == "printed_number_ocr_readback"


def test_verify_panel_pairings_handles_fallback_initialization_failure(monkeypatch):
    pipe = _pipeline(tokens=[_token("1", 10, 10)])
    pipe._readback_ocr_fallback = None
    pipe.ocr.backend = "stub"
    monkeypatch.setattr("rlpe.pipeline.OCRBackend", MagicMock(side_effect=RuntimeError("no ocr")))
    rows = [_row("1", [0, 0, 100, 100]), _row("2", [100, 0, 200, 100])]
    pipe._verify_panel_pairings(rows, "p1")
    assert pipe._readback_ocr_fallback is False


def test_verify_panel_pairings_anchors_box_to_own_printed_number(tmp_path):
    # Row 1's box sits on the neighbour's number ("9"); its own "1" is 15px to the right.
    plate = np.zeros((200, 200, 3), dtype=np.uint8)
    img_path = tmp_path / "plate.png"
    from PIL import Image

    Image.fromarray(plate).save(img_path)
    crop_path = tmp_path / "one.png"
    pipe = _pipeline(
        tokens=[_token("9", 10, 10), _token("1", 110, 10)],
        image=True,
    )
    pipe._plate_ocr_tokens_cache[("p1", "f1")]["image"] = plate
    rows = [
        _row("1", [0, 0, 100, 100], str(crop_path)),
        _row("2", [100, 0, 200, 100], str(tmp_path / "two.png")),
    ]

    pipe._verify_panel_pairings(rows, "p1")

    x1, y1, x2, y2 = rows[0]["bbox"]
    assert x1 <= 115 <= x2 and y1 <= 15 <= y2
    assert rows[0]["metadata"]["association_method"] == "printed_number_ocr_anchor"
    assert "panel_label_mismatch" not in rows[0]["metadata"].get("review_reasons", [])
    assert crop_path.is_file()
