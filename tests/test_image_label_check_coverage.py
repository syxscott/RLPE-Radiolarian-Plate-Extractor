"""Additional branch coverage for image-label OCR evaluation."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
from PIL import Image

from rlpe.evaluation.image_label_check import (
    _normalize_label_token,
    _resolve_panel_path,
    run_image_label_check,
)


class _Reader:
    def __init__(self, *token_lists):
        self.token_lists = list(token_lists)
        self.calls = 0

    def readtext(self, _arr):
        tokens = self.token_lists[min(self.calls, len(self.token_lists) - 1)]
        self.calls += 1
        return [([[0, 0], [1, 0], [1, 1], [0, 1]], text, 0.9) for text in tokens]


def _panel(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (16, 16), "white").save(path)
    return path


def _pred(panel: Path, panel_id, paper_id="p1") -> dict:
    return {
        "paper_id": paper_id,
        "figure_id": panel.parent.name,
        "panel_id": panel_id,
        "panel_path": str(panel),
    }


@pytest.mark.parametrize(
    ("token", "expected"),
    [
        ("07a.", "7a"),
        ("12B", "12b"),
        (" 3, ", "3"),
        ("Fig. 3", None),
        ("1234", None),
        ("", None),
    ],
)
def test_normalize_label_token(token, expected):
    assert _normalize_label_token(token) == expected


def test_resolve_panel_path_rejects_short_or_non_panel_paths(tmp_path):
    assert _resolve_panel_path("panel_01.png", tmp_path) is None
    assert _resolve_panel_path("a/b/other.png", tmp_path) is None


def test_resolve_panel_path_searches_recursive_output_layout(tmp_path):
    panel = _panel(
        tmp_path / "work" / "run" / "output" / "panels" / "p1" / "nested" / "panel_01.png"
    )
    fake = tmp_path / "work" / "missing" / "output" / "panels" / "p1" / "nested" / "panel_01.png"
    assert _resolve_panel_path(str(fake), tmp_path) == panel


def test_resolve_panel_path_prefers_newest_candidate(tmp_path):
    older = _panel(tmp_path / "work" / "old" / "panels" / "p1" / "f1" / "panel_01.png")
    newer = _panel(tmp_path / "work" / "new" / "panels" / "p1" / "f1" / "panel_01.png")
    os.utime(older, (1000, 1000))
    os.utime(newer, (2000, 2000))
    fake = tmp_path / "work" / "missing" / "panels" / "p1" / "f1" / "panel_01.png"
    assert _resolve_panel_path(str(fake), tmp_path) == newer


def test_run_image_label_check_normalizes_alphanumeric_labels(tmp_path):
    panel = _panel(tmp_path / "panel_01.png")
    reader = _Reader(["07a"])

    out = run_image_label_check([_pred(panel, "7A")], tmp_path, reader=reader)

    stats = out["papers"]["p1"]
    assert stats["n_checked"] == 1
    assert stats["n_image_label_match"] == 1
    assert stats["mismatches"] == []


def test_run_image_label_check_ignores_scale_bar_magnitude(tmp_path):
    panel = _panel(tmp_path / "panel_01.png")
    reader = _Reader(["100", "µm", "7a"])

    out = run_image_label_check([_pred(panel, "7A")], tmp_path, reader=reader)

    assert out["papers"]["p1"]["n_image_label_match"] == 1


def test_run_image_label_check_skips_scale_bar_only_panel(tmp_path):
    panel = _panel(tmp_path / "panel_01.png")
    reader = _Reader(["100", "µm"])

    out = run_image_label_check([_pred(panel, "100")], tmp_path, reader=reader)

    assert out["papers"]["p1"]["n_ocr_has_label"] == 1
    assert out["papers"]["p1"]["n_image_label_match"] == 0
    assert out["papers"]["p1"]["mismatches"] == []


def test_run_image_label_check_caps_mismatches_and_handles_missing_paths(tmp_path):
    panel = _panel(tmp_path / "panel_01.png")
    reader = _Reader(["9"])
    preds = [_pred(panel, str(i)) for i in range(5)]
    preds.append({"paper_id": "p1", "panel_path": "", "panel_id": "1"})

    out = run_image_label_check(preds, tmp_path, max_mismatches_per_paper=2, reader=reader)

    assert out["papers"]["p1"]["n_checked"] == 5
    assert len(out["papers"]["p1"]["mismatches"]) == 2


def test_run_image_label_check_cache_hit_skips_reader(tmp_path):
    panel = _panel(tmp_path / "panel_01.png")
    cache = tmp_path / "cache.json"
    first = _Reader(["7"])
    run_image_label_check([_pred(panel, "7")], tmp_path, reader=first, cache_path=cache)
    assert first.calls == 1
    assert json.loads(cache.read_text(encoding="utf-8"))

    second = _Reader(["9"])
    out = run_image_label_check([_pred(panel, "7")], tmp_path, reader=second, cache_path=cache)

    assert second.calls == 0
    assert out["aggregate"]["n_cache_hits"] == 1
    assert out["aggregate"]["n_image_label_match"] == 1


def test_run_image_label_check_stale_cache_is_recomputed(tmp_path):
    panel = _panel(tmp_path / "panel_01.png")
    cache = tmp_path / "cache.json"
    run_image_label_check([_pred(panel, "7")], tmp_path, reader=_Reader(["7"]), cache_path=cache)
    data = json.loads(cache.read_text(encoding="utf-8"))
    entry = next(iter(data.values()))
    entry[1] = 1
    cache.write_text(json.dumps(data), encoding="utf-8")

    reader = _Reader(["9"])
    out = run_image_label_check([_pred(panel, "7")], tmp_path, reader=reader, cache_path=cache)

    assert reader.calls == 1
    assert out["aggregate"]["n_cache_hits"] == 0
    assert out["aggregate"]["n_image_label_match"] == 0


def test_run_image_label_check_corrupt_cache_and_unwritable_cache_path(tmp_path):
    panel = _panel(tmp_path / "panel_01.png")
    cache = tmp_path / "cache.json"
    cache.write_text("not json", encoding="utf-8")
    reader = _Reader(["7"])
    out = run_image_label_check([_pred(panel, "7")], tmp_path, reader=reader, cache_path=cache)
    assert out["aggregate"]["n_image_label_match"] == 1

    out = run_image_label_check([_pred(panel, "7")], tmp_path, reader=reader, cache_path=tmp_path)
    assert out["aggregate"]["n_checked"] == 1


def test_run_image_label_check_skips_invalid_image_and_reader_errors(tmp_path):
    invalid = tmp_path / "panel_01.png"
    invalid.write_bytes(b"not an image")
    valid = _panel(tmp_path / "panel_02.png")

    out = run_image_label_check(
        [_pred(invalid, "1"), _pred(valid, "2")],
        tmp_path,
        reader=_Reader(["2"]),
    )

    assert out["aggregate"]["n_checked"] == 2
    assert out["aggregate"]["n_ocr_has_label"] == 1
    assert out["aggregate"]["n_image_label_match"] == 1

    class BrokenReader:
        def readtext(self, _arr):
            raise RuntimeError("ocr down")

    out = run_image_label_check([_pred(valid, "2")], tmp_path, reader=BrokenReader())
    assert out["aggregate"]["n_checked"] == 1
    assert out["aggregate"]["n_ocr_has_label"] == 0
