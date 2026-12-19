"""Audit 2026-12-19 (Task 4.1): bounded image-decode cache.

``imread_unicode`` memoises decoded arrays in ``_DECODE_CACHE`` keyed by
``(str(path), st_mtime_ns, st_size, flags)`` so repeated reads of the same
unchanged file return the identical array, a rewritten file is a miss, and
the oldest entries are evicted past ``image_decode_cache_mb`` (0 disables).
"""

from __future__ import annotations

import sys
import threading
from pathlib import Path

import cv2
import numpy as np
import pytest

_SRC = Path(__file__).resolve().parent.parent / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from rlpe.config import PipelineConfig
from rlpe.preprocess import (
    _DECODE_CACHE,
    _DEFAULT_DECODE_CACHE_MB,
    imread_unicode,
    set_decode_cache_limit_mb,
)


@pytest.fixture(autouse=True)
def reset_decode_cache():
    """Keep tests independent: clear the cache and restore the default cap."""
    _DECODE_CACHE.clear()
    _DECODE_CACHE.limit_bytes = _DEFAULT_DECODE_CACHE_MB * 1024 * 1024
    yield
    _DECODE_CACHE.clear()
    _DECODE_CACHE.limit_bytes = _DEFAULT_DECODE_CACHE_MB * 1024 * 1024


def _write_png(path: Path, shape=(8, 8, 3), value: int = 0) -> None:
    cv2.imwrite(str(path), np.full(shape, value, dtype=np.uint8))


# ---------------------------------------------------------------------------
# Brief Step 1: the failing-then-passing reuse test
# ---------------------------------------------------------------------------


def test_imread_unicode_reuses_cached_array(tmp_path):
    p = tmp_path / "a.png"
    _write_png(p)
    first = imread_unicode(p)
    second = imread_unicode(p)
    assert first is second


def test_imread_unicode_reads_file_once(tmp_path, monkeypatch):
    """The second read must be served from the cache, not re-decoded."""
    p = tmp_path / "once.png"
    _write_png(p)
    calls = {"n": 0}
    real_fromfile = np.fromfile

    def _count(*args, **kwargs):
        calls["n"] += 1
        return real_fromfile(*args, **kwargs)

    monkeypatch.setattr(np, "fromfile", _count)
    first = imread_unicode(p)
    second = imread_unicode(p)
    assert first is second
    assert calls["n"] == 1


def test_imread_unicode_preserves_content_and_dtype(tmp_path):
    p = tmp_path / "b.png"
    _write_png(p, value=7)
    arr = imread_unicode(p)
    assert arr is not None
    assert arr.dtype == np.uint8
    assert arr.shape == (8, 8, 3)
    assert int(arr[0, 0, 0]) == 7
    again = imread_unicode(p)
    assert again is arr
    assert np.array_equal(again, arr)


def test_imread_unicode_invalidates_on_file_change(tmp_path):
    """A rewritten file (new mtime / size) must not return the stale array."""
    p = tmp_path / "c.png"
    _write_png(p, shape=(8, 8, 3))
    first = imread_unicode(p)
    _write_png(p, shape=(10, 10, 3))
    second = imread_unicode(p)
    assert second is not first
    assert second.shape == (10, 10, 3)


def test_imread_unicode_caches_undecodable_path(tmp_path, monkeypatch):
    """A ``None`` result is cached too, so a bad path is not re-read."""
    bad = tmp_path / "bad.bin"
    bad.write_bytes(b"definitely not an image")
    calls = {"n": 0}
    real_fromfile = np.fromfile

    def _count(*args, **kwargs):
        calls["n"] += 1
        return real_fromfile(*args, **kwargs)

    monkeypatch.setattr(np, "fromfile", _count)
    assert imread_unicode(bad) is None
    assert imread_unicode(bad) is None
    assert calls["n"] == 1


def test_imread_unicode_missing_path_returns_none(tmp_path):
    assert imread_unicode(tmp_path / "nope.png") is None


# ---------------------------------------------------------------------------
# Cache mechanics: clear / eviction / disable / key
# ---------------------------------------------------------------------------


def test_decode_cache_clear_forces_redecode(tmp_path):
    p = tmp_path / "d.png"
    _write_png(p)
    first = imread_unicode(p)
    _DECODE_CACHE.clear()
    second = imread_unicode(p)
    assert second is not first


def test_decode_cache_evicts_oldest_past_cap():
    _DECODE_CACHE.limit_bytes = 300  # tiny byte cap for the test
    a = np.zeros(200, dtype=np.uint8)
    b = np.zeros(200, dtype=np.uint8)
    c = np.zeros(200, dtype=np.uint8)
    _DECODE_CACHE.put(("a",), a)
    _DECODE_CACHE.put(("b",), b)
    _DECODE_CACHE.put(("c",), c)
    # 300-byte cap: only the most recent entry survives.
    assert _DECODE_CACHE.get(("a",)) is not a
    assert _DECODE_CACHE.get(("b",)) is not b
    assert _DECODE_CACHE.get(("c",)) is c


def test_decode_cache_zero_disables(tmp_path):
    set_decode_cache_limit_mb(0)
    p = tmp_path / "e.png"
    _write_png(p)
    assert imread_unicode(p) is not imread_unicode(p)


def test_decode_cache_key_includes_flags(tmp_path):
    p = tmp_path / "f.png"
    _write_png(p)
    color = imread_unicode(p, cv2.IMREAD_COLOR)
    gray = imread_unicode(p, cv2.IMREAD_GRAYSCALE)
    assert color is not gray
    assert gray.ndim == 2


def test_decode_cache_is_thread_safe(tmp_path):
    p = tmp_path / "g.png"
    _write_png(p, value=3)
    results: list = []
    errors: list = []

    def _worker():
        try:
            for _ in range(50):
                results.append(imread_unicode(p))
        except Exception as exc:  # pragma: no cover - diagnostic only
            errors.append(exc)

    threads = [threading.Thread(target=_worker) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    assert results
    assert all(r is not None and r.shape == (8, 8, 3) for r in results)


# ---------------------------------------------------------------------------
# PipelineConfig.image_decode_cache_mb
# ---------------------------------------------------------------------------


def _cfg(**kwargs):
    return PipelineConfig(pdf_dir=Path("."), work_dir=Path("."), **kwargs)


def test_pipeline_config_default_cache_mb():
    assert _cfg().image_decode_cache_mb == 256


def test_pipeline_config_zero_disables_cache():
    assert _cfg(image_decode_cache_mb=0).image_decode_cache_mb == 0


def test_pipeline_config_promotes_cache_mb_from_extra():
    assert _cfg(extra={"image_decode_cache_mb": "512"}).image_decode_cache_mb == 512


# ---------------------------------------------------------------------------
# Runtime wiring: RadiolarianPipeline pushes image_decode_cache_mb into the cache
# ---------------------------------------------------------------------------


def test_pipeline_wires_cache_limit_from_config(tmp_path):
    """The pipeline must push ``image_decode_cache_mb`` into the cache.

    Default config -> cache active -> two reads return the same object.
    ``image_decode_cache_mb=0`` -> cache disabled -> two reads differ.
    """
    from rlpe.pipeline import RadiolarianPipeline

    p = tmp_path / "wired.png"
    _write_png(p)

    RadiolarianPipeline(PipelineConfig(pdf_dir=tmp_path, work_dir=tmp_path / "w"))
    assert _DECODE_CACHE.limit_bytes == _DEFAULT_DECODE_CACHE_MB * 1024 * 1024
    assert imread_unicode(p) is imread_unicode(p)

    RadiolarianPipeline(
        PipelineConfig(pdf_dir=tmp_path, work_dir=tmp_path / "w", image_decode_cache_mb=0)
    )
    assert _DECODE_CACHE.limit_bytes == 0
    assert imread_unicode(p) is not imread_unicode(p)


# ---------------------------------------------------------------------------
# Task 4.2: plate-OCR cache entry also carries the plate ndarray
# ---------------------------------------------------------------------------


def test_plate_ocr_tokens_cache_entry_stores_image_and_reads_legacy_list():
    from types import SimpleNamespace

    from rlpe.pipeline import RadiolarianPipeline

    pipe = object.__new__(RadiolarianPipeline)
    pipe._plate_ocr_tokens_cache = {}
    img = np.arange(12, dtype=np.uint8).reshape(2, 2, 3)
    tokens = [SimpleNamespace(text="1")]
    pipe._plate_ocr_tokens_cache_put(("p", "f"), tokens, image_hash="h1", image=img)
    entry = pipe._plate_ocr_tokens_cache_get_entry(("p", "f"))
    assert entry["image"] is img
    assert entry["image_hash"] == "h1"
    assert pipe._plate_ocr_tokens_cache_get(("p", "f"), image_hash="h1") is tokens
    assert pipe._plate_ocr_tokens_cache_get(("p", "f"), image_hash="other") is None

    pipe._plate_ocr_tokens_cache[("p", "legacy")] = tokens
    legacy = pipe._plate_ocr_tokens_cache_get_entry(("p", "legacy"))
    assert legacy["tokens"] is tokens
    assert legacy["image"] is None
    assert pipe._plate_ocr_tokens_cache_get(("p", "legacy")) is tokens


def test_ocr_printed_panel_assignments_caches_plate_image():
    from types import SimpleNamespace

    from rlpe.pipeline import RadiolarianPipeline
    from rlpe.types import PanelCandidate

    pipe = object.__new__(RadiolarianPipeline)
    pipe._plate_ocr_tokens_cache = {}
    pipe._pass0_diag_by_fig = {}
    pipe.config = SimpleNamespace(extra={})
    pipe.ocr = SimpleNamespace(
        backend="easyocr",
        recognize_panel=lambda image, bbox: [
            SimpleNamespace(text="2", confidence=0.9, bbox=(40, 40, 10, 10))
        ],
    )
    region = np.zeros((100, 100, 3), dtype=np.uint8)
    segment = PanelCandidate(panel_id=None, bbox=(0, 0, 100, 100), score=0.9)
    pipe._ocr_printed_panel_assignments(region, [segment], {2}, cache_key=("p1", "f1"))
    entry = pipe._plate_ocr_tokens_cache_get_entry(("p1", "f1"))
    assert entry is not None
    assert entry["image"] is region


def test_verify_pairings_reuses_cached_plate_image(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from rlpe import preprocess
    from rlpe.pipeline import RadiolarianPipeline

    plate = tmp_path / "plate.png"
    _write_png(plate, shape=(300, 300, 3), value=9)
    pipe = object.__new__(RadiolarianPipeline)
    cached_img = np.full((300, 300, 3), 5, dtype=np.uint8)
    pipe._plate_ocr_tokens_cache = {
        ("p", "f"): {"tokens": None, "image_hash": None, "image": cached_img}
    }
    pipe._pass0_diag_by_fig = {}
    pipe.config = SimpleNamespace(extra={}, use_gpu=False)
    pipe._readback_ocr_fallback = False
    seen = []

    def _recognize(image, bbox):
        seen.append(image)
        return [
            SimpleNamespace(text="1", confidence=0.9, bbox=(92, 44, 16, 12)),
            SimpleNamespace(text="2", confidence=0.9, bbox=(92, 194, 16, 12)),
        ]

    pipe.ocr = SimpleNamespace(recognize_panel=_recognize)

    def _forbidden_imread(*args, **kwargs):
        raise AssertionError("read-back must reuse the cached plate image")

    monkeypatch.setattr(preprocess, "imread_unicode", _forbidden_imread)

    rows = [
        {
            "figure_id": "f",
            "panel_id": "1",
            "species": "Genus a",
            "panel_path": str(tmp_path / "missing1.png"),
            "bbox": [0, 0, 160, 100],
            "metadata": {"figure_image_path": str(plate)},
        },
        {
            "figure_id": "f",
            "panel_id": "2",
            "species": "Genus b",
            "panel_path": str(tmp_path / "missing2.png"),
            "bbox": [0, 150, 160, 250],
            "metadata": {"figure_image_path": str(plate)},
        },
    ]
    out = pipe._verify_panel_pairings(rows, "p")
    assert seen and seen[0] is cached_img
    entry = pipe._plate_ocr_tokens_cache_get_entry(("p", "f"))
    assert entry["tokens"]
    assert entry["image"] is cached_img
    assert out[0]["metadata"]["association_method"] == "printed_number_ocr_readback"


# ---------------------------------------------------------------------------
# Task 4.3: configurable od_ocr_zoom
# ---------------------------------------------------------------------------


def test_ocr_full_page_uses_configured_zoom():
    from rlpe.opendataloader_extractor import _ocr_full_page_zoom

    assert _ocr_full_page_zoom(0.5) == 0.5
    assert _ocr_full_page_zoom(2) == 2.0
    assert _ocr_full_page_zoom(0) == 2.0
    assert _ocr_full_page_zoom(-1) == 2.0
    assert _ocr_full_page_zoom("not-a-number") == 2.0
    assert _ocr_full_page_zoom(float("inf")) == 2.0
    assert _ocr_full_page_zoom(float("-inf")) == 2.0
    assert _ocr_full_page_zoom(float("nan")) == 2.0


def test_od_ocr_zoom_config_and_extractor_wiring():
    from rlpe.opendataloader_extractor import OpenDataLoaderExtractor

    assert _cfg().od_ocr_zoom == 2.0
    assert _cfg(extra={"od_ocr_zoom": "1.5"}).od_ocr_zoom == 1.5
    assert OpenDataLoaderExtractor(ocr_zoom=0.75).ocr_zoom == 0.75
    assert OpenDataLoaderExtractor(ocr_zoom=0).ocr_zoom == 2.0
