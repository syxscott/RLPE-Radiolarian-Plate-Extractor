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
