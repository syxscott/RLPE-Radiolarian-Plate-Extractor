"""Tests for persistent OCR worker processes."""

from __future__ import annotations

import io
import json
import subprocess
import sys

import numpy as np
import pytest

from rlpe.ocr import OCRBackend, OCRToken, OCR_WORKER_RESULT_MARKER


def test_ocr_worker_serve_reuses_one_backend(monkeypatch, tmp_path, capsys):
    import rlpe.ocr_worker as worker

    init_calls = []
    recognize_calls = []

    class _FakeBackend:
        def __init__(self, **kwargs):
            init_calls.append(kwargs)

        def recognize(self, image):
            recognize_calls.append(image.shape)
            return [OCRToken(text="1", confidence=0.9, bbox=(0, 0, 1, 1))]

    image_a = tmp_path / "a.npy"
    image_b = tmp_path / "b.npy"
    np.save(image_a, np.zeros((8, 8, 3), dtype=np.uint8))
    np.save(image_b, np.zeros((9, 9, 3), dtype=np.uint8))
    requests = [
        {"image_path": str(image_a), "method": "recognize"},
        {"image_path": str(image_b), "method": "recognize"},
    ]
    stdin = io.StringIO("\n".join(json.dumps(r) for r in requests) + "\n")
    stdout = io.StringIO()

    monkeypatch.setattr(worker, "OCRBackend", _FakeBackend)
    monkeypatch.setattr(sys, "stdin", stdin)
    monkeypatch.setattr(sys, "stdout", stdout)

    rc = worker.main(["--serve", "--backend", "easyocr", "--lang", "en", "--gpu", "0"])

    assert rc == 0
    assert len(init_calls) == 1
    assert recognize_calls == [(8, 8, 3), (9, 9, 3)]
    lines = [line for line in stdout.getvalue().splitlines() if line.startswith("{")]
    assert len(lines) == 2
    assert json.loads(lines[0])["tokens"][0]["text"] == "1"
    assert json.loads(lines[1])["tokens"][0]["text"] == "1"


def test_isolated_backend_prefers_persistent_pool(monkeypatch):
    backend = OCRBackend(
        backend="easyocr",
        use_gpu=False,
        isolated=True,
        worker_pool_size=0,
        ocr_call_timeout_sec=5,
    )

    class _Pool:
        def __init__(self):
            self.calls = []
            self.crash_count = 0

        def recognize(self, image, **kwargs):
            self.calls.append(kwargs)
            return [OCRToken(text="7", confidence=0.8, bbox=(1, 2, 3, 4))]

    pool = _Pool()
    backend._worker_pool = pool
    backend.worker_pool_size = 2

    def _unexpected_legacy(*args, **kwargs):
        pytest.fail("persistent pool configured but legacy one-shot worker was used")

    monkeypatch.setattr("rlpe.ocr.subprocess.run", _unexpected_legacy)
    tokens = backend.recognize(np.zeros((16, 16, 3), dtype=np.uint8))

    assert [token.text for token in tokens] == ["7"]
    assert len(pool.calls) == 1
    assert pool.calls[0]["method"] == "recognize"


def test_isolated_backend_falls_back_when_persistent_worker_crashes(monkeypatch):
    backend = OCRBackend(
        backend="easyocr",
        use_gpu=False,
        isolated=True,
        worker_pool_size=0,
        ocr_call_timeout_sec=5,
    )

    class _CrashingPool:
        def __init__(self):
            self.crash_count = 0

        def recognize(self, image, **kwargs):
            self.crash_count += 1
            return []

    pool = _CrashingPool()
    backend._worker_pool = pool
    backend.worker_pool_size = 2
    payload = [
        {
            "text": "4",
            "confidence": 0.9,
            "bbox": [1, 2, 3, 4],
            "metadata": None,
            "token_type": "label",
        }
    ]
    stdout = OCR_WORKER_RESULT_MARKER + json.dumps(payload)

    def _fake_run(cmd, **kwargs):
        return subprocess.CompletedProcess(cmd, 0, stdout=stdout.encode(), stderr=b"")

    monkeypatch.setattr("rlpe.ocr.subprocess.run", _fake_run)
    tokens = backend.recognize(np.zeros((16, 16, 3), dtype=np.uint8))

    assert [token.text for token in tokens] == ["4"]
    assert backend.crash_count == 1


def test_real_pool_reuses_worker_processes():
    from rlpe._ocr.worker_pool import OCRWorkerPool

    pool = OCRWorkerPool(
        backend="nonexistent",
        lang=["en"],
        use_gpu=False,
        ocr_max_side_px=256,
        timeout_sec=10,
        pool_size=2,
        env=OCRBackend._ocr_worker_env(),
    )
    try:
        before = {worker.pid for worker in pool._workers}
        assert len(before) == 2
        assert pool.recognize(np.zeros((8, 8, 3), dtype=np.uint8), method="recognize") == []
        assert pool.recognize(np.zeros((8, 8, 3), dtype=np.uint8), method="recognize") == []
        after = {worker.pid for worker in pool._workers}
        assert after == before
        assert pool.crash_count == 0
    finally:
        pool.close()
