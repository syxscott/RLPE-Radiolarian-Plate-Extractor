"""Live-test fix Task 10: OCR subprocess isolation.

Background: EasyOCR CRAFT randomly crashed with a native access
violation (exit 3221225477) taking the whole pipeline worker down. The
fix runs each OCR call in a disposable ``rlpe.ocr_worker`` child so a
crash/timeout only drops that one image.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import pytest

from rlpe.ocr import OCR_WORKER_RESULT_MARKER, OCRBackend, OCRToken


def _completed(cmd, rc=0, stdout=b"", stderr=b""):
    return subprocess.CompletedProcess(cmd, rc, stdout, stderr)


def test_ocr_worker_crash_returns_empty_and_counts(monkeypatch, tmp_path):
    be = OCRBackend(backend="easyocr", lang="en", isolated=True)
    calls = []

    def fake_run(cmd, **kw):
        calls.append(cmd)
        return _completed(cmd, 13, b"", b"boom")

    monkeypatch.setattr("rlpe.ocr.subprocess.run", fake_run)
    img = np.zeros((32, 32, 3), dtype=np.uint8)
    assert be.recognize(img) == []
    assert be.crash_count == 1
    assert len(calls) == 1


def test_isolated_recognize_passes_array_and_parses_tokens(monkeypatch):
    be = OCRBackend(backend="easyocr", lang="en", isolated=True)
    seen = {}

    payload = [
        {
            "text": "1",
            "confidence": 0.91,
            "bbox": [10, 20, 30, 40],
            "metadata": None,
            "token_type": "other",
        },
        {
            "text": "Fig. 4",
            "confidence": 0.7,
            "bbox": [5, 6, 7, 8],
            "metadata": {"label_corner": "tl"},
            "token_type": "label",
        },
    ]
    stdout = (
        b"Using CPU. Note: This module is much faster with a GPU.\n"
        + OCR_WORKER_RESULT_MARKER.encode("utf-8")
        + json.dumps(payload).encode("utf-8")
        + b"\n"
    )

    def fake_run(cmd, **kw):
        seen["cmd"] = cmd
        seen["kw"] = kw
        seen["npy_path"] = Path(cmd[3])
        seen["npy_exists"] = Path(cmd[3]).exists()
        seen["npy_shape"] = np.load(cmd[3]).shape
        return _completed(cmd, 0, stdout)

    monkeypatch.setattr("rlpe.ocr.subprocess.run", fake_run)
    img = np.zeros((16, 24, 3), dtype=np.uint8)
    toks = be.recognize(img)
    assert be.crash_count == 0
    assert seen["npy_exists"] is True
    assert seen["npy_shape"] == (16, 24, 3)
    # temp .npy is cleaned up after the call
    assert not seen["npy_path"].exists()
    assert seen["kw"]["timeout"] == be.ocr_call_timeout_sec
    # argv carries method + engine settings for the child
    assert seen["cmd"][1:3] == ["-m", "rlpe.ocr_worker"]
    assert "--method" in seen["cmd"]
    assert seen["cmd"][seen["cmd"].index("--method") + 1] == "recognize"
    assert [t.text for t in toks] == ["1", "Fig. 4"]
    assert toks[0].bbox == (10, 20, 30, 40)
    assert toks[0].confidence == pytest.approx(0.91)
    assert toks[0].metadata is None
    assert toks[1].metadata == {"label_corner": "tl"}
    assert toks[1].token_type == "label"


def test_isolated_timeout_counts_crash_and_returns_empty(monkeypatch):
    be = OCRBackend(backend="easyocr", lang="en", isolated=True, ocr_call_timeout_sec=3)

    def fake_run(cmd, **kw):
        raise subprocess.TimeoutExpired(cmd, kw.get("timeout", 3))

    monkeypatch.setattr("rlpe.ocr.subprocess.run", fake_run)
    img = np.zeros((8, 8, 3), dtype=np.uint8)
    assert be.recognize(img) == []
    assert be.crash_count == 1


def test_isolated_panel_methods_skip_in_process_init(monkeypatch):
    be = OCRBackend(backend="easyocr", lang="en", isolated=True)
    calls = []

    def fake_init(self):
        raise AssertionError("_lazy_init must not run in isolated mode")

    def fake_run(cmd, **kw):
        calls.append(cmd)
        payload = [{"text": "3a", "confidence": 0.8, "bbox": [1, 2, 3, 4], "token_type": "other"}]
        stdout = OCR_WORKER_RESULT_MARKER + json.dumps(payload)
        return _completed(cmd, 0, stdout.encode("utf-8"))

    monkeypatch.setattr(OCRBackend, "_lazy_init", fake_init)
    monkeypatch.setattr("rlpe.ocr.subprocess.run", fake_run)
    img = np.zeros((64, 64, 3), dtype=np.uint8)

    toks = be.recognize_panel(img, (10, 20, 30, 40))
    assert [t.text for t in toks] == ["3a"]
    assert calls[0][calls[0].index("--method") + 1] == "recognize_panel"
    assert calls[0][calls[0].index("--bbox") + 1] == "10,20,30,40"

    toks2 = be.recognize_panel_label(img, (1, 2, 3, 4), label_corner="adaptive")
    assert [t.text for t in toks2] == ["3a"]
    assert calls[1][calls[1].index("--method") + 1] == "recognize_panel_label"
    assert calls[1][calls[1].index("--corner") + 1] == "adaptive"
    assert be._engine is None
    assert be.crash_count == 0


def test_worker_main_emits_marker_json(monkeypatch, tmp_path, capsys):
    import rlpe.ocr_worker as worker

    seen = {}

    class FakeBackend:
        def __init__(self, **kw):
            seen.update(kw)

        def recognize(self, image):
            seen["image_shape"] = image.shape
            return [
                OCRToken(
                    text="Fig. 4",
                    confidence=0.88,
                    bbox=(1, 2, 3, 4),
                    metadata={"label_corner": "tl"},
                    token_type="label",
                )
            ]

    monkeypatch.setattr(worker, "OCRBackend", FakeBackend)
    npy = tmp_path / "img.npy"
    np.save(npy, np.zeros((10, 12, 3), dtype=np.uint8))
    rc = worker.main([str(npy), "--backend", "easyocr", "--lang", "en", "--max-side", "1500"])
    assert rc == 0
    captured = capsys.readouterr().out
    lines = [ln for ln in captured.splitlines() if ln.startswith(OCR_WORKER_RESULT_MARKER)]
    assert len(lines) == 1
    payload = json.loads(lines[0][len(OCR_WORKER_RESULT_MARKER) :])
    assert payload == [
        {
            "text": "Fig. 4",
            "confidence": 0.88,
            "bbox": [1, 2, 3, 4],
            "metadata": {"label_corner": "tl"},
            "token_type": "label",
        }
    ]
    # the worker never re-enters isolation (would fork-bomb the machine)
    assert seen["isolated"] is False
    assert seen["ocr_max_side_px"] == 1500
    assert seen["image_shape"] == (10, 12, 3)
