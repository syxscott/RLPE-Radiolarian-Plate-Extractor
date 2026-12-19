"""Regression tests for pipeline fallback and canonical-output integrity."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("cv2")

from rlpe.config import PipelineConfig  # noqa: E402
from rlpe.pipeline import RadiolarianPipeline  # noqa: E402


def _bare_pipeline() -> RadiolarianPipeline:
    pipe = object.__new__(RadiolarianPipeline)
    pipe._fallback_gemma_runtime = None
    pipe.gemma_runtime = SimpleNamespace(backend=object(), backend_name="primary")
    pipe.semantic_engine = SimpleNamespace(backend=object())
    return pipe


def test_concurrent_fallback_switch_builds_local_runtime_once(monkeypatch):
    pipe = _bare_pipeline()
    build_calls = 0
    build_lock = threading.Lock()

    def fake_build():
        nonlocal build_calls
        with build_lock:
            build_calls += 1
        return SimpleNamespace(backend=object(), backend_name="local-fake")

    monkeypatch.setattr(pipe, "_build_local_gemma_fallback", fake_build)
    results = []
    errors = []

    def worker():
        try:
            results.append(pipe._switch_to_fallback_backend())
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(6)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=5)

    assert not errors
    assert results == [True] * 6
    assert build_calls == 1
    assert pipe.gemma_runtime is pipe._fallback_gemma_runtime
    assert pipe.semantic_engine.backend is pipe.gemma_runtime.backend


def test_fallback_switch_reapplies_sampling_config(monkeypatch):
    from rlpe.semantic_engine import SemanticEngine

    pipe = _bare_pipeline()
    runtime = SimpleNamespace(backend=object(), backend_name="local-fake")
    monkeypatch.setattr(pipe, "_build_local_gemma_fallback", lambda: runtime)
    engine = SemanticEngine(backend=object(), config={})
    applied = []
    engine._apply_config_sampling_params = lambda: applied.append(True)
    pipe.semantic_engine = engine

    assert pipe._switch_to_fallback_backend() is True
    assert applied == [True]
    assert pipe.semantic_engine.backend is runtime.backend


def test_primary_gemma_runtime_receives_cancel_event(monkeypatch):
    pipe = _bare_pipeline()
    event = threading.Event()
    pipe.config = SimpleNamespace(extra={"llm_backend": "anthropic"})
    pipe._cancel_event = event
    pipe.gemma_runtime = None
    pipe.gemma_fallback_handler = None
    runtime = SimpleNamespace(backend=object(), backend_name="anthropic", cancel_event=None)
    monkeypatch.setattr("rlpe.pipeline.build_gemma_backend_from_config", lambda _extra: runtime)

    pipe._try_init_gemma()

    assert pipe.gemma_runtime is runtime
    assert runtime.cancel_event is event


def test_local_fallback_runtime_receives_cancel_event(monkeypatch):
    pipe = _bare_pipeline()
    event = threading.Event()
    pipe.config = SimpleNamespace(extra={"ollama_model": "fake"})
    pipe._cancel_event = event
    runtime = SimpleNamespace(backend=object(), backend_name="ollama", cancel_event=None)
    monkeypatch.setattr("rlpe.pipeline.build_gemma_backend_from_config", lambda _extra: runtime)

    local = pipe._build_local_gemma_fallback()

    assert local is runtime
    assert local.cancel_event is event


def _fake_match():
    return {
        "paper_id": "p1",
        "figure_id": "f1",
        "panel_id": "1",
        "species": "Actinomma leptodermum",
        "panel_path": None,
        "bbox": None,
        "confidence": 0.9,
        "label_text": "1",
        "caption_snippet": "Fig. 1. 1. Actinomma leptodermum",
        "ocr_text": "1",
        "metadata": {},
        "paper_metadata": None,
    }


def test_failed_run_output_write_removes_stale_bundle(tmp_path, monkeypatch):
    pdf = tmp_path / "paper.pdf"
    pdf.write_bytes(b"%PDF-1.4\n")
    cfg = PipelineConfig(pdf_dir=tmp_path, work_dir=tmp_path / "work")
    pipe = RadiolarianPipeline(cfg)
    monkeypatch.setattr(pipe, "_process_one_pdf", lambda _pdf: [_fake_match()])

    manifest_dir = cfg.manifests_dir()
    manifest_dir.mkdir(parents=True, exist_ok=True)
    stale = manifest_dir / "run_output.json"
    stale.write_text(json.dumps({"stale": True}), encoding="utf-8")

    def fail_write(*_args, **_kwargs):
        raise OSError("synthetic write failure")

    # 2026-12-19 (P2): run_output.json is written by the streaming writer,
    # not through ``_safe_write_json`` any more.
    monkeypatch.setattr("rlpe.converters.write_run_output_streaming", fail_write)
    rows = pipe.run()

    assert len(rows) == 1
    assert rows[0]["panel_id"] == "1"
    assert (manifest_dir / "matches.jsonl").exists()
    assert not stale.exists()
