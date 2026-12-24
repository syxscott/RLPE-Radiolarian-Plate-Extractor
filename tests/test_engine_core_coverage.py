"""Branch coverage for SemanticEngine core retry and telemetry helpers."""

from __future__ import annotations

import threading
import time
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from PIL import Image

from rlpe.grobid import PipelineCancelledError
from rlpe.llm_backends import FallbackRecommendedError
from rlpe.semantic_engine import SemanticEngine


def _backend(**overrides) -> SimpleNamespace:
    values = {
        "temperature": 0.0,
        "thinking_budget_tokens": 0,
        "max_output_tokens": 0,
        "enable_thinking": False,
        "model": "fake-model",
        "infer_text": MagicMock(return_value={"raw_text": "ok"}),
        "infer_panel": MagicMock(return_value={"raw_text": "ok"}),
        "infer_panels": MagicMock(return_value=[{"raw_text": "ok"}]),
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def _engine(backend=None, **config) -> SemanticEngine:
    return SemanticEngine(backend=backend if backend is not None else _backend(), config=config)


def test_engine_defaults_and_sampling_parameter_coercion():
    backend = _backend()
    engine = SemanticEngine(
        backend=backend,
        config={
            "llm_temperature": "0.4",
            "llm_thinking_budget": "256",
            "llm_max_output_tokens": "512",
        },
    )
    assert backend.temperature == 0.4
    assert backend.thinking_budget_tokens == 256
    assert backend.max_output_tokens == 512
    assert engine.config["llm_stage_4"] is True

    engine.config.update(
        llm_temperature="bad", llm_thinking_budget="bad", llm_max_output_tokens="bad"
    )
    engine._apply_config_sampling_params()
    assert backend.temperature == 0.4


def test_backend_setter_replays_sampling_config():
    engine = _engine()
    replacement = _backend()
    engine.backend = replacement
    assert engine.backend is replacement
    assert replacement.temperature == 0.0


def test_wait_or_cancel_and_raise_if_cancelled(monkeypatch):
    engine = _engine()
    monkeypatch.setattr("rlpe._semantic_engine.engine_core.time.sleep", lambda _s: None)
    assert engine._wait_or_cancel(-1) is False
    engine._raise_if_cancelled("phase")

    event = threading.Event()
    engine._cancel_event = event
    assert engine._wait_or_cancel(0) is False
    event.set()
    assert engine._wait_or_cancel(0) is True
    with pytest.raises(PipelineCancelledError, match="cancelled during phase"):
        engine._raise_if_cancelled("phase")


def test_call_api_handles_missing_backend_and_methods():
    engine = _engine()
    engine.backend = None
    assert engine._call_api("text", max_retries=1)["error"] == "no backend"
    engine.backend = SimpleNamespace()
    assert engine._call_api("text", max_retries=1)["error"] == "backend has no text method"
    with pytest.raises(ValueError, match="unknown kind"):
        engine._call_api("other", max_retries=1)


def test_call_api_retries_then_succeeds():
    backend = _backend(infer_text=MagicMock(side_effect=[RuntimeError("once"), {"raw_text": "ok"}]))
    engine = _engine(backend)
    assert engine._call_api("text", "system", max_retries=2, retry_wait=0) == {"raw_text": "ok"}
    assert backend.infer_text.call_count == 2


def test_call_api_exhausts_retries_and_cancels_backoff(monkeypatch):
    backend = _backend(infer_text=MagicMock(side_effect=RuntimeError("down")))
    engine = _engine(backend)
    with pytest.raises(RuntimeError, match="down"):
        engine._call_api("text", max_retries=2, retry_wait=0)

    monkeypatch.setattr(engine, "_wait_or_cancel", lambda _s: True)
    with pytest.raises(PipelineCancelledError, match="cancelled during text retry"):
        engine._call_api("text", max_retries=2, retry_wait=0)


def test_make_telemetry_and_mark_llm_stage():
    backend = _backend(_thread_local=SimpleNamespace())
    engine = _engine(backend)
    telemetry = engine._make_telemetry(start=time.time() - 1, llm_error="timeout")
    assert telemetry["model"] == "fake-model"
    assert telemetry["llm_error"] == "timeout"
    assert telemetry["latency_ms"] >= 1000
    engine._mark_llm_stage("stage4")
    assert backend._thread_local.stage == "stage4"
    engine._mark_llm_stage()
    assert backend._thread_local.stage == "test_make_telemetry_and_mark_llm_stage"


@pytest.mark.parametrize("kind", ["auth", "rate_limit", "timeout", "parse", "other"])
def test_backend_error_result_classifies_errors(monkeypatch, kind):
    engine = _engine()
    monkeypatch.setattr(
        "rlpe._semantic_engine.engine_core._compat._classify_llm_error", lambda _e: kind
    )
    result = engine._backend_error_result(RuntimeError("bad"), start=time.time(), context="test")
    assert result["fallback_used"] is True
    assert result["_telemetry"]["llm_error"] == kind


def test_infer_text_success_and_no_backend():
    engine = _engine()
    result = engine._infer_text("system", "user")
    assert result["raw_text"] == "ok"
    assert "_telemetry" in result
    engine.backend = None
    assert engine._infer_text("system", "user")["error"] == "no backend"


def test_infer_text_retries_without_thinking_and_restores_flag():
    backend = _backend(
        enable_thinking=True,
        infer_text=MagicMock(side_effect=[{"raw_text": ""}, {"raw_text": "retried"}]),
    )
    engine = _engine(backend)
    result = engine._infer_text("system", "user")
    assert result["raw_text"] == "retried"
    assert backend.enable_thinking is True
    assert backend.infer_text.call_count == 2


def test_infer_text_retry_failure_keeps_first_result():
    backend = _backend(
        enable_thinking=True,
        infer_text=MagicMock(side_effect=[{"raw_text": ""}, RuntimeError("retry down")]),
    )
    engine = _engine(backend)
    assert engine._infer_text("system", "user")["raw_text"] == ""
    assert backend.enable_thinking is True


def test_infer_text_propagates_cancel_and_fallback_recommendation():
    backend = _backend(infer_text=MagicMock(side_effect=FallbackRecommendedError("ollama")))
    engine = _engine(backend)
    with pytest.raises(FallbackRecommendedError):
        engine._infer_text("system", "user")

    event = threading.Event()
    event.set()
    engine = SemanticEngine(backend=_backend(), cancel_event=event)
    with pytest.raises(PipelineCancelledError):
        engine._infer_text("system", "user")


def test_infer_vision_success_forwards_extra_image_and_dumps_diagnostic(tmp_path):
    backend = _backend()
    engine = _engine(backend, llm_diagnostic_dir=str(tmp_path))
    image = Image.new("RGB", (24, 24), "white")
    extra = Image.new("RGB", (24, 24), "black")
    result = engine._infer_vision("system", "user", image, extra_image=extra)
    assert result["raw_text"] == "ok"
    assert backend.infer_panel.call_args.kwargs["extra_image"] is extra
    assert (tmp_path / "img_0001.png").exists()
    assert (tmp_path / "call_0001.json").exists()


def test_infer_vision_retries_without_thinking():
    backend = _backend(
        enable_thinking=True,
        infer_panel=MagicMock(side_effect=[{"raw_text": ""}, {"raw_text": "retried"}]),
    )
    engine = _engine(backend)
    image = Image.new("RGB", (24, 24), "white")
    assert engine._infer_vision("system", "user", image)["raw_text"] == "retried"
    assert backend.enable_thinking is True


def test_infer_vision_does_not_retry_when_thinking_block_has_content():
    backend = _backend(
        enable_thinking=True, infer_panel=MagicMock(return_value={"thinking": "reasoning"})
    )
    engine = _engine(backend)
    image = Image.new("RGB", (24, 24), "white")
    assert engine._infer_vision("system", "user", image)["thinking"] == "reasoning"
    assert backend.infer_panel.call_count == 1


def test_infer_vision_multi_handles_empty_success_and_retry():
    backend = _backend(infer_panels=MagicMock(return_value=[]))
    engine = _engine(backend)
    image = Image.new("RGB", (24, 24), "white")
    assert engine._infer_vision_multi("system", "user", [image])["error"] == "empty batch response"

    backend.infer_panels.side_effect = [[{"raw_text": ""}], [{"raw_text": "retried"}]]
    backend.enable_thinking = True
    assert engine._infer_vision_multi("system", "user", [image])["raw_text"] == "retried"
    assert backend.enable_thinking is True
