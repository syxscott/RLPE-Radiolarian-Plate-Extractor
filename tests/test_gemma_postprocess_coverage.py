"""Coverage for Gemma fallback prompt resolution and row writers."""

from __future__ import annotations

import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from PIL import Image

from rlpe import gemma_postprocess as gp
from rlpe.grobid import PipelineCancelledError
from rlpe.types import MatchResult


def _png(path: Path) -> Path:
    Image.new("RGB", (24, 24), "white").save(path)
    return path


def _runtime(response=None, *, cancel=False) -> gp.GemmaRuntime:
    backend = SimpleNamespace(infer_panel=MagicMock(return_value=response or {}))
    return gp.GemmaRuntime(
        backend=backend,
        backend_name="fake",
        cancel_event=threading.Event() if cancel else None,
    )


def _match(path: Path | None) -> MatchResult:
    return MatchResult(
        paper_id="p1",
        figure_id="f1",
        panel_id="1",
        species="Old species",
        panel_path=str(path) if path else None,
        bbox=[0, 0, 10, 10],
        confidence=0.5,
        label_text="1",
        caption_snippet="Emiluvia orea",
        metadata={},
    )


@pytest.mark.parametrize(
    ("value", "default", "expected"),
    [
        (True, False, True),
        ("false", True, False),
        ("YES", False, True),
        ("0", True, False),
        (None, True, True),
        ("maybe", False, False),
    ],
)
def test_safe_bool_coerces_strings(value, default, expected):
    assert gp._safe_bool(value, default=default) is expected


def test_prompt_registry_cache_handles_tuple_dict_and_invalid_shapes(monkeypatch):
    original = (gp._PROMPTS_CACHE, gp._PROMPTS_VERSION)
    try:
        gp._PROMPTS_CACHE = None
        gp._PROMPTS_VERSION = None
        monkeypatch.setattr(gp, "get_prompt_registry", lambda: ({"match_panel": "p"}, "v1"))
        assert gp._get_llm_prompts() == {"match_panel": "p"}
        assert gp._get_llm_prompt_version() == "v1"

        gp._PROMPTS_CACHE = None
        gp._PROMPTS_VERSION = None
        monkeypatch.setattr(gp, "get_prompt_registry", lambda: {"match_panel": "p"})
        assert gp._get_llm_prompts() == {"match_panel": "p"}
        assert gp._get_llm_prompt_version() == "v0.0.0-unknown"

        gp._PROMPTS_CACHE = None
        gp._PROMPTS_VERSION = None
        monkeypatch.setattr(gp, "get_prompt_registry", lambda: object())
        assert gp._get_llm_prompts() == {}
    finally:
        gp._PROMPTS_CACHE, gp._PROMPTS_VERSION = original


def test_prompt_registry_cache_handles_loader_exception(monkeypatch):
    original = (gp._PROMPTS_CACHE, gp._PROMPTS_VERSION)
    try:
        gp._PROMPTS_CACHE = None
        gp._PROMPTS_VERSION = None
        monkeypatch.setattr(gp, "get_prompt_registry", MagicMock(side_effect=RuntimeError("down")))
        assert gp._get_llm_prompts() == {}
        assert gp._get_llm_prompt_version() == "v0.0.0-stub"
    finally:
        gp._PROMPTS_CACHE, gp._PROMPTS_VERSION = original


def test_system_prompt_aliases_and_missing_prompt(monkeypatch):
    monkeypatch.setattr(
        gp, "_get_llm_prompts", lambda: {"match_panel": "zh", "match_panel_visual_only": "en"}
    )
    assert gp._get_system_prompt("match") == "zh"
    assert gp._get_system_prompt("en") == "en"
    assert gp._get_system_prompt("missing") is None
    monkeypatch.setattr(gp, "_get_llm_prompts", lambda: {})
    assert gp._get_system_prompt("match_panel") is None


def test_resolve_match_panel_prompt_raises_when_registry_missing(monkeypatch):
    monkeypatch.setattr(gp, "_get_system_prompt", lambda _stage: None)
    with pytest.raises(RuntimeError, match="prompt not available"):
        gp._resolve_match_panel_prompt("zh", context="test")


def test_pick_field_skips_bool_and_compound_values():
    payload = {"verbatim_name": True, "raw_name": {"bad": 1}, "name": "Emiluvia orea"}
    assert gp._pick_field(payload, gp._NAME_FIELD_FALLBACK) == "Emiluvia orea"
    assert gp._pick_field(None, gp._NAME_FIELD_FALLBACK) is None


def test_raise_if_cancelled_before_and_after_backend_call():
    event = threading.Event()
    runtime = gp.GemmaRuntime(backend=SimpleNamespace(), backend_name="fake", cancel_event=event)
    gp._raise_if_cancelled(runtime, "phase")
    event.set()
    with pytest.raises(PipelineCancelledError, match="cancelled during phase"):
        gp._raise_if_cancelled(runtime, "phase")


def test_gemma_match_panel_uses_explicit_prompt_and_checks_cancel_after():
    runtime = _runtime({"species": "Emiluvia orea"})
    image = Image.new("RGB", (24, 24), "white")
    assert (
        gp.gemma_match_panel(runtime, image, "caption", ["1"], system_prompt="custom")["species"]
        == "Emiluvia orea"
    )
    assert runtime.backend.infer_panel.call_args.kwargs["system_prompt"] == "custom"

    event = threading.Event()
    runtime.cancel_event = event

    def infer(**_kwargs):
        event.set()
        return {}

    runtime.backend.infer_panel = infer
    with pytest.raises(PipelineCancelledError):
        gp.gemma_match_panel(runtime, image, "caption", ["1"], system_prompt="custom")


def test_gemma_match_panel_requires_registry_prompt(monkeypatch):
    monkeypatch.setattr(gp, "_get_system_prompt", lambda _stage: None)
    with pytest.raises(RuntimeError, match="cannot run Gemma fallback"):
        gp.gemma_match_panel(
            _runtime(),
            Image.new("RGB", (24, 24), "white"),
            "caption",
            ["1"],
        )


def test_apply_gemma_to_matches_handles_missing_and_broken_panels(tmp_path):
    runtime = _runtime()
    missing = _match(tmp_path / "missing.png")
    no_path = _match(None)
    broken = _match(tmp_path / "broken.png")
    broken.panel_path = str(tmp_path / "broken.png")
    (tmp_path / "broken.png").write_bytes(b"not an image")

    out = gp.apply_gemma_to_matches(runtime, [missing, no_path, broken], "caption", ["1"])

    assert out == [missing, no_path, broken]
    assert missing.metadata["gemma_error"] == "panel_not_found"
    assert "gemma_error" in broken.metadata


def test_apply_gemma_to_matches_accepts_high_confidence_and_telemetry(tmp_path):
    runtime = _runtime(
        {
            "label": "7",
            "verbatim_name": "Emiluvia orea",
            "conf_score": 0.9,
            "is_radiolarian": True,
            "reasoning": "clear",
            "request_id": "req-1",
            "model_version": "v1",
            "usage": {"tokens": 10},
        }
    )
    match = _match(_png(tmp_path / "panel.png"))

    gp.apply_gemma_to_matches(runtime, [match], "Emiluvia orea", ["1"])

    assert match.panel_id == "7"
    assert match.species == "Emiluvia orea"
    assert match.metadata["gemma_used"] is True
    assert match.metadata["llm_request_id"] == "req-1"
    assert match.metadata["llm_usage"] == {"tokens": 10}


@pytest.mark.parametrize(
    ("payload", "expected_key"),
    [
        ({"confidence": 0.2, "is_radiolarian": True}, "gemma_fallback"),
        ({"confidence": 0.9, "fallback_used": True, "is_radiolarian": True}, "gemma_fallback"),
        ({"confidence": 0.9, "is_radiolarian": "false"}, "llm_rejected_non_radiolarian"),
        ({"confidence": 0.9}, "gemma_verdict_missing"),
    ],
)
def test_apply_gemma_to_matches_degraded_verdicts(tmp_path, payload, expected_key):
    runtime = _runtime(payload)
    match = _match(_png(tmp_path / "panel.png"))
    gp.apply_gemma_to_matches(runtime, [match], "caption", ["1"])
    assert expected_key in match.metadata
    if expected_key == "llm_rejected_non_radiolarian":
        assert match.species is None


def test_batch_gemma_postprocess_rows_does_not_mutate_input(tmp_path):
    runtime = _runtime(
        {"label": "2", "species": "Emiluvia orea", "confidence": 0.9, "is_radiolarian": True}
    )
    row = {"panel_path": str(_png(tmp_path / "panel.png")), "species": "Old", "metadata": {}}
    original = dict(row)

    out = gp.batch_gemma_postprocess_rows(runtime, [row])

    assert row == original
    assert out[0]["panel_id"] == "2"
    assert out[0]["species"] == "Emiluvia orea"
    assert out[0]["gemma_used"] is True


def test_batch_gemma_postprocess_rows_handles_missing_and_low_confidence(tmp_path):
    runtime = _runtime({"confidence": 0.1, "is_radiolarian": True})
    rows = [
        {"panel_path": str(tmp_path / "missing.png")},
        {"panel_path": str(_png(tmp_path / "panel.png")), "metadata": {}},
    ]
    out = gp.batch_gemma_postprocess_rows(runtime, rows)
    assert out[0]["gemma_used"] is False
    assert out[1]["gemma_fallback"] is True


def test_batch_gemma_postprocess_rows_handles_missing_verdict_and_refusal(tmp_path):
    path = str(_png(tmp_path / "panel.png"))
    runtime = _runtime({"confidence": 0.9})
    out = gp.batch_gemma_postprocess_rows(runtime, [{"panel_path": path, "metadata": {}}])
    assert out[0]["gemma_verdict_missing"] is True

    runtime = _runtime({"confidence": 0.9, "is_radiolarian": "false"})
    out = gp.batch_gemma_postprocess_rows(
        runtime, [{"panel_path": path, "species": "Old", "metadata": {}}]
    )
    assert out[0]["species"] is None
    assert out[0]["llm_rejected_non_radiolarian"] is True
