"""Core audit regressions for real LLM and Gemma inference paths."""

from __future__ import annotations

import threading
from pathlib import Path

import pytest
from PIL import Image

from rlpe.gemma_postprocess import (
    GemmaRuntime,
    apply_gemma_to_matches,
    batch_gemma_postprocess_rows,
    gemma_match_panel,
)
from rlpe.grobid import PipelineCancelledError
from rlpe.semantic_engine import SemanticEngine


class _TextBackend:
    enable_thinking = False
    temperature = 0.1
    thinking_budget_tokens = 1024
    max_output_tokens = 2048

    def __init__(self, result):
        self.result = result
        self.calls = 0

    def infer_text(self, system_prompt: str, user_prompt: str):
        self.calls += 1
        return dict(self.result)


class _VisionBackend:
    enable_thinking = False
    temperature = 0.1
    thinking_budget_tokens = 1024
    max_output_tokens = 2048

    def __init__(self, result):
        self.result = result
        self.calls = 0

    def infer_panel(self, **kwargs):
        self.calls += 1
        return dict(self.result)


@pytest.mark.parametrize(
    "result",
    [
        {"fallback_used": True, "error": "provider failed"},
        {"fallback_used": False, "raw_text": "not json"},
    ],
)
def test_stage1_llm_failure_still_uses_regex_fallback(result) -> None:
    engine = SemanticEngine(_TextBackend(result), {"llm_retry_without_thinking": False})

    # 2026-12 review: "Other species" is now intentionally rejected by
    # taxon.PROSE_NON_TAXON_TOKENS ("other"); use a plausible binomial so the
    # test keeps exercising the Stage-1 regex fallback, not the prose gate.
    pairs = engine.parse_caption("figs 1-3. Genus species. figs 4-5. Genus secunda.")

    assert [(p.labels, p.species) for p in pairs] == [
        (["1", "2", "3"], "Genus species"),
        (["4", "5"], "Genus secunda"),
    ]


def test_preset_cancel_prevents_real_text_inference() -> None:
    cancel = threading.Event()
    cancel.set()
    backend = _TextBackend({"raw_text": "{}"})
    engine = SemanticEngine(backend, {}, cancel_event=cancel)

    with pytest.raises(PipelineCancelledError):
        engine._infer_text("system", "user")

    assert backend.calls == 0


def test_cancel_during_real_text_inference_discards_result() -> None:
    cancel = threading.Event()

    class CancellingBackend(_TextBackend):
        def infer_text(self, system_prompt: str, user_prompt: str):
            self.calls += 1
            cancel.set()
            return {"raw_text": "{}"}

    backend = CancellingBackend({})
    engine = SemanticEngine(backend, {}, cancel_event=cancel)

    with pytest.raises(PipelineCancelledError):
        engine._infer_text("system", "user")

    assert backend.calls == 1


def test_cancel_during_real_vision_inference_discards_result() -> None:
    cancel = threading.Event()

    class CancellingBackend(_VisionBackend):
        def infer_panel(self, **kwargs):
            self.calls += 1
            cancel.set()
            return {"raw_text": "{}"}

    backend = CancellingBackend({})
    engine = SemanticEngine(backend, {}, cancel_event=cancel)

    with pytest.raises(PipelineCancelledError):
        engine._infer_vision("system", "user", Image.new("RGB", (2, 2)))

    assert backend.calls == 1


def test_cancel_after_empty_text_response_prevents_thinking_retry() -> None:
    cancel = threading.Event()

    class CancellingBackend(_TextBackend):
        enable_thinking = True

        def infer_text(self, system_prompt: str, user_prompt: str):
            self.calls += 1
            cancel.set()
            return {"raw_text": ""}

    backend = CancellingBackend({})
    engine = SemanticEngine(backend, {}, cancel_event=cancel)

    with pytest.raises(PipelineCancelledError):
        engine._infer_text("system", "user")

    assert backend.calls == 1


def test_batch_caption_parse_does_not_swallow_cancellation() -> None:
    cancel = threading.Event()

    class CancellingBackend(_TextBackend):
        def infer_text(self, system_prompt: str, user_prompt: str):
            cancel.set()
            return {"raw_text": '{"f1": []}'}

    engine = SemanticEngine(CancellingBackend({}), {}, cancel_event=cancel)

    with pytest.raises(PipelineCancelledError):
        engine.parse_captions_batch({"f1": "figs 1. Genus species."})


def test_replaced_fallback_backend_receives_sampling_config() -> None:
    engine = SemanticEngine(
        _TextBackend({"raw_text": "{}"}),
        {
            "llm_temperature": 0.25,
            "llm_thinking_budget": 128,
            "llm_max_output_tokens": 512,
            "llm_retry_without_thinking": False,
        },
    )

    class FallbackBackend(_TextBackend):
        def __init__(self):
            super().__init__({"raw_text": "{}"})
            self.seen = None

        def infer_text(self, system_prompt: str, user_prompt: str):
            self.seen = (self.temperature, self.thinking_budget_tokens, self.max_output_tokens)
            return super().infer_text(system_prompt, user_prompt)

    fallback = FallbackBackend()
    engine.backend = fallback

    engine._infer_text("system", "user")

    assert fallback.seen == (0.25, 128, 512)


def _runtime(result, cancel: threading.Event | None = None) -> GemmaRuntime:
    class Backend:
        def __init__(self):
            self.calls = 0

        def infer_panel(self, **kwargs):
            self.calls += 1
            return dict(result)

    backend = Backend()
    if cancel is None:
        return GemmaRuntime(backend=backend, backend_name="test")

    class RuntimeWithCancel(GemmaRuntime):
        pass

    runtime = RuntimeWithCancel(backend=backend, backend_name="test")
    runtime.cancel_event = cancel
    return runtime


def _panel_png(tmp_path: Path) -> Path:
    path = tmp_path / "panel.png"
    Image.new("RGB", (4, 4), "white").save(path)
    return path


def test_gemma_preset_cancel_prevents_real_inference(tmp_path: Path) -> None:
    cancel = threading.Event()
    cancel.set()
    runtime = _runtime({"species": "Genus species", "confidence": 0.9}, cancel)

    with pytest.raises(PipelineCancelledError):
        gemma_match_panel(
            runtime,
            Image.new("RGB", (4, 4)),
            "Plate 1",
            [],
            system_prompt="prompt",
        )

    assert runtime.backend.calls == 0


def test_gemma_cancel_during_inference_is_not_swallowed(tmp_path: Path) -> None:
    cancel = threading.Event()

    class CancellingBackend:
        def infer_panel(self, **kwargs):
            cancel.set()
            return {
                "species": "Genus species",
                "confidence": 0.9,
                "is_radiolarian": True,
            }

    class RuntimeWithCancel(GemmaRuntime):
        pass

    runtime = RuntimeWithCancel(backend=CancellingBackend(), backend_name="test")
    runtime.cancel_event = cancel
    panel = _panel_png(tmp_path)
    match = type("Match", (), {})()
    match.panel_path = str(panel)
    match.metadata = {}
    match.panel_id = None
    match.species = None
    match.label_text = None
    match.confidence = 0.5

    with pytest.raises(PipelineCancelledError):
        apply_gemma_to_matches(runtime, [match], "Plate 1", [], prompt_lang="en")


def test_batch_gemma_missing_verdict_preserves_species(tmp_path: Path) -> None:
    runtime = _runtime({"species": "Replacement species", "confidence": 0.95})
    row = {
        "panel_path": str(_panel_png(tmp_path)),
        "species": "Original species",
        "caption_snippet": "Plate 1",
        "metadata": {},
    }

    out = batch_gemma_postprocess_rows(runtime, [row], prompt_lang="en")

    assert out[0]["species"] == "Original species"
    assert out[0]["gemma_verdict_missing"] is True


def test_batch_gemma_deep_copies_caller_metadata(tmp_path: Path) -> None:
    runtime = _runtime(
        {
            "species": "Unattested species",
            "confidence": 0.95,
            "is_radiolarian": True,
        }
    )
    row = {
        "panel_path": str(_panel_png(tmp_path)),
        "species": "Original species",
        "caption_snippet": "Plate 1",
        "metadata": {"review_reasons": ["existing"], "nested": {"values": [1]}},
    }

    out = batch_gemma_postprocess_rows(runtime, [row], prompt_lang="en")

    assert row["metadata"] == {"review_reasons": ["existing"], "nested": {"values": [1]}}
    assert out[0]["metadata"] is not row["metadata"]
    assert out[0]["metadata"]["review_reasons"] == ["existing", "epithet_not_in_text"]
