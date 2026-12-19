"""Audit 2026-12-19 batch panels: multi-image infer_panels."""

from __future__ import annotations

import json
import sys
import threading
import unittest.mock as mock
from pathlib import Path
from typing import Any

from PIL import Image

_SRC = Path(__file__).resolve().parent.parent / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))


def _fake_anthropic_module() -> Any:
    class RateLimitError(Exception):
        pass

    class APIConnectionError(Exception):
        pass

    class APIStatusError(Exception):
        def __init__(self, message: str, status_code: int = 500):
            super().__init__(message)
            self.status_code = status_code

    mod = mock.MagicMock()
    mod.RateLimitError = RateLimitError
    mod.APIConnectionError = APIConnectionError
    mod.APIStatusError = APIStatusError
    return mod


def _make_backend(**overrides) -> Any:
    fake_anth = _fake_anthropic_module()
    fake_client = mock.MagicMock()
    with mock.patch.dict(sys.modules, {"anthropic": fake_anth}):
        from rlpe.llm_backends import AnthropicCompatBackend

        defaults = dict(api_key="sk-test-1234567890123456", data_outbound_policy="api_full")
        defaults.update(overrides)
        with mock.patch.object(AnthropicCompatBackend, "__post_init__", lambda self: None):
            backend = AnthropicCompatBackend(**defaults)
    backend._anthropic = fake_anth
    backend._client = fake_client
    backend._lock = threading.Lock()
    backend._sem = threading.Semaphore(backend.max_concurrent)
    backend._thread_local = threading.local()
    backend.total_calls = 0
    backend.total_errors = 0
    backend.total_input_tokens = 0
    backend.total_output_tokens = 0
    backend.total_cache_read_input_tokens = 0
    backend.total_cache_creation_input_tokens = 0
    backend.failed_with_thinking = 0
    backend.fallback_4xx_hints = 0
    return backend


def test_infer_panels_sends_one_request_with_all_images():
    backend = _make_backend()
    ok = mock.MagicMock()
    ok.usage = None
    backend._client.messages.create.return_value = ok
    imgs = [Image.new("RGB", (8, 8)) for _ in range(3)]
    out = backend.infer_panels(imgs, system_prompt="sys", user_prompt="go")
    assert len(out) == 1
    assert backend._client.messages.create.call_count == 1
    blocks = backend._client.messages.create.call_args.kwargs["messages"][0]["content"]
    assert sum(1 for b in blocks if b["type"] == "image") == 3


def _make_engine_with_fake_backend(response: dict[str, Any]):
    """Build a SemanticEngine whose fake backend returns ``response``.

    The fake answers ``infer_panels`` with the whole payload (one batch
    response) and ``infer_panel`` with the payload first panel entry, so
    both the batch path and the per-panel fallback can be exercised. Panel
    entries without an ``index`` are stamped with their 1-based position so
    the batch parser can map them back to images.
    """
    from rlpe.semantic_engine import SemanticEngine

    panels: list[Any] = []
    for i, p in enumerate(response.get("panels", []), start=1):
        if isinstance(p, dict):
            entry = {**p}
            entry.setdefault("index", i)
            panels.append(entry)
        else:
            panels.append(None)
    payload = {**response, "panels": panels}

    class _FakeBackend:
        model = "fake-batch-model"
        enable_thinking = False

        def __init__(self):
            self.infer_panels_calls = 0
            self.infer_panel_calls = 0

        def infer_panels(
            self,
            panel_images,
            system_prompt,
            user_prompt,
            caption_text="",
            ocr_labels=None,
        ):
            self.infer_panels_calls += 1
            return [{"raw_text": json.dumps(payload, ensure_ascii=False), "usage": None}]

        def infer_panel(
            self,
            panel_image,
            caption_text,
            ocr_labels,
            system_prompt,
            user_prompt,
            extra_image=None,
        ):
            self.infer_panel_calls += 1
            first = next((p for p in panels if p is not None), {})
            return {"raw_text": json.dumps(first, ensure_ascii=False), "usage": None}

    return SemanticEngine(_FakeBackend(), config={})


def test_match_panels_batch_returns_one_match_per_image():
    engine = _make_engine_with_fake_backend(
        {"panels": [{"label": "A", "species": "Genus one", "confidence": 0.9}]}
    )
    imgs = [Image.new("RGB", (8, 8)) for _ in range(2)]
    out = engine.match_panels_batch(imgs, [])
    assert len(out) == 2
    assert out[0].species == "Genus one"


def test_match_panels_batch_sends_one_batch_request():
    engine = _make_engine_with_fake_backend(
        {
            "panels": [
                {"label": "A", "species": "Genus one", "confidence": 0.9},
                {"label": "B", "species": "Genus two", "confidence": 0.8},
            ]
        }
    )
    imgs = [Image.new("RGB", (8, 8)) for _ in range(3)]
    out = engine.match_panels_batch(imgs, [])
    # One multi-image request for the whole batch; the third panel has no
    # entry in the response, so it falls back to a single per-panel call.
    assert engine.backend.infer_panels_calls == 1
    assert len(out) == 3
    assert out[0].species == "Genus one"
    assert out[1].species == "Genus two"


def test_match_panels_batch_falls_back_to_per_panel_on_batch_error(monkeypatch):
    """A raised batch error must never lose a panel: fall back per panel."""
    engine = _make_engine_with_fake_backend(
        {"panels": [{"label": "A", "species": "Genus one", "confidence": 0.9}]}
    )

    def _boom(*args, **kwargs):
        raise RuntimeError("batch exploded")

    monkeypatch.setattr(engine, "_infer_vision_multi", _boom)
    imgs = [Image.new("RGB", (8, 8)) for _ in range(2)]
    out = engine.match_panels_batch(imgs, [])
    assert len(out) == 2
    assert out[0].species == "Genus one"
    # Every panel was recovered through the per-panel path.
    assert engine.backend.infer_panel_calls == 2


def test_match_panels_batch_skips_non_dict_panel_entries():
    """A ``null`` entry in the batch response must not lose every panel."""
    engine = _make_engine_with_fake_backend(
        {
            "panels": [
                None,
                {"index": 2, "label": "B", "species": "Genus two", "confidence": 0.9},
            ]
        }
    )
    imgs = [Image.new("RGB", (8, 8)) for _ in range(2)]
    out = engine.match_panels_batch(imgs, [])
    # One PanelMatch per image: panel 2 from the batch, panel 1 via fallback.
    assert len(out) == 2
    assert out[1].species == "Genus two"
    assert engine.backend.infer_panel_calls == 1


# ---------------------------------------------------------------------------
# Task 1.3: Stage-4 batch loop (pipeline.py)
# ---------------------------------------------------------------------------


def _make_pipe_with_fake_engine(
    batch_size: int = 1,
    per_panel_batch_size: int = 1,
):
    """Build a bare RadiolarianPipeline with a mocked semantic engine.

    ``match_panels_batch`` returns one ``PanelMatch`` per image and records
    its call count; ``match_panel`` does the same for the per-panel path.
    """
    from rlpe.config import PipelineConfig
    from rlpe.pipeline import RadiolarianPipeline
    from rlpe.semantic_engine import PanelMatch

    engine = mock.MagicMock()
    # The Stage-4 loop early-returns on an empty caption list unless this
    # skip is disabled; the tests below pass ``caption_pairs=[]`` on purpose
    # so the loop body (and the batch grouping) is exercised.
    engine.config = {"llm_skip_match_on_empty_caption": False}

    def _panel_match() -> Any:
        return PanelMatch(
            panel_id="?",
            label=None,
            species=None,
            confidence=0.5,
            reasoning="",
            is_radiolarian=False,
        )

    def _batch(panel_images, caption_pairs, caption_text="", suggested_labels=None):
        if len(panel_images) == 1:
            # Mirror the real match_panels_batch: a single image delegates to
            # match_panel and therefore carries no batch_index marker.
            return [
                engine.match_panel(
                    panel_images[0], caption_pairs, caption_text, (suggested_labels or [None])[0]
                )
            ]
        return [
            PanelMatch(
                panel_id="?",
                label=None,
                species=None,
                confidence=0.5,
                reasoning="",
                is_radiolarian=False,
                raw={"batch_index": i + 1},
            )
            for i in range(len(panel_images))
        ]

    def _single(panel_image, caption_pairs, caption_text, suggested_label=None):
        return _panel_match()

    engine.match_panels_batch.side_effect = _batch
    engine.match_panel.side_effect = _single

    def _identify_batch(panel_images, prompts, *args, **kwargs):
        return [
            {
                "label": str(i + 1),
                "species": "Genus one",
                "confidence": 0.9,
                "reasoning": "",
                "alternative": None,
                "_batch_request": len(panel_images) > 1,
            }
            for i in range(len(panel_images))
        ]

    engine.identify_panels_batch.side_effect = _identify_batch

    opts = PipelineConfig(
        pdf_dir=Path("."),
        work_dir=Path("."),
        llm_match_batch_size=batch_size,
        llm_per_panel_enabled=True,
        llm_per_panel_batch_size=per_panel_batch_size,
    )
    pipe = RadiolarianPipeline.__new__(RadiolarianPipeline)
    pipe.config = opts
    pipe.semantic_engine = engine
    pipe._cancel_event = threading.Event()
    return pipe


def _make_rows(n: int) -> list:
    """Build ``n`` MatchResult rows whose panel files exist on disk."""
    import tempfile

    from rlpe.types import MatchResult

    tmp = Path(tempfile.mkdtemp(prefix="rlpe-stage4-"))
    rows = []
    for i in range(n):
        p = tmp / f"panel_{i:03d}.png"
        Image.new("RGB", (8, 8)).save(p)
        rows.append(
            MatchResult(
                paper_id="p1",
                figure_id="fig1",
                panel_id=str(i + 1),
                species=None,
                panel_path=str(p),
                bbox=[0, 0, 8, 8],
                confidence=0.5,
                metadata={},
            )
        )
    return rows


def test_stage4_batch_size_4_calls_batch_once_per_group():
    pipe = _make_pipe_with_fake_engine(batch_size=4)
    rows = _make_rows(9)
    pipe._apply_llm_stage4(rows, caption_pairs=[], caption_text="p1", region_img=None)
    assert pipe.semantic_engine.match_panels_batch.call_count == 3


def test_stage4_batch_size_1_keeps_per_panel_calls():
    """batch_size == 1 must not touch the batch path at all."""
    pipe = _make_pipe_with_fake_engine(batch_size=1)
    rows = _make_rows(3)
    pipe._apply_llm_stage4(rows, caption_pairs=[], caption_text="p1", region_img=None)
    assert pipe.semantic_engine.match_panels_batch.call_count == 0
    assert pipe.semantic_engine.match_panel.call_count == 3


def test_stage4_batch_size_4_missing_panel_file_skips_batch_slot():
    """A row whose panel file is gone must not lose its batch slot."""
    pipe = _make_pipe_with_fake_engine(batch_size=4)
    rows = _make_rows(5)
    rows[0].panel_path = str(Path(rows[0].panel_path).with_name("gone.png"))
    pipe._apply_llm_stage4(rows, caption_pairs=[], caption_text="p1", region_img=None)
    # 4 ready rows -> one batch call; the missing-file row is appended as-is.
    assert pipe.semantic_engine.match_panels_batch.call_count == 1
    assert len(rows) == 5


# ---------------------------------------------------------------------------
# Task 1.4: Stage 4.5 batch loop (pipeline.py)
# ---------------------------------------------------------------------------


def _make_rows_with_crops(n: int) -> list[dict]:
    """Build ``n`` Stage 4.5 row dicts whose panel crops exist on disk."""
    import tempfile

    tmp = Path(tempfile.mkdtemp(prefix="rlpe-stage45-"))
    rows = []
    for i in range(n):
        p = tmp / f"panel_{i:03d}.png"
        Image.new("RGB", (8, 8)).save(p)
        rows.append(
            {
                "panel_id": str(i + 1),
                "figure_id": "fig1",
                "species": None,
                "label": str(i + 1),
                "panel_path": str(p),
                "caption_pairs": [],
                "page_context_snippet": "",
                "metadata": {},
            }
        )
    return rows


def test_per_panel_batch_size_4_calls_batch_once_per_group():
    pipe = _make_pipe_with_fake_engine(per_panel_batch_size=4)
    rows = _make_rows_with_crops(9)
    pipe._apply_llm_per_panel_species_id(rows, "p1")
    assert pipe.semantic_engine.identify_panels_batch.call_count == 3


def test_per_panel_batch_size_1_keeps_per_panel_backend_calls():
    """batch_size == 1 keeps the original per-panel backend path."""
    pipe = _make_pipe_with_fake_engine(per_panel_batch_size=1)
    pipe.semantic_engine.backend.infer_panel.return_value = {
        "species": "Emiluvia orea",
        "label": "1",
        "confidence": 0.9,
        "reasoning": "",
    }
    rows = _make_rows_with_crops(3)
    pipe._apply_llm_per_panel_species_id(rows, "p1")
    assert pipe.semantic_engine.identify_panels_batch.call_count == 0
    assert pipe.semantic_engine.backend.infer_panel.call_count == 3


def test_per_panel_batch_error_falls_back_to_per_panel():
    """A batch failure must never lose a panel: fall back per panel."""
    pipe = _make_pipe_with_fake_engine(per_panel_batch_size=4)
    pipe.semantic_engine.identify_panels_batch.side_effect = RuntimeError("batch exploded")
    pipe.semantic_engine.backend.infer_panel.return_value = {
        "species": "Emiluvia orea",
        "label": "1",
        "confidence": 0.9,
        "reasoning": "",
    }
    rows = _make_rows_with_crops(2)
    pipe._apply_llm_per_panel_species_id(rows, "p1")
    # Both panels recovered through the per-panel backend path.
    assert pipe.semantic_engine.backend.infer_panel.call_count == 2
    assert len(rows) == 2


def test_infer_panels_redacted_returns_fallback_and_batch_falls_back():
    """api_redacted must never send the batch prompt / images.

    The batch path bypasses _apply_outbound_policy; under the default
    api_redacted posture that would leak the full caption-derived candidate
    list and full-resolution images. infer_panels must refuse (one fallback
    result per image) and match_panels_batch must then fall back to the
    per-panel match_panel path, which applies the policy correctly.
    """
    from rlpe.semantic_engine import PanelMatch, SemanticEngine

    backend = _make_backend(data_outbound_policy="api_redacted")
    imgs = [Image.new("RGB", (8, 8)) for _ in range(3)]
    out = backend.infer_panels(imgs, system_prompt="sys", user_prompt="go")
    assert len(out) == 3
    assert all(result.get("fallback_used") for result in out)
    # No API call may be made under api_redacted.
    assert backend._client.messages.create.call_count == 0

    engine = SemanticEngine(backend, config={})
    per_panel_calls: list[Any] = []

    def _fake_match_panel(panel_image, caption_pairs, caption_text, suggested_label=None):
        per_panel_calls.append(panel_image)
        return PanelMatch(
            panel_id="?",
            label=None,
            species=None,
            confidence=0.0,
            reasoning="",
            is_radiolarian=False,
        )

    engine.match_panel = _fake_match_panel
    matches = engine.match_panels_batch(imgs, [])
    assert len(matches) == 3
    assert len(per_panel_calls) == 3
    assert backend._client.messages.create.call_count == 0


# ---------------------------------------------------------------------------
# Task 1.6: batch-call telemetry (llm_usage.json sidecar)
# ---------------------------------------------------------------------------


def test_usage_reports_batches_saved():
    from rlpe.llm_usage import merge_llm_usage

    summary = merge_llm_usage([{"calls": 10, "batch_calls_saved": 6}])
    assert summary["batch_calls_saved"] == 6


def test_usage_reports_batch_groups_merged_across_workers():
    """Both batch counters must survive the cross-worker merge."""
    from rlpe.llm_usage import merge_llm_usage

    merged = merge_llm_usage(
        [
            {"calls": 1, "batch_calls_saved": 2, "batch_groups": 1},
            {"calls": 2, "batch_calls_saved": 3, "batch_groups": 2},
        ]
    )
    assert merged["batch_calls_saved"] == 5
    assert merged["batch_groups"] == 3


def test_collect_llm_usage_surfaces_batch_counters_from_backend():
    """The sidecar collector must read the counters off the backend."""
    from rlpe.llm_usage import collect_llm_usage

    class _Backend:
        backend_name = "MiniMax"
        model = "MiniMax-M3"
        total_calls = 3
        batch_calls_saved = 6
        batch_groups = 2

        def cost_summary(self):
            return {"calls": 3}

    class _Runtime:
        backend = _Backend()

    out = collect_llm_usage(_Runtime())
    assert out["batch_calls_saved"] == 6
    assert out["batch_groups"] == 2


def test_stage4_batch_telemetry_counts_groups_and_saved_calls():
    """9 rows at batch_size 4 -> 2 real batch calls (4,4) + a 1-panel tail.

    The tail delegates to match_panel and is not a batch request, so it counts
    neither as a group nor as saved calls (3+3 saved).
    """
    pipe = _make_pipe_with_fake_engine(batch_size=4)
    rows = _make_rows(9)
    pipe._apply_llm_stage4(rows, caption_pairs=[], caption_text="p1", region_img=None)
    backend = pipe.semantic_engine.backend
    assert backend.batch_groups == 2
    assert backend.batch_calls_saved == 6


def test_per_panel_batch_telemetry_counts_groups_and_saved_calls():
    """9 rows at per-panel batch_size 4 -> 2 batch calls (4,4) + a 1-panel tail."""
    pipe = _make_pipe_with_fake_engine(per_panel_batch_size=4)
    rows = _make_rows_with_crops(9)
    pipe._apply_llm_per_panel_species_id(rows, "p1")
    backend = pipe.semantic_engine.backend
    assert backend.batch_groups == 2
    assert backend.batch_calls_saved == 6


def test_batch_telemetry_untouched_when_batching_disabled():
    """batch_size == 1 must not record any batch telemetry."""
    pipe = _make_pipe_with_fake_engine(batch_size=1, per_panel_batch_size=1)
    rows = _make_rows(3)
    pipe._apply_llm_stage4(rows, caption_pairs=[], caption_text="p1", region_img=None)
    backend = pipe.semantic_engine.backend
    for attr in ("batch_groups", "batch_calls_saved"):
        val = getattr(backend, attr, 0)
        # A MagicMock backend auto-creates the attribute; the point is
        # that no positive integer counter was recorded.
        assert not (isinstance(val, int) and val > 0)


def test_collect_llm_usage_reads_batch_counters_from_shared_backend():
    """The run-level sidecar path must surface the batch counters.

    ``_collect_llm_usage`` reads ``gemma_runtime.backend`` while the batch
    loops bump ``semantic_engine.backend``. The real pipeline wires both to
    the same object, so the counters must be visible through the collector
    that writes ``output/manifests/llm_usage.json``.
    """
    pipe = _make_pipe_with_fake_engine(batch_size=4)
    pipe.gemma_runtime = mock.MagicMock()
    pipe.gemma_runtime.backend = pipe.semantic_engine.backend
    rows = _make_rows(9)
    pipe._apply_llm_stage4(rows, caption_pairs=[], caption_text="p1", region_img=None)
    usage = pipe._collect_llm_usage()
    assert usage is not None
    assert usage["batch_groups"] == 2
    assert usage["batch_calls_saved"] == 6


# ---------------------------------------------------------------------------
# Review fixes 2026-12-19: batch parity + telemetry accuracy
# ---------------------------------------------------------------------------


def test_match_panels_batch_preserves_audit_fields_and_telemetry():
    """Batch matches must mirror match_panel's verdict flag, nomenclature,
    alternative and llm_* telemetry instead of returning raw={"batch_index"}."""
    engine = _make_engine_with_fake_backend(
        {"panels": [{"label": "A", "species": "Genus one", "confidence": 0.9}]}
    )
    payload = {
        "panels": [
            {
                "index": 1,
                "label": "A",
                "species": "Genus one",
                "confidence": 0.9,
                "reasoning": "",
                "open_nomenclature_strength": "cf.",
                "alternative": "Genus two",
            },
            {
                "index": 2,
                "label": "B",
                "species": "Genus two",
                "confidence": 0.8,
                "is_radiolarian": False,
                "reasoning": "",
            },
        ]
    }
    raw = {
        "raw_text": json.dumps(payload, ensure_ascii=False),
        "request_id": "req-1",
        "model_version": "v1",
        "usage": {
            "input_tokens": 10,
            "output_tokens": 5,
            "cache_read_input_tokens": 2,
            "internal_field": "drop",
        },
    }
    engine._infer_vision_multi = lambda *args, **kwargs: raw  # type: ignore[method-assign]
    imgs = [Image.new("RGB", (8, 8)) for _ in range(2)]
    first, second = engine.match_panels_batch(imgs, [])
    assert first.raw.get("is_radiolarian_verdict_missing") is True
    assert first.open_nomenclature_strength == "cf."
    assert first.alternative == "Genus two"
    assert first.raw.get("llm_request_id") == "req-1"
    assert first.raw.get("llm_model_version") == "v1"
    assert first.raw.get("llm_usage") == {
        "input_tokens": 10,
        "output_tokens": 5,
        "cache_read_input_tokens": 2,
    }
    assert second.raw.get("is_radiolarian_verdict_missing") is None
    assert second.is_radiolarian is False


def test_match_panels_batch_without_captions_uses_visual_only_prompt():
    from rlpe.semantic_engine import _MATCH_PANEL_SYSTEM_VISUAL_ONLY

    engine = _make_engine_with_fake_backend({"panels": []})
    captured: dict[str, str] = {}

    def _fake_multi(system_prompt, user_prompt, panel_images):
        captured["system_prompt"] = system_prompt
        captured["user_prompt"] = user_prompt
        return {
            "raw_text": json.dumps(
                {
                    "panels": [
                        {"index": 1, "label": "A", "species": "Genus one", "confidence": 0.9},
                        {"index": 2, "label": "B", "species": "Genus two", "confidence": 0.9},
                    ]
                }
            )
        }

    engine._infer_vision_multi = _fake_multi  # type: ignore[method-assign]
    imgs = [Image.new("RGB", (8, 8)) for _ in range(2)]
    out = engine.match_panels_batch(imgs, [], caption_text="Fig. 1. Genus one")
    assert len(out) == 2
    assert captured["system_prompt"] == _MATCH_PANEL_SYSTEM_VISUAL_ONLY
    assert "visual-only" in captured["user_prompt"]
    assert "[候选配对" not in captured["user_prompt"]


def test_identify_panels_batch_fallback_passes_caption_and_ocr_labels():
    engine = _make_engine_with_fake_backend({"panels": []})
    calls: list[dict[str, Any]] = []

    def _rec(img, prompt, **kwargs):
        calls.append(kwargs)
        return {"label": "1"}

    engine._identify_panel_dict = _rec  # type: ignore[method-assign]
    engine._infer_vision_multi = lambda *args, **kwargs: {  # type: ignore[method-assign]
        "raw_text": "not json",
        "fallback_used": True,
    }
    imgs = [Image.new("RGB", (8, 8)) for _ in range(2)]
    out = engine.identify_panels_batch(
        imgs,
        ["p1", "p2"],
        caption_texts=["cap one", "cap two"],
        ocr_labels=[["1"], ["2"]],
    )
    assert len(out) == 2
    assert calls == [
        {"caption_text": "cap one", "ocr_labels": ["1"]},
        {"caption_text": "cap two", "ocr_labels": ["2"]},
    ]


def test_stage4_batch_failure_does_not_count_batch_telemetry():
    pipe = _make_pipe_with_fake_engine(batch_size=4)
    pipe.semantic_engine.match_panels_batch.side_effect = RuntimeError("batch exploded")
    rows = _make_rows(4)
    pipe._apply_llm_stage4(rows, caption_pairs=[], caption_text="p1", region_img=None)
    backend = pipe.semantic_engine.backend
    for attr in ("batch_groups", "batch_calls_saved"):
        val = getattr(backend, attr, 0)
        assert not (isinstance(val, int) and val > 0)


def test_per_panel_batch_failure_does_not_count_batch_telemetry():
    pipe = _make_pipe_with_fake_engine(per_panel_batch_size=4)
    pipe.semantic_engine.identify_panels_batch.side_effect = RuntimeError("batch exploded")
    pipe.semantic_engine.backend.infer_panel.return_value = {
        "species": "Emiluvia orea",
        "label": "1",
        "confidence": 0.9,
        "reasoning": "",
    }
    rows = _make_rows_with_crops(4)
    pipe._apply_llm_per_panel_species_id(rows, "p1")
    backend = pipe.semantic_engine.backend
    for attr in ("batch_groups", "batch_calls_saved"):
        val = getattr(backend, attr, 0)
        assert not (isinstance(val, int) and val > 0)
