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
