"""Audit 2026-12-19 batch panels: multi-image infer_panels."""

from __future__ import annotations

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
