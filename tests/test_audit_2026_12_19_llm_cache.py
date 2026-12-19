"""Audit 2026-12-19 P0/P1: prompt caching + batch caption parse + cache metering."""

from __future__ import annotations

import sys
import threading
import unittest.mock as mock
from pathlib import Path
from typing import Any

import pytest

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


class _Block:
    def __init__(self, type_: str, text: str) -> None:
        self.type = type_
        self.text = text


class _Usage:
    input_tokens = 100
    output_tokens = 20
    cache_read_input_tokens = 123
    cache_creation_input_tokens = 45


class _Resp:
    id = "msg_1"
    model = "test-model"
    content = [_Block("text", '{"a": 1}')]
    usage = _Usage()


# ---------------------------------------------------------------------------
# P1: system prompt cache breakpoint
# ---------------------------------------------------------------------------
class TestSystemPromptCaching:
    def test_system_is_cacheable_block_by_default(self):
        backend = _make_backend()
        kwargs = backend._build_request_kwargs("sys", [{"role": "user", "content": "hi"}])
        assert isinstance(kwargs["system"], list)
        assert kwargs["system"][0]["text"] == "sys"
        assert kwargs["system"][0]["cache_control"] == {"type": "ephemeral"}

    def test_system_is_plain_string_when_disabled(self):
        backend = _make_backend(prompt_caching=False)
        kwargs = backend._build_request_kwargs("sys", [{"role": "user", "content": "hi"}])
        assert kwargs["system"] == "sys"


# ---------------------------------------------------------------------------
# P1: user-prompt cache prefix marker
# ---------------------------------------------------------------------------
class TestUserPromptCachePrefix:
    def test_marker_splits_into_two_blocks(self):
        from rlpe.llm_backends import _CACHE_PREFIX_MARKER

        backend = _make_backend()
        prompt = "PREFIX" + _CACHE_PREFIX_MARKER + "SUFFIX"
        blocks = backend._build_user_content(None, prompt)
        assert [b["type"] for b in blocks] == ["text", "text"]
        assert blocks[0]["text"] == "PREFIX"
        assert blocks[0]["cache_control"] == {"type": "ephemeral"}
        assert blocks[1]["text"] == "SUFFIX"
        assert "cache_control" not in blocks[1]

    def test_no_marker_keeps_single_block(self):
        backend = _make_backend()
        blocks = backend._build_user_content(None, "only")
        assert len(blocks) == 1
        assert blocks[0]["text"] == "only"
        assert "cache_control" not in blocks[0]

    def test_marker_ignored_when_caching_disabled(self):
        from rlpe.llm_backends import _CACHE_PREFIX_MARKER

        backend = _make_backend(prompt_caching=False)
        blocks = backend._build_user_content(None, "P" + _CACHE_PREFIX_MARKER + "S")
        assert len(blocks) == 1
        assert "cache_control" not in blocks[0]


# ---------------------------------------------------------------------------
# P1: provider without prompt caching -> auto downgrade
# ---------------------------------------------------------------------------
class TestCacheControlAutoDowngrade:
    def test_400_cache_control_disables_and_retries(self, monkeypatch):
        monkeypatch.setattr("rlpe.llm_backends.time.sleep", lambda *a, **k: None)
        backend = _make_backend()
        fake_anth = backend._anthropic
        fake_client = backend._client
        ok = mock.MagicMock()
        ok.usage = None
        fake_client.messages.create.side_effect = [
            fake_anth.APIStatusError("unknown field: cache_control", status_code=400),
            ok,
        ]

        resp = backend._call_api("sys", [{"role": "user", "content": "hi"}])

        assert resp is ok
        assert backend.prompt_caching is False
        assert fake_client.messages.create.call_count == 2
        second_kwargs = fake_client.messages.create.call_args.kwargs
        assert second_kwargs["system"] == "sys"

    def test_cache_shaped_400_disables_once_then_retries(self, monkeypatch):
        """A cache-shaped 400 downgrades once and retries; if the retry also
        fails the error propagates (caching never masks a real failure)."""
        monkeypatch.setattr("rlpe.llm_backends.time.sleep", lambda *a, **k: None)
        backend = _make_backend()
        fake_anth = backend._anthropic
        fake_client = backend._client
        fake_client.messages.create.side_effect = [
            fake_anth.APIStatusError("system must be a string", status_code=400),
            fake_anth.APIStatusError("still bad", status_code=400),
        ]

        with pytest.raises(fake_anth.APIStatusError):
            backend._call_api("sys", [{"role": "user", "content": "hi"}])
        assert backend.prompt_caching is False
        assert fake_client.messages.create.call_count == 2

    def test_unrelated_400_keeps_fail_fast(self, monkeypatch):
        """An unrelated 400 must NOT cost a retry (historical M3 contract)."""
        monkeypatch.setattr("rlpe.llm_backends.time.sleep", lambda *a, **k: None)
        backend = _make_backend()
        fake_anth = backend._anthropic
        fake_client = backend._client
        fake_client.messages.create.side_effect = fake_anth.APIStatusError(
            "bad image", status_code=400
        )

        with pytest.raises(fake_anth.APIStatusError):
            backend._call_api("sys", [{"role": "user", "content": "hi"}])
        assert backend.prompt_caching is True
        assert fake_client.messages.create.call_count == 1

    def test_retry_strips_cache_control_from_messages(self, monkeypatch):
        """The downgrade retry must not resend cache_control in the user
        content either, or the provider rejects it a second time."""
        from rlpe.llm_backends import _CACHE_PREFIX_MARKER

        monkeypatch.setattr("rlpe.llm_backends.time.sleep", lambda *a, **k: None)
        backend = _make_backend()
        fake_anth = backend._anthropic
        fake_client = backend._client
        messages = backend._build_messages(None, "P" + _CACHE_PREFIX_MARKER + "S")
        assert messages[0]["content"][0]["cache_control"] == {"type": "ephemeral"}

        ok = mock.MagicMock()
        ok.usage = None
        fake_client.messages.create.side_effect = [
            fake_anth.APIStatusError("unknown field: cache_control", status_code=400),
            ok,
        ]

        backend._call_api("sys", messages)

        retry_messages = fake_client.messages.create.call_args.kwargs["messages"]
        assert all("cache_control" not in b for b in retry_messages[0]["content"])
        assert retry_messages[0]["content"][0]["text"] == "P"


# ---------------------------------------------------------------------------
# P1: cache token accounting
# ---------------------------------------------------------------------------
class TestCacheTokenAccounting:
    def test_make_result_forwards_cache_tokens(self):
        backend = _make_backend()
        parsed = backend._make_result(_Resp())
        assert parsed["usage"] == {
            "input_tokens": 100,
            "output_tokens": 20,
            "cache_read_input_tokens": 123,
            "cache_creation_input_tokens": 45,
        }

    def test_make_result_omits_zero_cache_tokens(self):
        class _U:
            input_tokens = 5
            output_tokens = 6
            cache_read_input_tokens = 0
            cache_creation_input_tokens = 0

        class _R:
            id = "m"
            model = "m"
            content = [_Block("text", '{"a": 1}')]
            usage = _U()

        parsed = _make_backend()._make_result(_R())
        assert parsed["usage"] == {"input_tokens": 5, "output_tokens": 6}

    def test_call_api_accumulates_cache_counters(self, monkeypatch):
        monkeypatch.setattr("rlpe.llm_backends.time.sleep", lambda *a, **k: None)
        backend = _make_backend()
        backend._client.messages.create.return_value = _Resp()
        backend._call_api("sys", [{"role": "user", "content": "hi"}])
        assert backend.total_cache_read_input_tokens == 123
        assert backend.total_cache_creation_input_tokens == 45
        summary = backend.cost_summary()
        assert summary["cache_read_input_tokens"] == 123
        assert summary["cache_creation_input_tokens"] == 45


class TestMergeUsage:
    def test_merge_sums_cache_tokens_across_workers(self):
        from rlpe.llm_usage import merge_llm_usage

        merged = merge_llm_usage(
            [
                {"calls": 1, "input_tokens": 10, "cache_read_input_tokens": 100},
                {"calls": 2, "input_tokens": 20, "cache_creation_input_tokens": 50},
            ]
        )
        assert merged["cache_read_input_tokens"] == 100
        assert merged["cache_creation_input_tokens"] == 50
        assert merged["input_tokens"] == 30


# ---------------------------------------------------------------------------
# P0: memoized caption-pair rendering
# ---------------------------------------------------------------------------
class TestCaptionPairsJsonCache:
    def test_same_content_same_string(self):
        from rlpe.semantic_engine import CaptionPair, _caption_pairs_json_cached

        a = [CaptionPair(labels=["A", "B"], species="Genus species", confidence=0.9)]
        b = [CaptionPair(labels=["A", "B"], species="Genus species", confidence=0.9)]
        assert _caption_pairs_json_cached(a) == _caption_pairs_json_cached(b)

    def test_different_content_different_string(self):
        from rlpe.semantic_engine import CaptionPair, _caption_pairs_json_cached

        a = [CaptionPair(labels=["A"], species="Genus one")]
        b = [CaptionPair(labels=["A"], species="Genus two")]
        assert _caption_pairs_json_cached(a) != _caption_pairs_json_cached(b)

    def test_malformed_confidence_does_not_raise(self):
        from rlpe.semantic_engine import CaptionPair, _caption_pairs_json_cached

        pair = CaptionPair(labels=["A"], species="Genus species")
        pair.confidence = "high"  # type: ignore[assignment]
        assert _caption_pairs_json_cached([pair])


# ---------------------------------------------------------------------------
# P0: batch caption parse falls back to regex before a second LLM call
# ---------------------------------------------------------------------------
class TestBatchCaptionRegexFallback:
    def test_empty_slot_uses_regex_without_second_llm_call(self):
        from rlpe.semantic_engine import SemanticEngine

        engine = object.__new__(SemanticEngine)
        engine.config = {}
        calls: list[str] = []

        def _fake_infer_text(system_prompt: str, user_prompt: str) -> dict[str, Any]:
            calls.append(user_prompt)
            return {"raw_text": "not json at all"}

        engine._infer_text = _fake_infer_text
        out = engine.parse_captions_batch({"fig1": "Fig. 1. Triactoma kamoensis."})

        # Exactly one LLM call: the batch call. The empty slot must be
        # answered by the regex parser, not by a second round-trip.
        assert len(calls) == 1
        assert out["fig1"], "regex fallback should have produced a pair"

    def test_japanese_captions_skip_batching(self):
        from rlpe.semantic_engine import SemanticEngine

        engine = object.__new__(SemanticEngine)
        engine.config = {}
        calls: list[str] = []

        def _fake_infer_text(system_prompt: str, user_prompt: str) -> dict[str, Any]:
            calls.append(user_prompt)
            return {"raw_text": "[]"}

        engine._infer_text = _fake_infer_text
        out = engine.parse_captions_batch({"fig1": "図版1. 放散虫の化石。"})

        # No batch call: the JA caption goes back to the per-figure path
        # (which is a no-op here because _infer_text is only stubbed for
        # the batch prompt, so the result is empty rather than wrong).
        assert calls == []
        assert out == {}


# ---------------------------------------------------------------------------
# P0: config wiring
# ---------------------------------------------------------------------------
class TestConfigWiring:
    def test_new_keys_are_known(self):
        from rlpe.config import _KNOWN_EXTRA_KEYS

        assert "llm_batch_caption_parse" in _KNOWN_EXTRA_KEYS
        assert "llm_prompt_caching" in _KNOWN_EXTRA_KEYS

    def test_batch_caption_parse_defaults_on(self):
        import inspect

        from rlpe import pipeline

        src = inspect.getsource(pipeline.RadiolarianPipeline._process_one_pdf_od_inner)
        assert 'llm_batch_caption_parse", True' in src

    def test_api_job_options_accept_new_fields(self):
        from rlpe.api.app import JobOptions

        opts = JobOptions(llm_batch_caption_parse=False, llm_prompt_caching=False)
        assert opts.llm_batch_caption_parse is False
        assert opts.llm_prompt_caching is False

    def test_api_forwards_new_options(self):
        import inspect

        from rlpe.api import app

        src = inspect.getsource(app._run_job)
        assert '"llm_batch_caption_parse",' in src
        assert '"llm_prompt_caching",' in src
