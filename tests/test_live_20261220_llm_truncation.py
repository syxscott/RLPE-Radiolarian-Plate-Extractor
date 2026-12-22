from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from rlpe.llm_backends import AnthropicCompatBackend


def _resp(stop_reason, blocks, out_tokens):
    content = []
    for kind, text, thinking in blocks:
        content.append(SimpleNamespace(type=kind, text=text, thinking=thinking))
    return SimpleNamespace(
        content=content,
        stop_reason=stop_reason,
        id="req_1",
        model="MiniMax-M3.1-Flash",
        usage=SimpleNamespace(input_tokens=10, output_tokens=out_tokens),
    )


def _backend():
    return AnthropicCompatBackend(
        api_key="x", base_url="http://127.0.0.1:8080", model="MiniMax-M3.1-Flash"
    )


def test_max_tokens_with_only_thinking_is_classified_not_parse_error():
    be = _backend()
    res = be._make_result(_resp("max_tokens", [("thinking", "", "...")], 2047))
    assert res["error_type"] == "ThinkingTruncated"
    assert res.get("truncated_thinking") is True
    assert res["stop_reason"] == "max_tokens"
    assert be.failed_with_thinking == 0
    assert be.thinking_truncated_calls == 1


def test_call_api_escalates_max_tokens_once_on_thinking_truncation():
    be = _backend()
    calls = []

    class _Msgs:
        def create(self, **kw):
            calls.append(kw)
            if len(calls) == 1:
                return _resp("max_tokens", [("thinking", "", "...")], 2047)
            return _resp("end_turn", [("text", '{"panels": []}', "")], 120)

    be._client = SimpleNamespace(messages=_Msgs())
    if be._anthropic is None:
        import types

        be._anthropic = types.SimpleNamespace(
            RateLimitError=type("RateLimitError", (Exception,), {}),
            APIStatusError=type("APIStatusError", (Exception,), {}),
            APIConnectionError=type("APIConnectionError", (Exception,), {}),
            APITimeoutError=type("APITimeoutError", (Exception,), {}),
        )
    be._call_api("sys", [{"role": "user", "content": "hi"}])
    assert len(calls) == 2
    assert calls[0]["max_tokens"] == be.max_output_tokens
    assert calls[1]["max_tokens"] == be.adaptive_max_tokens


def test_new_extra_config_keys_are_known():
    """Task 9/10 knobs must not trigger the unknown-extra-key warning."""
    from rlpe.config import _KNOWN_EXTRA_KEYS

    assert "llm_adaptive_thinking_max_tokens" in _KNOWN_EXTRA_KEYS
    assert "ocr_isolated" in _KNOWN_EXTRA_KEYS
    assert "ocr_call_timeout_sec" in _KNOWN_EXTRA_KEYS


def test_thinking_truncated_calls_reaches_llm_usage_sidecar_and_merge():
    """Task 12 assertion 7: llm_usage.json must carry thinking_truncated_calls."""
    from types import SimpleNamespace

    from rlpe.llm_usage import collect_llm_usage, merge_llm_usage

    be = _backend()
    be._make_result(_resp("max_tokens", [("thinking", "", "...")], 2047))
    assert be.thinking_truncated_calls == 1
    assert be.cost_summary()["thinking_truncated_calls"] == 1
    # minimal usage signal so collect_llm_usage does not drop the summary
    be.total_attempts = 3
    be.total_output_tokens = 2047
    summary = collect_llm_usage(SimpleNamespace(backend=be))
    assert summary is not None
    assert summary["thinking_truncated_calls"] == 1
    merged = merge_llm_usage([summary, summary])
    assert merged is not None
    assert merged["thinking_truncated_calls"] == 2
