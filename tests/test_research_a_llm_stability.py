"""2026-12-20 (A1) regression tests: LLM stability, escalation, diagnostics,
and range_chart retry/thinking-truncation handling.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from rlpe.llm_backends import AnthropicCompatBackend


def _resp(stop_reason, blocks, out_tokens=100):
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


def _backend(**kw):
    return AnthropicCompatBackend(
        api_key="x", base_url="http://127.0.0.1:8080", model="MiniMax-M3.1-Flash", **kw
    )


def _fake_client(responses):
    calls = []

    class _Msgs:
        def create(self, **kwargs):
            calls.append(kwargs)
            item = responses[len(calls) - 1]
            if isinstance(item, Exception):
                raise item
            return item

    return SimpleNamespace(messages=_Msgs()), calls


def _install_fake_anthropic(be):
    be._anthropic = SimpleNamespace(
        RateLimitError=type("RateLimitError", (Exception,), {}),
        APIStatusError=type("APIStatusError", (Exception,), {}),
        APIConnectionError=type("APIConnectionError", (Exception,), {}),
        APITimeoutError=type("APITimeoutError", (Exception,), {}),
    )


def test_escalates_even_when_cap_equals_adaptive_ceiling():
    """The Liang config (max_output_tokens=16384 == adaptive) used to skip
    escalation because of the strict-< guard; it must now double to 32768."""
    be = _backend(max_output_tokens=16384)
    client, calls = _fake_client(
        [
            _resp("max_tokens", [("thinking", "", "reasoning...")], 16384),
            _resp("end_turn", [("text", '{"panels": []}', "")], 120),
        ]
    )
    be._client = client
    _install_fake_anthropic(be)
    resp = be._call_api("sys", [{"role": "user", "content": "hi"}])
    assert getattr(resp, "stop_reason", None) == "end_turn"
    assert len(calls) == 2
    assert calls[0]["max_tokens"] == 16384
    assert calls[1]["max_tokens"] == 32768
    assert be.escalation_calls == 1
    assert be.adaptive_thinking_required is True
    assert be.total_calls == 2


def test_escalation_does_not_consume_retry_slot_with_zero_retries():
    """max_retries=0 must still perform the single thinking-only escalation
    (the pre-fix continue exited the loop and raised RuntimeError)."""
    be = _backend(max_output_tokens=2048, max_retries=0)
    client, calls = _fake_client(
        [
            _resp("max_tokens", [("thinking", "", "...")], 2041),
            _resp("end_turn", [("text", '{"ok": true}', "")], 12),
        ]
    )
    be._client = client
    _install_fake_anthropic(be)
    resp = be._call_api("sys", [{"role": "user", "content": "hi"}])
    assert getattr(resp, "stop_reason", None) == "end_turn"
    assert len(calls) == 2
    assert calls[1]["max_tokens"] == be.adaptive_max_tokens


def test_no_escalation_past_hard_cap_and_thinking_truncated_is_classified():
    be = _backend(max_output_tokens=16384, adaptive_max_tokens_hard_cap=32768)
    client, calls = _fake_client(
        [
            _resp("max_tokens", [("thinking", "", "...")], 32768),
            _resp("max_tokens", [("thinking", "", "...")], 32768),
        ]
    )
    be._client = client
    _install_fake_anthropic(be)
    # max_tokens passed is 16384 + ... only if thinking enabled; disable so
    # max_tokens == 16384 and it escalates once to the 32768 hard cap.
    resp = be._call_api("sys", [{"role": "user", "content": "hi"}])
    assert getattr(resp, "stop_reason", None) == "max_tokens"
    assert len(calls) == 2
    assert calls[1]["max_tokens"] == 32768
    res = be._make_result(resp)
    assert res["error_type"] == "ThinkingTruncated"
    assert be.thinking_truncated_calls == 1
    assert be.cost_summary()["errors_by_type"]["ThinkingTruncated"] == 1
    assert be.escalation_calls == 1


def test_parse_failure_is_attributed_by_type_and_stage_and_merged_in_llm_usage():
    from rlpe.llm_usage import collect_llm_usage, merge_llm_usage

    be = _backend()
    client, _calls = _fake_client([_resp("end_turn", [("text", "Sorry, prose only", "")], 12)])
    be._client = client
    _install_fake_anthropic(be)
    be._thread_local.stage = "parse_caption"
    res = be.infer_text("sys", "prompt")
    assert res["error_type"] == "JSONParseError"
    be.escalation_calls = 2
    summary = be.cost_summary()
    assert summary["errors_by_type"]["JSONParseError"] == 1
    assert summary["errors_by_stage"]["parse_caption"] == 1
    assert summary["escalation_calls"] == 2
    usage = collect_llm_usage(SimpleNamespace(backend=be))
    assert usage is not None
    assert usage["errors_by_stage"]["parse_caption"] == 1
    assert usage["escalation_calls"] == 2
    merged = merge_llm_usage([usage, usage])
    assert merged is not None
    assert merged["errors_by_type"]["JSONParseError"] == 2
    assert merged["errors_by_stage"]["parse_caption"] == 2
    assert merged["escalation_calls"] == 4


def _range_resp(status_code=200, payload=None, text=""):
    resp = MagicMock()
    resp.status_code = status_code
    resp.text = text
    resp.__enter__.return_value = resp
    resp.__exit__.return_value = False
    resp.json.return_value = payload or {}
    return resp


def _chart_image(tmp_path: Path) -> str:
    img = tmp_path / "chart.png"
    img.write_bytes(
        b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR"
        b"\x00\x00\x00\x01\x00\x00\x00\x01"
        b"\x08\x06\x00\x00\x00\x1f\x15\xc4"
        b"\x89\x00\x00\x00\rIDATx\x9cc\xfc\xcf\xc0P\x0f\x00\x05\x01\x01\x02"
        b"\xcf\xa0.\xcd\x00\x00\x00\x00IEND\xaeB\x60\x82"
    )
    return str(img)


_HAPPY = {
    "content": [
        {
            "type": "text",
            "text": json.dumps(
                {"sections": [], "species_ranges": [], "biozones": [], "confidence": 0.5}
            ),
        }
    ]
}


def test_range_chart_escalates_on_thinking_only_and_retries_5xx(tmp_path):
    from rlpe import range_chart_extractor as rce

    img = _chart_image(tmp_path)
    thinking_only = {
        "stop_reason": "max_tokens",
        "content": [{"type": "thinking", "thinking": "still thinking..."}],
    }
    responses = [
        _range_resp(502, text="bad gateway"),
        _range_resp(200, payload=thinking_only),
        _range_resp(200, payload=_HAPPY),
    ]
    with (
        patch.object(rce.requests, "post", side_effect=responses) as m_post,
        patch.object(rce.time, "sleep", lambda *_a, **_k: None),
    ):
        result = rce.extract_range_chart(
            paper_id="p",
            figure_id="f",
            caption="range chart",
            image_path=img,
            api_key="k",
            base_url="https://example.invalid",
            model="m",
            timeout_sec=10,
            max_tokens=16384,
        )
    assert result.status == "ok", result.error_message
    assert m_post.call_count == 3
    sent_tokens = [kw.kwargs["json"]["max_tokens"] for kw in m_post.call_args_list]
    assert sent_tokens == [16384, 16384, 32768]


def test_range_chart_thinking_truncated_at_cap_reports_typed_error(tmp_path):
    from rlpe import range_chart_extractor as rce

    img = _chart_image(tmp_path)
    thinking_only = {
        "stop_reason": "max_tokens",
        "content": [{"type": "thinking", "thinking": "..."}],
    }
    with (
        patch.object(rce.requests, "post", return_value=_range_resp(200, payload=thinking_only)),
        patch.object(rce.time, "sleep", lambda *_a, **_k: None),
    ):
        result = rce.extract_range_chart(
            paper_id="p",
            figure_id="f",
            caption="range chart",
            image_path=img,
            api_key="k",
            base_url="https://example.invalid",
            model="m",
            timeout_sec=10,
            max_tokens=32768,
            max_tokens_cap=32768,
        )
    assert result.status == "error"
    assert result.error_type == "ThinkingTruncated"
    assert "ThinkingTruncated" in (result.error_message or "")
    assert result.to_dict()["error_type"] == "ThinkingTruncated"


def test_range_chart_non_retryable_400_is_not_retried(tmp_path):
    from rlpe import range_chart_extractor as rce

    img = _chart_image(tmp_path)
    with patch.object(rce.requests, "post", return_value=_range_resp(400, text="bad req")) as m:
        result = rce.extract_range_chart(
            paper_id="p",
            figure_id="f",
            caption="range chart",
            image_path=img,
            api_key="k",
            base_url="https://example.invalid",
            model="m",
            timeout_sec=10,
        )
    assert result.status == "error"
    assert result.error_type == "HTTP400"
    assert m.call_count == 1
