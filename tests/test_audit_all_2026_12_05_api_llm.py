"""Regression coverage for LLM audit fixes dated 2026-12-05."""

from __future__ import annotations

import socket
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

pytest.importorskip("requests")

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))


def _fake_getaddrinfo(addresses: list[str]):
    def resolve(host, port, *args, **kwargs):
        return [
            (
                socket.AF_INET6 if ":" in address else socket.AF_INET,
                socket.SOCK_STREAM,
                6,
                "",
                (address, port),
            )
            for address in addresses
        ]

    return resolve


@pytest.mark.parametrize(
    "addresses",
    [
        ["169.254.169.254"],
        ["0.0.0.0"],
        ["224.0.0.1"],
        ["240.0.0.1"],
        ["93.184.216.34", "169.254.169.254"],
    ],
)
def test_llm_host_rejects_dangerous_dns_answers(monkeypatch, addresses: list[str]) -> None:
    from rlpe.llm_backends import _validate_llm_host

    monkeypatch.delenv("RLPE_LLM_ALLOW_ANY_HOST", raising=False)
    monkeypatch.setattr(socket, "getaddrinfo", _fake_getaddrinfo(addresses))
    with pytest.raises(ValueError, match="SSRF|blocked|refus"):
        _validate_llm_host("http://llm.example.com:11434")


def test_llm_host_allows_private_dns_answers(monkeypatch) -> None:
    from rlpe.llm_backends import _validate_llm_host

    monkeypatch.delenv("RLPE_LLM_ALLOW_ANY_HOST", raising=False)
    monkeypatch.setattr(socket, "getaddrinfo", _fake_getaddrinfo(["10.0.0.8"]))
    assert _validate_llm_host("http://llm.internal:11434") == "http://llm.internal:11434"


def test_llm_host_rejects_unresolvable_dns_name(monkeypatch) -> None:
    from rlpe.llm_backends import _validate_llm_host

    monkeypatch.delenv("RLPE_LLM_ALLOW_ANY_HOST", raising=False)

    def fail_resolve(*args, **kwargs):
        raise socket.gaierror("synthetic DNS failure")

    monkeypatch.setattr(socket, "getaddrinfo", fail_resolve)
    with pytest.raises(ValueError, match="resolve|resolution|DNS"):
        _validate_llm_host("http://missing.example.com:11434")


def _backend(policy: str = "api_redacted"):
    from rlpe.llm_backends import AnthropicCompatBackend

    backend = AnthropicCompatBackend.__new__(AnthropicCompatBackend)
    backend.data_outbound_policy = policy
    backend._thread_local = threading.local()
    return backend


def test_api_redacted_prompt_is_strictly_capped_at_200_characters() -> None:
    backend = _backend()
    prompt = "HEAD:" + "x" * 188 + "TAIL-SECRET"
    caption = "CAPTION:" + "y" * 300 + "CAPTION-SECRET"

    _, redacted_prompt, redacted_caption, _ = backend._apply_outbound_policy(
        None, caption, [], prompt
    )

    assert len(redacted_prompt) <= 200
    assert "TAIL-SECRET" not in redacted_prompt
    assert len(redacted_caption) <= 200
    assert "CAPTION-SECRET" not in redacted_caption


def test_api_redacted_outbound_messages_do_not_include_text_tail() -> None:
    backend = _backend()
    captured = {}

    def fake_call_api(system_prompt, messages):
        captured["messages"] = messages
        return {"content": [{"type": "text", "text": "{}"}]}

    backend._call_api = fake_call_api
    prompt = "HEAD:" + "x" * 188 + "TAIL-SECRET"
    caption = "CAPTION:" + "y" * 300 + "CAPTION-SECRET"
    backend.infer_panel(None, caption, [], "system", prompt)

    messages_text = str(captured["messages"])
    assert "TAIL-SECRET" not in messages_text
    assert "CAPTION-SECRET" not in messages_text


def test_concurrent_provider_upserts_do_not_lose_updates(monkeypatch, tmp_path: Path) -> None:
    import rlpe.llm_settings as settings

    path = tmp_path / "llm_api.json"
    monkeypatch.setattr(settings, "settings_path", lambda home=None: path)
    original_persist = settings._persist_providers

    def slow_persist(*args, **kwargs):
        time.sleep(0.05)
        return original_persist(*args, **kwargs)

    monkeypatch.setattr(settings, "_persist_providers", slow_persist)
    barrier = threading.Barrier(2)

    def create(name: str):
        barrier.wait(timeout=2)
        return settings.upsert_provider(settings.ProviderConfig(name=name, api_key=f"key-{name}"))

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(create, "A"), pool.submit(create, "B")]
        for future in futures:
            future.result(timeout=3)

    providers = settings.list_providers()
    assert {provider.name for provider in providers} == {"A", "B"}


def test_merge_llm_usage_recognizes_total_fallback_fields() -> None:
    from rlpe.llm_usage import merge_llm_usage

    merged = merge_llm_usage(
        [
            {
                "total_calls": 2,
                "total_errors": 1,
                "total_input_tokens": 100,
                "total_output_tokens": 20,
            },
            {"calls": 3, "errors": 1, "input_tokens": 200, "output_tokens": 30},
        ]
    )
    assert merged == {
        "calls": 5,
        "errors": 2,
        "input_tokens": 300,
        "output_tokens": 50,
    }


def test_merge_llm_usage_prefers_canonical_fields_when_both_present() -> None:
    from rlpe.llm_usage import merge_llm_usage

    merged = merge_llm_usage(
        [{"calls": 2, "total_calls": 99, "input_tokens": 10, "total_input_tokens": 999}]
    )
    assert merged["calls"] == 2
    assert merged["input_tokens"] == 10
