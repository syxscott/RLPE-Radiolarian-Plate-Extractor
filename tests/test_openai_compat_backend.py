"""Tests for the OpenAI-compatible Step-5 backend."""

from __future__ import annotations

import json

from PIL import Image

from rlpe.llm_backends import OpenAICompatBackend


def test_openai_backend_builds_multimodal_payload_and_parses_response(monkeypatch):
    captured = {}

    class _Resp:
        status_code = 200

        def raise_for_status(self):
            return None

        def json(self):
            return {
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {"species": "Genus alpha", "confidence": 0.9, "label": "1"}
                            )
                        },
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 120, "completion_tokens": 30},
            }

    class _Session:
        def post(self, url, *, headers, json, timeout):
            captured.update(url=url, headers=headers, json=json, timeout=timeout)
            return _Resp()

    backend = OpenAICompatBackend(
        api_key="test-key",
        base_url="https://127.0.0.1:8443/v1",
        model="step-5",
        max_tokens=16384,
        reasoning_effort="low",
        timeout_sec=90,
    )
    backend._session = _Session()

    result = backend.infer_panel(
        panel_image=Image.new("RGB", (8, 8), "white"),
        caption_text="Genus alpha",
        ocr_labels=["1"],
        system_prompt="Return strict JSON only.",
        user_prompt="Identify the specimen.",
    )

    assert captured["url"] == "https://127.0.0.1:8443/v1/chat/completions"
    assert captured["headers"]["Authorization"] == "Bearer test-key"
    assert captured["json"]["model"] == "step-5"
    assert captured["json"]["max_tokens"] == 16384
    assert captured["json"]["reasoning_effort"] == "low"
    assert captured["json"]["messages"][1]["content"][0]["type"] == "image_url"
    assert result["species"] == "Genus alpha"
    assert result["fallback_used"] is False
    assert result["multimodal_degraded"] is False
    assert backend.total_input_tokens == 120
    assert backend.total_output_tokens == 30


def test_openai_builder_forwards_generation_controls():
    from rlpe.llm_postprocess import build_llm_backend_from_config

    runtime = build_llm_backend_from_config(
        {
            "llm_backend": "openai",
            "llm_api_key": "test-key",
            "llm_base_url": "https://127.0.0.1:8443/v1",
            "llm_model": "step-5",
            "llm_max_output_tokens": 8192,
            "llm_reasoning_effort": "low",
            "llm_timeout_sec": 90,
            "llm_max_concurrent": 4,
        }
    )

    assert runtime.backend_name == "openai"
    assert runtime.backend.model == "step-5"
    assert runtime.backend.max_tokens == 8192
    assert runtime.backend.reasoning_effort == "low"
    assert runtime.backend.timeout_sec == 90
    assert runtime.backend.max_concurrent == 4


def test_openai_builder_uses_step5_env_without_explicit_key(monkeypatch):
    from rlpe.llm_postprocess import build_llm_backend_from_config

    monkeypatch.setenv("STEP5_API_KEY", "env-key")
    runtime = build_llm_backend_from_config(
        {
            "llm_backend": "openai",
            "llm_base_url": "https://127.0.0.1:8443/v1",
            "llm_model": "step-5",
        }
    )

    assert runtime.backend.api_key == "env-key"
