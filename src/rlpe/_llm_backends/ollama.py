"""Ollama Gemma backend adapter."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import requests

from . import _compat
from .images import _encode_image_base64
from .protocol import BaseLLMBackend

logger = logging.getLogger("rlpe.llm_backends")


@dataclass(slots=True)
class OllamaGemmaBackend(BaseLLMBackend):
    model: str
    host: str = "http://127.0.0.1:11434"
    timeout_sec: int = 120
    temperature: float = (
        0.0  # 2026-10-24: deterministic-by-default (see SemanticEngine llm_temperature)
    )
    top_p: float = 0.9
    backend_name: str = "ollama"

    def __post_init__(self) -> None:
        # SSRF guard: reject link-local / unspecified / non-http hosts.
        # See ``_validate_llm_host`` for the policy. The default
        # ``http://127.0.0.1:11434`` passes the check (loopback is
        # always allowed).
        self.host = _compat.validate_llm_host(self.host)

    def infer_panel(
        self,
        panel_image,
        caption_text: str,
        ocr_labels: list[str],
        system_prompt: str,
        user_prompt: str,
    ) -> dict[str, Any]:
        images = []
        if panel_image is not None:
            images.append(_encode_image_base64(panel_image))
        payload = {
            "model": self.model,
            "prompt": user_prompt,
            "system": system_prompt,
            "stream": False,
            "images": images,
            "options": {
                "temperature": self.temperature,
                "top_p": self.top_p,
            },
        }
        try:
            resp = requests.post(
                f"{self.host.rstrip('/')}/api/generate", json=payload, timeout=self.timeout_sec
            )
            resp.raise_for_status()
            data = resp.json()
            text = str(data.get("response", ""))
            parsed = _compat.parse_json_from_text(text)
            parsed["raw_text"] = text
            parsed["fallback_used"] = False
            return parsed
        except Exception as exc:
            return {
                "label": None,
                "species": None,
                "confidence": 0.0,
                "reasoning": f"Ollama inference error: {type(exc).__name__}",
                "fallback_used": True,
                # M11b: redact API keys that may appear in exception text.
                "error": _compat.redact_api_keys(str(exc)),
            }

    def infer_text(self, system_prompt: str, user_prompt: str) -> dict[str, Any]:
        payload = {
            "model": self.model,
            "prompt": user_prompt,
            "system": system_prompt,
            "stream": False,
            "options": {
                "temperature": self.temperature,
                "top_p": self.top_p,
            },
        }
        try:
            resp = requests.post(
                f"{self.host.rstrip('/')}/api/generate", json=payload, timeout=self.timeout_sec
            )
            resp.raise_for_status()
            data = resp.json()
            text = str(data.get("response", ""))
            parsed = _compat.parse_json_from_text(text)
            parsed["raw_text"] = text
            parsed["fallback_used"] = False
            return parsed
        except Exception as exc:
            return {
                "label": None,
                "species": None,
                "confidence": 0.0,
                "reasoning": f"Ollama text inference error: {type(exc).__name__}",
                "fallback_used": True,
                # M11b: redact API keys that may appear in exception text.
                "error": _compat.redact_api_keys(str(exc)),
            }
