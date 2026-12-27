"""OpenAI-compatible chat-completions backend (Step-5 and similar APIs)."""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass
from typing import Any

import requests

from . import _compat
from .images import _encode_image_base64
from .protocol import BaseLLMBackend

logger = logging.getLogger("rlpe.llm_backends")


@dataclass(slots=True)
class OpenAICompatBackend(BaseLLMBackend):
    api_key: str
    base_url: str = ""
    model: str = ""
    max_tokens: int = 16384
    reasoning_effort: str | None = None
    timeout_sec: int = 120
    temperature: float = 0.0
    top_p: float = 0.9
    max_retries: int = 3
    max_concurrent: int = 4
    backend_name: str = "openai"

    def __post_init__(self) -> None:
        if not self.api_key:
            raise ValueError("OpenAI-compatible backend requires an API key")
        if not self.base_url:
            raise ValueError("OpenAI-compatible backend requires a base URL")
        if not self.model:
            raise ValueError("OpenAI-compatible backend requires a model name")
        self.base_url = _compat.validate_llm_host(self.base_url).rstrip("/")
        if int(self.max_concurrent) < 1:
            raise ValueError("max_concurrent must be >= 1")
        BaseLLMBackend.__init__(self)
        self._sem = threading.Semaphore(self.max_concurrent)
        self._lock = threading.Lock()
        self.total_calls = 0
        self.total_errors = 0
        self.total_input_tokens = 0
        self.total_output_tokens = 0

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

    @staticmethod
    def _image_block(image) -> dict[str, Any]:
        return {
            "type": "image_url",
            "image_url": {"url": "data:image/png;base64," + _encode_image_base64(image)},
        }

    def _chat_completion(
        self,
        panel_image,
        system_prompt: str,
        user_prompt: str,
        extra_image=None,
    ) -> str:
        content: list[dict[str, Any]] = []
        if panel_image is not None:
            content.append(self._image_block(panel_image))
        if extra_image is not None:
            content.append(self._image_block(extra_image))
        content.append({"type": "text", "text": user_prompt})
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": content},
            ],
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "stream": False,
        }
        if self.reasoning_effort:
            payload["reasoning_effort"] = self.reasoning_effort

        url = self.base_url + "/chat/completions"
        attempts = max(0, int(self.max_retries)) + 1
        with self._sem:
            for attempt in range(attempts):
                with self._lock:
                    self.total_calls += 1
                try:
                    response = self._session.post(
                        url,
                        headers=self._headers(),
                        json=payload,
                        timeout=self.timeout_sec,
                    )
                    if response.status_code == 429 or response.status_code >= 500:
                        if attempt + 1 < attempts:
                            time.sleep(min(10.0, 1.0 * (2**attempt)))
                            continue
                    response.raise_for_status()
                    data = response.json()
                    usage = data.get("usage") or {}
                    with self._lock:
                        self.total_input_tokens += int(usage.get("prompt_tokens", 0) or 0)
                        self.total_output_tokens += int(usage.get("completion_tokens", 0) or 0)
                    return self._extract_content(data)
                except requests.RequestException as exc:
                    with self._lock:
                        self.total_errors += 1
                    if attempt + 1 >= attempts:
                        raise
                    logger.warning(
                        "OpenAI-compatible request failed (%s); retrying %d/%d",
                        type(exc).__name__,
                        attempt + 1,
                        attempts,
                    )
                    time.sleep(min(10.0, 1.0 * (2**attempt)))
        raise RuntimeError("OpenAI-compatible request failed")

    @staticmethod
    def _extract_content(data: dict[str, Any]) -> str:
        choices = data.get("choices") or []
        if not choices:
            raise ValueError("OpenAI-compatible response has no choices")
        content = (choices[0].get("message") or {}).get("content")
        if isinstance(content, list):
            return "".join(
                str(part.get("text", "")) for part in content if isinstance(part, dict)
            )
        return str(content or "")

    def infer_panel(
        self,
        panel_image,
        caption_text: str,
        ocr_labels: list[str],
        system_prompt: str,
        user_prompt: str,
        extra_image=None,
    ) -> dict[str, Any]:
        try:
            text = self._chat_completion(
                panel_image,
                system_prompt,
                user_prompt,
                extra_image=extra_image,
            )
            parsed = _compat.parse_json_from_text(text)
            parsed["raw_text"] = text
            parsed["fallback_used"] = False
            parsed["multimodal_degraded"] = False
            return parsed
        except Exception as exc:
            return {
                "label": None,
                "species": None,
                "confidence": 0.0,
                "reasoning": f"OpenAI-compatible inference error: {type(exc).__name__}",
                "fallback_used": True,
                "error": _compat.redact_api_keys(str(exc)),
            }

    def infer_text(self, system_prompt: str, user_prompt: str) -> dict[str, Any]:
        try:
            text = self._chat_completion(None, system_prompt, user_prompt)
            parsed = _compat.parse_json_from_text(text)
            parsed["raw_text"] = text
            parsed["fallback_used"] = False
            parsed["multimodal_degraded"] = False
            return parsed
        except Exception as exc:
            return {
                "label": None,
                "species": None,
                "confidence": 0.0,
                "reasoning": f"OpenAI-compatible text inference error: {type(exc).__name__}",
                "fallback_used": True,
                "error": _compat.redact_api_keys(str(exc)),
            }
