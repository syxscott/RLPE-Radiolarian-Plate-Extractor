"""Runtime bridges that preserve patches made through the public facade.

Provider modules call these helpers instead of binding facade functions at
import time, so monkeypatch.setattr(rlpe.llm_backends, ...) keeps working.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any


def _facade() -> Any:
    return import_module("rlpe.llm_backends")


def parse_json_from_text(text: str) -> dict[str, Any]:
    return _facade().parse_json_from_text(text)


def redact_api_keys(text: str) -> str:
    return _facade()._redact_api_keys(text)


def validate_llm_host(host: str) -> str:
    return _facade()._validate_llm_host(host)


def select_backend_after_4xx(
    current_backend: str, configured_fallback: str | None, attempts_made: int
) -> str:
    return _facade().select_backend_after_4xx(current_backend, configured_fallback, attempts_made)


def load_llm_settings() -> Any:
    return _facade().load_llm_settings()


def resolve_llm_api_key(extra: dict[str, Any] | None = None) -> str | None:
    return _facade().resolve_llm_api_key(extra)


def resolve_llm_base_url(extra: dict[str, Any] | None = None) -> str:
    return _facade().resolve_llm_base_url(extra)


def resolve_llm_model(extra: dict[str, Any] | None = None) -> str:
    return _facade().resolve_llm_model(extra)


def anthropic_compat_backend(**kwargs: Any) -> Any:
    return _facade().AnthropicCompatBackend(**kwargs)


def openai_compat_backend(**kwargs: Any) -> Any:
    return _facade().OpenAICompatBackend(**kwargs)
