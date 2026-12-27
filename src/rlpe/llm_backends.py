# ruff: noqa: F401

"""Compatibility facade for the focused LLM backend implementation modules."""

from __future__ import annotations

import logging as _logging
import time
from dataclasses import dataclass as _dataclass

import requests

from ._llm_backends import _compat
from ._llm_backends.anthropic_compat import _AnthropicCompatBackend
from ._llm_backends.anthropic_payload import (
    _CACHE_PREFIX_MARKER,
    _looks_like_cache_control_error,
    _split_cache_prefix,
    _strip_cache_control,
)
from ._llm_backends.config import (
    _coerce_bool,
    _coerce_float,
    _coerce_int,
    build_anthropic_compat_backend,
    build_openai_compat_backend,
    resolve_llm_api_key,
    resolve_llm_base_url,
    resolve_llm_model,
)
from ._llm_backends.errors import (
    _API_KEY_PATTERNS,
    FallbackRecommendedError,
    ImageRedactionError,
    LLMAuthenticationError,
    LLMHTTPError,
    LLMNotFoundError,
    LLMRateLimitError,
    _redact_api_keys,
    select_backend_after_4xx,
)
from ._llm_backends.fallback import (
    FallbackAction,
    FallbackCancelled,
    FallbackHandler,
    cli_fallback_prompt,
    normalize_fallback_action,
)
from ._llm_backends.images import _encode_image_anthropic_block, _encode_image_base64
from ._llm_backends.json_tools import (
    _ALLOWED_PANEL_FIELDS,
    _GEO_KEY_WHITELIST,
    _JSON_ARR_RE,
    _JSON_RE,
    _OPEN_NOMEN_CF_AFF_CAP,
    _OPEN_NOMEN_EX_GR_CAP,
    _TRAILING_COMMA_RE,
    _apply_geo_whitelist,
    _apply_open_nomen_discount,
    _json_loads_lenient,
    _last_balanced_json_array,
    _last_balanced_json_object,
    _normalize_panel_dict,
    _unwrap_panels_object,
    _validate_ma_range,
    parse_json_from_text,
)
from ._llm_backends.llamacpp import LlamaCppLLMBackend
from ._llm_backends.network import (
    _PRIVATE_LLM_V4_NETWORKS,
    _PRIVATE_LLM_V6_NETWORKS,
    _validate_llm_host,
)
from ._llm_backends.ollama import OllamaLLMBackend
from ._llm_backends.openai_compat import OpenAICompatBackend
from ._llm_backends.protocol import (
    DEFAULT_DETERMINISTIC_SEED,
    BaseLLMBackend,
    resolve_deterministic_kwargs,
)
from ._llm_backends.transformers import TransformersLLMBackend
from ._llm_caption import (
    DEFAULT_MAX_CHARS,
    DEFAULT_MAX_TOKENS,
    _truncate_caption_for_llm,
)
from .llm_settings import load_llm_settings

logger = _logging.getLogger("rlpe.llm_backends")

# The implementation package resolves these through the ``_compat`` bridge,
# which looks the name up on this facade. Only the underscore-prefixed
# spellings were exported, so every call site on the retry / error path
# raised AttributeError (pre-existing on 945b65e as well).
redact_api_keys = _redact_api_keys
validate_llm_host = _validate_llm_host
anthropic_compat_backend = build_anthropic_compat_backend
openai_compat_backend = build_openai_compat_backend


@_dataclass(slots=True)
class AnthropicCompatBackend(_AnthropicCompatBackend):
    """Public Anthropic-compatible backend kept on the historical import path."""

    data_outbound_policy: str = "api_redacted"

    def _record_attempt(self) -> None:
        # Keep the historical attempt-counter statement on the public facade.
        # The provider core calls this hook once per HTTP attempt.
        with self._lock:
            self.total_calls += 1


for _public_type in (
    BaseLLMBackend,
    FallbackCancelled,
    FallbackHandler,
    FallbackRecommendedError,
    ImageRedactionError,
    LLMAuthenticationError,
    LLMHTTPError,
    LLMNotFoundError,
    LLMRateLimitError,
    LlamaCppLLMBackend,
    OllamaLLMBackend,
    OpenAICompatBackend,
    TransformersLLMBackend,
):
    _public_type.__module__ = __name__
del _public_type
