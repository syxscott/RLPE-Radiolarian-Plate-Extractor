"""LLM configuration resolution and Anthropic-compatible backend construction."""

from __future__ import annotations

import logging
import os
from typing import TYPE_CHECKING, Any

from . import _compat

if TYPE_CHECKING:
    from ..llm_backends import AnthropicCompatBackend

logger = logging.getLogger("rlpe.llm_backends")


def resolve_llm_api_key(extra: dict[str, Any] | None = None) -> str | None:
    """Single source of truth for LLM API-key resolution (F17).

    Priority order (per-run explicit > persisted settings > env):

      1. ``extra["llm_api_key"]`` (GUI Settings field / CLI config);
         legacy ``extra["MiniMax_api_key"]`` still honoured;
      2. the persisted settings file ``~/.rlpe/llm_api.json`` (shared
         by the Web settings tab and the desktop GUI);
      3. ``ANTHROPIC_API_KEY`` environment (the project's documented
         .env key; legacy ``MiniMax_API_KEY`` / ``MINIMAX_API_KEY``
         remain as read-only fallbacks for existing deployments).

    ``RadiolarianPipeline`` injects the same fallback into
    ``extra["llm_api_key"]`` before building the backend (pipeline.py),
    so callers that resolve the key BEFORE the pipeline exists (the GUI
    worker's outbound-policy resolution) must agree or they silently
    disable the LLM (BUG-4, audit 2026-09-04).
    """
    extra = extra or {}
    key = (
        extra.get("llm_api_key")
        or extra.get("MiniMax_api_key")  # legacy config key (F17 compat)
        or _compat.load_llm_settings().api_key
        or os.environ.get("ANTHROPIC_API_KEY")
        or os.environ.get("MiniMax_API_KEY")  # legacy env fallback
        or os.environ.get("MINIMAX_API_KEY")  # legacy env fallback
    )
    return str(key) if key else None


def resolve_llm_base_url(extra: dict[str, Any] | None = None) -> str:
    """Resolve the Anthropic-compatible endpoint (F17 chain:
    extra > saved settings > env; legacy keys/envs honoured)."""
    extra = extra or {}
    url = (
        str(extra.get("llm_base_url") or "").strip()
        or str(extra.get("MiniMax_endpoint") or "").strip()  # legacy key
        or _compat.load_llm_settings().base_url
        or os.environ.get("ANTHROPIC_BASE_URL", "").strip()
        or os.environ.get("MiniMax_BASE_URL", "").strip()  # legacy env
    )
    return url


def resolve_llm_model(extra: dict[str, Any] | None = None) -> str:
    """Resolve the model name (F17 chain: extra > saved settings > env;
    legacy keys/envs honoured; NO hard-coded vendor default)."""
    extra = extra or {}
    model = (
        str(extra.get("llm_model") or "").strip()
        or str(extra.get("MiniMax_model") or "").strip()  # legacy key
        or _compat.load_llm_settings().model
        or os.environ.get("ANTHROPIC_MODEL", "").strip()
        or os.environ.get("MiniMax_MODEL", "").strip()  # legacy env
    )
    return model


def build_anthropic_compat_backend(extra: dict[str, Any]) -> AnthropicCompatBackend:
    """Build an AnthropicCompatBackend from ``extra`` config, the saved
    settings file and env vars (F17 resolution chain).

    Sources per field, in priority order:
      - api_key:  ``extra["llm_api_key"]`` → legacy ``MiniMax_api_key``
                  → ``~/.rlpe/llm_api.json`` → env ``ANTHROPIC_API_KEY``
                  → legacy env ``MiniMax_API_KEY``/``MINIMAX_API_KEY``
      - base_url: ``extra["llm_base_url"]`` → legacy ``MiniMax_endpoint``
                  → saved settings → env ``ANTHROPIC_BASE_URL`` → legacy
                  env ``MiniMax_BASE_URL``
      - model:    ``extra["llm_model"]`` → legacy ``MiniMax_model`` →
                  saved settings → env ``ANTHROPIC_MODEL`` → legacy env
                  ``MiniMax_MODEL``
    """
    # The data_outbound_policy gates whether we need an API key at all:
    #   * api_full / api_redacted -> need a key
    #   * local_only              -> key is optional; the backend will
    #                                short-circuit every outbound call
    policy = str(extra.get("data_outbound_policy", "api_redacted"))
    # BUG-4 (audit 2026-09-04): key resolution lives in the shared
    # ``resolve_llm_api_key`` helper so this builder, the pipeline
    # heuristic and the GUI worker's policy resolver can never drift
    # apart again.
    api_key = _compat.resolve_llm_api_key(extra)
    if not api_key and policy != "local_only":
        raise ValueError(
            "api_key not set. Provide one via:\n"
            "  - the API settings (Web settings tab / desktop GUI; persisted\n"
            "    to ~/.rlpe/llm_api.json)\n"
            "  - PipelineConfig.extra['llm_api_key']\n"
            "  - environment variable ANTHROPIC_API_KEY (legacy\n"
            "    MiniMax_API_KEY / MINIMAX_API_KEY still honoured)\n"
            "  - .env file (see .env.example)\n"
            "Or set data_outbound_policy=local_only to run without the API."
        )
    base_url = _compat.resolve_llm_base_url(extra)
    model = _compat.resolve_llm_model(extra)
    return _compat.anthropic_compat_backend(
        api_key=api_key or "",
        base_url=base_url,
        model=model,
        data_outbound_policy=policy,
        max_output_tokens=_coerce_int(
            extra.get("llm_max_output_tokens"), default=2048, name="llm_max_output_tokens"
        ),
        adaptive_max_tokens=_coerce_int(
            extra.get("llm_adaptive_thinking_max_tokens"),
            default=16384,
            name="llm_adaptive_thinking_max_tokens",
        ),
        thinking_budget_tokens=_coerce_int(
            extra.get("llm_thinking_budget_tokens"),
            default=1024,
            name="llm_thinking_budget_tokens",
        ),
        # Phase 54 audit: H4 — the dataclass field default
        # (``enable_thinking: bool = False`` at line 587) and the env
        # builder previously disagreed. The dataclass says "default
        # OFF to avoid surprise API cost"; the builder said
        # ``default=True`` for the same key, so any user who
        # instantiated the backend through the config builder (the
        # common path used by CLI and Web) was running with thinking
        # ON, paying ≥1024 thinking tokens per panel call. Align the
        # builder to the dataclass default.
        enable_thinking=_coerce_bool(extra.get("llm_enable_thinking"), default=False),
        timeout_sec=_coerce_int(extra.get("llm_timeout_sec"), default=120, name="llm_timeout_sec"),
        temperature=_coerce_float(
            extra.get("llm_sampling_temperature"), default=0.1, name="llm_sampling_temperature"
        ),
        top_p=_coerce_float(
            extra.get("llm_sampling_top_p"), default=0.9, name="llm_sampling_top_p"
        ),
        max_retries=_coerce_int(extra.get("llm_max_retries"), default=3, name="llm_max_retries"),
        max_concurrent=_coerce_int(
            extra.get("llm_max_concurrent"), default=8, name="llm_max_concurrent"
        ),
        # 2026-12-19 (P1): provider prompt caching (cache_control).
        prompt_caching=_coerce_bool(extra.get("llm_prompt_caching"), default=True),
    )


def build_openai_compat_backend(extra: dict[str, Any]) -> Any:
    """Build an OpenAI-compatible backend from the shared LLM settings."""
    api_key = (
        extra.get("llm_api_key")
        or _compat.load_llm_settings().api_key
        or os.environ.get("OPENAI_API_KEY")
        or os.environ.get("STEP5_API_KEY")
        or _compat.resolve_llm_api_key(extra)
    )
    base_url = _compat.resolve_llm_base_url(extra)
    model = _compat.resolve_llm_model(extra)
    if not api_key:
        raise ValueError("OpenAI-compatible backend requires llm_api_key")
    if not base_url:
        raise ValueError("OpenAI-compatible backend requires llm_base_url")
    if not model:
        raise ValueError("OpenAI-compatible backend requires llm_model")
    return _compat.openai_compat_backend(
        api_key=api_key,
        base_url=base_url,
        model=model,
        max_tokens=_coerce_int(
            extra.get("llm_max_output_tokens"), default=16384, name="llm_max_output_tokens"
        ),
        reasoning_effort=extra.get("llm_reasoning_effort"),
        timeout_sec=_coerce_int(extra.get("llm_timeout_sec"), default=120, name="llm_timeout_sec"),
        temperature=_coerce_float(
            extra.get("gemma_temperature"), default=0.0, name="gemma_temperature"
        ),
        top_p=_coerce_float(extra.get("gemma_top_p"), default=0.9, name="gemma_top_p"),
        max_retries=_coerce_int(extra.get("llm_max_retries"), default=3, name="llm_max_retries"),
        max_concurrent=_coerce_int(
            extra.get("llm_max_concurrent"), default=4, name="llm_max_concurrent"
        ),
    )


def _coerce_int(value: Any, *, default: int, name: str) -> int:
    """Coerce ``value`` to int with a safe fallback. A non-numeric string
    or None falls back to ``default`` and logs at DEBUG (not WARNING — these
    are common config typos, not operator errors).
    """
    if value is None or value == "":
        return default
    try:
        return int(value)
    except (TypeError, ValueError):
        logger.debug("LLM config: %s=%r is not an int; using default %d", name, value, default)
        return default


def _coerce_float(value: Any, *, default: float, name: str) -> float:
    if value is None or value == "":
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        logger.debug("LLM config: %s=%r is not a float; using default %f", name, value, default)
        return default


def _coerce_bool(value: Any, *, default: bool) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        # Phase 55 audit HIGH-2 fix: the previous guard only recognised
        # ('true', '1', 'yes', 'on') as True, but user config often uses
        # 'false', '0', 'no', 'off' to explicitly disable a feature.
        # Without this fix, _coerce_bool('off') → bool('off') → True,
        # silently enabling the very feature the user tried to disable.
        if lowered in ("true", "1", "yes", "on"):
            return True
        if lowered in ("false", "0", "no", "off", ""):
            return False
        # Unknown string — fall through to treating it as truthy.
        # NOTE: the old behaviour for unknown strings was False (the
        # membership check returned False), so a typo like 'enaable'
        # would have silently disabled the feature. The new behaviour
        # (bool(value)=True for non-empty strings) enables it, which is
        # a safer default for a feature flag. Callers that need a
        # strict unknown-string policy should pass a default explicitly.
        return bool(value)
    return bool(value)
