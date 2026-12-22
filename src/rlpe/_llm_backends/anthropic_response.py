"""Anthropic response parsing, result shaping, and usage bookkeeping."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

from . import _compat

logger = logging.getLogger("rlpe.llm_backends")


class AnthropicResponseMixin:
    """Parse provider responses and maintain counters/diagnostics."""

    if TYPE_CHECKING:
        _lock: Any
        failed_with_thinking: Any
        model: Any
        total_errors: Any
        errors_by_type: dict[str, Any]
        errors_by_stage: dict[str, Any]

    # --- 2026-12-14 (P2 metering): attempt counters as properties -----
    # ``total_calls`` is the historical (DEPRECATED) name for "HTTP
    # attempts, retries included"; ``total_attempts`` is the honest name
    # for the same number. Both are properties over ONE backing field, so
    # the alias can never drift from the real counter.
    #
    # ``total_successful_calls`` counts the subset of attempts that actually
    # returned a response (and therefore contributed tokens):
    # ``tokens / successful_calls`` is the per-call cost, while ``attempts``
    # is what the provider saw.
    #
    # The getters fall back to 0 through ``getattr`` because several audit
    # fixtures build a backend with ``object.__new__`` and only assign
    # ``total_calls``; a plain attribute would raise AttributeError from
    # inside the retry loop.
    @property
    def total_calls(self) -> int:
        return getattr(self, "_total_attempts", 0)

    @total_calls.setter
    def total_calls(self, value: int) -> None:
        self._total_attempts = value

    @property
    def total_attempts(self) -> int:
        return getattr(self, "_total_attempts", 0)

    @total_attempts.setter
    def total_attempts(self, value: int) -> None:
        self._total_attempts = value

    @property
    def total_successful_calls(self) -> int:
        return getattr(self, "_total_successful_calls", 0)

    @total_successful_calls.setter
    def total_successful_calls(self, value: int) -> None:
        self._total_successful_calls = value

    def _current_stage(self) -> str:
        """Stage label for diagnostics, set by SemanticEngine callers."""
        tl = getattr(self, "_thread_local", None)
        stage = getattr(tl, "stage", None) if tl is not None else None
        return str(stage) if stage else "unspecified"

    def _bump_error_stat(self, error_type: str, count_errors: bool = False) -> None:
        """Record one error in the by-type / by-stage diagnostics dicts."""
        key = str(error_type or "Unknown")
        stage = self._current_stage()
        with self._lock:
            if not hasattr(self, "errors_by_type") or self.errors_by_type is None:
                self.errors_by_type = {}
            if not hasattr(self, "errors_by_stage") or self.errors_by_stage is None:
                self.errors_by_stage = {}
            self.errors_by_type[key] = self.errors_by_type.get(key, 0) + 1
            self.errors_by_stage[stage] = self.errors_by_stage.get(stage, 0) + 1
            if count_errors:
                self.total_errors += 1

    def _extract_text(self, response) -> str:
        for block in response.content:
            if getattr(block, "type", None) == "text":
                return str(getattr(block, "text", ""))
        return ""

    def _response_has_text(self, response) -> bool:
        for block in getattr(response, "content", None) or []:
            if (
                getattr(block, "type", None) == "text"
                and str(getattr(block, "text", "") or "").strip()
            ):
                return True
        return False

    def _extract_thinking(self, response) -> str:
        parts: list[str] = []
        for block in response.content:
            if getattr(block, "type", None) == "thinking":
                parts.append(str(getattr(block, "thinking", "")))
        return "\n".join(parts)

    def _make_result(self, response) -> dict[str, Any]:
        text = self._extract_text(response)
        thinking = self._extract_thinking(response)
        stop_reason = getattr(response, "stop_reason", None)
        if not text.strip() and stop_reason == "max_tokens":
            # 2026-12-20 live-test fix: this is NOT a JSON parse failure. The
            # model spent the whole budget thinking (adaptive-thinking models
            # such as MiniMax-M3.1-Flash). Track it separately so the error
            # rate reflects real parse errors.
            with self._lock:
                self.thinking_truncated_calls = getattr(self, "thinking_truncated_calls", 0) + 1
            try:
                self._bump_error_stat("ThinkingTruncated")
            except Exception:
                pass
            return {
                "label": None,
                "species": None,
                "confidence": 0.0,
                "reasoning": "LLM output exhausted max_tokens inside thinking",
                "error": "ThinkingTruncated",
                "error_type": "ThinkingTruncated",
                "truncated_thinking": True,
                "stop_reason": stop_reason,
                "fallback_used": True,
                "raw_text": "",
                "thinking": thinking,
            }
        try:
            parsed = _compat.parse_json_from_text(text)
        except Exception as exc:
            # Audit M6: route ALL parse failures (with or without
            # thinking) through a single helper so ``total_errors``
            # is bumped exactly once. Previously the
            # ``failed_with_thinking`` branch bumped both counters and
            # the no-thinking path bumped neither, leaving the
            # ``total_errors`` rate meaningless for "API OK, model
            # returned garbage" failures.
            has_thinking = bool(thinking and thinking.strip())
            try:
                self._record_parse_failure(thinking=thinking, has_thinking=has_thinking)
            except Exception:
                # Counter bookkeeping must never break the result path.
                pass
            # Audit M14: the previous code embedded ``str(exc)`` and
            # ``type(exc).__name__`` into ``reasoning`` and ``error``
            # without redacting API keys. Although the
            # ``parse_json_from_text`` exception text doesn't itself
            # contain keys, future error paths (e.g. SDK parse errors
            # when streaming) may surface a leaked key. Redact
            # defensively before writing into the result dict so the
            # key never lands in ``matches.jsonl`` or the Web UI.
            safe_exc = _compat.redact_api_keys(str(exc))
            # Set `error` / `error_type` so downstream code (e.g.
            # apply_gemma_to_matches) can propagate it to match.metadata
            # and the FallbackHandler popup shows the real reason.
            return {
                "label": None,
                "species": None,
                "confidence": 0.0,
                "reasoning": f"LLM JSON parse error: {type(exc).__name__}: {safe_exc}",
                "fallback_used": True,
                "error": f"{type(exc).__name__}: {safe_exc}",
                "error_type": "JSONParseError",
                "raw_text": text,
                "thinking": thinking,
            }
        parsed["raw_text"] = text
        parsed["thinking"] = thinking
        parsed["fallback_used"] = False
        if stop_reason is not None:
            parsed["stop_reason"] = stop_reason
        parsed["request_id"] = getattr(response, "id", None)
        parsed["model_version"] = getattr(response, "model", self.model)
        usage = getattr(response, "usage", None)
        if usage:
            in_t = int(getattr(usage, "input_tokens", 0) or 0)
            out_t = int(getattr(usage, "output_tokens", 0) or 0)
            usage_dict: dict[str, Any] = {
                "input_tokens": in_t,
                "output_tokens": out_t,
            }
            # 2026-12-19 (P1): forward cache accounting so the hit rate is
            # measurable. Only emit the keys when non-zero so existing
            # exact-dict assertions on the two-token shape keep passing.
            for _ck in ("cache_read_input_tokens", "cache_creation_input_tokens"):
                _cv = getattr(usage, _ck, None)
                if _cv:
                    usage_dict[_ck] = int(_cv)
            parsed["usage"] = usage_dict
        return parsed

    def _make_error_result(self, exc: Exception) -> dict[str, Any]:
        # Security: ``str(exc)`` from the Anthropic SDK can include the
        # raw API key in the body of 401/403 messages (e.g. "API key not
        # valid: sk-ant-...redacted"). We strip common key prefixes before
        # the message lands in ``match.metadata["gemma_error"]`` and gets
        # written to matches.jsonl where the user can inspect it.
        raw_exc = str(exc)
        safe_exc = _compat.redact_api_keys(raw_exc)
        # 2026-12-20 (A1): attribute API-level failures by exception class
        # (and stage) so the sidecar can explain non-localized errors.
        try:
            self._bump_error_stat(type(exc).__name__)
        except Exception:
            pass
        return {
            "label": None,
            "species": None,
            "confidence": 0.0,
            "reasoning": f"LLM API error: {type(exc).__name__}: {safe_exc}",
            "fallback_used": True,
            "error": safe_exc,
            "error_type": type(exc).__name__,
        }

    def _local_only_noop(self, reason: str) -> dict[str, Any]:
        """Deterministic no-op result used in local_only mode.

        The shape matches ``_make_error_result`` so the caller's
        fallback handler is triggered with a uniform error type.
        The caller (``apply_gemma_to_matches``) sees
        ``fallback_used=True`` and ``confidence=0.0`` and keeps the
        rule-based prediction. No network IO is attempted.
        """
        return {
            "label": None,
            "species": None,
            "confidence": 0.0,
            "reasoning": f"local_only policy: {reason}",
            "fallback_used": True,
            "error": reason,
            "error_type": "LocalOnlyPolicy",
        }

    def record_failed_with_thinking(self, thinking_text: str | None = None) -> None:
        """Phase 61 Plan 4 (Bug 4.8): bump the failed-with-thinking
        counter AND the total_errors counter. The two are tracked
        independently so a dashboard can show
        ``failed_with_thinking / total_calls`` as a model-quality KPI.

        ``thinking_text`` is optional — present for future use (e.g. to
        extract token counts) but not required today.

        Audit M6: delegates to ``_record_parse_failure`` so the
        ``total_errors`` bump is centralised and never double-counted
        with the caller's own bookkeeping.
        """
        self._record_parse_failure(
            thinking=thinking_text, has_thinking=bool(thinking_text and thinking_text.strip())
        )

    def _record_parse_failure(
        self, *, thinking: str | None = None, has_thinking: bool | None = None
    ) -> None:
        """Audit M6: single source of truth for JSON parse failure
        bookkeeping. Bumps ``total_errors`` exactly once, and bumps
        ``failed_with_thinking`` only when ``has_thinking`` is True.
        Both counters are guarded by ``self._lock`` so concurrent
        threads see consistent values.

        ``thinking`` is the raw text (kept for future token-count
        extraction). ``has_thinking`` defaults to ``bool(thinking and
        thinking.strip())`` if not provided explicitly.
        """
        if has_thinking is None:
            has_thinking = bool(thinking and thinking.strip())
        with self._lock:
            self.total_errors += 1
            if has_thinking:
                self.failed_with_thinking += 1
        # 2026-12-20 (A1): attribute the parse failure in the structured
        # diagnostics (by type + current stage).
        try:
            self._bump_error_stat("JSONParseError")
        except Exception:
            pass
        logger.debug(
            "LLM: JSON parse failure (has_thinking=%s, failed_with_thinking=%d, total_errors=%d)",
            has_thinking,
            self.failed_with_thinking,
            self.total_errors,
        )
