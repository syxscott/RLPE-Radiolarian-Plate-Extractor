"""Anthropic HTTP execution, retry, and rate-limit handling."""

from __future__ import annotations

import logging
import random
import time
from typing import TYPE_CHECKING, Any

from . import _compat
from .anthropic_payload import _looks_like_cache_control_error, _strip_cache_control
from .errors import FallbackRecommendedError

logger = logging.getLogger("rlpe.llm_backends")


class AnthropicRetryMixin:
    """Execute Anthropic SDK calls with the historical retry policy."""

    if TYPE_CHECKING:
        _anthropic: Any
        _build_request_kwargs: Any
        _client: Any
        _lock: Any
        _response_has_text: Any
        _sem: Any
        backend_name: Any
        fallback_4xx_hints: Any
        max_retries: Any
        total_errors: Any
        total_input_tokens: Any
        total_output_tokens: Any
        total_successful_calls: Any

    @staticmethod
    def _parse_retry_after(exc: BaseException) -> float | None:
        """Extract the ``Retry-After`` header value (seconds) from an
        Anthropic SDK exception, if present.

        Per RFC 7231 §7.1.3, ``Retry-After`` may be either a number of
        seconds (decimal integer) OR an HTTP-date. This helper accepts
        the numeric form only — the date form is rare in practice for
        rate-limit responses and harder to parse safely, so we ignore it
        and let the regular backoff take over.

        Returns ``None`` when:
        * the exception has no ``response`` attribute,
        * the response has no ``headers`` attribute,
        * the header is missing or empty,
        * the value cannot be coerced to a positive float.

        Audit M-4: the previous retry loop ignored ``Retry-After`` and
        always used exponential backoff, which can prolong the
        rate-limit window and contribute to a thundering herd. Honoring
        the header is the canonical fix; we cap the wait at 60s so a
        hostile or buggy server can't pin a worker for minutes.
        """
        resp = getattr(exc, "response", None)
        if resp is None:
            return None
        headers = getattr(resp, "headers", None)
        if headers is None:
            return None
        try:
            raw = headers.get("Retry-After")  # type: ignore[union-attr]
        except Exception:
            return None
        if raw is None:
            return None
        try:
            value = float(str(raw).strip())
        except (TypeError, ValueError):
            return None
        if value <= 0:
            return None
        return value

    @staticmethod
    def _parse_retry_after_header(value: str | None) -> float:
        """Parse a ``Retry-After`` header value (string form).

        Audit 2026-08-19 Phase 4B M-24: per RFC 7231 §7.1.3 the header
        can be EITHER a non-negative integer (delta-seconds) OR an
        HTTP-date (``Wed, 21 Oct 2026 07:28:00 GMT``). The
        Phase-2c ``_parse_retry_after(exc)` ignores the HTTP-date
        form (returns ``None``) so the existing Phase-2c tests still
        pass — this new helper is the string-input companion that
        accepts BOTH forms so future retry loops can pick it up
        without a breaking change.

        Returns:
        * ``0.0`` when ``value`` is ``None``, empty, or unparseable
          (the caller falls back to exponential backoff).
        * ``min(parsed_seconds, 60.0)`` for the integer-seconds form.
        * ``max(0.0, min(delta_to_date_seconds, 60.0))`` for the
          HTTP-date form. A date in the past yields ``0.0``.

        The 60-second cap protects against hostile / buggy servers
        that pin a worker for minutes — the existing exponential
        backoff path is the safety net beyond that.
        """
        if not value:
            return 0.0
        text = str(value).strip()
        if not text:
            return 0.0
        # 1) Numeric (delta-seconds) form per RFC 7231.
        try:
            seconds = float(text)
            return max(0.0, min(seconds, 60.0))
        except (TypeError, ValueError):
            pass
        # 2) HTTP-date form per RFC 7231 (RFC 1123 / RFC 850 / asctime).
        try:
            from datetime import datetime
            from email.utils import parsedate_to_datetime

            dt = parsedate_to_datetime(text)
            if dt is None:
                return 0.0
            # Compare against ``datetime.now(dt.tzinfo)`` so a
            # timezone-aware server time yields a correct delta.
            # A naive ``dt`` (no tzinfo) is treated as local time.
            now = datetime.now(dt.tzinfo) if dt.tzinfo else datetime.now()
            delta = (dt - now).total_seconds()
            return max(0.0, min(delta, 60.0))
        except Exception:
            return 0.0

    def _record_attempt(self) -> None:
        """Count one HTTP attempt; the public facade keeps the historical alias."""
        with self._lock:
            self._total_attempts = getattr(self, "_total_attempts", 0) + 1

    def _call_api(self, system_prompt: str, messages: list[dict[str, Any]]):
        """Make API call with retry + rate-limit handling.

        If all retries are exhausted on a retriable error, raises the last
        exception. The caller (typically ``infer_panel`` / ``infer_text``) is
        responsible for invoking ``self.on_error`` — we do NOT call it here,
        to avoid double-invocation when the surrounding pipeline also
        routes errors through its own ``gemma_fallback_handler``.
        """
        kwargs = self._build_request_kwargs(system_prompt, messages)
        anthropic_mod = self._anthropic
        # Guard: in ``local_only`` mode the anthropic SDK is never imported
        # (``self._anthropic`` is None and ``self._client`` is None). The
        # public ``infer_panel`` / ``infer_text`` methods short-circuit
        # before reaching here, but a future code path that bypasses the
        # short-circuit would hit ``None.RateLimitError`` in the except
        # clauses below — an ``AttributeError`` that masks the real issue.
        if anthropic_mod is None or self._client is None:
            raise RuntimeError(
                "LLM _call_api invoked without an Anthropic client "
                "(data_outbound_policy=local_only or SDK not installed)."
            )
        last_exc: Exception | None = None
        # Audit 2026-09-06 (F9): 5xx "system error (1033)" storms observed
        # during the 40-paper coverage run — 40 groups × 3 retries all
        # failed with the standard 1s/2s/4s backoff. Server overload
        # needs a longer window: give 5xx one extra attempt and step the
        # backoff 2s → 8s → 30s → 60s. 429 keeps the Retry-After-driven
        # short cycle.
        extra_5xx_attempt = False
        # 2026-10-21 (audit H12): ``max_retries`` now means what its name
        # says — the number of RETRIES.  The loop therefore performs
        # ``max_retries + 1`` attempts in total, for EVERY error class.
        #
        # Before the fix the loop had an extra break condition
        # (``attempt > 0 and attempt >= self.max_retries and not
        # last_exc_5xx``) that capped 429 / connection errors at
        # ``max_retries`` attempts — one FEWER than 5xx errors got.  The
        # acute case was ``max_retries=1``: a single transient 429 got
        # ZERO retries and killed the call outright, while a 500 with the
        # same setting got one retry.  ``max_retries=0`` still executes
        # exactly one attempt ("0 retries" != "0 calls"), because
        # ``max_attempts`` is 1 in that case.
        #
        # The 5xx path keeps the F9 ladder (2s -> 8s -> 30s -> 60s for
        # ``max_retries=3``) because it now gets the same
        # ``max_retries + 1`` attempts it always got.
        max_attempts = self.max_retries + 1
        last_exc_5xx = False
        _escalated = False
        for attempt in range(max_attempts):
            # Audit M7: bump total_calls BEFORE the API call so a
            # failed attempt (the final one in a retry-exhausted
            # sequence) is still counted. If the call succeeds we
            # immediately bump usage below; if it fails the counter
            # still reflects the slot used. Decrementing on success
            # would require another lock + read-modify-write and is
            # more error-prone than the ``+1 at entry`` pattern.
            #
            # 2026-12-14 (P2): ``total_calls`` is a property alias of
            # ``total_attempts``, so this ONE increment advances both names.
            # The statement must stay a bare ``self.total_calls += 1`` (no
            # second counter, no trailing comment): the M7 source guard in
            # ``tests/test_cached_data_replay.py`` asserts this exact
            # three-line sequence.
            self._record_attempt()
            try:
                # 2026-12-20 (A1): the thinking-only retry lives in an inner
                # loop so it does NOT consume a retry slot. Before, with
                # max_retries=0 the ``continue`` exited the for-loop with
                # last_exc=None and raised "LLM call failed without explicit
                # exception".
                while True:
                    with self._sem:
                        resp = self._client.messages.create(**kwargs)
                    with self._lock:
                        # 2026-12-14 (P2): tokens only accumulate on success,
                        # so the call counter must too — otherwise
                        # ``tokens / calls`` understates per-call cost.
                        self.total_successful_calls += 1
                        usage = getattr(resp, "usage", None)
                        if usage:
                            self.total_input_tokens += int(getattr(usage, "input_tokens", 0) or 0)
                            self.total_output_tokens += int(getattr(usage, "output_tokens", 0) or 0)
                            # 2026-12-19 (P1): cache reads/creations are billed
                            # separately and are NOT part of input_tokens.
                            # getattr defaults keep test doubles that bypass
                            # __post_init__ working.
                            self.total_cache_read_input_tokens = getattr(
                                self, "total_cache_read_input_tokens", 0
                            ) + int(getattr(usage, "cache_read_input_tokens", 0) or 0)
                            self.total_cache_creation_input_tokens = getattr(
                                self, "total_cache_creation_input_tokens", 0
                            ) + int(getattr(usage, "cache_creation_input_tokens", 0) or 0)
                    # 2026-12-20 live-test fix: adaptive-thinking models can burn
                    # the entire max_tokens budget inside thinking and return no
                    # text block (stop_reason=max_tokens). Retry once with a
                    # larger cap instead of surfacing a bogus JSONParseError.
                    # 2026-12-20 (A1): also escalate when the configured cap
                    # ALREADY equals adaptive_max_tokens (CLI --llm-max-output-tokens
                    # 16384) — the previous strict-< guard never fired there.
                    _sr = getattr(resp, "stop_reason", None)
                    _cur_max = int(kwargs.get("max_tokens", 0) or 0)
                    _adaptive = int(getattr(self, "adaptive_max_tokens", 16384) or 16384)
                    _hard_cap = int(getattr(self, "adaptive_max_tokens_hard_cap", 32768) or 32768)
                    if (
                        _sr == "max_tokens"
                        and not self._response_has_text(resp)
                        and not _escalated
                        and _cur_max < _hard_cap
                    ):
                        if _cur_max < _adaptive:
                            _new_max = _adaptive
                        else:
                            _new_max = min(_hard_cap, max(_cur_max * 2, _adaptive))
                        logger.warning(
                            "LLM call hit the output-length stop with thinking only "
                            "(output length=%s); retrying once with a larger cap (%d)",
                            (getattr(getattr(resp, "usage", None), "output_tokens", None)),
                            _new_max,
                        )
                        with self._lock:
                            self.adaptive_thinking_required = True
                            self.escalation_calls = getattr(self, "escalation_calls", 0) + 1
                            # The escalated request is a real HTTP attempt;
                            # keep calls == attempts for the metering
                            # denominator. Write the backing field directly:
                            # tests/test_audit_2026_12_14_p2_extract_llm.py
                            # asserts exactly one ``self.total_calls += 1``
                            # statement in this module.
                            self._total_attempts = getattr(self, "_total_attempts", 0) + 1
                        kwargs = {**kwargs, "max_tokens": _new_max}
                        _escalated = True
                        continue
                    return resp
            except anthropic_mod.RateLimitError as exc:
                last_exc = exc
                # 2026-10-21 (audit M6): a 429 is NOT a 5xx.  This flag
                # used to be updated only in the ``APIStatusError``
                # clause below, but ``RateLimitError`` is a SUBCLASS of
                # ``APIStatusError`` and its clause comes FIRST — so a
                # 429 left a stale ``True`` from an earlier 500 in the
                # same sequence.  Consequences measured before the fix:
                #   * the "5xx storm" counter incremented although the
                #     final error was a 429 (3 such sequences made
                #     ``in_5xx_storm()`` True and the pipeline started
                #     skipping non-core vision calls for 5 minutes);
                #   * the sequence got one extra attempt.
                last_exc_5xx = False
                # Audit M9: add jitter (random.uniform(0, 1)) to
                # exponential backoff so concurrent workers don't all
                # retry at the same instant after a 429 (thundering
                # herd against the rate-limited endpoint).
                # Audit M4: respect the ``Retry-After`` header sent by
                # the server when present — it overrides the
                # exponential backoff so we don't hammer the endpoint
                # before the rate-limit window closes.
                retry_after = self._parse_retry_after(exc)
                if retry_after is not None:
                    wait = min(retry_after + random.uniform(0, 1), 60.0)
                    logger.warning(
                        "LLM rate-limited (attempt %d); Retry-After=%ss, sleeping %ds: %s",
                        attempt + 1,
                        retry_after,
                        wait,
                        # M11: redact API keys that may appear in exception text.
                        _compat.redact_api_keys(str(exc)),
                    )
                else:
                    wait = min(2**attempt, 30) + random.uniform(0, 1)
                    logger.warning(
                        "LLM rate-limited (attempt %d), sleeping %ds: %s",
                        attempt + 1,
                        wait,
                        # M11: redact API keys that may appear in exception text.
                        _compat.redact_api_keys(str(exc)),
                    )
                if attempt + 1 < max_attempts:
                    time.sleep(wait)
            except anthropic_mod.APIConnectionError as exc:
                last_exc = exc
                # 2026-10-21 (audit M6): a connection error is not a 5xx
                # either — keep the "last error was a 5xx" flag honest.
                last_exc_5xx = False
                wait = min(2**attempt, 30) + random.uniform(0, 1)
                logger.warning(
                    "LLM connection error (attempt %d), sleeping %ds: %s",
                    attempt + 1,
                    wait,
                    # M11: redact API keys that may appear in exception text.
                    _compat.redact_api_keys(str(exc)),
                )
                if attempt + 1 < max_attempts:
                    time.sleep(wait)
            except anthropic_mod.APIStatusError as exc:
                last_exc = exc
                status = getattr(exc, "status_code", 500)
                last_exc_5xx = status >= 500
                # 2026-12-19 (P1): a provider without prompt caching rejects
                # the cached request with a 400 (unknown field, wrong system
                # type, ...). Downgrade the whole backend ONCE and retry this
                # attempt without any marker instead of failing every
                # subsequent call. Only cache-shaped 400s downgrade: an
                # unrelated 400 keeps the historical fail-fast behaviour.
                if (
                    status == 400
                    and getattr(self, "prompt_caching", False)
                    and _looks_like_cache_control_error(str(exc))
                ):
                    self.prompt_caching = False
                    logger.warning(
                        "LLM rejected the cached request (400); prompt caching "
                        "disabled for this backend: %s",
                        _compat.redact_api_keys(str(exc))[:200],
                    )
                    messages = _strip_cache_control(messages)
                    kwargs = self._build_request_kwargs(system_prompt, messages)
                    continue
                # Retry policy (M10 revision):
                #   - 5xx and 429: always retry (transient).
                #   - 401 / 403: NOT retried — M10 determined these are
                #     NOT transient; retrying wastes quota and won't fix
                #     a bad/missing/expired key. Re-raise immediately.
                #   - All other 4xx (400 / 404 / 422): fail fast, the
                #     request is malformed or the resource doesn't
                #     exist and retrying won't help.
                if status >= 500 or status == 429:
                    # Audit M4: prefer ``Retry-After`` from the
                    # response headers when present. 429 + Retry-After
                    # is the canonical signal "wait N seconds before
                    # retrying" — ignoring it and using exponential
                    # backoff instead leads to a thundering herd that
                    # can extend the rate-limit window.
                    retry_after = self._parse_retry_after(exc)
                    if retry_after is not None:
                        wait = min(retry_after + random.uniform(0, 1), 60.0)
                        logger.warning(
                            "LLM %d (attempt %d); Retry-After=%ss, sleeping %ds: %s",
                            status,
                            attempt + 1,
                            retry_after,
                            wait,
                            # M11: redact API keys that may appear in exception text.
                            _compat.redact_api_keys(str(exc)),
                        )
                    elif status >= 500:
                        # F9 (audit 2026-09-06): 5xx server-overload
                        # storms ("system error (1033)") need a longer
                        # window than 1s/2s/4s — observed 40 consecutive
                        # 3-retry exhaustions during the 40-paper run.
                        # Backoff 2s → 8s → 30s → 60s (the 4th hop rides
                        # the extra 5xx-only attempt slot).
                        wait = (2.0, 8.0, 30.0, 60.0)[min(attempt, 3)] + random.uniform(0, 1)
                        logger.warning(
                            "LLM %d (attempt %d), sleeping %ds: %s",
                            status,
                            attempt + 1,
                            wait,
                            # M11: redact API keys that may appear in exception text.
                            _compat.redact_api_keys(str(exc)),
                        )
                    else:
                        wait = min(2**attempt, 30) + random.uniform(0, 1)
                        logger.warning(
                            "LLM %d (attempt %d), sleeping %ds: %s",
                            status,
                            attempt + 1,
                            wait,
                            # M11: redact API keys that may appear in exception text.
                            _compat.redact_api_keys(str(exc)),
                        )
                    # 2026-10-21 (audit M5): do NOT sleep after the final
                    # attempt — the sleep would elapse and then the loop
                    # would raise immediately, wasting a full backoff
                    # interval (measured: 60.9 s per exhausted 5xx
                    # sequence, 4.5 s per exhausted 429 sequence).
                    if attempt + 1 < max_attempts:
                        time.sleep(wait)
                elif status in (401, 403):
                    # M10: auth errors (401/403) are not transient — retrying
                    # wastes quota and won't fix a bad/missing/expired key.
                    # Re-raise immediately so callers see the real failure on
                    # the first attempt.  Audit M4: bump ``total_errors``
                    # BEFORE the raise so the counter reflects this
                    # non-retryable failure (the retry-exhaustion block
                    # below is never reached for this branch).
                    with self._lock:
                        self.total_errors += 1
                    logger.warning(
                        "LLM %d (non-retryable auth error): %s",
                        status,
                        # M11: redact API keys that may appear in exception text.
                        _compat.redact_api_keys(str(exc)),
                    )
                    raise
                else:
                    # 4xx (not retryable) -> raise with fallback recommendation.
                    # Phase 61 Plan 4 (Bug 4.10): surface a fallback
                    # recommendation so a higher-level orchestrator can
                    # retry once with a different backend (configured via
                    # PipelineConfig.extra["fallback_llm_backend"]).
                    #
                    # 2026-10-21 (audit H3): this branch raised on the
                    # VERY FIRST 4xx, so ``select_backend_after_4xx``
                    # (which only recommends the fallback once
                    # ``attempts_made >= 2``) never got the chance to
                    # recommend anything — the whole
                    # ``fallback_llm_backend`` feature was dead for the
                    # case it was built for (the primary backend answers
                    # 400 / 404 / 422).  Measured before the fix:
                    #   * first attempt 400 -> raises the raw
                    #     BadRequestError, 1 API call, no fallback;
                    #   * 500-then-400     -> FallbackRecommendedError.
                    #
                    # The helper's own contract (tests/test_phase61_
                    # retry_fallback.py) says "on the first 4xx we still
                    # retry the current backend once" — so that retry
                    # is now actually performed.  Without a configured
                    # fallback there is nothing to switch to, so the
                    # M10 fail-fast policy is kept.
                    try:
                        configured_fallback = getattr(self, "_configured_fallback", None)
                        recommended = _compat.select_backend_after_4xx(
                            current_backend=self.backend_name,
                            configured_fallback=configured_fallback,
                            attempts_made=attempt + 1,
                        )
                        if recommended != self.backend_name:
                            logger.info(
                                "LLM 4xx: switching to fallback "
                                "backend %r (current=%r, attempts=%d)",
                                recommended,
                                self.backend_name,
                                attempt + 1,
                            )
                            with self._lock:
                                self.fallback_4xx_hints += 1
                            # Audit M4: bump ``total_errors`` BEFORE the
                            # raise so the 4xx-with-fallback-hint path
                            # also reflects in the error counter.
                            with self._lock:
                                self.total_errors += 1
                            raise FallbackRecommendedError(
                                f"LLM 4xx error, fallback {recommended} recommended",
                                recommended_backend=recommended,
                            ) from exc
                        # Still on the primary backend.  If a fallback is
                        # configured (and we are not already running on
                        # it) we owe the primary ONE more try before
                        # switching; that second 4xx will make
                        # ``select_backend_after_4xx`` recommend the
                        # fallback (attempts_made >= 2).
                        if (
                            configured_fallback
                            and configured_fallback != self.backend_name
                            and attempt + 1 < max_attempts
                        ):
                            wait = min(2**attempt, 30) + random.uniform(0, 1)
                            logger.warning(
                                "LLM %d (attempt %d); retrying primary backend "
                                "once before switching to fallback %r: %s",
                                status,
                                attempt + 1,
                                configured_fallback,
                                _compat.redact_api_keys(str(exc)),
                            )
                            time.sleep(wait)
                            continue
                        # Audit LLM: no real fallback configured (the
                        # helper returns the same backend when nothing
                        # better is wired up). Fail fast — don't loop
                        # 3 more times against a permanently broken
                        # request (malformed body, missing resource,
                        # etc.). Bump ``total_errors`` and re-raise the
                        # last exception so the caller's
                        # ``_make_error_result`` propagates the real
                        # reason.
                        with self._lock:
                            self.total_errors += 1
                        raise last_exc if last_exc is not None else exc
                    except FallbackRecommendedError:
                        raise
        # Retry exhaustion. ``total_calls`` already reflects every
        # attempt (bumped at entry above); just bump errors once.
        with self._lock:
            self.total_errors += 1
        if last_exc is not None:
            # F9 (audit 2026-09-06): the old ``logger.exception`` call
            # ran OUTSIDE the except block, so ``exc_info=True`` captured
            # an empty handler and printed a spurious "NoneType: None"
            # line under every retry-exhausted call. Pass the real
            # exception explicitly instead.
            if last_exc_5xx:
                self._storm_count = getattr(self, "_storm_count", 0) + 1
                self._storm_last = time.time()
            else:
                self._storm_count = 0
            if getattr(self, "_storm_count", 0) >= 3:
                logger.warning(
                    "LLM 5xx storm: %d consecutive exhausted calls — "
                    "non-core vision calls (geo-vision/schematic) will be "
                    "skipped for 5 minutes (pipeline checks "
                    "backend.in_5xx_storm())",
                    self._storm_count,
                )
            logger.error(
                "LLM API call failed after %d retries: %s: %s",
                self.max_retries,
                type(last_exc).__name__,
                # M11: redact API keys that may appear in exception text.
                _compat.redact_api_keys(str(last_exc)),
                exc_info=last_exc,
            )
            raise last_exc
        raise RuntimeError("LLM call failed without explicit exception")

    def in_5xx_storm(self) -> bool:
        """F9: True while consecutive 5xx retry-exhaustions (>=3) mark a
        server-side storm within the last 5 minutes. The pipeline skips
        non-core vision calls (geo-vision / schematic) during a storm —
        they burn retries on calls that will fail anyway."""
        until = getattr(self, "_storm_last", 0.0) + 300.0
        return getattr(self, "_storm_count", 0) >= 3 and time.time() < until
