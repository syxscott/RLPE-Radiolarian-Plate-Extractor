"""Anthropic-compatible provider dataclass and public inference methods."""

from __future__ import annotations

import logging
import os
import threading
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from . import _compat
from .anthropic_payload import AnthropicPayloadMixin
from .anthropic_response import AnthropicResponseMixin
from .anthropic_retry import AnthropicRetryMixin
from .errors import FallbackRecommendedError
from .images import _encode_image_anthropic_block
from .protocol import BaseLLMBackend

logger = logging.getLogger("rlpe.llm_backends")


@dataclass(slots=True)
class _AnthropicCompatBackend(
    AnthropicPayloadMixin, AnthropicRetryMixin, AnthropicResponseMixin, BaseLLMBackend
):
    """Anthropic-compatible cloud API backend (provider-agnostic).

    The endpoint, API key and model name are all caller-supplied, so
    any vendor speaking the Anthropic wire protocol works (MiniMax,
    DeepSeek, Kimi, OpenRouter's /anthropic route, Claude relays, ...).
    There is deliberately NO hard-coded vendor default: configuration
    resolves through ``build_anthropic_compat_backend`` in the order

        per-run explicit option > ~/.rlpe/llm_api.json > environment

    Auth:      bearer key (ANTHROPIC_API_KEY env, the persisted settings
               file, or an explicit constructor argument)
    Model:     required (no default) — e.g. the vendor's model string

    Features:
      - Native multimodal (image + text)
      - Optional extended thinking (default OFF; opt-in via CLI/UI)
      - Token-usage accounting per call (calls + tokens only; pricing
        is vendor-specific and deliberately NOT tracked here — F17
        removed the cost_cny accounting entirely)
    """

    api_key: str
    base_url: str = ""
    model: str = ""
    max_output_tokens: int = 2048
    thinking_budget_tokens: int = 1024
    enable_thinking: bool = False  # default OFF to avoid surprise API cost; opt-in via CLI/UI
    # 2026-12-20 live-test fix (MiniMax-M3.1-Flash forces adaptive thinking):
    # a vision call with max_output_tokens=2048 burned the entire budget on
    # thinking and returned no text. One escalation to this ceiling is tried
    # when stop_reason == "max_tokens" and no text block came back.
    adaptive_max_tokens: int = 16384
    # 2026-12-20 (A1): hard ceiling for the thinking-truncation escalation.
    # When max_tokens already equals adaptive_max_tokens (the Liang
    # --llm-max-output-tokens 16384 case) the old strict-< guard never
    # fired; the escalation now doubles toward this ceiling.
    adaptive_max_tokens_hard_cap: int = 32768
    adaptive_thinking_required: bool = False
    thinking_truncated_calls: int = 0
    timeout_sec: int = 120
    temperature: float = (
        0.0  # 2026-10-24: deterministic-by-default (see SemanticEngine llm_temperature)
    )
    top_p: float = 0.9
    max_retries: int = 3
    max_concurrent: int = 8
    backend_name: str = "anthropic"
    # Callback invoked when an error occurs and fallback is needed.
    # Signature: (error_info: dict) -> "gemma4" | "rules" | "stop"
    on_error: Callable[[dict[str, Any]], str] | None = None
    # Data-outbound policy. One of:
    #   * "api_full"    - send the full panel image + caption + OCR + GROBID
    #                     paragraphs to the LLM API. This is the historical
    #                     default and the only mode the upstream service
    #                     actually consumes.
    #   * "api_redacted"- strip long, identifiable text from the outbound
    #                     payload (full caption -> first 200 chars;
    #                     drop OCR text; replace panel image with a 256x256
    #                     thumbnail). Useful for sensitive preprints
    #                     (location-bearing geological context, copyright
    #                     concerns) where the model only needs the
    #                     species cue, not the whole text.
    #   * "local_only"  - never contact the LLM API. ``infer_panel``
    #                     and ``infer_text`` return a deterministic
    #                     no-op result that the surrounding pipeline
    #                     treats as "fallback_used=True", forcing the
    #                     rule-based path to be authoritative. This
    #                     is the correct setting for offline / air-gapped
    #                     deployments (LLM weights not yet open-sourced,
    #                     privacy-sensitive papers).
    # Audit 2026-09-03 (BLOCKER-#2): default flipped from ``api_full``
    # to ``api_redacted`` so a fresh pipeline run does NOT silently ship
    # the full PDF / panel image / full caption text / OCR text / GROBID
    # paragraphs to the LLM cloud. Operators must opt in explicitly
    # to ``api_full`` (full-resolution image + verbatim caption) via one of:
    #   * Environment variable:  RLPE_DATA_OUTBOUND_OPT_IN=1
    #   * CLI flag:              --i-understand-data-leaves-my-machine
    # The ``__post_init__`` below enforces the opt-in for any caller
    # that selects ``api_full``; the default policy ``api_redacted``
    # downscales images to 256x256 and caps the caption at 200 chars,
    # which was sufficient for Round 6 live OA (92.5% species rate on 5
    # papers with api_redacted alone — the historical api_full default
    # was a privacy posture, not an accuracy lever).
    data_outbound_policy: str = "api_redacted"
    # 2026-12-19 (P1): emit Anthropic cache_control breakpoints on the
    # system prompt and on the stable user-prompt prefix. Every stage
    # re-sends the same 1.4k-2.1k-token system prompt on every call, so an
    # ephemeral breakpoint turns all but the first call into a cheap cache
    # read. Providers that do not implement prompt caching reject the field
    # with a 400; _call_api downgrades the whole backend once and retries
    # the same attempt without it.
    prompt_caching: bool = True

    def __post_init__(self) -> None:
        # Audit M11: ``max_concurrent=0`` would create a
        # ``Semaphore(0)`` which never grants — the first call to
        # ``_call_api`` would block forever (deadlock). Validate
        # ``max_concurrent >= 1`` at construction so misconfiguration
        # surfaces immediately with a clear error rather than as a
        # hang deep in the pipeline.
        if int(self.max_concurrent) < 1:
            raise ValueError(
                f"max_concurrent must be >= 1 (got {self.max_concurrent!r}); "
                f"a value of 0 would deadlock the LLM _sem."
            )
        # ``local_only`` does not need an API key: the backend will refuse
        # every outbound request and return a no-op result, which the
        # surrounding pipeline treats as a fallback.
        if self.data_outbound_policy not in {"api_full", "api_redacted", "local_only"}:
            raise ValueError(
                f"data_outbound_policy must be one of api_full/api_redacted/local_only, "
                f"got {self.data_outbound_policy!r}"
            )
        # Audit 2026-09-03 (BLOCKER-#2): ``api_full`` is opt-in by design.
        # The historical default silently sent full panel images + verbatim
        # captions to the LLM cloud, which is inappropriate for (a)
        # unpublished preprints and (b) copyright-restricted SEM plates.
        # Require an explicit env var (``RLPE_DATA_OUTBOUND_OPT_IN=1``) or
        # the matching CLI flag before allowing ``api_full`` to remain in
        # effect. ``cli.py`` translates ``--i-understand-data-leaves-my-machine``
        # into the same env var, so any caller path is covered.
        if self.data_outbound_policy == "api_full":
            opt_in = os.environ.get("RLPE_DATA_OUTBOUND_OPT_IN", "").strip().lower()
            if opt_in not in {"1", "true", "yes", "on"}:
                raise ValueError(
                    "data_outbound_policy='api_full' is opt-in only. Set "
                    "RLPE_DATA_OUTBOUND_OPT_IN=1 in the environment or pass "
                    "--i-understand-data-leaves-my-machine to the CLI before "
                    "selecting api_full. Use 'api_redacted' (default) or "
                    "'local_only' for the private posture."
                )
        # Phase 54 audit: B2 — SSRF guard. Ollama / LlamaCpp both call
        # ``_validate_llm_host`` in their ``__post_init__``; LLM did
        # not, so a job with ``llm_base_url="http://169.254.169.254/..."``
        # would ship the panel image + caption + the Authorization header
        # (which carries the API key) to the AWS / GCP / Azure metadata
        # endpoint. ``_validate_llm_host`` blocks link-local / unspecified /
        # multicast addresses and non-http(s) schemes; setting
        # ``RLPE_LLM_ALLOW_ANY_HOST=1`` overrides (for hardened networks).
        # Skip the check for ``local_only`` because the backend never makes
        # an outbound call in that mode.
        if self.data_outbound_policy != "local_only":
            # Empty check MUST come before the SSRF guard: otherwise the
            # unconfigured case surfaces as a confusing
            # "host must use http or https scheme, got ''" instead of
            # the actionable message below (F17 review fix).
            if not self.base_url:
                raise ValueError(
                    "base_url is required (no vendor default exists). Provide one via:\n"
                    "  - PipelineConfig.extra['llm_base_url']\n"
                    "  - the saved API settings (~/.rlpe/llm_api.json, editable in\n"
                    "    the Web settings tab or the desktop GUI)\n"
                    "  - environment variable ANTHROPIC_BASE_URL\n"
                    "  - .env file (see .env.example)"
                )
            self.base_url = _compat.validate_llm_host(self.base_url)
        if not self.api_key and self.data_outbound_policy != "local_only":
            raise ValueError(
                "api_key is required (set ANTHROPIC_API_KEY env, save a key in the "
                "API settings (~/.rlpe/llm_api.json), or pass it explicitly; or set "
                "data_outbound_policy=local_only to run without the API)."
            )
        if not self.model and self.data_outbound_policy != "local_only":
            raise ValueError(
                "model is required (no vendor default exists). Provide one via "
                "extra['llm_model'], the saved API settings, or ANTHROPIC_MODEL."
            )
        # The ``local_only`` policy promises "no network, no SDK required":
        # the backend short-circuits every ``infer_*`` call to a deterministic
        # no-op result. In an air-gapped / offline deployment, the user
        # frequently does NOT have the ``anthropic`` SDK installed at all,
        # so the previous unconditional import broke construction. Skip the
        # SDK import (and the ``Anthropic()`` client init) entirely when the
        # policy says we will never make an outbound call.
        if self.data_outbound_policy == "local_only":
            self._anthropic = None
            self._client = None
        else:
            try:
                import anthropic  # type: ignore
            except ImportError as exc:
                raise RuntimeError(
                    "anthropic SDK not installed. Run: pip install 'anthropic>=0.40,<0.50' "
                    "(or set data_outbound_policy=local_only to run without the SDK)."
                ) from exc
            self._anthropic = anthropic
            # Audit M8: the anthropic SDK defaults to ``max_retries=2``
            # which silently multiplies with our outer 3-attempt loop
            # (effectively 3 * (1+2) = 9 attempts on a 500). Disable
            # the SDK's internal retries so the outer loop in
            # ``_call_api`` is the sole retry mechanism and the
            # ``total_calls`` counter remains accurate.
            self._client = anthropic.Anthropic(
                api_key=self.api_key,
                base_url=self.base_url,
                timeout=self.timeout_sec,
                max_retries=0,
            )
        # Per-process semaphore (cheap; limits concurrent in-flight requests).
        self._sem = threading.Semaphore(self.max_concurrent)
        # Per-thread context storage — prevents concurrent threads (e.g. semantic_engine
        # workers) from overwriting each other's caption/OCR state mid-call.
        self._thread_local = threading.local()
        # Running totals (read by callers for cost dashboards).
        self._lock = threading.Lock()
        self.total_input_tokens: int = 0
        self.total_output_tokens: int = 0
        # 2026-12-19 (P1): prompt-cache accounting. input_tokens from the
        # provider already EXCLUDES cache reads on Anthropic-compatible
        # APIs, so without these two counters a run that hits the cache
        # looks like it sent almost nothing and the hit rate is invisible.
        self.total_cache_read_input_tokens: int = 0
        self.total_cache_creation_input_tokens: int = 0
        # 2026-12-14 (P2 metering): ``total_calls`` counts ATTEMPTS, not
        # billable calls — it is bumped once per HTTP attempt (retries
        # included, see ``_call_api``), while tokens are only added on a
        # successful response. Reading ``total_calls`` as "calls billed"
        # therefore over-estimates by the retry factor.
        #
        # The attempt counters are PROPERTIES (defined just before
        # ``_call_api``) over the two backing fields here. Keeping them as
        # independent ints bumped in lock-step meant every new call site had
        # to remember BOTH ``total_calls += 1`` and ``total_attempts += 1``
        # — exactly the drift this review found. One increment now feeds
        # both names.
        self._total_attempts: int = 0  # every HTTP attempt (retries included)
        self._total_successful_calls: int = 0  # attempts that returned a response
        self.total_errors: int = 0
        # Phase 61 Plan 4 (Bug 4.8): dedicated counter for "JSON parse
        # failure but extended thinking was present". Operators need to
        # know whether a paid call returned reasoning tokens but a
        # malformed JSON body — that's a model-quality signal very
        # different from "no thinking happened" or "API timed out".
        self.failed_with_thinking: int = 0
        # 2026-12-20 (A1): structured error diagnostics. cost_summary()
        # exposes these dicts so a run with errors=26 can be attributed
        # by cause / stage instead of only showing a total.
        self.errors_by_type: dict[str, int] = {}
        self.errors_by_stage: dict[str, int] = {}
        self.escalation_calls: int = 0
        # Phase 61 Plan 4 (Bug 4.10): number of 4xx retries that
        # SHOULD have used the configured fallback backend. Surfaced
        # in /system/llm-status so operators can spot when their
        # PipelineConfig.extra["fallback_llm_backend"] would have
        # rescued a run.
        self.fallback_4xx_hints: int = 0
        # The configured fallback backend name (string), or None if no
        # fallback was wired. Set via ``set_fallback_backend()`` from
        # the pipeline's config-loader step.
        self._configured_fallback: str | None = None

    def infer_panel(
        self,
        panel_image,
        caption_text: str,
        ocr_labels: list[str],
        system_prompt: str,
        user_prompt: str,
        extra_image: Any = None,
    ) -> dict[str, Any]:
        """Run the Anthropic Messages API on a vision request.

        Parameters
        ----------
        panel_image : PIL.Image.Image | None
            Primary image (e.g. SEM plate panel). ``None`` is allowed
            (text-only mode) and matches the previous contract.
        caption_text : str
            Optional caption text associated with ``panel_image``.
        ocr_labels : list[str]
            Optional OCR-detected panel labels.
        system_prompt : str
            System prompt for the model.
        user_prompt : str
            User prompt text.
        extra_image : PIL.Image.Image | None, default ``None``
            Audit M-14: optional SECOND image (e.g. strat column /
            paleogeographic map). When provided AND ``panel_image`` is
            not ``None``, BOTH images are sent as separate image blocks
            so the model can ground one against the other in a single
            API call. Backward-compatible: existing callers that pass
            no extra image behave exactly as before.
        """
        if self.data_outbound_policy == "local_only":
            return self._local_only_noop("LLM disabled (data_outbound_policy=local_only)")
        # P2-9 fix (Plan B): store caption_text / ocr_labels so _build_user_content
        # can prepend them to the user prompt. This keeps all callers (including
        # semantic_engine which passes empty strings) working while enabling future callers
        # to pass actual caption / OCR context through these parameters.
        #
        # Audit 2026-09-04 llm-2: must store the REDACTED caption /
        # ocr_labels (returned from _apply_outbound_policy), not the
        # originals. Otherwise the thread-local re-attachment in
        # _build_user_content leaks the paper's caption text even
        # when the user opted into api_redacted.
        try:
            img, up, redacted_caption, redacted_ocr = self._apply_outbound_policy(
                panel_image, caption_text, ocr_labels, user_prompt
            )
            self._thread_local.caption_text = redacted_caption or ""
            self._thread_local.ocr_labels = redacted_ocr or []
            # Audit M-14: redact the secondary image under the
            # ``api_redacted`` / ``local_only`` policies too, so a
            # caller asking for "extra image" never leaks the strat
            # column when the user opted out of outbound image data.
            extra = extra_image
            if self.data_outbound_policy in ("api_redacted", "local_only"):
                extra = self._redact_image(extra) if extra is not None else None
            messages = self._build_messages(img, up, extra_image=extra)
            resp = self._call_api(system_prompt, messages)
            return self._make_result(resp)
        except FallbackRecommendedError:
            # Let FallbackRecommendedError propagate to the caller (semantic_engine)
            # so it can switch to the configured fallback backend.
            raise
        except Exception as exc:
            return self._make_error_result(exc)

    def infer_panels(
        self,
        panel_images,
        system_prompt: str,
        user_prompt: str,
        caption_text: str = "",
        ocr_labels: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Send ONE request carrying N image blocks (batch panels).

        Unlike the sequential ``BaseLLMBackend.infer_panels`` fallback,
        the Anthropic-compatible wire protocol accepts multiple image
        blocks in a single user message, so all panels are encoded as
        separate ``image`` blocks followed by the shared ``user_prompt``
        text block. The model returns one response for the whole batch
        (later tasks split it back per panel in
        ``SemanticEngine.match_panels_batch``).
        """
        if self.data_outbound_policy == "local_only":
            return [self._local_only_noop("LLM disabled") for _ in panel_images]
        if self.data_outbound_policy == "api_redacted":
            # 2026-12-19 (Task 1.5 review): the batch path bypasses
            # _apply_outbound_policy -- it would send the full prompt
            # (including the caption-derived candidate list) and
            # full-resolution images, while sequential infer_panel
            # truncates the prompt to 200 chars and thumbnails the image.
            # That is a privacy regression against the documented
            # api_redacted posture, so refuse the batch and let
            # match_panels_batch fall back to per-panel match_panel
            # (which applies the policy correctly).
            return [
                self._make_error_result(
                    RuntimeError("batch mode requires data_outbound_policy=api_full")
                )
                for _ in panel_images
            ]
        blocks = [_encode_image_anthropic_block(img) for img in panel_images]
        blocks.append({"type": "text", "text": user_prompt})
        messages = [{"role": "user", "content": blocks}]
        return [self._make_result(self._call_api(system_prompt, messages))]

    def infer_text(self, system_prompt: str, user_prompt: str) -> dict[str, Any]:
        if self.data_outbound_policy == "local_only":
            return self._local_only_noop("LLM disabled (data_outbound_policy=local_only)")
        try:
            _, up, _, _ = self._apply_outbound_policy(None, "", [], user_prompt)
            messages = self._build_text_messages(up)
            resp = self._call_api(system_prompt, messages)
            return self._make_result(resp)
        except FallbackRecommendedError:
            raise
        except Exception as exc:
            return self._make_error_result(exc)

    def cost_summary(self) -> dict[str, Any]:
        """Usage summary. Name kept for API compatibility; per-call
        pricing was removed (F17) so only call/token counters remain.
        """
        with self._lock:
            in_t = self.total_input_tokens
            out_t = self.total_output_tokens
            attempts = self.total_attempts
            ok_calls = self.total_successful_calls
            calls = self.total_calls
            errs = self.total_errors
            failed_thinking = self.failed_with_thinking
            by_type = dict(getattr(self, "errors_by_type", {}) or {})
            by_stage = dict(getattr(self, "errors_by_stage", {}) or {})
            escalations = int(getattr(self, "escalation_calls", 0) or 0)
        return {
            # 2026-12-14 (P2 metering): the honest billing denominator.
            # ``attempts`` counts every HTTP attempt (retries included);
            # ``successful_calls`` counts the subset that returned a
            # response (and therefore contributed tokens).
            "attempts": attempts,
            "successful_calls": ok_calls,
            # DEPRECATED compatibility alias: ``calls`` == ``attempts``
            # (historical behaviour, retries included). Use
            # ``successful_calls`` for per-call cost maths.
            "calls": calls,
            "errors": errs,
            "input_tokens": in_t,
            "output_tokens": out_t,
            # 2026-12-19 (P1): prompt-cache accounting (0 when the provider
            # does not report it or caching is disabled).
            "cache_read_input_tokens": getattr(self, "total_cache_read_input_tokens", 0),
            "cache_creation_input_tokens": getattr(self, "total_cache_creation_input_tokens", 0),
            # Phase 61 Plan 4 (Bug 4.8): surface failed-with-thinking
            # rate separately so dashboards can distinguish "API error"
            # from "API returned reasoning but malformed JSON body".
            "failed_with_thinking": failed_thinking,
            # 2026-12-20 (live-test fix Task 9): thinking-only
            # max_tokens truncations (adaptive-thinking models).
            "thinking_truncated_calls": getattr(self, "thinking_truncated_calls", 0),
            # 2026-12-20 (A1): structured error diagnostics + how many
            # thinking-truncation escalations were performed.
            "errors_by_type": by_type,
            "errors_by_stage": by_stage,
            "escalation_calls": escalations,
        }

    def llm_status(self) -> dict[str, Any]:
        """Phase 61 Plan 4 (Bug 4.8): thin alias for ``cost_summary``
        used by the ``/system/llm-status`` API route. Kept as a
        separate method so the route handler does not need to know the
        internal cost-summary field names."""
        base = self.cost_summary()
        base["fallback_4xx_hints"] = self.fallback_4xx_hints
        base["configured_fallback"] = self._configured_fallback
        return base

    def set_fallback_backend(self, name: str | None) -> None:
        """Phase 61 Plan 4 (Bug 4.10): wire the configured fallback
        backend name into this backend so the 4xx retry loop can
        recommend a switch via ``select_backend_after_4xx``. ``None``
        clears the recommendation."""
        self._configured_fallback = name or None
