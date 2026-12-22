"""Public LLM errors, fallback selection, and secret redaction."""

from __future__ import annotations

import re


class FallbackRecommendedError(Exception):
    """Phase 61 Plan 4 (Bug 4.10): raised when a 4xx error suggests switching to the fallback backend.

    The ``recommended_backend`` attribute carries the name of the backend
    to switch to (from ``PipelineConfig.extra["fallback_llm_backend"]``).
    """

    def __init__(self, message: str, recommended_backend: str | None = None):
        super().__init__(message)
        self.recommended_backend = recommended_backend


class ImageRedactionError(RuntimeError):
    """Raised when ``api_redacted`` cannot downscale an outbound image.

    2026-12-14 (P1 silent-drop fix): ``_redact_image`` used to return
    ``None`` on ANY failure (missing Pillow, non-array payload, thumbnail
    error). ``_build_user_content`` then emitted NO image block but still
    sent the request, so the model answered from the 200-char caption
    alone while ``infer_panel`` reported ``fallback_used=False`` with no
    ``error`` — a silent success with no vision input. The caller now
    gets a typed error that ``infer_panel`` converts into
    ``_make_error_result`` (``fallback_used=True``, ``error_type=
    "ImageRedactionError"``), so a redaction failure can never masquerade
    as an image-grounded prediction.

    ``api_full`` never calls the redactor, and ``panel_image is None`` is
    a legitimate text-only request (not a degradation), so neither path
    raises.
    """


class LLMHTTPError(Exception):
    """Base class for HTTP errors raised by LLM backends.

    Audit 2026-08-19 Phase 4B (M-23): the llama.cpp backend used to
    silently fall back to the ``/completion`` text-only endpoint on
    ANY exception — including non-transient 4xx errors that signal a
    real configuration problem (401 unauthorized, 403 forbidden,
    404 wrong model, 429 rate limit, 413 payload too large, ...).
    Callers could not tell "endpoint missing the multimodal route"
    from "API key invalid". The new exception hierarchy lets callers
    distinguish auth / not-found / rate-limit failures so they can
    surface the real reason to the user instead of swapping to a
    degraded path.
    """

    def __init__(self, message: str, status_code: int | None = None):
        super().__init__(message)
        self.status_code = status_code


class LLMAuthenticationError(LLMHTTPError):
    """HTTP 401 / 403 — credentials rejected or forbidden.

    Audit M-23: surfaces authentication failures so the caller can
    prompt the user to refresh their API key instead of silently
    swapping to a degraded text-only path.
    """


class LLMNotFoundError(LLMHTTPError):
    """HTTP 404 — wrong model name, missing endpoint, or unknown route.

    Audit M-23: surfaces "model not found" so the caller knows the
    configuration is wrong, not that the multimodal path is broken.
    """


class LLMRateLimitError(LLMHTTPError):
    """HTTP 429 — too many requests; the server has asked us to back off.

    Audit M-23: distinct from a generic HTTP error so the retry loop
    can apply a real rate-limit backoff (Retry-After header +
    exponential jitter) instead of failing fast like a 4xx client
    error.
    """


def select_backend_after_4xx(
    current_backend: str,
    configured_fallback: str | None,
    attempts_made: int,
) -> str:
    """Phase 61 Plan 4 (Bug 4.10): pick the backend for the next retry.

    Pure helper so tests can verify the policy without spinning up an
    LLM client. Behaviour:
      * If no fallback is configured → return ``current_backend``.
      * If we are already on the fallback backend → return it (no loop).
      * If ``attempts_made < 2`` → return ``current_backend`` (we still
        owe one retry to the primary backend; only after the first
        retry fails do we switch).
      * Otherwise → return ``configured_fallback``.
    """
    if not configured_fallback:
        return current_backend
    if configured_fallback == current_backend:
        return current_backend
    if attempts_made < 2:
        return current_backend
    return configured_fallback


# Match Anthropic / LLM / OpenAI style API keys (sk-ant-..., sk-...,
# plus generic 40+ char sk- prefixes). Anthropic's actual key shape is
# ``sk-ant-api03-<48 alnum>``; LLM / OpenAI use ``sk-<30+ alnum>`` or
# ``sk-proj-<...>``. We use a conservative pattern that:
#   - requires a non-key character (or start) immediately before ``sk-``,
#   - requires the key body to be at least 16 alnum characters long,
#   - allows hyphens in the key body but treats any run of
#     ``-ascii_lower`` as a potential suffix (so a stray ``-suffix`` is
#     not consumed as part of the key).
_API_KEY_PATTERNS = (
    # Generic ``sk-<16+ chars>``: stops at any non-alnum, non-underscore,
    # non-trailing-hyphen boundary.
    re.compile(r"(?<![A-Za-z0-9_])sk-(?=[A-Za-z0-9]{16})[A-Za-z0-9]+(?:[-_][A-Za-z0-9]+){0,3}"),
    re.compile(r"(?<![A-Za-z0-9_])sk-ant-api03-[A-Za-z0-9]{20,}"),
    re.compile(r"(?<![A-Za-z0-9_])sk-ant-(?!api03-)[A-Za-z0-9]{16,}"),
    re.compile(r"(?<![A-Za-z0-9_])sk-proj-[A-Za-z0-9]{16,}"),
    re.compile(r"(?<![A-Za-z0-9_])sk-cp-[A-Za-z0-9]{16,}"),
    # Audit 2026-09-01 CR-17: extend the redaction set to cover the
    # cloud-provider credentials that the operator may inject into
    # ``extra`` when routing LLM via AWS Bedrock / Vertex /
    # Azure. Without these patterns, an AKIA / ya29 / Azure key
    # embedded in the run would be persisted verbatim into
    # ``matches.jsonl`` and exposed via the public-facing
    # ``/jobs/{id}/results`` endpoint — a cloud-credential leak
    # masquerading as a science-data file.
    # AWS access key id (20 uppercase alnum chars, starts with AKIA/ASIA/AROA/AIDA/ANPA/ANVA/AGPA).
    re.compile(r"\b(?:AKIA|ASIA|AROA|AIDA|ANPA|ANVA|AGPA)[A-Z0-9]{16}\b"),
    # Google OAuth refresh token (``ya29.<base64>``).
    re.compile(r"\bya29\.[A-Za-z0-9_-]{20,}\b"),
    # Azure OpenAI / Cognitive Services key (32 lowercase hex chars).
    re.compile(r"\b[a-f0-9]{32}\b(?=.*Azure)"),
    # Stripe live key (sk_live_<24+>).
    re.compile(r"\bsk_live_[A-Za-z0-9]{20,}\b"),
)


def _redact_api_keys(text: str) -> str:
    """Replace any API-key-looking substrings with ``[REDACTED]``.

    The Anthropic SDK embeds the offending key in its 401/403 messages
    and that string flows into ``str(exc)`` and ultimately into
    ``match.metadata["gemma_error"]``. Without this redaction, the user's
    raw key would land in ``matches.jsonl`` and the Web UI. We never want
    secrets in the manifest even if the SDK leaks them.
    """
    if not text:
        return text
    for pat in _API_KEY_PATTERNS:
        text = pat.sub("[REDACTED]", text)
    return text
