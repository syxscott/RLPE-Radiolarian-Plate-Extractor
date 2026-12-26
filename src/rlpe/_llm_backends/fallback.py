"""Interactive and headless LLM fallback handling."""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger("rlpe.llm_backends")


# =============================================================================
# FallbackHandler: user-prompted fallback when LLM API errors occur
# =============================================================================

# Type alias for the action the handler returns.
FallbackAction = str  # one of: "llm", "rules", "stop", "retry"

# Legacy action names accepted for backward compatibility. The old
# "gemma4" action meant 'switch to the local model backend'.
LEGACY_FALLBACK_ACTIONS = {"gemma4": "llm"}


def normalize_fallback_action(action: str) -> str:
    """Map a legacy fallback action name onto its current name.

    Unknown values are returned unchanged so the caller can apply its
    own default policy.
    """
    return LEGACY_FALLBACK_ACTIONS.get(str(action), action)


def cli_fallback_prompt(error_info: dict[str, Any]) -> FallbackAction:
    """Default CLI fallback: print to stderr, read from stdin.

    Designed for terminal use; safe to call from background threads because
    the surrounding pipeline holds a lock around the LLM call.

    Audit L3: if stdin is NOT a TTY (e.g. running under the API server,
    a CI job, or any background context), ``input()`` would block
    forever waiting for input that never arrives. The pre-fix code
    silently swallowed any exception from ``input()`` inside the
    FallbackHandler and fell through to the default_action, which
    meant a worker thread under the API server would just hang.
    We now raise an explicit, actionable RuntimeError so the caller
    can fall back to ``llm_fallback_default`` instead.
    """
    import sys as _sys

    if not _sys.stdin.isatty():
        raise RuntimeError(
            "llm_interactive=True but stdin is not a TTY; "
            "cannot prompt for fallback action in a non-interactive "
            "context. Set llm_fallback_default='rules' or 'llm' "
            "instead, or unset llm_interactive."
        )
    _sys.stderr.write(
        "\n"
        "=" * 70 + "\n"
        "[LLM API ERROR]\n"
        f"  type    : {error_info.get('error_type', '?')}\n"
        f"  message : {error_info.get('error', '?')}\n"
        f"  context : {error_info.get('context', '(no context)')}\n"
        "=" * 70 + "\n"
        "Choose fallback action:\n"
        "  [1] llm    -> switch to the local LLM backend (if available)\n"
        "  [2] rules   -> skip LLM, keep rule-pipeline results\n"
        "  [3] stop    -> abort the whole pipeline\n"
        "  [4] retry   -> retry the same LLM call once\n"
        "Enter 1/2/3/4 (default=2): "
    )
    _sys.stderr.flush()
    try:
        choice = input().strip()
    except EOFError:
        return "rules"
    return {"1": "llm", "2": "rules", "3": "stop", "4": "retry", "": "rules"}.get(choice, "rules")


class FallbackCancelled(BaseException):
    """Control-flow signal raised from an ``on_error`` callback to abort a run.

    Deliberately a ``BaseException``, like ``asyncio.CancelledError`` and
    ``KeyboardInterrupt``. Two layers would otherwise eat it:
    ``FallbackHandler.__call__`` swallows ordinary callback failures (a
    broken popup must not kill a batch), and the pipeline wraps LLM calls in
    broad ``except Exception`` retry blocks. A cancellation is control flow,
    not a failure, so neither may catch it: it has to travel all the way to
    the job runner, which flips the job to ``cancelled`` and stops.

    Audit 2026-12-14 (api P2-8): the web fallback popup used to RETURN
    ``default_action`` when the job was cancelled, so the pipeline carried on
    with the rules fallback — burning CPU, writing images and consuming
    LLM calls — until the next progress tick happened to raise.
    """


@dataclass(slots=True)
class FallbackHandler:
    """Resolves what to do when LLM LLM API encounters an error.

    Modes
    -----
    - Interactive (CLI / Web popup): register an ``on_error`` callback that
      returns one of ``"llm" | "rules" | "stop" | "retry"``.
    - Headless: ``default_action`` is used automatically (default: ``"rules"``).

    Usage
    -----
    >>> handler = FallbackHandler(default_action="rules")
    >>> handler.on_error = cli_fallback_prompt   # for CLI
    >>> backend = AnthropicCompatBackend(..., on_error=handler)
    """

    default_action: FallbackAction = "rules"
    on_error: Callable[[dict[str, Any]], FallbackAction] | None = None
    error_count: int = 0
    last_action: FallbackAction | None = None
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def __call__(self, error_info: dict[str, Any]) -> FallbackAction:
        with self._lock:
            self.error_count += 1
        if self.on_error is not None:
            # ``except Exception`` deliberately swallows a broken callback:
            # a popup that raises must not kill a batch. A cancellation is
            # not a failure, though — see ``FallbackCancelled`` — and it
            # derives from ``BaseException`` precisely so it passes through
            # this clause and reaches the job runner.
            try:
                action = self.on_error(error_info)
            except FallbackCancelled:
                raise
            except Exception:
                logger.exception("FallbackHandler callback raised; using default_action.")
                action = self.default_action
        else:
            action = self.default_action
        action = normalize_fallback_action(action)
        action = action if action in {"llm", "rules", "stop", "retry"} else self.default_action
        with self._lock:
            self.last_action = action
        return action
