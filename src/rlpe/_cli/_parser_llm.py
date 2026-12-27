"""LLM / local-model command-line arguments, kept apart from the main builder.

The 2026-12-26 rename dropped the "Gemma 4" product name in favour of a
neutral ``llm`` / local-model vocabulary. The flags registered here are the
*advertised* spellings; the pre-rename spellings stay accepted as hidden
aliases (:func:`add_legacy_llm_arguments`) so existing command lines keep
working without showing up in ``--help``.

The module exists for the same reason ``_parser_gbdb.py`` does: every CLI
module is capped at 800 lines by the architecture guard in
``tests/test_architecture_refactor.py``, and the LLM flag family alone is
larger than that budget.
"""

from __future__ import annotations

import argparse


def normalize_fallback_action(value: str) -> str:
    """Accept the legacy ``gemma4`` fallback action; the current name is ``llm``.

    Kept in the CLI layer so the legacy spelling keeps working without
    showing up in ``--help`` (argparse would otherwise list it among the
    accepted choices). The mapping itself lives in ``rlpe.llm_backends`` so
    the API layer and the CLI layer cannot drift apart.
    """
    from ..llm_backends import normalize_fallback_action as _upstream

    return _upstream(value)


def add_llm_local_model_arguments(parser: argparse.ArgumentParser) -> None:
    """Register the LLM backend selection and the local-model options."""
    parser.add_argument(
        "--use-llm",
        dest="use_llm",
        action="store_true",
        help="Enable the LLM post-processing path (local model or cloud API).",
    )
    parser.add_argument(
        "--llm-backend",
        type=str,
        default="llamacpp",
        choices=[
            "transformers",
            "ollama",
            "llamacpp",
            "llama.cpp",
            "llama_cpp",
            "anthropic",
            "openai",
            # legacy vendor aliases (F17 rename) — treated as "anthropic"
            "minimax",
            "minimax-m3",
            "minimax_api",
            "MiniMax",
            "MiniMax-m3",
            "MiniMax_api",
        ],
        help="LLM backend. 'anthropic' = any Anthropic-compatible cloud "
        "API (configured via --llm-api-key/--llm-base-url/--llm-model, "
        "the saved API settings, or ANTHROPIC_* env). The pre-F17 "
        "vendor aliases still work and map to 'anthropic'.",
    )
    parser.add_argument(
        "--local-model-path",
        dest="local_model_path",
        type=str,
        default=None,
        help="Path to the local model directory (transformers backend).",
    )
    parser.add_argument("--llama-model", type=str, default=None)
    parser.add_argument("--llama-host", type=str, default="http://127.0.0.1:8080")
    parser.add_argument("--llama-timeout-sec", type=int, default=120)
    parser.add_argument("--ollama-model", type=str, default=None)
    parser.add_argument("--ollama-host", type=str, default="http://127.0.0.1:11434")
    parser.add_argument(
        "--local-model-timeout-sec",
        dest="local_model_timeout_sec",
        type=int,
        default=120,
    )
    parser.add_argument(
        "--local-model-conf-threshold",
        dest="local_model_conf_threshold",
        type=float,
        default=0.70,
    )
    parser.add_argument(
        "--local-model-prompt-lang",
        dest="local_model_prompt_lang",
        type=str,
        default="zh",
        choices=["zh", "en"],
    )
    # Phase 27: pin the LLM parse_caption system-prompt language. Default
    # ``auto`` lets the engine detect Hiragana / Katakana / CJK chars and
    # dispatch to the JA prompt when needed. Set explicitly to ``zh`` /
    # ``en`` / ``ja`` to override auto-detection.
    parser.add_argument(
        "--llm-prompt-lang",
        type=str,
        default="auto",
        choices=["auto", "zh", "en", "ja"],
        help="Force the LLM parse_caption system-prompt language. "
        "Default 'auto' = detect from caption text. JA dispatches to a "
        "Japanese system prompt; otherwise the existing ZH prompt.",
    )


def add_llm_quantization_arguments(parser: argparse.ArgumentParser) -> None:
    """Register the local-model quantisation switches."""
    parser.add_argument(
        "--no-local-model-4bit",
        dest="llm_no_4bit",
        action="store_true",
    )
    parser.add_argument(
        "--no-local-model-bfloat16",
        dest="llm_no_bfloat16",
        action="store_true",
    )


def add_llm_cloud_arguments(parser: argparse.ArgumentParser) -> None:
    """Register the Anthropic-compatible cloud API parameters.

    Every flag keeps its pre-F17 vendor-branded spelling as a hidden alias
    so existing command lines keep working (F17).
    """
    parser.add_argument(
        "--llm-api-key",
        "--MiniMax-api-key",
        dest="llm_api_key",
        type=str,
        default=None,
        help="Cloud API subscription key. Resolution order: this flag > "
        "saved API settings (~/.rlpe/llm_api.json) > ANTHROPIC_API_KEY env.",
    )
    parser.add_argument(
        "--llm-base-url",
        "--MiniMax-endpoint",
        dest="llm_base_url",
        type=str,
        default=None,
        help="Anthropic-compatible API endpoint (no vendor default; "
        "resolution: flag > saved settings > ANTHROPIC_BASE_URL env).",
    )
    parser.add_argument(
        "--llm-model",
        "--MiniMax-model",
        dest="llm_model",
        type=str,
        default=None,
        help="Model name, e.g. the vendor's model string (resolution: "
        "flag > saved settings > ANTHROPIC_MODEL env).",
    )
    parser.add_argument(
        "--llm-profile",
        dest="llm_profile",
        type=str,
        default=None,
        help="Activate a named provider preset saved in the API settings "
        "(~/.rlpe/llm_api.json, managed in the Web/GUI API tab) for this "
        "run without changing the saved active preset. The preset's "
        "base_url/api_key/model are applied for this run only.",
    )
    parser.add_argument(
        "--llm-max-concurrent",
        "--MiniMax-max-concurrent",
        dest="llm_max_concurrent",
        type=int,
        default=8,
    )
    parser.add_argument(
        "--llm-timeout-sec",
        "--MiniMax-timeout-sec",
        dest="llm_timeout_sec",
        type=int,
        default=120,
    )
    parser.add_argument(
        "--llm-max-retries",
        "--MiniMax-max-retries",
        dest="llm_max_retries",
        type=int,
        default=3,
    )
    parser.add_argument(
        "--llm-no-thinking",
        "--MiniMax-no-thinking",
        dest="llm_no_thinking",
        action="store_true",
        help="Explicitly disable extended thinking (kept for backward "
        "compatibility; thinking is already OFF by default — see "
        "--llm-enable-thinking)",
    )
    parser.add_argument(
        "--llm-enable-thinking",
        "--MiniMax-enable-thinking",
        dest="llm_enable_thinking",
        action="store_true",
        help="Opt in to extended thinking (default: OFF — slower, more "
        "conservative responses, ~1k extra tokens per call)",
    )
    parser.add_argument(
        "--llm-thinking-budget",
        "--MiniMax-thinking-budget",
        dest="llm_thinking_budget",
        type=int,
        default=1024,
        help="Thinking token budget per call when thinking is enabled (default: 1024)",
    )
    parser.add_argument(
        "--llm-max-output-tokens",
        "--MiniMax-max-output-tokens",
        dest="llm_max_output_tokens",
        type=int,
        default=2048,
    )
    parser.add_argument(
        "--llm-adaptive-thinking-max-tokens",
        dest="llm_adaptive_thinking_max_tokens",
        type=int,
        default=16384,
        help="Ceiling for the one-shot max_tokens escalation when a thinking-only response is truncated (default: 16384)",
    )
    parser.add_argument(
        "--llm-fallback-default",
        "--MiniMax-fallback-default",
        dest="llm_fallback_default",
        type=normalize_fallback_action,
        default="rules",
        choices=["llm", "rules", "stop", "retry"],
        help="Headless fallback when --no-interactive. 'llm' switches to the local LLM backend.",
    )
    parser.add_argument(
        "--llm-interactive",
        "--MiniMax-interactive",
        dest="llm_interactive",
        action="store_true",
        help="Enable interactive popup prompt on API error (CLI)",
    )


def add_legacy_llm_arguments(parser: argparse.ArgumentParser) -> None:
    """Register the pre-2026-12-26 "Gemma 4" spellings as hidden aliases.

    They are accepted so old command lines, shell aliases and CI steps keep
    working, but ``help=argparse.SUPPRESS`` keeps them out of ``--help`` —
    the product no longer answers to that name.

    Every alias writes into the ``dest`` of its modern counterpart, and every
    modern counterpart is registered first, so argparse still resolves the
    defaults from the advertised flag.
    """
    parser.add_argument(
        "--use-gemma4",
        dest="use_llm",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--gemma-model-path",
        dest="local_model_path",
        type=str,
        default=None,
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--gemma-timeout-sec",
        dest="local_model_timeout_sec",
        type=int,
        default=120,
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--gemma-conf-threshold",
        dest="local_model_conf_threshold",
        type=float,
        default=0.70,
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--gemma-prompt-lang",
        dest="local_model_prompt_lang",
        type=str,
        default="zh",
        choices=["zh", "en"],
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--gemma-no-4bit",
        dest="llm_no_4bit",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--gemma-no-bfloat16",
        dest="llm_no_bfloat16",
        action="store_true",
        help=argparse.SUPPRESS,
    )
