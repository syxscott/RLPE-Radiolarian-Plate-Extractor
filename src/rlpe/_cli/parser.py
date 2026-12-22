"""Command-line argument parsing for the historical rlpe.cli API."""

from __future__ import annotations

import argparse
import copy
import math
import os
import sys
from pathlib import Path
from typing import Any

from .. import __version__ as _PKG_VERSION

VERSION = _PKG_VERSION


def FloatRange(lo: float, hi: float):
    """Return an argparse ``type=`` validator that rejects values
    outside ``[lo, hi]``.

    Used for ``--yolo-conf`` / ``--yolo-iou`` so a typo like
    ``--yolo-conf 2.0`` (above the legal YOLO range) fails at parse
    time with a clear message, instead of silently being clamped or
    forwarded to Ultralytics which then raises a much less helpful
    ``AssertionError``.
    """

    def _validator(s: str) -> float:
        try:
            v = float(s)
        except (TypeError, ValueError):
            raise argparse.ArgumentTypeError(
                f"expected a number, got {s!r} (must be between {lo} and {hi})"
            )
        if not (lo <= v <= hi):
            raise argparse.ArgumentTypeError(f"value {v} out of range [{lo}, {hi}]")
        return v

    return _validator


# -----------------------------------------------------------------------
# Audit 2026-08-19 Phase 6C (NIT-1): ``--work-dir`` / ``--pdf-dir`` and
# related export / output flags must ``expanduser`` the leading ``~``
# so a user-typed ``~/papers`` actually resolves to the home
# directory. The previous version forwarded the raw ``~`` string into
# :class:`pathlib.Path`, which silently treated it as a relative
# directory name (creating ``./~`` on disk) and only later blew up
# inside ``pdf_dir.exists()``. Wrapping the ``type=`` factory keeps
# the validation one-liner close to the add_argument call site.
# -----------------------------------------------------------------------


def ExpandUserPath(s: str) -> Path:
    """Argparse ``type=`` factory that runs ``os.path.expanduser`` on
    the input string and wraps the result in :class:`pathlib.Path`.

    A leading ``~`` / ``~user`` segment is replaced with the matching
    home directory (``/home/user`` on POSIX, ``C:\\Users\\user`` on
    Windows). ``$VAR`` style expansion is *not* performed here —
    callers wanting env-var substitution should set the env var first.
    """

    if not isinstance(s, str):
        if isinstance(s, Path):
            return s
        raise argparse.ArgumentTypeError(f"expected a path string, got {type(s).__name__}")
    return Path(os.path.expanduser(s))


class _CLIArgumentParser(argparse.ArgumentParser):
    """ArgumentParser that records which options were explicitly supplied."""

    def parse_args(self, args=None, namespace=None) -> argparse.Namespace:  # type: ignore[override]
        parsed = super().parse_args(args, namespace)
        argv = sys.argv[1:] if args is None else list(args)

        # Seed every destination with a sentinel so argparse only replaces
        # values for options actually present in argv. This second pass is
        # side-effect-free for the current actions and avoids inferring
        # explicitness from whether a value equals the parser default.
        class _AppendSeed(list[Any]):
            supplied = False

            def append(self, value: Any) -> None:
                self.supplied = True
                super().append(value)

        unset = object()
        explicit = argparse.Namespace(
            **{
                action.dest: (
                    _AppendSeed(copy.deepcopy(action.default) or [])
                    if isinstance(action, argparse._AppendAction)
                    else unset
                )
                for action in self._actions
                if action.dest != argparse.SUPPRESS
            }
        )
        super().parse_args(argv, explicit)
        parsed._explicit_cli_args = {
            dest
            for dest, value in vars(explicit).items()
            if (value.supplied if isinstance(value, _AppendSeed) else value is not unset)
        }
        return parsed


def build_parser() -> argparse.ArgumentParser:
    p = _CLIArgumentParser(
        prog="rlpe",
        description="Radiolarian plate extraction pipeline",
    )
    # Audit 2026-08-19 Phase 5C (M-8): ``--version`` action wired to
    # the package ``__version__`` so ``python -m rlpe.cli --version``
    # prints ``RLPE 1.1.0`` and exits 0 without trying to launch the
    # pipeline. Without this, ops scripts have to grep ``pyproject.toml``
    # to discover the version.
    p.add_argument(
        "--version",
        action="version",
        version=f"RLPE {VERSION}",
    )
    # Audit 2026-08-19 Phase 6C (NIT-1): wrap path-taking args with
    # :func:`ExpandUserPath` so ``--work-dir ~/foo`` resolves to the
    # user's home directory instead of being treated as a literal
    # relative path named ``~``.
    # Audit 2026-09-01 BL-22: previously ``required=True`` for ``--pdf-dir``
    # and ``--work-dir`` made the config-file fallback at lines 906-911
    # dead code — ``getattr(args, "pdf_dir", None)`` was always set
    # (argparse pre-fills required args from sys.argv[1:] before
    # ``_maybe_load_config`` runs) so the config's pdf_dir / work_dir /
    # output_dir fields never reached the user-facing behaviour. Users
    # who tried to drive RLPE entirely from a config file silently lost
    # their config and the CLI complained about missing args. Now both
    # flags are optional with ``default=None`` so the config-file
    # branch can fill them in, and ``_validate_args`` raises a clear
    # ``UserError`` when neither the CLI flag nor the config supplied a
    # value.
    p.add_argument("--pdf-dir", type=ExpandUserPath, default=None)
    p.add_argument("--work-dir", type=ExpandUserPath, default=None)
    p.add_argument("--output-dir", type=ExpandUserPath, default=None)
    # Audit 2026-08-19 Phase 6C (NIT-5): quiet / verbose flag pair.
    # ``--quiet`` (``-q``) trumps ``--verbose`` (``-v``) if both are
    # passed — see :func:`apply_log_level`. Both are intentionally
    # added before the heavy config block so they appear early in
    # ``--help`` output.
    p.add_argument(
        "-q",
        "--quiet",
        action="store_true",
        default=False,
        help="Suppress all but ERROR-level log lines. Trumps --verbose.",
    )
    p.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        default=False,
        help="Enable DEBUG-level logging for rlpe.cli (Stage 4.5, OCR, LLM traces).",
    )
    # Audit 2026-08-19 Phase 6C (NIT-3): ``--dry-run`` validates the
    # CLI surface and prints the resolved config snapshot without
    # touching OCR / SAM2 / LLM. Pairs nicely with ``--quiet`` for CI
    # smoke tests.
    p.add_argument(
        "--dry-run",
        action="store_true",
        default=False,
        help="Validate args, print resolved PipelineConfig, then exit 0 "
        "without launching OCR / SAM2 / LLM. Useful for CI smoke tests.",
    )
    # Audit 2026-08-19 Phase 6C (NIT-2): ``--config <path>`` loads a
    # JSON config (see :func:`rlpe.config_io.load_config`). When the
    # file does not exist, :func:`ensure_default_config` writes a
    # documented example on first run.
    p.add_argument(
        "--config",
        type=ExpandUserPath,
        default=None,
        help="Path to a JSON config file (default ~/.rlpe/config.json). "
        "If the file does not exist a documented example is created on first run.",
    )
    p.add_argument("--grobid-url", type=str, default="http://localhost:8070")
    # Phase 29: GROBID retry + timeout knobs (defaults match legacy behaviour).
    p.add_argument(
        "--grobid-max-retries",
        type=int,
        default=None,
        help="Total GROBID POST attempts before giving up (default 3). "
        "Exponential backoff with cap 30s between attempts.",
    )
    p.add_argument(
        "--grobid-timeout",
        type=int,
        default=None,
        help="Per-attempt GROBID POST timeout (default 300).",
    )
    # 2026-09-13: surface the config-only disable_grobid key — machines
    # without a working GROBID install (e.g. no pdfalto on Windows)
    # otherwise pay a per-paper availability probe before the OD
    # fallback.
    p.add_argument(
        "--disable-grobid",
        dest="disable_grobid",
        action="store_true",
        default=False,
        help="Skip GROBID entirely and go straight to OpenDataLoader. "
        "For machines without a working GROBID server.",
    )
    # Phase 29: opt-out for OD fallback. By default, when GROBID
    # retries are exhausted the pipeline falls back to OpenDataLoader
    # (which doesn't need a server). Operators who want strict
    # legacy behaviour — visual-only stub on GROBID failure, no
    # OD retry — can set this flag.
    p.add_argument(
        "--disable-od-fallback",
        action="store_true",
        default=False,
        help="Disable automatic OpenDataLoader fallback when GROBID "
        "fails. Default: fall back to OD so JA/ZH papers still get "
        "real captions. Set this flag to restore legacy visual-stub "
        "behaviour.",
    )
    p.add_argument("--ocr-backend", type=str, default="paddleocr", choices=["paddleocr", "easyocr"])
    # Phase 27: multilingual OCR. Comma-separated list; EasyOCR accepts
    # multi-lang in a single Reader (downloads each model on first run),
    # PaddleOCR uses only the first and maps "ja" → "japan" internally.
    p.add_argument(
        "--ocr-lang",
        type=str,
        default="en",
        help="Comma-separated OCR language list, e.g. 'en', 'en,ja', "
        "'en,ja,ch_sim'. EasyOCR supports multi-lang; PaddleOCR uses "
        "the first lang only and maps internal names → engine-native "
        "(ja → japan, ch_sim → ch). Default 'en'.",
    )
    # Audit 2026-08-19 Phase 5C (M-9): ``--taxon-model`` accepts a small
    # allow-list. TaxoNERD ships exactly two ecology models (en_eco /
    # en_plus); spaCy-style core models are also valid for the legacy
    # regex fallback. Anything else is almost certainly a typo and
    # would crash mid-pipeline with a much less helpful error.
    p.add_argument(
        "--taxon-model",
        type=str,
        default="en_eco",
        choices=["en_eco", "en_plus", "en_core_web_sm", "en_core_sci_sm"],
        help="TaxoNERD / spaCy model name for the taxon recognizer "
        "(default en_eco). Must be one of the four values; anything "
        "else raises ValueError at parse time.",
    )
    p.add_argument(
        "--use-gpu",
        action="store_true",
        default=None,
        help="Enable GPU for OCR and neural modules. "
        "Default: auto-detect (True if CUDA available, else False).",
    )
    # Phase 28: caption→page lookup window for the GROBID path. Default
    # 2 matches the legacy ``caption_window`` config. Increase for
    # papers where figure numbers appear far from the figure (e.g.
    # body text far from plates).
    p.add_argument(
        "--caption-window",
        type=int,
        default=None,
        help="GROBID caption→page lookup window (default 2). Larger "
        "values help when figure numbers only appear in body text "
        "far from the actual figure (e.g. body pp. 1-10, plates "
        "pp. 40-60). 1..50.",
    )
    # Phase 28: OpenDataLoader path page-distance limit for caption↔
    # image pairing. Default 5 catches appendix-style layouts (plates
    # clustered at end, caption on adjacent page) without enlarging
    # enough to cause cross-plate theft.
    p.add_argument(
        "--od-caption-window",
        type=int,
        default=None,
        help="OpenDataLoader caption↔image page-distance limit "
        "(default 5). Controls the plate forward window, Fig. "
        "cross-page offsets, rescue hard cap (×4), and body-ref "
        "reconstruction window. Increase for appendix-style "
        "layouts. 1..200.",
    )
    p.add_argument(
        "--od-ocr-zoom",
        type=float,
        default=None,
        help="Render zoom for the OpenDataLoader full-page rescue OCR pass "
        "(default 2.0; non-positive or non-finite values fall back to 2.0)",
    )
    p.add_argument(
        "--image-decode-cache-mb",
        type=int,
        default=None,
        help="Cap in MB for the process-wide decoded-image LRU cache "
        "(default 256; 0 disables and clears the cache)",
    )
    p.add_argument(
        "--num-workers",
        type=int,
        default=4,
        help="Number of PDFs to process in parallel. Clamped to [1, 32]: "
        "values above 32 saturate GROBID / OCR / CUDA long before "
        "they help throughput, and 0 would crash ThreadPoolExecutor.",
    )
    p.add_argument("--min-panel-score", type=float, default=0.8)
    p.add_argument("--render-dpi", type=int, default=200)
    p.add_argument("--save-intermediate", action="store_true")
    # audit 2026-07-26: --use-yolo-figures was advertised in
    # requirements.txt but never wired into the CLI.
    p.add_argument("--use-yolo-figures", action="store_true")
    p.add_argument("--yolo-model-path", type=str, default=None)
    # Audit 2026-08-19 Phase 5C (M-9): ``--yolo-conf`` / ``--yolo-iou``
    # must reject values outside [0, 1] at parse time. A typo like
    # ``--yolo-conf 2.0`` previously slipped through to Ultralytics,
    # which then raised ``AssertionError: conf < 0 or conf > 1`` with
    # a stack trace that buried the user-facing message. ``FloatRange``
    # surfaces the constraint as a clean ``argparse`` error.
    p.add_argument(
        "--yolo-conf",
        type=FloatRange(0.0, 1.0),
        default=None,
        help="YOLO confidence threshold (0.0-1.0, default 0.25).",
    )
    p.add_argument(
        "--yolo-iou",
        type=FloatRange(0.0, 1.0),
        default=None,
        help="YOLO IoU threshold (0.0-1.0, default 0.45).",
    )
    # F7 (audit 2026-09-07): panel detector for the OpenDataLoader path.
    # "opencv" (default) = classical connected-component segmenter;
    # "yolo" = the radiolarian-panel-trained YOLO weights
    # (models/panel_detector_v1.pt, 24/24 on the Soeka validation
    # plates vs 8/24 for OpenCV). Requires --use-yolo-figures for the
    # model-path/device plumbing.
    p.add_argument(
        "--od-panel-detector",
        choices=("opencv", "yolo"),
        default=None,
        help="Panel detector for the OpenDataLoader path (default: opencv). "
        "'yolo' uses the radiolarian-panel-trained weights and requires "
        "--use-yolo-figures for model-path/device plumbing.",
    )
    p.add_argument("--sam2-checkpoint", type=str, default=None)
    p.add_argument("--sam2-model-cfg", type=str, default=None)
    p.add_argument("--sam2-grid-size", type=int, default=6)
    p.add_argument("--sam2-max-point-prompts", type=int, default=48)
    p.add_argument("--sam2-max-box-prompts", type=int, default=24)
    p.add_argument(
        "--use-neural-matcher",
        action="store_true",
        help=(
            "Enable the trained NeuralGraphMatcher. REQUIRES "
            "`--matcher-checkpoint-path` pointing to a .pt file produced by "
            "`scripts/train/train_matcher.py`. Without it, the matcher falls back "
            "to the heuristic path silently."
        ),
    )
    p.add_argument(
        "--matcher-checkpoint-path",
        type=str,
        default=None,
        help=(
            "Path to the trained matcher checkpoint. Without this, "
            "`--use-neural-matcher` is a no-op."
        ),
    )
    p.add_argument("--taxon-hf-model-path", type=str, default=None)
    p.add_argument("--taxon-lexicon-path", type=str, default=None)
    p.add_argument("--use-gemma4", action="store_true")
    p.add_argument(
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
    p.add_argument("--gemma-model-path", type=str, default=None)
    p.add_argument("--llama-model", type=str, default=None)
    p.add_argument("--llama-host", type=str, default="http://127.0.0.1:8080")
    p.add_argument("--llama-timeout-sec", type=int, default=120)
    p.add_argument("--ollama-model", type=str, default=None)
    p.add_argument("--ollama-host", type=str, default="http://127.0.0.1:11434")
    p.add_argument("--gemma-timeout-sec", type=int, default=120)
    p.add_argument("--gemma-conf-threshold", type=float, default=0.70)
    p.add_argument("--gemma-prompt-lang", type=str, default="zh", choices=["zh", "en"])
    # Phase 27: pin the LLM parse_caption system-prompt language. Default
    # ``auto`` lets the engine detect Hiragana / Katakana / CJK chars and
    # dispatch to the JA prompt when needed. Set explicitly to ``zh`` /
    # ``en`` / ``ja`` to override auto-detection.
    p.add_argument(
        "--llm-prompt-lang",
        type=str,
        default="auto",
        choices=["auto", "zh", "en", "ja"],
        help="Force the LLM parse_caption system-prompt language. "
        "Default 'auto' = detect from caption text. JA dispatches to a "
        "Japanese system prompt; otherwise the existing ZH prompt.",
    )
    p.add_argument(
        "--batch-isolation",
        dest="batch_isolation",
        type=str,
        default="subprocess",
        choices=["subprocess", "inprocess"],
        help="F19: 'subprocess' (default) processes each PDF in a "
        "dedicated worker process, so a native crash (PaddleOCR SIGSEGV) "
        "kills at most one paper instead of the whole batch and resume "
        "aggregates stay complete. 'inprocess' is the legacy behaviour.",
    )
    p.add_argument(
        "--batch-worker-timeout-sec",
        dest="batch_worker_timeout_sec",
        type=int,
        default=None,
        help="Kill a hung batch worker subprocess after this many seconds "
        "(default: adaptive — 3600s + 120s per PDF page, capped at 14400s; "
        "large scanned books used to hit the old flat 3600s default)",
    )
    # 2026-09-13: high-parallelism guardrails (8-16 subprocess workers).
    p.add_argument(
        "--batch-worker-memory-mb",
        dest="batch_worker_memory_mb",
        type=int,
        default=2048,
        help="Per-worker RAM estimate (MB) for the batch start-time "
        "worker cap: workers = min(num-workers, 0.8*total-RAM/estimate). "
        "Each subprocess worker loads torch + OCR + SAM2 (1.5-2.5 GB "
        "observed). 0 disables the guard. Default 2048.",
    )
    p.add_argument(
        "--llm-global-max-concurrent",
        dest="llm_global_max_concurrent",
        type=int,
        default=0,
        help="Divide the LLM API budget across batch workers: each "
        "worker's llm_max_concurrent becomes global/num-workers. Prevents "
        "16 workers × 8 calls = 128 simultaneous API requests (429 "
        "storms). 0/unset = auto cap of 32 total in-flight calls; pass a "
        "large value (e.g. 999) for a truly unbounded run.",
    )
    p.add_argument(
        "--batch-spawn-stagger-sec",
        dest="batch_spawn_stagger_sec",
        type=_finite_float,
        default=-1.0,
        help="Seconds between the initial wave of subprocess spawns. "
        "-1 = auto (15s when 8+ workers, else 0) so N torch/OCR/SAM2 "
        "initializations don't collide on disk/CPU. 0 disables.",
    )
    p.add_argument("--gemma-no-4bit", action="store_true")
    p.add_argument("--gemma-no-bfloat16", action="store_true")
    # Anthropic-compatible cloud API parameters. Every flag keeps its
    # pre-F17 vendor-branded spelling as a hidden alias so existing
    # command lines keep working (F17).
    p.add_argument(
        "--llm-api-key",
        "--MiniMax-api-key",
        dest="llm_api_key",
        type=str,
        default=None,
        help="Cloud API subscription key. Resolution order: this flag > "
        "saved API settings (~/.rlpe/llm_api.json) > ANTHROPIC_API_KEY env.",
    )
    p.add_argument(
        "--llm-base-url",
        "--MiniMax-endpoint",
        dest="llm_base_url",
        type=str,
        default=None,
        help="Anthropic-compatible API endpoint (no vendor default; "
        "resolution: flag > saved settings > ANTHROPIC_BASE_URL env).",
    )
    p.add_argument(
        "--llm-model",
        "--MiniMax-model",
        dest="llm_model",
        type=str,
        default=None,
        help="Model name, e.g. the vendor's model string (resolution: "
        "flag > saved settings > ANTHROPIC_MODEL env).",
    )
    p.add_argument(
        "--llm-profile",
        dest="llm_profile",
        type=str,
        default=None,
        help="Activate a named provider preset saved in the API settings "
        "(~/.rlpe/llm_api.json, managed in the Web/GUI API tab) for this "
        "run without changing the saved active preset. The preset's "
        "base_url/api_key/model are applied for this run only.",
    )
    p.add_argument(
        "--llm-max-concurrent",
        "--MiniMax-max-concurrent",
        dest="llm_max_concurrent",
        type=int,
        default=8,
    )
    p.add_argument(
        "--llm-timeout-sec",
        "--MiniMax-timeout-sec",
        dest="llm_timeout_sec",
        type=int,
        default=120,
    )
    p.add_argument(
        "--llm-max-retries",
        "--MiniMax-max-retries",
        dest="llm_max_retries",
        type=int,
        default=3,
    )
    p.add_argument(
        "--llm-no-thinking",
        "--MiniMax-no-thinking",
        dest="llm_no_thinking",
        action="store_true",
        help="Explicitly disable extended thinking (kept for backward "
        "compatibility; thinking is already OFF by default — see "
        "--llm-enable-thinking)",
    )
    p.add_argument(
        "--llm-enable-thinking",
        "--MiniMax-enable-thinking",
        dest="llm_enable_thinking",
        action="store_true",
        help="Opt in to extended thinking (default: OFF — slower, more "
        "conservative responses, ~1k extra tokens per call)",
    )
    p.add_argument(
        "--llm-thinking-budget",
        "--MiniMax-thinking-budget",
        dest="llm_thinking_budget",
        type=int,
        default=1024,
        help="Thinking token budget per call when thinking is enabled (default: 1024)",
    )
    p.add_argument(
        "--llm-max-output-tokens",
        "--MiniMax-max-output-tokens",
        dest="llm_max_output_tokens",
        type=int,
        default=2048,
    )
    p.add_argument(
        "--llm-adaptive-thinking-max-tokens",
        dest="llm_adaptive_thinking_max_tokens",
        type=int,
        default=16384,
        help="Ceiling for the one-shot max_tokens escalation when a thinking-only response is truncated (default: 16384)",
    )
    p.add_argument(
        "--llm-fallback-default",
        "--MiniMax-fallback-default",
        dest="llm_fallback_default",
        type=str,
        default="rules",
        choices=["gemma4", "rules", "stop", "retry"],
        help="Headless fallback when --no-interactive",
    )
    p.add_argument(
        "--llm-interactive",
        "--MiniMax-interactive",
        dest="llm_interactive",
        action="store_true",
        help="Enable interactive popup prompt on API error (CLI)",
    )
    p.add_argument(
        "--deterministic",
        action="store_true",
        help="Force temperature=0 / do_sample=False and seed Python + "
        "numpy + torch RNGs to 42 so two consecutive runs on the same "
        "paper produce identical species lists. Off by default "
        "(production stays stochastic for higher recall).",
    )
    p.add_argument(
        "--deterministic-seed",
        type=int,
        default=42,
        help="Seed value for --deterministic (default 42).",
    )
    # Audit 2026-09-03 (BLOCKER-#2): default flipped to ``api_redacted``.
    # Use ``--data-outbound-policy=api_full --i-understand-data-leaves-my-machine``
    # to opt in to sending full PDF / panel / caption to LLM.
    p.add_argument(
        "--data-outbound-policy",
        type=str,
        default="api_redacted",
        choices=["api_full", "api_redacted", "local_only"],
        help="What data is sent to the LLM backend. Defaults to "
        "api_redacted (caption truncated to 200 chars, panel image "
        "downscaled to 256x256) which gives ~92% species recall per "
        "Round 6 OA validation. Use api_full for the high-resolution "
        "morphology pass — REQUIRES --i-understand-data-leaves-my-machine "
        "to confirm the user understands the full verbatim PDF payload "
        "leaves the machine. Use local_only to skip all remote LLM "
        "calls.",
    )
    p.add_argument(
        "--i-understand-data-leaves-my-machine",
        dest="data_outbound_opt_in",
        action="store_true",
        help="Required opt-in flag when --data-outbound-policy=api_full. "
        "Acknowledges that full panel images, full captions, OCR text, "
        "and GROBID paragraphs will be sent to the LLM cloud. Sets "
        "RLPE_DATA_OUTBOUND_OPT_IN=1 for the duration of the run.",
    )
    p.add_argument("--use-geology-llm", action="store_true")
    p.add_argument(
        "--use-geo-vision",
        action="store_true",
        help="Enable multi-modal MiniMax-M3 vision extraction of "
        "geology fields (lithology, formation, country, Ma, biozone) "
        "from stratigraphic column / litholog / paleogeographic-map "
        "/ range-chart figures. Off by default (avoids LLM API cost).",
    )
    p.add_argument(
        "--geo-vision-figure-types",
        default=None,
        help="Comma-separated figure-type allowlist for geo-vision. "
        "Default: strat_column,litholog_column,paleogeographic_map,range_chart. "
        "Use e.g. 'range_chart' alone to focus on species distribution.",
    )
    p.add_argument(
        "--use-llm-stage3",
        action="store_true",
        help="Enable LLM Stage 3 panel bbox detection + crop enrichment. "
        "Off by default; requires LLM API access.",
    )
    p.add_argument(
        "--llm-multi-plate-enrich",
        action="store_true",
        help="Round 7 second-pass LLM multi-plate enrichment. Fires when "
        "OD dropped a plate's caption-image pairing (e.g. Bandini 2011 "
        "Plate 7-9): asks LLM to extract the panel list from the plate "
        "image + page-level caption. Off by default (avoids LLM API cost).",
    )
    p.add_argument(
        "--llm-stage-6",
        "--no-llm-stage-6",
        dest="llm_stage_6",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Audit 2026-08-02: enable Stage 6 LLM morphology extraction. "
        "When set, the pipeline sends each unique (paper, species) "
        "caption or Description-section excerpt to LLM and emits a "
        "MorphologyRecord (test shape, segments, pores, spines, "
        "diagnostic features). Off by default (opt-in due to API "
        "cost). Use --no-llm-stage-6 to explicitly disable.",
    )
    p.add_argument(
        "--llm-morphology-max-species-per-paper",
        type=int,
        default=None,
        help="Audit 2026-08-02: cap how many species per paper Stage 6 "
        "calls LLM for (default 100). Lower to control API cost on "
        "papers with many panels.",
    )
    # ---- OpenDataLoader PDF parser (replaces GROBID) -----------------------
    p.add_argument(
        "--use-opendataloader",
        action="store_true",
        help="Use OpenDataLoader-pdf for figure/caption extraction "
        "(no GROBID server needed). Default off.",
    )
    # ---- LLM 5-stage engine -------------------------------------------------
    p.add_argument(
        "--llm-enhanced-mode",
        action="store_true",
        default=None,
        help="Enable the LLM 5-stage semantic engine (opt-in: off unless this flag is given or an LLM vision flag such as --llm-per-panel / --use-llm-stage-3 / --llm-multi-plate-enrich implies it; --no-llm-enhanced-mode wins)",
    )
    p.add_argument(
        "--llm-disable-stage",
        type=int,
        action="append",
        default=[],
        choices=[1, 2, 3, 4, 5],
        help="Disable a specific LLM stage (1=caption, 2=classify, 3=segment, 4=match, 5=critique). "
        "Can be passed multiple times.",
    )
    p.add_argument(
        "--llm-match-samples",
        type=int,
        default=1,
        help="Number of self-consistency samples for stage 4 (default 1)",
    )
    p.add_argument(
        "--llm-match-batch-size",
        type=int,
        default=None,
        help="Stage 4 batch size: group this many panels per LLM call "
        "(default 1 = one match_panel call per panel; >1 uses one "
        "multi-image match_panels_batch call per group)",
    )
    p.add_argument(
        "--llm-per-panel-batch-size",
        type=int,
        default=None,
        help="Stage 4.5 batch size: group this many panels per LLM call "
        "(default 1 = one infer_panel call per panel; >1 uses one "
        "multi-image identify_panels_batch call per group)",
    )
    p.add_argument(
        "--llm-batch-caption-parse",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Parse figure captions in batches of <=6 per LLM call "
        "(default on; --no-llm-batch-caption-parse to disable)",
    )
    p.add_argument(
        "--llm-prompt-caching",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Emit Anthropic cache_control breakpoints on the system prompt "
        "and the stable user-prompt prefix (default on; auto-disabled if the "
        "provider rejects the field)",
    )
    # ---- Stage 4.5: per-panel LLM vision species ID (opt-in) ----------------
    # Threshold / cap defaults mirror the PipelineConfig defaults so the
    # CLI and the YAML/GUI paths agree when no flag is passed.
    p.add_argument(
        "--llm-per-panel",
        dest="llm_per_panel",
        action="store_true",
        default=False,
        help="Enable Stage 4.5: per-panel LLM vision species ID (default off).",
    )
    p.add_argument(
        "--no-llm-per-panel",
        dest="llm_per_panel",
        action="store_false",
        help="Disable Stage 4.5 (explicit opt-out).",
    )
    p.add_argument(
        "--llm-per-panel-min-conf",
        type=float,
        default=0.55,
        help="Minimum LLM confidence to overwrite regex species (default 0.55).",
    )
    p.add_argument(
        "--llm-per-panel-max-per-figure",
        type=int,
        default=20,
        help="Cap Stage 4.5 calls per figure (default 20).",
    )
    p.add_argument(
        "--llm-per-panel-max-per-paper",
        type=int,
        default=200,
        help="Cap Stage 4.5 calls per paper (default 200).",
    )
    p.add_argument(
        "--llm-diagnostic-dir",
        type=str,
        default=None,
        help="Dump every LLM call (system prompt + image + result) to this directory for debugging.",
    )
    p.add_argument(
        "--llm-retry-without-thinking",
        dest="llm_retry_without_thinking",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="If a LLM call returns empty, retry once with extended "
        "thinking disabled (default: ON). Disable on slow or "
        "constrained backends where the second call is too "
        "expensive to be worth the chance of recovery.",
    )
    p.add_argument(
        "--llm-skip-match-on-empty-caption",
        dest="llm_skip_match_on_empty_caption",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Skip LLM stage 4 (panel matching) when the caption "
        "parser returned no (label->species) pairs (default: "
        "ON). Disable if you want LLM to attempt visual-only "
        "matching for figures with no caption parseable "
        "structure.",
    )
    # ---- Paleobiology Database (opt-in) -------------------------------------
    p.add_argument(
        "--use-paleodb",
        action="store_true",
        help="Look up matched species against the Paleobiology Database "
        "(taxonomy + occurrence records). Off by default.",
    )
    # Audit 2026-09-07: expose config-only keys that previously had no
    # CLI wiring (read by pipeline but only settable via JSON config).
    p.add_argument(
        "--no-llm-first",
        action="store_true",
        help="Disable the LLM-first extraction path and use the "
        "classical CV+rules pipeline exclusively.",
    )
    p.add_argument(
        "--resume",
        action="store_true",
        help="Skip papers that have a checkpoint marker from a previous "
        "run (useful for resuming interrupted batch jobs).",
    )
    p.add_argument(
        "--no-cross-figure-linker",
        action="store_true",
        help="Disable the cross-figure linker (strat column / map / "
        "range chart linkage). On by default.",
    )
    # F14 (audit 2026-09-07): expose the 4xx fallback backend selection
    # (Phase 61 Plan 4 Bug 4.10 implemented ``set_fallback_backend`` but
    # no entry point could configure it).
    p.add_argument(
        "--fallback-llm-backend",
        type=str,
        default=None,
        help="LLM backend to switch to when a 4xx error occurs "
        "(e.g. 'llamacpp' or 'ollama'). Requires the target backend "
        "to be properly configured.",
    )
    p.add_argument(
        "--paleodb-max-occurrences",
        type=int,
        default=25,
        help="Max occurrence records per species (default 25).",
    )
    p.add_argument(
        "--paleodb-endpoint",
        type=str,
        default=None,
        help="PBDB API base URL (default https://paleobiodb.org/data1.2).",
    )
    p.add_argument(
        "--paleodb-cache-dir",
        type=str,
        default=None,
        help="Directory for PBDB JSON cache (default ~/.cache/rlpe/paleodb).",
    )
    p.add_argument(
        "--paleodb-offline",
        action="store_true",
        help="Never make network calls to PBDB (cache-only).",
    )
    # ---- GBDB offline reference index (opt-in) ------------------------------
    p.add_argument(
        "--use-gbdb",
        action="store_true",
        help="Attach offline GBDB (Geobiodiversity Database) reference data "
        "(taxonomy + Chinese-locality occurrences) to each row's metadata. "
        "Complements --use-paleodb. Requires a locally built index "
        "(python -m rlpe.gbdb build).",
    )
    p.add_argument(
        "--gbdb-db-path",
        type=ExpandUserPath,
        default=None,
        help="Path to the GBDB SQLite index (default ~/.cache/rlpe/gbdb/gbdb.sqlite3).",
    )
    p.add_argument(
        "--gbdb-max-occurrences",
        type=int,
        default=25,
        help="Max GBDB occurrence records per species (default 25).",
    )
    p.add_argument("--export-csv", type=ExpandUserPath, default=None)
    # 2026-09-12: flat species×geology×image summary table — the
    # operator-facing deliverable (one row per panel, geology flattened).
    p.add_argument(
        "--export-summary",
        type=ExpandUserPath,
        default=None,
        help="Flat summary table (.csv or .xlsx): one row per species "
        "panel with age/locality/country/coordinates columns joined from "
        "the geology dims.",
    )
    p.add_argument("--export-json", type=ExpandUserPath, default=None)
    p.add_argument("--export-jsonl", type=ExpandUserPath, default=None)
    return p


def _finite_float(value: str) -> float:
    """argparse type that rejects NaN/Inf before they reach time.sleep()."""
    parsed = float(value)
    if not math.isfinite(parsed):
        raise argparse.ArgumentTypeError("must be a finite number")
    return parsed
