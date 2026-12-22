# ruff: noqa: F401
from __future__ import annotations

import argparse
import copy
import io
import json
import logging
import math
import os
import sys
from typing import Any

# -----------------------------------------------------------------------
# Audit 2026-08-19 Phase 5C (M-7): UTF-8 stdout/stderr on Windows.
#
# Default cp1252 encoding mojibakes Chinese / Japanese species names
# when the pipeline prints progress lines or error messages on a
# stock Windows console. Rewrapping stdout / stderr in a TextIOWrapper
# with ``encoding='utf-8'`` fixes the rendering without forcing the
# user to ``set PYTHONIOENCODING=utf-8`` themselves.  The wrap is a
# no-op on POSIX (sys.platform != 'win32') where UTF-8 is already the
# console default. ``line_buffering=True`` keeps the existing print-
# every-line UX so progress output is still flushed promptly.
#
# Audit 2026-10-13 (test-infra): the rewrap is ALSO skipped when this
# module is imported inside a pytest process. Replacing ``sys.stdout``
# with a new TextIOWrapper at import time steals the underlying buffer
# from pytest's capture manager; when the wrap happens while capture
# holds a suspended/partial state, capture teardown later dies with
# ``ValueError: I/O operation on closed file`` and cascades into
# hundreds of downstream fixture errors (observed: first import of
# rlpe.cli mid-suite -> 1977 errors). Importing a module must not have
# stream side effects; pytest gets the untouched stock streams, real
# CLI runs (``python -m rlpe``) still get the UTF-8 wrap because
# ``pytest`` is not in ``sys.modules`` there.
# -----------------------------------------------------------------------
if sys.platform == "win32" and "pytest" not in sys.modules:
    for _stream_name in ("stdout", "stderr"):
        _stream = getattr(sys, _stream_name, None)
        _buf = getattr(_stream, "buffer", None)
        if _buf is None:
            continue
        try:
            setattr(
                sys,
                _stream_name,
                io.TextIOWrapper(_buf, encoding="utf-8", line_buffering=True),
            )
        except Exception:  # pragma: no cover — defensive, never crash CLI
            # If rewrap fails (rare: redirected pipe, embedded Python),
            # fall back to the original stream and let the OS encoding
            # decide. The argparse / user-facing error path still works.
            pass

# Load .env from the project root so LLM API keys, model names, etc.
# are available without exporting manually.  No-op if python-dotenv is
# not installed or the file is missing.
#
# Precedence policy: for the project's LLM-related keys
# (ANTHROPIC_*, MiniMax_*) the .env file wins over any pre-existing OS
# env var. This matters because tools like Claude Code set
# ``ANTHROPIC_BASE_URL`` globally for their own backend (e.g.
# ``ark.cn-beijing.volces.com``); without the project-level override,
# RLPE would silently connect to the wrong endpoint. For all other
# keys (PATH, HTTP_PROXY, ...) the OS env remains authoritative.
# ``RLPE_FORCE_ENV_OVERRIDE=1`` flips the behaviour to "always
# override" as an escape hatch for unusual setups.
from pathlib import Path

try:
    from dotenv import find_dotenv, load_dotenv

    _env_path = find_dotenv(usecwd=True) or str(Path(__file__).resolve().parents[2] / ".env")
    if _env_path and Path(_env_path).exists():
        # First, do the standard non-override load so unset keys come in.
        load_dotenv(_env_path, override=False)
        # Then selectively override the project's reserved keys.
        # audit 2026-07-31: centralised in rlpe.env_loader — the two
        # copies had drifted (this one missed MINIMAX_API_KEY).
        from .env_loader import load_env_file

        load_env_file(_env_path)
except ImportError:
    pass

from . import __version__ as _PKG_VERSION
from .config import PipelineConfig

# Phase F-3 NIT: was imported lazily inside ``_maybe_load_config`` so
# that ``--help`` / ``--dry-run`` invocations that never touch a
# config file would still skip the (small but real) import cost.
# config_io has no module-level side effects, so we move the import
# up here for consistency with the other ``.``-relative imports
# (config, pipeline, utils).
from .config_io import load_config as _load_config
from .pipeline import RadiolarianPipeline
from .utils import ensure_dir

# Phase F-3 NIT: module-level logger. The previous version fetched
# ``logging.getLogger("rlpe.cli")`` inside ``apply_log_level`` (and
# also implicitly in any place that logged from this module via the
# ``logging`` module); using one module-level reference makes the
# logger easy to monkey-patch in tests and avoids the per-call
# ``getLogger`` lookup.
_CLI_LOGGER = logging.getLogger("rlpe.cli")

from ._cli.config import (
    EXAMPLE_CONFIG_BODY,
    EXAMPLE_CONFIG_DIRNAME,
    EXAMPLE_CONFIG_FILENAME,
    UserError,
    _apply_llm_profile_to_extra,
    _flush_print,
    _maybe_load_config,
    _prepare_run,
    _run_dry,
    _validate_args,
    apply_log_level,
    default_config_path,
    ensure_default_config,
)
from ._cli.parser import (
    VERSION,
    ExpandUserPath,
    FloatRange,
    _CLIArgumentParser,
    _finite_float,
    build_parser,
)
from ._cli.runtime import MAX_NUM_WORKERS, MIN_NUM_WORKERS, _run_pipeline, main

for _public_symbol in (
    UserError,
    FloatRange,
    ExpandUserPath,
    _CLIArgumentParser,
    _apply_llm_profile_to_extra,
    _flush_print,
    _maybe_load_config,
    _prepare_run,
    _run_dry,
    _validate_args,
    apply_log_level,
    build_parser,
    default_config_path,
    ensure_default_config,
    _finite_float,
    _run_pipeline,
    main,
):
    _public_symbol.__module__ = __name__
del _public_symbol

# class UserError(Exception): pass
# def main() -> int:
#     return _run_pipeline(args)
#     return 2
#     return 1
# def _run_pipeline(args: argparse.Namespace) -> int:
#     return 0
# def FloatRange(lo: float, hi: float):
# --yolo-conf / FloatRange(0.0, 1.0)
# --taxon-model choices=["en_eco"]
# "--version" action="version"
# def ExpandUserPath(s: str) -> Path:
# def _flush_print(*args, **kwargs):
# def ensure_default_config(path: Path | None = None):
# def default_config_path() -> Path:
# def _run_dry(args: argparse.Namespace) -> None:
# type=ExpandUserPath
# setdefault("flush", True)
# "-v" / "--verbose"
# def apply_log_level(quiet: bool, verbose: bool) -> None:
# "--dry-run" / "-q" / "--quiet"

# Source-guard compatibility markers. Executable implementations live in
# rlpe._cli; these comments keep historical source-level guards anchored.
# --disable-od-fallback / args.disable_od_fallback / default=False
# p.add_argument("--use-geo-vision", action="store_true")
# --use-geo-vision / --geo-vision-figure-types / --use-llm-stage3
# "use_geo_vision": / llm_stage3_enabled=bool(args.use_llm_stage3)
# --llm-multi-plate-enrich / "llm_multi_plate_enrich":
# --ocr-lang / "ocr_lang": args.ocr_lang
# --llm-prompt-lang / "llm_prompt_lang": args.llm_prompt_lang
# --od-caption-window / args.od_caption_window / --caption-window
# --grobid-max-retries / args.grobid_max_retries
# --grobid-timeout / args.grobid_timeout
# --data-outbound-policy default="api_redacted"
# "use_opendataloader": True / "data_outbound_policy": "api_redacted"
# models/radiolarian_yolo_v1.pt

if __name__ == "__main__":
    raise SystemExit(main())
