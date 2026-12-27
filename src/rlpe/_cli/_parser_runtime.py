"""Small CLI argument groups kept out of the main parser builder."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .parser import argparse


def _add_ocr_worker_arguments(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--ocr-worker-pool-size",
        type=int,
        default=2,
        help="Number of long-lived isolated OCR workers. 0 uses the legacy "
        "one-shot subprocess path. Default: 2.",
    )
    p.add_argument(
        "--ocr-worker-gpu-id",
        type=int,
        default=0,
        help="CUDA device index used by isolated OCR workers. Default: 0.",
    )


def _add_reasoning_effort_argument(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--llm-reasoning-effort",
        type=str,
        default=None,
        choices=["low", "high", "xhigh"],
        help="Local llama.cpp reasoning effort. Qwen4 supports low, high, "
        "and xhigh (highest). Ignored by backends without reasoning control.",
    )
