"""Batch-level engine composition (2026-11-24).

A run whose LLM runtime dies degrades figure by figure to the classical
engine with only a log line. The per-row label changes
(``metadata.extraction_method``), but nothing at batch level says "this
batch is mostly fallback", and the classical path's gold F1 is far below
the LLM path's. ``engine_mix`` turns the per-row labels into one batch
statistic that the pipeline writes into ``run_output.json`` /
``manifest.json`` and ``production/ops/run_release.py`` gates on.

The label vocabulary grew organically (``extraction_method`` names the
engine — llm_first, heuristic, multi_plate_enrich, range_chart_vision… —
while ``extraction_source`` names the frontend/path). The engine label is
preferred; rows that only carry a source are reported under it so nothing
is silently folded into "other".
"""

from __future__ import annotations

from collections import Counter
from typing import Any

# labels that mean "no LLM read this figure" — the classical CV path
CLASSICAL_MARKERS = ("heuristic", "classical", "positional", "rule_based")
UNSTAMPED = "unstamped"


def engine_label(md: dict[str, Any] | None) -> str:
    """The label a row carries for the engine that produced it."""
    md = md if isinstance(md, dict) else {}
    method = str(md.get("extraction_method") or "").strip()
    if method:
        return method
    source = str(md.get("extraction_source") or "").strip()
    return source or UNSTAMPED


def is_classical(label: str) -> bool:
    low = label.lower()
    return any(marker in low for marker in CLASSICAL_MARKERS)


def engine_mix(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """``{"n_rows", "by_engine", "classical_share", "unstamped_share"}``.

    Shares are rounded to 4 decimals; an empty batch reports zeros.
    """
    counts = Counter(engine_label(r.get("metadata") if isinstance(r, dict) else None) for r in rows)
    n = sum(counts.values())
    classical = sum(v for k, v in counts.items() if is_classical(k))
    unstamped = counts.get(UNSTAMPED, 0)
    return {
        "n_rows": n,
        "by_engine": dict(counts.most_common()),
        "classical_share": round(classical / n, 4) if n else 0.0,
        "unstamped_share": round(unstamped / n, 4) if n else 0.0,
    }
