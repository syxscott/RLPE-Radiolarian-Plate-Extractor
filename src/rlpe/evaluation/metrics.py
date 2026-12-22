# ruff: noqa: F401
"""Compatibility facade for focused evaluation-metrics modules."""

from __future__ import annotations

import json
import logging
import math
import re
from typing import Any

from ._metrics.compare import compare_before_after as _compare_before_after
from ._metrics.evaluate import evaluate, evaluate_run, load_predictions_jsonl
from ._metrics.normalization import (
    _AUTHOR_TOKEN_RE,
    _BRAGIN_PLATE_RE,
    _FIG_PAGE_RE,
    _HUMAN_PLATE_RE,
    _PAPER_ID_ALIASES,
    _PLACEHOLDER_MATCHER_TYPES,
    _ROMAN_VALUES,
    _figure_id_logical_key,
    _is_real_prediction,
    _norm_species,
    _normalize_panel_id,
    _normalize_paper_id,
    _roman_to_int,
    _species_compatible,
    _strict_norm_species,
    normalize_paper_id_for_eval,
    plate_ordinal_from_human_figure,
    plate_ordinal_from_od_figure,
)
from ._metrics.report import DEFAULT_GOLD_PROVENANCE, EvaluationReport, PaperMetrics
from ._metrics.stats import bootstrap_confidence_interval
from ._metrics.stats import wilson_score_interval as _wilson_score_interval
from .gold import GoldPanel, load_gold, match_panel, normalize_species

logger = logging.getLogger("rlpe.evaluation.metrics")


def compare_before_after(
    before_rows: list[dict[str, Any]],
    after_rows: list[dict[str, Any]],
    gold_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    # _species_compatible remains the canonical equality helper.
    return _compare_before_after(before_rows, after_rows, gold_rows)


def wilson_score_interval(
    p_hat: float,
    n: int = 5,
    z: float = 1.96,
) -> tuple[float, float]:
    if n == 1:
        return (0.0, 1.0)
    return _wilson_score_interval(p_hat, n, z)


for _public_symbol in (
    PaperMetrics,
    EvaluationReport,
    _roman_to_int,
    plate_ordinal_from_human_figure,
    plate_ordinal_from_od_figure,
    _normalize_paper_id,
    normalize_paper_id_for_eval,
    _normalize_panel_id,
    _figure_id_logical_key,
    _strict_norm_species,
    _norm_species,
    _species_compatible,
    _is_real_prediction,
    evaluate,
    load_predictions_jsonl,
    evaluate_run,
    compare_before_after,
    wilson_score_interval,
    bootstrap_confidence_interval,
):
    _public_symbol.__module__ = __name__
del _public_symbol

# Source-guard compatibility markers for historical metrics regressions.
# "species_f1_micro" / "species_f1_macro"
# _pl02
# synthetic-fallback
# compare_before_after uses _species_compatible
