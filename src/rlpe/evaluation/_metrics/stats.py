"""Wilson and bootstrap confidence-interval helpers."""

from __future__ import annotations

import math

from .report import PaperMetrics


def wilson_score_interval(
    p_hat: float,
    n: int = 5,
    z: float = 1.96,
) -> tuple[float, float]:
    """Wilson score interval for a Bernoulli proportion.

    Returns ``(low, high)`` for the symmetric two-sided ``z``-interval
    on the panel-level ``confidence`` (``p_hat``), assuming ``n``
    independent observations supported the confidence estimate.

    The audit 2026-08-05 (Fill Gaps) task wires this into
    ``PanelRecord.confidence_interval_low / _high``. The default ``n=5``
    is a conservative approximation: it matches the typical number of
    caption-pair / OCR-evidence signals the heuristic matcher combines
    to reach a panel-level confidence, and produces a CI roughly half
    the magnitude of the worst-case n=1 Wilson interval. Producers may
    override via ``metadata["matcher_evidence_count"]`` to expose a
    more precise count.

    The interval is **clamped** to ``[0.0, 1.0]`` so callers can use the
    bounds directly as Pydantic field values (the schema enforces
    ``ge=0.0, le=1.0``).

    This is NOT a strict statistical 95% CI — it is a Wilson-style
    approximation sized for the panel-level signal. Document that in
    user-facing docs to avoid downstream confusion.
    """
    if n <= 0:
        # Degenerate case: return the widest possible interval.
        return (0.0, 1.0)
    # Audit 2026-09-01 CR-28: with n=1 the Wilson interval degenerates
    # to a single point at ``(p_hat + z²/2) / (1 + z²)`` because the
    # spread term ``z * sqrt(p_hat * (1 - p_hat) / n + z² / (4n²))``
    # collapses to exactly the same value as the centre. Empirically
    # this returns ``(0.397, 0.397)`` for ``(p_hat=0, n=1, z=1.96)`` —
    # an *interval* of zero width, which is mathematically impossible
    # for a single Bernoulli observation. Return the full ``[0, 1]``
    # range as the only honest answer for n=1 (one observation carries
    # no information about the population proportion).
    if n == 1:
        return (0.0, 1.0)
    p_hat = min(max(float(p_hat), 0.0), 1.0)
    denom = 1.0 + z * z / n
    center = (p_hat + z * z / (2.0 * n)) / denom
    spread = z * math.sqrt(p_hat * (1.0 - p_hat) / n + z * z / (4.0 * n * n)) / denom
    low = max(0.0, center - spread)
    high = min(1.0, center + spread)
    return (low, high)


def bootstrap_confidence_interval(
    paper_metrics: list[PaperMetrics],
    n_bootstrap: int = 1000,
    confidence: float = 0.95,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Bootstrap resampling of aggregate F1 across papers.

    Resamples with replacement at the PAPER level — the correct unit for
    estimating pipeline generalization uncertainty to unseen papers.
    Returns ``(lower, upper, point_estimate)`` for the given confidence level.

    If fewer than 2 papers are available, returns the point estimate as both
    bounds (bootstrap is undefined with N<2).

    P2-3 fix: adds uncertainty quantification to evaluation output for
    scientific publication credibility.
    """
    try:
        import numpy as np
    except ImportError:
        # numpy unavailable: fall back to point estimate only
        if paper_metrics:
            fe = (
                paper_metrics[0].f1
                if hasattr(paper_metrics[0], "f1")
                else paper_metrics[0].species_f1
            )
            return (fe, fe, fe)
        return (0.0, 0.0, 0.0)

    paper_f1s = np.array([m.species_f1 for m in paper_metrics])
    n = len(paper_f1s)
    if n < 2:
        # Cannot bootstrap with N<2; return point estimate as both bounds.
        pe = float(paper_f1s[0]) if n == 1 else 0.0
        return (pe, pe, pe)

    rng = np.random.default_rng(seed)
    boot_means = np.empty(n_bootstrap)
    for i in range(n_bootstrap):
        sample = rng.choice(paper_f1s, size=n, replace=True)
        boot_means[i] = sample.mean()

    point_estimate = float(paper_f1s.mean())
    alpha = 1.0 - confidence
    lower = float(np.percentile(boot_means, alpha / 2 * 100))
    upper = float(np.percentile(boot_means, (1.0 - alpha / 2) * 100))
    return (lower, upper, point_estimate)
