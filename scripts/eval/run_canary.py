#!/usr/bin/env python3
"""Canary batch gate (W3 A9, 2026-11-01).

The batch-level statistical acceptance test: a production batch must
embed frozen canary papers (gold_manual 9 + the calibration set once
it lands); after the batch runs, THIS script scores the canary rows
against the human gold and decides PASS/FAIL with a Wilson lower
bound — plus drift detection from the accumulated control log.

Decision rule (fail-closed):
  * extract the batch's rows for canary papers (paper_id match)
  * score with the standard evaluator against the manual gold; the
    scored set is the rows that would SHIP (emit_band auto_accept /
    annotate_only) — tp/fp are summed over the per-paper metrics
  * PASS iff point precision >= --min-precision (default 0.99) AND its
    Wilson LOWER bound >= --min-wilson-lower (default 0.95) AND at least
    --min-rows scored — otherwise FAIL (the batch's accepted band must
    not ship until the cause is fixed). An empty scored batch FAILS.
  * every run appends to the control log (--log) with the per-channel
    contradiction rate so successive batches form an SPC chart; a
    rate jump > --drift-sigma * running sigma sets `drift: true`
    (investigate, don't auto-ship)

Usage:
    python scripts/eval/run_canary.py batch_matches_verified.jsonl \
        --gold-manual data/gold_manual \
        --min-precision 0.99 --min-wilson-lower 0.95 --min-rows 50 \
        --log work/canary_control_log.jsonl

(The canary papers are the papers in --gold-manual; there is no separate
selector. --min-rows 50 is a floor, not a promise: with zero errors the
Wilson lower bound is n/(n+3.84), so 0.95 needs >= 73 scored rows.)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from rlpe.evaluation import evaluate  # noqa: E402
from rlpe.evaluation.gold import load_gold_dir  # noqa: E402


def wilson_lower(tp: int, n: int, z: float = 1.96) -> float:
    """Wilson score interval LOWER bound (95% default)."""
    if n == 0:
        return 0.0
    p = tp / n
    denom = 1 + z * z / n
    centre = p + z * z / (2 * n)
    margin = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return max(0.0, (centre - margin) / denom)


def _batch_fingerprint(batch: list[dict]) -> str:
    """Stable id for a batch: the same content always hashes the same."""
    h = hashlib.sha1(usedforsecurity=False)
    rows = sorted(
        (
            str(r.get("paper_id")),
            str(r.get("figure_id")),
            str(r.get("panel_id")),
            str(r.get("species")),
        )
        for r in batch
        if isinstance(r, dict)
    )
    for key in rows:
        h.update(json.dumps(key, ensure_ascii=False).encode("utf-8"))
    return h.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", type=Path, help="the batch's verified matches.jsonl")
    # 2026-12-14 (scripts P2-11): both defaults were CWD-relative, so running the
    # gate from another directory looked for gold in that directory and dropped
    # the control log there. Anchor them to the repository.
    parser.add_argument(
        "--gold-manual",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "data" / "gold_manual",
    )
    parser.add_argument("--min-precision", type=float, default=0.99)
    parser.add_argument(
        "--min-wilson-lower",
        type=float,
        default=0.95,
        help="Wilson LOWER-bound floor. The old hard 0.99 lower bound "
        "needs n>=381 scored species even at zero errors (unsatisfiable "
        "for small canary slices -> permanently red gate). With zero "
        "errors the lower bound is n/(n+3.84), so 0.95 needs n>=73 "
        "scored rows; --min-rows below that cannot pass. Round-8 P2-1.",
    )
    parser.add_argument("--min-rows", type=int, default=50)
    parser.add_argument(
        "--log",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "work" / "canary_control_log.jsonl",
    )
    parser.add_argument("--drift-sigma", type=float, default=2.0)
    args = parser.parse_args()

    if not args.gold_manual.is_dir():
        print(f"manual gold dir missing: {args.gold_manual}", file=sys.stderr)
        return 2
    gold = load_gold_dir(args.gold_manual, default_source="manual")
    canary_paper_ids = {g.paper_id for g in gold}

    batch: list[dict] = []
    bad = 0
    with args.batch.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                batch.append(json.loads(line))
            except json.JSONDecodeError:
                bad += 1
    canary_rows = [r for r in batch if str(r.get("paper_id")) in canary_paper_ids]
    quarantine_rows = [
        r for r in batch if (r.get("metadata") or {}).get("emit_band") == "quarantine"
    ]
    contra_rate = len(
        [r for r in batch if (r.get("metadata") or {}).get("verification", {}).get("contradicted")]
    ) / max(1, len(batch))

    # Only rows inside the accepted band are scored: the gate certifies
    # what would SHIP, not everything extracted.
    accepted = [
        r
        for r in canary_rows
        if (r.get("metadata") or {}).get("emit_band") in ("auto_accept", "annotate_only")
    ]
    report = evaluate(accepted, gold)
    # 2026-11-24: tp/fp live on the PER-PAPER metrics; ``report.aggregate``
    # carries rates only (species_precision / species_recall / ...). The
    # earlier ``agg.get("species_tp", 0)`` was therefore always 0 — the
    # gate scored an empty batch every time and could never PASS.
    tp = sum(m.species_tp for m in report.papers.values())
    fp = sum(m.species_fp for m in report.papers.values())
    n_scored = tp + fp
    precision = tp / n_scored if n_scored else None
    lower = wilson_lower(tp, n_scored)

    drift = None
    if args.log.exists():
        rates = []
        with args.log.open(encoding="utf-8") as fh:
            for line in fh:
                try:
                    entry_obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(entry_obj, dict):
                    continue  # round-8 P3: a corrupted line must not crash the gate
                try:
                    rates.append(float(entry_obj.get("contradiction_rate")))
                except (TypeError, ValueError):
                    continue
        if len(rates) >= 3:
            mean = sum(rates) / len(rates)
            var = sum((r - mean) ** 2 for r in rates) / len(rates)
            # Round-8 P3: an absolute sigma floor — after 3+ identical
            # histories sigma degenerates to 0 and ANY contradicted row
            # would flag drift on a 1e-9 threshold.
            sigma = max(math.sqrt(var), 0.005)
            if contra_rate > mean + args.drift_sigma * sigma:
                drift = {
                    "running_mean": round(mean, 4),
                    "sigma": round(sigma, 4),
                    "this_batch": round(contra_rate, 4),
                }

    # Round-8 fix (P2-1): a hard 0.99 WILSON LOWER bound is
    # mathematically unsatisfiable below n≈381 scored species (a
    # ZERO-error batch of 300 scores lower=0.9874) — a permanently red
    # gate gets bypassed, defeating fail-closed. The gate is now TWO
    # bounds: point precision >= --min-precision (0.99) AND Wilson
    # lower >= --min-wilson-lower (default 0.95, achievable at
    # n>=~60 with zero errors; n=100@0.99 → lower 0.9465).
    passed = (
        n_scored >= args.min_rows
        and precision is not None
        and precision >= args.min_precision
        and lower >= args.min_wilson_lower
        and drift is None
    )
    batch_fp = _batch_fingerprint(batch)
    entry = {
        "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
        "batch_fingerprint": batch_fp,
        "batch": str(args.batch),
        "n_batch_rows": len(batch),
        "n_canary_rows": len(canary_rows),
        "n_scored_species": n_scored,
        "precision": round(precision, 4) if precision is not None else None,
        "wilson_lower": round(lower, 4),
        "min_precision": args.min_precision,
        "min_wilson_lower": args.min_wilson_lower,
        "contradiction_rate": round(contra_rate, 4),
        "quarantined": len(quarantine_rows),
        "drift": drift,
        "passed": passed,
    }
    args.log.parent.mkdir(parents=True, exist_ok=True)
    # 2026-12-14 (scripts P2-11): the control log was appended to unconditionally,
    # so re-running the same batch inserted a second identical SPC point. The
    # drift sigma is computed from this whole history, so the gate slowly
    # polluted its own baseline. Skip a batch it has already recorded.
    already_logged = False
    if args.log.exists():
        with args.log.open(encoding="utf-8") as fh:
            for line in fh:
                try:
                    prev = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(prev, dict) and prev.get("batch_fingerprint") == batch_fp:
                    already_logged = True
                    break
    if already_logged:
        print(
            f"control log already holds this exact batch ({batch_fp[:12]}); "
            "not adding a duplicate SPC point",
            file=sys.stderr,
        )
    else:
        with args.log.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")

    print(json.dumps(entry, indent=2, ensure_ascii=False))
    print("CANARY GATE:", "PASS" if passed else "FAIL")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
