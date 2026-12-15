#!/usr/bin/env python3
"""Confidence calibration for RLPE species extraction (W0, 2026-11-01).

The pipeline stamps a numeric ``confidence`` on every row, but that
number has never been compared to actual correctness — an auto-accept
threshold on uncalibrated confidence has no precision meaning.  This
tool produces the first calibration curve:

For each confidence bin (and each extraction method family) it runs
the standard evaluator on the subset of predictions falling in that
bin, giving an OBSERVED precision per bin.  From the per-bin reliability
table it computes ECE (expected calibration error), and suggests the
highest confidence threshold whose observed precision >= ``--target``
(the operating point for an auto-accept band, W2 A8).

Ground truth: pass ``--gold-manual data/gold_manual`` (human-verified
panels, the anti-circular-validation lane) and/or ``--gold`` (parser
self-consistency lane, for comparison).  Precision numbers from the
manual lane are the meaningful ones; the parser lane is reported for
the delta.

Usage:
    python scripts/eval/calibrate_confidence.py \
        --pred data/baselines/combined_9_v17_FINAL.jsonl \
        --gold-manual data/gold_manual \
        --output work/confidence_calibration.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from rlpe.evaluation import evaluate  # noqa: E402
from rlpe.evaluation.gold import load_gold, load_gold_dir  # noqa: E402

DEFAULT_BINS = (
    0.0,
    0.3,
    0.4,
    0.5,
    0.6,
    0.7,
    0.8,
    0.9,
    0.95,
    1.0000001,
)


def load_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _method_family(row: dict) -> str:
    md = row.get("metadata") or {}
    for key in ("species_source", "extraction_method", "matcher_type"):
        val = md.get(key) or row.get(key)
        if val:
            return str(val)
    return "unknown"


def _row_conf(row: dict) -> float:
    val = row.get("confidence")
    try:
        conf = float(val)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(conf):
        return 0.0
    return min(max(conf, 0.0), 1.0)


def _bin_index(conf: float, edges: tuple[float, ...]) -> int:
    for i in range(len(edges) - 1):
        if edges[i] <= conf < edges[i + 1]:
            return i
    return len(edges) - 2


def calibrate(
    pred: list[dict],
    gold_rows,  # list[GoldPanel]
    label: str,
    edges: tuple[float, ...],
) -> dict:
    """Reliability table + ECE for one gold lane."""
    n_rows = len(pred)
    bins: list[dict] = []
    ece_num = 0.0
    n_scored_total = 0
    for i in range(len(edges) - 1):
        lo, hi = edges[i], edges[i + 1]
        subset = [r for r in pred if lo <= _row_conf(r) < hi]
        entry: dict = {
            "bin": f"[{lo:.2f},{hi:.2f})",
            "n_pred": len(subset),
        }
        if subset:
            mean_conf = sum(_row_conf(r) for r in subset) / len(subset)
            entry["mean_confidence"] = round(mean_conf, 4)
            report = evaluate(subset, gold_rows)
            agg = report.aggregate
            n_ppv = agg.get("species_tp", 0) + agg.get("species_fp", 0)
            entry["observed_precision"] = (
                round(agg.get("species_tp", 0) / n_ppv, 4) if n_ppv else None
            )
            entry["n_scored_species"] = n_ppv
            n_scored_total += n_ppv
            if n_ppv:
                ece_num += (len(subset) / n_rows) * abs(
                    (agg.get("species_tp", 0) / n_ppv) - mean_conf
                )
        else:
            entry["mean_confidence"] = None
            entry["observed_precision"] = None
            entry["n_scored_species"] = 0
        bins.append(entry)

    low_conf_rows = sum(1 for r in pred if _row_conf(r) < 0.3)
    result = {
        "gold_lane": label,
        "n_pred_rows": n_rows,
        "n_gold_panels": len(gold_rows),
        "bins": bins,
        "ece": round(ece_num, 4) if n_scored_total else None,
        "note": (
            "observed_precision is species precision of predictions "
            "whose confidence falls in the bin, scored with the "
            "standard evaluator against this gold lane. ECE variant "
            "caveat (round-8 P3-6): bin weights are n_pred/n_rows over "
            "ALL prediction rows while per-bin accuracy is measured "
            "only on evaluator-scored (gold-matched) rows — treat ECE "
            "as indicative, not a textbook ECE."
        ),
    }
    if not n_scored_total:
        result["verdict"] = (
            f"confidence NOT informative on this run: {low_conf_rows}/{n_rows} "
            f"rows below 0.3 and no bin scored any gold-matched species. "
            f"Calibration must be re-run on output from a pipeline version "
            f"with meaningful confidence plumbing."
        )
    return result


def suggest_threshold(calibration: dict, target: float) -> dict | None:
    """Highest threshold whose observed precision >= target."""
    best = None
    for b in calibration["bins"]:
        p = b.get("observed_precision")
        if p is None or not b["n_pred"]:
            continue
        if p >= target:
            # threshold = bin low edge; keep the LOWEST such bin edge
            # that still meets target while covering the most rows —
            # actually we want the highest threshold meeting target
            # with maximum coverage; bins are ordered low->high, so
            # track the last (highest) qualifying bin.
            best = b
    if best is None:
        return None
    lo = float(best["bin"].split(",")[0][1:])
    return {
        "threshold": lo,
        "bin": best["bin"],
        "observed_precision": best["observed_precision"],
        "coverage_of_rows": round(best["n_pred"] / calibration["n_pred_rows"], 4)
        if calibration["n_pred_rows"]
        else None,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pred", type=Path, required=True)
    parser.add_argument(
        "--gold-manual",
        type=Path,
        default=None,
        help="Directory of human-verified gold (recommended)",
    )
    parser.add_argument(
        "--gold", type=Path, default=None, help="Parser-derived gold dir/file (comparison lane)"
    )
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--target-precision", type=float, default=0.99)
    args = parser.parse_args()

    pred = load_jsonl(args.pred)
    results: dict = {
        "pred_file": str(args.pred),
        "n_rows": len(pred),
        "method_families": {},
        "lanes": {},
    }

    fam_counts: dict[str, int] = {}
    for r in pred:
        fam_counts[_method_family(r)] = fam_counts.get(_method_family(r), 0) + 1
    results["method_families"] = fam_counts

    if args.gold_manual:
        manual_dir = args.gold_manual
        gold_rows = (
            load_gold_dir(manual_dir, default_source="manual")
            if manual_dir.is_dir()
            else load_gold(manual_dir)
        )
        results["lanes"]["manual"] = calibrate(
            pred, gold_rows, "manual (human image-verified)", DEFAULT_BINS
        )
        sugg = suggest_threshold(results["lanes"]["manual"], args.target_precision)
        if sugg:
            sugg["target_precision"] = args.target_precision
        results["suggested_auto_accept_threshold"] = sugg
    if args.gold:
        gold_rows = []
        gp = args.gold
        if gp.is_dir():
            for f in sorted(gp.glob("*.jsonl")):
                gold_rows.extend(load_gold(f))
        else:
            gold_rows = load_gold(gp)
        results["lanes"]["parser"] = calibrate(
            pred, gold_rows, "parser (self-consistency)", DEFAULT_BINS
        )

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"written: {args.output}")

    # Console summary
    for lane, cal in results["lanes"].items():
        print(f"\n=== {lane} lane (ECE={cal['ece']}) ===")
        print(f"{'bin':>14} {'n_pred':>7} {'mean_conf':>10} {'precision':>10}")
        for b in cal["bins"]:
            p = b["observed_precision"]
            print(
                f"{b['bin']:>14} {b['n_pred']:>7} "
                f"{b['mean_confidence'] if b['mean_confidence'] is not None else '-':>10} "
                f"{f'{p:.4f}' if p is not None else '-':>10}"
            )
    if results.get("suggested_auto_accept_threshold"):
        s = results["suggested_auto_accept_threshold"]
        print(
            f"\nsuggested auto-accept threshold: conf >= {s['threshold']} "
            f"(observed precision {s['observed_precision']}, "
            f"covers {s['coverage_of_rows']:.1%} of rows)"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
