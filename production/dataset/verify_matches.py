#!/usr/bin/env python3
"""Batch verification entry point (W2 A8 / W3, 2026-11-01).

Reads a matches.jsonl, runs the L1 verification layer over every row,
stamps ``metadata.verification`` + ``metadata.emit_band``, and writes:

  <out>            all rows stamped (default policy: annotate)
  <out>.summary.json  channel trigger-rate statistics

Policies:
  annotate  stamp verdicts only (baseline measurement — the discipline
            step every new channel must pass before its gate activates)
  standard  auto_accept requires >= 2 confirmed and 0 contradicted
  strict    standard AND at least one hard channel (readback/authority)
            confirmed — fail-closed during authority outages

The physically-separated quarantine file is written by
``production/export/export_accepted_band.py`` (never in-place).

Usage:
    python production/dataset/verify_matches.py matches.jsonl \
        --policy annotate [--min-confirmed 2] [--out matches_verified.jsonl]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from rlpe.verify import summarize, verify_rows  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("src", type=Path)
    parser.add_argument("--policy", choices=("annotate", "standard", "strict"), default="annotate")
    parser.add_argument("--min-confirmed", type=int, default=2)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    out_path = args.out or args.src.with_name(args.src.stem + "_verified" + args.src.suffix)
    rows: list[dict] = []
    bad_lines = 0
    with args.src.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                bad_lines += 1
    stamped, verifs = verify_rows(rows, policy=args.policy, min_confirmed=args.min_confirmed)
    with out_path.open("w", encoding="utf-8") as fh:
        for row in stamped:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    stats = summarize(verifs)
    stats["policy"] = args.policy
    stats["min_confirmed"] = args.min_confirmed
    stats["bad_lines"] = bad_lines
    summary_path = out_path.with_suffix(out_path.suffix + ".summary.json")
    summary_path.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"rows {len(rows)} (bad {bad_lines}) -> {out_path}")
    print(f"bands: {stats['emit_bands']}  auto_accept_rate={stats['auto_accept_rate']:.3f}")
    for ch, states in stats["per_channel"].items():
        print(
            f"  {ch:>14}: conf={states['confirmed']:.3f} "
            f"contra={states['contradicted']:.3f} unk={states['unknown']:.3f}"
        )
    return 2 if bad_lines else 0


if __name__ == "__main__":
    raise SystemExit(main())
