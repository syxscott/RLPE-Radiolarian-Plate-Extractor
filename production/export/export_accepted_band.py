#!/usr/bin/env python3
"""Physical band separation exporter (W3 A12, 2026-11-01).

Takes a VERIFIED matches file (``production/dataset/verify_matches.py`` output)
and splits it into two physically separate files (accepted rows carry
the evidence chain as ONE nested ``evidence_chain`` dict — round-8
docstring fix; earlier text wrongly said "flat columns"):

  <out>/accepted.jsonl   rows with ``metadata.emit_band == "auto_accept"``
                         + flat evidence-chain columns appended
  <out>/quarantine.jsonl everything else (with reasons) — NEVER exported
                         to GBDB/DwCA; kept for audit + triage only

The evidence chain rides in the accepted file so every shipped row can
answer "why was this accepted?" (channels, verdict evidence, reasons).

Usage:
    python production/export/export_accepted_band.py matches_verified.jsonl \
        --out-dir export_band/
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def evidence_columns(row: dict) -> dict:
    md = row.get("metadata") or {}
    ver = md.get("verification") or {}
    ev: dict = {}
    for v in ver.get("verdicts", []):
        ch = v.get("channel", "?")
        state = v.get("state", "?")
        ev[f"verify_{ch}"] = state
        reason = v.get("reason", "")
        if reason:
            ev[f"verify_{ch}_reason"] = reason
        evidence = v.get("evidence") or {}
        if ch == "authority" and evidence.get("name"):
            # round-8: the payload key is "name" (TaxonomyMatch.to_dict)
            ev["verify_authority_name"] = evidence["name"]
        if ch == "consensus":
            ev["verify_consensus_models"] = "; ".join(evidence.get("models", []))
        if ch == "temporal" and "overlap_ma" in evidence:
            ev["verify_temporal_overlap_ma"] = evidence["overlap_ma"]
    ev["verify_reasons"] = "; ".join(ver.get("reasons", []))
    return ev


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("src", type=Path)
    parser.add_argument("--out-dir", type=Path, default=Path("export_band"))
    args = parser.parse_args()

    accepted_path = args.out_dir / "accepted.jsonl"
    quarantine_path = args.out_dir / "quarantine.jsonl"
    args.out_dir.mkdir(parents=True, exist_ok=True)

    n = n_acc = n_qua = 0
    with (
        args.src.open(encoding="utf-8") as fin,
        accepted_path.open("w", encoding="utf-8") as facc,
        quarantine_path.open("w", encoding="utf-8") as fqua,
    ):
        for line in fin:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            n += 1
            band = (row.get("metadata") or {}).get("emit_band")
            if band == "auto_accept":
                flat = dict(row)
                flat["evidence_chain"] = evidence_columns(row)
                facc.write(json.dumps(flat, ensure_ascii=False) + "\n")
                n_acc += 1
            else:
                fqua.write(json.dumps(row, ensure_ascii=False) + "\n")
                n_qua += 1

    print(
        f"rows {n} -> accepted {n_acc} ({args.out_dir / 'accepted.jsonl'}), "
        f"quarantine {n_qua} ({args.out_dir / 'quarantine.jsonl'})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
