#!/usr/bin/env python3
"""Reconcile batch checkpoints with actual journal contents (2026-09-17).

Fixes two classes of falsely-complete checkpoints:

1. ``duplicate`` markers — written by the title-fingerprint dedup BEFORE
   the cover-boilerplate fix (commit that added _PDF_COVER_BOILERPLATE).
   Unrelated papers sharing a ResearchGate/publisher cover sheet were
   skipped as "duplicates". With the fixed fingerprint these papers must
   re-run: their ``duplicate`` markers are deleted.

2. stub-only markers — papers whose only journal rows are ingestion stubs
   (worker crashes) but that carry a .done marker. The marker is deleted
   so --resume retries them.

Run inside the batch work dir (or pass it as argv[1]):
    python scripts/pipeline/reconcile_checkpoints.py D:/rlpe_out/batch_2020_ark/wk
"""

import json
import sys
from collections import defaultdict
from pathlib import Path


def main() -> int:
    wk = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("wk")
    ck = wk / "_checkpoints"
    manifests = wk / "manifests"
    if not ck.exists():
        print(f"no checkpoints dir at {ck}")
        return 1

    journal_rows: dict[str, set[str]] = defaultdict(set)
    for name in ("matches.jsonl",):
        p = manifests / name
        if not p.exists():
            continue
        for line in p.open(encoding="utf-8"):
            try:
                r = json.loads(line)
            except Exception:
                continue
            pid = r.get("paper_id")
            fid = str(r.get("figure_id", ""))
            if fid.startswith("_ingestion"):
                journal_rows[pid].add(fid)
            else:
                journal_rows[pid].add("REAL")

    deleted_dup, deleted_stub, kept = [], [], 0
    for marker in sorted(ck.glob("*.done")):
        pid = marker.stem
        content = marker.read_text(encoding="utf-8")
        if "duplicate" in content:
            marker.unlink()
            deleted_dup.append(pid)
            continue
        kinds = journal_rows.get(pid)
        if kinds is not None and "REAL" not in kinds:
            marker.unlink()
            deleted_stub.append(pid)
            continue
        kept += 1

    print(f"checkpoints kept: {kept}")
    print(f"duplicate markers deleted: {len(deleted_dup)}")
    for pid in deleted_dup:
        print("  -", pid)
    print(f"stub-only markers deleted: {len(deleted_stub)}")
    for pid in deleted_stub:
        print("  -", pid)
    print("\nRe-run the batch with --resume; deleted papers will be retried.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
