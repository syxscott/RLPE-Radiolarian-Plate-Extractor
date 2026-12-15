#!/usr/bin/env python3
"""Emit A13.5 occurrence rows from run_output.json range charts.

Reads one or more run_output.json files, converts their
``range_charts`` into matches.jsonl-compatible occurrence rows
(see ``rlpe.table_occurrence``), and writes a sidecar JSONL.
Concatenate with the main matches.jsonl before export / GBDB prep:

    cat matches.jsonl matches_table_occ.jsonl > matches_all.jsonl

Usage:
    python production/export/emit_table_occurrences.py RUN_OUTPUT.json \
        [--out matches_table_occ.jsonl]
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

from rlpe.table_occurrence import (  # noqa: E402
    merge_occurrence_rows,
    rows_from_range_charts,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_outputs", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, default=Path("matches_table_occ.jsonl"))
    args = parser.parse_args()

    all_rows: list[dict] = []
    totals: dict = {}
    for path in args.run_outputs:
        data = json.loads(path.read_text(encoding="utf-8"))
        # run_output.json: range charts live at top level; some older
        # files nest them under papers[].range_charts.
        charts_by_paper: dict[str, list[dict]] = {}
        if isinstance(data, dict) and isinstance(data.get("range_charts"), list):
            for chart in data["range_charts"]:
                pid = chart.get("paper_id") or data.get("run_id") or "unknown"
                charts_by_paper.setdefault(str(pid), []).append(chart)
        elif isinstance(data, dict):
            for p in data.get("papers") or []:
                charts = p.get("range_charts") or []
                if charts:
                    # Round-8 fix (P2-2): setdefault — the legacy nested
                    # layout crashed with KeyError on the first paper.
                    charts_by_paper.setdefault(str(p.get("paper_id") or "unknown"), []).extend(
                        charts
                    )
        for pid, charts in charts_by_paper.items():
            rows, stats = rows_from_range_charts(pid, charts)
            for k, v in stats.items():
                totals[k] = totals.get(k, 0) + v
            all_rows.extend(rows)
            print(
                f"{path.name} paper={pid}: charts={stats['charts_seen']} "
                f"emitted={stats['emitted']} "
                f"dropped(no_anchor={stats['dropped_no_anchor']}, "
                f"no_species={stats['dropped_no_species']})",
                flush=True,
            )

    merged, n_dup = merge_occurrence_rows([], all_rows)
    with args.out.open("w", encoding="utf-8") as fh:
        for row in merged:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    totals["duplicates_dropped"] = n_dup
    print(f"\ntotal emitted: {len(merged)} rows (dup {n_dup}) -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
