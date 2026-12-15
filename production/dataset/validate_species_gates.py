#!/usr/bin/env python3
"""Anti-overfit validation harness for taxon.sanitize_species_value.

Runs the central species sanitizer over TWO independent corpora and
reports, for manual review:

1. action/reason breakdown per corpus;
2. every DISTINCT dropped value with its row count (the reviewer reads
   this list end-to-end — any legitimate taxon here is a false
   positive and means a rule must be narrowed);
3. new catches: dropped values whose rows were NOT already flagged
   needs_review — these are the rules' real work, and the riskiest
   (they were presented as clean data before);
4. the positive fixture set from the unit tests must survive.

Usage:
    python production/dataset/validate_species_gates.py <corpus.csv|xlsx> [more...]

CSV must have a 物种名 column; xlsx must have a species column.
Exit code 0 iff every corpus parsed and all fixtures survived.
"""

import sys
from collections import Counter

import pandas as pd

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[2] / "src"))

from rlpe.taxon import sanitize_species_value  # noqa: E402

# Fixed positive set — must survive on every corpus (mirrors
# tests/test_species_sanitizer_2026_09_26.py).
FIXTURES = [
    "Archaeodictyomitra sp.",
    "Lithocampe",
    "Dictyoprora",
    "Tricolocapsa (?) sp. aff. T. (?) fusiformis",
    "Spumellaria gen. et sp. indet. sp. A",
    "Albaillella sp. cf. Albaillella undulata Deflandre",
]


def species_from_file(path: str) -> pd.DataFrame:
    p = str(path)
    if p.lower().endswith((".xlsx", ".xlsm")):
        df = pd.read_excel(p)
        col = "species" if "species" in df.columns else "物种名"
    else:
        df = pd.read_csv(p, encoding="utf-8-sig", low_memory=False)
        col = "物种名" if "物种名" in df.columns else "species"
    out = df[[col]].copy()
    if "需人工复核" in df.columns:
        out["flagged"] = df["需人工复核"].fillna(False).astype(bool)
    else:
        out["flagged"] = False
    out.columns = ["species", "flagged"]
    return out.dropna(subset=["species"])


def main(paths: list[str]) -> int:
    failures = 0
    for f in FIXTURES:
        res = sanitize_species_value(f)
        if res.action != "keep":
            print(f"FIXTURE FAILURE: {f!r} -> {res.action}/{res.reason}")
            failures += 1

    for path in paths:
        df = species_from_file(path)
        vals = df["species"].astype(str)
        actions: Counter = Counter()
        reasons: Counter = Counter()
        dropped_rows: Counter = Counter()
        dropped_unflagged: Counter = Counter()
        for raw, flagged in zip(vals, df["flagged"]):
            res = sanitize_species_value(raw)
            actions[res.action] += 1
            if res.reason:
                reasons[res.reason] += 1
            if res.action == "drop":
                dropped_rows[raw] += 1
                if not flagged:
                    dropped_unflagged[raw] += 1

        n = len(df)
        print(f"\n=== {path} ({n} rows) ===")
        print("actions:", dict(actions))
        print("reasons:", dict(reasons))
        print(
            f"\n-- distinct dropped values: {len(dropped_rows)} "
            f"(rows {sum(dropped_rows.values())}) --"
        )
        for v, c in sorted(dropped_rows.items(), key=lambda kv: -kv[1]):
            print(f"   [{c:5d}] {v[:110]!r}")
        print(
            f"\n-- NEW catches (dropped but previously UNflagged): "
            f"{len(dropped_unflagged)} distinct / {sum(dropped_unflagged.values())} rows --"
        )
        for v, c in sorted(dropped_unflagged.items(), key=lambda kv: -kv[1]):
            print(f"   [{c:5d}] {v[:110]!r}")

    print("\nFIXTURES:", "OK" if failures == 0 else f"{failures} FAILURES")
    return 1 if failures else 0


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(2)
    sys.exit(main(sys.argv[1:]))
