#!/usr/bin/env python3
"""R3:species_raw 找回 —— 按行键回 join 原始 matches.jsonl。

输入 : matches_final.jsonl(60,028 行,dedup+清洗后) + 原始 matches.jsonl
输出 : matches_final_enriched.jsonl(每行新增 species_raw 字段)

行键 : (paper_id, figure_id, panel_id) —— dedup 保留 winner,同一行键在
        原始日志里可能有多行(多 attempt 重跑),取【第一行】的原始 species
        作为 raw(第一行 = 最早落盘的提取结果;键含 bbox/panel_path 的精确
        匹配在重跑中不稳定,行键三元组是稳定标识)。

注意:原始 species 也可能本身已被生产端 _finalize_rows 清洗过;species_raw
的语义是"进入离线管线前的值",即离线清洗(species_offline / final 管线
Step4)的输入。离线 drop 与生产 drop 可区分:生产 drop 行的 species 已是
None,原始行 species 也为 None → raw 为空是真实状态,非 join 失败。

反过拟合:纯键值 join,零规则。
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from prod_root import PROD_ROOT  # noqa: E402

# 2026-12-14 (scripts P2-7): see production/prod_root.py.
ROOT = PROD_ROOT
FINAL = ROOT / "work" / "manifests" / "matches_final.jsonl"
ORIG = ROOT / "work" / "manifests" / "matches.jsonl"
OUT = ROOT / "work" / "manifests" / "matches_final_enriched.jsonl"


def main() -> None:
    # Pass1: 原始日志建行键 → 首个非空 species 索引
    raw_by_key: dict[tuple, str] = {}
    n_orig = 0
    with ORIG.open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except ValueError:
                continue
            n_orig += 1
            key = (r.get("paper_id"), r.get("figure_id"), r.get("panel_id"))
            sp = r.get("species")
            if sp and key not in raw_by_key:
                raw_by_key[key] = str(sp).strip()

    # Pass2: 写 enriched
    n = 0
    n_hit = 0
    n_final_species = 0
    with FINAL.open(encoding="utf-8") as fh, OUT.open("w", encoding="utf-8") as out:
        for line in fh:
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except ValueError:
                out.write(line)
                continue
            n += 1
            key = (r.get("paper_id"), r.get("figure_id"), r.get("panel_id"))
            raw = raw_by_key.get(key, "")
            r["species_raw"] = raw
            if raw:
                n_hit += 1
            if (r.get("species") or "").strip():
                n_final_species += 1
            out.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(
        json.dumps(
            {
                "n_orig_lines": n_orig,
                "n_final_rows": n,
                "n_species_raw_found": n_hit,
                "n_final_species_nonnull": n_final_species,
                "raw_coverage_of_final_species": round(
                    sum(1 for _ in [1]) and n_hit / max(n, 1), 4
                ),
                "out": str(OUT),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
