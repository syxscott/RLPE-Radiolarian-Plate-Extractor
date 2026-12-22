#!/usr/bin/env python3
"""阶段1-F1:面板级 dedup(独立离线脚本,不修改生产代码)

输入 : /home/user/shenyaxuan/Radiolaria_Production/work/manifests/matches.jsonl
输出 : 同目录下 matches_deduped.jsonl 与 dedup_report.json

算法:
  对每个 (paper_id, figure_id, panel_id) 组,按以下降序排序后保留首行:
    1. panel_path 非空  (几何/视觉信号存在)
    2. bbox.w > 0 且 bbox.h > 0  (坐标合法)
    3. bbox.w * bbox.h  (面积越大信息越丰富)
    4. confidence       (LLM/heuristic 自身置信度)
  其余行的 panel_path 累积到保留行 metadata.additional_panel_paths。

泛化论证:
  纯几何与信号完整性排序,不引入任何 token 字符串黑名单,与放射虫学
  知识/PDF 来源/时间均无关。任何后续论文按同套规则排序无 corpus 偏倚。

回滚:
  删 matches_deduped.jsonl + dedup_report.json 即可,原 matches.jsonl 不动。
"""

import json
import os
from collections import Counter, defaultdict
from pathlib import Path

# 2026-10-23 (P3): the production root is now overridable so the
# script runs on any machine; the default preserves the original
# server path for the 09-26 production run.
ROOT = Path(os.environ.get("RLPE_PRODUCTION_ROOT", "/home/user/shenyaxuan/Radiolaria_Production"))
SRC = ROOT / "work" / "manifests" / "matches.jsonl"
OUT = ROOT / "work" / "manifests" / "matches_deduped.jsonl"
REPORT = ROOT / "work" / "manifests" / "dedup_report.json"


def _bbox_area(b):
    if not b or not isinstance(b, list) or len(b) != 4:
        return 0
    try:
        x1, y1, x2, y2 = b
    except Exception:
        return 0
    w = abs(x2 - x1)
    h = abs(y2 - y1)
    return w * h


def _bbox_legal(b):
    if not b or not isinstance(b, list) or len(b) != 4:
        return False
    try:
        x1, y1, x2, y2 = b
        return (x2 - x1) > 0 and (y2 - y1) > 0
    except Exception:
        return False


def _sort_key(r):
    """降序键:tuple 越大越优先。"""
    return (
        1 if r.get("panel_path") else 0,
        1 if _bbox_legal(r.get("bbox")) else 0,
        _bbox_area(r.get("bbox")),
        float(r.get("confidence") or 0.0),
    )


def _panel_path(p):
    return p if isinstance(p, str) and p.strip() else None


def main() -> None:
    if not SRC.exists():
        raise SystemExit(f"missing input: {SRC}")

    groups: dict[tuple[str, str, str], list[dict]] = defaultdict(list)
    n_total = 0
    n_skipped_parse = 0
    with SRC.open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            n_total += 1
            try:
                r = json.loads(line)
            except ValueError:
                n_skipped_parse += 1
                continue
            pid = r.get("paper_id")
            fid = r.get("figure_id")
            plid = r.get("panel_id")
            if pid is None or plid is None:
                continue
            # 2026-10-21 (B1 fix): 分组键必须是 (paper_id, figure_id, panel_id)
            # 三元组。放射虫图版册在同一 paper 下不同 plate 复用同一
            # panel_id 是常规形态(如 panel_id "8"/"9"/"10" 横跨 10 个
            # figure_id);只按 (paper_id, panel_id) 分组会把不同图版的
            # 同号面板当成同一块合并,实测 gold bandini2011(273 行)只剩
            # 42 组,147 个物种被压成 29 个(丢 118 个)。
            # 行键三元组与 src/rlpe/pipeline.py 的去重口径、
            # production/llm/join_species_raw.py 的 join 键一致。
            groups[(pid, fid, plid)].append(r)

    n_groups = len(groups)
    n_groups_merged = 0
    n_kept = 0
    merged_size_hist = Counter()
    additional_total = 0
    by_method_kept = Counter()
    by_method_merged = Counter()

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8") as out_fh:
        for key, rows in groups.items():
            rows.sort(key=_sort_key, reverse=True)
            winner = rows[0]
            losers = rows[1:]

            if losers:
                n_groups_merged += 1
                merged_size_hist[len(rows)] += 1
                # Bug1.2 fix (2026-09-28): 去 winner 自身路径 + 去重,
                # 否则多次 attempt 跑出同 panel_path 会让 winner 自身
                # 路径被累入 additional_panel_paths,下游 list 计数会重复。
                winner_path = _panel_path(winner.get("panel_path"))
                seen = {winner_path} if winner_path else set()
                additional = []
                for r in losers:
                    pp = _panel_path(r.get("panel_path"))
                    if pp and pp not in seen:
                        additional.append(pp)
                        seen.add(pp)
                        by_method_merged[
                            (r.get("metadata") or {}).get("extraction_method") or "unknown"
                        ] += 1
                additional_total += len(additional)
                if additional:
                    md = winner.setdefault("metadata", {})
                    md.setdefault("additional_panel_paths", []).extend(additional)
                # 同步合并其他可继承信息(本次只合并 panel_path;其它字段留给后续阶段)
                md_w = winner.setdefault("metadata", {})
                md_w["dedup_merged_versions"] = len(losers)

            by_method_kept[
                (winner.get("metadata") or {}).get("extraction_method") or "unknown"
            ] += 1
            n_kept += 1
            out_fh.write(json.dumps(winner, ensure_ascii=False) + "\n")

    report = {
        "input_path": str(SRC),
        "output_path": str(OUT),
        "n_input_rows": n_total,
        "n_skipped_parse": n_skipped_parse,
        "n_unique_panels": n_groups,
        "n_output_rows": n_kept,
        "n_panels_with_merges": n_groups_merged,
        "n_additional_panel_paths_preserved": additional_total,
        "merge_size_histogram": dict(sorted(merged_size_hist.items())),
        "kept_by_method": dict(by_method_kept),
        "merged_by_method": dict(by_method_merged),
        "sort_keys": [
            "panel_path non-empty",
            "bbox.w>0 and bbox.h>0",
            "bbox.area",
            "confidence",
        ],
    }
    REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
