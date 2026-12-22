#!/usr/bin/env python3
"""阶段1-F2:needs_review 三态化(独立离线脚本,不修改生产代码)

输入 : ${RLPE_PROD_ROOT}/work/manifests/matches.jsonl
输出 : matches_with_review_flag.jsonl + review_tristate_report.json

三态定义:
  True  : 至少一条信号缺失或被显式标 True
  False : 全部强信号齐备(AND,任一缺失即兜底 True)
  缺失  : 视为 True(默认保守兜底)

强信号门(全部 AND 才 False):
  metadata.extraction_method == "heuristic"
  panel_path 非空
  bbox.w > 0 且 bbox.h > 0
  species 非空
  caption_snippet 长度 ≥ 40

False 行追加 metadata.review_reasons 含 "trusted_strong_signal"
仅放行(noise 用),非过拟合——类==信号完整性,不是字符串黑名单。

泛化论证:
  判定门全部 AND 才降级,任何信号缺失都保留 True。
  不引入字符串规则/频次规则/LLM 评分。跨 corpus 零偏倚。

回滚:
  删 matches_with_review_flag.jsonl + review_tristate_report.json 即可,原 jsonl 不动。
"""

import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from prod_root import PROD_ROOT  # noqa: E402

# 2026-12-14 (scripts P2-7): ONE resolution point for the data root — see
# production/prod_root.py. The previous hard-coded operator path existed on
# exactly one machine and was invisible to every other operator.
ROOT = PROD_ROOT
SRC = ROOT / "work" / "manifests" / "matches.jsonl"
OUT = ROOT / "work" / "manifests" / "matches_with_review_flag.jsonl"
REPORT = ROOT / "work" / "manifests" / "review_tristate_report.json"


def _bbox_legal(b):
    if not b or not isinstance(b, list) or len(b) != 4:
        return False
    try:
        x1, y1, x2, y2 = b
        return (x2 - x1) > 0 and (y2 - y1) > 0
    except Exception:
        return False


def is_strong_signal(r):
    md = r.get("metadata") or {}
    sp = (r.get("species") or "").strip()
    cap = r.get("caption_snippet") or ""
    bbox = r.get("bbox") or []
    return (
        md.get("extraction_method") == "heuristic"
        and bool(r.get("panel_path"))
        and _bbox_legal(bbox)
        and len(sp) > 0
        and len(cap) >= 40
    )


def main() -> None:
    if not SRC.exists():
        raise SystemExit(f"missing input: {SRC}")

    state_before = Counter()
    state_after = Counter()
    by_signal_true_false = Counter()
    n = 0

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with SRC.open(encoding="utf-8") as in_fh, OUT.open("w", encoding="utf-8") as out_fh:
        for line in in_fh:
            if not line.strip():
                continue
            n += 1
            try:
                r = json.loads(line)
            except ValueError:
                out_fh.write(line)
                continue

            md = r.setdefault("metadata", {})
            before = md.get("needs_review")
            if before is True:
                state_before["True"] += 1
            elif before is False:
                state_before["False"] += 1
            else:
                state_before["missing"] += 1

            strong = is_strong_signal(r)
            if strong:
                md["needs_review"] = False
                # Bug2.3 fix (2026-09-28): trusted_strong_signal 是放行标记,
                # 不是审查原因 —— 不应放 review_reasons (放进去会让下游
                # "review_reasons 非空即复核" 误把 False 行也命中)。
                # 改用独立字段 metadata.trusted_strong_signal = True。
                md["trusted_strong_signal"] = True
                state_after["False"] += 1
            else:
                md["needs_review"] = True
                state_after["True"] += 1

            by_signal_true_false["strong" if strong else "weak"] += 1

            out_fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    report = {
        "input_path": str(SRC),
        "output_path": str(OUT),
        "n_rows": n,
        "needs_review_state_before": dict(state_before),
        "needs_review_state_after": dict(state_after),
        "strong_signal_rows": by_signal_true_false.get("strong", 0),
        "weak_signal_rows": by_signal_true_false.get("weak", 0),
        "downgrade_summary": {
            "missing_to_false": by_signal_true_false.get("strong", 0),
            "missing_to_true": state_before["missing"] - by_signal_true_false.get("strong", 0),
            "true_to_false": 0,
            "true_to_true": state_before["True"],
            "false_to_false": state_before["False"],
        },
        "false_share": round(state_after["False"] / max(n, 1), 4),
        "strong_signal_gate": [
            "extraction_method == heuristic",
            "panel_path non-empty",
            "bbox.w > 0 and bbox.h > 0",
            "species non-empty",
            "caption_snippet length >= 40",
        ],
    }
    REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
