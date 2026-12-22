#!/usr/bin/env python3
"""join_llm_verdicts.py — 把 R5b LLM 溯源校验侧车并入 enriched_v2。

key = paper_id|figure_id|panel_id|species(侧车生成时的行键)。
落字段: metadata.llm_evidence_verdict ∈ supported|not_found|contradicted|uncertain

2026-10-21 (B6 fix):
  * 侧车缺 "key" 的行原来直接 KeyError 崩掉整条离线管线 —— 改为
    .get() + 明确跳过并告警(数据不完整不该让整批交付物出不来)。
  * 版本文件处理正确化:开跑前清掉上一轮遗留的旧 v3,输出先写临时
    文件再原子替换 —— 跑崩时下游拿不到"看起来是当次结果"的旧 v3,
    跑成功时 v3 一定是本次完整结果。
"""

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from prod_root import PROD_ROOT  # noqa: E402

# 2026-12-14 (scripts P2-7): see production/prod_root.py.
ROOT = PROD_ROOT
SRC = ROOT / "work" / "manifests" / "matches_final_enriched_v2.jsonl"
SIDE = ROOT / "work" / "manifests" / "llm_species_evidence_verdicts.jsonl"
OUT = ROOT / "work" / "manifests" / "matches_final_enriched_v3.jsonl"


def load_verdicts(path):
    """读侧车 → {key: verdict};缺 key/不可解析的行跳过并计数。"""
    verdicts = {}
    n_skipped = 0
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            try:
                v = json.loads(line)
            except ValueError:
                n_skipped += 1
                continue
            if not isinstance(v, dict):
                n_skipped += 1
                continue
            key = v.get("key")
            if not key:
                n_skipped += 1
                continue
            verdicts[key] = v.get("verdict")
    return verdicts, n_skipped


def main():
    verdicts, n_skipped = load_verdicts(SIDE)
    if n_skipped:
        print(
            f"警告: 侧车 {n_skipped} 行缺 key / 不可解析,已跳过(不 join)",
            flush=True,
        )

    n = 0
    hit = 0
    OUT.parent.mkdir(parents=True, exist_ok=True)
    # 旧版本文件先清掉:本轮跑崩时下游不会拿到上一轮遗留的旧 v3。
    OUT.unlink(missing_ok=True)
    tmp = OUT.with_name(OUT.name + ".tmp")
    try:
        with SRC.open(encoding="utf-8") as fh, tmp.open("w", encoding="utf-8") as out:
            for line in fh:
                if not line.strip():
                    continue
                try:
                    r = json.loads(line)
                except ValueError:
                    out.write(line)
                    continue
                n += 1
                sp = (r.get("species") or "").strip()
                if sp:
                    key = f"{r.get('paper_id')}|{r.get('figure_id')}|{r.get('panel_id')}|{sp}"
                    vd = verdicts.get(key)
                    if vd:
                        r.setdefault("metadata", {})["llm_evidence_verdict"] = vd
                        hit += 1
                out.write(json.dumps(r, ensure_ascii=False) + "\n")
            out.flush()
        os.replace(tmp, OUT)
    finally:
        if tmp.exists():
            tmp.unlink()

    print(
        json.dumps(
            {
                "n_rows": n,
                "n_verdict_joined": hit,
                "n_sidecar_rows_skipped": n_skipped,
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
