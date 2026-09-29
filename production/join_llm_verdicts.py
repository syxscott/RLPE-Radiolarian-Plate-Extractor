#!/usr/bin/env python3
"""join_llm_verdicts.py — 把 R5b LLM 溯源校验侧车并入 enriched_v2。

key = paper_id|figure_id|panel_id|species(侧车生成时的行键)。
落字段: metadata.llm_evidence_verdict ∈ supported|not_found|contradicted|uncertain
"""
import json
from pathlib import Path

ROOT = Path("/home/user/shenyaxuan/Radiolaria_Production")
SRC = ROOT / "work" / "manifests" / "matches_final_enriched_v2.jsonl"
SIDE = ROOT / "work" / "manifests" / "llm_species_evidence_verdicts.jsonl"
OUT = ROOT / "work" / "manifests" / "matches_final_enriched_v3.jsonl"

verdicts = {}
with SIDE.open(encoding="utf-8") as fh:
    for line in fh:
        try:
            v = json.loads(line)
        except ValueError:
            continue
        verdicts[v["key"]] = v["verdict"]

n = 0
hit = 0
with SRC.open(encoding="utf-8") as fh, OUT.open("w", encoding="utf-8") as out:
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

print(json.dumps({"n_rows": n, "n_verdict_joined": hit}, ensure_ascii=False))
