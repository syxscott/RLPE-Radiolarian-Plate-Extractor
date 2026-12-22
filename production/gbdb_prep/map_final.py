#!/usr/bin/env python3
"""GBDB 上传准备 Stage D v2:权威命中 + PBDB 分类树谱系 → 最终归一映射(无 LLM)。

v2 变更(2026-10-11,学术诚信加固):LLM 全面退出分类判定环节。
实证:MiniMax-M3 把教科书放射虫属 Stichocapsa 判为 no——不可靠。
替代:PBDB taxa/single.json?show=phylo 的门/纲/目谱系做客观判定。

属名判定(优先级从高到低):
  谱系=other(如 Mollusca/Ciliophora)            → other_taxon(排除)
  权威 exact/authority + 谱系=radiolarian         → resolved_radiolarian(上传)
  权威 exact/authority + 谱系缺失                  → resolved_radiolarian + flag lineage_unknown
  权威 conflict + 谱系=radiolarian                 → resolved_radiolarian(采纳 PBDB 拼写)+ flag
  权威 unresolved(两库都无)+ 黑名单 no            → non_radiolarian_llm(排除,flag 可审计)
  权威 unresolved                                   → kept_original + flag no_authority_hit
双名判定:
  精确命中 + 谱系 radiolarian/缺失 → species_verified;谱系=other → species_unverified
  纠错候选:GBIF conf>=90 + PBDB 精确命中候选名 + 谱系非 other → species_verified
"""

import csv
import json
from collections import Counter
from pathlib import Path

PREP = Path("/home/user/shenyaxuan/Radiolaria_Production/work/gbdb_prep")
BLACKLIST = Path("/home/user/shenyaxuan/Radiolaria_Production/production/genus_llm_verdicts.json")
OUT_DIR = Path("/home/user/shenyaxuan/Radiolaria_Export_20260928/GBDB_上传包")


def load_lineage():
    import sqlite3

    con = sqlite3.connect(PREP / "authority_cache.db")
    out = {}
    for name, res in con.execute("SELECT name, result FROM lineage"):
        out[name] = json.loads(res)
    con.close()
    return out


def main():
    draft = json.loads((PREP / "mapping_draft.json").read_text(encoding="utf-8"))["mapping"]
    lineage = load_lineage()
    bl_raw = json.loads(BLACKLIST.read_text(encoding="utf-8"))
    blacklist = {
        k.lower()
        for k, v in bl_raw.items()
        if (v.get("verdict") if isinstance(v, dict) else v) == "no"
    }

    mapping = {}
    stats = Counter()

    for name, d in draft.items():
        if d.get("kind") == "genus":
            base = d.get("verdict")
            lin_rec = lineage.get(name) or {}
            lin = lin_rec.get("lineage")
            if base in ("exact", "authority"):
                if lin == "other":
                    mapping[name] = {
                        "kind": "genus",
                        "verdict": "other_taxon",
                        "accepted": None,
                        "source": d.get("source"),
                        "flags": [
                            f"lineage_other:{lin_rec.get('phylum') or lin_rec.get('phl') or lin_rec.get('cll') or '?'}"
                        ],
                    }
                elif lin == "radiolarian":
                    mapping[name] = {
                        "kind": "genus",
                        "verdict": "resolved_radiolarian",
                        "accepted": d.get("accepted"),
                        "source": d.get("source"),
                        "flags": [],
                    }
                else:
                    # 谱系查不到:GBIF-only 或 PBDB 无高阶信息——_membership 不可证实,不上传
                    why = (
                        "gbif_only_membership_unverified"
                        if d.get("source") == "gbif"
                        else "pbdb_no_lineage"
                    )
                    mapping[name] = {
                        "kind": "genus",
                        "verdict": "kept_original",
                        "accepted": name,
                        "source": d.get("source"),
                        "flags": [why],
                    }
            elif base == "conflict":
                if lin == "radiolarian":
                    mapping[name] = {
                        "kind": "genus",
                        "verdict": "resolved_radiolarian",
                        "accepted": d.get("pbdb"),
                        "source": "pbdb+gbif_conflict_lineage_ok",
                        "flags": ["conflict_resolved_by_lineage"],
                    }
                elif lin == "other":
                    mapping[name] = {
                        "kind": "genus",
                        "verdict": "other_taxon",
                        "accepted": None,
                        "flags": ["conflict+lineage_other"],
                    }
                else:
                    mapping[name] = {
                        "kind": "genus",
                        "verdict": "kept_original",
                        "accepted": name,
                        "flags": ["conflict_unresolved"],
                    }
            else:  # unresolved
                if name.lower() in blacklist:
                    mapping[name] = {
                        "kind": "genus",
                        "verdict": "non_radiolarian_llm",
                        "accepted": None,
                        "flags": ["llm_blacklist_no"],
                    }
                else:
                    mapping[name] = {
                        "kind": "genus",
                        "verdict": "kept_original",
                        "accepted": name,
                        "flags": ["no_authority_hit"],
                    }
        else:  # binomen
            base = d.get("verdict")
            if base == "species_verified":
                lin = (lineage.get(name) or {}).get("lineage")
                if lin == "other":
                    mapping[name] = {
                        "kind": "binomen",
                        "verdict": "species_unverified",
                        "accepted": None,
                        "flags": ["lineage_other"],
                    }
                else:
                    mapping[name] = {
                        "kind": "binomen",
                        "verdict": "species_verified",
                        "accepted": d.get("accepted"),
                        "source": d.get("source"),
                        "flags": [] if lin == "radiolarian" else ["lineage_unknown"],
                    }
            elif base == "corrected_candidate":
                cand = d.get("accepted") or ""
                lin_rec = lineage.get(name) or {}
                lin = lin_rec.get("lineage")
                if lin == "not_in_pbdb" or lin == "other":
                    mapping[name] = {
                        "kind": "binomen",
                        "verdict": "species_unverified",
                        "accepted": None,
                        "flags": [f"corr_rejected_{lin}"],
                    }
                else:
                    flags = ["corr_gbif90+pbdb_exact"]
                    if lin != "radiolarian":
                        flags.append("lineage_unknown")
                    mapping[name] = {
                        "kind": "binomen",
                        "verdict": "species_verified",
                        "accepted": cand,
                        "source": "gbif_fuzzy+pbdb_exact",
                        "flags": flags,
                    }
            else:
                mapping[name] = {
                    "kind": "binomen",
                    "verdict": "species_unverified",
                    "accepted": None,
                    "flags": [],
                }
        mapping[name]["n_rows"] = d.get("n_rows", "")
        stats[mapping[name]["verdict"]] += 1

    # 一致性收口:属被排除的,其下双名一并降级(属级闸门优先,防审计误导)
    EXCLUDED_G = {"other_taxon", "non_radiolarian", "non_radiolarian_llm"}
    for name, m in mapping.items():
        if m.get("kind") != "binomen" or m.get("verdict") != "species_verified":
            continue
        g = name.split(" ")[0]
        gv = (mapping.get(g) or {}).get("verdict")
        if gv in EXCLUDED_G:
            m["verdict"] = "species_unverified"
            m["accepted"] = None
            m["flags"] = (m.get("flags") or []) + [f"genus_{gv}"]
            stats["species_verified"] -= 1
            stats["species_unverified"] += 1

    (PREP / "mapping_final.json").write_text(
        json.dumps({"mapping": mapping, "stats": dict(stats)}, ensure_ascii=False, indent=1),
        encoding="utf-8",
    )
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUT_DIR / "种名归一映射.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["原始名", "类型", "归一判定", "规范名", "权威来源", "标记", "数据行数"])
        for name, m in sorted(mapping.items(), key=lambda kv: -(kv[1].get("n_rows") or 0)):
            w.writerow(
                [
                    name,
                    m.get("kind"),
                    m.get("verdict"),
                    m.get("accepted") or "",
                    m.get("source") or "",
                    ";".join(m.get("flags") or []),
                    m.get("n_rows") or "",
                ]
            )
    print("v2 判定统计:", dict(stats.most_common()))


if __name__ == "__main__":
    main()
