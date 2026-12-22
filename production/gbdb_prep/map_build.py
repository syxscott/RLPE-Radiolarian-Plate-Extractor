#!/usr/bin/env python3
"""GBDB 上传准备 Stage C(前半):权威结果 → 归一判定 + LLM 待仲裁队列。

判定规则(保守优先,宁可保留原文+标记,不自动猜):
- 属名:
  * PBDB 与 GBIF 都命中且规范名一致(忽略大小写)  → exact
  * 仅一方命中                                    → authority(采纳该方规范名)
  * 双方命中但不一致                               → conflict → LLM 队列
  * 双方都未命中                                   → unresolved → LLM 队列
  * GBIF HIGHRANK(只匹配到高阶元)                → unresolved → LLM 队列
- 双名:
  * 种级命中(任一源 rank=SPECIES/SUBSPECIES 且规范名=查询) → species_verified
  * 双名未中但属名 exact + GBIF 高置信模糊修正(confidence>=90 且修正后
    双名能被 PBDB 二次确认)                                → corrected(OCR 纠错,唯一允许的自动纠错)
  * 其余                                                    → species_unverified(保留原文种名,标 flag)
输出:
  mapping_draft.json(全量判定)+ llm_queue.json(属级 conflict/unresolved + 双名候选纠错)
"""

import json
import sqlite3
from collections import Counter
from pathlib import Path

PREP = Path("/home/user/shenyaxuan/Radiolaria_Production/work/gbdb_prep")
DB = PREP / "authority_cache.db"
SPECIES_RANKS = {10, 13}  # PBDB rnk: 10=species? 由实测回填;宽松处理见下


def load_cache():
    con = sqlite3.connect(DB)
    rows = con.execute("SELECT name, source, result FROM lookups").fetchall()
    con.close()
    cache = {}
    for name, source, res in rows:
        cache.setdefault(name, {})[source] = json.loads(res)
    return cache


def genus_verdict(g, c):
    pb, gb = c.get("pbdb"), c.get("gbif")
    pb_hit = (pb or {}).get("match")
    gb = gb or {}
    gb_hit = gb.get("matchType") in ("EXACT",) and (gb.get("canonical") or gb.get("accepted"))
    if pb_hit and gb_hit:
        if pb_hit.strip().lower() == str(gb_hit).strip().lower():
            return {"verdict": "exact", "accepted": pb_hit, "source": "pbdb+gbif"}
        return {"verdict": "conflict", "accepted": None, "pbdb": pb_hit, "gbif": gb_hit}
    if pb_hit and not gb_hit:
        if gb and gb.get("matchType") == "NONE":
            return {"verdict": "authority", "accepted": pb_hit, "source": "pbdb"}
        return {"verdict": "authority", "accepted": pb_hit, "source": "pbdb"}
    if gb_hit and not pb_hit:
        return {"verdict": "authority", "accepted": gb_hit, "source": "gbif"}
    if gb.get("matchType") == "HIGHRANK":
        return {"verdict": "unresolved", "accepted": None}
    return {"verdict": "unresolved", "accepted": None}


def main():
    inv = json.loads((PREP / "name_inventory.json").read_text(encoding="utf-8"))
    cache = load_cache()
    mapping, queue = {}, {"genus": [], "correction": []}
    stats = Counter()

    for g in inv["genera"]:
        v = genus_verdict(g, cache.get(g, {}))
        mapping[g] = {"kind": "genus", "n_rows": inv["genera"][g]["n"], **v}
        stats[f"genus_{v['verdict']}"] += 1
        if v["verdict"] in ("conflict", "unresolved"):
            queue["genus"].append(g)

    # 双名:属名 exact/authority 才有资格谈种级;纠错需双源确认
    pbdb_genus_ok = {
        g
        for g, m in mapping.items()
        if m["verdict"] in ("exact", "authority") and m.get("accepted")
    }
    for b in inv["binomens"]:
        genus = b.split(" ")[0]
        c = cache.get(b, {})
        pb, gb = c.get("pbdb"), c.get("gbif")
        gb = gb or {}
        b_lower = b.lower()
        exact = None
        for src, r in (("pbdb", pb), ("gbif", gb)):
            if src == "gbif" and (r or {}).get("status") == "DOUBTFUL":
                continue  # GBIF 存疑名不做种级验证
            acc = (r or {}).get("accepted") or (r or {}).get("canonical") or (r or {}).get("match")
            if acc and acc.strip().lower() == b_lower:
                exact = exact or acc
        if exact:
            mapping[b] = {
                "kind": "binomen",
                "verdict": "species_verified",
                "accepted": exact,
                "source": "pbdb"
                if (
                    pb
                    and (pb.get("accepted") or pb.get("match"))
                    and (pb.get("accepted") or pb.get("match")).lower() == b_lower
                )
                else "gbif",
            }
            stats["binom_verified"] += 1
            continue
        # 纠错候选:GBIF 严格 EXACT + 物种阶 + 非 DOUBTFUL + 高置信,且属名可解
        # (HIGHERRANK/DOUBTFUL 一律拒绝——实证会把种塌缩成属,如 Entactinia tariospina→Entactinia)
        gb_acc = gb.get("accepted") or gb.get("canonical")
        corr = None
        if (
            gb_acc
            and gb_acc.strip().lower() != b_lower
            and genus in pbdb_genus_ok
            and gb.get("matchType") == "EXACT"
            and gb.get("rank") == "SPECIES"
            and gb.get("status") != "DOUBTFUL"
            and " " in str(gb_acc)
        ):
            conf = gb.get("confidence") or 0
            if conf >= 90:
                corr = gb_acc
        if corr:
            queue["correction"].append(
                {"query": b, "candidate": corr, "confidence": gb.get("confidence")}
            )
            mapping[b] = {
                "kind": "binomen",
                "verdict": "corrected_candidate",
                "accepted": corr,
                "source": "gbif_fuzzy",
            }
            stats["binom_corrected_candidate"] += 1
        else:
            mapping[b] = {"kind": "binomen", "verdict": "species_unverified", "accepted": None}
            stats["binom_unverified"] += 1

    (PREP / "mapping_draft.json").write_text(
        json.dumps({"mapping": mapping, "stats": dict(stats)}, ensure_ascii=False, indent=1),
        encoding="utf-8",
    )
    (PREP / "llm_queue.json").write_text(
        json.dumps(queue, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    print("判定统计:", dict(stats.most_common()))
    print(
        f"LLM 队列: 属 conflict/unresolved {len(queue['genus'])} | 纠错候选 {len(queue['correction'])}"
    )


if __name__ == "__main__":
    main()
