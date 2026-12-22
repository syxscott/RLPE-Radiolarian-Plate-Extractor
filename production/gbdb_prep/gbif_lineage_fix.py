#!/usr/bin/env python3
"""GBIF-only 属的谱系核查(Oikopleura 漏洞修复)。

背景:属名仅 GBIF 命中(PBDB 无记录)时拿不到 PBDB 分类树,此前被放行为
resolved_radiolarian——实证混入了尾索动物 Oikopleura 等非放射虫。
本脚本对这些属:GBIF match 取 usageKey → /species/{key}/parents 取父母链 →
  谱系含放射虫类群名       → radiolarian
  谱系含其他后生动物门/纲  → other(记录门名)
  只有 kingdom 或查不到    → unknown(下游降级为不上传)
结果写 lineage 表(key=属名,来源标记 gbif_parents)。
"""

import json
import sqlite3
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

PREP = Path("/home/user/shenyaxuan/Radiolaria_Production/work/gbdb_prep")
DB = PREP / "authority_cache.db"
MATCH = "https://api.gbif.org/v1/species/match?name={}&strict=false"
PARENTS = "https://api.gbif.org/v1/species/{key}/parents"

RADIO_NAMES = {
    "Radiolaria",
    "Radiozoa",
    "Polycystinea",
    "Nassellaria",
    "Spumellaria",
    "Albaillellaria",
    "Entactinaria",
    "Collodaria",
    "Retaria",
}
NONRADIO_PHYLA = {
    "Chordata",
    "Mollusca",
    "Annelida",
    "Arthropoda",
    "Bryozoa",
    "Brachiopoda",
    "Cnidaria",
    "Porifera",
    "Ciliophora",
    "Foraminifera",
    "Echinodermata",
    "Hemichordata",
    "Nematoda",
    "Platyhelminthes",
    "Chlorophyta",
    "Bacillariophyta",
    "Ochrophyta",
    "Haptophyta",
    "Cryptophyta",
    "Euglenozoa",
    "Amoebozoa",
}


def session():
    import threading

    if not hasattr(threading.current_thread(), "_gs"):
        s = requests.Session()
        s.headers["User-Agent"] = "RLPE-GBDB-prep/1.0"
        threading.current_thread()._gs = s
    return threading.current_thread()._gs


def get_json(url):
    for attempt in (1, 2):
        try:
            return session().get(url, timeout=20).json()
        except Exception as e:
            if attempt == 2:
                return {"_error": f"{type(e).__name__}: {e}"}
            time.sleep(1.2)


def lineage_from_parents(parents):
    names = [
        (p.get("rank") or "", p.get("canonicalName") or p.get("scientificName") or "")
        for p in parents or []
    ]
    allnames = {n.lower() for _, n in names}
    if allnames & {r.lower() for r in RADIO_NAMES}:
        return {"lineage": "radiolarian", "chain": " > ".join(n for _, n in names)}
    hit = [n for rank, n in names if n in NONRADIO_PHYLA]
    if hit:
        return {"lineage": "other", "phylum": hit[0], "chain": " > ".join(n for _, n in names)}
    return {"lineage": "unknown", "chain": " > ".join(n for _, n in names)}


def work(name):
    m = get_json(MATCH.format(urllib.parse.quote(name)))
    if not isinstance(m, dict) or m.get("_error") or m.get("usageKey") is None:
        return name, {"lineage": "unknown", "note": "match_failed"}
    p = get_json(PARENTS.format(key=m["usageKey"]))
    if isinstance(p, dict) and p.get("_error"):
        return name, {"lineage": "unknown", "note": "parents_failed"}
    parents = p if isinstance(p, list) else (p or {}).get("parents") or []
    return name, lineage_from_parents(parents)


def main():
    draft = json.loads((PREP / "mapping_draft.json").read_text(encoding="utf-8"))["mapping"]
    targets = [
        g
        for g, m in draft.items()
        if m.get("kind") == "genus"
        and m.get("verdict") in ("exact", "authority", "conflict")
        and m.get("source") == "gbif"  # 精确匹配:仅 GBIF 单源(PBDB 源已有谱系)
    ]
    con = sqlite3.connect(DB)
    con.execute(
        "CREATE TABLE IF NOT EXISTS lineage (name TEXT PRIMARY KEY, result TEXT, fetched_at TEXT)"
    )
    done = {r[0] for r in con.execute("SELECT name FROM lineage")}
    todo = [g for g in targets if g not in done]
    print(f"GBIF-only 属待查谱系 {len(todo)} / 目标 {len(targets)}", flush=True)

    n = 0
    with ThreadPoolExecutor(max_workers=12) as ex:
        for fut in as_completed([ex.submit(work, g) for g in todo]):
            name, res = fut.result()
            if "_error" in res:
                continue
            con.execute(
                "INSERT OR REPLACE INTO lineage VALUES (?,?,?)",
                (name, json.dumps(res, ensure_ascii=False), time.strftime("%F %T")),
            )
            n += 1
            if n % 200 == 0:
                con.commit()
                print(f"  {n}", flush=True)
    con.commit()
    # 统计
    cnt = {}
    for g in todo:
        r = con.execute("SELECT result FROM lineage WHERE name=?", (g,)).fetchone()
        if r:
            k = json.loads(r[0]).get("lineage")
            cnt[k] = cnt.get(k, 0) + 1
    con.close()
    print(f"完成 {n};谱系分布 {cnt}", flush=True)


if __name__ == "__main__":
    main()
