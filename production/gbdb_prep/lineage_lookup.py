#!/usr/bin/env python3
"""GBDB 上传准备 Stage B2:PBDB 分类树谱系验证(LLM 仲裁的严格替代)。

对以下三类名查 PBDB taxa/single.json?show=phylo,拿门/纲/目/科谱系:
  1. 权威命中的属(taxon_id 已在 authority_cache)
  2. species_verified 双名(同样有 taxon_id)
  3. 1,280 个纠错候选双名(先 PBDB list.json 精确查,命中再查谱系)
判定(封闭域,基于 PBDB 谱系字段,不用 LLM):
  radiolarian := phl∈{Radiozoa,Radiolaria} 或 cll==Polycystinea
                 或 odl∈{Nassellaria,Spumellaria,Albaillellaria,Entactinaria,Collodaria}
  other       := 谱系存在且非上述(如 Mollusca/Ciliophora/Chordata)
  unknown     := 无谱系字段(保留,交人工/GBDB name matching)
结果入 SQLite lineage 表,断点续跑。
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
PHYLO = "https://paleobiodb.org/data1.2/taxa/single.json?id={}&show=phylo"
PBDB_LIST = "https://paleobiodb.org/data1.2/taxa/list.json?name={}"

RADIO_ODO = {"Nassellaria", "Spumellaria", "Albaillellaria", "Entactinaria", "Collodaria"}
RADIO_PHL = {"Radiozoa", "Radiolaria"}


def session():
    import threading

    if not hasattr(threading.current_thread(), "_s"):
        s = requests.Session()
        s.headers["User-Agent"] = "RLPE-GBDB-prep/1.0"
        threading.current_thread()._s = s
    return threading.current_thread()._s


def radiolarian_of(rec: dict):
    phl = (rec.get("phl") or "").strip()
    cll = (rec.get("cll") or "").strip()
    odl = (rec.get("odl") or "").strip()
    if phl in RADIO_PHL or cll == "Polycystinea" or odl in RADIO_ODO:
        return "radiolarian"
    if phl or cll or odl:
        return "other"
    return "unknown"


def fetch_json(url, timeout=20):
    for attempt in (1, 2):
        try:
            r = session().get(url, timeout=timeout)
            return r.json()
        except Exception as e:
            if attempt == 2:
                return {"_error": f"{type(e).__name__}: {e}"}
            time.sleep(1.2)


def phylo_for(taxon_id: str):
    d = fetch_json(PHYLO.format(urllib.parse.quote(taxon_id)))
    if "_error" in d:
        return d
    recs = d.get("records") or []
    if not recs:
        return {"lineage": "unknown"}
    r0 = recs[0]
    return {
        "lineage": radiolarian_of(r0),
        "phl": r0.get("phl"),
        "cll": r0.get("cll"),
        "odl": r0.get("odl"),
        "fml": r0.get("fml"),
        "rank": r0.get("rnk"),
        "name": r0.get("nam"),
    }


def main():
    cache = sqlite3.connect(DB)
    cache.execute(
        "CREATE TABLE IF NOT EXISTS lineage (name TEXT PRIMARY KEY, result TEXT, fetched_at TEXT)"
    )
    done = {r[0] for r in cache.execute("SELECT name FROM lineage")}

    auth = {}
    for name, source, res in cache.execute("SELECT name, source, result FROM lookups"):
        auth.setdefault(name, {})[source] = json.loads(res)

    todo = {}  # name -> task spec
    for name, srcs in auth.items():
        pb = srcs.get("pbdb") or {}
        tid = pb.get("taxon_id")
        if tid and name not in done:
            todo[name] = ("phylo", tid)
    # 纠错候选双名:先精确查 PBDB
    draft = json.loads((PREP / "mapping_draft.json").read_text(encoding="utf-8"))["mapping"]
    for name, m in draft.items():
        if m.get("verdict") == "corrected_candidate" and name not in done:
            todo[name] = ("candidate", m.get("accepted") or "")
    print(f"谱系待查 {len(todo)}(已缓存 {len(done)})", flush=True)

    def work(item):
        name, (task, arg) = item
        if task == "phylo":
            return name, phylo_for(arg)
        # candidate: 确认"候选修正名"在 PBDB 精确存在(arg=候选名,非原始错拼)
        d = fetch_json(PBDB_LIST.format(urllib.parse.quote(arg)))
        recs = (d or {}).get("records") or []
        exact = next((r for r in recs if (r.get("nam") or "").lower() == (arg or "").lower()), None)
        if exact is None:
            return name, {"lineage": "not_in_pbdb"}
        r = phylo_for(exact.get("oid"))
        return name, r

    n_ok = 0
    with ThreadPoolExecutor(max_workers=12) as ex:
        for fut in as_completed([ex.submit(work, it) for it in list(todo.items())]):
            name, res = fut.result()
            if "_error" in res:
                continue  # 不缓存,重跑补查
            cache.execute(
                "INSERT OR REPLACE INTO lineage VALUES (?,?,?)",
                (name, json.dumps(res, ensure_ascii=False), time.strftime("%F %T")),
            )
            n_ok += 1
            if n_ok % 300 == 0:
                cache.commit()
                print(f"  {n_ok} done", flush=True)
    cache.commit()
    cache.close()
    print(f"谱系查询完成: {n_ok}", flush=True)


if __name__ == "__main__":
    main()
