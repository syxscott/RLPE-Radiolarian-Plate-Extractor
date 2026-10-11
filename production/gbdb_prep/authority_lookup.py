#!/usr/bin/env python3
"""GBDB 上传准备 Stage B:属名/双名 × PBDB + GBIF 权威查询。

- SQLite 缓存(work/gbdb_prep/authority_cache.db),断点续跑,重跑只查缺
- 来源:
  * PBDB  https://paleobiodb.org/data1.2/taxa/list.json?name=X      (化石分类权威)
  * GBIF  https://api.gbif.org/v1/species/match?name=X              (backbone,含 IRMNG 化石属)
- 6 线程,礼貌限速;5xx/超时重试一次,失败记 error 可重查
"""

import json
import sqlite3
import sys
import threading
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

PREP = Path("/home/user/shenyaxuan/Radiolaria_Production/work/gbdb_prep")
DB = PREP / "authority_cache.db"
INV = PREP / "name_inventory.json"

PBDB = "https://paleobiodb.org/data1.2/taxa/list.json?name={}"
GBIF = "https://api.gbif.org/v1/species/match?name={}&strict=false"

_local = threading.local()


def _session():
    if not hasattr(_local, "s"):
        s = requests.Session()
        s.headers["User-Agent"] = "RLPE-GBDB-prep/1.0 (research export)"
        _local.s = s
    return _local.s


def fetch(url: str, timeout: int = 20):
    for attempt in (1, 2):
        try:
            r = _session().get(url, timeout=timeout)
            return r.json()
        except Exception as e:
            if attempt == 2:
                return {"_error": f"{type(e).__name__}: {e}"}
            time.sleep(1.5 * attempt)


def lookup_pbdb(name: str):
    d = fetch(PBDB.format(urllib.parse.quote(name)))
    if "_error" in d:
        return d
    recs = d.get("records") or []
    if not recs:
        return {"match": None}
    r0 = recs[0]
    return {
        "match": r0.get("nam"),
        "accepted": r0.get("accn") or r0.get("nam"),
        "rank": r0.get("rnk"),
        "taxon_id": r0.get("oid"),
        "extinct": r0.get("ext"),
        "n_records": len(recs),
    }


def lookup_gbif(name: str):
    d = fetch(GBIF.format(urllib.parse.quote(name)))
    if "_error" in d:
        return d
    if not d or d.get("matchType") == "NONE":
        return {"matchType": "NONE"}
    return {
        "matchType": d.get("matchType"),
        "accepted": d.get("accepted") or d.get("canonicalName") or d.get("scientificName"),
        "canonical": d.get("canonicalName"),
        "rank": d.get("rank"),
        "status": d.get("status"),
        "confidence": d.get("confidence"),
        "note": d.get("note"),
    }


def init_db():
    con = sqlite3.connect(DB)
    con.execute(
        "CREATE TABLE IF NOT EXISTS lookups (name TEXT, source TEXT, result TEXT, fetched_at TEXT,"
        " PRIMARY KEY (name, source))"
    )
    con.commit()
    return con


def worker(item):
    name, source = item
    fn = lookup_pbdb if source == "pbdb" else lookup_gbif
    res = fn(name)
    ok = "_error" not in res
    return name, source, res, ok


def main():
    inv = json.loads(INV.read_text(encoding="utf-8"))
    names = list(inv["genera"].keys()) + list(inv["binomens"].keys())
    names = sorted(set(names))
    con = init_db()
    done = {
        (r[0], r[1])
        for r in con.execute("SELECT name, source FROM lookups")
    }
    todo = [(n, s) for n in names for s in ("pbdb", "gbif") if (n, s) not in done]
    print(f"唯一名 {len(names)},待查 {len(todo)}(已缓存 {len(done)})", flush=True)

    n_ok = n_err = 0
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=12) as ex:
        batch = []
        for fut in as_completed([ex.submit(worker, it) for it in todo]):
            name, source, res, ok = fut.result()
            if ok:
                con.execute(
                    "INSERT OR REPLACE INTO lookups VALUES (?,?,?,?)",
                    (name, source, json.dumps(res, ensure_ascii=False), time.strftime("%F %T")),
                )
                n_ok += 1
            else:
                n_err += 1  # error 不缓存,重跑可重查
            batch.append((name, source, res, ok))
            if (n_ok + n_err) % 500 == 0:
                con.commit()
                print(
                    f"  {n_ok + n_err}/{len(todo)} ok={n_ok} err={n_err} "
                    f"{time.time() - t0:.0f}s",
                    flush=True,
                )
    con.commit()
    con.close()
    print(f"完成: ok={n_ok} err={n_err} 用时 {time.time() - t0:.0f}s;错误重跑即可补查", flush=True)


if __name__ == "__main__":
    main()
