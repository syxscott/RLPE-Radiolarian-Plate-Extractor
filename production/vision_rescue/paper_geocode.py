#!/usr/bin/env python3
"""Phase 1.1:论文级 geocoding —— LLM 从 abstract/方法文本提取采样点坐标。

输入:matches_final_enriched_v4.jsonl 的 paper_metadata.abstract(92% 覆盖)
输出:work/manifests/paper_geocode.json
      {paper_id: {lat, lon, confidence: exact|approximate|region,
                  description, location_names, source: "abstract"}}

反过拟合:纯抽取任务(LLM 只抄文本里出现的坐标或命名地名),不生成;
confidence 三档语义:exact=文中给出数值坐标;approximate=给出具体小地名
(城镇/钻孔编号);region=仅大区域(国家/海盆)。下游按需取用。
断点续跑:已判定的 paper_id 跳过。
"""

import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, "/home/user/shenyaxuan/RLPE-Radiolarian-Plate-Extractor/src")
from rlpe.llm_backends import AnthropicCompatBackend
from rlpe.llm_settings import load_llm_settings

ROOT = Path("/home/user/shenyaxuan/Radiolaria_Production")
SRC = ROOT / "work" / "manifests" / "matches_final_enriched_v4.jsonl"
OUT = ROOT / "work" / "manifests" / "paper_geocode.json"
MAX_CONCURRENT = 2
LIMIT = int(sys.argv[1]) if len(sys.argv) > 1 else 0

PROMPT = (
    "You are given the abstract (and title) of a paleontology paper. Extract the "
    "GEOGRAPHIC LOCATION of the studied samples/material.\n"
    "Rules:\n"
    "- confidence='exact' ONLY if numeric coordinates appear in the text\n"
    "- confidence='approximate' if a specific small locality (site number, town, "
    "section name, DSDP/ODP/IODP site) is named\n"
    "- confidence='region' if only a country/large sea/basin is named\n"
    "- confidence='none' if no geographic information at all\n"
    "- lat/lon: decimal degrees; if the text has no numeric coordinates, give your "
    "best-known coordinates for the named place (null if unknown)\n"
    "Output ONLY JSON:\n"
    '{"confidence": "exact|approximate|region|none", "lat": 43.17, "lon": 135.0, '
    '"location_names": ["DSDP Site 289"], "description": "<one sentence>"}'
)


def make_backend():
    s = load_llm_settings()
    return AnthropicCompatBackend(
        api_key=s.api_key,
        base_url=s.base_url,
        model=s.model,
        max_output_tokens=8000,  # GLM thinking 吃预算(冒烟实证)
        max_concurrent=MAX_CONCURRENT,
        timeout_sec=240,
        max_retries=3,
        data_outbound_policy="api_redacted",
    )


def loose_json(result):
    for src in (result.get("raw_text") or "", result.get("thinking") or ""):
        blocks = re.findall(r"\{[^{}]*\}", src, re.DOTALL)
        for b in reversed(blocks):
            try:
                return json.loads(b)
            except ValueError:
                continue
        m = re.search(r"\{.*\}", src, re.DOTALL)
        if m:
            try:
                return json.loads(m.group())
            except ValueError:
                pass
    return None


def load_papers():
    papers = {}
    with SRC.open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except ValueError:
                continue
            pid = r.get("paper_id")
            if pid in papers:
                continue
            pm = r.get("paper_metadata") or {}
            if isinstance(pm, dict) and pm.get("abstract"):
                papers[pid] = {
                    "pid": pid,
                    "title": str(pm.get("title") or "")[:200],
                    "abstract": str(pm.get("abstract"))[:2600],
                }
    return papers


def main():
    papers = load_papers()
    done = {}
    if OUT.exists():
        try:
            done = json.loads(OUT.read_text(encoding="utf-8"))
        except ValueError:
            done = {}
    todo = [p for p in papers.values() if p["pid"] not in done]
    if LIMIT:
        todo = todo[:LIMIT]
    print(f"papers={len(papers)} done={len(done)} todo={len(todo)}", flush=True)
    backend = make_backend()
    t0 = time.time()
    n_done = 0

    def work(p):
        res = backend.infer_text(
            system_prompt="You output ONLY a JSON object.",
            user_prompt=f"TITLE: {p['title']}\n\nABSTRACT:\n{p['abstract']}\n\n{PROMPT}",
        )
        j = loose_json(res)
        if not j:
            return p["pid"], {"confidence": "none", "error": "no-json"}
        conf = str(j.get("confidence") or "none").lower()
        if conf not in ("exact", "approximate", "region", "none"):
            conf = "none"
        lat, lon = j.get("lat"), j.get("lon")
        try:
            lat = round(float(lat), 4) if lat is not None else None
            lon = round(float(lon), 4) if lon is not None else None
        except (TypeError, ValueError):
            lat = lon = None
        if conf in ("exact", "approximate", "region") and (lat is None or lon is None):
            if conf != "none" and lat is None and lon is None:
                pass  # 地名级条目允许无坐标(下游 geocoder 兜底)
        return p["pid"], {
            "confidence": conf,
            "lat": lat,
            "lon": lon,
            "location_names": [str(x) for x in (j.get("location_names") or [])][:5],
            "description": str(j.get("description") or "")[:200],
            "source": "abstract",
        }

    with ThreadPoolExecutor(max_workers=MAX_CONCURRENT) as pool:
        futs = [pool.submit(work, p) for p in todo]
        for fut in as_completed(futs):
            pid, rec = fut.result()
            done[pid] = rec
            n_done += 1
            if n_done % 200 == 0:
                OUT.write_text(json.dumps(done, ensure_ascii=False), encoding="utf-8")
                rate = n_done / (time.time() - t0) * 60
                print(
                    f"[{n_done}/{len(todo)}] {rate:.0f}/min ETA {(len(todo) - n_done) / max(rate, 0.1):.0f}min",
                    flush=True,
                )
    OUT.write_text(json.dumps(done, ensure_ascii=False), encoding="utf-8")
    from collections import Counter

    dist = Counter(v.get("confidence") for v in done.values())
    print("DONE", dict(dist), flush=True)


if __name__ == "__main__":
    main()
