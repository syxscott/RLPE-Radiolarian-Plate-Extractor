#!/usr/bin/env python3
"""Phase 1.2:locality 文本 geocoding —— 唯一地名串批量解析坐标。

输入:matches_final_enriched_v4.jsonl 的 geology_summary.locality(非空)
去重:唯一字符串才调 LLM(预计 3-5 千条)
输出:work/manifests/locality_geocode.json
      {locality_str: {lat, lon, confidence: exact|approximate|region|none,
                      resolved_name}}
同 paper_geocode 的抽取式契约:坐标仅在文本可推断时给出;三档置信度。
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
OUT = ROOT / "work" / "manifests" / "locality_geocode.json"
MAX_CONCURRENT = 2
LIMIT = int(sys.argv[1]) if len(sys.argv) > 1 else 0

PROMPT = (
    "You are a geographic gazetteer for paleontology. For this sampling locality "
    "description, resolve it to decimal degrees coordinates.\n"
    "confidence: 'exact' if it names a precise site/section; 'approximate' if a "
    "town/island/formation; 'region' if only country/sea/basin; 'none' if "
    "unresolvable (not a place, or too vague).\n"
    'Output ONLY JSON: {"confidence": "...", "lat": 43.17, "lon": 135.0, '
    '"resolved_name": "<canonical place name>"}\n\n'
    "LOCALITY: "
)


def make_backend():
    s = load_llm_settings()
    return AnthropicCompatBackend(
        api_key=s.api_key,
        base_url=s.base_url,
        model=s.model,
        max_output_tokens=8000,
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


def main():
    uniq = set()
    with SRC.open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except ValueError:
                continue
            gs = (r.get("metadata") or {}).get("geology_summary")
            if isinstance(gs, str):
                try:
                    gs = json.loads(gs)
                except (ValueError, TypeError):
                    gs = None
            if not isinstance(gs, dict):
                continue
            loc = (gs.get("locality") or "").strip()
            if loc:
                uniq.add(loc)
    done = {}
    if OUT.exists():
        try:
            done = json.loads(OUT.read_text(encoding="utf-8"))
        except ValueError:
            done = {}
    todo = sorted(u for u in uniq if u not in done)
    if LIMIT:
        todo = todo[:LIMIT]
    print(f"unique localities={len(uniq)} done={len(done)} todo={len(todo)}", flush=True)
    backend = make_backend()
    t0 = time.time()
    n_done = 0

    def work(loc):
        res = backend.infer_text(
            system_prompt="You output ONLY a JSON object.", user_prompt=PROMPT + loc[:300]
        )
        j = loose_json(res)
        if not j:
            return loc, {"confidence": "none", "error": "no-json"}
        conf = str(j.get("confidence") or "none").lower()
        if conf not in ("exact", "approximate", "region", "none"):
            conf = "none"
        lat, lon = j.get("lat"), j.get("lon")
        try:
            lat = round(float(lat), 4) if lat is not None else None
            lon = round(float(lon), 4) if lon is not None else None
        except (TypeError, ValueError):
            lat = lon = None
        if lat is not None and (abs(lat) > 90 or abs(lon or 0) > 180):
            lat = lon = None
        return loc, {
            "confidence": conf,
            "lat": lat,
            "lon": lon,
            "resolved_name": str(j.get("resolved_name") or "")[:120],
        }

    with ThreadPoolExecutor(max_workers=MAX_CONCURRENT) as pool:
        futs = [pool.submit(work, loc) for loc in todo]
        for fut in as_completed(futs):
            loc, rec = fut.result()
            done[loc] = rec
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
