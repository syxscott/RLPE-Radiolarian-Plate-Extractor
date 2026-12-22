#!/usr/bin/env python3
"""Phase 3:最终富集合并 —— 双 geocode 资产 + 古坐标重建 + 救援行并入。

输入:matches_final_enriched_v4.jsonl(gate 后全量)
资产:paper_geocode.json(论文级)/ locality_geocode.json(地名级)
     / llm_species_evidence_verdicts.jsonl(R5b)/ vision_rescue 侧车
输出:matches_v1_final.jsonl(科研交付母本)

坐标继承规则(确定性,零歧义):
  1. 行已有原文坐标(geology_summary.paleo_latitude 等)→ 保留原值不动
  2. 行 locality 命中地名级 geocode(confidence≠none)→ 继承其坐标(更精确)
  3. 否则继承论文级坐标(confidence 继承)
  新字段:metadata.geo_lat / geo_lon / geo_confidence / geo_source
         metadata.paleo_lat_rec / paleo_lon_rec(古坐标重建,via reconstruct_paleo_position)
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, "/home/user/shenyaxuan/RLPE-Radiolarian-Plate-Extractor/src")
from rlpe.paleo_reconstruction import reconstruct_paleo_position

ROOT = Path("/home/user/shenyaxuan/Radiolaria_Production")
SRC = (
    Path(sys.argv[1])
    if len(sys.argv) > 1
    else ROOT / "work" / "manifests" / "matches_final_enriched_v4.jsonl"
)
OUT = (
    Path(sys.argv[2])
    if len(sys.argv) > 2
    else ROOT / "work" / "manifests" / "matches_v1_final.jsonl"
)
PG = json.load(open(ROOT / "work/manifests/paper_geocode.json", encoding="utf-8"))
LG = json.load(open(ROOT / "work/manifests/locality_geocode.json", encoding="utf-8"))
RESCUE_DIR = ROOT / "work" / "vision_rescue"

_CONF_RANK = {"exact": 3, "approximate": 2, "region": 1, "none": 0}


def main():
    # 救援侧车行(vision_rescue 完成的篇目)
    rescue_rows = []
    for f in sorted(RESCUE_DIR.glob("*.json")):
        if f.name.endswith("_vision.json") or f.name.endswith("_textcit.json"):
            continue
        try:
            d = json.loads(f.read_text(encoding="utf-8"))
        except ValueError:
            continue
        if d.get("rows"):
            rescue_rows.extend(d["rows"])
    print(f"rescue sidecar rows: {len(rescue_rows)}", flush=True)

    n = hit_p = hit_l = paleo_n = 0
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
            pid = r.get("paper_id")
            md = r.setdefault("metadata", {})
            gs = md.get("geology_summary")
            if isinstance(gs, str):
                try:
                    gs = json.loads(gs)
                except (ValueError, TypeError):
                    gs = None

            loc = (gs or {}).get("locality") if isinstance(gs, dict) else None
            loc_key = (loc or "").strip()

            # 1) 原文坐标保留
            if isinstance(gs, dict):
                ml, mo = gs.get("modern_latitude"), gs.get("modern_longitude")
                if ml not in (None, "") and mo not in (None, ""):
                    md["geo_lat"], md["geo_lon"] = ml, mo
                    md["geo_confidence"] = "exact"
                    md["geo_source"] = "paper_text"

            # 2) 地名级继承(优先,更精确)
            if "geo_lat" not in md and loc_key and loc_key in LG:
                v = LG[loc_key]
                if v.get("lat") is not None and v.get("confidence") != "none":
                    md["geo_lat"], md["geo_lon"] = v["lat"], v["lon"]
                    md["geo_confidence"] = v["confidence"]
                    md["geo_source"] = "locality_geocode"
                    hit_l += 1

            # 3) 论文级继承
            if "geo_lat" not in md and pid in PG:
                v = PG[pid]
                if v.get("lat") is not None and v.get("confidence") != "none":
                    md["geo_lat"], md["geo_lon"] = v["lat"], v["lon"]
                    md["geo_confidence"] = v["confidence"]
                    md["geo_source"] = "paper_geocode"
                    hit_p += 1

            # 古坐标重建:有现代坐标 + 有 age 才尝试
            age = None
            if isinstance(gs, dict):
                try:
                    a_top, a_base = gs.get("ma_top"), gs.get("ma_base")
                    vals = [float(x) for x in (a_top, a_base) if x not in (None, "")]
                    if vals:
                        age = sum(vals) / len(vals)
                except (TypeError, ValueError):
                    age = None
            if md.get("geo_lat") is not None and age:
                try:
                    plat, plon = reconstruct_paleo_position(
                        float(md["geo_lat"]), float(md["geo_lon"]), age
                    )
                    if plat is not None:
                        md["paleo_lat_rec"] = round(plat, 4)
                        md["paleo_lon_rec"] = round(plon, 4) if plon is not None else None
                        md["paleo_age_used"] = round(age, 2)
                        paleo_n += 1
                except Exception:
                    pass

            out.write(json.dumps(r, ensure_ascii=False) + "\n")

        # 救援行追加(独立 vision_rescue 方法标记)
        for r in rescue_rows:
            r.setdefault("metadata", {})["needs_review"] = True
            out.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(
        json.dumps(
            {
                "n_input_rows": n,
                "n_rescue_rows_appended": len(rescue_rows),
                "n_output_rows": n + len(rescue_rows),
                "geo_from_locality": hit_l,
                "geo_from_paper": hit_p,
                "paleo_reconstructed": paleo_n,
                "out": str(OUT),
            },
            ensure_ascii=False,
            indent=1,
        )
    )


if __name__ == "__main__":
    main()
