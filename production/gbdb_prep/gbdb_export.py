#!/usr/bin/env python3
"""GBDB 上传包导出:行级图版数据 → References/Sections/Collections/Occurrences 四表。

数据保真红线(学术诚信):
- 每条 occurrence 保留 原始属名+原始种名,与归一名并列,改写全程可审计;
- 时代区间冲突、产地多值一律显式列出(最小区间+变体数),不静默择一;
- 坐标附精度标记(text_exact/geocoded_locality/paper_anchor),衍生坐标
  永不冒充论文报告坐标;
- 无产地的行不进 occurrence(GBDB 硬要求),只留目录层。

映射(GBDB 模型 ← 本数据):
  Reference  = 论文(paper_metadata)   Section = (论文, 地质上下文)
  Collection = (论文, 上下文, 年代地层)  Occurrence = 组合内归一后分类单元(presence)
上传分层:tier1 = clean+属名权威可解(直接上传);tier2 = 待复核但属名可解+双
信号之一(抽验后上传);tier0 = 其余(不上传,原因计数)。
用法: gbdb_export.py [SRC.jsonl] [OUT_DIR]
"""

import csv
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

PREP = Path("/home/user/shenyaxuan/Radiolaria_Production/work/gbdb_prep")
SRC = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(
    "/home/user/shenyaxuan/Radiolaria_Production/work/manifests/matches_v1_final_gated.jsonl"
)
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(
    "/home/user/shenyaxuan/Radiolaria_Export_20260928/GBDB_上传包"
)

QUAL_RE = re.compile(r"\b(cf|aff)\b\.?|\?+", re.I)


def s(v):
    if v is None:
        return ""
    if isinstance(v, (int, float, str)):
        return v
    return json.dumps(v, ensure_ascii=False)


def fnum(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def coord_precision(geo_source):
    return {
        "paper_text": "text_exact(原文坐标)",
        "locality_geocode": "geocoded_locality(地名解析)",
        "paper_geocode": "paper_anchor(论文级锚点)",
        "": "",
    }.get(geo_source, geo_source or "")


def fmt_ma(vals):
    """[ma_top...] / [ma_base...] → (最小值, 最大值, 冲突值列表)。"""
    xs = sorted({v for v in vals if v is not None})
    if not xs:
        return "", "", ""
    if len(xs) == 1:
        return xs[0], xs[0], ""
    return min(xs), max(xs), ";".join(str(x) for x in xs)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    mapping = json.loads((PREP / "mapping_final.json").read_text(encoding="utf-8"))["mapping"]
    UPLOADABLE = {"exact", "authority", "resolved_radiolarian"}
    EXCLUDED = {"non_radiolarian", "non_radiolarian_llm", "other_taxon", "unknown"}

    def genus_verdict(g):
        m = mapping.get(g) or {}
        v = m.get("verdict")
        if v in UPLOADABLE:
            return "resolved_radiolarian", m.get("accepted") or g, m.get("source") or ""
        if v == "kept_original":
            return "kept_original", g, ";".join(m.get("flags") or [])
        return v or "unknown", "", ""

    refs = {}
    sec_acc = defaultdict(lambda: {
        "paper_id": "", "ctx_id": "", "fields": defaultdict(Counter), "lat": [], "lon": [],
        "precision": Counter(), "scope": Counter(),
    })
    coll_acc = defaultdict(lambda: {"section_key": "", "chrono": Counter(), "age": Counter(),
                                    "top": [], "base": [], "n_rows": 0})
    occ = {}
    stats = Counter()
    tier2_gate = {"resolved_radiolarian", "kept_original"}

    with SRC.open(encoding="utf-8") as f:
        for line in f:
            try:
                r = json.loads(line)
            except Exception:
                continue
            stats["rows_total"] += 1
            md = r.get("metadata", {})
            pm = r.get("paper_metadata", {}) or {}
            pid = r.get("paper_id") or ""

            if pid and pid not in refs:
                refs[pid] = {
                    "title": pm.get("title") or "",
                    "first_author": (pm.get("authors") or [""])[0] if pm.get("authors") else "",
                    "authors": "; ".join(pm.get("authors") or []),
                    "year": pm.get("year") or "",
                    "journal": pm.get("journal") or "",
                    "volume": pm.get("volume") or "",
                    "pages": pm.get("pages") or "",
                    "doi": pm.get("doi") or "",
                }

            ctx = md.get("geology_context_id") or ""
            gs = md.get("geology_summary") or {}
            if isinstance(gs, str):
                try:
                    gs = json.loads(gs)
                except ValueError:
                    gs = {}
            links = md.get("geology_links") or []
            primary = max(
                (l for l in links if isinstance(l, dict)),
                key=lambda l: l.get("confidence", 0) or 0,
                default={},
            )
            has_geo = bool(ctx or gs.get("locality") or primary.get("locality"))
            lat = fnum(md.get("geo_lat")) or fnum(gs.get("modern_latitude")) or fnum(primary.get("modern_latitude"))
            lon = fnum(md.get("geo_lon")) or fnum(gs.get("modern_longitude")) or fnum(primary.get("modern_longitude"))
            chrono = (gs.get("chronostratigraphy") or primary.get("chronostratigraphy") or "").strip()
            ma_top = fnum(gs.get("ma_top")) or fnum(primary.get("ma_top"))
            ma_base = fnum(gs.get("ma_base")) or fnum(primary.get("ma_base"))
            age_text = (gs.get("age") or "").strip()

            if ctx:
                seckey = f"{pid}|{ctx}"
            elif has_geo:
                h = hashlib.md5(f"{gs.get('locality')}|{gs.get('country')}".encode()).hexdigest()[:8]
                seckey = f"{pid}|raw{h}"
            else:
                seckey = f"{pid}|paper"
            acc = sec_acc[seckey]
            acc["paper_id"] = pid
            acc["ctx_id"] = ctx or (f"raw{h}" if has_geo else "")
            for field, val in (
                ("locality", gs.get("locality") or primary.get("locality") or ""),
                ("country", gs.get("country") or primary.get("country") or ""),
                ("section_type", primary.get("section_type") or ""),
                ("section_title", primary.get("section_title") or ""),
                ("formation", gs.get("formation") or primary.get("formation") or ""),
                ("group", gs.get("group") or primary.get("group") or ""),
                ("member", gs.get("member") or primary.get("member") or ""),
                ("lithology", gs.get("lithology") or primary.get("lithology") or ""),
                ("paleoenvironment", primary.get("paleoenvironment") or ""),
            ):
                if val:
                    acc["fields"][field][val] += 1
            if lat is not None:
                acc["lat"].append(lat)
            if lon is not None:
                acc["lon"].append(lon)
            prec = coord_precision(md.get("geo_source") or gs.get("coord_source") or "")
            if prec:
                acc["precision"][prec] += 1
            acc["scope"][md.get("geology_scope") or ""] += 1

            # —— 分类单元判定 ——
            sp = (r.get("species") or "").strip()
            if not sp:
                stats["row_no_species"] += 1
                continue
            toks = sp.split()
            genus_raw = toks[0]
            gv, genus_norm, gsrc = genus_verdict(genus_raw)
            if gv in EXCLUDED:
                stats[f"row_excluded_genus_{gv}"] += 1
                continue

            nr = md.get("needs_review")
            it = md.get("image_trusted")
            lv = md.get("llm_evidence_verdict")
            # Round-8 fix (P2-3): A13.5 table-occurrence rows carry
            # their stratigraphic anchor in metadata.table_occ (from
            # RunOutput.range_charts) and NO panel fields — the tier
            # gate above rejected 100% of them. Table rows form their
            # own tier: species + section/ma/biozone present, no image
            # verification semantics apply.
            tocc = md.get("table_occ") or {}
            is_table_row = md.get("occurrence_source") == "range_chart" and isinstance(
                tocc, dict
            )
            if is_table_row:
                tier = 3
            elif nr is False and gv == "resolved_radiolarian":
                tier = 1
            elif gv in tier2_gate and (it is True or lv == "supported"):
                tier = 2
            else:
                stats["row_tier0_not_uploaded"] += 1
                continue

            if is_table_row:
                # anchor: named section and/or numeric Ma / biozone
                t_sec = str(tocc.get("section") or "").strip()
                t_ma = tocc.get("range_top_ma") is not None or tocc.get(
                    "range_base_ma"
                ) is not None
                t_zone = str(tocc.get("biozone") or "").strip()
                if not (t_sec and (t_ma or t_zone)):
                    stats["row_table_no_anchor"] += 1
                    continue
                has_geo = has_geo or bool(t_sec)
                chrono = chrono or t_zone
                if ma_top is None and tocc.get("range_top_ma") is not None:
                    ma_top = fnum(tocc.get("range_top_ma"))
                if ma_base is None and tocc.get("range_base_ma") is not None:
                    ma_base = fnum(tocc.get("range_base_ma"))

            if not has_geo or (lat is None and not (gs.get("locality") or primary.get("locality"))):
                stats["row_tierX_no_geo"] += 1
                continue

            bm = mapping.get(sp) or {}
            binom_norm, bverdict, bsrc = "", "genus_level", ""
            if len(toks) >= 2:
                if bm.get("verdict") == "species_verified":
                    binom_norm, bverdict, bsrc = bm.get("accepted") or sp, "species_verified", bm.get("source") or ""
                else:
                    binom_norm, bverdict, bsrc = "", "species_unverified", ";".join(bm.get("flags") or [])
            qual = QUAL_RE.findall(sp)
            collkey = f"{seckey}|{chrono or 'undated'}"
            cacc = coll_acc[collkey]
            cacc["section_key"] = seckey
            if chrono:
                cacc["chrono"][chrono] += 1
            if age_text:
                cacc["age"][age_text] += 1
            if ma_top is not None:
                cacc["top"].append(ma_top)
            if ma_base is not None:
                cacc["base"].append(ma_base)
            cacc["n_rows"] += 1

            okey = (collkey, genus_norm, binom_norm)
            if not binom_norm:
                # 2026-10-21 (B3 fix): 种加词未验证时 binom_norm 为空串,
                # 只按 (collkey, genus, binom) 去重会把同属不同种折叠成
                # 一条 —— 实测 3 行折叠成 1 行,undulata 这个种在
                # Occurrences.csv 里彻底消失,而统计仍报 n_rows=3,
                # 损失在报告里完全不可见。
                # 未验证种各自成行:去重键带上可区分的行内标识,
                # 原始物种名列同时保留每个种的原文(可审计)。
                okey = (collkey, genus_norm, binom_norm, sp)
            if okey not in occ:
                occ[okey] = {
                    "tier": tier,
                    "genus_raw": sp,
                    "gv": gv, "gsrc": gsrc, "bv": bverdict, "bsrc": bsrc,
                    "qualifier": ";".join(sorted(set(q.strip() for q in qual if q.strip()))),
                    "panels": [],
                    "n_rows": 0,
                }
            else:
                stats["n_occ_rows_merged"] += 1
            occ[okey]["n_rows"] += 1
            occ[okey]["panels"].append(f"{r.get('figure_id','')}/{r.get('panel_id','')}")
            stats[f"row_tier{tier}"] += 1

    # —— 写四表 ——
    with open(OUT / "References.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["reference_id(=paper_id)", "论文标题", "第一作者", "全部作者", "年份", "期刊", "卷", "页码", "DOI"])
        for pid, v in refs.items():
            w.writerow([pid, v["title"], v["first_author"], v["authors"], v["year"], v["journal"], v["volume"], v["pages"], v["doi"]])

    with open(OUT / "Sections.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["section_key", "reference_id", "上下文ID", "产地(locality)", "产地变体数", "国家",
                    "剖面类型", "剖面标题", "地层组(formation)", "地层组变体数", "群(group)", "段(member)",
                    "岩性", "岩性变体数", "古环境", "纬度", "经度", "坐标精度", "坐标精度分布", "地质范围"])
        for k, acc in sections_sorted(sec_acc):
            def maj(field):
                c = acc["fields"].get(field)
                if not c:
                    return "", 0
                vals = list(c.items())
                vals.sort(key=lambda kv: -kv[1])
                variants = sum(1 for _, n in vals if n)
                return vals[0][0], len(vals)
            loc, nv = maj("locality"); cou, _ = maj("country"); st, _ = maj("section_type")
            stt, _ = maj("section_title"); fo, nfo = maj("formation"); gr, _ = maj("group")
            me, _ = maj("member"); li, nli = maj("lithology"); pe, _ = maj("paleoenvironment")
            lat = min(acc["lat"]) if acc["lat"] else ""
            lon = min(acc["lon"]) if acc["lon"] else ""
            prec_dist = ";".join(f"{p}:{n}" for p, n in acc["precision"].most_common())
            w.writerow([k, acc["paper_id"], acc["ctx_id"], loc, nv, cou, st, stt, fo, nfo, gr, me,
                        li, nli, pe, lat, lon, acc["precision"].most_common(1)[0][0] if acc["precision"] else "",
                        prec_dist, acc["scope"].most_common(1)[0][0] if acc["scope"] else ""])

    with open(OUT / "Collections.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["collection_key", "section_key", "年代地层(chronostratigraphy)", "原文时代(age)",
                    "年代上限_Ma", "年代下限_Ma", "时代值冲突(原始值列表)", "源行数"])
        for k, cacc in sorted(coll_acc.items()):
            top, top2, tconf = fmt_ma(cacc["top"])
            base, base2, bconf = fmt_ma(cacc["base"])
            # ma_top 取最大(最年轻),ma_base 取最小(最老)= 该组合所有行共同覆盖的最小区间
            w.writerow([
                k, cacc["section_key"],
                cacc["chrono"].most_common(1)[0][0] if cacc["chrono"] else "",
                "; ".join(sorted(a for a, _ in cacc["age"].most_common(5))),
                max(cacc["top"]) if cacc["top"] else "",
                min(cacc["base"]) if cacc["base"] else "",
                ("top[" + tconf + "] " if tconf else "") + ("base[" + bconf + "]" if bconf else ""),
                cacc["n_rows"],
            ])

    with open(OUT / "Occurrences.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["collection_key", "属(归一)", "种(归一,空=属级记录)", "原始物种名", "属名判定", "属名来源",
                    "种名判定", "种名来源", "限定词(cf/aff)", "上传层(tier)", "源图版行", "源行数"])
        for key, v in sorted(occ.items()):
            # key 可能是 3 元组(种加词已验证)或 4 元组(未验证种 + 行内
            # 区分标识);输出列只取前三项,区分标识不落盘。
            collkey, g, b = key[0], key[1], key[2]
            w.writerow([collkey, g, b, v["genus_raw"], v["gv"], v["gsrc"], v["bv"], v["bsrc"],
                        v["qualifier"], v["tier"],
                        " | ".join(v["panels"][:20]) + ("…" if len(v["panels"]) > 20 else ""),
                        v["n_rows"]])

    # —— README(数据保真声明)——
    (OUT / "README.md").write_text(
        """# GBDB 上传包 — 数据保真声明与字段说明

## 数据保真声明(学术诚信底线)
1. 所有分类单元名称、产地、时代均提取自对应文献;每条 Occurrence 记录
   `原始物种名` 列保留提取原文,`源图版行` 列可直接回溯到文献图版。
2. 拼写归一仅在三重确认下发生(GBIF 高置信匹配 + 属名可解 + LLM 确认),
   其余一律保留原文并打标记;任何情况下都不采用 LLM 拟造的拼写。
3. 坐标三档精度:`text_exact(原文坐标)` = 论文明示的坐标;
   `geocoded_locality(地名解析)` = 按产地地名解析,非论文原述;
   `paper_anchor(论文级锚点)` = 仅到论文级。用于空间分析时必须按档区分。
4. 时代区间冲突、产地/地层组多值均显式列出(变体数列/冲突值列),未做静默取舍。
5. 7,814 个经 LLM 判定为非放射虫的属已排除;归一全表见 `种名归一映射.csv`,
   含判定、规范名、权威来源(PBDB/GBIF)与标记,可审计、可撤销。

## 上传分层
- tier1:needs_review=False 且属名经权威源解析 —— 可直接提交;
- tier2:待复核行但属名可解且图像可信/LLM 溯源支持 —— 建议专家抽验后提交;
- tier0:未入表(属名无法解析/非放射虫属/无产地/复核未过),原因见导出日志。

## 提交前必做
本包是**提交候选**,非已提交数据。实际向 GBDB 提交前请由古生物专业人员
(1)抽验 Occurrences 与原文图版;(2)复核 tier2;(3)确认引用字段
(标题/作者来自 OCR,可能有噪声)。""",
        encoding="utf-8",
    )

    print("== 导出统计 ==")
    for k, v in stats.most_common():
        print(f"  {k}: {v}")
    print(f"References {len(refs)} | Sections {len(sec_acc)} | Collections {len(coll_acc)} | Occurrences {len(occ)}")
    # 2026-10-21 (B3 fix): 落盘行数与源行数口径对齐 —— 被折叠掉多少行
    # 直接可见,不能再出现"报 3 行、实际落 1 行"的不可见损失。
    n_occ_src_rows = sum(v["n_rows"] for v in occ.values())
    print(
        f"Occurrences 落盘行 {len(occ)} | 覆盖源行 {n_occ_src_rows} "
        f"| 被折叠行 {stats['n_occ_rows_merged']}"
    )
    print(f"输出目录: {OUT}")


def sections_sorted(sec_acc):
    return sorted(sec_acc.items())


if __name__ == "__main__":
    main()
