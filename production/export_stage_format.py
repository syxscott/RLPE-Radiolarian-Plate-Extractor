#!/usr/bin/env python3
"""按《二三叠放射虫数据库.xlsx》格式整理已提取数据 → 单个 xlsx。

参考库结构:每张 sheet = 一个地质时代(阶),每行 = 一条鉴定(occurrence),
22 个规范列:
  Modified stage / Original stage / Biozone / Ref / Country / State / Section /
  样品号层位 / 经度 / 纬度 / lng / lat / Lithology / Formation / Tectonic belt /
  文中鉴定 / 修改鉴定 / Genus / Family / Order / Figure / 备注

本数据 → 参考列映射(数据保真红线,不静默改写):
  Modified stage = 由 ma_top/ma_base 区间按 ICS 国际年代表(PBDB scale=1,2018+
      官方边界)确定性换算;区间跨阶时归入所含统(系列)/系;换算依据写入备注。
      无 Ma 值时若原文时代文本恰为 ICS 阶名(含早/中/晚修饰词剥离、中文名映射)
      则采用之;均无 → sheet"未定时代"。原文时代原样保留在 Original stage。
  Original stage = geology_summary.chronostratigraphy 原文。
  Biozone = geology biozone;Country = country;Section = locality(缺则
      section_title,内部锚点 panel:/paper 不进);样品号 = sample_id/sample_code。
  经度/纬度(原文) = geology_links 中带 coord_source 的 latitude/longitude
      (LLM 自正文提取的论文所述坐标);lng/lat = 管线三级 geocode 结果
      (metadata.geo_lat/lon,精度标记写入备注,衍生坐标不冒充原文坐标)。
  Lithology/Formation = 同名字段(组名含 group/member 拼接);Tectonic belt 本
      管线未提取,留空不造。
  文中鉴定 = species 原文;修改鉴定 = 仅当种名经 PBDB+GBIF 三重确认
      (mapping_final.json species_verified)才写规范双名,否则留空;
  Genus = 属名(resolved_radiolarian 写权威规范拼写,其余保留原词+备注标记);
  Family/Order = PBDB 分类树谱系(authority_cache.db lineage 表),谱系查不到
      留空,不猜。
  Ref = "第一作者 (et al./and), 年份";paper_id 写入备注保证可回溯。
  Figure = figure_number + panel。

行守恒:全部提取行(含无种名/非放射虫属行)都入表,排除与否只在备注标记,
不丢行。sheet 顺序:老→新,最后"未定时代"与"说明"。

用法: python export_stage_format.py [SRC.jsonl] [OUT.xlsx]
"""

import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import sqlite3

import xlsxwriter

PROD = Path(__file__).resolve().parent
SRC = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(
    "/home/user/shenyaxuan/Radiolaria_Production/work/manifests/matches_v1_final_gated.jsonl")
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(
    "/home/user/shenyaxuan/Radiolaria_Export_20260928/放射虫提取数据库.xlsx")
PREP = Path("/home/user/shenyaxuan/Radiolaria_Production/work/gbdb_prep")

HEADERS = [
    "Modified stage", "Original stage（原文时代）", "Biozone（生物带）",
    "Ref（文献）", "Country（国家）", "State（省）", "Section（剖面名）",
    "样品号/层位", "经度（原文）", "纬度（原文）", "lng", "lat",
    "Lithology(岩性)", "Formation(组名)", "Tectonic belt（构造带）",
    "文中鉴定", "修改鉴定", "Genus", "Family", "Order", "Figure", "备注",
]
WIDTHS = [18, 20, 24, 26, 16, 14, 24, 18, 16, 16, 10, 10, 20, 24, 24,
          32, 32, 22, 20, 18, 18, 60]

UNDATED = "未定时代"

# —— ICS 年代表(PBDB scale=1 官方边界,ics_timescale.json)——
UNITS = json.loads((PROD / "ics_timescale.json").read_text(encoding="utf-8"))
BY_NAME = {u["name"].lower(): u for u in UNITS}
EPS = 0.5  # 文献 Ma 多为整数,容许 ±0.5 Ma 边界噪声

# 中文阶名/统名 → ICS 英文名(确定性映射,不做任何推断)
ZH_MAP = {
    "长兴阶": "Changhsingian", "长兴期": "Changhsingian", "吴家坪阶": "Wuchiapingian",
    "印度阶": "Induan", "印度期": "Induan", "奥伦尼克阶": "Olenekian",
    "安尼阶": "Anisian", "拉丁阶": "Ladinian", "卡尼阶": "Carnian",
    "诺利阶": "Norian", "诺利期": "Norian", "瑞替阶": "Rhaetian", "雷替阶": "Rhaetian",
    "赫唐阶": "Hettangian", "辛涅缪尔阶": "Sinemurian", "普林斯巴赫阶": "Pliensbachian",
    "托尔阶": "Toarcian", "阿林阶": "Aalenian", "巴柔阶": "Bajocian",
    "巴通阶": "Bathonian", "卡洛夫阶": "Callovian", "牛津阶": "Oxfordian",
    "启莫里阶": "Kimmeridgian", "提塘阶": "Tithonian", "贝里阿斯阶": "Berriasian",
    "凡兰吟阶": "Valanginian", "欧特里夫阶": "Hauterivian", "巴列姆阶": "Barremian",
    "阿普特阶": "Aptian", "阿尔布阶": "Albian", "赛诺曼阶": "Cenomanian",
    "土仑阶": "Turonian", "科尼亚克阶": "Coniacian", "桑顿阶": "Santonian",
    "坎帕阶": "Campanian", "马斯特里赫特阶": "Maastrichtian",
    "二叠系": "Permian", "三叠系": "Triassic", "侏罗系": "Jurassic",
    "白垩系": "Cretaceous", "古近系": "Paleogene", "新近系": "Neogene",
    "第四系": "Quaternary", "寒武系": "Cambrian", "奥陶系": "Ordovician",
    "志留系": "Silurian", "泥盆系": "Devonian", "石炭系": "Carboniferous",
    "早三叠世": "Early Triassic", "中三叠世": "Middle Triassic", "晚三叠世": "Late Triassic",
    "早侏罗世": "Early Jurassic", "中侏罗世": "Middle Jurassic", "晚侏罗世": "Late Jurassic",
    "早白垩世": "Early Cretaceous", "晚白垩世": "Late Cretaceous",
}
QUAL_WORDS = re.compile(
    r"^(early|late|middle|lower|upper|mid|lower|早|中|晚|上|下|近|底部|top|base)\b[\s\-]*", re.I)

# —— 种名尾部人名(作者串)剥离 ——
# 参考库人工核验行(Carnian 蓝字)规范:鉴定只写分类名,不写命名人。
# 只删尾部作者串/年份,不动词元(cf/aff/?/sp./n. sp./Indet./词元如 deweveri)。
PARTICLES = {"de", "del", "della", "di", "du", "van", "von", "la", "le", "der", "den"}
AUTHOR_STOP = {"sp", "spp", "cf", "aff", "sensu", "group", "forma", "type", "indet",
               "ind", "gen", "ms", "et", "al", "and", "a", "b", "c", "d"}
SUR_RE = re.compile(r"^[A-ZÀ-Þ][a-zà-ÿ'’\-]{2,}$")
YEAR_RE = re.compile(r"[,\s]+\(?(1[5-9]\d{2}|20\d{2})\)?[a-z]?\.?$")


def strip_author_name(sp):
    t = sp.strip()
    # 带年份的括号作者整组先剥:"(Wang, 1990)" / "(Nakaseko & Nishimura, 1980)"
    t = re.sub(r"\s*\([A-Za-zÀ-Þ'’\-\s,&.]*,?\s*(1[5-9]|20)\d{2}[a-z]?\)\s*$", "", t).rstrip(", ")
    for _ in range(4):
        changed = False
        m = YEAR_RE.search(t)  # 尾部年份 "Nakaseko 1980" / ", 1990)"
        if m:
            t = t[:m.start()].rstrip(", ")
            changed = True
        else:
            mp = re.search(r"\(([^()]{2,60})\)$", t)  # 尾部括号作者 "(Nakaseko & Nishimura)"
            if mp and "?" not in mp.group(1):
                toks = mp.group(1).replace(",", " ").split()
                if any(SUR_RE.match(w.rstrip(".")) for w in toks) and not toks[0][:1].isdigit():
                    t = t[:mp.start()].rstrip()
                    changed = True
            else:
                toks = t.split()
                if len(toks) >= 2:
                    last = toks[-1].lstrip("(").rstrip(",.")
                    # 粒子姓氏 "di Bergonzano" 两个词一起剥
                    if len(toks) >= 3 and toks[-2].lower().rstrip(",.") in PARTICLES \
                            and SUR_RE.match(last):
                        t = " ".join(toks[:-2]).rstrip(", ")
                        changed = True
                    elif SUR_RE.match(last) and last.lower() not in AUTHOR_STOP:
                        t = " ".join(toks[:-1]).rstrip(", ")  # 保 "sp." 的句点,只去逗号
                        changed = True
        if not changed:
            break
    # 括号失衡安全网(年份剥走后残留半截括号)→ 从最后一个未闭合 "(" 截断
    if t.count("(") > t.count(")"):
        i = t.rfind("(")
        if i > 0 and t[i:i + 2] not in ("(?", "("):  # "(?" 疑问标记不削
            t = t[:i].rstrip(", ")
    return re.sub(r"\s{2,}", " ", t).strip()


def fnum(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def s(v, cap=200):
    if v is None:
        return ""
    if isinstance(v, (dict, list)):
        v = json.dumps(v, ensure_ascii=False)
    v = str(v).strip()
    if len(v) > cap:
        v = v[:cap] + "…"
    return v


def gs_of(md):
    gs = md.get("geology_summary") or {}
    if isinstance(gs, str):
        try:
            gs = json.loads(gs)
        except ValueError:
            gs = {}
    return gs if isinstance(gs, dict) else {}


def links_of(md):
    ls = md.get("geology_links") or []
    return [l for l in ls if isinstance(l, dict)] if isinstance(ls, list) else []


def join_links(ls, key, cap=200):
    vals, seen = [], set()
    for l in ls:
        v = s(l.get(key), cap=60)
        if v and v not in seen:
            seen.add(v)
            vals.append(v)
    return " | ".join(vals)[:cap]


def best_link(ls):
    return max(ls, key=lambda l: l.get("confidence", 0) or 0, default=None)


def ma_interval(md, gs, links):
    """行级 Ma 区间:(下,上),gs 优先,缺则取置信度最高的 link。"""
    mt, mb = fnum(gs.get("ma_top")), fnum(gs.get("ma_base"))
    if mt is None and mb is None:
        for l in sorted(links, key=lambda x: -(x.get("confidence") or 0)):
            mt, mb = fnum(l.get("ma_top")), fnum(l.get("ma_base"))
            if mt is not None or mb is not None:
                break
    vals = [v for v in (mt, mb) if v is not None]
    if not vals:
        return None
    lo, hi = min(vals), max(vals)
    if not (0 <= lo <= hi <= 600):
        return None
    return lo, hi


def stage_from_ma(lo, hi):
    """Ma 区间 → 最细的包含单元(阶→统→系);跨系则并名。返回 (名称, 粒度)。"""
    cands = [u for u in UNITS if u["old"] <= lo + EPS and u["young"] >= hi - EPS]
    if not cands:
        return "", ""
    best = min(cands, key=lambda u: (u["young"] - u["old"],
                                     abs((u["old"] + u["young"]) / 2 - (lo + hi) / 2),
                                     u["name"]))
    if best["young"] - best["old"] > 90:  # 只剩纪级(跨纪),并名(如"Permian-Triassic")
        crossed = sorted({p["name"] for p in UNITS
                          if p["young"] > lo - EPS and p["old"] < hi + EPS
                          and 50 < p["young"] < 400})  # 只取纪(跨度几十~上百 Ma)
        if crossed and len(crossed) <= 3:
            return "-".join(crossed), "cross_period"
        return "", ""
    return best["name"], "unit"


def stage_from_text(chrono):
    """原文时代文本 → ICS 单元名(精确名/剥修饰词/中文映射);失败 None。"""
    t = s(chrono, cap=80)
    if not t:
        return None
    tl = t.lower()
    if tl in BY_NAME:
        return BY_NAME[tl]["name"]
    zh = ZH_MAP.get(t) or ZH_MAP.get(t.strip("阶期统"))
    if zh:
        return zh

    def strip_quals(x):
        cur = x
        for _ in range(3):
            nxt = QUAL_WORDS.sub("", cur).strip(" -–—()")
            if nxt == cur:
                break
            cur = nxt
        return cur

    # 组合时代("early Paleocene-early Eocene"/"Norian-Rhaetian")→ 合并标签(参考库先例)
    parts = [p.strip() for p in re.split(r"[-–—/]", t) if p.strip()]
    if 2 <= len(parts) <= 2:
        canon = [BY_NAME[strip_quals(p).lower()]["name"]
                 for p in parts if strip_quals(p).lower() in BY_NAME]
        if len(canon) == 2 and canon[0] != canon[1]:
            return f"{canon[0]}-{canon[1]}"
    # 单元名作为子串出现("Late Cretaceous (Campanian)")→ 取最细命中
    hits = [u for u in UNITS if len(u["name"]) > 5 and u["name"].lower() in tl]
    if hits:
        best = min(hits, key=lambda u: (u["young"] - u["old"], u["name"]))
        return best["name"]
    return None


QUAL_NAME_RE = re.compile(r"^(early|middle|late|lower|upper|basal)\s+", re.I)


def qual_stage_display(chrono, unit):
    """原文时代带限定词且剥后恰为本单元 → Modified stage 保留限定词(参考库
    人工核验行惯例,如 "late Carnian");限定词只认标准词,不造区域阶名。"""
    if not unit or "-" in unit:
        return unit
    m = QUAL_NAME_RE.match(s(chrono, cap=60))
    if m and s(chrono, cap=60).lower().replace(" ", "").endswith(unit.lower().replace(" ", "")):
        return f"{m.group(1).lower()} {unit}"
    return unit


CAPS_RE = re.compile(r"^[A-Z]{3,}$")


def surname_of(author):
    """作者串 → 姓氏(参考库核验行惯例 "Carter & Orchard, 2013")。
    失败返回原串截断,不造名。处理:姓在尾("Elizabeth S. Carter1")/姓在逗号前
    ("Zhang, M.")/OCR 全大写("ELIZABETH S. CARTER1"→Carter)。"""
    a = s(author, cap=60).strip()
    if not a:
        return ""
    if "," in a:  # "Zhang, M." / "Carter, E.S."
        a = a.split(",")[0].strip()
    toks = [t for t in re.split(r"\s+", a) if t]
    if not toks:
        return ""
    if len(toks) == 1:
        cand = re.sub(r"\d+$", "", toks[0])  # OCR 脚注数字 "Carter1"
        if SUR_RE.match(cand) or CAPS_RE.match(cand.rstrip(".")):
            return cand if SUR_RE.match(cand) else cand.capitalize()
        return cand or a
    for t in reversed(toks):
        c = re.sub(r"\d+$", "", t.rstrip(".,"))
        if SUR_RE.match(c):
            return c
        if CAPS_RE.match(c):  # 全大写 OCR 姓氏 → Carter 款
            return c.capitalize()
    return a if re.search(r"[\u4e00-\u9fff]", a) else ""


def ref_str(pm):
    au = pm.get("authors") or []
    au = [s(a, cap=60) for a in au if s(a, cap=60)] if isinstance(au, list) else []
    # 元数据把多作者挤进一个串("A AND B")时拆开
    if len(au) == 1 and re.search(r"\s+(AND|and|&|ET\s+AL|et\s+al)\s+", au[0]):
        parts = [x.strip(" .") for x in re.split(r"\s+(?:AND|and|&|ET\s+AL|et\s+al)\s+", au[0])]
        parts = [x for x in parts if x]
        if 2 <= len(parts) <= 4:
            au = parts
    yr = s(pm.get("year"), cap=10) or "n.d."
    if not au:
        return f"[{s(pm.get('title'), cap=40) or '未知文献'}] {yr}"
    s1 = surname_of(au[0]) or au[0]
    if len(au) == 1:
        return f"{s1}, {yr}"
    s2 = surname_of(au[1])
    if len(au) == 2:
        return f"{s1} & {s2}, {yr}" if s2 and s2 != s1 else f"{s1}, {yr}"
    return f"{s1} et al., {yr}"


def main():
    mapping = json.loads((PREP / "mapping_final.json").read_text(encoding="utf-8"))["mapping"]
    con = sqlite3.connect(PREP / "authority_cache.db")
    lineage = {}
    for nm, res in con.execute("SELECT name, result FROM lineage"):
        try:
            lineage[nm] = json.loads(res)
        except ValueError:
            pass
    con.close()

    sheets = defaultdict(list)   # sheet 名 → 行列表
    stats = Counter()
    stage_src = Counter()

    with SRC.open(encoding="utf-8") as f:
        for line in f:
            try:
                r = json.loads(line)
            except ValueError:
                stats["parse_error"] += 1
                continue
            stats["rows_total"] += 1
            md = r.get("metadata", {}) or {}
            pm = r.get("paper_metadata") or {}
            gs = gs_of(md)
            links = links_of(md)
            bl = best_link(links)

            # —— 时代:ma 区间 → 最细 ICS 单元;否则原文时代文本 ——
            sheet, note_stage, display_stage = "", "", ""
            iv = ma_interval(md, gs, links)
            chrono = s(gs.get("chronostratigraphy"), cap=120) or join_links(links, "chronostratigraphy")
            if iv:
                sheet, gran = stage_from_ma(*iv)
                if sheet:
                    note_stage = "Modified stage由Ma区间%.0f–%.0f Ma按ICS国际年代表换算%s" % (
                        iv[0], iv[1], "" if gran == "unit" else "(区间跨阶,归入统/系)")
                    stage_src["ma"] += 1
            if not sheet:
                st = stage_from_text(chrono)
                if st:
                    sheet = st
                    display_stage = qual_stage_display(chrono, st)
                    note_stage = "Modified stage取自原文时代文本" + (
                        "(限定词保留原文)" if display_stage != st else "")
                    stage_src["chrono_text"] += 1
                else:
                    sheet = UNDATED
                    stage_src["undated"] += 1
            elif note_stage and gran != "unit":
                display_stage = sheet  # 统/系或并名,含在 note 里说明
            else:
                display_stage = sheet

            # —— 分类单元判定(权威映射,不造名) ——
            sp_raw = s(r.get("species"), cap=120)
            sp = strip_author_name(sp_raw)  # 参考库核验行格式:删尾部命名人
            genus_raw = sp_raw.split()[0] if sp_raw else ""
            mv = (mapping.get(genus_raw) or {}) if genus_raw else {}
            gverdict = mv.get("verdict")
            gaccepted = mv.get("accepted") or ""
            bm = (mapping.get(sp_raw) or {}) if sp_raw else {}  # 映射键=提取原文
            sp_verified = bm.get("verdict") == "species_verified"
            if sp_raw and sp != sp_raw:
                stats["author_stripped"] += 1
                notes_extra = f"原鉴定尾部人名已按参考库格式删除({sp_raw})"
            else:
                notes_extra = ""

            genus_col = ""
            lin = lineage.get(genus_raw) or {}
            if lin.get("lineage") not in ("radiolarian", "other"):
                lin2 = lineage.get(gaccepted) or {}
                if lin2:
                    lin = lin2
            fml = s(lin.get("fml"), cap=60) or ""
            odl = s(lin.get("odl"), cap=60) or ""
            for k, v in (("fml", fml), ("odl", odl)):
                if v.upper().startswith("NO_") and v.upper().endswith("_SPECIFIED"):
                    if k == "fml":
                        fml = ""
                    else:
                        odl = ""
            if lin:  # 有谱系记录的列缺失 → "NA"(参考库人工核验行惯例);无谱系留空
                fml = fml.upper() if fml else "NA"
                odl = odl.upper() if odl else "NA"

            if genus_raw:
                if gverdict in ("exact", "authority", "resolved_radiolarian"):
                    genus_col = s(gaccepted, cap=60) or genus_raw
                else:
                    genus_col = genus_raw  # 保留原词,备注标记判定
            notes = [f"ID:{s(r.get('paper_id'), cap=40)}"]
            if notes_extra:
                notes.append(notes_extra)
            if note_stage:
                notes.append(note_stage)
            # 属名判定标记(可审计)
            if gverdict in ("other_taxon",):
                ph = (lin.get("phylum") or lin.get("phl") or lin.get("cll") or "其他门类")
                notes.append(f"属名:谱系证实非放射虫({s(ph, cap=30)})")
            elif gverdict == "non_radiolarian_llm":
                notes.append("属名:黑名单判定非放射虫")
            elif gverdict == "kept_original":
                notes.append("属名:权威库未命中,保留原文未上传级")
            elif gverdict in ("exact", "authority", "resolved_radiolarian"):
                notes.append("属名:已解析(PBDB/GBIF)")
            # 种名
            if sp:
                if sp_verified:
                    notes.append(f"种名:已核实(三重确认),规范名 {s(bm.get('accepted'), cap=60)}")
                elif len(sp.split()) >= 2:
                    notes.append("种名:未核实,保留原文")
            else:
                notes.append("无种名(该面板未提取到鉴定文本)")
            # 坐标精度
            gsrc = s(md.get("geo_source"), cap=40)
            prec = {"paper_text": "坐标:论文原文坐标",
                    "locality_geocode": "坐标:按产地地名解析(衍生)",
                    "paper_geocode": "坐标:论文级锚点(衍生,仅到论文精度)"}.get(gsrc)
            if prec:
                notes.append(prec)
            # 质量门标记
            nr = md.get("needs_review")
            if nr is True or (isinstance(nr, (list, tuple)) and nr):
                reasons = s(md.get("review_reasons"), cap=60)
                notes.append("待复核" + (f"({reasons})" if reasons else ""))
            for flag, label in (("text_page_crop", "疑文本页误裁"), ("blank", "疑空白图")):
                if flag in s(md.get("review_reasons"), cap=120):
                    notes.append(label)

            # —— 其余列取值 ——
            txt_lon = join_links([l for l in links if s(l.get("coord_source"), cap=40)],
                                 "longitude", cap=60)
            txt_lat = join_links([l for l in links if s(l.get("coord_source"), cap=40)],
                                 "latitude", cap=60)
            lon = fnum(md.get("geo_lon"))
            lat = fnum(md.get("geo_lat"))
            loc = s(gs.get("locality"), cap=120) or s(bl.get("locality") if bl else "", cap=120)
            stitle = s(bl.get("section_title") if bl else "", cap=120)
            section = loc or ("" if stitle.startswith(("panel:", "paper")) else stitle)
            sample = join_links(links, "sample_id", cap=60) or join_links(links, "sample_code", cap=60)
            fm = s(gs.get("formation"), cap=120) or s(bl.get("formation") if bl else "", cap=120)
            grp = s(gs.get("group"), cap=60) or s(bl.get("group") if bl else "", cap=60)
            mbr = s(gs.get("member"), cap=60) or s(bl.get("member") if bl else "", cap=60)
            formation = ", ".join(x for x in (grp, fm, mbr) if x)
            lith = s(gs.get("lithology"), cap=120) or join_links(links, "lithology", cap=120)
            bioz = s(gs.get("biozone"), cap=150) or join_links(links, "biozone", cap=150)
            fid = s(r.get("figure_id"), cap=40)
            fn_md = s(md.get("figure_number"), cap=20)
            mfig = re.search(r"_p(\d+)_(\d+)$", fid)
            if re.match(r"^\d+(\.\d+)?$", fn_md):
                fig_no = fn_md
            elif mfig:
                fig_no = mfig.group(2)  # od_fig_<pid>_p003_03 → 图 3
            else:
                fig_no = re.sub(r"^od_fig_[0-9a-f]+_", "", fid) or fid
            panel = s(r.get("panel_id"), cap=20) or s(md.get("printed_panel_id"), cap=20)
            figure = f"fig. {fig_no}" + (f", panel {panel}" if panel else "")

            row = [
                display_stage,  # Modified stage( Undated 行留空)
                chrono,
                bioz,
                ref_str(pm),
                s(gs.get("country"), cap=80) or join_links(links, "country", cap=80),
                "",  # State 管线未单独提取,不造
                section,
                sample,
                txt_lon,
                txt_lat,
                lon if lon is not None else "",
                lat if lat is not None else "",
                lith,
                formation,
                "",  # Tectonic belt 管线未提取,不造
                sp,
                strip_author_name(s(bm.get("accepted"), cap=120)) if sp_verified else "",
                genus_col,
                fml,
                odl,
                figure,
                "; ".join(n for n in notes if n),
            ]
            sheets[sheet].append(row)
            if sp:
                stats["species_filled"] += 1

    # —— sheet 排序:老→新,未定时代,说明 ——
    def order_key(name):
        u = BY_NAME.get(name.lower())
        if u:
            return (0, -u["old"], name)
        if name == UNDATED:
            return (2, 0, name)
        m = re.match(r"^([A-Za-z ]+)-([A-Za-z ]+)$", name)
        if m and m.group(1).lower() in BY_NAME:
            return (0, -BY_NAME[m.group(1).lower()]["old"], name)
        return (1, 0, name)

    ordered = sorted(sheets.keys(), key=order_key)

    # —— 写 xlsx:标准模式(兼容老版 Excel/WPS),显式类型,零公式 ——
    wb = xlsxwriter.Workbook(OUT, {"constant_memory": False, "strings_to_formulas": False,
                                   "strings_to_urls": False})
    try:
        wb.set_doc_properties({"custom": [("数据源", SRC.name)]})
    except Exception:
        pass
    hdr = wb.add_format({"bold": True, "bg_color": "#D9E2F3", "border": 1,
                         "text_wrap": True, "valign": "vcenter"})
    num = wb.add_format({"num_format": "0.000000"})

    for name in ordered:
        rows = sheets[name]
        ws = wb.add_worksheet(name[:31])
        ws.freeze_panes(1, 4)
        ws.autofilter(0, 0, len(rows), len(HEADERS) - 1)
        ws.set_row(0, 34)
        ws.set_landscape()
        ws.fit_to_pages(1, 0)   # 打印/导 PDF 时横向一页宽,纵向自动分页
        ws.repeat_rows(0)       # 分页续页重复表头
        for ci, h in enumerate(HEADERS):
            ws.write_string(0, ci, h, hdr)
            ws.set_column(ci, ci, WIDTHS[ci])
        for ri, row in enumerate(rows, start=1):
            for ci, v in enumerate(row):
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    ws.write_number(ri, ci, v, num)
                elif v == "":
                    ws.write_blank(ri, ci, None)
                else:
                    ws.write_string(ri, ci, v)

    # —— 说明 sheet ——
    ws = wb.add_worksheet("说明")
    ws.set_column(0, 0, 64)
    ws.set_column(1, 1, 110)
    wrapf = wb.add_format({"text_wrap": True, "valign": "top"})
    notes_rows = [
        ("数据来源", f"{SRC.name}(管线下游终版门控数据;生成时生产仍在长尾段,{stats['rows_total']} 行)"),
        ("参考格式", "《二三叠放射虫数据库.xlsx》,以其 Carnian 表人工核验行(蓝字)的格式为准:"
                   "鉴定只写分类名不写命名人;Family/Order 大写,核实无谱系的写 NA;"
                   "Ref 用 \"姓氏, 年份/姓氏 & 姓氏, 年份/姓氏 et al., 年份\""),
        ("行守恒", f"源数据 {stats['rows_total']} 行全部入表(含无种名/非放射虫属行),"
                  f"其中有种名 {stats.get('species_filled', 0)} 行;排除与否只看备注列,不丢行"),
        ("Modified stage 规则", "ma_top/ma_base 区间 → ICS 国际年代表最细包含单元(阶→统→系),"
                               "换算依据逐行写入备注;无 Ma 值时若原文时代恰为 ICS 阶名则采用"
                               "(early/late 等限定词照原文保留,如 \"late Carnian\";区域阶名如 "
                               "Julian 不擅自换算);均无 → 「未定时代」sheet"),
        ("时代换算表", "PBDB scale=1(ICS 官方边界,ics_timescale.json),容差 ±0.5 Ma"),
        ("文中鉴定", "提取原文的分类名,尾部命名人/年份已按参考库核验行格式删除"
                  f"(本版共删 {stats.get('author_stripped', 0)} 行,删除动作逐行记入备注;"
                  "原文完整保留在 matches_v1_final_gated.jsonl);词元 cf./aff./?/sp./n. sp./Indet. 与"
                  "物种词元(如 deweveri/blomei 这类源于人名的拉丁词)一律不动"),
        ("修改鉴定", "仅当种名经 PBDB+GBIF 三重确认(mapping_final.json species_verified)才写规范双名,否则留空"),
        ("Genus", "属名:resolved_radiolarian 写权威规范拼写;其余保留原词,备注注明判定"),
        ("Family/Order", "PBDB 分类树谱系,大写;有谱系记录但该级缺失写 NA(参考库惯例),"
                        "谱系查不到留空,不猜"),
        ("经度/纬度(原文)", "geology_links 中带 coord_source 的坐标,LLM 自正文提取的论文所述坐标"),
        ("lng/lat", "管线三级 geocode 结果;备注列注明精度:论文原文坐标/按产地地名解析(衍生)/论文级锚点(衍生);"
                    "衍生坐标不冒充论文报告坐标"),
        ("State / Tectonic belt", "本管线未单独提取,一律留空,不造"),
        ("Ref", "第一作者姓氏 (et al./&), 年份,与参考库核验行同款式;OCR 作者元数据可能有噪声,"
                "完整溯源 ID 在备注列(paper_id 可回溯到 PDF 与图版)"),
        ("分类归一全表", "见同目录 GBDB_上传包/种名归一映射.csv(32,486 条判定,可审计)"),
    ]
    ws.write_string(0, 0, "字段", hdr)
    ws.write_string(0, 1, "取值与规则", hdr)
    for ri, (a, b) in enumerate(notes_rows, start=1):
        ws.write_string(ri, 0, a)
        ws.write_string(ri, 1, b)
    ri = len(notes_rows) + 1
    ws.write_string(ri, 0, "sheet 时代来源统计")
    ws.write_string(ri, 1, f"Ma换算 {stage_src['ma']} 行 / 原文时代文本 {stage_src['chrono_text']} 行 / 未定时代 {stage_src['undated']} 行")
    ri += 1
    ws.write_string(ri, 0, "各 sheet 行数")
    pairs = [f"{n}: {len(sheets[n])}" for n in ordered]
    lines = ["; ".join(pairs[i:i + 6]) for i in range(0, len(pairs), 6)]
    ws.write_string(ri, 1, "\n".join(lines), wrapf)
    ws.set_row(ri, 15 * len(lines))
    ws.set_landscape()
    ws.fit_to_pages(1, 0)
    ws.repeat_rows(0)

    wb.close()

    total = sum(len(v) for v in sheets.values())
    print(f"sheet 数 {len(ordered)} | 数据行守恒 {total} / 源 {stats['rows_total']}"
          f" | 有种名 {stats.get('species_filled', 0)}")
    print("时代来源:", dict(stage_src))
    print("各 sheet:", {n: len(sheets[n]) for n in ordered})
    print(f"输出: {OUT}")
    if total != stats["rows_total"]:
        print("!! 行数不守恒", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
