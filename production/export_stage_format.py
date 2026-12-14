#!/usr/bin/env python3
"""按《二三叠放射虫数据库.xlsx》格式整理已提取数据 → 单个 xlsx(三色核查版)。

参考库结构:每张 sheet = 一个地质时代(阶),每行 = 一条鉴定(occurrence),22 规范列。
格式对齐其 Carnian 表人工核验行(蓝字):鉴定只写分类名不写命名人;Family/Order
大写、核实无谱系写 NA;Ref 用 "姓氏, 年份" 款式。

三色核查(用户 2026-11-16 指定;2026-11-24 证据分层,引擎见 verify_stage_format.py):
  绿色字体   = 本图板自己的文本(图注全文 / 图板 OCR / 标签区 OCR)里有这个取值;
  浅绿底     = 只在该论文的其他位置找到(页面上下文 / 其他行文本 / PDF 全文);
  红色字体   = 原格有误或空缺,已修改/补上(新值取自论文文本池/结构化字段,记备注);
  黑字+红底 = 有误但无法修正(阳性错误信号),内容保持原样;
  不染色     = 无法核验,或源文献本身无此信息(空缺不动)。
验证标准 = 与论文原文一致(用户指定:不拿权威分类库当标准)。

时代四层取值:ma区间→ICS最细包含单元 → chronostratigraphy 原文 → geology age
字段 → 本行文本时代词检测;全部依据写入备注。

2026-11-24 改动:
  * 证据分层:links 的字段值不再进入文本池(原先被核查的值自己给自己作证),
    绿色只给"本图板自己的文本",论文其他位置一律浅绿底。
  * 门控:每行备注写明 emit_band;``--band auto_accept`` 只出自动放行的行,
    默认 ``all`` 保留全部行(行守恒)。
  * 稳定键:备注里写 ``KEY:<paper_id>|<figure_id>|<panel_id>``,判定台账按它定位。
  * 论文级继承只用于单剖面论文;扫描件须至少 2 行的本图板文本各自出现该值。
  * 上下界缺一的 Ma 不定阶;文本池截断如实报告;坐标检出复用 rlpe.geo_coords。
  * 另出 ``<OUT>.marks.jsonl``(逐格标记,机器可读)。

用法: python export_stage_format.py [SRC.jsonl] [OUT.xlsx] [--band all|auto_accept]
"""

import argparse
import json
import os
import re
import sqlite3
import sys
from collections import Counter, OrderedDict, defaultdict
from pathlib import Path

import xlsxwriter

PROD = Path(__file__).resolve().parent
sys.path.insert(0, str(PROD))
import verify_stage_format as VF  # noqa: E402

# 机器相关的根路径只在这里出现;环境变量可覆盖,命令行参数优先。
_PROD_ROOT = Path(os.environ.get("RLPE_PROD_ROOT", "/home/user/shenyaxuan/Radiolaria_Production"))
_EXPORT_ROOT = Path(
    os.environ.get("RLPE_EXPORT_ROOT", "/home/user/shenyaxuan/Radiolaria_Export_20260928")
)
SRC = _PROD_ROOT / "work" / "manifests" / "matches_v1_final_gated.jsonl"
OUT = _EXPORT_ROOT / "放射虫提取数据库.xlsx"
PREP = _PROD_ROOT / "work" / "gbdb_prep"
PDF_MAP = _PROD_ROOT / "work" / "paper_pdf_map.json"
PDF_DIR = _PROD_ROOT / "pdfs"
PDF_CACHE = _PROD_ROOT / "work" / "pdf_text_cache"
BAND = "all"
AUTO_ACCEPT = "auto_accept"

# 行的种名若本就出自正则图注解析器(混合填充),该解析器的"同意"是同一方法自证
_SAME_METHOD_RE = re.compile(r"regex|caption[_-]?pars|parser", re.I)

# 表头 = 《二三叠放射虫数据库.xlsx》Carnian 表原文(多数 sheet 变体)
HEADERS = [
    "Modified stage",
    "Original stage",
    "Biozone",
    "Ref",
    "Country（国家）",
    "State（省）",
    "Section（剖面名）",
    "样品号/层位",
    "经度",
    "纬度",
    "lng",
    "lat",
    "Lithology",
    "Formation",
    "Tectonic belt（如果不是连续地层，而是构造带的话，填入构造带名称）",
    "文中鉴定",
    "修改鉴定",
    "Genus",
    "Family",
    "Order",
    "Figure",
    "备注",
]
# 列宽仿模板
WIDTHS = [
    14.5,
    15.4,
    17.9,
    20.6,
    9.0,
    9.0,
    15.5,
    10.4,
    9.0,
    9.0,
    9.0,
    9.0,
    12.0,
    15.0,
    20.0,
    20.0,
    20.0,
    14.0,
    14.0,
    12.0,
    12.0,
    30.0,
]
COL_SPECIES = 15  # 文中鉴定
COL_NOTE = 21  # 备注

UNDATED = "未定时代"

# —— ICS 年代表(PBDB scale=1 官方边界,ics_timescale.json)——
UNITS = json.loads((PROD / "ics_timescale.json").read_text(encoding="utf-8"))
BY_NAME = {u["name"].lower(): u for u in UNITS}
EPS = 0.5  # 文献 Ma 多为整数,容许 ±0.5 Ma 边界噪声

# 中文阶名/统名 → ICS 英文名(确定性映射,不做任何推断)
ZH_MAP = {
    "长兴阶": "Changhsingian",
    "长兴期": "Changhsingian",
    "吴家坪阶": "Wuchiapingian",
    "印度阶": "Induan",
    "印度期": "Induan",
    "奥伦尼克阶": "Olenekian",
    "安尼阶": "Anisian",
    "拉丁阶": "Ladinian",
    "卡尼阶": "Carnian",
    "诺利阶": "Norian",
    "诺利期": "Norian",
    "瑞替阶": "Rhaetian",
    "雷替阶": "Rhaetian",
    "赫唐阶": "Hettangian",
    "辛涅缪尔阶": "Sinemurian",
    "普林斯巴赫阶": "Pliensbachian",
    "托尔阶": "Toarcian",
    "阿林阶": "Aalenian",
    "巴柔阶": "Bajocian",
    "巴通阶": "Bathonian",
    "卡洛夫阶": "Callovian",
    "牛津阶": "Oxfordian",
    "启莫里阶": "Kimmeridgian",
    "提塘阶": "Tithonian",
    "贝里阿斯阶": "Berriasian",
    "凡兰吟阶": "Valanginian",
    "欧特里夫阶": "Hauterivian",
    "巴列姆阶": "Barremian",
    "阿普特阶": "Aptian",
    "阿尔布阶": "Albian",
    "赛诺曼阶": "Cenomanian",
    "土仑阶": "Turonian",
    "科尼亚克阶": "Coniacian",
    "桑顿阶": "Santonian",
    "坎帕阶": "Campanian",
    "马斯特里赫特阶": "Maastrichtian",
    "二叠系": "Permian",
    "三叠系": "Triassic",
    "侏罗系": "Jurassic",
    "白垩系": "Cretaceous",
    "古近系": "Paleogene",
    "新近系": "Neogene",
    "第四系": "Quaternary",
    "寒武系": "Cambrian",
    "奥陶系": "Ordovician",
    "志留系": "Silurian",
    "泥盆系": "Devonian",
    "石炭系": "Carboniferous",
    "早三叠世": "Early Triassic",
    "中三叠世": "Middle Triassic",
    "晚三叠世": "Late Triassic",
    "早侏罗世": "Early Jurassic",
    "中侏罗世": "Middle Jurassic",
    "晚侏罗世": "Late Jurassic",
    "早白垩世": "Early Cretaceous",
    "晚白垩世": "Late Cretaceous",
}
AGE_RE = VF.build_age_regex(UNITS, ZH_MAP)

QUAL_WORDS = re.compile(
    r"^(early|late|middle|lower|upper|mid|lower|早|中|晚|上|下|近|底部|top|base)\b[\s\-]*", re.I
)

# —— 种名尾部人名(作者串)剥离 ——
# 从尾部逐个词判断:年份、"et al."、作者之间的连接词(& / and / 逗号 / ex / in)、
# 大写开头的姓氏可以剥;小写词(种加词)和开放命名词(sp. / cf. / nov. 等)即停。
#
# 2026-11-24:旧实现遇到 "&" 就停,双作者不带括号的引文留下残串
# ("Canoptum poissoni Nakaseko &");"al" 又在保护名单里,"Kuwahara et al."
# 整串保留。另加一条保护:字符串里没有作者串证据(年份 / & / et al.)时,属名
# 后那个大写词可能是 OCR 首字母大写的种加词("Canoptum Poissoni"),不得剥到
# 只剩属名。
PARTICLES = {"de", "del", "della", "di", "du", "van", "von", "la", "le", "der", "den"}
AUTHOR_STOP = {
    "sp",
    "spp",
    "cf",
    "aff",
    "sensu",
    "group",
    "forma",
    "type",
    "indet",
    "ind",
    "gen",
    "ms",
    "nov",
    "non",
    "emend",
    "var",
    "subsp",
    "n",
}
SUR_RE = re.compile(r"^[A-ZÀ-Þ][a-zà-ÿ'’\-]+$")
YEAR_RE = re.compile(r"^(?:1[6-9]\d{2}|20\d{2})[a-z]?$")
_AUTHOR_EVIDENCE_RE = re.compile(
    r"\b(?:1[6-9]\d{2}|20\d{2})[a-z]?\b|\bet\s+al\b|&|\band\b|\bex\b|\bin\b"
    r"|\bsensu\b|\bemend\b|\bnov\b",
    re.I,
)
_CONNECTORS = {"&", "and", ",", "ex", "in"}
_PAREN_YEAR_RE = re.compile(r"\s*\([^()]*\b(?:1[6-9]\d{2}|20\d{2})[a-z]?\s*\)\s*$")


def strip_author_name(sp):
    """'Canoptum poissoni Nakaseko & Nishimura, 1980' → 'Canoptum poissoni'
    'Albaillella yamakitai Kuwahara et al.'     → 'Albaillella yamakitai'
    'Entactinia sp.' / 'Albaillella sp. A'      → 原样
    """
    t = " ".join(str(sp or "").split())
    if not t:
        return t
    # 带年份的括号作者整组先剥:"(Wang, 1990)" / "(Nakaseko & Nishimura, 1980)"
    t = _PAREN_YEAR_RE.sub("", t).rstrip(", ")
    toks = t.split()
    if len(toks) < 2:
        return t
    has_author_evidence = bool(_AUTHOR_EVIDENCE_RE.search(t))
    # 不带年份的尾部括号作者 "(Nakaseko & Nishimura)":须像人名,且不是 "(?)"
    if toks[-1].endswith(")") and len(toks) >= 2:
        inner = toks[-1][:-1].lstrip("(")
        parts = inner.replace(",", " ").replace("&", " ").split()
        if (
            inner
            and "?" not in inner
            and parts
            and not parts[0][:1].isdigit()
            and any(SUR_RE.match(p.rstrip(".")) for p in parts)
        ):
            toks.pop()
    stripped = False
    while len(toks) > 1:
        last = toks[-1]
        core = last.rstrip(".,;()")
        low = core.lower()
        if YEAR_RE.match(core):
            toks.pop()
            stripped = True
            continue
        if low in ("et", "al"):
            toks.pop()
            stripped = True
            continue
        if core in _CONNECTORS:
            if stripped:
                toks.pop()
                continue
            break
        if low in AUTHOR_STOP:
            break
        if core.isupper() and len(core) >= 3:
            # OCR 全大写("CANOPTUM POISSONI NAKASEKO 1965"):只剥到双名为止
            if len(toks) > 2:
                toks.pop()
                stripped = True
                continue
            break
        if SUR_RE.match(core) and not re.search(r"\d", core):
            if len(toks) <= 2 and not has_author_evidence:
                break  # "Canoptum Poissoni":首字母大写的种加词,不是命名人
            toks.pop()
            stripped = True
            if toks and toks[-1].lower().rstrip(",.") in PARTICLES:
                toks.pop()
            continue
        break
    out = " ".join(toks).rstrip(", ")
    # 括号失衡安全网:剥走括号里的作者后残留的半截括号
    while out.count(")") > out.count("(") and out.endswith(")"):
        out = out[:-1].rstrip(", ")
    if out.count("(") > out.count(")"):
        i = out.rfind("(")
        if i > 0 and out[i : i + 2] != "(?":  # "(?" 疑问标记不削
            out = out[:i].rstrip(", ")
    return re.sub(r"\s{2,}", " ", out).strip()


def fnum(v):
    if isinstance(v, bool):
        return None  # bool 是 int 的子类:True 会被当成 1.0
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
    """行级 Ma 区间:(下,上),gs 优先,缺则取置信度最高的 link。上下界须同时存在。

    2026-11-24:只有一界时区间的含义是"不晚于 / 不早于某个值"。旧实现把它当成
    一个点去定阶 —— 只有 ma_top=250 就给出 Olenekian,备注还写着"250–250 Ma"。
    """
    mt, mb = fnum(gs.get("ma_top")), fnum(gs.get("ma_base"))
    if mt is None or mb is None:
        for l in sorted(links, key=lambda x: -(x.get("confidence") or 0)):
            lt, lb = fnum(l.get("ma_top")), fnum(l.get("ma_base"))
            if lt is not None and lb is not None:
                mt, mb = lt, lb
                break
    if mt is None or mb is None:
        return None
    lo, hi = min(mt, mb), max(mt, mb)
    if not (0 <= lo <= hi <= 600):
        return None
    return lo, hi


def stage_from_ma(lo, hi):
    """Ma 区间 → 最细的包含单元(阶→统→系);跨纪则并名。返回 (名称, 粒度)。"""
    cands = [u for u in UNITS if u["old"] <= lo + EPS and u["young"] >= hi - EPS]
    if not cands:
        return "", ""
    best = min(
        cands,
        key=lambda u: (
            u["young"] - u["old"],
            abs((u["old"] + u["young"]) / 2 - (lo + hi) / 2),
            u["name"],
        ),
    )
    if best["young"] - best["old"] > 90:  # 只剩纪级(跨纪),并名(如"Permian-Triassic")
        crossed = sorted(
            {
                p["name"]
                for p in UNITS
                if p["young"] > lo - EPS and p["old"] < hi + EPS and 50 < p["young"] < 400
            }
        )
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
    if len(parts) == 2:
        canon = [
            BY_NAME[strip_quals(p).lower()]["name"]
            for p in parts
            if strip_quals(p).lower() in BY_NAME
        ]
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
    处理:姓在尾("Elizabeth S. Carter1")/姓在逗号前("Zhang, M.")/
    OCR 全大写("ELIZABETH S. CARTER1"→Carter)。"""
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


# ============================================================
# Pass A:逐行取值 + 时代四层判定 + 文本池收集
# ============================================================


def gate_note(md):
    """验证闸门在备注里的落点:不看 JSON 的人也知道这一行有没有被独立验证放行。"""
    band = str(md.get("emit_band") or "")
    if band == AUTO_ACCEPT:
        return "门控:自动放行"
    if band == "quarantine":
        reasons = (md.get("verification") or {}).get("reasons") or []
        why = "; ".join(str(x) for x in reasons)[:80]
        if why:
            return f"门控:隔离({why})"
        return "门控:隔离"
    if band == "annotate_only":
        return "门控:仅注解(闸门未启用)"
    return "门控:未验证"


def species_from_same_method(md):
    """该行的种名是否出自正则图注解析器(混合填充)。"""
    for key in (
        "matcher_type",
        "extraction_method",
        "species_source",
        "extraction_source",
        "caption_source",
    ):
        if _SAME_METHOD_RE.search(str(md.get(key) or "")):
            return True
    return False


def collect_rows(mapping, lineage, papers, stats, stage_src):
    rows = []
    with SRC.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            stats["rows_total"] += 1
            try:
                r = json.loads(line)
            except ValueError:
                stats["parse_error"] += 1
                continue
            md = r.get("metadata", {}) or {}
            pm = r.get("paper_metadata", {}) or {}
            gs = gs_of(md)
            links = links_of(md)
            bl = best_link(links)
            review_reasons = s(md.get("review_reasons"), cap=120)

            # —— 闸门:--band auto_accept 时只出被独立验证放行的行 ——
            # 没有戳记的行不是 auto_accept(fail-closed)。
            if BAND == AUTO_ACCEPT and str(md.get("emit_band") or "") != AUTO_ACCEPT:
                stats["rows_dropped_not_auto_accept"] += 1
                continue

            # —— 证据池(核查引擎用)。只装 PDF 来源的文字;links 的字段值
            # 是被核查的对象,不进池(verify_stage_format.build_row_text)。——
            row_text = VF.build_row_text(r, md, links, tier="page")
            own_text = VF.build_row_text(r, md, links, tier="own")
            pid = s(r.get("paper_id"), cap=40)
            pidx = papers.setdefault(pid, VF.PaperIndex(pid))
            pidx.add(row_text)

            # —— 时代四层:ma → chrono 文本 → age 字段 → 本行文本时代词 ——
            sheet, note_stage, display_stage = "", "", ""
            stage_from, ma_iv = None, None
            fixes_pre, age_notes = {}, []
            chrono = s(gs.get("chronostratigraphy"), cap=120) or join_links(
                links, "chronostratigraphy"
            )
            age = s(gs.get("age"), cap=120) or join_links(links, "age", cap=120)[:120]
            iv = ma_interval(md, gs, links)
            if iv:
                ma_iv = iv
                sh, gran = stage_from_ma(*iv)
                if sh:
                    sheet, stage_from = sh, "ma"
                    display_stage = sh
                    note_stage = (
                        f"Modified stage由Ma区间{iv[0]:.0f}–{iv[1]:.0f} Ma"
                        "按ICS国际年代表换算" + ("" if gran == "unit" else "(区间跨阶,归入统/系)")
                    )
                    stage_src["ma"] += 1
            if not sheet and chrono:
                st = stage_from_text(chrono)
                if st:
                    sheet, stage_from = st, "chrono"
                    display_stage = qual_stage_display(chrono, st)
                    note_stage = "Modified stage取自原文时代文本" + (
                        "(限定词保留原文)" if display_stage != st else ""
                    )
                    stage_src["chrono_text"] += 1
            if not sheet and age:
                st = stage_from_text(age)
                if st:
                    sheet, stage_from = st, "age"
                    display_stage = qual_stage_display(age, st)
                    fixes_pre[0] = display_stage
                    note_stage = f"补:Modified stage'{display_stage}'(据论文age字段换算)"
                    stage_src["age_rescue"] += 1
                    if not chrono:
                        fixes_pre[1] = age[:80]
                        age_notes.append(f"补:原文时代'{age[:60]}'(据论文age字段)")
            if not sheet and own_text and "text_page_crop" not in review_reasons:
                # 本行文本时代词检测(仅限本图板自己的文本,不用页面级上下文)
                m = AGE_RE.search(own_text)
                if m:
                    ph = m.group(1).strip()
                    st = stage_from_text(ph)
                    if st:
                        sheet, stage_from = st, "age"
                        display_stage = qual_stage_display(ph, st)
                        fixes_pre[0] = display_stage
                        stage_src["text_search"] += 1
                        age_notes.append(
                            f"补:Modified stage'{display_stage}'(据本行文本时代词'{ph[:40]}')"
                        )
                        if not chrono:
                            fixes_pre[1] = ph[:80]
                            age_notes.append(f"补:原文时代'{ph[:60]}'(据本行文本)")
            if not sheet:
                sheet = UNDATED
                stage_src["undated"] += 1
                if not chrono and age and "text_page_crop" not in review_reasons:
                    # 时代词有但映射不到 ICS(如区域阶)→ Original 照抄论文措辞
                    fixes_pre[1] = age[:80]
                    age_notes.append(f"补:原文时代'{age[:60]}'(论文措辞,未换算ICS)")

            # —— 分类单元判定(权威映射仅作标注;核查标准=论文原文) ——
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
            if lin:  # 有谱系记录的列缺失 → "NA"(参考库惯例);无谱系留空
                fml = fml.upper() if fml else "NA"
                odl = odl.upper() if odl else "NA"

            genus_col = ""
            if genus_raw:
                if gverdict in ("exact", "authority", "resolved_radiolarian"):
                    genus_col = s(gaccepted, cap=60) or genus_raw
                else:
                    genus_col = genus_raw  # 保留原词,备注标记判定

            # —— 图号 / 图板标签(判定台账按 KEY 定位,须在备注之前算出)——
            fid = s(r.get("figure_id"), cap=40)
            panel = s(r.get("panel_id"), cap=20) or s(md.get("printed_panel_id"), cap=20)

            notes = [f"ID:{pid}", f"KEY:{pid}|{fid}|{panel}", gate_note(md)]
            if notes_extra:
                notes.append(notes_extra)
            if note_stage:
                notes.append(note_stage)
            notes.extend(age_notes)
            if gverdict == "other_taxon":
                ph = lin.get("phylum") or lin.get("phl") or lin.get("cll") or "其他门类"
                notes.append(f"属名:谱系证实非放射虫({s(ph, cap=30)})")
            elif gverdict == "non_radiolarian_llm":
                notes.append("属名:黑名单判定非放射虫")
            elif gverdict == "kept_original":
                notes.append("属名:权威库未命中,保留原文未上传级")
            elif gverdict in ("exact", "authority", "resolved_radiolarian"):
                notes.append("属名:已解析(PBDB/GBIF)")
            if sp:
                if sp_verified:
                    notes.append(f"种名:已核实(三重确认),规范名 {s(bm.get('accepted'), cap=60)}")
                elif len(sp.split()) >= 2:
                    notes.append("种名:未核实,保留原文")
            else:
                notes.append("无种名(该面板未提取到鉴定文本)")
            gsrc = s(md.get("geo_source"), cap=40)
            prec = {
                "paper_text": "坐标:论文原文坐标",
                "locality_geocode": "坐标:按产地地名解析(衍生)",
                "paper_geocode": "坐标:论文级锚点(衍生,仅到论文精度)",
            }.get(gsrc)
            if prec:
                notes.append(prec)
            nr = md.get("needs_review")
            if nr is True or (isinstance(nr, (list, tuple)) and nr):
                reasons = s(md.get("review_reasons"), cap=60)
                notes.append("待复核" + (f"({reasons})" if reasons else ""))
            for flag, label in (("text_page_crop", "疑文本页误裁"), ("blank", "疑空白图")):
                if flag in review_reasons:
                    notes.append(label)

            # —— 其余列取值 ——
            # 经度/纬度(原文):论文文本提取的坐标(修复此前 coord_source 过滤漏取)
            coord_links = []
            for l in links:
                la, lo_ = fnum(l.get("latitude")), fnum(l.get("longitude"))
                if la is None and lo_ is None:
                    continue
                la = 999.0 if la is None else la
                lo_ = 999.0 if lo_ is None else lo_
                if not (-90 <= la <= 90 and -180 <= lo_ <= 180):
                    continue
                if la == 0 and lo_ == 0:
                    continue  # (0,0) 几乎必为解析噪声
                coord_links.append(l)
            txt_lon = join_links(coord_links, "longitude", cap=60)
            txt_lat = join_links(coord_links, "latitude", cap=60)
            if txt_lon:
                fixes_pre[8] = txt_lon
            if txt_lat:
                fixes_pre[9] = txt_lat
            if txt_lon or txt_lat:
                stats["paper_coord_rows"] += 1

            lon = fnum(md.get("geo_lon"))
            lat = fnum(md.get("geo_lat"))
            loc = s(gs.get("locality"), cap=120) or s(bl.get("locality") if bl else "", cap=120)
            stitle = s(bl.get("section_title") if bl else "", cap=120)
            section = loc or ("" if stitle.startswith(("panel:", "paper")) else stitle)
            sample = join_links(links, "sample_id", cap=60) or join_links(
                links, "sample_code", cap=60
            )
            fm = s(gs.get("formation"), cap=120) or s(bl.get("formation") if bl else "", cap=120)
            grp = s(gs.get("group"), cap=60) or s(bl.get("group") if bl else "", cap=60)
            mbr = s(gs.get("member"), cap=60) or s(bl.get("member") if bl else "", cap=60)
            formation = ", ".join(x for x in (grp, fm, mbr) if x)
            lith = s(gs.get("lithology"), cap=120) or join_links(links, "lithology", cap=120)
            bioz = s(gs.get("biozone"), cap=150) or join_links(links, "biozone", cap=150)
            fn_md = s(md.get("figure_number"), cap=20)
            mfig = re.search(r"_p(\d+)_(\d+)$", fid)
            if re.match(r"^\d+(\.\d+)?$", fn_md):
                fig_no = fn_md
            elif mfig:
                fig_no = mfig.group(2)  # od_fig_<pid>_p003_03 → 图 3
            else:
                fig_no = re.sub(r"^od_fig_[0-9a-f]+_", "", fid) or fid
            figure = f"fig. {fig_no}" + (f", panel {panel}" if panel else "")

            row = [
                display_stage,
                chrono,
                bioz,
                ref_str(pm),
                s(gs.get("country"), cap=80) or join_links(links, "country", cap=80),
                "",  # State 管线未单独提取,不造
                section,
                sample,
                "",  # 8 经度(原文) 由 fixes_pre 写入
                "",  # 9 纬度(原文)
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
            rows.append(
                {
                    "sheet": sheet,
                    "row": row,
                    "pid": pid,
                    "key": f"KEY:{pid}|{fid}|{panel}",
                    "sp": sp,
                    "genus_raw": genus_raw,
                    "title_full": s(pm.get("title"), cap=200),
                    "year": s(pm.get("year"), cap=10),
                    "chrono": chrono,
                    "stage_from": stage_from,
                    "ma_iv": ma_iv,
                    "bioz": bioz,
                    "country": row[4],
                    "section": section,
                    "sample": sample,
                    "lith": lith,
                    "formation": formation,
                    "fml": fml,
                    "odl": odl,
                    "ref": row[3],
                    "text_page_crop": "text_page_crop" in review_reasons,
                    "row_text": row_text,
                    "own_text": own_text,
                    "fixes_pre": fixes_pre,
                    "caption": str(r.get("caption_text") or r.get("caption_snippet") or "")[:8000],
                    "panel_label": panel,
                    "species_same_method": species_from_same_method(md),
                }
            )
            if sp:
                stats["species_filled"] += 1
    return rows


# ============================================================
# Pass B:核查 + 写 xlsx
# ============================================================


def write_workbook(rows, papers, stats, stage_src, mapping):
    if stats.get("parse_error"):
        print(
            f"!! 源 JSONL 含 {stats['parse_error']} 条坏行，拒绝生成工作簿",
            file=sys.stderr,
        )
        return False
    vstats = Counter()  # (col, kind) 计数
    filled = Counter()

    # ---- sweep 1:本图板文本(绿)/ 论文范围(浅绿底)核查 ----
    for rv in rows:
        pidx = papers.get(rv["pid"]) or VF.PaperIndex(rv["pid"])
        row_text = rv["row_text"]
        rv["own_toks"] = VF.tokens_of(rv["own_text"])
        rv["page_toks"] = VF.tokens_of(row_text)
        rv["row_text"] = row_text  # verify_row 的文本池挖掘要用
        try:
            marks, fixes, note_adds = VF.verify_row(rv, pidx)
        except Exception as e:
            stats.setdefault("verify_errors", Counter())[type(e).__name__] += 1
            marks, fixes, note_adds = {}, {}, []
        rv["row_text"] = ""  # 核查完释放内存(own_toks 留给 sweep 3 的扫描件佐证)
        rv["own_text"] = ""
        rv["caption"] = ""
        row = rv["row"]
        for col, val in fixes.items():
            if val:
                row[col] = val
                filled[col] += 1
        if note_adds:
            row[COL_NOTE] = row[COL_NOTE] + "; " + "; ".join(note_adds)
        rv["marks"] = marks

    # ---- sweep 2:未核验的格 → 直接读论文 PDF 全文补核(命中为浅绿底) ----
    reverse = {}
    if Path(PDF_MAP).exists():
        for fn, pid2 in json.loads(Path(PDF_MAP).read_text(encoding="utf-8")).items():
            reverse.setdefault(pid2, []).append(str(Path(PDF_DIR) / fn))
    cache_dir = Path(PDF_CACHE)
    pend = defaultdict(list)
    for rv in rows:
        # CI 教训(2026-11-24):没有映射到 PDF 的论文跳过 —— load_pdf_text
        # 对它们只能返回空串,而它写缓存时会创建默认缓存目录,在别的机器上
        # 那个路径可能不可写。
        if rv["pid"] not in reverse:
            continue
        need = [
            c
            for c in VF.PDF_COLS
            if c not in rv["marks"]
            and str(rv["row"][c] or "").strip()
            and not (c == COL_SPECIES and VF.species_is_garbage(rv["sp"]))
        ]
        if need:
            pend[rv["pid"]].append(rv)
    stats["pdf_papers"] = len(pend)
    print(f"PDF 直读核查:{len(pend)} 篇论文待核(有文本层的核查,扫描件如实报告)", flush=True)
    pdf_ok = pdf_empty = 0
    for i, (pid2, rvs) in enumerate(sorted(pend.items()), start=1):
        if i % 200 == 0:
            print(f"  pdf {i}/{len(pend)}", flush=True)
        txt = VF.load_pdf_text(pid2, reverse, cache_dir)
        if not txt.strip():
            pdf_empty += 1
            continue
        pdf_ok += 1
        pidx = VF.PaperIndex(pid2)
        pidx.add(txt)
        if pidx.truncated:
            stats["pdf_text_truncated"] += 1
        pidx.token_set()  # 预热
        for rv in rvs:
            try:
                VF.verify_row_pdf(rv, pidx, rv["marks"])
            except Exception as e:
                stats.setdefault("pdf_errors", Counter())[type(e).__name__] += 1
    stats["pdf_ok"], stats["pdf_empty"] = pdf_ok, pdf_empty
    print(f"  PDF 有文本层 {pdf_ok} / 无文本层(扫描件) {pdf_empty}", flush=True)
    n_pool_trunc = sum(1 for p in papers.values() if p.truncated)
    if n_pool_trunc:
        stats["paper_pool_truncated"] = n_pool_trunc

    # ---- sweep 3:论文级单一值继承 + PDF 正文检测(模板核验行惯例:剖面级信息整列下填) ----
    by_pid = defaultdict(list)
    for rv in rows:
        by_pid[rv["pid"]].append(rv)
    paper_genus = {}
    for rv in rows:
        g = rv["genus_raw"].lower()
        if g:
            paper_genus.setdefault(rv["pid"], set()).add(g)
    _pg = set().union(*paper_genus.values()) if paper_genus else set()
    GLOBAL_GENUS = {k.lower() for k in mapping.keys()} | _pg
    STOP_SECTION = {
        "there",
        "this",
        "that",
        "here",
        "where",
        "unknown",
        "none",
        "na",
        "area",
        "region",
        "locality",
        "site",
        "unit",
        "member",
        "formation",
        "group",
        "bed",
        "beds",
        "zone",
        "section",
        "outcrop",
        "sample",
        "core",
        "field",
        "upper",
        "lower",
        "north",
        "south",
        "east",
        "west",
        "central",
        "internal",
        "external",
        "spectra",
        "figure",
        "table",
        "plate",
    }
    GEO_SUFFIX = tuple(
        s
        for s in (
            "point",
            "island",
            "bay",
            "river",
            "ridge",
            "valley",
            "mountain",
            "mountains",
            "plateau",
            "coast",
            "strait",
            "desert",
            "hills",
            "range",
            "creek",
            "pass",
            "basin",
            "section",
            "nappe",
            "terrace",
            "canyon",
            "peninsula",
            "inlet",
            "sound",
            "fjord",
            "gorge",
            "bluff",
            "cape",
            "spur",
            "knoll",
            "seamount",
            "cave",
            "mine",
            "quarry",
            "共",
            "组",
            "剖面",
            "地区",
        )
    )
    STOP_HEADING = (
        "setting",
        "systematique",
        "systematic",
        "biostratigraphy",
        "introduction",
        "conclusion",
        "abstract",
        "discussion",
        "material",
        "method",
        "result",
        "acknowledg",
        "reference",
        "stratigraph",
        "geological",
        "taxonomy",
        "radiolarian",
        "chapter",
        "figure",
        "table",
        "plate",
        "contents",
    )

    def norm_v(v):
        return VF.norm_text(str(v))[:120]

    qual_strip = re.compile(r"^(early|middle|late|lower|upper)\s+", re.I)

    inherit_stats = Counter()

    class _PdfCache:
        """归一化后的 PDF 全文,小 LRU(旧实现把每篇论文的全文都留在内存里)。"""

        def __init__(self, maxsize=8):
            self._data: OrderedDict = OrderedDict()
            self.maxsize = maxsize

        def norm(self, pid):
            if pid in self._data:
                self._data.move_to_end(pid)
                return self._data[pid]
            txt = VF.norm_text(VF.load_pdf_text(pid, reverse, cache_dir))
            self._data[pid] = txt
            if len(self._data) > self.maxsize:
                self._data.popitem(last=False)
            return txt

    pdf_cache = _PdfCache()

    def pdf_txt(pid):
        return pdf_cache.norm(pid)

    def norm_section(v):
        return re.sub(r"[^a-z0-9\u4e00-\u9fff]+", " ", str(v or "").lower()).strip()

    paper_sections = {
        pid: {norm_section(rv["row"][6]) for rv in rvs if str(rv["row"][6] or "").strip()}
        for pid, rvs in by_pid.items()
    }

    def single_section(pid):
        """论文级继承只用于单剖面论文(2026-11-24)。

        多剖面论文里,若只有剖面 A 的行提取到了某个字段,"该论文仅此一值"
        成立,整列下填就把 A 的组名 / 坐标 / 时代填给了剖面 B 的行。模板里
        "剖面级信息整列下填"的惯例说的也是同一个剖面内部的行。
        """
        if len(paper_sections.get(pid, ())) > 1:
            inherit_stats["skipped_multi_section"] += 1
            return False
        return True

    def guard(pid, val):
        """True=有独立佐证;False=PDF 原文查无(拒绝);None=无法判定。

        扫描件(无文本层):旧规则是"至少 2 行同值"就放行 —— 可这些行同值
        本就来自管线自己的论文级传播,不是佐证。现在须至少 2 行的"本图板
        文本"里各自出现过该值。
        """
        ptxt = pdf_txt(pid)
        if ptxt.strip():
            return norm_v(val) in ptxt
        words = set(VF.words_of(val))
        if not words:
            return None
        attested = sum(1 for rv in by_pid[pid] if words <= rv["own_toks"])
        return True if attested >= 2 else None

    # 3a. 时代继承:该论文已定代行只含一个 ICS 单元 → 下填给未定代行
    for pid, rvs in by_pid.items():
        if not single_section(pid):
            continue
        stage_c = Counter()
        raw_c = Counter()
        for rv in rvs:
            if rv["stage_from"] in ("ma", "chrono", "age") and rv["row"][0]:
                base = qual_strip.sub("", str(rv["row"][0]), count=1).strip()
                stage_c[base] += 1
            if rv["row"][1]:
                raw_c[str(rv["row"][1])[:80]] += 1
        if len(stage_c) != 1:
            continue
        unit, n = next(iter(stage_c.items()))
        if unit == UNDATED or "-" in unit:
            continue
        g = guard(pid, unit)
        if g is False or g is None:
            continue
        raw = raw_c.most_common(1)[0][0] if raw_c else unit
        for rv in rvs:
            row = rv["row"]
            if not row[0]:
                row[0] = unit
                rv["marks"][0] = "r"
                rv["sheet"] = unit if rv["sheet"] == UNDATED else rv["sheet"]
                row[21] += f"; 补:Modified stage'{unit}'(论文级继承,该论文仅此一时代)"
                inherit_stats["stage"] += 1
            if not row[1]:
                row[1] = raw
                rv["marks"][1] = "r"
                row[21] += f"; 补:原文时代'{raw[:40]}'(论文级继承)"
                inherit_stats["chrono"] += 1

    # 3b. 单值字段继承(Biozone/Country/Section/岩性/组名):该论文仅一值+PDF 核实
    FIELD = {"biozone": 2, "country": 4, "section": 6, "lithology": 12, "formation": 13}
    for pid, rvs in by_pid.items():
        if not single_section(pid):
            continue
        for field, col in FIELD.items():
            c = Counter()
            for rv in rvs:
                v = str(rv["row"][col] or "").strip()
                if v:
                    c[v] += 1
            if len(c) != 1:
                continue
            val, n = next(iter(c.items()))
            if len(val) < 3 or len(val) > 90:
                continue
            if field == "section":
                lv = val.lower()
                letters = sum(1 for c in val if c.isalpha())
                head = any(w in lv for w in STOP_HEADING)
                geo_ok = (
                    (" " in val.strip() or any(c.isdigit() for c in val) or lv.endswith(GEO_SUFFIX))
                    and letters >= 3
                    and not re.match(r"^[\W]*\d", val)
                    and not head
                )
                if (
                    lv in paper_genus.get(pid, set())
                    or lv in GLOBAL_GENUS
                    or lv in STOP_SECTION
                    or not geo_ok
                ):
                    continue  # 属名/普通词/停用词/标题串/页码 → 拒(宁缺勿滥)
            g = guard(pid, val)
            if g is False or g is None:
                continue
            for rv in rvs:
                row = rv["row"]
                if not row[col]:
                    row[col] = val
                    rv["marks"][col] = "r"
                    row[COL_NOTE] += (
                        f"; 补:{HEADERS[col].split('（')[0]}'{val[:40]}'(论文级继承,该论文仅此一值)"
                    )
                    inherit_stats[field] += 1

    # 3c. 论文原文坐标继承/正文检出(经度/纬度列 8/9)
    for pid, rvs in by_pid.items():
        if not single_section(pid):
            continue  # 多剖面论文:A 剖面的坐标不能下填给 B 剖面的行
        pairs = Counter()
        for rv in rvs:
            if rv["row"][8] or rv["row"][9]:
                pairs[(rv["row"][8], rv["row"][9])] += 1
        src_note = "论文级继承"
        if len(pairs) != 1:
            ptxt = pdf_txt(pid)
            if ptxt.strip():
                det = VF.detect_coords(ptxt)
                if len(det) == 1:
                    la, lo = det[0]
                    pairs = Counter({(f"{lo}", f"{la}"): 1})
                    src_note = "论文正文坐标检出"
                else:
                    continue
            else:
                continue
        (vlo, vla), _ = next(iter(pairs.items()))
        for rv in rvs:
            row = rv["row"]
            if not row[8] and not row[9]:
                row[8], row[9] = vlo, vla
                rv["marks"][8] = "r"
                rv["marks"][9] = "r"
                row[COL_NOTE] += f"; 补:论文坐标 lat {vla}/lon {vlo}({src_note})"
                inherit_stats["coord"] += 1

    # 3d. Tectonic belt / State:论文正文仅一检出 → 下填
    for pid, rvs in by_pid.items():
        if not single_section(pid):
            continue  # 多剖面论文可能跨省州 / 构造带
        ptxt = pdf_txt(pid)
        if not ptxt.strip():
            continue
        tect = VF.detect_tectonic(ptxt)
        if len(set(tect)) == 1 and tect[0] not in paper_genus.get(pid, set()):
            val = tect[0]
            for rv in rvs:
                if not rv["row"][14]:
                    rv["row"][14] = val
                    rv["marks"][14] = "r"
                    rv["row"][COL_NOTE] += f"; 补:构造带'{val}'(论文正文检出,仅此一处)"
                    inherit_stats["tectonic"] += 1
        st = VF.detect_state(ptxt)
        if len(set(st)) == 1:
            val = st[0]
            for rv in rvs:
                if not rv["row"][5]:
                    rv["row"][5] = val
                    rv["marks"][5] = "r"
                    rv["row"][COL_NOTE] += f"; 补:省州'{val}'(论文正文检出,仅此一处)"
                    inherit_stats["state"] += 1

    # 3e. 预存产地串为停用词/属名 → 有误但不会改 → 红底
    for rv in rows:
        v = str(rv["row"][6] or "").strip()
        if v and (
            v.lower() in STOP_SECTION
            or v.lower() in GLOBAL_GENUS
            or v.lower() in paper_genus.get(rv["pid"], set())
        ):
            rv["marks"][6] = "b"
            rv["row"][COL_NOTE] += "; 核查:产地串为噪声词/属名,未改(红底)"
            inherit_stats["section_redbg"] += 1

    for k, v in inherit_stats.items():
        stage_src[f"inherit_{k}"] = v
    print(f"sweep3 论文级继承/正文检出补值: {dict(inherit_stats)}", flush=True)

    # ---- 组 sheet ----
    sheets = defaultdict(list)
    for rv in rows:
        for col, kind in rv["marks"].items():
            vstats[(col, kind)] += 1
        sheets[rv["sheet"]].append(rv)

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

    # 2026-12-14 audit (P0): publish atomically. xlsxwriter used to write
    # straight to OUT, so an interrupt inside close() (Ctrl-C, disk full,
    # OOM on a 600k-row workbook) left a truncated zip at the delivery path:
    # Excel reports "file is corrupt" and the previous good workbook is gone.
    # A sibling .part file plus os.replace is the pattern
    # src/rlpe/exporters/xlsx.py already uses.
    _part_path = OUT.with_name(OUT.name + ".part")
    wb = xlsxwriter.Workbook(
        _part_path,
        {"constant_memory": False, "strings_to_formulas": False, "strings_to_urls": False},
    )
    try:
        wb.set_doc_properties({"custom": [("数据源", SRC.name)]})
    except Exception:
        pass

    # 模板同款:Times New Roman 11,素表头(无加粗/填充/边框),无筛选
    def tfmt(**kw):
        return wb.add_format({"font_name": "Times New Roman", "font_size": 11, **kw})

    hdr = tfmt()
    num = tfmt(num_format="0.000000")
    f_g = tfmt(font_color="#008000")  # 绿:本图板自己的文本里有
    f_p = tfmt(bg_color="#E2EFDA")  # 浅绿底:只在论文其他位置找到
    f_r = tfmt(font_color="#C00000")  # 红:有误/空缺已修改补上
    f_b = tfmt(bg_color="#FF8080")  # 黑字红底:疑误未改
    MARK_FORMATS = {"g": f_g, "p": f_p, "r": f_r, "b": f_b}

    for name in ordered:
        rws = sheets[name]
        ws = wb.add_worksheet(name[:31])
        ws.set_landscape()
        ws.fit_to_pages(1, 0)
        ws.repeat_rows(0)
        for ci, h in enumerate(HEADERS):
            ws.write_string(0, ci, h, hdr)
            ws.set_column(ci, ci, WIDTHS[ci])
        for ri, rv in enumerate(rws, start=1):
            row, marks = rv["row"], rv["marks"]
            for ci, v in enumerate(row):
                fmt = MARK_FORMATS.get(marks.get(ci))
                # 2026-12-14 (audit exporters P1-2): columns 8/9 are the
                # ORIGINAL longitude/latitude copied from the paper and
                # 10/11 are the normalised lng/lat. Only the latter were
                # written as numbers, so the same concept shipped as two
                # cell types - Excel refuses to sort/plot/filter the text
                # pair and reports "number stored as text".
                if ci in (8, 9, 10, 11) and isinstance(v, (int, float)) and not isinstance(v, bool):
                    ws.write_number(ri, ci, v, num)
                elif v == "":
                    ws.write_blank(ri, ci, fmt)  # 空格上的红底也要看得见
                else:
                    ws.write_string(ri, ci, str(v), fmt)

    # —— 说明 sheet ——
    ws = wb.add_worksheet("说明")
    ws.set_column(0, 0, 64)
    ws.set_column(1, 1, 110)
    wrapf = wb.add_format({"text_wrap": True, "valign": "top"})
    lg = wb.add_format({"font_color": "#008000"})
    lp = wb.add_format({"bg_color": "#E2EFDA"})
    lr = wb.add_format({"font_color": "#C00000"})
    lb = wb.add_format({"bg_color": "#FF8080"})
    kept = stats["rows_total"] - stats.get("rows_dropped_not_auto_accept", 0)
    band_line = (
        "只含验证层自动放行(auto_accept)的行,可直接作为上传底稿;其余 "
        f"{stats.get('rows_dropped_not_auto_accept', 0)} 行未入表。"
        if BAND == AUTO_ACCEPT
        else "全部行入表供人工复核(行守恒);备注列的「门控:」注明每行是否已被验证层自动放行,"
        "只有「自动放行」的行可以不经人工复核直接使用。"
    )
    trunc = []
    if stats.get("paper_pool_truncated"):
        trunc.append(f"论文文本池 {stats['paper_pool_truncated']} 篇")
    if stats.get("pdf_text_truncated"):
        trunc.append(f"PDF 全文 {stats['pdf_text_truncated']} 篇")
    notes_rows = [
        ("数据来源", f"{SRC.name}(源 {stats['rows_total']} 行,入表 {kept} 行)"),
        ("验证闸门", band_line),
        (
            "参考格式",
            "《二三叠放射虫数据库.xlsx》,以其 Carnian 表人工核验行(蓝字)的格式为准:"
            "鉴定只写分类名不写命名人;Family/Order 大写,核实无谱系的写 NA;"
            'Ref 用 "姓氏, 年份/姓氏 & 姓氏, 年份/姓氏 et al., 年份"',
        ),
        (
            "三色核查图例",
            "绿色字体=取值出现在本图板自己的文本里(图注全文/图板OCR/标签区OCR);"
            "浅绿底=只在该论文的其他位置找到(页面上下文/其他行文本/PDF全文),"
            "证明这个名字或数值确在论文里,不证明它属于本图板;"
            "红色字体=原格有误或空缺,已修改/补上(补值取自论文文本/结构化字段,逐行记备注);"
            "黑字红底=疑误但无法修正(阳性错误信号),内容保持原样;"
            "不染色=无法核验或源文献本身无此信息(空缺不动,不造数据)。"
            "逐格标记另存为同名 .marks.jsonl",
        ),
        (
            "补充规则(sweep3)",
            "论文级单一值继承+正文检出,只用于单剖面论文:该论文某字段仅一个值且经 PDF 原文核实"
            "(扫描件须至少2行的本图板文本各自出现该值)→ 下填给该论文的空行;"
            "产地串若与论文属名相同判为提取噪声拒填;"
            "构造带(Terrane/Belt/Nappe等)/省州/论文坐标从论文正文检出,仅恰有一处才填;"
            "所有下填都是红色可审计,与模板核验行把剖面信息整列下填的惯例一致;"
            f"因多剖面而跳过的步数 {stage_src.get('inherit_skipped_multi_section', 0)}",
        ),
        (
            "核查标准",
            "与论文原文一致(用户指定;不拿权威分类库当标准)。两轮核查:"
            "①本图板文本/论文文本池;②第一轮未核验的格直接读取论文 PDF 全文"
            "(PyMuPDF 文本层,命中为浅绿底,扫描件如实保持未染色)。核查对象=时代/"
            "生物带/国家/剖面/样品号/岩性/组名/鉴定/属/科/目/引文/论文坐标;"
            "State/Tectonic belt 源文献无提取,空着不管",
        ),
        (
            "行守恒",
            f"源数据 {stats['rows_total']} 行,入表 {kept} 行(含无种名/非放射虫属行),"
            f"其中有种名 {stats.get('species_filled', 0)} 行",
        ),
        (
            "Modified stage 规则",
            "四层取值:①ma区间(上下界须齐全)→ICS最细包含单元 ②chronostratigraphy原文→ICS阶名"
            "(early/late 限定词照原文保留) ③geology age字段 ④本行文本时代词检测;"
            "区域阶名(如 Julian)不擅自换算;均无 → 「未定时代」sheet",
        ),
        ("时代换算表", "PBDB scale=1(ICS 官方边界,ics_timescale.json),容差 ±0.5 Ma"),
        (
            "文中鉴定",
            "提取原文的分类名,尾部命名人/年份已按参考库核验行格式删除"
            f"(本版共删 {stats.get('author_stripped', 0)} 行,删除动作逐行记入备注;"
            "原文完整保留在源文件)",
        ),
        (
            "修改鉴定",
            "仅当种名经 PBDB+GBIF 三重确认(mapping_final.json species_verified)才写规范双名,否则留空",
        ),
        ("Genus", "属名:resolved_radiolarian 写权威规范拼写;其余保留原词,备注注明判定"),
        (
            "Family/Order",
            "PBDB 分类树谱系,大写;有谱系记录但该级缺失写 NA(参考库惯例),谱系查不到留空,不猜",
        ),
        ("经度/纬度(原文)", "论文文本提取的坐标(geology_links)"),
        ("lng/lat", "管线三级 geocode 结果(衍生);备注列注明精度档;衍生坐标不冒充论文报告坐标"),
        (
            "State / Tectonic belt",
            "本管线未单独提取,仅按论文正文检出下填(见补充规则),否则留空,不造",
        ),
        (
            "Ref",
            "第一作者姓氏 (et al./&), 年份;完整溯源键在备注列 KEY: 项(paper_id / figure_id / panel_id,可回溯到 PDF 与图版)",
        ),
        ("分类归一全表", "见同目录 GBDB_上传包/种名归一映射.csv(判定可审计)"),
        (
            "溯源键",
            "备注列 KEY:<paper_id>|<figure_id>|<panel_id> 是该行的稳定标识;人工/AI 阅读的逐格判定"
            "(apply_personal_verdicts.py)按它落账,不依赖会变动的 Excel 行号",
        ),
    ]
    if trunc:
        notes_rows.append(
            (
                "文本池截断",
                "、".join(trunc) + f" 超过 {VF.PAPER_POOL_MAX_CHARS // 10000} 万字符上限,"
                "超出部分的文字未参与核查(其取值不会被标记)",
            )
        )
    ws.write_string(0, 0, "字段", hdr)
    ws.write_string(0, 1, "取值与规则", hdr)
    for ri, (a, b) in enumerate(notes_rows, start=1):
        ws.write_string(ri, 0, a)
        ws.write_string(ri, 1, b, wrapf if len(b) > 80 else None)
    ri = len(notes_rows) + 1
    ws.write_string(ri, 0, "颜色示例:绿")
    ws.write_string(ri, 1, "绿色=取值在本图板自己的文本里", lg)
    ri += 1
    ws.write_string(ri, 0, "颜色示例:浅绿底")
    ws.write_string(ri, 1, "浅绿底=只在论文其他位置找到", lp)
    ri += 1
    ws.write_string(ri, 0, "颜色示例:红")
    ws.write_string(ri, 1, "红色=有误/空缺已修改补上", lr)
    ri += 1
    ws.write_string(ri, 0, "颜色示例:红底")
    ws.write_string(ri, 1, "黑字红底=疑误但无法修正,内容保持原样", lb)
    ri += 1
    ws.write_string(ri, 0, "sheet 时代来源统计")
    ws.write_string(
        ri,
        1,
        f"Ma换算 {stage_src['ma']} / 原文时代文本 {stage_src['chrono_text']} / "
        f"age字段+本行文本补 {stage_src['age_rescue'] + stage_src.get('text_search', 0)} / "
        f"未定时代 {stage_src['undated']}",
    )
    ri += 1
    ws.write_string(ri, 0, "各 sheet 行数")
    pairs = [f"{n}: {len(sheets[n])}" for n in ordered]
    lines = ["; ".join(pairs[i : i + 6]) for i in range(0, len(pairs), 6)]
    ws.write_string(ri, 1, "\n".join(lines), wrapf)
    ws.set_row(ri, 15 * len(lines))
    ws.set_landscape()
    ws.fit_to_pages(1, 0)
    ws.repeat_rows(0)
    wb.close()
    os.replace(_part_path, OUT)

    # —— 逐格标记侧车:颜色只有打开 Excel 才看得见,标记本身应当可机读 ——
    marks_path = Path(str(OUT) + ".marks.jsonl")
    marks_part = Path(str(marks_path) + ".part")
    with marks_part.open("w", encoding="utf-8") as fh:
        for name in ordered:
            for ri, rv in enumerate(sheets[name], start=1):
                fh.write(
                    json.dumps(
                        {
                            "sheet": name[:31],
                            "excel_row": ri + 1,  # 第 1 行是表头
                            "key": rv["key"],
                            "paper_id": rv["pid"],
                            "species": rv["sp"],
                            "marks": {str(c): k for c, k in sorted(rv["marks"].items())},
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )

    os.replace(marks_part, marks_path)

    total = sum(len(v) for v in sheets.values())
    kept = stats["rows_total"] - stats.get("rows_dropped_not_auto_accept", 0)
    print(
        f"sheet 数 {len(ordered)} | 数据行守恒 {total} / 应入表 {kept}(源 {stats['rows_total']},"
        f"出表模式 {BAND}) | 有种名 {stats.get('species_filled', 0)}"
    )
    print("时代来源:", dict(stage_src))
    print(f"PDF 直读核查: 论文 {stats.get('pdf_papers', 0)} 篇(有文本层 {stats.get('pdf_ok', 0)})")
    print(
        "核查标记: 绿(本图板文本)",
        sum(n for (c, k), n in vstats.items() if k == "g"),
        "| 浅绿底(仅论文其他位置)",
        sum(n for (c, k), n in vstats.items() if k == "p"),
        "| 红",
        sum(n for (c, k), n in vstats.items() if k == "r"),
        "| 红底",
        sum(n for (c, k), n in vstats.items() if k == "b"),
    )
    per_dim = {}
    for (c, k), n in sorted(vstats.items()):
        per_dim.setdefault(HEADERS[c], []).append(f"{k}:{n}")
    for k2, v2 in per_dim.items():
        print(f"  {k2}: {' '.join(v2)}")
    print("补值明细:", {HEADERS[c]: n for c, n in sorted(filled.items())})
    print("各 sheet:", {n: len(sheets[n]) for n in ordered})
    for key in ("paper_pool_truncated", "pdf_text_truncated", "verify_errors", "pdf_errors"):
        if stats.get(key):
            print(f"!! {key}: {stats[key]}")
    print(f"输出: {OUT}")
    print(f"逐格标记: {marks_path}")
    if total != kept:
        print("!! 行数不守恒", file=sys.stderr)
        return False
    return True


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="二三叠纪库格式工作簿(三色核查版)")
    parser.add_argument("src", nargs="?", type=Path, help="matches JSONL(默认见模块常量 SRC)")
    parser.add_argument("out", nargs="?", type=Path, help="输出 xlsx(默认见模块常量 OUT)")
    parser.add_argument(
        "--prep-dir", type=Path, help="含 mapping_final.json / authority_cache.db 的目录"
    )
    parser.add_argument("--pdf-map", type=Path, help="paper_pdf_map.json(文件名 → paper_id)")
    parser.add_argument("--pdf-dir", type=Path, help="PDF 所在目录")
    parser.add_argument("--pdf-cache", type=Path, help="PDF 文本层缓存目录")
    parser.add_argument(
        "--band",
        choices=("all", AUTO_ACCEPT),
        help="all(默认)=全部行入表供人工复核;auto_accept=只出验证层自动放行的行",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    global SRC, OUT, PREP, PDF_MAP, PDF_DIR, PDF_CACHE, BAND
    if argv is not None:
        args = parse_args(argv)
        if args.src:
            SRC = args.src
        if args.out:
            OUT = args.out
        if args.prep_dir:
            PREP = args.prep_dir
        if args.pdf_map:
            PDF_MAP = args.pdf_map
        if args.pdf_dir:
            PDF_DIR = args.pdf_dir
        if args.pdf_cache:
            PDF_CACHE = args.pdf_cache
        if args.band:
            BAND = args.band
        OUT.parent.mkdir(parents=True, exist_ok=True)
    print(
        f"配置: src={SRC} out={OUT} prep={PREP} band={BAND} "
        f"pdf_map={PDF_MAP} pdf_dir={PDF_DIR} pdf_cache={PDF_CACHE}",
        flush=True,
    )
    mapping = json.loads((PREP / "mapping_final.json").read_text(encoding="utf-8"))["mapping"]
    lineage = {}
    # 谱系库缺失不致命:Family/Order 留空即可(不猜)
    lineage_db = PREP / "authority_cache.db"
    if lineage_db.exists():
        con = sqlite3.connect(lineage_db)
        for nm, res in con.execute("SELECT name, result FROM lineage"):
            try:
                lineage[nm] = json.loads(res)
            except ValueError:
                pass
        con.close()

    stats, stage_src = Counter(), Counter()
    papers = {}
    rows = collect_rows(mapping, lineage, papers, stats, stage_src)
    print(f"pass A 完成: {stats['rows_total']} 行, {len(papers)} 篇论文文本池", flush=True)
    ok = write_workbook(rows, papers, stats, stage_src, mapping)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
