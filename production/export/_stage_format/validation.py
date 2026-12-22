"""Format normalization, field validation, and evidence verification sweeps."""

import json
import re
from collections import Counter, OrderedDict, defaultdict
from pathlib import Path

import verify_stage_format as VF

from .constants import BY_NAME, COL_NOTE, COL_SPECIES, EPS, HEADERS, UNDATED, UNITS, ZH_MAP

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


def verify_rows(
    rows,
    papers,
    stats,
    stage_src,
    mapping,
    *,
    pdf_map,
    pdf_dir,
    pdf_cache,
    vf=VF,
):
    """Verify rows in place and return grouped sheets plus reporting counters."""
    vstats = Counter()  # (col, kind) 计数
    filled = Counter()

    # ---- sweep 1:本图板文本(绿)/ 论文范围(浅绿底)核查 ----
    for rv in rows:
        pidx = papers.get(rv["pid"]) or vf.PaperIndex(rv["pid"])
        row_text = rv["row_text"]
        rv["own_toks"] = vf.tokens_of(rv["own_text"])
        rv["page_toks"] = vf.tokens_of(row_text)
        rv["row_text"] = row_text  # verify_row 的文本池挖掘要用
        try:
            marks, fixes, note_adds = vf.verify_row(rv, pidx)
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
    if Path(pdf_map).exists():
        for fn, pid2 in json.loads(Path(pdf_map).read_text(encoding="utf-8")).items():
            reverse.setdefault(pid2, []).append(str(Path(pdf_dir) / fn))
    cache_dir = Path(pdf_cache)
    pend = defaultdict(list)
    for rv in rows:
        # CI 教训(2026-11-24):没有映射到 PDF 的论文跳过 —— load_pdf_text
        # 对它们只能返回空串,而它写缓存时会创建默认缓存目录,在别的机器上
        # 那个路径可能不可写。
        if rv["pid"] not in reverse:
            continue
        need = [
            c
            for c in vf.PDF_COLS
            if c not in rv["marks"]
            and str(rv["row"][c] or "").strip()
            and not (c == COL_SPECIES and vf.species_is_garbage(rv["sp"]))
        ]
        if need:
            pend[rv["pid"]].append(rv)
    stats["pdf_papers"] = len(pend)
    print(f"PDF 直读核查:{len(pend)} 篇论文待核(有文本层的核查,扫描件如实报告)", flush=True)
    pdf_ok = pdf_empty = 0
    for i, (pid2, rvs) in enumerate(sorted(pend.items()), start=1):
        if i % 200 == 0:
            print(f"  pdf {i}/{len(pend)}", flush=True)
        txt = vf.load_pdf_text(pid2, reverse, cache_dir)
        if not txt.strip():
            pdf_empty += 1
            continue
        pdf_ok += 1
        pidx = vf.PaperIndex(pid2)
        pidx.add(txt)
        if pidx.truncated:
            stats["pdf_text_truncated"] += 1
        pidx.token_set()  # 预热
        for rv in rvs:
            try:
                vf.verify_row_pdf(rv, pidx, rv["marks"])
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
        return vf.norm_text(str(v))[:120]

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
            txt = vf.norm_text(vf.load_pdf_text(pid, reverse, cache_dir))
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
        words = set(vf.words_of(val))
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
                det = vf.detect_coords(ptxt)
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
        tect = vf.detect_tectonic(ptxt)
        if len(set(tect)) == 1 and tect[0] not in paper_genus.get(pid, set()):
            val = tect[0]
            for rv in rvs:
                if not rv["row"][14]:
                    rv["row"][14] = val
                    rv["marks"][14] = "r"
                    rv["row"][COL_NOTE] += f"; 补:构造带'{val}'(论文正文检出,仅此一处)"
                    inherit_stats["tectonic"] += 1
        st = vf.detect_state(ptxt)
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
    return sheets, ordered, vstats, filled
