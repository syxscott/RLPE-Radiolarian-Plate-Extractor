#!/usr/bin/env python3
"""三色核查引擎(用户 2026-11-16 指定;2026-11-24 证据分层)。

标记:
  g  绿色字体   = 本图板自己的文本(图注全文 / 图板 OCR / 标签区 OCR)里有这个取值
  p  浅绿底     = 只在该论文的其他位置找到(页面上下文 / 其他行的文本 / PDF 全文)
  r  红色字体   = 原格有误或空缺,已修改/补上(取自论文文本/结构化字段,记备注)
  b  黑字+红底  = 有阳性错误信号、无法修正,内容保持原样
  不染色        = 无法核验,或源文献本身无此信息(空缺不动)

验证标准(用户指定):与论文原文一致,不拿权威分类库当标准。

2026-11-24 修复 —— 原先的"绿"有一部分是循环论证:
  * 文本池把 geology_links 的字段值本身拼了进去,而同名列正是回退取自这些
    links:被核查的值自己给自己作证,凡经 links 回退取值的格必然标绿。
  * 论文级文本池是所有行文本池的并集,一处错值可以给同一错值作证。批1台账
    判为错值的 Gabbs Formation(内华达地层串入加拿大论文)/ Kuwahara(被引
    作者当成剖面名)/ Fj-06(错配的样品号)都会被标绿 —— 这些词在论文别处出现过。
  * Ref 列成形即绿,"Smith, n.d." 也是绿。
现在 links 的字段值不进入任何文本池;只有 PDF 来源的文字算证据;绿色只给
"本图板自己的文本",论文其他位置一律浅绿底(p),与绿严格区分。
"""

import re
import sys
import unicodedata
from pathlib import Path

from rapidfuzz import fuzz
from rapidfuzz import process as rf_process

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from rlpe.verify import taxon_parts  # noqa: E402  (path-dependent import above)


def build_age_regex(units, zh_map):
    names = sorted({u["name"] for u in units}, key=len, reverse=True)
    zh = sorted(zh_map.keys(), key=len, reverse=True)
    qual = r"(?:(?:early|middle|late|lower|upper|basal)[\s\-]+)?"
    en = "|".join(re.escape(n) for n in names)
    zhpat = "|".join(re.escape(z) for z in zh)
    return re.compile(rf"(?<![\w])({qual}(?:{en})|{zhpat})(?![\w])", re.I)


def build_extra():
    global COUNTRY_RE, LITH_RE, ZONE_RE, FM_RE, SAMPLE_RE, TOK_RE
    COUNTRIES = [
        "China",
        "Japan",
        "United States of America",
        "United States",
        "USA",
        "America",
        "Russia",
        "Canada",
        "Mexico",
        "Turkey",
        "Oman",
        "Italy",
        "Germany",
        "France",
        "Spain",
        "Portugal",
        "Greece",
        "Croatia",
        "Serbia",
        "Romania",
        "Bulgaria",
        "Hungary",
        "Austria",
        "Switzerland",
        "Poland",
        "Slovakia",
        "Slovenia",
        "Albania",
        "Cyprus",
        "Israel",
        "Jordan",
        "Saudi Arabia",
        "Iran",
        "Iraq",
        "Afghanistan",
        "Pakistan",
        "India",
        "Nepal",
        "Bhutan",
        "Myanmar",
        "Burma",
        "Thailand",
        "Laos",
        "Vietnam",
        "Malaysia",
        "Indonesia",
        "Philippines",
        "Papua New Guinea",
        "Australia",
        "New Zealand",
        "Mongolia",
        "Korea",
        "Kazakhstan",
        "Uzbekistan",
        "Tajikistan",
        "Kyrgyzstan",
        "Turkmenistan",
        "Armenia",
        "Azerbaijan",
        "Georgia",
        "Ukraine",
        "Belarus",
        "Lithuania",
        "Latvia",
        "Estonia",
        "Finland",
        "Sweden",
        "Norway",
        "Denmark",
        "Netherlands",
        "Belgium",
        "Ireland",
        "United Kingdom",
        "Britain",
        "England",
        "Scotland",
        "Morocco",
        "Algeria",
        "Tunisia",
        "Libya",
        "Egypt",
        "Sudan",
        "Ethiopia",
        "Kenya",
        "Tanzania",
        "Madagascar",
        "South Africa",
        "Namibia",
        "Cuba",
        "Jamaica",
        "Guatemala",
        "Honduras",
        "Nicaragua",
        "Panama",
        "Colombia",
        "Venezuela",
        "Ecuador",
        "Peru",
        "Bolivia",
        "Brazil",
        "Argentina",
        "Chile",
        "Uruguay",
        "Iceland",
        "Greenland",
        "New Caledonia",
        "New Guinea",
        "Borneo",
        "Sicily",
        "Sardinia",
        "Crete",
        "Svalbard",
        "Timor",
        "Taiwan",
        "Tibet",
        "Antarctica",
        "Brunei",
        "Sri Lanka",
        "Ceylon",
        "Bangladesh",
        "Cambodia",
        "Yemen",
        "Syria",
        "Lebanon",
        "Siberia",
        "Kamchatka",
        "Primorye",
        "Sikhote-Alin",
        "中国",
        "日本",
        "俄罗斯",
        "美国",
        "加拿大",
        "墨西哥",
        "土耳其",
        "阿曼",
        "意大利",
        "德国",
        "法国",
        "西班牙",
        "葡萄牙",
        "希腊",
        "罗马尼亚",
        "保加利亚",
        "匈牙利",
        "奥地利",
        "瑞士",
        "波兰",
        "越南",
        "马来西亚",
        "印度尼西亚",
        "菲律宾",
        "澳大利亚",
        "新西兰",
        "蒙古",
        "哈萨克斯坦",
        "伊朗",
        "伊拉克",
        "巴基斯坦",
        "印度",
        "尼泊尔",
        "缅甸",
        "柬埔寨",
        "摩洛哥",
        "阿尔及利亚",
        "突尼斯",
        "埃及",
        "埃塞俄比亚",
        "肯尼亚",
        "坦桑尼亚",
        "马达加斯加",
        "南非",
        "古巴",
        "智利",
        "阿根廷",
        "巴西",
        "秘鲁",
        "玻利维亚",
        "哥伦比亚",
        "委内瑞拉",
        "厄瓜多尔",
        "西藏",
        "青海",
        "新疆",
        "云南",
        "四川",
        "广西",
        "贵州",
        "黑龙江",
        "吉林",
        "辽宁",
        "内蒙古",
        "甘肃",
        "宁夏",
        "西伯利亚",
    ]
    COUNTRY_RE = re.compile(
        r"(?<![\w])("
        + "|".join(re.escape(c) for c in sorted(COUNTRIES, key=len, reverse=True))
        + r")(?![\w])"
    )

    LITHS = [
        "radiolarian chert",
        "radiolarite",
        "bedded chert",
        "banded chert",
        "siliceous mudstone",
        "siliceous shale",
        "siliceous rock",
        "siliceous claystone",
        "cherty limestone",
        "chert",
        "limestone",
        "micrite",
        "packstone",
        "wackestone",
        "grainstone",
        "mudstone",
        "dolostone",
        "dolomite",
        "marl",
        "marlstone",
        "shale",
        "claystone",
        "siltstone",
        "sandstone",
        "greywacke",
        "conglomerate",
        "breccia",
        "tuff",
        "tuffaceous",
        "basalt",
        "andesite",
        "rhyolite",
        "volcaniclastic",
        "hemipelagic",
        "pelagic",
        "phosphorite",
        "siliceous concretion",
        "siliceous sediment",
        "black chert",
        "red chert",
        "放射虫硅质岩",
        "硅质岩",
        "硅岩",
        "泥晶灰岩",
        "生物碎屑灰岩",
        "砂屑灰岩",
        "灰岩",
        "泥灰岩",
        "泥岩",
        "页岩",
        "砂岩",
        "粉砂岩",
        "砾岩",
        "凝灰岩",
        "玄武岩",
        "安山岩",
        "流纹岩",
        "白云岩",
        "硅质泥岩",
        "角砾岩",
        "片岩",
    ]
    LITH_RE = re.compile(
        r"(?<![a-zà-ÿ])("
        + "|".join(re.escape(x) for x in sorted(LITHS, key=len, reverse=True))
        + r")(?![a-zà-ÿ])",
        re.I,
    )
    ZONE_RE = re.compile(
        r"(?<![\wA-Za-z])([A-Z][A-Za-z\-]{2,38}(?:\s+[a-z][a-z\-]{2,14})?)\s+"
        r"(Zone|Subzone|Assemblage(?:\s+Zone)?)(?![\w])"
    )
    FM_RE = re.compile(
        r"((?:[A-Z][A-Za-z0-9\-]{1,20}\s+){0,2}[A-Z][A-Za-z0-9\-]{1,20})\s+"
        r"(Formation|Fm\.|Fm)(?![\w])"
    )
    SAMPLE_RE = re.compile(
        r"(?:sample|specimen|samples|样品|标本|样号)\s*(?:No\.?|编号|号|#|:|：)?\s*"
        r"([A-Za-z]{0,6}[\-/]?\d{1,6}(?:[\w\-]{0,10})?)(?![\w\-])",
        re.I,
    )
    TOK_RE = re.compile(r"[a-z0-9à-ÿā-ž'’\-]{2,}")


# —— 阳性错误信号(黑字红底)——
NON_TAXON_WORDS = {
    "assemblage",
    "assemblages",
    "marine",
    "terrestrial",
    "system",
    "systeme",
    "radiolarian",
    "radiolarians",
    "fauna",
    "specimen",
    "specimens",
    "sample",
    "samples",
    "sediment",
    "sediments",
    "association",
    "interval",
    "beds",
    "cnki",
    "www",
    "http",
    "net",
    "com",
    "holotype",
    "paratype",
    "lectotype",
    "maximum",
    "minimum",
    "view",
    "detail",
    "details",
    "outline",
    "illustration",
    "drawing",
    "skeleton",
}
# OCR 乱码模糊命中(如 "Cretecooue redlolariang" = Cretaceous radiolarian)
FUZZ_GARBAGE = {
    "radiolarian",
    "radiolarians",
    "radiolaria",
    "cretaceous",
    "assemblage",
    "specimen",
    "jurassic",
    "triassic",
}
SP_STOP = {"cf", "aff", "sp", "spp", "indet", "gen", "nov", "sensu", "ms", "et", "al"}


def species_is_garbage(sp):
    """阳性错误信号:鉴定串不可能是分类名(格式层面判断,不依赖权威库)。"""
    t = sp.strip()
    if not t:
        return False
    if re.search(r"(cnki|www\.|http)", t, re.I):
        return True
    words = re.findall(r"[A-Za-zÀ-ÿ'’\-]+", t)
    lw = {w.lower().strip(".,") for w in words}
    if lw & NON_TAXON_WORDS:
        return True
    for w in lw:  # OCR 乱码 fuzz 命中已知非分类词
        if len(w) >= 8 and rf_process.extractOne(
            w, list(FUZZ_GARBAGE), scorer=fuzz.ratio, score_cutoff=78
        ):
            return True
    OPEN_NAMING = {
        "gen",
        "sp",
        "spp",
        "et",
        "al",
        "indet",
        "ind",
        "nov",
        "cf",
        "aff",
        "sensu",
        "ms",
        "a",
        "b",
        "c",
        "d",
        "forma",
        "type",
    }
    name_words = [w for w in words if w.lower().strip(".,") not in OPEN_NAMING]
    if len(name_words) > 3:  # 开放命名词元不算,真正名称词 >3 → 不是单个分类名
        return True
    return False


def norm_text(t):
    t = unicodedata.normalize("NFKD", str(t))
    t = "".join(c for c in t if not unicodedata.combining(c))
    return t.lower()


def tokens_of(text):
    return set(TOK_RE.findall(norm_text(text)))


# 证据分层说明见模块 docstring。
# 一个论文文本池的字符上限:大型专著(几百页)的图版说明常在书末,
# 旧上限 25 万字符(约 125 页)会把它们静默截掉。
PAPER_POOL_MAX_CHARS = 4_000_000


class PaperIndex:
    """论文级文本池 + 词元集 + 模糊命中缓存(同论文多行复用)。

    只应装 PDF 来源的文字(见 build_row_text);调用方不得把提取出的字段值
    加进来 —— 那是被核查的对象,不是证据。
    超过上限时置 ``truncated``,由导出脚本如实报告,不再静默。
    """

    __slots__ = (
        "pid",
        "chunks",
        "text",
        "toks",
        "_toklist",
        "_memo",
        "_n",
        "max_chars",
        "truncated",
    )

    def __init__(self, pid, max_chars=PAPER_POOL_MAX_CHARS):
        self.pid = pid
        self.chunks = []
        self.text = None
        self.toks = None
        self._toklist = None
        self._memo = {}
        self._n = 0
        self.max_chars = max_chars
        self.truncated = False

    def add(self, chunk):
        c = (chunk or "").strip()
        if not c:
            return
        if self._n + len(c) > self.max_chars:
            self.truncated = True
            return
        self.chunks.append(c)
        self._n += len(c)

    def full_text(self):
        if self.text is None:
            self.text = "\n".join(self.chunks)
            self.chunks = []
        return self.text

    def token_set(self):
        if self.toks is None:
            self.toks = tokens_of(self.full_text())
        return self.toks

    def toklist(self):
        if self._toklist is None:
            self._toklist = list(self.token_set())
        return self._toklist

    def fuzzy_hit(self, word):
        """词元级命中:精确在词元集,或 rapidfuzz 最近邻 ≥87(OCR 噪声容错);缓存。"""
        w = norm_text(word)
        key = ("fz", w)
        if key in self._memo:
            return self._memo[key]
        toks = self.token_set()
        hit = w in toks
        if not hit and len(w) >= 6 and toks:
            m = rf_process.extractOne(w, self.toklist(), scorer=fuzz.ratio, score_cutoff=87)
            hit = m is not None
        self._memo[key] = hit
        return hit


# ---------------------------------------------------------------------------
# 证据池:tier="own" = 本图板自己的文本(绿);tier="page" = 再加页面上下文
# 与 links 引用的 evidence_text 原文(浅绿底)。links 的字段值永不进入。
# ---------------------------------------------------------------------------

_OWN_SOURCES_CAP = 8000


def build_row_text(r, md, links, tier="own"):
    if tier not in ("own", "page"):
        raise ValueError(f"unknown evidence tier: {tier!r}")

    def _t(v, cap):
        return str(v or "")[:cap]

    parts = [
        # 图注全文(而不是截断的 snippet):图版上每个图号的条目都在这里
        _t(r.get("caption_text") or r.get("caption_snippet"), _OWN_SOURCES_CAP),
        _t(md.get("panel_ocr_text"), 1500),
        _t(md.get("label_region_ocr"), 200),
        _t(r.get("label_text"), 100),
    ]
    if tier == "page":
        parts += [
            _t(md.get("page_context_snippet"), 1200),
            _t(r.get("ocr_text"), 800),
        ]
        for link in links:
            if isinstance(link, dict):
                parts.append(_t(link.get("evidence_text"), 900))
    return "\n".join(p for p in parts if p.strip())[:12000]


def words_of(phrase):
    return [w for w in TOK_RE.findall(norm_text(phrase)) if len(w) >= 3]


def in_own_tokens(phrase, own_toks):
    """强证据:取值的每个内容词都逐字出现在本图板自己的文本里。"""
    words = words_of(phrase)
    return bool(words) and all(w in own_toks for w in words)


def phrase_in_tokens(phrase, row_toks, pidx):
    """弱证据(论文范围):全部内容词命中(行内精确、论文级精确、难词模糊兜底)。"""
    words = words_of(phrase)
    if not words:
        return False
    if all(w in row_toks for w in words):
        return True
    ptoks = pidx.token_set()
    if all(w in ptoks for w in words):
        return True
    hard = [w for w in words if len(w) >= 6 and w not in ptoks]
    if hard and len(hard) <= 2:
        rest_ok = all(w in row_toks or w in ptoks or len(w) < 6 for w in words)
        return rest_ok and all(pidx.fuzzy_hit(w) for w in hard)
    return False


# ---------------------------------------------------------------------------
# 文中鉴定:确定性图注解析器把本图板的图号归给了哪个名称
# ---------------------------------------------------------------------------

# 行的种名若本就出自这些方法,解析器的"同意"是同一方法自证,不算绿
_SAME_METHOD_RE = re.compile(r"regex|caption[_-]?pars|parser", re.I)


def caption_assignment(caption, label):
    """正则图注解析器给图号 ``label`` 归的名称列表;没有归属时返回空列表。

    这是与 LLM 不同的一种读法(确定性的正则),所以它把本图号归给同一
    名称时,"归属"这件事有了第二个证人 —— 比"名字出现在图注里"强得多。
    只作正面证据:解析器给出不同名称时不标红底(正则对复杂图注会失手)。
    """
    if not caption or not label:
        return []
    try:
        from rlpe.semantic_engine import _regex_parse_caption
    except Exception:  # noqa: BLE001 — 解析器不可用时退回词元证据
        return []
    try:
        pairs = _regex_parse_caption(caption)
    except Exception:  # noqa: BLE001
        return []
    want = str(label).strip().lower()
    out = []
    for cp in pairs:
        if any(str(lb).strip().lower() == want for lb in (cp.labels or [])):
            if cp.species:
                out.append(cp.species)
    return out


def _name_tokens_in(sp, genus, toks):
    g_tok = norm_text((genus or "").rstrip("?"))
    _, epithet = taxon_parts(sp)
    return bool(g_tok) and g_tok in toks and (not epithet or epithet in toks)


def species_mark(sp, genus, caption, label, own_toks, page_toks, pidx, same_method=False):
    """文中鉴定一格的证据等级。返回 (mark, note)。

    g         确定性图注解析器把本图板的图号归给了同一名称 —— 归属级证据
    p         名称只出现在本图版图注 / 本图板文本里,或仅在论文其他位置出现
              (图版上的相邻图影常为同属,名字在图注里不等于它属于本图号)
    (p, note) 解析器把本图号归给了另一个名称:名字在图上,但归属相反 —— 写进备注
    None      哪里都找不到

    ``same_method``:该行的种名本就出自同一个正则解析器(混合填充),它的
    "同意"是同一方法自证 —— 这类行至多浅绿底。
    """
    if not sp:
        return None, None
    if not same_method:
        assigned = caption_assignment(caption, label)
        if assigned:
            g, e = taxon_parts(sp)
            for cand in assigned:
                g2, e2 = taxon_parts(cand)
                if g2 == g and (e == "" or e2 == e):
                    return "g", None
            note = f"核查:图注解析把图号 {label} 归给 '{assigned[0]}'(与鉴定不同,请对照原图注)"
            return ("p" if _name_tokens_in(sp, genus, own_toks) else None), note
    if _name_tokens_in(sp, genus, own_toks):
        return "p", None
    g_tok = norm_text((genus or "").rstrip("?"))
    _, epithet = taxon_parts(sp)
    if g_tok and pidx.fuzzy_hit(g_tok) and (not epithet or pidx.fuzzy_hit(epithet)):
        return "p", None
    return None, None


def genus_mark(genus, own_toks, pidx):
    g_tok = norm_text((genus or "").rstrip("?"))
    if not g_tok:
        return None
    if g_tok in own_toks:
        return "g"
    return "p" if pidx.fuzzy_hit(g_tok) else None


def ref_tokens(ref):
    """('Carter & Orchard, 2007' → (['carter','orchard'], '2007');'Smith, n.d.' → (['smith'], '')。"""
    year_m = re.search(r"\b(1[6-9]\d{2}|20\d{2})\b", ref)
    body = ref[: year_m.start()] if year_m else re.sub(r"\bn\.d\.?$", "", ref)
    surnames = [w.lower() for w in re.findall(r"[A-ZÀ-Þ][a-zà-ÿ'’\-]+", body)]
    return surnames, (year_m.group(1) if year_m else "")


def ref_mark(ref, own_toks, pidx):
    """Ref:姓氏与年份都在论文文本里出现才标记;没有年份(n.d.)不标记。"""
    if not ref:
        return None
    surnames, year = ref_tokens(ref)
    if not year or not surnames:
        return None
    if all(s in own_toks for s in surnames) and year in own_toks:
        return "g"
    if all(pidx.fuzzy_hit(s) for s in surnames) and year in pidx.token_set():
        return "p"
    return None


# ---------------------------------------------------------------------------
# 核查(第一轮:行内 / 论文文本池)
# ---------------------------------------------------------------------------


def verify_row(rv, pidx):
    """rv: collect 阶段产出的行值 dict。返回 (marks, fixes, note_adds)。
    marks: {col: 'g'|'p'|'b'};fixes: {col: new_value}(红色补入);note_adds: [str]"""
    marks, fixes, notes = {}, {}, []
    own_toks = rv["own_toks"]
    page_toks = rv["page_toks"]
    for col, val in rv.get("fixes_pre", {}).items():
        if val:
            fixes[col] = val
            marks[col] = "r"

    def attested(value):
        """'g' = 本图板自己的文本里有;'p' = 只在论文其他位置有;None = 找不到。"""
        if value is None or not str(value).strip():
            return None
        if in_own_tokens(str(value), own_toks):
            return "g"
        return "p" if phrase_in_tokens(str(value), page_toks, pidx) else None

    # 文本页误裁:整行文本池不可信 → 鉴定标红底,不做任何文本池补值
    if rv["text_page_crop"]:
        if rv["sp"]:
            marks[COL_SPECIES] = "b"
            marks[COL_GENUS] = "b"
            notes.append("核查:出自文本页误裁,鉴定未改(红底)")
        return marks, fixes, notes

    # —— 文中鉴定 / Genus ——
    sp = rv["sp"]
    if sp:
        if species_is_garbage(sp):
            marks[COL_SPECIES] = "b"
            marks[COL_GENUS] = "b"
            notes.append("核查:鉴定串疑非分类名,未改(红底)")
        else:
            m, sp_note = species_mark(
                sp,
                rv["genus_raw"],
                rv.get("caption"),
                rv.get("panel_label"),
                own_toks,
                page_toks,
                pidx,
                same_method=rv.get("species_same_method"),
            )
            if m:
                marks[COL_SPECIES] = m
            if sp_note:
                notes.append(sp_note)
            gm = genus_mark(rv["genus_raw"], own_toks, pidx)
            if gm:
                marks[COL_GENUS] = gm

    # —— 时代:Original(1) / Modified(0) ——
    if rv["chrono"]:
        m = attested(rv["chrono"])
        if m:
            marks[1] = m
            if rv["stage_from"] == "chrono":
                marks[0] = m
    if rv["stage_from"] == "ma" and 0 not in marks:
        lo, hi = rv["ma_iv"]
        want = {str(int(lo)), f"{lo:g}", str(int(hi)), f"{hi:g}"}
        num_re = re.compile(r"\d{2,3}(\.\d+)?")

        def _nums(toks):
            return {t for t in toks if num_re.fullmatch(t)}

        own_nums, page_nums = _nums(own_toks), _nums(page_toks)

        def _found(w, toks):
            return w in toks or str(int(float(w))) in toks

        if all(_found(w, own_nums) for w in want):
            marks[0] = "g"
        elif all(_found(w, page_nums) for w in want):
            marks[0] = "p"

    # —— Biozone(2) ——
    if rv["bioz"]:
        m = attested(rv["bioz"])
        if m:
            marks[2] = m
    else:
        m = ZONE_RE.search(rv["row_text"])
        if m:
            cand = m.group(0).strip()
            g1w = {w.lower() for w in re.findall(r"[A-Za-z]+", m.group(1))}
            if (
                len(cand) <= 70
                and not (g1w & NON_TAXON_WORDS)
                and "cnki" not in cand.lower()
                and not re.search(r"\d", cand)
            ):
                fixes[2] = cand
                marks[2] = "r"
                notes.append(f"补:生物带 '{cand}'(据本行文本)")

    # —— Country(4) ——
    if rv["country"]:
        m = attested(rv["country"])
        if m:
            marks[4] = m
    else:
        m = COUNTRY_RE.search(rv["row_text"])
        if m:
            fixes[4] = m.group(1)
            marks[4] = "r"
            notes.append(f"补:国家 {m.group(1)}(据本行文本)")

    # —— Section(6) ——
    m = attested(rv["section"])
    if m:
        marks[6] = m

    # —— 样品号(7) ——
    if rv["sample"]:
        m = attested(rv["sample"].split(" | ")[0])
        if m:
            marks[7] = m
    else:
        m = SAMPLE_RE.search(rv["row_text"])
        if m and len(m.group(1)) >= 3:
            fixes[7] = m.group(1)
            marks[7] = "r"
            notes.append(f"补:样品号 {m.group(1)}(据本行文本)")

    # —— Lithology(12) ——
    if rv["lith"]:
        m = attested(rv["lith"])
        if m:
            marks[12] = m
    else:
        m = LITH_RE.search(rv["row_text"])
        if m:
            v = m.group(1)
            fixes[12] = v.lower() if v.isascii() else v
            marks[12] = "r"
            notes.append(f"补:岩性 {fixes[12]}(据本行文本)")

    # —— Formation(13) ——
    if rv["formation"]:
        last = rv["formation"].split(", ")[-1]
        m = attested(rv["formation"]) or (attested(last) if last != rv["formation"] else None)
        if m:
            marks[13] = m
    else:
        m = FM_RE.search(rv["row_text"])
        if m:
            name_toks = m.group(1).split()
            STOP_HEAD = {
                "the",
                "upper",
                "lower",
                "early",
                "late",
                "middle",
                "and",
                "of",
                "in",
                "sample",
                "fig",
                "figure",
                "plate",
            }
            while name_toks and name_toks[0].lower() in STOP_HEAD:
                name_toks.pop(0)
            if name_toks:
                cand = f"{' '.join(name_toks)} Formation"
                fixes[13] = cand
                marks[13] = "r"
                notes.append(f"补:组名 {cand}(据本行文本)")

    # —— Family(18) / Order(19):PBDB 谱系名,论文文本里出现过才标记 ——
    for col, val in ((18, rv["fml"]), (19, rv["odl"])):
        if val and val != "NA":
            v = val.lower()
            if v in own_toks:
                marks[col] = "g"
            elif v in pidx.token_set():
                marks[col] = "p"

    # —— Ref(3):姓氏与年份都在论文文本里才标记 ——
    m = ref_mark(rv["ref"], own_toks, pidx)
    if m:
        marks[3] = m
    elif rv["ref"].startswith("[") and rv.get("title_full"):
        tnorm = norm_text(rv["title_full"])[:80]
        if tnorm and tnorm in norm_text(rv["own_text"]):
            marks[3] = "g"

    return marks, fixes, notes


# PDF_COLS = 第一轮之后仍可能靠 PDF 全文补核的列
COL_SPECIES = 15  # 文中鉴定
COL_GENUS = 17  # Genus
PDF_COLS = (0, 1, 2, 3, 4, 6, 7, 12, 13, COL_SPECIES, COL_GENUS, 18, 19)


def verify_row_pdf(rv, pidx, marks):
    """对 marks 中缺标的格用论文 PDF 全文补核。命中给浅绿底(p):取值确实
    出现在论文里,但不在本图板自己的文本里 —— 2026-11-24 之前这里给的是绿。"""
    own_toks = rv["own_toks"]

    def ph(phrase):
        return phrase_in_tokens(phrase, set(), pidx)

    # —— 文中鉴定 / Genus。全文里出现名称只是"论文里有这个名字",
    # 永远到不了绿(绿 = 图注把本图号归给了它,见 species_mark)。——
    sp = rv["sp"]
    if sp and COL_SPECIES not in marks and not species_is_garbage(sp):
        _, epithet = taxon_parts(sp)
        g_tok = norm_text(rv["genus_raw"].rstrip("?"))
        if g_tok and pidx.fuzzy_hit(g_tok) and (not epithet or pidx.fuzzy_hit(epithet)):
            marks[COL_SPECIES] = "p"
    if sp and COL_GENUS not in marks:
        g_tok = norm_text(rv["genus_raw"].rstrip("?"))
        if g_tok and pidx.fuzzy_hit(g_tok):
            marks[COL_GENUS] = "p"

    # —— 时代 ——
    if rv["chrono"] and 1 not in marks and ph(rv["chrono"]):
        marks[1] = "p"
        if rv["stage_from"] == "chrono" and 0 not in marks:
            marks[0] = "p"

    # —— Biozone / Country / Section / 样品号 / 岩性 / 组名 ——
    for col, value in ((2, rv["bioz"]), (4, rv["country"]), (6, rv["section"]), (12, rv["lith"])):
        if col not in marks and value and ph(value):
            marks[col] = "p"
    if 13 not in marks and rv["formation"]:
        last = rv["formation"].split(", ")[-1]
        if ph(rv["formation"]) or (last != rv["formation"] and ph(last)):
            marks[13] = "p"
    if 7 not in marks and rv["sample"]:
        first = norm_text(rv["sample"].split(" | ")[0])
        if first and first in pidx.token_set():
            marks[7] = "p"

    # —— Ref:[标题] 兜底行 → 标题在 PDF 中核实;其余须姓氏+年份都在 ——
    if 3 not in marks and rv["ref"].startswith("[") and rv.get("title_full"):
        tnorm = norm_text(rv["title_full"])[:80]
        if tnorm and tnorm in norm_text(pidx.full_text()):
            marks[3] = "p"
    elif 3 not in marks:
        m = ref_mark(rv["ref"], set(), pidx)
        if m:
            marks[3] = "p"

    # —— Family / Order ——
    for col, val in ((18, rv["fml"]), (19, rv["odl"])):
        if col not in marks and val and val != "NA" and val.lower() in pidx.token_set():
            marks[col] = "p"


# PDF 文本层上限:旧值 50 万字符(约 250 页),大型专著书末的图版说明会被
# 静默截掉。缓存文件名带版本号,旧的截断缓存不会被误用。
PDF_TEXT_MAX_CHARS = 4_000_000
_PDF_CACHE_VERSION = "v2"


def _prune_pdf_text_cache(cache_dir, keep=400):
    """Bound the per-paper PDF text cache (scripts P2-12).

    2026-12-14: ``<pid>.v2.txt`` was written on every verification run and never
    removed, so the cache directory grew with every paper ever verified. A
    pruned paper simply re-reads its PDF next time, which is the same cost it
    paid the first time.
    """
    suffix = f".{_PDF_CACHE_VERSION}.txt"
    try:
        cached = list(Path(cache_dir).glob(f"*{suffix}"))
        if len(cached) <= keep:
            return
        cached.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        for old in cached[keep:]:
            old.unlink(missing_ok=True)
    except OSError:
        return


def load_pdf_text(pid, reverse_map, cache_dir):
    """paper_id → 该论文全部 PDF 的文本层(fitz),磁盘缓存。无文本层返回空。"""
    cache = Path(cache_dir) / f"{pid}.{_PDF_CACHE_VERSION}.txt"
    if cache.exists():
        return cache.read_text(encoding="utf-8", errors="ignore")
    files = reverse_map.get(pid) or []
    if not files:
        # 没有映射到 PDF:返回空,且不碰缓存目录(创建一个默认路径下的目录
        # 曾在不可写的机器上炸掉整个导出 —— CI 2026-11-24)
        return ""
    parts = []
    for fp in files:
        try:
            import fitz

            doc = fitz.open(fp)
            parts.append("\n".join(page.get_text() for page in doc))
            doc.close()
        except Exception:  # noqa: BLE001
            continue
    txt = "\n".join(parts)[:PDF_TEXT_MAX_CHARS]
    try:
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(txt, encoding="utf-8", errors="ignore")
        _prune_pdf_text_cache(cache.parent)
    except OSError as exc:
        # 缓存目录不可写 / 不是目录:放弃缓存(下次重读全文),核查本身继续
        print(f"note: pdf text cache disabled ({type(exc).__name__}: {exc})", file=sys.stderr)
    return txt


# ============================================================
# 论文正文检测器(sweep 3 用:论文仅此一值时整列下填)
# ============================================================

TECT_RE = re.compile(
    r"(?<![\wA-Za-z])([A-Z][A-Za-z\-]{2,30}(?:\s+[A-Z][a-z\-]{2,20})?)\s+"
    r"(Terrane|Belt|Nappe|Block|Suture Zone|Arc)(?![\w])"
)
STATE_EN_RE = re.compile(
    r"(?<![\wA-Za-z])([A-Z][a-z\-]{2,20}(?:\s+[A-Z][a-z\-]{2,20})?)\s+"
    r"(?:Province|Prefecture|Pref\.|County|Region|州|省)(?![\w])"
)
STATE_ZH_RE = re.compile(r"([\u4e00-\u9fff]{2,7}(?:省|县|自治区|自治州))")


def detect_tectonic(txt):
    """正文构造带/地体名候选(全部出现值)。"""
    out = []
    for m in TECT_RE.finditer(txt):
        name = f"{m.group(1)} {m.group(2)}"
        if len(name) <= 60:
            out.append(name)
    return out


def detect_state(txt):
    """正文省级地名候选。"""
    out = [m.group(1) for m in STATE_EN_RE.finditer(txt)]
    out += STATE_ZH_RE.findall(txt)
    return out


def detect_coords(txt):
    """正文坐标候选 [(lat, lon)]。复用 src/rlpe/geo_coords.py 的解析器。

    2026-11-24 之前这里维护着第三份坐标正则:不认三位数的十进制经度
    (120.5°E —— 中国、日本全在 100°E 以东),也不认 W0-6 已修过的 OCR
    分符(¢、反引号)。沉积时的古纬度(is_paleo)不是产地坐标,不返回。
    """
    from rlpe.geo_coords import parse_all_coordinates

    out: list[tuple[float, float]] = []
    for c in parse_all_coordinates(txt or ""):
        if c.is_paleo:
            continue
        pair = (round(c.latitude, 6), round(c.longitude, 6))
        if pair not in out:
            out.append(pair)
        if len(out) >= 8:
            break
    return out


build_extra()
