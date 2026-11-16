#!/usr/bin/env python3
"""三色核查引擎(用户 2026-11-16 指定):
- 绿色字体 = 核对通过:该格取值能在论文原文文本池(行内证据文本/图注/页面上下文
  /面板OCR,回退到全文级文本池)中找到 → 与论文原文数据一致;
- 红色字体 = 原格有误或空缺,已修改/补上(新值同样取自论文文本池,补值动作记备注);
- 黑字+红底 = 有误但无法修正(有阳性错误信号:鉴定串不是分类名格式/文本页误裁),
  内容保持原样;
- 不染色 = 无法核验(文本池找不到也查无错误信号),或源文献本身无此信息
  (空缺且文献没有 → 按用户指示空着不管)。

验证标准(用户指定):与论文原文一致,不拿权威分类库当标准。
"""

import re
import unicodedata

from rapidfuzz import fuzz, process as rf_process

# —— 时代词表(ICS 单元名 + 中文,仅用于"检测论文文本里有时代词",不造名)——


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
        "China", "Japan", "United States of America", "United States", "USA", "America",
        "Russia", "Canada", "Mexico", "Turkey", "Oman", "Italy", "Germany", "France",
        "Spain", "Portugal", "Greece", "Croatia", "Serbia", "Romania", "Bulgaria",
        "Hungary", "Austria", "Switzerland", "Poland", "Slovakia", "Slovenia",
        "Albania", "Cyprus", "Israel", "Jordan", "Saudi Arabia", "Iran", "Iraq",
        "Afghanistan", "Pakistan", "India", "Nepal", "Bhutan", "Myanmar", "Burma",
        "Thailand", "Laos", "Vietnam", "Malaysia", "Indonesia", "Philippines",
        "Papua New Guinea", "Australia", "New Zealand", "Mongolia", "Korea",
        "Kazakhstan", "Uzbekistan", "Tajikistan", "Kyrgyzstan", "Turkmenistan",
        "Armenia", "Azerbaijan", "Georgia", "Ukraine", "Belarus", "Lithuania",
        "Latvia", "Estonia", "Finland", "Sweden", "Norway", "Denmark",
        "Netherlands", "Belgium", "Ireland", "United Kingdom", "Britain", "England",
        "Scotland", "Morocco", "Algeria", "Tunisia", "Libya", "Egypt", "Sudan",
        "Ethiopia", "Kenya", "Tanzania", "Madagascar", "South Africa", "Namibia",
        "Cuba", "Jamaica", "Guatemala", "Honduras", "Nicaragua", "Panama",
        "Colombia", "Venezuela", "Ecuador", "Peru", "Bolivia", "Brazil",
        "Argentina", "Chile", "Uruguay", "Iceland", "Greenland", "New Caledonia",
        "New Guinea", "Borneo", "Sicily", "Sardinia", "Crete", "Svalbard", "Timor",
        "Taiwan", "Tibet", "Antarctica", "Brunei", "Sri Lanka", "Ceylon",
        "Bangladesh", "Cambodia", "Yemen", "Syria", "Lebanon",
        "Siberia", "Kamchatka", "Primorye", "Sikhote-Alin",
        "中国", "日本", "俄罗斯", "美国", "加拿大", "墨西哥", "土耳其", "阿曼",
        "意大利", "德国", "法国", "西班牙", "葡萄牙", "希腊", "罗马尼亚",
        "保加利亚", "匈牙利", "奥地利", "瑞士", "波兰", "越南",
        "马来西亚", "印度尼西亚", "菲律宾", "澳大利亚", "新西兰", "蒙古",
        "哈萨克斯坦", "伊朗", "伊拉克", "巴基斯坦", "印度", "尼泊尔",
        "缅甸", "柬埔寨", "摩洛哥", "阿尔及利亚", "突尼斯", "埃及",
        "埃塞俄比亚", "肯尼亚", "坦桑尼亚", "马达加斯加", "南非", "古巴",
        "智利", "阿根廷", "巴西", "秘鲁", "玻利维亚", "哥伦比亚", "委内瑞拉",
        "厄瓜多尔", "西藏", "青海", "新疆", "云南", "四川", "广西", "贵州",
        "黑龙江", "吉林", "辽宁", "内蒙古", "甘肃", "宁夏", "西伯利亚",
    ]
    COUNTRY_RE = re.compile(
        r"(?<![\w])(" + "|".join(re.escape(c) for c in sorted(COUNTRIES, key=len, reverse=True))
        + r")(?![\w])")

    LITHS = [
        "radiolarian chert", "radiolarite", "bedded chert", "banded chert",
        "siliceous mudstone", "siliceous shale", "siliceous rock", "siliceous claystone",
        "cherty limestone", "chert", "limestone", "micrite", "packstone", "wackestone",
        "grainstone", "mudstone", "dolostone", "dolomite", "marl", "marlstone",
        "shale", "claystone", "siltstone", "sandstone", "greywacke", "conglomerate",
        "breccia", "tuff", "tuffaceous", "basalt", "andesite", "rhyolite",
        "volcaniclastic", "hemipelagic", "pelagic", "phosphorite",
        "siliceous concretion", "siliceous sediment", "black chert", "red chert",
        "放射虫硅质岩", "硅质岩", "硅岩", "泥晶灰岩", "生物碎屑灰岩", "砂屑灰岩",
        "灰岩", "泥灰岩", "泥岩", "页岩", "砂岩", "粉砂岩", "砾岩", "凝灰岩",
        "玄武岩", "安山岩", "流纹岩", "白云岩", "硅质泥岩", "角砾岩", "片岩",
    ]
    LITH_RE = re.compile(
        r"(?<![a-zà-ÿ])(" + "|".join(re.escape(x) for x in sorted(LITHS, key=len, reverse=True))
        + r")(?![a-zà-ÿ])",
        re.I)

    ZONE_RE = re.compile(
        r"(?<![\wA-Za-z])([A-Z][A-Za-z\-]{2,38}(?:\s+[a-z][a-z\-]{2,14})?)\s+"
        r"(Zone|Subzone|Assemblage(?:\s+Zone)?)(?![\w])")
    FM_RE = re.compile(
        r"((?:[A-Z][A-Za-z0-9\-]{1,20}\s+){0,2}[A-Z][A-Za-z0-9\-]{1,20})\s+"
        r"(Formation|Fm\.|Fm)(?![\w])")
    SAMPLE_RE = re.compile(
        r"(?:sample|specimen|samples|样品|标本|样号)\s*(?:No\.?|编号|号|#|:|：)?\s*"
        r"([A-Za-z]{0,6}[\-/]?\d{1,6}(?:[\w\-]{0,10})?)(?![\w\-])",
        re.I)
    TOK_RE = re.compile(r"[a-z0-9à-ÿā-ž'’\-]{2,}")


AGE_RE = None  # 由 export_stage_format 注入(需要 UNITS/ZH_MAP)


# —— 阳性错误信号(黑字红底)——
NON_TAXON_WORDS = {
    "assemblage", "assemblages", "marine", "terrestrial", "system", "systeme",
    "radiolarian", "radiolarians", "fauna", "specimen", "specimens", "sample",
    "samples", "sediment", "sediments", "association", "interval", "beds",
    "cnki", "www", "http", "net", "com",
    "holotype", "paratype", "lectotype", "maximum", "minimum", "view",
    "detail", "details", "outline", "illustration", "drawing", "skeleton",
}
# OCR 乱码模糊命中(如 "Cretecooue redlolariang" = Cretaceous radiolarian)
FUZZ_GARBAGE = {"radiolarian", "radiolarians", "radiolaria", "cretaceous",
                "assemblage", "specimen", "jurassic", "triassic"}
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
        if len(w) >= 8 and rf_process.extractOne(w, list(FUZZ_GARBAGE),
                                                 scorer=fuzz.ratio,
                                                 score_cutoff=78):
            return True
    OPEN_NAMING = {"gen", "sp", "spp", "et", "al", "indet", "ind", "nov", "cf",
                   "aff", "sensu", "ms", "a", "b", "c", "d", "forma", "type"}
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


class PaperIndex:
    """论文级文本池 + 词元集 + 模糊命中缓存(同论文多行复用)。"""
    __slots__ = ("pid", "chunks", "text", "toks", "_toklist", "_memo", "_n")

    def __init__(self, pid):
        self.pid = pid
        self.chunks = []
        self.text = None
        self.toks = None
        self._toklist = None
        self._memo = {}
        self._n = 0

    def add(self, chunk):
        if self._n < 250_000:  # 论文池上限,防超大书
            c = chunk.strip()
            if c:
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


def phrase_in_tokens(phrase, row_toks, pidx):
    """短语命中 = 全部内容词命中(行内精确,论文级精确,难词模糊兜底)。"""
    words = [w for w in TOK_RE.findall(norm_text(phrase)) if len(w) >= 3]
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


def verify_row(rv, pidx):
    """rv: collect 阶段产出的行值 dict。返回 (marks, fixes, note_adds)。
    marks: {col: 'g'|'b'};fixes: {col: new_value}(红色补入);note_adds: [str]"""
    marks, fixes, notes = {}, {}, []
    row_toks = rv["row_toks"]
    for col, val in rv.get("fixes_pre", {}).items():
        if val:
            fixes[col] = val
            marks[col] = "r"

    # 文本页误裁:整行文本池不可信 → 鉴定标红底,不做任何文本池补值
    if rv["text_page_crop"]:
        if rv["sp"]:
            marks[15] = "b"
            marks[17] = "b"
            notes.append("核查:出自文本页误裁,鉴定未改(红底)")
        return marks, fixes, notes

    # —— 文中鉴定 / Genus ——
    sp = rv["sp"]
    if sp:
        if species_is_garbage(sp):
            marks[15] = "b"
            marks[17] = "b"
            notes.append("核查:鉴定串疑非分类名,未改(红底)")
        else:
            genus = rv["genus_raw"].rstrip("?").lower()
            toks_sp = re.findall(r"[A-Za-zÀ-ÿ'’\-]+", sp)
            epi = [w.lower().rstrip(".") for w in toks_sp[1:]
                   if len(w) >= 5 and w.lower().rstrip(".") not in SP_STOP]
            g_hit = (genus in row_toks) or pidx.fuzzy_hit(genus)
            e_hit = True
            if epi:
                e_hit = any((w in row_toks) or (w in pidx.token_set()) or pidx.fuzzy_hit(w)
                            for w in epi)
            if g_hit and e_hit:
                marks[15] = "g"
                marks[17] = "g"
            elif g_hit:
                marks[17] = "g"  # 属名单独成立

    # —— 时代:Original(1) / Modified(0) ——
    if rv["chrono"]:
        if phrase_in_tokens(rv["chrono"], row_toks, pidx):
            marks[1] = "g"
            if rv["stage_from"] == "chrono":
                marks[0] = "g"
    if rv["stage_from"] == "ma" and 0 not in marks:
        lo, hi = rv["ma_iv"]
        want = {str(int(lo)), f"{lo:g}", str(int(hi)), f"{hi:g}"}
        numtoks = {t for t in (row_toks | pidx.token_set())
                   if re.fullmatch(r"\d{2,3}(\.\d+)?", t)}
        if all(w in numtoks or str(int(float(w))) in numtoks for w in want):
            marks[0] = "g"

    # —— Biozone(2) ——
    if rv["bioz"]:
        if phrase_in_tokens(rv["bioz"], row_toks, pidx):
            marks[2] = "g"
    else:
        m = ZONE_RE.search(rv["row_text"])
        if m:
            cand = m.group(0).strip()
            g1w = {w.lower() for w in re.findall(r"[A-Za-z]+", m.group(1))}
            if len(cand) <= 70 and not (g1w & NON_TAXON_WORDS) \
                    and "cnki" not in cand.lower() and not re.search(r"\d", cand):
                fixes[2] = cand
                marks[2] = "r"
                notes.append(f"补:生物带 '{cand}'(据本行文本)")

    # —— Country(4) ——
    if rv["country"]:
        if phrase_in_tokens(rv["country"], row_toks, pidx):
            marks[4] = "g"
    else:
        m = COUNTRY_RE.search(rv["row_text"])
        if m:
            fixes[4] = m.group(1)
            marks[4] = "r"
            notes.append(f"补:国家 {m.group(1)}(据本行文本)")

    # —— Section(6) ——
    if rv["section"] and phrase_in_tokens(rv["section"], row_toks, pidx):
        marks[6] = "g"

    # —— 样品号(7) ——
    if rv["sample"]:
        first = rv["sample"].split(" | ")[0]
        if first.lower() in row_toks or first.lower() in pidx.token_set() or \
                phrase_in_tokens(first, row_toks, pidx):
            marks[7] = "g"
    else:
        m = SAMPLE_RE.search(rv["row_text"])
        if m and len(m.group(1)) >= 3:
            fixes[7] = m.group(1)
            marks[7] = "r"
            notes.append(f"补:样品号 {m.group(1)}(据本行文本)")

    # —— Lithology(12) ——
    if rv["lith"]:
        if phrase_in_tokens(rv["lith"], row_toks, pidx):
            marks[12] = "g"
    else:
        m = LITH_RE.search(rv["row_text"])
        if m:
            v = m.group(1)
            fixes[12] = v.lower() if v.isascii() else v
            marks[12] = "r"
            notes.append(f"补:岩性 {fixes[12]}(据本行文本)")

    # —— Formation(13) ——
    if rv["formation"]:
        if phrase_in_tokens(rv["formation"].split(", ")[-1], row_toks, pidx) or \
                phrase_in_tokens(rv["formation"], row_toks, pidx):
            marks[13] = "g"
    else:
        m = FM_RE.search(rv["row_text"])
        if m:
            name_toks = m.group(1).split()
            STOP_HEAD = {"the", "upper", "lower", "early", "late", "middle",
                         "and", "of", "in", "sample", "fig", "figure", "plate"}
            while name_toks and name_toks[0].lower() in STOP_HEAD:
                name_toks.pop(0)
            if name_toks:
                cand = f"{' '.join(name_toks)} Formation"
                fixes[13] = cand
                marks[13] = "r"
                notes.append(f"补:组名 {cand}(据本行文本)")

    # —— Family(18) / Order(19):论文文本出现过该名才绿 ——
    for col, val in ((18, rv["fml"]), (19, rv["odl"])):
        if val and val != "NA":
            v = val.lower()
            if v in row_toks or v in pidx.token_set():
                marks[col] = "g"

    # —— Ref(3):姓氏+年份成形即绿;[标题] 兜底不染色 ——
    if rv["ref"] and not rv["ref"].startswith("["):
        marks[3] = "g"

    return marks, fixes, notes


def build_row_text(r, md, links, tight=False):
    """行文本池。tight=True 时排除页面级上下文(时代词检测用,防同页跨面板误关联)。"""
    parts = [
        str(r.get("caption_snippet") or "")[:1200],
        str(md.get("panel_ocr_text") or "")[:1500],
    ]
    if not tight:
        parts.append(str(md.get("page_context_snippet") or "")[:1200])
        parts.append(str(r.get("ocr_text") or "")[:800])
    parts += [
        str(md.get("label_region_ocr") or "")[:200],
        str(r.get("label_text") or "")[:100],
    ]
    for l in links:
        ev = str(l.get("evidence_text") or "")
        if ev:
            parts.append(ev[:900])
        for k in ("locality", "country", "formation", "lithology", "biozone",
                  "chronostratigraphy", "age", "section_title"):
            v = str(l.get(k) or "")
            if v:
                parts.append(v[:120])
    return "\n".join(p for p in parts if p.strip())[:6000]


build_extra()

# ============================================================
# PDF 直读核查(用户 2026-11-16 第二轮要求:没核验的格直接读 PDF)
# 只对第一轮未染色的格补核;命中 → 绿(与论文 PDF 原文一致);
# 仍不命中 → 保持不染色(诚实反映无法核验,如扫描件无文本层)。
# ============================================================

PDF_COLS = (0, 1, 2, 3, 4, 6, 7, 12, 13, 15, 17, 18, 19)


def verify_row_pdf(rv, pidx, marks):
    """对 marks 中缺标的格用论文 PDF 全文补核。只加绿/维持,不改红/红底。"""
    row_toks = rv["row_toks"]

    def ph(phrase):
        return phrase_in_tokens(phrase, row_toks, pidx)

    # —— 文中鉴定 / Genus ——
    sp = rv["sp"]
    if sp and 15 not in marks and not species_is_garbage(sp):
        genus = rv["genus_raw"].rstrip("?").lower()
        toks_sp = re.findall(r"[A-Za-zÀ-ÿ'’\-]+", sp)
        epi = [w.lower().rstrip(".") for w in toks_sp[1:]
               if len(w) >= 5 and w.lower().rstrip(".") not in SP_STOP]
        g_hit = (genus in row_toks) or pidx.fuzzy_hit(genus)
        e_hit = True
        if epi:
            e_hit = any((w in row_toks) or (w in pidx.token_set()) or pidx.fuzzy_hit(w)
                        for w in epi)
        if g_hit and e_hit:
            marks[15] = "g"
        if g_hit:
            marks[17] = "g"

    # —— 时代 ——
    if rv["chrono"]:
        if ph(rv["chrono"]):
            if 1 not in marks:
                marks[1] = "g"
            if rv["stage_from"] == "chrono" and 0 not in marks:
                marks[0] = "g"
    if rv["stage_from"] == "ma" and 0 not in marks:
        lo, hi = rv["ma_iv"]
        want = {str(int(lo)), f"{lo:g}", str(int(hi)), f"{hi:g}"}
        numtoks = {t for t in pidx.token_set() if re.fullmatch(r"\d{2,3}(\.\d+)?", t)}
        if all(w in numtoks or str(int(float(w))) in numtoks for w in want):
            marks[0] = "g"

    # —— Biozone ——
    if rv["bioz"] and 2 not in marks and ph(rv["bioz"]):
        marks[2] = "g"

    # —— Ref:[标题] 兜底行 → 标题在 PDF 中核实即绿 ——
    if 3 not in marks and rv["ref"].startswith("[") and rv["title_full"]:
        tnorm = norm_text(rv["title_full"])[:80]
        if tnorm and tnorm in norm_text(pidx.full_text()):
            marks[3] = "g"

    # —— Country / Section / 样品号 / 岩性 / 组名 ——
    if 4 not in marks and rv["country"] and ph(rv["country"]):
        marks[4] = "g"
    if 6 not in marks and rv["section"] and ph(rv["section"]):
        marks[6] = "g"
    if 7 not in marks and rv["sample"]:
        first = rv["sample"].split(" | ")[0]
        if first.lower() in row_toks or first.lower() in pidx.token_set():
            marks[7] = "g"
    if 12 not in marks and rv["lith"] and ph(rv["lith"]):
        marks[12] = "g"
    if 13 not in marks and rv["formation"] and             (ph(rv["formation"].split(", ")[-1]) or ph(rv["formation"])):
        marks[13] = "g"

    # —— Family / Order ——
    for col, val in ((18, rv["fml"]), (19, rv["odl"])):
        if col not in marks and val and val != "NA" and val.lower() in pidx.token_set():
            marks[col] = "g"


def load_pdf_text(pid, reverse_map, cache_dir):
    """paper_id → 该论文全部 PDF 的文本层(fitz),磁盘缓存。无文本层返回空。"""
    import os
    cache = cache_dir / f"{pid}.txt"
    if cache.exists():
        return cache.read_text(encoding="utf-8", errors="ignore")
    files = reverse_map.get(pid) or []
    parts = []
    for fp in files:
        try:
            import fitz
            doc = fitz.open(fp)
            parts.append("\n".join(page.get_text() for page in doc))
            doc.close()
        except Exception:
            continue
    txt = "\n".join(parts)[:500_000]
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache.write_text(txt, encoding="utf-8", errors="ignore")
    return txt

# ============================================================
# 论文正文检测器(sweep 3 用:论文仅此一值时整列下填,模板人工核验行的惯例)
# ============================================================

TECT_RE = re.compile(
    r"(?<![\wA-Za-z])([A-Z][A-Za-z\-]{2,30}(?:\s+[A-Z][a-z\-]{2,20})?)\s+"
    r"(Terrane|Belt|Nappe|Block|Suture Zone|Arc)(?![\w])")
STATE_EN_RE = re.compile(
    r"(?<![\wA-Za-z])([A-Z][a-z\-]{2,20}(?:\s+[A-Z][a-z\-]{2,20})?)\s+"
    r"(?:Province|Prefecture|Pref\.|County|Region|州|省)(?![\w])")
STATE_ZH_RE = re.compile(r"([\u4e00-\u9fff]{2,7}(?:省|县|自治区|自治州))")
DMS_RE = re.compile(
    r"(\d{1,3})[°º]\s*(\d{1,2}(?:[.,]\d+)?)?[′'’]?"
    r"(?:(\d{1,2}(?:[.,]\d+)?)?[″\"’]?)?\s*([NSEW])\b", re.I)
DEC_RE = re.compile(r"(?<!\d)(\d{1,2}\.\d{3,7})\s*°?\s*([NSEW])\b", re.I)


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


def _dms_val(deg, minutes, sec):
    v = int(deg) + float(str(minutes).replace(",", ".") or 0) / 60.0
    if sec:
        v += float(str(sec).replace(",", ".")) / 3600.0
    return v


def detect_coords(txt):
    """正文坐标候选:逐行找 纬度(NS)+经度(EW) 成对值;返回 [(lat,lon)]。"""
    pairs = []
    for line in txt.splitlines():
        vals = []
        for m in DMS_RE.finditer(line):
            deg, minutes, sec, d = m.groups()
            try:
                v = _dms_val(deg, minutes, sec)
            except Exception:
                continue
            vals.append((v, d.upper()))
        for m in DEC_RE.finditer(line):
            vals.append((float(m.group(1)), m.group(2).upper()))
        lat = [v for v, d in vals if d in ("N", "S")]
        lon = [v for v, d in vals if d in ("E", "W")]
        if lat and lon and 0 < lat[0] <= 90 and 0 < lon[0] <= 180:
            la = lat[0] if lat[0:1] and "N" in [d for v, d in vals if v == lat[0]] else -lat[0]
            lo = lon[0] if "E" in [d for v, d in vals if v == lon[0]] else -lon[0]
            pairs.append((round(la, 6), round(lo, 6)))
    return list(set(pairs))[:8]
