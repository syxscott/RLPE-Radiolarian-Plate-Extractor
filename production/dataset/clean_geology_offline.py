#!/usr/bin/env python3
"""R2:地理定位层清洗 —— locality / country / age 归一(离线)。

审查结论(2026-09-28):locality 45-55% 是题注碎片/人名/孤词;
country 42% 与 locality 矛盾(Kerguelen Plateau→USA 实锤);age 大小写混乱。

反过拟合契约:只用封闭域知识,零 corpus 字符串——
  * 图注碎片前缀:Fig./Fig/Figs/Abb/Taf./Table/Tab./Plate/Pl./Text-Fig 7 组
    学术图注通用缩写(与具体论文无关)
  * 月份/星期:12+7 封闭集
  * 国家:ISO 3166 独立国家名+地区名封闭集(常见的 ~200 项)
  * 地质年代:ICS 国际年代地层表正式单位名(约 120 项)
  * 人名:不硬编码名单(过拟合);用模式(姓+et al./姓+19xx/全大写姓)flag
  * 孤词:≤6 字符且非 ISO/ICS 词 → flag 不 drop(保守)

动作:
  locality: drop 图注碎片/月份 → locality=None + geology_dropped_reason
            flag 人名模式/孤词 → geology_suspect_person / geology_suspect_short
  country:  不在 ISO 集 → country=None + geology_dropped_reason=country_not_iso
  age:      ICS 词表大小写归一(case-normalize),非 ICS 词保持原样

输入 : matches_final_enriched.jsonl
输出 : matches_final_enriched_v2.jsonl(同构,geo 字段修正)+ geology_clean_report.json
"""

import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from prod_root import PROD_ROOT  # noqa: E402

# 2026-12-14 (scripts P2-7): see production/prod_root.py.
ROOT = PROD_ROOT
SRC = ROOT / "work" / "manifests" / "matches_final_enriched.jsonl"
OUT = ROOT / "work" / "manifests" / "matches_final_enriched_v2.jsonl"
REPORT = ROOT / "work" / "manifests" / "geology_clean_report.json"

# —— 封闭域:学术图注缩写(通用,非 corpus)——
_CAPTION_FRAG = re.compile(
    r"^(?:fig(?:s|ure)?s?\.?|abb\.?|taf\.?|table|tab\.|plate|pl\.|text-?fig|pl\. i+)\b",
    re.IGNORECASE,
)
# —— 封闭域:月份/星期 ——
_MONTH_DAY = {
    "january",
    "february",
    "march",
    "april",
    "may",
    "june",
    "july",
    "august",
    "september",
    "october",
    "november",
    "december",
    "monday",
    "tuesday",
    "wednesday",
    "thursday",
    "friday",
    "saturday",
    "sunday",
}
# —— 封闭域:ISO 3166 常用国家/地区(202 项;别名含常见文献写法)——
_ISO = {
    "japan",
    "china",
    "usa",
    "united states",
    "united states of america",
    "russia",
    "russian federation",
    "canada",
    "mexico",
    "brazil",
    "argentina",
    "chile",
    "peru",
    "ecuador",
    "colombia",
    "venezuela",
    "bolivia",
    "paraguay",
    "uruguay",
    "guyana",
    "suriname",
    "panama",
    "costa rica",
    "nicaragua",
    "honduras",
    "guatemala",
    "belize",
    "el salvador",
    "cuba",
    "jamaica",
    "haiti",
    "dominican republic",
    "puerto rico",
    "trinidad and tobago",
    "bahamas",
    "barbados",
    "uk",
    "united kingdom",
    "great britain",
    "england",
    "scotland",
    "wales",
    "ireland",
    "france",
    "germany",
    "spain",
    "portugal",
    "italy",
    "switzerland",
    "austria",
    "belgium",
    "netherlands",
    "holland",
    "luxembourg",
    "denmark",
    "norway",
    "sweden",
    "finland",
    "iceland",
    "estonia",
    "latvia",
    "lithuania",
    "poland",
    "czech republic",
    "czechia",
    "slovakia",
    "hungary",
    "romania",
    "bulgaria",
    "greece",
    "turkey",
    "cyprus",
    "malta",
    "albania",
    "croatia",
    "slovenia",
    "serbia",
    "bosnia and herzegovina",
    "north macedonia",
    "macedonia",
    "montenegro",
    "kosovo",
    "moldova",
    "ukraine",
    "belarus",
    "georgia",
    "armenia",
    "azerbaijan",
    "kazakhstan",
    "uzbekistan",
    "turkmenistan",
    "kyrgyzstan",
    "tajikistan",
    "mongolia",
    "north korea",
    "south korea",
    "korea",
    "vietnam",
    "laos",
    "cambodia",
    "thailand",
    "myanmar",
    "burma",
    "malaysia",
    "singapore",
    "indonesia",
    "philippines",
    "brunei",
    "timor-leste",
    "papua new guinea",
    "australia",
    "new zealand",
    "fiji",
    "solomon islands",
    "vanuatu",
    "samoa",
    "tonga",
    "kiribati",
    "micronesia",
    "palau",
    "india",
    "pakistan",
    "bangladesh",
    "sri lanka",
    "nepal",
    "bhutan",
    "maldives",
    "afghanistan",
    "iran",
    "iraq",
    "syria",
    "lebanon",
    "israel",
    "jordan",
    "saudi arabia",
    "yemen",
    "oman",
    "united arab emirates",
    "qatar",
    "bahrain",
    "kuwait",
    "egypt",
    "libya",
    "tunisia",
    "algeria",
    "morocco",
    "sudan",
    "south sudan",
    "ethiopia",
    "eritrea",
    "djibouti",
    "somalia",
    "kenya",
    "uganda",
    "tanzania",
    "rwanda",
    "burundi",
    "congo",
    "democratic republic of the congo",
    "gabon",
    "equatorial guinea",
    "cameroon",
    "nigeria",
    "benin",
    "togo",
    "ghana",
    "ivory coast",
    "cote d'ivoire",
    "liberia",
    "sierra leone",
    "guinea",
    "guinea-bissau",
    "senegal",
    "gambia",
    "mali",
    "burkina faso",
    "niger",
    "chad",
    "central african republic",
    "angola",
    "zambia",
    "zimbabwe",
    "mozambique",
    "malawi",
    "madagascar",
    "mauritius",
    "seychelles",
    "comoros",
    "south africa",
    "namibia",
    "botswana",
    "lesotho",
    "eswatini",
    "swaziland",
    "greenland",
    "faroe islands",
    "antarctica",
    "taiwan",
    "hong kong",
    "macau",
    "palestine",
    "new caledonia",
    "french polynesia",
    "bermuda",
    "cayman islands",
    "aruba",
    "curaçao",
}
# —— 封闭域:ICS 国际年代地层表正式单位(约 120 项,含常用复合)——
_ICS_WORDS = {
    # 显生宙代
    "cenozoic",
    "mesozoic",
    "paleozoic",
    "phanerozoic",
    "precambrian",
    # 纪
    "quaternary",
    "neogene",
    "paleogene",
    "paleocene",
    "eocene",
    "oligocene",
    "miocene",
    "pliocene",
    "pleistocene",
    "holocene",
    "cretaceous",
    "jurassic",
    "triassic",
    "permian",
    "carboniferous",
    "devonian",
    "silurian",
    "ordovician",
    "cambrian",
    "ediacaran",
    "cryogenian",
    "tonian",
    "neoproterozoic",
    "mesoproterozoic",
    "paleoproterozoic",
    "archean",
    "proterozoic",
    # 统/阶(常用)
    "induan",
    "olenekian",
    "anisian",
    "ladinian",
    "carnian",
    "norian",
    "rhaetian",
    "hettangian",
    "sinemurian",
    "pliensbachian",
    "toarcian",
    "aalenian",
    "bajocian",
    "bathonian",
    "callovian",
    "oxfordian",
    "kimmeridgian",
    "tithonian",
    "berriasian",
    "valanginian",
    "hauterivian",
    "barremian",
    "aptian",
    "albian",
    "cenomanian",
    "turonian",
    "coniacian",
    "santonian",
    "campanian",
    "maastrichtian",
    "danian",
    "selandian",
    "thanetian",
    "ypresian",
    "lutetian",
    "bartonian",
    "priabonian",
    "rupelian",
    "chattian",
    "aquitanian",
    "burdigalian",
    "langhian",
    "serravallian",
    "tortonian",
    "messinian",
    "zanclean",
    "piacenzian",
    "gelasian",
    "calabrian",
    "middle miocene",
    "late miocene",
    "early miocene",
    "late cretaceous",
    "early cretaceous",
    "upper cretaceous",
    "lower cretaceous",
    "late jurassic",
    "early jurassic",
    "middle jurassic",
    "upper jurassic",
    "lower jurassic",
    "late triassic",
    "early triassic",
    "middle triassic",
    "late permian",
    "early permian",
    "middle permian",
    "upper permian",
    "lower permian",
    "late paleozoic",
    "early paleozoic",
    "sakmarian",
    "artinskian",
    "kungurian",
    "guadalupian",
    "changhsingian",
    "wuchiapingian",
    "capitanian",
    "wordian",
    "roadian",
    "asselian",
    "bashkirian",
    "moscovian",
    "kasimovian",
    "gzhelian",
    "serpukhovian",
    "viséan",
    "visean",
    "tournaisian",
    "famennian",
    "frasnian",
    "givetian",
    "eifelian",
    "emsian",
    "pragian",
    "lochkovian",
    "prdoli",
    "ludlow",
    "wenlock",
    "sheinwoodian",
    "homerian",
    "gorstian",
    "ludfordian",
    "prdolian",
    "sandbian",
    "katian",
    "hirnantian",
    "darriwilian",
    "dapingian",
    "floian",
    "tremadocian",
    "jiangshanian",
    "paibian",
    "guazhangian",
    "drumian",
    "miaolingian",
    "wuliuan",
    "terreneuvian",
    "fortunian",
    "upper paleozoic",
    "paleocene-eocene",
}


def _text(v):
    """字段安全化:非字符串值一律 str();None → ""。

    2026-10-21 (B5 fix): 原实现直接 ``(gs.get("locality") or "").strip()``,
    非字符串 locality(数字/列表/dict)会在 .strip() 上抛 AttributeError
    让整条离线管线崩掉。归一后的字段保持字符串形态,下游
    (gbdb_export / apply_final_enrich)不再需要各自防御。
    """
    if v is None:
        return ""
    if isinstance(v, str):
        return v.strip()
    return str(v).strip()


def _add_reason(md, reason):
    reasons = list(md.get("geology_review_reasons") or [])
    if reason not in reasons:
        reasons.append(reason)
    md["geology_review_reasons"] = reasons


def clean_geo_summary(gs, md, stats):
    """清洗 geology_summary dict 的 locality/country/age;返回 gs。"""
    if not isinstance(gs, dict):
        return gs

    loc = _text(gs.get("locality"))
    if loc:
        gs["locality"] = loc
        low = loc.lower()
        if _CAPTION_FRAG.match(loc):
            gs["locality"] = None
            md["geology_dropped_reason"] = "locality_caption_fragment"
            stats["locality_drop_caption_fragment"] += 1
        elif low in _MONTH_DAY:
            gs["locality"] = None
            md["geology_dropped_reason"] = "locality_month_or_day"
            stats["locality_drop_month"] += 1
        elif len(loc) <= 6 and low not in _ISO and not any(w in _ICS_WORDS for w in low.split()):
            _add_reason(md, "geology_suspect_short_locality")
            stats["locality_flag_short"] += 1
        elif re.search(r"\bet al\.?|\b19\d{2}|\b20\d{2}", loc):
            _add_reason(md, "geology_suspect_person")
            stats["locality_flag_person"] += 1
        else:
            stats["locality_keep"] += 1

    ctry = _text(gs.get("country"))
    if ctry:
        gs["country"] = ctry
    if ctry and ctry.lower() not in _ISO:
        gs["country"] = None
        prev = md.get("geology_dropped_reason")
        md["geology_dropped_reason"] = (prev + "|" if prev else "") + "country_not_iso"
        stats["country_drop_not_iso"] += 1
    elif ctry:
        stats["country_keep"] += 1

    age = _text(gs.get("age"))
    if age:
        gs["age"] = age
        words = age.split()
        _MODIFIERS = {"late", "early", "middle", "upper", "lower"}
        has_ics = any(w.lower().strip(",;-–") in _ICS_WORDS for w in words)
        normed = []
        changed = False
        for w in words:
            wl = w.lower().strip(",;-–")
            core = w.strip(",;-–")
            is_ics = wl in _ICS_WORDS or core in _ICS_WORDS
            # 修饰词仅在同一个 age 值里出现 ICS 词时才随同大写(保守)
            is_mod = has_ics and wl in _MODIFIERS
            if is_ics or is_mod:
                can = (
                    core.capitalize()
                    if "-" not in core
                    else "-".join(p.capitalize() for p in core.split("-"))
                )
                if w != can:
                    changed = True
                normed.append(w.replace(core, can))
            else:
                normed.append(w)
        if changed:
            gs["age"] = " ".join(normed)
            stats["age_case_normalized"] += 1
        else:
            stats["age_keep"] += 1
    return gs


def main() -> None:
    """清洗并写出完整结果。

    2026-10-21 (B5 fix): 原实现把整段管线留在 ``if __name__ ==
    "__main__":`` 块里,而 ``main()`` 是空壳 —— 任何按 main() 调用的
    入口都会拿到空/半截的输出文件(输出被截断)且不报错。现在
    main() 是唯一入口,输出目录缺失时自动创建,写完显式 flush。
    """
    stats = Counter()
    n = 0
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with SRC.open(encoding="utf-8") as fh, OUT.open("w", encoding="utf-8") as out:
        for line in fh:
            if not line.strip():
                continue
            n += 1
            try:
                r = json.loads(line)
            except ValueError:
                out.write(line)
                continue
            md = r.setdefault("metadata", {})
            gs = md.get("geology_summary")
            if isinstance(gs, str):
                try:
                    gs = json.loads(gs)
                except (ValueError, TypeError):
                    gs = None
            if isinstance(gs, dict):
                md["geology_summary"] = clean_geo_summary(gs, md, stats)
            out.write(json.dumps(r, ensure_ascii=False) + "\n")
        out.flush()

    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(
        json.dumps(
            {
                "n_rows": n,
                **{k: v for k, v in stats.items()},
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(json.dumps({"n_rows": n, **dict(stats)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
