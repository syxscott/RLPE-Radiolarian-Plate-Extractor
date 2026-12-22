"""Shared paths, workbook schema, and chronostratigraphic lookup data."""

import json
import os
import re
from pathlib import Path

import verify_stage_format as VF

PROD = Path(__file__).resolve().parents[1]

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
