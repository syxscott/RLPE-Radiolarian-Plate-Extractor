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


Compatibility facade
====================
Implementation lives in _stage_format; this module keeps the historical
import surface and mutable path/band defaults used by callers and tests.

Source-level regression contracts implemented by _stage_format.writer and
_stage_format.serialization remain documented here for legacy source guards::

    _part_path = OUT.with_name(OUT.name + ".part")
    wb = xlsxwriter.Workbook(
        _part_path,
        {"constant_memory": False, "strings_to_formulas": False, "strings_to_urls": False},
    )
    os.replace(_part_path, OUT)
    marks_part = Path(str(marks_path) + ".part")
    os.replace(marks_part, marks_path)
    if ci in (8, 9, 10, 11) and isinstance(v, (int, float)) and not isinstance(v, bool):
"""

import argparse
import json
import os  # noqa: F401
import re  # noqa: F401
import sqlite3
import sys
from collections import Counter, OrderedDict, defaultdict  # noqa: F401
from pathlib import Path

import xlsxwriter  # noqa: F401

PROD = Path(__file__).resolve().parent
sys.path.insert(0, str(PROD))
import verify_stage_format as VF  # noqa: E402
from _stage_format import mapping as _mapping  # noqa: E402
from _stage_format import writer as _writer  # noqa: E402
from _stage_format.constants import (  # noqa: E402,F401
    _EXPORT_ROOT,
    _PROD_ROOT,
    _SAME_METHOD_RE,
    AGE_RE,
    AUTO_ACCEPT,
    BAND,
    BY_NAME,
    COL_NOTE,
    COL_SPECIES,
    EPS,
    HEADERS,
    OUT,
    PDF_CACHE,
    PDF_DIR,
    PDF_MAP,
    PREP,
    SRC,
    UNDATED,
    UNITS,
    WIDTHS,
    ZH_MAP,
)
from _stage_format.mapping import gate_note, species_from_same_method  # noqa: E402,F401
from _stage_format.validation import (  # noqa: E402,F401
    _AUTHOR_EVIDENCE_RE,
    _CONNECTORS,
    _PAREN_YEAR_RE,
    AUTHOR_STOP,
    CAPS_RE,
    PARTICLES,
    QUAL_NAME_RE,
    QUAL_WORDS,
    SUR_RE,
    YEAR_RE,
    best_link,
    fnum,
    gs_of,
    join_links,
    links_of,
    ma_interval,
    qual_stage_display,
    ref_str,
    s,
    stage_from_ma,
    stage_from_text,
    strip_author_name,
    surname_of,
)


def collect_rows(mapping, lineage, papers, stats, stage_src):
    """Compatibility entry point bound to this facade's mutable defaults."""
    return _mapping.collect_rows(
        mapping,
        lineage,
        papers,
        stats,
        stage_src,
        src=SRC,
        band=BAND,
        auto_accept=AUTO_ACCEPT,
        vf=VF,
    )


def write_workbook(rows, papers, stats, stage_src, mapping):
    """Compatibility entry point bound to this facade's mutable defaults."""
    return _writer.write_workbook(
        rows,
        papers,
        stats,
        stage_src,
        mapping,
        out=OUT,
        src=SRC,
        pdf_map=PDF_MAP,
        pdf_dir=PDF_DIR,
        pdf_cache=PDF_CACHE,
        band=BAND,
        vf=VF,
    )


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
