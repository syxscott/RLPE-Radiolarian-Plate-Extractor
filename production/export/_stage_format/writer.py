"""Orchestrate verification, atomic workbook publication, and sidecar output."""

import json
import os
import sys
from pathlib import Path

import verify_stage_format as VF
import xlsxwriter

from . import serialization, validation
from .constants import HEADERS


def write_workbook(
    rows,
    papers,
    stats,
    stage_src,
    mapping,
    *,
    out,
    src,
    pdf_map,
    pdf_dir,
    pdf_cache,
    band,
    vf=VF,
):
    """Write the verified workbook and marks sidecar, preserving row conservation."""
    if stats.get("parse_error"):
        print(
            f"!! 源 JSONL 含 {stats['parse_error']} 条坏行，拒绝生成工作簿",
            file=sys.stderr,
        )
        return False
    sheets, ordered, vstats, filled = validation.verify_rows(
        rows,
        papers,
        stats,
        stage_src,
        mapping,
        pdf_map=pdf_map,
        pdf_dir=pdf_dir,
        pdf_cache=pdf_cache,
        vf=vf,
    )

    # 2026-12-14 audit (P0): publish atomically. xlsxwriter used to write
    # straight to out, so an interrupt inside close() (Ctrl-C, disk full,
    # OOM on a 600k-row workbook) left a truncated zip at the delivery path:
    # Excel reports "file is corrupt" and the previous good workbook is gone.
    # A sibling .part file plus os.replace is the pattern
    # src/rlpe/exporters/xlsx.py already uses.
    _part_path = out.with_name(out.name + ".part")
    wb = xlsxwriter.Workbook(
        _part_path,
        {"constant_memory": False, "strings_to_formulas": False, "strings_to_urls": False},
    )
    try:
        wb.set_doc_properties({"custom": [("数据源", src.name)]})
    except Exception:
        pass

    serialization.write_workbook_contents(
        wb,
        sheets,
        ordered,
        stats,
        stage_src,
        src_name=src.name,
        band=band,
        vf=vf,
    )
    wb.close()
    os.replace(_part_path, out)

    # —— 逐格标记侧车:颜色只有打开 Excel 才看得见,标记本身应当可机读 ——
    marks_path = Path(str(out) + ".marks.jsonl")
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
        f"出表模式 {band}) | 有种名 {stats.get('species_filled', 0)}"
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
    print(f"输出: {out}")
    print(f"逐格标记: {marks_path}")
    if total != kept:
        print("!! 行数不守恒", file=sys.stderr)
        return False
    return True
