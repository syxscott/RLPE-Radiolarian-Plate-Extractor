#!/usr/bin/env python3
"""放射虫提取数据全量导出:xlsx(每类地质数据单独列)+ image/ 文件夹(硬链接)。

- 数据源:work/manifests/matches.jsonl(运行时快照)
- image/: 对 output/panels 的图版做硬链接(零额外磁盘,不碰生产文件)
- 另存 matches_snapshot.jsonl.gz 保留全字段原始数据(xlsx 单元格 32K 上限之外的数据也不丢)

2026-09-26 (production audit P0/P1):与 export_csv.py 同步——
- 论文块 keep-last 去重(共享 export_common.load_journal_rows)
- bbox 按 [x, y, w, h] 换算角点
- _ingestion_* 存根行不进数据表
- 图版序号/物种来源/LLM模型版本 列修复取值位置
"""

import gzip
import json
import math
import os
import sys
import time
from pathlib import Path

import xlsxwriter
from export_common import (
    bbox_xyxy,
    clean_abstract_cell,
    clean_title_cell,
    is_stub_row,
    load_journal_rows,
)

SRC = (
    Path(sys.argv[1])
    if len(sys.argv) > 1
    else Path("/home/user/shenyaxuan/Radiolaria_Production/work/manifests/matches.jsonl")
)
OUT = (
    Path(sys.argv[2])
    if len(sys.argv) > 2
    else Path("/home/user/shenyaxuan/Radiolaria_Export_20260926")
)
IMG = OUT / "image"
IMG.mkdir(parents=True, exist_ok=True)

XLSX = OUT / "放射虫图版数据导出_20260926.xlsx"
SNAPSHOT = OUT / "matches_snapshot_20260926.jsonl.gz"

MAX_CELL = 32000  # xlsx 单元格上限 32767,留余量


def cell(v):
    """转字符串并处理超长(截断打标,完整内容在 jsonl 快照里)。"""
    if v is None:
        return ""
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        # 2026-10-21 (L5 collateral): NaN / ±Inf are not valid spreadsheet
        # values — Excel shows them as the literal text "nan" / "inf",
        # which then leaks into the delivered dataset.  A non-finite
        # float means "no value", so it is written as an empty cell.
        if isinstance(v, float) and not math.isfinite(v):
            return ""
        return v
    s = json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else str(v)
    if len(s) > MAX_CELL:
        s = s[:MAX_CELL] + "…[TRUNCATED, 见 jsonl 快照]"
    return s


# (中文表头, 取值函数)
def g(r, *path, default=""):
    cur = r
    for p in path:
        if not isinstance(cur, dict):
            return default
        cur = cur.get(p)
        if cur is None:
            return default
    return cur


def joinlist(v, sep="; "):
    if isinstance(v, list):
        return sep.join(str(x) for x in v)
    return v if v else ""


def geo_links_col(r, field):
    links = g(r, "metadata", "geology_links", default=[])
    if isinstance(links, list):
        vals = [str(l.get(field, "")) for l in links if isinstance(l, dict) and l.get(field)]
        return " | ".join(vals)
    return ""


def _panel_index(r):
    v = r.get("panel_index")
    if v is None:
        v = g(r, "metadata", "panel_index")
    return v


def _species_source(r):
    v = g(r, "metadata", "species_source")
    if v:
        return v
    return g(r, "metadata", "extraction_method")


def _llm_model_version(r):
    v = g(r, "metadata", "llm_model_version")
    if v:
        return v
    return r.get("llm_model_version")


COLUMNS = [
    ("论文编号", lambda r: r.get("paper_id", "")),
    ("论文标题", lambda r: clean_title_cell(g(r, "paper_metadata", "title"))),
    ("作者", lambda r: joinlist(g(r, "paper_metadata", "authors"))),
    ("年份", lambda r: g(r, "paper_metadata", "year")),
    ("期刊", lambda r: g(r, "paper_metadata", "journal")),
    ("卷", lambda r: g(r, "paper_metadata", "volume")),
    ("期", lambda r: g(r, "paper_metadata", "issue")),
    ("页码", lambda r: g(r, "paper_metadata", "pages")),
    ("DOI", lambda r: g(r, "paper_metadata", "doi")),
    ("出版商", lambda r: g(r, "paper_metadata", "publisher")),
    ("关键词", lambda r: joinlist(g(r, "paper_metadata", "keywords"))),
    ("摘要", lambda r: clean_abstract_cell(g(r, "paper_metadata", "abstract"))),
    ("总页数", lambda r: g(r, "paper_metadata", "page_count")),
    ("图版ID", lambda r: r.get("figure_id", "")),
    ("图号", lambda r: g(r, "metadata", "figure_number")),
    ("图版编号(panel)", lambda r: r.get("panel_id", "")),
    ("图版序号", _panel_index),
    ("总图版数", lambda r: g(r, "metadata", "panel_count")),
    ("期刊页码", lambda r: g(r, "metadata", "page_index")),
    ("物种名", lambda r: r.get("species", "")),
    ("物种来源", _species_source),
    ("分类群", lambda r: g(r, "metadata", "taxon_group")),
    ("标本标签", lambda r: r.get("label_text", "")),
    ("标签区OCR", lambda r: g(r, "metadata", "label_region_ocr")),
    ("标本号(sample)", lambda r: joinlist(g(r, "metadata", "sample_ids"), " | ")),
    ("地质点(locality)", lambda r: geo_links_col(r, "locality")),
    ("国家/地区(country)", lambda r: geo_links_col(r, "country")),
    ("锚点类型(section_type)", lambda r: geo_links_col(r, "section_type")),
    ("地质关联置信度", lambda r: geo_links_col(r, "confidence")),
    ("匹配位置(matched_location)", lambda r: g(r, "metadata", "matched_location")),
    ("地质范围(geology_scope)", lambda r: g(r, "metadata", "geology_scope")),
    ("地质摘要(geology_summary)", lambda r: g(r, "metadata", "geology_summary")),
    ("地质上下文ID", lambda r: g(r, "metadata", "geology_context_id")),
    ("比例尺(scale_bar)", lambda r: cell(g(r, "metadata", "scale_bar"))),
    ("图注摘要", lambda r: r.get("caption_snippet", "")),
    ("OCR全文", lambda r: r.get("ocr_text", "")),
    ("图版局部OCR", lambda r: g(r, "metadata", "panel_ocr_text")),
    ("页面上下文", lambda r: r.get("page_context_snippet", "")),
    ("图注-图版配对(caption_pairs)", lambda r: cell(r.get("caption_pairs"))),
    ("置信度", lambda r: r.get("confidence", "")),
    ("需人工复核", lambda r: cell(g(r, "metadata", "needs_review"))),
    ("复核原因", lambda r: cell(g(r, "metadata", "review_reasons"))),
    ("提取方式", lambda r: g(r, "metadata", "extraction_method")),
    ("提取源", lambda r: g(r, "metadata", "extraction_source")),
    ("LLM后端", lambda r: g(r, "metadata", "llm_backend")),
    ("LLM模型版本", _llm_model_version),
    ("地质视觉模型(geo_vision)", lambda r: cell(g(r, "metadata", "geo_vision_used"))),
    ("图像类型判定", lambda r: g(r, "metadata", "figure_type")),
    ("图像文件(image文件夹)", lambda r: ""),  # 占位,后面填充
    ("bbox_x1", lambda r: bbox_xyxy(r)[0]),
    ("bbox_y1", lambda r: bbox_xyxy(r)[1]),
    ("bbox_x2", lambda r: bbox_xyxy(r)[2]),
    ("bbox_y2", lambda r: bbox_xyxy(r)[3]),
    ("原始图版路径", lambda r: r.get("panel_path", "")),
]

IMG_COL = next(i for i, (h, _) in enumerate(COLUMNS) if h == "图像文件(image文件夹)")


def image_name(r):
    pp = r.get("panel_path") or ""
    if not pp:
        return ""
    base = os.path.basename(pp)
    pid = r.get("paper_id") or "nopaper"
    return f"{pid}__{base}"


def main():
    t0 = time.time()
    print(f"读取日志: {SRC}", flush=True)
    rows, _stub_rows, stats = load_journal_rows(SRC)
    print(
        f"日志 {stats['journal_lines']} 行 / {stats['papers']} 篇论文"
        f"(数据 {stats['data_papers']} + 失败 {stats['stub_papers']};"
        f" 坏行 {stats['bad_lines']}, 重复追加剔除 {stats['replay_rows_dropped']} 行)"
        f" → 导出 {len(rows)} 行",
        flush=True,
    )

    workbook = xlsxwriter.Workbook(XLSX, {"constant_memory": True})
    ws = workbook.add_worksheet("图版数据")
    hdr = workbook.add_format(
        {"bold": True, "bg_color": "#4472C4", "font_color": "white", "border": 1}
    )
    for ci, (h, _) in enumerate(COLUMNS):
        ws.write(0, ci, h, hdr)

    snap = gzip.open(SNAPSHOT, "wt", encoding="utf-8", compresslevel=6)

    n_rows = 0
    n_imgs = 0
    n_img_missing = 0
    linked = set()

    for r in rows:
        if is_stub_row(r):
            continue
        snap.write(json.dumps(r, ensure_ascii=False) + "\n")

        # 硬链接图像(每唯一路径一次)
        iname = image_name(r)
        pp = r.get("panel_path") or ""
        if iname and pp and iname not in linked:
            linked.add(iname)
            dst = IMG / iname
            try:
                if not dst.exists():
                    os.link(pp, dst)
            except OSError:
                try:
                    import shutil

                    shutil.copy2(pp, dst)
                except OSError:
                    n_img_missing += 1
                    iname = ""

        ri = n_rows + 1
        for ci, (_, fn) in enumerate(COLUMNS):
            val = iname if ci == IMG_COL else fn(r)
            if isinstance(val, (dict, list, tuple, set)):
                val = json.dumps(val, ensure_ascii=False)
            elif val is not None and not isinstance(val, (int, float, str)):
                val = str(val)
            if val != "":
                ws.write(ri, ci, val)
        n_rows += 1
        n_imgs = len(linked)
        if n_rows % 20000 == 0:
            el = time.time() - t0
            print(f"  ... {n_rows} 行, {n_imgs} 图, {el:.0f}s", flush=True)

    snap.close()
    workbook.close()
    el = time.time() - t0
    print(
        f"完成: {n_rows} 行, {n_imgs} 张图像硬链接, 缺失 {n_img_missing}, 用时 {el / 60:.1f} 分钟"
    )
    print(f"输出: {XLSX}")
    print(f"快照: {SNAPSHOT}")
    print(f"图像: {IMG}")


if __name__ == "__main__":
    main()
