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

from export_common import (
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
# 2026-10-25: mkdir moved into main() — importing this module for its
# shared COLUMNS must not create directories (and sys.argv under a test
# runner can turn this into a garbage path).

XLSX = OUT / "放射虫图版数据导出_20260926.xlsx"
SNAPSHOT = OUT / "matches_snapshot_20260926.jsonl.gz"

MAX_CELL = 32000  # xlsx 单元格上限 32767,留余量
_TRUNCATION_MARK = "…[TRUNCATED, 见 jsonl 快照]"
# CWE-1236 (round-7 P1): shared by cell() and the central write loop —
# xlsxwriter turns any string value with these leads into a live
# formula cell.
_DANGER_PREFIXES = ("=", "+", "-", "@", chr(9), chr(13))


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
    if s[:1] in _DANGER_PREFIXES:
        # 2026-10-25 (round-6 P2): CWE-1236 defence (same rule as the
        # src exporters); a leading quote makes Excel treat the cell
        # as text, never a formula.
        s = "'" + s
    if len(s) > MAX_CELL:
        s = s[:MAX_CELL] + _TRUNCATION_MARK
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


# 2026-10-25 (round-6 P1): the column list is now SHARED with
# export_csv.py (84 columns) — the previous hand-maintained 54-column
# copy had silently drifted 31 columns behind (the whole geology
# split, the 2026-09-28 tristate QC columns, species_raw, paleo
# coordinates...), so the Excel deliverable could not support the QC
# the CSV offers. One definition, both writers.
from export_csv import COLUMNS as _CSV_COLUMNS

COLUMNS = _CSV_COLUMNS

IMG_COL = next(i for i, (h, _) in enumerate(COLUMNS) if h == "图像文件(image文件夹)")


def image_name(r):
    pp = r.get("panel_path") or ""
    if not pp:
        return ""
    base = os.path.basename(pp)
    pid = r.get("paper_id") or "nopaper"
    return f"{pid}__{base}"


def main():
    # 2026-10-25 (CI repair): xlsxwriter is a script-execution
    # dependency only — importing it at module level broke CI's pytest
    # job (which installs neither xlsxwriter nor the production deps)
    # through the column-sync test importing this module for COLUMNS.
    import xlsxwriter

    t0 = time.time()
    IMG.mkdir(parents=True, exist_ok=True)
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
    n_capped = 0
    n_imgs = 0
    n_img_missing = 0
    linked = set()

    # 2026-10-25 (round-6 P2): failed link attempts tracked per name
    # (pre-registration in ``linked`` previously made every later row
    # of the same panel reference an image that was never linked) and
    # the Excel row limit is enforced with a one-time warning (the
    # jsonl snapshot keeps every row regardless).
    failed_names: set = set()
    row_cap_warned = False
    for r in rows:
        if is_stub_row(r):
            continue
        snap.write(json.dumps(r, ensure_ascii=False) + "\n")

        # 硬链接图像(每唯一路径一次)
        iname = image_name(r)
        pp = r.get("panel_path") or ""
        if iname and pp and iname not in linked and iname not in failed_names:
            dst = IMG / iname
            ok_link = dst.exists()
            if not ok_link:
                try:
                    os.link(pp, dst)
                    ok_link = True
                except OSError:
                    try:
                        import shutil

                        shutil.copy2(pp, dst)
                        ok_link = True
                    except OSError:
                        n_img_missing += 1
                        ok_link = False
            if ok_link:
                linked.add(iname)
            else:
                failed_names.add(iname)
                iname = ""
        elif iname and iname in failed_names:
            iname = ""

        if n_rows >= 1_048_575:
            if not row_cap_warned:
                row_cap_warned = True
                print(
                    "警告: 数据行超过 Excel 单表上限 1,048,576 — 超出部分只进 jsonl 快照,不进 xlsx",
                    flush=True,
                )
            n_rows += 1
            n_capped += 1
            n_imgs = len(linked)
            continue

        ri = n_rows + 1
        for ci, (_, fn) in enumerate(COLUMNS):
            val = iname if ci == IMG_COL else fn(r)
            if isinstance(val, (dict, list, tuple, set)):
                val = json.dumps(val, ensure_ascii=False)
            elif val is not None and not isinstance(val, (int, float, str)):
                val = str(val)
            # Central value normalisation (round-7 P1/P2): the shared
            # CSV lambdas cover most columns, but the raw-value columns
            # (OCR全文 / 物种名 / 标本标签 / bbox …) reach ws.write
            # directly, and xlsxwriter turns a leading "=" into a live
            # Formula cell — the CSV-side sanitiser never sees them.
            # Also blank non-finite floats (write_number raises on
            # NaN/Inf, aborting the whole export) and keep the
            # truncation marker (full values stay in the jsonl
            # snapshot).
            if isinstance(val, float) and not math.isfinite(val):
                val = ""
            if isinstance(val, str) and len(val) > MAX_CELL:
                val = val[:MAX_CELL] + _TRUNCATION_MARK
            if isinstance(val, str) and val[:1] in _DANGER_PREFIXES:
                val = "'" + val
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
    capped_note = f" (另有 {n_capped} 行超 Excel 上限,仅存快照)" if n_capped else ""
    print(
        f"完成: {n_rows} 行{capped_note}, {n_imgs} 张图像硬链接, 缺失 {n_img_missing}, 用时 {el / 60:.1f} 分钟"
    )
    print(f"输出: {XLSX}")
    print(f"快照: {SNAPSHOT}")
    print(f"图像: {IMG}")


if __name__ == "__main__":
    main()
