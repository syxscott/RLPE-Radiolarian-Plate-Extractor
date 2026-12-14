#!/usr/bin/env python3
"""放射虫提取数据 CSV 导出:geology_summary 拆成独立地质列 + image/ 硬链接复用/补齐。

- 数据源:work/manifests/matches.jsonl(运行时快照)
- 输出:主 CSV(全量真实行) + *_clean.csv(排除需人工复核行) + failures.csv(仅存根论文)
- image/: 复用已有硬链接,新增图版补链

2026-09-26 (production audit P0/P1):
- 日志按论文块 keep-last 去重(crash-retry/resume 会把同一论文整块重复追加)
- bbox 列按 [x, y, w, h] 原义换算成 x2=x+w / y2=y+h(此前直接把 w/h 当 x2/y2 输出)
- _ingestion_* 存根行不再进主表,改写 failures.csv
- 图版序号/物种来源/LLM模型版本 列修复取值位置
- 新增 *_clean.csv 分流(needs_review 行不进 clean 版)
"""

import contextlib
import csv
import json
import math
import os
import sys
import time
from pathlib import Path


@contextlib.contextmanager
def _atomic_csv(path):
    """Write a delivery CSV through a sibling .part file, then replace.

    2026-12-14 (audit exporters P1-3): the three delivery CSVs were opened
    with "w" up front, so one exception mid-loop (s() meeting a set/datetime
    in metadata, or a full disk) truncated all three - destroying the
    previous good delivery before the new one existed.
    """
    path = Path(path)
    tmp = path.with_name(path.name + ".part")
    try:
        with open(tmp, "w", encoding="utf-8-sig", newline="") as fh:
            yield fh
        os.replace(tmp, path)
    except BaseException:
        try:
            tmp.unlink()
        except OSError:
            pass
        raise


from export_common import (
    bbox_xyxy,
    clean_abstract_cell,
    clean_title_cell,
    failure_class,
    load_journal_rows,
    needs_review_flag,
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
# 2026-10-25: mkdir moved into main() — export_xlsx now imports this
# module for its COLUMNS (round-6 P1 column sync), and a module-level
# mkdir would create the output tree as an import side effect.
CSVP = OUT / "放射虫图版数据导出_20260926.csv"
CLEANP = OUT / "放射虫图版数据导出_20260926_clean.csv"
FAILP = OUT / "failures.csv"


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


def _json_safe(v):
    """递归把 NaN/Inf 换成 None(容器里的 NaN 同样不能进交付物)。"""
    if isinstance(v, float):
        return v if math.isfinite(v) else None
    if isinstance(v, dict):
        return {k: _json_safe(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_json_safe(x) for x in v]
    return v


def s(v):
    """CSV 单元格:非基本类型转 JSON,其余原样。

    2026-10-21 (B7 fix): NaN/Inf 原样写出会在 CSV 里变成 "nan"/"inf"
    —— Excel 显示 #NAME?、GBIF/PBDB ingest 拒收。写出前归一化成空串
    (与 src/rlpe/export.py::_sanitise_csv_cell 同一口径)。
    """
    if v is None:
        return ""
    if isinstance(v, float) and not math.isfinite(v):
        return ""
    _DANGER = ("=", "+", "-", "@", chr(9), chr(13))
    if isinstance(v, str) and v[:1] in _DANGER:
        # 2026-10-25 (round-6 P2): CWE-1236 defence — same rule as
        # src/rlpe/export.py (which the src exporters route through);
        # the production deliverable previously wrote live formulas.
        return "'" + v
    if isinstance(v, (int, float, str)):
        return v
    return json.dumps(_json_safe(v), ensure_ascii=False)


def geo_col(r, field, sep=" | "):
    """geology_links 列表取字段拼接。"""
    links = g(r, "metadata", "geology_links", default=[])
    if isinstance(links, list):
        vals = [str(l.get(field, "")) for l in links if isinstance(l, dict) and l.get(field)]
        return sep.join(vals)
    return ""


def gs_col(r, field):
    """geology_summary 拆字段。"""
    gs = g(r, "metadata", "geology_summary", default={})
    if isinstance(gs, dict):
        return s(gs.get(field))
    return s(gs)


def image_name(r):
    """文件名 = <paper_id>__<原名>;超长(>200B)时截断原名并加内容短哈希保唯一。"""
    pp = r.get("panel_path") or ""
    if not pp:
        return ""
    pid = r.get("paper_id") or "nopaper"
    base = os.path.basename(pp)
    stem, ext = os.path.splitext(base)
    name = f"{pid}__{base}"
    if len(name.encode("utf-8")) > 200:
        import hashlib

        h = hashlib.md5(pp.encode("utf-8"), usedforsecurity=False).hexdigest()[:12]
        keep = max(0, 200 - len(pid.encode("utf-8")) - 16)
        name = f"{pid}__{stem[:keep]}_{h}{ext}"
    return name


CAP_MAX = 32000


def _cap(v):
    """caption_pairs 在 CSV 版截断到 32K(Excel 兼容);全文在 *_full 版与 jsonl 快照。"""
    txt = s(v)
    if len(txt) > CAP_MAX:
        return txt[:CAP_MAX] + "…[TRUNCATED, 全文见 full 版 CSV 或 jsonl 快照]"
    return txt


def _panel_index(r):
    """panel_index 在行顶层(MatchResult 字段);metadata 里从来没有过。"""
    v = r.get("panel_index")
    if v is None:
        v = g(r, "metadata", "panel_index")
    return s(v)


def _species_source(r):
    """hybrid 行有显式 species_source;其余行用提取方式兜底。"""
    v = g(r, "metadata", "species_source")
    if v:
        return s(v)
    return s(g(r, "metadata", "extraction_method"))


def _llm_model_version(r):
    """gemma 行写在顶层,经典路径在 metadata;两处都看。"""
    v = g(r, "metadata", "llm_model_version")
    if v:
        return s(v)
    return s(r.get("llm_model_version"))


COLUMNS = [
    ("论文编号", lambda r: r.get("paper_id", "")),
    ("论文标题", lambda r: clean_title_cell(s(g(r, "paper_metadata", "title")))),
    ("作者", lambda r: s(joinlist(g(r, "paper_metadata", "authors")))),
    ("年份", lambda r: s(g(r, "paper_metadata", "year"))),
    ("期刊", lambda r: s(g(r, "paper_metadata", "journal"))),
    ("卷", lambda r: s(g(r, "paper_metadata", "volume"))),
    ("期", lambda r: s(g(r, "paper_metadata", "issue"))),
    ("页码", lambda r: s(g(r, "paper_metadata", "pages"))),
    ("DOI", lambda r: s(g(r, "paper_metadata", "doi"))),
    ("出版商", lambda r: s(g(r, "paper_metadata", "publisher"))),
    ("关键词", lambda r: s(joinlist(g(r, "paper_metadata", "keywords")))),
    ("摘要", lambda r: clean_abstract_cell(s(g(r, "paper_metadata", "abstract")))),
    ("总页数", lambda r: s(g(r, "paper_metadata", "page_count"))),
    ("图版ID", lambda r: r.get("figure_id", "")),
    ("图号", lambda r: s(g(r, "metadata", "figure_number"))),
    ("图版编号(panel)", lambda r: r.get("panel_id", "")),
    ("图版序号", _panel_index),
    ("总图版数", lambda r: s(g(r, "metadata", "panel_count"))),
    ("期刊页码", lambda r: s(g(r, "metadata", "page_index"))),
    ("物种名", lambda r: r.get("species", "")),
    # 2026-09-28 (R1/R3): 清洗前原始物种串(按行键回 join 原始日志找回),
    # 保证 sanitize drop/rewrite 可复现、可回溯
    ("物种名_原始(species_raw)", lambda r: r.get("species_raw", "") or ""),
    ("物种来源", _species_source),
    ("分类群", lambda r: s(g(r, "metadata", "taxon_group"))),
    ("标本标签", lambda r: r.get("label_text", "")),
    ("标签区OCR", lambda r: s(g(r, "metadata", "label_region_ocr"))),
    ("标本号(sample)", lambda r: s(joinlist(g(r, "metadata", "sample_ids"), " | "))),
    # —— 地质关联(geology_links 拆列)——
    ("地质点(locality)", lambda r: geo_col(r, "locality")),
    ("国家地区(country)", lambda r: geo_col(r, "country")),
    ("锚点类型(section_type)", lambda r: geo_col(r, "section_type")),
    ("地质关联置信度", lambda r: geo_col(r, "confidence")),
    ("匹配位置(matched_location)", lambda r: s(g(r, "metadata", "matched_location"))),
    # —— 地质摘要(geology_summary 拆列,每字段一列)——
    ("地质点(摘要)", lambda r: gs_col(r, "locality")),
    ("国家(摘要)", lambda r: gs_col(r, "country")),
    ("地质年代(age)", lambda r: gs_col(r, "age")),
    ("年代地层(chronostratigraphy)", lambda r: gs_col(r, "chronostratigraphy")),
    ("年代上限_Ma(ma_top)", lambda r: gs_col(r, "ma_top")),
    ("年代下限_Ma(ma_base)", lambda r: gs_col(r, "ma_base")),
    ("坐标来源(coord_source)", lambda r: gs_col(r, "coord_source")),
    ("岩性(lithology)", lambda r: gs_col(r, "lithology")),
    ("地层组(formation)", lambda r: gs_col(r, "formation")),
    ("生物带(biozone)", lambda r: gs_col(r, "biozone")),
    ("群(group)", lambda r: gs_col(r, "group")),
    ("段(member)", lambda r: gs_col(r, "member")),
    ("现代纬度", lambda r: gs_col(r, "modern_latitude")),
    ("现代经度", lambda r: gs_col(r, "modern_longitude")),
    ("古纬度", lambda r: gs_col(r, "paleo_latitude")),
    ("古经度", lambda r: gs_col(r, "paleo_longitude")),
    ("板块ID(plate_id)", lambda r: gs_col(r, "plate_id")),
    ("重建模型(reconstruction_model)", lambda r: gs_col(r, "reconstruction_model")),
    ("地质范围(geology_scope)", lambda r: s(g(r, "metadata", "geology_scope"))),
    ("地质摘要全文(geology_summary)", lambda r: s(g(r, "metadata", "geology_summary"))),
    ("地质上下文ID", lambda r: s(g(r, "metadata", "geology_context_id"))),
    ("比例尺(scale_bar)", lambda r: s(g(r, "metadata", "scale_bar"))),
    # —— 文本 ——
    ("图注摘要", lambda r: r.get("caption_snippet", "")),
    ("OCR全文", lambda r: r.get("ocr_text", "")),
    ("图版局部OCR", lambda r: s(g(r, "metadata", "panel_ocr_text"))),
    ("页面上下文", lambda r: r.get("page_context_snippet", "")),
    ("图注-图版配对(caption_pairs)", lambda r: _cap(r.get("caption_pairs"))),
    # —— 质检 ——
    ("置信度", lambda r: r.get("confidence", "")),
    ("需人工复核", lambda r: s(g(r, "metadata", "needs_review"))),
    # 2026-09-28 (R1): 三态化质检新增列 —— trusted_strong_signal 为强信号
    # 放行独立字段(不入 review_reasons,Bug2.3 契约);species_dropped_reason
    # 记录 sanitize drop 的规则类;dedup_merged_versions 记录面板合并版本链
    ("强信号放行(trusted_strong_signal)", lambda r: s(g(r, "metadata", "trusted_strong_signal"))),
    ("LLM溯源判定(llm_evidence_verdict)", lambda r: s(g(r, "metadata", "llm_evidence_verdict"))),
    ("图像可信(image_trusted)", lambda r: s(g(r, "metadata", "image_trusted"))),
    ("现代纬度_geo(geo_lat)", lambda r: s(g(r, "metadata", "geo_lat"))),
    ("现代经度_geo(geo_lon)", lambda r: s(g(r, "metadata", "geo_lon"))),
    ("坐标置信度(geo_confidence)", lambda r: s(g(r, "metadata", "geo_confidence"))),
    ("坐标来源(geo_source)", lambda r: s(g(r, "metadata", "geo_source"))),
    (
        "物种清洗原因(species_dropped_reason)",
        lambda r: s(g(r, "metadata", "species_dropped_reason")),
    ),
    ("合并版本数(dedup_merged_versions)", lambda r: s(g(r, "metadata", "dedup_merged_versions"))),
    (
        "附属图版路径(additional_panel_paths)",
        lambda r: joinlist(g(r, "metadata", "additional_panel_paths"), " | "),
    ),
    ("复核原因", lambda r: s(g(r, "metadata", "review_reasons"))),
    ("提取方式", lambda r: s(g(r, "metadata", "extraction_method"))),
    ("提取源", lambda r: s(g(r, "metadata", "extraction_source"))),
    ("LLM后端", lambda r: s(g(r, "metadata", "llm_backend"))),
    ("LLM模型版本", _llm_model_version),
    ("地质视觉模型(geo_vision)", lambda r: s(g(r, "metadata", "geo_vision_used"))),
    ("图像类型判定", lambda r: s(g(r, "metadata", "figure_type"))),
    # —— 图像 ——
    ("图像文件(image文件夹)", lambda r: ""),  # 占位,写入时填充
    ("bbox_x1", lambda r: bbox_xyxy(r)[0]),
    ("bbox_y1", lambda r: bbox_xyxy(r)[1]),
    ("bbox_x2", lambda r: bbox_xyxy(r)[2]),
    ("bbox_y2", lambda r: bbox_xyxy(r)[3]),
    ("原始图版路径", lambda r: r.get("panel_path", "")),
    # 2026-10-25: offline GBDB reference summary (metadata["gbdb"],
    # attached when --use-gbdb ran). Compact "name|rank|N occ" — full
    # payload with CC BY 4.0 attribution stays in matches.jsonl.
    (
        "GBDB参考(gbdb)",
        lambda r: _gbdb_cell(r),
    ),
]


def _gbdb_cell(r):
    md = r.get("metadata")
    gb = md.get("gbdb") if isinstance(md, dict) else None
    if not isinstance(gb, dict):
        return ""
    tax = gb.get("taxonomy")
    if not isinstance(tax, dict) or not tax.get("name"):
        return ""
    occ = gb.get("occurrence_count")
    return s(f"{tax.get('name')}|{tax.get('rank', '')}|{occ or 0} occ")


IMG_COL = next(i for i, (h, _) in enumerate(COLUMNS) if h == "图像文件(image文件夹)")

FAILURE_COLUMNS = ["论文编号", "图版ID", "提取源", "警告", "论文标题", "失败类别"]


def main():
    t0 = time.time()
    IMG.mkdir(parents=True, exist_ok=True)
    print(f"读取日志: {SRC}", flush=True)
    rows, stub_rows, stats = load_journal_rows(SRC)
    print(
        f"日志 {stats['journal_lines']} 行 / {stats['papers']} 篇论文"
        f"(数据 {stats['data_papers']} + 失败 {stats['stub_papers']};"
        f" 坏行 {stats['bad_lines']}, 重复追加剔除 {stats['replay_rows_dropped']} 行)"
        f" → 导出 {len(rows)} 行, 用时 {time.time() - t0:.0f}s",
        flush=True,
    )

    n_main = n_clean = 0
    n_linked = n_missing = 0
    linked = set()
    fail_seen = set()
    n_fail = 0

    with (
        _atomic_csv(CSVP) as fh,
        _atomic_csv(CLEANP) as fh_clean,
        _atomic_csv(FAILP) as fh_fail,
    ):
        w = csv.writer(fh)
        w.writerow([h for h, _ in COLUMNS])
        wc = csv.writer(fh_clean)
        wc.writerow([h for h, _ in COLUMNS])
        wf = csv.writer(fh_fail)
        wf.writerow(FAILURE_COLUMNS)

        # 存根-only 论文 → failures.csv(每论文一条),不进主表
        for r in stub_rows:
            pid = r.get("paper_id") or ""
            if pid in fail_seen:
                continue
            fail_seen.add(pid)
            wf.writerow(
                [
                    pid,
                    r.get("figure_id", ""),
                    s(g(r, "metadata", "extraction_source")),
                    s(g(r, "metadata", "ingestion_error")),
                    s(g(r, "paper_metadata", "title")),
                    failure_class(r),
                ]
            )
            n_fail += 1

        # 2026-10-25 (round-6 P2): failed link attempts are tracked
        # per name — the previous code pre-registered the name in
        # ``linked`` before trying, so EVERY later row of the same
        # panel wrote an image filename that was never linked.
        failed_names: set = set()
        for r in rows:
            iname = image_name(r)
            pp = r.get("panel_path") or ""
            if iname and pp:
                if iname in failed_names:
                    iname = ""
                elif iname in linked:
                    pass  # 硬链接已存在
                else:
                    dst = IMG / iname
                    if not dst.exists():
                        try:
                            os.link(pp, dst)
                            n_linked += 1
                            linked.add(iname)
                        except OSError:
                            try:
                                import shutil

                                shutil.copy2(pp, dst)
                                n_linked += 1
                                linked.add(iname)
                            except OSError:
                                n_missing += 1
                                failed_names.add(iname)
                                iname = ""
                    else:
                        linked.add(iname)
            else:
                iname = ""

            values = [iname if ci == IMG_COL else s(fn(r)) for ci, (_, fn) in enumerate(COLUMNS)]
            w.writerow(values)
            n_main += 1
            if not needs_review_flag(r):
                wc.writerow(values)
                n_clean += 1
            if n_main % 20000 == 0:
                print(
                    f"  ... {n_main} 行, 新链 {n_linked} 图, 缺失 {n_missing}, {time.time() - t0:.0f}s",
                    flush=True,
                )

    print(
        f"完成: 主表 {n_main} 行, clean {n_clean} 行, 失败论文 {n_fail} 篇, "
        f"新补链 {n_linked} 图, 缺失 {n_missing}, 用时 {time.time() - t0:.1f}s"
    )
    print(f"输出: {CSVP}")
    print(f"输出: {CLEANP}")
    print(f"输出: {FAILP}")


if __name__ == "__main__":
    main()
