#!/usr/bin/env python3
"""全字段 CSV 导出:在 export_csv.py 83 列基础上按用户要求增强列结构。

新增/调整(2026-09-28 需求,2026-10-03 落地):
- 属(genus)/种(species) 从物种名拆列:属=首词,种=其余部分
- 第一作者 单独一列(paper_metadata.authors[0]),另附作者人数
- 地质数据每一种单独一列:把 geology_links 里此前埋在 JSON 的字段全部拆出
  (剖面标题/年代地层级/年代中值/古环境/氧化还原/化学地层/沉积相/样品号/
   样品编码/证据文本/文本坐标/关联图版ID/关联来源/重建年龄) + 全部关联明细 JSON
- 其余 83 列原样保留,行集与现有交付物一致(SRC 同 export_csv)

用法: python export_csv_full_columns.py [SRC.jsonl] [OUT_DIR]
"""

import csv
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from export_common import load_journal_rows, needs_review_flag
from export_csv import (  # noqa: E402  复用既有列定义与取值函数,保证口径一致
    COLUMNS as BASE_COLUMNS,
    CAP_MAX,
    bbox_xyxy,
    clean_abstract_cell,
    clean_title_cell,
    g,
    geo_col,
    gs_col,
    image_name,
    joinlist,
    s,
)


def _first_author(r):
    au = g(r, "paper_metadata", "authors", default=[])
    if isinstance(au, list):
        for a in au:
            if str(a).strip():
                return str(a).strip()
        return ""
    return s(au)


def _author_count(r):
    au = g(r, "paper_metadata", "authors", default=[])
    if isinstance(au, list):
        return sum(1 for a in au if str(a).strip())
    return 1 if str(au or "").strip() else 0


def _genus(r):
    sp = str(r.get("species") or "").strip()
    return sp.split()[0] if sp else ""


def _species_epithet(r):
    sp = str(r.get("species") or "").strip()
    parts = sp.split(None, 1)
    return parts[1] if len(parts) > 1 else ""


def _evidence_text(r):
    """证据文本可能含长 span,单列截断到 4000 字符防 Excel 炸行。"""
    txt = geo_col(r, "evidence_text", sep=" || ")
    if len(txt) > 4000:
        return txt[:4000] + "…[TRUNCATED]"
    return txt


# 全部地质关联明细(含每条 link 的所有字段,不做任何丢弃;超 32K 截断保 Excel 兼容)
def _geology_links_json(r):
    txt = s(g(r, "metadata", "geology_links", default=[]))
    if len(txt) > CAP_MAX:
        return txt[:CAP_MAX] + "…[TRUNCATED, 全文见 jsonl 快照]"
    return txt


# 新增地质列(geology_links 按类型 join,与既有 geo_col 列口径一致)
GEO_NEW_COLUMNS = [
    ("剖面标题(section_title)", lambda r: geo_col(r, "section_title")),
    ("年代地层级(chronostratigraphy_rank)", lambda r: geo_col(r, "chronostratigraphy_rank")),
    ("年代中值_Ma(ma_mid)", lambda r: geo_col(r, "ma_mid")),
    ("古环境(paleoenvironment)", lambda r: geo_col(r, "paleoenvironment")),
    ("氧化还原(redox)", lambda r: geo_col(r, "redox")),
    ("化学地层(chemostrat)", lambda r: geo_col(r, "chemostrat")),
    ("沉积相(facies)", lambda r: geo_col(r, "facies")),
    ("样品号_关联(sample_id)", lambda r: geo_col(r, "sample_id")),
    ("样品编码(sample_code)", lambda r: geo_col(r, "sample_code")),
    ("标本标签_关联(label)", lambda r: geo_col(r, "label")),
    ("证据文本(evidence_text)", _evidence_text),
    ("文本坐标_纬度(latitude)", lambda r: geo_col(r, "latitude")),
    ("文本坐标_经度(longitude)", lambda r: geo_col(r, "longitude")),
    ("关联图版ID(link_figure_id)", lambda r: geo_col(r, "figure_id")),
    ("关联来源(link_source)", lambda r: geo_col(r, "link_source")),
    ("重建年龄_Ma(reconstruction_age_ma)", lambda r: geo_col(r, "reconstruction_age_ma")),
    ("全部地质关联明细(geology_links_json)", _geology_links_json),
]


def _base(name):
    """按列名取既有取值函数。"""
    for h, fn in BASE_COLUMNS:
        if h == name:
            return fn
    raise KeyError(f"export_csv.COLUMNS 里没有列: {name}")


# 列顺序按 论文→物种→图版/标本→地质→经纬度→文本→质检→技术→图像 分组
COLUMNS = [
    # —— 论文 ——
    ("论文编号", _base("论文编号")),
    ("论文标题", _base("论文标题")),
    ("第一作者", _first_author),
    ("作者人数", _author_count),
    ("作者", _base("作者")),
    ("年份", _base("年份")),
    ("期刊", _base("期刊")),
    ("卷", _base("卷")),
    ("期", _base("期")),
    ("页码", _base("页码")),
    ("DOI", _base("DOI")),
    ("出版商", _base("出版商")),
    ("关键词", _base("关键词")),
    ("摘要", _base("摘要")),
    ("总页数", _base("总页数")),
    # —— 物种 ——
    ("物种名", _base("物种名")),
    ("属(genus)", _genus),
    ("种(species)", _species_epithet),
    ("物种名_原始(species_raw)", _base("物种名_原始(species_raw)")),
    ("物种来源", _base("物种来源")),
    ("分类群", _base("分类群")),
    # —— 图版 / 标本 ——
    ("图版ID", _base("图版ID")),
    ("图号", _base("图号")),
    ("图版编号(panel)", _base("图版编号(panel)")),
    ("图版序号", _base("图版序号")),
    ("总图版数", _base("总图版数")),
    ("期刊页码", _base("期刊页码")),
    ("标本标签", _base("标本标签")),
    ("标签区OCR", _base("标签区OCR")),
    ("标本号(sample)", _base("标本号(sample)")),
    # —— 地质关联(geology_links 拆列,每种一列)——
    ("地质点(locality)", _base("地质点(locality)")),
    ("国家地区(country)", _base("国家地区(country)")),
    ("锚点类型(section_type)", _base("锚点类型(section_type)")),
    ("剖面标题(section_title)", GEO_NEW_COLUMNS[0][1]),
    ("地质关联置信度", _base("地质关联置信度")),
    ("匹配位置(matched_location)", _base("匹配位置(matched_location)")),
    ("证据文本(evidence_text)", GEO_NEW_COLUMNS[9][1]),
    # —— 地质摘要(geology_summary 拆列)——
    ("地质点(摘要)", _base("地质点(摘要)")),
    ("国家(摘要)", _base("国家(摘要)")),
    ("地质年代(age)", _base("地质年代(age)")),
    ("年代地层(chronostratigraphy)", _base("年代地层(chronostratigraphy)")),
    ("年代地层级(chronostratigraphy_rank)", GEO_NEW_COLUMNS[1][1]),
    ("年代上限_Ma(ma_top)", _base("年代上限_Ma(ma_top)")),
    ("年代中值_Ma(ma_mid)", GEO_NEW_COLUMNS[2][1]),
    ("年代下限_Ma(ma_base)", _base("年代下限_Ma(ma_base)")),
    ("岩性(lithology)", _base("岩性(lithology)")),
    ("地层组(formation)", _base("地层组(formation)")),
    ("段(member)", _base("段(member)")),
    ("群(group)", _base("群(group)")),
    ("生物带(biozone)", _base("生物带(biozone)")),
    ("古环境(paleoenvironment)", GEO_NEW_COLUMNS[3][1]),
    ("沉积相(facies)", GEO_NEW_COLUMNS[6][1]),
    ("氧化还原(redox)", GEO_NEW_COLUMNS[4][1]),
    ("化学地层(chemostrat)", GEO_NEW_COLUMNS[5][1]),
    ("样品号_关联(sample_id)", GEO_NEW_COLUMNS[7][1]),
    ("样品编码(sample_code)", GEO_NEW_COLUMNS[8][1]),
    ("标本标签_关联(label)", GEO_NEW_COLUMNS[10][1]),
    ("文本坐标_纬度(latitude)", GEO_NEW_COLUMNS[11][1]),
    ("文本坐标_经度(longitude)", GEO_NEW_COLUMNS[12][1]),
    ("坐标来源(coord_source)", _base("坐标来源(coord_source)")),
    ("地质范围(geology_scope)", _base("地质范围(geology_scope)")),
    ("地质上下文ID", _base("地质上下文ID")),
    ("关联图版ID(link_figure_id)", GEO_NEW_COLUMNS[13][1]),
    ("关联来源(link_source)", GEO_NEW_COLUMNS[14][1]),
    # —— 经纬度 / 古地理 ——
    ("现代纬度", _base("现代纬度")),
    ("现代经度", _base("现代经度")),
    ("现代纬度_geo(geo_lat)", _base("现代纬度_geo(geo_lat)")),
    ("现代经度_geo(geo_lon)", _base("现代经度_geo(geo_lon)")),
    ("坐标置信度(geo_confidence)", _base("坐标置信度(geo_confidence)")),
    ("坐标来源(geo_source)", _base("坐标来源(geo_source)")),
    ("古纬度", _base("古纬度")),
    ("古经度", _base("古经度")),
    ("板块ID(plate_id)", _base("板块ID(plate_id)")),
    ("重建模型(reconstruction_model)", _base("重建模型(reconstruction_model)")),
    ("重建年龄_Ma(reconstruction_age_ma)", GEO_NEW_COLUMNS[15][1]),
    # —— 文本 ——
    ("图注摘要", _base("图注摘要")),
    ("OCR全文", _base("OCR全文")),
    ("图版局部OCR", _base("图版局部OCR")),
    ("页面上下文", _base("页面上下文")),
    ("图注-图版配对(caption_pairs)", _base("图注-图版配对(caption_pairs)")),
    ("全部地质关联明细(geology_links_json)", GEO_NEW_COLUMNS[16][1]),
    ("比例尺(scale_bar)", _base("比例尺(scale_bar)")),
    # —— 质检 ——
    ("置信度", _base("置信度")),
    ("需人工复核", _base("需人工复核")),
    ("强信号放行(trusted_strong_signal)", _base("强信号放行(trusted_strong_signal)")),
    ("LLM溯源判定(llm_evidence_verdict)", _base("LLM溯源判定(llm_evidence_verdict)")),
    ("图像可信(image_trusted)", _base("图像可信(image_trusted)")),
    ("复核原因", _base("复核原因")),
    ("物种清洗原因(species_dropped_reason)", _base("物种清洗原因(species_dropped_reason)")),
    ("合并版本数(dedup_merged_versions)", _base("合并版本数(dedup_merged_versions)")),
    # —— 技术 ——
    ("提取方式", _base("提取方式")),
    ("提取源", _base("提取源")),
    ("LLM后端", _base("LLM后端")),
    ("LLM模型版本", _base("LLM模型版本")),
    ("地质视觉模型(geo_vision)", _base("地质视觉模型(geo_vision)")),
    ("图像类型判定", _base("图像类型判定")),
    ("附属图版路径(additional_panel_paths)", _base("附属图版路径(additional_panel_paths)")),
    # —— 图像 ——
    ("图像文件(image文件夹)", _base("图像文件(image文件夹)")),
    ("bbox_x1", _base("bbox_x1")),
    ("bbox_y1", _base("bbox_y1")),
    ("bbox_x2", _base("bbox_x2")),
    ("bbox_y2", _base("bbox_y2")),
    ("原始图版路径", _base("原始图版路径")),
]

IMG_COL = next(i for i, (h, _) in enumerate(COLUMNS) if h == "图像文件(image文件夹)")

SRC = (
    Path(sys.argv[1])
    if len(sys.argv) > 1
    else Path("/home/user/shenyaxuan/Radiolaria_Production/work/manifests/matches_v1_final_gated.jsonl")
)
OUT = (
    Path(sys.argv[2])
    if len(sys.argv) > 2
    else Path("/home/user/shenyaxuan/Radiolaria_Export_20260928")
)
CSVP = OUT / "放射虫图版数据导出_全字段.csv"
IMG = OUT / "image"
IMG.mkdir(parents=True, exist_ok=True)


def main():
    t0 = time.time()
    print(f"读取日志: {SRC}", flush=True)
    rows, stub_rows, stats = load_journal_rows(SRC)
    print(
        f"日志 {stats['journal_lines']} 行 / {stats['papers']} 篇论文"
        f"(数据 {stats['data_papers']} + 失败 {stats['stub_papers']};"
        f" 坏行 {stats['bad_lines']}, 重复追加剔除 {stats['replay_rows_dropped']} 行)"
        f" → 导出 {len(rows)} 行 × {len(COLUMNS)} 列, 用时 {time.time() - t0:.0f}s",
        flush=True,
    )

    n_main = 0
    n_linked = n_missing = 0
    linked = set()

    with open(CSVP, "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.writer(fh)
        w.writerow([h for h, _ in COLUMNS])
        for r in rows:
            iname = image_name(r)
            pp = r.get("panel_path") or ""
            if iname and pp:
                if iname not in linked:
                    linked.add(iname)
                    dst = IMG / iname
                    if not dst.exists():
                        try:
                            os.link(pp, dst)
                            n_linked += 1
                        except OSError:
                            try:
                                import shutil

                                shutil.copy2(pp, dst)
                                n_linked += 1
                            except OSError:
                                n_missing += 1
                                iname = ""
            else:
                iname = ""
            values = [iname if ci == IMG_COL else s(fn(r)) for ci, (_, fn) in enumerate(COLUMNS)]
            w.writerow(values)
            n_main += 1
            if n_main % 20000 == 0:
                print(f"  ... {n_main} 行, {time.time() - t0:.0f}s", flush=True)

    print(f"完成: 主表 {n_main} 行 × {len(COLUMNS)} 列, 新补链 {n_linked} 图, 缺失 {n_missing}, 用时 {time.time() - t0:.1f}s")
    print(f"输出: {CSVP}")


if __name__ == "__main__":
    main()
