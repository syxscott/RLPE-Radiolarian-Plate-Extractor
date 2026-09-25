#!/usr/bin/env python3
"""放射虫提取数据 CSV 导出:geology_summary 拆成独立地质列 + image/ 硬链接复用/补齐。

- 数据源:work/manifests/matches.jsonl(运行时快照)
- 输出:放射虫图版数据导出_20260926.csv(UTF-8-BOM,Excel 直接打开不乱码)
- image/: 复用已有硬链接,新增图版补链
"""
import csv
import json
import os
import time
from pathlib import Path

SRC = Path("/home/user/shenyaxuan/Radiolaria_Production/work/manifests/matches.jsonl")
OUT = Path("/home/user/shenyaxuan/Radiolaria_Export_20260926")
IMG = OUT / "image"
IMG.mkdir(parents=True, exist_ok=True)
CSVP = OUT / "放射虫图版数据导出_20260926.csv"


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


def s(v):
    """CSV 单元格:非基本类型转 JSON,其余原样。"""
    if v is None:
        return ""
    if isinstance(v, (int, float, str)):
        return v
    return json.dumps(v, ensure_ascii=False)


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
        h = hashlib.md5(pp.encode("utf-8")).hexdigest()[:12]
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


COLUMNS = [
    ("论文编号", lambda r: r.get("paper_id", "")),
    ("论文标题", lambda r: s(g(r, "paper_metadata", "title"))),
    ("作者", lambda r: s(joinlist(g(r, "paper_metadata", "authors")))),
    ("年份", lambda r: s(g(r, "paper_metadata", "year"))),
    ("期刊", lambda r: s(g(r, "paper_metadata", "journal"))),
    ("卷", lambda r: s(g(r, "paper_metadata", "volume"))),
    ("期", lambda r: s(g(r, "paper_metadata", "issue"))),
    ("页码", lambda r: s(g(r, "paper_metadata", "pages"))),
    ("DOI", lambda r: s(g(r, "paper_metadata", "doi"))),
    ("出版商", lambda r: s(g(r, "paper_metadata", "publisher"))),
    ("关键词", lambda r: s(joinlist(g(r, "paper_metadata", "keywords")))),
    ("摘要", lambda r: s(g(r, "paper_metadata", "abstract"))),
    ("总页数", lambda r: s(g(r, "paper_metadata", "page_count"))),
    ("图版ID", lambda r: r.get("figure_id", "")),
    ("图号", lambda r: s(g(r, "metadata", "figure_number"))),
    ("图版编号(panel)", lambda r: r.get("panel_id", "")),
    ("图版序号", lambda r: s(g(r, "metadata", "panel_index"))),
    ("总图版数", lambda r: s(g(r, "metadata", "panel_count"))),
    ("期刊页码", lambda r: s(g(r, "metadata", "page_index"))),
    ("物种名", lambda r: r.get("species", "")),
    ("物种来源", lambda r: s(g(r, "metadata", "species_source"))),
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
    ("复核原因", lambda r: s(g(r, "metadata", "review_reasons"))),
    ("提取方式", lambda r: s(g(r, "metadata", "extraction_method"))),
    ("提取源", lambda r: s(g(r, "metadata", "extraction_source"))),
    ("LLM后端", lambda r: s(g(r, "metadata", "llm_backend"))),
    ("LLM模型版本", lambda r: s(g(r, "metadata", "llm_model_version"))),
    ("地质视觉模型(geo_vision)", lambda r: s(g(r, "metadata", "geo_vision_used"))),
    ("图像类型判定", lambda r: s(g(r, "metadata", "figure_type"))),
    # —— 图像 ——
    ("图像文件(image文件夹)", lambda r: ""),  # 占位,写入时填充
    ("bbox_x1", lambda r: s((r.get("bbox") or [None])[0] if isinstance(r.get("bbox"), list) else "")),
    ("bbox_y1", lambda r: s((r.get("bbox") or [None, None])[1] if isinstance(r.get("bbox"), list) and len(r.get("bbox")) > 1 else "")),
    ("bbox_x2", lambda r: s((r.get("bbox") or [None, None, None])[2] if isinstance(r.get("bbox"), list) and len(r.get("bbox")) > 2 else "")),
    ("bbox_y2", lambda r: s((r.get("bbox") or [None, None, None, None])[3] if isinstance(r.get("bbox"), list) and len(r.get("bbox")) > 3 else "")),
    ("原始图版路径", lambda r: r.get("panel_path", "")),
]

IMG_COL = next(i for i, (h, _) in enumerate(COLUMNS) if h == "图像文件(image文件夹)")


def main():
    t0 = time.time()
    n_rows = 0
    n_linked = 0
    n_missing = 0

    with open(CSVP, "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.writer(fh)
        w.writerow([h for h, _ in COLUMNS])
        with open(SRC, encoding="utf-8") as src:
            for line in src:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                except ValueError:
                    continue

                iname = image_name(r)
                pp = r.get("panel_path") or ""
                if iname and pp:
                    dst = IMG / iname
                    if dst.exists():
                        pass  # 硬链接已存在
                    else:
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

                w.writerow([iname if ci == IMG_COL else s(fn(r)) for ci, (_, fn) in enumerate(COLUMNS)])
                n_rows += 1
                if n_rows % 20000 == 0:
                    print(f"  ... {n_rows} 行, 新链 {n_linked} 图, 缺失 {n_missing}, {time.time()-t0:.0f}s", flush=True)

    print(f"完成: {n_rows} 行, 新补链 {n_linked} 图, 缺失 {n_missing}, 用时 {time.time()-t0:.1f}s")
    print(f"输出: {CSVP}")


if __name__ == "__main__":
    main()
