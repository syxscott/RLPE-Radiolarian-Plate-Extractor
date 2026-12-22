#!/usr/bin/env python3
"""Phase 2:双通道 LLM 直通救援(视觉 + 图注重建 → join 落行)。

流程(每篇):
  1. OD json → 图像列表(带 page number)+ 段落文本
  2. 通道② 文本:定位图注说明节(heading 锚点/LLM 判定)→ 分块重建
     "物种-图版-图号"引用 → 子序列锚点校验(strip 空格后必须子串命中原文,
     反幻觉硬闸)→ {species: [(plate, figs)...]}
  3. 通道① 视觉:图像按页排序 → LLM 判页类型 → 图版页读 (plate_no, fig 集,
     印刷标签)
  4. join:(plate, fig) 双通道命中 → 行;仅视觉命中(病型 B)→ 行但
     species 只取印刷标签、缺则丢弃
  5. 产出行:MatchResult 兼容 dict,needs_review=True 全量保守标记

断点续跑:work/vision_rescue/<pid>.json 存在即跳过。
用法: python rescue_extract.py [--limit N] [--pids file]
"""

import glob
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, "/home/user/shenyaxuan/RLPE-Radiolarian-Plate-Extractor/src")
from PIL import Image

from rlpe.llm_backends import AnthropicCompatBackend
from rlpe.llm_settings import load_llm_settings
from rlpe.taxon import sanitize_species_value

ROOT = Path("/home/user/shenyaxuan/Radiolaria_Production")
SCOPE = ROOT / "work" / "manifests" / "rescue_scope.json"
OUTDIR = ROOT / "work" / "vision_rescue"
MAX_CONCURRENT = 3
MAX_OUTPUT_TOKENS = 8000  # GLM thinking 吃预算,2048 会截空(冒烟实证)

PLATE_HEAD_RE = re.compile(
    r"(图版\s*\d+\s*说明|图版说明|explanation\s+of\s+plates?|plates?\s+\d+)"
    r"|^(?:固版|圄版|图版)\s*\d+",
    re.IGNORECASE,
)
FIGHEAD_RE = re.compile(
    r"^(?:fig|fig\.|figs|plate|pl\.|taf\.|abb|text-?fig|图版|图\s*\d)", re.IGNORECASE
)
SELF_REF_RE = re.compile(r"(图版|plate)\s*([0-9]+|[IVXLCDM]+)", re.IGNORECASE)
AUTHOR_YEAR_RE = re.compile(
    r"[A-Z][a-zA-Z\-\u00C0-\u017F]+(?:\s+(?:et|and|&)\s+[A-Z][a-zA-Z\-]+)*\s*,\s*(?:19|20)\d{2}"
)


def make_backend():
    s = load_llm_settings()
    return AnthropicCompatBackend(
        api_key=s.api_key,
        base_url=s.base_url,
        model=s.model,
        max_output_tokens=MAX_OUTPUT_TOKENS,
        max_concurrent=MAX_CONCURRENT,
        timeout_sec=300,
        max_retries=4,
        data_outbound_policy="api_redacted",
    )


def loose_json(result):
    """松散 JSON 解析:raw_text 或 thinking 里取最后一个可解析 {...} 块。"""
    for src in (result.get("raw_text") or "", result.get("thinking") or ""):
        blocks = re.findall(r"\{[^{}]*\}", src, re.DOTALL)
        for b in reversed(blocks):
            try:
                return json.loads(b)
            except ValueError:
                continue
        m = re.search(r"\{.*\}", src, re.DOTALL)
        if m:
            try:
                return json.loads(m.group())
            except ValueError:
                pass
    return None


def load_od(pid):
    js = glob.glob(f"{ROOT}/output/od_output/{pid}/*.json")
    if not js:
        return None, []
    d = json.load(open(js[0], encoding="utf-8"))
    paras = []

    def walk(o, page=None):
        if isinstance(o, dict):
            pg = o.get("page number", page)
            c = o.get("content")
            if isinstance(c, str) and c.strip():
                paras.append((c.strip(), pg))
            for v in o.values():
                walk(v, pg)
        elif isinstance(o, list):
            for x in o:
                walk(x, page)

    walk(d.get("kids") or [])
    img_dirs = glob.glob(f"{ROOT}/output/od_output/{pid}/*_images")
    imgs = []
    if img_dirs and os.listdir(img_dirs[0]):
        img_dir = img_dirs[0]

        def collect(o):
            if isinstance(o, dict):
                src = o.get("source")
                if src and "imageFile" in str(src):
                    imgs.append(
                        {
                            "path": os.path.join(img_dir, os.path.basename(str(src))),
                            "page": o.get("page number"),
                        }
                    )
                for v in o.values():
                    collect(v)
            elif isinstance(o, list):
                for x in o:
                    collect(x)

        collect(d.get("kids") or [])
    # 去重保序
    seen = set()
    uniq = []
    for im in imgs:
        if im["path"] not in seen and os.path.exists(im["path"]):
            seen.add(im["path"])
            uniq.append(im)
    return d, paras, uniq


# ---------------- 通道② 文本:图注说明节定位 + 引用重建 ----------------


def locate_caption_section(backend, paras):
    """定位本书图注说明节:heading 锚点优先,否则 LLM 判段落群。返回 (start_idx, end_idx) 或 None。"""
    for i, (p, _) in enumerate(paras):
        if PLATE_HEAD_RE.search(p[:40]):
            return i, len(paras)
    # LLM 兜底:取文本后 40% 段落判是否含说明节
    tail = paras[max(0, int(len(paras) * 0.6)) :]
    sample = "\n".join(p[:200] for p, _ in tail)[:3000]
    if len(sample) < 100:
        return None
    res = backend.infer_text(
        system_prompt="You output ONLY a JSON object.",
        user_prompt=(
            "Does this text from a paleontology monograph contain a PLATE-EXPLANATION "
            "section (per-plate caption lists mapping figure numbers to species, e.g. "
            "'Plate 12: 1-8. Genus species ...')? Answer ONLY JSON: "
            '{"has_section": true/false, "starts_with_excerpt": "<first 60 chars of the '
            'section, copied exactly from the text>"}\n\nTEXT:\n' + sample
        ),
    )
    j = loose_json(res)
    if not j or not j.get("has_section"):
        return None
    needle = (j.get("starts_with_excerpt") or "").strip()[:50]
    if needle:
        for i, (p, _) in enumerate(paras):
            if needle[:30] in p:
                return i, len(paras)
    return None


def rebuild_citations(backend, text_block, raw_for_anchor):
    """LLM 重建引用 + 子序列锚点校验(反幻觉硬闸)。"""
    res = backend.infer_text(
        system_prompt="You output ONLY a JSON object.",
        user_prompt=(
            "This text is an excerpt from a paleontology monograph. Find every "
            "association between a radiolarian SPECIES and THIS monograph's own "
            "figure/plate numbers (e.g. '图版 11, 图 44' or 'Fig. 12: Genus species' or "
            "'1-8. Genus species ... ×200'). Ignore synonymy lists that cite OTHER "
            "papers (they carry 'Author, year, pl. X, fig. Y'). If this excerpt has no "
            "species-figure associations, output an empty list. Output ONLY JSON: "
            '{"citations": [{"species": "Genus species", "plate": "11", "figs": "44"}]} '
            "(plate may be empty string when the monograph numbers figures continuously)\n\n"
            f"TEXT:\n{text_block[:3500]}"
        ),
    )
    j = loose_json(res)
    if not j:
        return [], 0, 0
    kept, hallucinated, total = [], 0, 0
    compact_raw = re.sub(r"\s+", "", raw_for_anchor)
    for c in j.get("citations") or []:
        total += 1
        sp = str(c.get("species") or "").strip()
        if not sp:
            continue
        # 反幻觉硬闸:恢复的物种名 strip 空格后必须子串命中原文
        if re.sub(r"\s+", "", sp).lower() not in compact_raw.lower():
            hallucinated += 1
            continue
        kept.append((sp, str(c.get("plate") or "").strip(), str(c.get("figs") or "").strip()))
    return kept, hallucinated, total


def expand_figs(figs):
    """'1-8' → [1..8]; '4, 5' → [4,5]; '21' → [21]。"""
    out = []
    for part in re.split(r"[,;，；]", figs or ""):
        part = part.strip()
        m = re.match(r"^(\d+)\s*[-–—]\s*(\d+)$", part)
        if m:
            a, b = int(m.group(1)), int(m.group(2))
            if 0 < a <= b <= 200:
                out.extend(str(x) for x in range(a, b + 1))
        elif re.match(r"^\d+$", part):
            out.append(str(int(part)))
    return out


def text_channel(backend, paras, pid=None):
    cache = OUTDIR / f"{pid}_textcit.json" if pid else None
    if cache and cache.exists():
        try:
            return (
                {
                    (k[0], k[1]): set(v)
                    for k, v in json.loads(cache.read_text(encoding="utf-8")).items()
                },
                {"cached": True},
                0,
                0,
            )
        except (ValueError, KeyError):
            pass
    sec = locate_caption_section(backend, paras)
    if sec:
        s_i, e_i = sec
        section_paras = [p for p, _ in paras[s_i:e_i]]
        mode = "section"
    else:
        # 退化路径:无集册说明节 → 全文分块让 LLM 自行找物种-图-图号
        # 关联(信任 LLM 理解力正是本方案初衷;段落过滤会漏掉中文等
        # "标题+内容分离"排版)
        section_paras = [p for p, _ in paras]
        mode = "full_text_blocks"
        if not section_paras:
            return {}, {"no_section": 1, "mode": mode}, 0, 0
    full = "\n".join(section_paras)
    cit_map = {}
    stats = {"blocks": 0, "mode": mode}
    hallucinated = total = 0
    BUCKET = 3200
    block, blocks = [], []
    cur = 0
    for p in section_paras:
        block.append(p)
        cur += len(p)
        if cur >= BUCKET:
            blocks.append("\n".join(block))
            block, cur = [], 0
    if block:
        blocks.append("\n".join(block))

    def _rebuild(b):
        try:
            return rebuild_citations(backend, b, full)
        except Exception:
            return [], 0, 0

    with ThreadPoolExecutor(max_workers=MAX_CONCURRENT) as pool:
        for got, h, t in pool.map(_rebuild, blocks):
            stats["blocks"] += 1
            hallucinated += h
            total += t
            for sp, pl, figs in got:
                fig_list = expand_figs(figs)
                pn = re.sub(r"\D", "", pl or "")
                for f in fig_list:
                    key = (int(pn) if pn else None, f)
                    cit_map.setdefault(key, set()).add(sp)
    if cache:
        cache.write_text(
            json.dumps({json.dumps(k): sorted(v) for k, v in cit_map.items()}, ensure_ascii=False),
            encoding="utf-8",
        )
    return cit_map, stats, hallucinated, total


# ---------------- 通道① 视觉:判页 + 图版页读号 ----------------

VIS_PROMPT = (
    "This is a scanned page from a paleontology monograph. If it is a SPECIMEN PLATE "
    "(photo plate with numbered fossil figures), read the plate number and every figure "
    "number printed on it, plus any printed species labels. Output ONLY JSON:\n"
    '{"is_plate": true, "plate_no": "11", "fig_nos": ["44", "45"], '
    '"printed_species": ["Genus species"]}.\n'
    "If it is body text / references / chart / cover, output ONLY: "
    '{"is_plate": false}'
)


def vision_channel(backend, imgs, pid=None):
    cache = OUTDIR / f"{pid}_vision.json" if pid else None
    if cache and cache.exists():
        try:
            return json.loads(cache.read_text(encoding="utf-8"))
        except ValueError:
            pass

    def _judge(im):
        try:
            pil = Image.open(im["path"]).convert("RGB")
            if max(pil.size) > 1100:
                r = 1100 / max(pil.size)
                pil = pil.resize((int(pil.width * r), int(pil.height * r)))
        except Exception:
            return None
        res = backend.infer_panel(
            panel_image=pil,
            caption_text="",
            ocr_labels=[],
            system_prompt="You output ONLY a JSON object.",
            user_prompt=VIS_PROMPT,
        )
        j = loose_json(res)
        if not j or not j.get("is_plate"):
            return None
        figs = [str(x) for x in (j.get("fig_nos") or []) if str(x).strip().isdigit()]
        return {
            "path": im["path"],
            "page": im.get("page"),
            "plate_no": str(j.get("plate_no") or "").strip(),
            "figs": figs,
            "printed_species": [str(x) for x in (j.get("printed_species") or []) if x],
        }

    plates = []
    with ThreadPoolExecutor(max_workers=MAX_CONCURRENT) as pool:
        for r in pool.map(_judge, imgs):
            if r:
                plates.append(r)
    if cache:
        cache.write_text(json.dumps(plates, ensure_ascii=False), encoding="utf-8")
    return plates


# ---------------- join + 落行 ----------------


def build_rows(pid, cit_map, plates):
    rows = []
    plate_no_by_path = {}
    for pl in plates:
        pn = re.sub(r"\D", "", pl.get("plate_no") or "")
        plate_no_by_path[pl["path"]] = pn or None
        # 无 plate_no 时按页序补(说明节之后第几张图版)
    used_pairs = set()
    for pl in plates:
        pn = plate_no_by_path[pl["path"]]
        for fig in pl["figs"]:
            key = (pn, fig)
            species_set = cit_map.get(key)
            if species_set is None and pn is None:
                # plate 号缺失:尝试任意 plate 的同 fig(仅当唯一)
                cands = {sp for (p, f), sps in cit_map.items() if f == fig for sp in sps}
                if len(cands) == 1:
                    species_set = cands
            if not species_set:
                continue
            for sp in sorted(species_set):
                pair = (pl["path"], fig, sp)
                if pair in used_pairs:
                    continue
                used_pairs.add(pair)
                md = {
                    "extraction_method": "vision_rescue",
                    "extraction_source": "vision_rescue",
                    "needs_review": True,
                    "review_reasons": ["vision_read_from_image", "caption_reconstructed"],
                    "page_index": pl.get("page"),
                }
                rows.append(
                    {
                        "paper_id": pid,
                        "figure_id": f"vr_{pid[:12]}_p{pl.get('page')}",
                        "panel_id": f"fig{fig}",
                        "species": sp,
                        "label_text": f"fig.{fig}",
                        "panel_path": pl["path"],
                        "bbox": None,
                        "confidence": 0.45,
                        "caption_snippet": None,
                        "ocr_text": None,
                        "metadata": md,
                    }
                )
    # 病型 B 兜底:图版页印刷标签但图注无引用
    for pl in plates:
        pn = plate_no_by_path[pl["path"]]
        for sp in pl.get("printed_species", []):
            if not any(r["species"] == sp and r["panel_path"] == pl["path"] for r in rows):
                rows.append(
                    {
                        "paper_id": pid,
                        "figure_id": f"vr_{pid[:12]}_p{pl.get('page')}",
                        "panel_id": None,
                        "species": sp,
                        "label_text": None,
                        "panel_path": pl["path"],
                        "bbox": None,
                        "confidence": 0.35,
                        "caption_snippet": None,
                        "ocr_text": None,
                        "metadata": {
                            "extraction_method": "vision_rescue",
                            "extraction_source": "vision_rescue",
                            "needs_review": True,
                            "review_reasons": ["vision_read_from_image", "plate_label_no_caption"],
                            "page_index": pl.get("page"),
                        },
                    }
                )
    return rows


def process_one(backend, pid):
    out_path = OUTDIR / f"{pid}.json"
    if out_path.exists():
        return pid, "cached"
    d, paras, imgs = load_od(pid)
    if not imgs:
        out_path.write_text(
            json.dumps({"pid": pid, "rows": [], "note": "no images"}, ensure_ascii=False),
            encoding="utf-8",
        )
        return pid, "no-images"
    cit_map, tstats, hallucinated, total = {}, {}, 0, 0
    try:
        cit_map, tstats, hallucinated, total = text_channel(backend, paras, pid=pid)
    except Exception as e:
        tstats = {"text_error": f"{type(e).__name__}: {str(e)[:100]}"}
    try:
        plates = vision_channel(backend, imgs, pid=pid)
    except Exception as e:
        plates = []
        tstats["vision_error"] = f"{type(e).__name__}: {str(e)[:100]}"
    rows = build_rows(pid, cit_map, plates)
    # sanitize 把关(12 类封闭域规则;drop 即丢弃)
    kept = []
    for r in rows:
        res = sanitize_species_value(str(r["species"]), caption=r.get("caption_snippet") or "")
        if res.action == "drop":
            continue
        r["species"] = res.species or r["species"]
        kept.append(r)
    out_path.write_text(
        json.dumps(
            {
                "pid": pid,
                "n_rows": len(kept),
                "rows": kept,
                "stats": {
                    "citations": len(cit_map),
                    "plates": len(plates),
                    "hallucinated": hallucinated,
                    "citations_total": total,
                    **tstats,
                },
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return (
        pid,
        f"{len(kept)} rows (cite={len(cit_map)} halluc={hallucinated}/{total} plates={len(plates)})",
    )


def main():
    limit = 0
    only = None
    args = sys.argv[1:]
    if "--limit" in args:
        limit = int(args[args.index("--limit") + 1])
    if "--pids" in args:
        only = set(Path(args[args.index("--pids") + 1]).read_text().split())
    scope = json.load(open(SCOPE, encoding="utf-8"))
    pids = scope["types"]["typeA_text_recoverable"] + scope["types"]["typeB_visual_only"]
    if only:
        # 2026-10-01: --pids 为权威名单(可直接指定 scope 外的论文,
        # 如从未 checkpoint 的超巨书),不再与 scope 求交集
        extra = [p for p in only if p not in set(pids)]
        pids = pids + extra
    OUTDIR.mkdir(parents=True, exist_ok=True)
    print(f"rescue target: {len(pids)} papers", flush=True)
    backend = make_backend()
    t0 = time.time()
    n_done = 0
    with ThreadPoolExecutor(max_workers=MAX_CONCURRENT) as pool:
        futs = {pool.submit(process_one, backend, p): p for p in pids[:limit] or pids}
        for fut in as_completed(futs):
            pid, msg = fut.result()
            n_done += 1
            if n_done % 10 == 0 or "rows" in str(msg):
                rate = n_done / (time.time() - t0) * 60
                eta = (len(pids) - n_done) / max(rate, 0.1)
                print(
                    f"[{n_done}/{len(pids)}] {pid[:10]}: {msg} | {rate:.1f}篇/分 ETA {eta:.0f}分",
                    flush=True,
                )
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
