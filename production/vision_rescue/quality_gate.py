#!/usr/bin/env python3
"""quality_gate.py — gold 抽验发现的两类问题的自动根治(只标不删)。

通道① 图像统计(text_page_crop / blank_image):
  切图缩样后统计 white%(>235 亮度)/ dark%(<100)。
  gold 12 样本实测:text 页 white 78-84% & dark<6%;标本图 white 0.3-68%;
  blank 暗<1%。阈值取宽档:白>72% 且暗<8% → text_page_crop;
  暗<1% 且白<50% → blank_image。图像统计是纯结构信号,零字符串。
通道② 行级放射虫佐证(suspect_non_radiolarian):
  caption+ocr+panel_ocr 合并文本中 radiolaria 词频 = 0,且属名不在
  合成正典(gold_manual 148 ∪ LLM-yes 789)→ 标记不删(保守)。
通道③ 属名黑名单(non_radiolarian_taxon):
  属名在 genus_llm_verdicts 判 "no"(7,814 已确认非放射虫属)→ 降级。
黑名单是 LLM 判过的封闭域资产,非 corpus 字符串。

全部只标(needs_review=True + reason + image_trusted=False)不删行。
"""

import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, "/home/user/shenyaxuan/RLPE-Radiolarian-Plate-Extractor/src")
from PIL import Image

ROOT = Path("/home/user/shenyaxuan/Radiolaria_Production")
SRC = (
    Path(sys.argv[1])
    if len(sys.argv) > 1
    else ROOT / "work" / "manifests" / "matches_final_enriched_v3.jsonl"
)
OUT = (
    Path(sys.argv[2])
    if len(sys.argv) > 2
    else ROOT / "work" / "manifests" / "matches_final_enriched_v4.jsonl"
)
REPORT = ROOT / "work" / "manifests" / "quality_gate_report.json"
# 2026-10-21 (B2 fix): 资产文件缺失时不让 import 崩(门禁逻辑可被单测
# 导入;生产机上文件存在,行为不变)。
try:
    CANON = json.load(open(ROOT / "production/radiolarian_genus_canon.json"))
    LLM_V = json.load(open(ROOT / "production/genus_llm_verdicts.json"))
except (OSError, ValueError):
    CANON, LLM_V = [], {}
CANON_SET = {g.lower() for g in CANON} | {g.lower() for g, v in LLM_V.items() if v == "yes"}
NO_SET = {g.lower() for g, v in LLM_V.items() if v == "no"}
RADI_RE = re.compile(r"radiolar", re.IGNORECASE)
GENUS_RE = re.compile(r"^[A-Z][a-z]{2,}")


def mark_needs_review(md):
    """门禁判定胜出:把 needs_review 升级为"待复核"。

    2026-10-21 (B2 fix): 原实现用 ``md.setdefault("needs_review", True)``,
    而 setdefault 只在键不存在时写入 —— 已被上游(强信号门等)写成 False
    的行不会被升级,门禁判定的结果被先写入的 False 覆盖,未复核数据
    混进 *_clean.csv 免复核交付物。门禁判定必须赢。
    已是非空 list/tuple 的行本身就是"待复核"形态,保留原有明细。
    """
    cur = md.get("needs_review")
    if isinstance(cur, (list, tuple, set)) and cur:
        return
    md["needs_review"] = True


def image_stats(path):
    try:
        with Image.open(path) as im:
            im = im.convert("L")
            im.thumbnail((400, 400))
            px = list(im.getdata())
    except Exception:
        return None
    n = len(px)
    if not n:
        return None
    white = sum(1 for v in px if v > 235) / n
    dark = sum(1 for v in px if v < 100) / n
    return white, dark


def main():
    stats = Counter()
    n = 0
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
            md["image_trusted"] = True  # 默认可信,gate 命中才降

            # 通道① 图像统计
            pp = r.get("panel_path")
            st = image_stats(pp) if pp else None
            if st:
                white, dark = st
                if white > 0.72 and dark < 0.08:
                    md["image_trusted"] = False
                    mark_needs_review(md)
                    reasons = list(md.get("review_reasons") or [])
                    if "text_page_crop" not in reasons:
                        reasons.append("text_page_crop")
                    md["review_reasons"] = reasons
                    stats["text_page_crop"] += 1
                elif dark < 0.01 and white < 0.50:
                    md["image_trusted"] = False
                    mark_needs_review(md)
                    reasons = list(md.get("review_reasons") or [])
                    if "blank_image" not in reasons:
                        reasons.append("blank_image")
                    md["review_reasons"] = reasons
                    stats["blank_image"] += 1
                else:
                    stats["image_ok"] += 1

            # 通道②③ 属名判定
            sp = (r.get("species") or "").strip()
            if sp:
                gm = GENUS_RE.match(sp)
                genus = gm.group(0).lower() if gm else ""
                if genus in NO_SET:
                    mark_needs_review(md)
                    reasons = list(md.get("review_reasons") or [])
                    if "non_radiolarian_taxon" not in reasons:
                        reasons.append("non_radiolarian_taxon")
                    md["review_reasons"] = reasons
                    stats["non_radiolarian_taxon"] += 1
                else:
                    merged = " ".join(
                        filter(
                            None,
                            [
                                r.get("caption_snippet"),
                                r.get("ocr_text"),
                                (r.get("metadata") or {}).get("panel_ocr_text"),
                            ],
                        )
                    )
                    if genus and genus not in CANON_SET and not RADI_RE.search(merged):
                        mark_needs_review(md)
                        reasons = list(md.get("review_reasons") or [])
                        if "suspect_non_radiolarian" not in reasons:
                            reasons.append("suspect_non_radiolarian")
                        md["review_reasons"] = reasons
                        stats["suspect_non_radiolarian"] += 1
                    else:
                        stats["genus_ok"] += 1
            out.write(json.dumps(r, ensure_ascii=False) + "\n")
    REPORT.write_text(
        json.dumps({"n_rows": n, **dict(stats)}, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    print(json.dumps({"n_rows": n, **dict(stats)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
