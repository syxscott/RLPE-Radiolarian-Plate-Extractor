#!/usr/bin/env python3
"""Phase 1:漏提取范围圈定 —— 把"仍零"集合过滤成真漏救援清单。

反过拟合:学科词(radiolaria/diatom/foraminifera)是教科书级封闭域分类词;
"全文无 radiolaria 词"是通用主题判定规则;零 corpus 字符串。

输入:补跑后仍零的论文(有 od_output,不在有数据集合,checkpoint 已 done)
输出:work/manifests/rescue_scope.json
      {pids_by_type: {"typeA_text_recoverable": [...], "typeB_visual_only": [...],
                      "excluded": {reason: [pid...]}}}
"""

import glob
import json
import os
import re
from collections import Counter
from pathlib import Path

ROOT = Path("/home/user/shenyaxuan/Radiolaria_Production")
OUT = ROOT / "work" / "manifests" / "rescue_scope.json"

RADI_RE = re.compile(r"radiolar(?:ia|ian|s)\b", re.IGNORECASE)
DIATOM_RE = re.compile(
    r"(?:diatom|bacillariophy|nitzschia|chaetoceros|thalassiosira|"
    r"actinoptychus|asterionellopsis|coscinodiscus)",
    re.IGNORECASE,
)
FORAM_RE = re.compile(r"(?:foraminif|globigerin|orbulina)", re.IGNORECASE)
FIGHEAD_RE = re.compile(
    r"^(?:fig|fig\.|figs|plate|pl\.|taf\.|abb|text-?fig|图版|图\s*\d)", re.IGNORECASE
)


def od_text_and_images(pid):
    js = glob.glob(f"{ROOT}/output/od_output/{pid}/*.json")
    if not js:
        return None, 0, []
    try:
        d = json.load(open(js[0], encoding="utf-8"))
    except Exception:
        return None, 0, []
    paras = []

    def walk(o):
        if isinstance(o, dict):
            c = o.get("content")
            if isinstance(c, str) and c.strip():
                paras.append(c.strip())
            for v in o.values():
                walk(v)
        elif isinstance(o, list):
            for x in o:
                walk(x)

    walk(d.get("kids") or [])
    img_dirs = glob.glob(f"{ROOT}/output/od_output/{pid}/*_images")
    imgs = []
    if img_dirs and os.listdir(img_dirs[0]):
        img_dir = img_dirs[0]
        imgs = [(f, os.path.getsize(os.path.join(img_dir, f))) for f in os.listdir(img_dir)]
    return "\n".join(paras), len(imgs), imgs


def main():
    done = {os.path.basename(p)[:-5] for p in glob.glob(str(ROOT / "work/_checkpoints/*.done"))}
    old_papers = set()
    with (ROOT / "work/manifests/matches_final.jsonl").open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except ValueError:
                continue
            old_papers.add(r.get("paper_id"))
    cur = set()
    with (ROOT / "work/manifests/matches.jsonl").open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except ValueError:
                continue
            md = r.get("metadata") or {}
            if md.get("extraction_source") in ("zero_rows", "od_failed", "stub"):
                continue
            cur.add(r.get("paper_id"))
    od_pids = {
        d.rstrip("/").rsplit("/", 1)[1] for d in glob.glob(str(ROOT / "output/od_output/*/"))
    }
    still_zero = sorted((od_pids - old_papers) & done - cur)

    types = {"typeA_text_recoverable": [], "typeB_visual_only": []}
    excluded = Counter()
    excluded_pids = {}
    for pid in still_zero:
        text, n_img, imgs = od_text_and_images(pid)
        if text is None:
            excluded["od_broken"] += 1
            excluded_pids.setdefault("od_broken", []).append(pid)
            continue
        if n_img == 0:
            excluded["no_images"] += 1
            excluded_pids.setdefault("no_images", []).append(pid)
            continue
        n_radiolaria = len(RADI_RE.findall(text)) if text else 0
        if n_radiolaria == 0:
            if text and DIATOM_RE.search(text):
                excluded["diatom_paper"] += 1
                excluded_pids.setdefault("diatom_paper", []).append(pid)
            elif text and FORAM_RE.search(text):
                excluded["foram_paper"] += 1
                excluded_pids.setdefault("foram_paper", []).append(pid)
            else:
                excluded["non_radiolaria_text"] += 1
                excluded_pids.setdefault("non_radiolaria_text", []).append(pid)
            continue
        # 有放射虫内容:文本层是否含图注样式段落(可文本重建)?
        paras = [p for p in (text or "").split("\n") if p.strip()]
        has_caption_paras = any(FIGHEAD_RE.match(p[:12]) for p in paras)
        if text and len(text) >= 500 and has_caption_paras:
            types["typeA_text_recoverable"].append(pid)
        else:
            types["typeB_visual_only"].append(pid)

    report = {
        "n_still_zero": len(still_zero),
        "typeA_text_recoverable": len(types["typeA_text_recoverable"]),
        "typeB_visual_only": len(types["typeB_visual_only"]),
        "excluded": dict(excluded),
        "note": "typeA=双通道(视觉+图注重建); typeB=仅视觉兜底; excluded=正确拒绝不救",
    }
    OUT.write_text(
        json.dumps(
            {"report": report, "types": types, "excluded_pids": excluded_pids},
            ensure_ascii=False,
            indent=1,
        ),
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
