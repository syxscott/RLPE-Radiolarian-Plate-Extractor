#!/usr/bin/env python3
"""方案 B 冒烟:LLM 视觉直通(绕过图注解析)。

对漏提取论文的 OD 整页图像直接调 LLM 视觉,验证:
  1. 能否判"该页是否标本图版"
  2. 能否读出面板下方印刷的物种标签
  3. 返回质量(与文本层模糊对照)
"""

import glob
import json
import os
import sys

sys.path.insert(0, "/home/user/shenyaxuan/RLPE-Radiolarian-Plate-Extractor/src")
from PIL import Image

from rlpe.llm_backends import AnthropicCompatBackend
from rlpe.llm_settings import load_llm_settings

ROOT = "/home/user/shenyaxuan/Radiolaria_Production/output/od_output"

PROMPT = (
    "You are looking at a scanned page from a paleontology monograph "
    "(possibly radiolarian). Answer strictly in JSON:\n"
    '{"is_plate": true/false, "plate_kind": "specimen_plate|chart|text_page|other", '
    '"panels": [ {"label": "A", "species_labels_printed": ["Genus species", ...], '
    '"specimen_count": 3} ], '
    '"printed_species_on_page": ["all Genus species names printed anywhere on the page"], '
    '"note": "one short sentence"}\n'
    "Rules: read the printed labels under each figure/panel exactly as printed "
    "(they look like 'Genus species' or 'Genus sp.'); include scale bars as panels "
    "only if labeled; if the page is body text or a chart, is_plate=false."
)


def make_backend():
    s = load_llm_settings()
    return AnthropicCompatBackend(
        api_key=s.api_key,
        base_url=s.base_url,
        model=s.model,
        max_concurrent=2,
        timeout_sec=90,
        max_retries=2,
        data_outbound_policy="api_redacted",
    )


def pick_images(n):
    """病型 A 大部头 3 页 + 随机漏提取 2 篇各 2 页。"""
    picks = []
    big = glob.glob(f"{ROOT}/dcbf0123ee99*/*_images")
    if big:
        files = sorted(os.listdir(big[0]))
        # 取文件名数字间隔较大的 3 张(不同图版页)
        picks += [
            ("dcbf0123ee99(病型A大部头)", os.path.join(big[0], f))
            for f in [files[0], files[len(files) // 3], files[2 * len(files) // 3]]
        ]
    # 随机 2 篇(1-10 图的中位档次)
    done = {
        os.path.basename(p)[:-5]
        for p in glob.glob("/home/user/shenyaxuan/Radiolaria_Production/work/_checkpoints/*.done")
    }
    old = set()
    with open(
        "/home/user/shenyaxuan/Radiolaria_Production/work/manifests/matches_final.jsonl",
        encoding="utf-8",
    ) as f:
        for line in f:
            try:
                r = json.loads(line)
            except Exception:
                continue
            old.add(r.get("paper_id"))
    cur = set()
    with open(
        "/home/user/shenyaxuan/Radiolaria_Production/work/manifests/matches.jsonl", encoding="utf-8"
    ) as f:
        for line in f:
            try:
                r = json.loads(line)
            except Exception:
                continue
            md = r.get("metadata") or {}
            if md.get("extraction_source") in ("zero_rows", "od_failed", "stub"):
                continue
            cur.add(r.get("paper_id"))
    od_pids = {d.rstrip("/").rsplit("/", 1)[1] for d in glob.glob(f"{ROOT}/*/")}
    still = sorted((od_pids - old) & done - cur)
    taken = 0
    for pid in still:
        if taken >= 2:
            break
        dirs = glob.glob(f"{ROOT}/{pid}/*_images")
        if not dirs or not os.listdir(dirs[0]):
            continue
        files = sorted(os.listdir(dirs[0]))
        for f in files[:2]:
            picks.append((pid[:10], os.path.join(dirs[0], f)))
        taken += 1
    return picks[:n]


def main():
    picks = pick_images(7)
    backend = make_backend()
    for tag, path in picks:
        try:
            im = Image.open(path).convert("RGB")
            # 控制大小(长边压到 1400,足够读标签)
            if max(im.size) > 1400:
                r = 1400 / max(im.size)
                im = im.resize((int(im.width * r), int(im.height * r)))
            result = backend.infer_panel(
                panel_image=im,
                caption_text="",
                ocr_labels=[],
                system_prompt="You are a micropaleontology plate auditor. Output strict JSON only.",
                user_prompt=PROMPT,
            )
            parsed = {k: v for k, v in result.items() if k != "raw_text"}
            print(f"\n=== {tag} :: {os.path.basename(path)}")
            print(json.dumps(parsed, ensure_ascii=False, indent=1)[:900])
        except Exception as e:
            print(
                f"\n=== {tag} :: {os.path.basename(path)} ERROR {type(e).__name__}: {str(e)[:150]}"
            )


if __name__ == "__main__":
    main()
