#!/usr/bin/env python3
"""R5b:LLM 物种-证据全量溯源校验(离线,不碰生产)。

对 matches_final_enriched.jsonl 中 species 非空的每一行,把
[caption_snippet + ocr_text] 作为证据交给 LLM,判定该物种名是否
被证据支持。回答科研最关心的问题:"这个物种名可信吗、能溯源吗"。

输出: production/llm_species_evidence_verdicts.jsonl 侧车文件
      {row_key, species, verdict: supported|contradicted|not_found|uncertain, reason}
断点续跑: 已判定的 row_key 跳过。

反过拟合: LLM 只回答"证据里有没有这个名",不引入词表;判定分四档而非
二值,uncertain 落回 needs_review 语义。

并发 8,~35k 行预计 3-4 小时。
"""

import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from prod_root import PROD_ROOT  # noqa: E402

from rlpe.llm_backends import AnthropicCompatBackend
from rlpe.llm_settings import load_llm_settings

# 2026-12-14 (scripts P2-7): see production/prod_root.py.
ROOT = PROD_ROOT
SRC = ROOT / "work" / "manifests" / "matches_final_enriched.jsonl"
OUT = ROOT / "work" / "manifests" / "llm_species_evidence_verdicts.jsonl"
MAX_CONCURRENT = 8
LIMIT = int(sys.argv[1]) if len(sys.argv) > 1 else 0  # 0=全量; 冒烟测试传小值

PROMPT = (
    "You are a micropaleontology data auditor. Given EVIDENCE (a plate caption "
    "snippet and/or OCR text from a paleontology paper) and a SPECIES name that "
    "an extraction pipeline attributed to this plate, judge whether the evidence "
    "supports the species attribution.\n"
    "Rules:\n"
    "- 'supported': the species name (genus, or genus+epithet, allowing minor OCR "
    "spelling noise) appears in the evidence\n"
    "- 'not_found': the species name does not appear; evidence discusses other taxa\n"
    "- 'contradicted': evidence explicitly indicates this is not a taxon page "
    "(e.g. caption is a journal header, or text says 'not a radiolarian')\n"
    "- 'uncertain': evidence too short/garbled to judge\n"
    'Respond with strict JSON only: {"verdict": "supported|not_found|contradicted|uncertain", '
    '"reason": "<one short sentence>"}'
)


def make_backend():
    settings = load_llm_settings()
    return AnthropicCompatBackend(
        api_key=settings.api_key,
        base_url=settings.base_url,
        model=settings.model,
        max_concurrent=MAX_CONCURRENT,
        timeout_sec=45,
        max_retries=3,
        data_outbound_policy="api_redacted",
    )


def judge_one(backend, item):
    evidence = (item["caption"] or "")[:1200]
    ocr = (item["ocr"] or "")[:800]
    user = f"EVIDENCE:\n{evidence}\n\nOCR TEXT:\n{ocr}\n\nSPECIES: {item['species']}"
    try:
        result = backend.infer_text(system_prompt=PROMPT, user_prompt=user)
        raw = result.get("raw_text") or ""
        m = re.search(r"\{[^{}]*\}", raw, re.DOTALL)
        if not m:
            return item["key"], "uncertain", "no-json-reply"
        parsed = json.loads(m.group())
        v = str(parsed.get("verdict", "uncertain")).lower().strip()
        if v not in ("supported", "not_found", "contradicted", "uncertain"):
            v = "uncertain"
        reason = str(parsed.get("reason", ""))[:200]
        return item["key"], v, reason
    except Exception as e:
        return item["key"], "uncertain", f"error:{type(e).__name__}"


def main() -> None:
    # 读侧车已判定键(断点续跑)
    done: set[str] = set()
    if OUT.exists():
        with OUT.open(encoding="utf-8") as fh:
            for line in fh:
                try:
                    done.add(json.loads(line)["key"])
                except Exception:
                    pass

    # 收集待判定行
    items = []
    n_species = 0
    with SRC.open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except ValueError:
                continue
            sp = (r.get("species") or "").strip()
            if not sp:
                continue
            n_species += 1
            key = f"{r.get('paper_id')}|{r.get('figure_id')}|{r.get('panel_id')}|{sp}"
            if key in done:
                continue
            items.append(
                {
                    "key": key,
                    "species": sp,
                    "caption": r.get("caption_snippet") or "",
                    "ocr": r.get("ocr_text") or "",
                }
            )
    if LIMIT:
        items = items[:LIMIT]
    print(f"species 行 {n_species}, 已判定 {len(done)}, 待判定 {len(items)}", flush=True)

    if not items:
        print("nothing to do")
        return

    backend = make_backend()
    t0 = time.time()
    n_done = 0
    verdicts = {}
    with OUT.open("a", encoding="utf-8") as out:
        with ThreadPoolExecutor(max_workers=MAX_CONCURRENT) as pool:
            futs = [pool.submit(judge_one, backend, it) for it in items]
            for fut in as_completed(futs):
                key, v, reason = fut.result()
                verdicts[key] = v
                n_done += 1
                out.write(
                    json.dumps(
                        {"key": key, "verdict": v, "reason": reason},
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                if n_done % 500 == 0:
                    out.flush()
                    rate = n_done / (time.time() - t0)
                    eta = (len(items) - n_done) / max(rate, 0.1) / 60
                    dist = {
                        k: list(verdicts.values()).count(k)
                        for k in ("supported", "not_found", "contradicted", "uncertain")
                    }
                    print(
                        f"{n_done}/{len(items)}  {rate:.1f}/s  ETA {eta:.0f}min  {dist}", flush=True
                    )
    print(
        json.dumps(
            {
                k: list(verdicts.values()).count(k)
                for k in ("supported", "not_found", "contradicted", "uncertain")
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
