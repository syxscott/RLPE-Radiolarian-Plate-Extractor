#!/usr/bin/env python3
"""GBDB 上传准备 Stage C(后半):LLM 仲裁权威源无法解决的属名 + 纠错候选确认。

- 属名(conflict/unresolved): 只判 yes/no/uncertain,不采信 LLM 给的拼写——
  yes 仅保留原名继续上传(flag=llm_genus_yes),no 则排除。防 LLM 造名。
- 纠错候选(GBIF 模糊修正): 只判"candidate 是否为 query 的可接受拼写",
  yes 才允许自动纠错(双源+LLM 三重确认)。
- 断点缓存 llm_verdicts.json;批量 15 名/次调用。
"""

import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, "/home/user/shenyaxuan/RLPE-Radiolarian-Plate-Extractor/src")
from rlpe.llm_backends import AnthropicCompatBackend  # noqa: E402
from rlpe.llm_settings import load_llm_settings  # noqa: E402

PREP = Path("/home/user/shenyaxuan/Radiolaria_Production/work/gbdb_prep")
QUEUE = PREP / "llm_queue.json"
OUTF = PREP / "llm_verdicts.json"
BATCH = 15

SYS = (
    "You are a micropaleontology expert specializing in polycystine Radiolaria "
    "taxonomy. You know the classical literature (Haeckel 1887, Campbell 1954, "
    "De Wever et al. 2001, etc.) and modern revisions. Answer with STRICT JSON only."
)


def make_backend():
    s = load_llm_settings()
    return AnthropicCompatBackend(
        api_key=s.api_key,
        base_url=s.base_url,
        model=s.model,
        max_output_tokens=8000,  # thinking 模式吃预算
        max_concurrent=4,
        timeout_sec=240,
        max_retries=3,
        data_outbound_policy="api_redacted",
    )


def parse_json_obj(text: str):
    if not text:
        return None
    try:
        return json.loads(text)
    except ValueError:
        m = re.search(r"\{.*\}", text, re.DOTALL)
        if m:
            try:
                return json.loads(m.group())
            except ValueError:
                return None
    return None


def main():
    queue = json.loads(QUEUE.read_text(encoding="utf-8"))
    verdicts = {}
    if OUTF.exists():
        verdicts = json.loads(OUTF.read_text(encoding="utf-8"))

    genus_todo = [g for g in queue["genus"] if f"genus:{g}" not in verdicts]
    corr_todo = [c for c in queue["correction"] if f"corr:{c['query']}" not in verdicts]
    print(
        f"待仲裁: 属 {len(genus_todo)} | 纠错 {len(corr_todo)}(已缓存 {len(verdicts)})", flush=True
    )
    bk = make_backend()

    def call(user_prompt: str):
        r = bk.infer_text(SYS, user_prompt)
        return parse_json_obj(r.get("text") or "") or {}

    t0 = time.time()
    n_call = 0
    for i in range(0, len(genus_todo), BATCH):
        batch = genus_todo[i : i + BATCH]
        listing = "\n".join(f"{k + 1}. {g}" for k, g in enumerate(batch))
        user = (
            "For each candidate genus name below, decide whether it is a valid "
            "radiolarian (polycystine) genus name.\n"
            'Respond ONLY: {"verdicts": {"<name>": "yes|no|uncertain"}}\n\n' + listing
        )
        d = call(user)
        vs = (d or {}).get("verdicts") or {}
        for g in batch:
            v = vs.get(g) or vs.get(str(g).strip())
            verdicts[f"genus:{g}"] = v if v in ("yes", "no", "uncertain") else "uncertain"
        n_call += 1
        if n_call % 10 == 0:
            OUTF.write_text(json.dumps(verdicts, ensure_ascii=False, indent=1), encoding="utf-8")
            print(f"  genus {i + len(batch)}/{len(genus_todo)} {time.time() - t0:.0f}s", flush=True)

    for i in range(0, len(corr_todo), BATCH):
        batch = corr_todo[i : i + BATCH]
        listing = "\n".join(
            f"{k + 1}. '{c['query']}' -> '{c['candidate']}'" for k, c in enumerate(batch)
        )
        user = (
            "Each line is a possibly misspelled radiolarian species name and a "
            "candidate corrected spelling. Decide whether the candidate is an "
            "acceptable accepted spelling of the query (same taxon).\n"
            'Respond ONLY: {"verdicts": {"<query>": "yes|no|uncertain"}}\n\n' + listing
        )
        d = call(user)
        vs = (d or {}).get("verdicts") or {}
        for c in batch:
            v = vs.get(c["query"])
            verdicts[f"corr:{c['query']}"] = v if v in ("yes", "no", "uncertain") else "uncertain"
        n_call += 1
        if n_call % 10 == 0:
            OUTF.write_text(json.dumps(verdicts, ensure_ascii=False, indent=1), encoding="utf-8")
            print(f"  corr {i + len(batch)}/{len(corr_todo)} {time.time() - t0:.0f}s", flush=True)

    OUTF.write_text(json.dumps(verdicts, ensure_ascii=False, indent=1), encoding="utf-8")
    n_yes = sum(1 for k, v in verdicts.items() if v == "yes")
    n_no = sum(1 for k, v in verdicts.items() if v == "no")
    print(
        f"完成: 调用 {n_call} 次,yes={n_yes} no={n_no} uncertain={sum(1 for v in verdicts.values() if v == 'uncertain')}",
        flush=True,
    )


if __name__ == "__main__":
    main()
