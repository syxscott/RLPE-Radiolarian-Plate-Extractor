#!/usr/bin/env python3
"""LLM 在线属名词典: 对结构合法但属名不在典的唯一属名做批量 LLM 判别。

- 输入: /tmp/species_distinct.jsonl (全量去重物种组合) + /tmp/genus_vocab.json (1,826 已知属)
- 输出: production/genus_llm_verdicts.json {"genus_name": "yes|no|uncertain"}
- 断点续跑: 已有 verdicts 的属名跳过, 不重复调 LLM
"""

import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, "/home/user/shenyaxuan/RLPE-Radiolarian-Plate-Extractor/src")
from rlpe.llm_backends import AnthropicCompatBackend
from rlpe.llm_settings import load_llm_settings

VOCAB_PATH = Path("/tmp/genus_vocab.json")  # nosec B108 - operator-machine scratch
DISTINCT_PATH = Path("/tmp/species_distinct.jsonl")  # nosec B108 - operator-machine scratch
VERDICTS_PATH = Path(
    "/home/user/shenyaxuan/Radiolaria_Production/production/genus_llm_verdicts.json"
)
BATCH_SIZE = 15
MAX_CONCURRENT = 4

GENUS_RE = r"[A-Z][a-z]{2,}"
SUBGENUS_RE = r"\([A-Z][a-z]{2,}\)"
SP_TOKEN = r"(?:sp|spp|cf|aff|gen)\.?"
LINNAEAN = [
    rf"^{GENUS_RE}(?:\s+{SUBGENUS_RE})?\s+[a-z][a-z\?\-]*(?:\s+[a-z][a-z\?\-]*)?$",
    rf"^{GENUS_RE}(?:\s+{SUBGENUS_RE})?\s+(?:{SP_TOKEN}\.?\s*(?:[a-z\-]+|\?|[A-Z])?(?:\s+[a-z\-]+)?)?$",
    rf"^{GENUS_RE}(?:\s+{SUBGENUS_RE})?$",
    r"^[A-Z]\.\s*[a-z][a-z\-]+$",
    r"^(?:cf|aff|sp)\.?\s+[a-z][a-z\?\-]*$",
    rf"^{GENUS_RE}\?\s+[a-z][a-z\-]*$",
    rf"^{GENUS_RE}\s+[a-z][a-z\-]*\?$",
]
HARD_REJECT = re.compile(
    r"https?://|www\.|cnki|jstor|all rights|[\u4e00-\u9fff\u0400-\u04FF]", re.I
)

SYSTEM_PROMPT = (
    "You are a micropaleontology expert specializing in radiolaria (polycystine). "
    "For each candidate genus name below, determine if it is a valid published radiolarian genus. "
    "Consider: valid genera include those from Haeckel, Riedel, Sanfilippo, Dumitrica, De Wever, "
    "Nakaseko, Nishimura, Blome, Pessagno, and other established taxonomists. "
    'Respond with strict JSON only: {"genus_name": "yes|no|uncertain", ...}'
)


def species_tier_raw(sp):
    """Pre-Plan-A tier: 'pass' / 'suspect' / 'reject' / 'none'"""
    s = sp.strip()
    if not s:
        return "none"
    if HARD_REJECT.search(s):
        return "reject"
    for pat in LINNAEAN:
        if re.match(pat, s):
            return "pass"
    return "suspect"


def collect_suspect_genera():
    """收集结构合法但属名不在典的唯一属名(含行数以便排序优先级)。"""
    vocab = set(json.load(open(VOCAB_PATH)))
    from collections import Counter

    genera: dict = {}
    genera_count = Counter()
    with open(DISTINCT_PATH) as f:
        for line in f:
            d = json.loads(line)
            sp = d["sp"]
            if species_tier_raw(sp) != "pass":
                continue
            toks = sp.split()
            if not toks:
                continue
            genus = toks[0].split("(")[0].rstrip("?").lower()
            if genus in vocab or len(genus) < 3 or not genus.isalpha():
                continue
            genera_count[genus] += d["n"]
    return genera_count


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


def batch_judge(backend, genera_batch):
    """一次 LLM 调用判别一批属名, 返回 {genus: verdict}"""
    user_lines = "\n".join(f"{i + 1}. {g}" for i, g in enumerate(genera_batch))
    result = backend.infer_text(
        system_prompt=SYSTEM_PROMPT,
        user_prompt=f"Classify each genus name:\n{user_lines}",
    )
    raw = result.get("raw_text") or ""
    # 提取 JSON
    m = re.search(r"\{[^{}]+\}", raw, re.DOTALL)
    if not m:
        return {g: "uncertain" for g in genera_batch}
    try:
        parsed = json.loads(m.group())
    except json.JSONDecodeError:
        return {g: "uncertain" for g in genera_batch}
    verdicts = {}
    for g in genera_batch:
        v = parsed.get(g, parsed.get(g.lower(), parsed.get(g.capitalize(), "uncertain")))
        v = str(v).lower().strip()
        if v in ("yes", "no", "uncertain"):
            verdicts[g] = v
        else:
            verdicts[g] = "uncertain"
    return verdicts


def main():
    VERDICTS_PATH.parent.mkdir(parents=True, exist_ok=True)

    # 加载已有判定(断点续跑)
    verdicts = {}
    if VERDICTS_PATH.exists():
        verdicts = json.load(open(VERDICTS_PATH))
        print(f"已有判定: {len(verdicts)} 个属(断点续跑)")

    vocab = set(json.load(open(VOCAB_PATH)))
    suspect_genera = collect_suspect_genera()
    todo = [
        g for g in sorted(suspect_genera, key=lambda x: -suspect_genera[x]) if g not in verdicts
    ]
    print(f"需判别: {len(todo)} 属(已有 {len(verdicts)}, 词典 {len(vocab)})")

    if not todo:
        print("无待判别属名, 完成")
        return

    backend = make_backend()
    batches = [todo[i : i + BATCH_SIZE] for i in range(0, len(todo), BATCH_SIZE)]
    t0 = time.time()
    ok_calls = 0
    fail_calls = 0

    for bi, batch in enumerate(batches):
        verdicts_batch = batch_judge(backend, batch)
        verdicts.update(verdicts_batch)
        fail_calls += sum(1 for v in verdicts_batch.values() if v == "uncertain")
        ok_calls += len(batch) - fail_calls

        # 定期保存(断点续跑)
        if (bi + 1) % 10 == 0 or bi == len(batches) - 1:
            VERDICTS_PATH.write_text(json.dumps(verdicts, ensure_ascii=False, indent=1))
            el = time.time() - t0
            print(
                f"  batch {bi + 1}/{len(batches)} | 累计 {len(verdicts)} 属 | "
                f"yes={sum(1 for v in verdicts.values() if v == 'yes')} "
                f"no={sum(1 for v in verdicts.values() if v == 'no')} "
                f"uncertain={sum(1 for v in verdicts.values() if v == 'uncertain')} "
                f"| {el:.0f}s",
                flush=True,
            )

    backend.close()
    VERDICTS_PATH.write_text(json.dumps(verdicts, ensure_ascii=False, indent=1))

    yes = sum(1 for v in verdicts.values() if v == "yes")
    no = sum(1 for v in verdicts.values() if v == "no")
    unc = sum(1 for v in verdicts.values() if v == "uncertain")
    print(
        f"\n完成: {len(verdicts)} 属 | yes={yes}(入典) no={no}(拒绝) uncertain={unc}(保持 suspect)"
    )
    print(f"输出: {VERDICTS_PATH}")


if __name__ == "__main__":
    main()
