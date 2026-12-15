#!/usr/bin/env python3
"""合成最终质量分档: 综合 Plan A 验证器 + LLM 属名/行级判别 → 每行加两个新字段。

- 读: work/manifests/matches.jsonl + genus_llm_verdicts.json + row_llm_verdicts.json + t2c_caption_verdicts.json
- 写: matches_tiered.jsonl (原字段 + metadata.species_tier + metadata.review_tier)
- 不改原始 matches.jsonl
"""

import json
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from prod_root import PROD_ROOT  # noqa: E402

SRC = PROD_ROOT / "work" / "manifests" / "matches.jsonl"
OUT = PROD_ROOT / "work" / "manifests" / "matches_tiered.jsonl"
GENUS_LL = PROD_ROOT / "production" / "genus_llm_verdicts.json"
ROW_LL = PROD_ROOT / "production" / "row_llm_verdicts.json"
T2C_LL = PROD_ROOT / "production" / "t2c_caption_verdicts.json"
# 2026-12-14 (scripts P2-7): /tmp is a machine-specific scratch path (on Windows
# it lands at the drive root) and the constant ignored every override. Read it
# from the environment, default inside the production tree.
VOCAB_PATH = Path(
    os.environ.get("RLPE_GENUS_VOCAB", str(PROD_ROOT / "work" / "genus_vocab.json"))
)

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


def species_tier(sp, vocab):
    """Plan A 三层验证: 'valid'(结构+词典) / 'suspect'(结构仅) / 'suspect_species'(无结构) / 'rejected'(硬) / 'none'"""
    s = sp.strip()
    if not s:
        return "none"
    if HARD_REJECT.search(s):
        return "rejected"
    for pat in LINNAEAN:
        if re.match(pat, s):
            toks = s.split()
            genus = toks[0].split("(")[0].rstrip("?").lower()
            if genus in vocab:
                return "valid"
            return "suspect"
    return "suspect_species"


def main():
    t0 = time.time()
    vocab = json.load(open(VOCAB_PATH))
    genus_ll = json.load(open(GENUS_LL)) if GENUS_LL.exists() else {}
    row_ll = json.load(open(ROW_LL)) if ROW_LL.exists() else {}
    t2c_ll = json.load(open(T2C_LL)) if T2C_LL.exists() else {}

    # 合并 LLM 属名判定到词典
    for g, v in genus_ll.items():
        if v == "yes":
            vocab[g] = 1

    n = 0
    tier_counts = Counter()
    review_counts = Counter()

    with open(SRC, encoding="utf-8") as f, open(OUT, "w", encoding="utf-8") as out:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except ValueError:
                continue
            md = r.get("metadata") or {}
            em = md.get("extraction_method") or "stub"
            sp = r.get("species") or ""
            nr = bool(md.get("needs_review"))
            reasons = (
                set(md.get("review_reasons") or [])
                if isinstance(md.get("review_reasons"), list)
                else set()
            )
            pp = r.get("panel_path")

            st = species_tier(sp, vocab)
            caption = r.get("caption_snippet") or ""

            # === review_tier 合成 ===
            if em == "stub" or not sp:
                review_tier = "excluded"
                species_tier_final = "no_species" if not sp else st

            elif em == "heuristic":
                llm_v = row_ll.get(sp)
                if llm_v == "yes":
                    review_tier = "association_pending"
                    species_tier_final = "heuristic_valid"
                elif llm_v == "no":
                    review_tier = "excluded"
                    species_tier_final = "rejected"
                elif st == "valid":
                    review_tier = "species_review"
                    species_tier_final = "heuristic_valid"
                else:
                    review_tier = "species_review"
                    species_tier_final = "heuristic_suspect"

            elif em == "llm_first":
                if st == "rejected":
                    review_tier = "excluded"
                    species_tier_final = "rejected"
                elif not nr:
                    review_tier = "trusted"
                    species_tier_final = "verified" if st == "valid" else "suspect_genus"
                else:
                    # 需复核行
                    hard_reasons = reasons & {
                        "low_confidence",
                        "positional_panel_association",
                        "cross_figure_linker_low_confidence",
                    }
                    soft_reasons = reasons - hard_reasons
                    genus = sp.split()[0].split("(")[0].rstrip("?").lower() if sp.split() else ""
                    genus_verdict = genus_ll.get(genus)

                    if st == "rejected":
                        review_tier = "excluded"
                        species_tier_final = "rejected"
                    elif st == "valid" and pp:
                        # 物种合法+有图
                        if not soft_reasons:
                            review_tier = "association_pending"
                            species_tier_final = "verified"
                        else:
                            review_tier = "species_review"
                            species_tier_final = "verified"
                    elif st == "valid" and not pp:
                        # 物种合法+无图(T2c): LLM 辅助判图注
                        pid = r.get("paper_id")
                        cap_vd = t2c_ll.get(pid, {}).get(sp)
                        if cap_vd == "yes" or sp.lower() in caption.lower():
                            review_tier = "association_pending"
                            species_tier_final = "verified"
                        elif cap_vd == "no":
                            review_tier = "species_review"
                            species_tier_final = "suspect_species"
                        else:
                            review_tier = "species_review"
                            species_tier_final = "verified"  # 结构+词典双过, 保守保留
                    elif st == "suspect":
                        # 结构合法但属名不在典: LLM 属名判定
                        if genus_verdict == "yes":
                            review_tier = "species_review"
                            species_tier_final = "suspect_genus"
                        elif genus_verdict == "no":
                            review_tier = "excluded"
                            species_tier_final = "rejected"
                        else:
                            review_tier = "species_review"
                            species_tier_final = "suspect_genus"
                    else:
                        # 结构不过正则(llm 的异常形态): LLM 行级判定
                        llm_v = row_ll.get(sp)
                        if llm_v == "yes":
                            review_tier = "species_review"
                            species_tier_final = "suspect_species"
                        elif llm_v == "no":
                            review_tier = "excluded"
                            species_tier_final = "rejected"
                        else:
                            review_tier = "species_review"
                            species_tier_final = "suspect_species"
            else:
                # 零行/失败 stub
                review_tier = "excluded"
                species_tier_final = "no_species"

            md["species_tier"] = species_tier_final
            md["review_tier"] = review_tier
            r["metadata"] = md
            out.write(json.dumps(r, ensure_ascii=False) + "\n")
            tier_counts[species_tier_final] += 1
            review_counts[review_tier] += 1
            n += 1
            if n % 20000 == 0:
                print(f"  ... {n} 行, {time.time() - t0:.0f}s", flush=True)

    print(f"\n完成: {n} 行, 用时 {time.time() - t0:.0f}s")
    print("\nspecies_tier 分布:")
    for k, v in tier_counts.most_common():
        print(f"  {v:7} ({v / n * 100:5.1f}%)  {k}")
    print("\nreview_tier 分布:")
    for k, v in review_counts.most_common():
        print(f"  {v:7} ({v / n * 100:5.1f}%)  {k}")
    print(f"\n输出: {OUT}")


if __name__ == "__main__":
    main()
