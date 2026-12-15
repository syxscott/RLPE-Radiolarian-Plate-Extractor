#!/usr/bin/env python3
"""LLM 行级判别: 对 T3 行的物种串做批量 LLM 判别, 确认是否为真实放射虫物种。

- 2a: heuristic 行中结构像名的唯一物种串
- 2b: llm_first 行中结构不过正则的唯一物种串
- 2c: T2c 无图行按论文分组, 判别图注中是否含该物种
- 输出: production/row_llm_verdicts.json (断点续跑)
"""

import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from prod_root import PROD_ROOT  # noqa: E402

from rlpe.llm_backends import AnthropicCompatBackend
from rlpe.llm_settings import load_llm_settings

# 2026-12-14 (scripts P2-7): see production/prod_root.py.
SRC = PROD_ROOT / "work" / "manifests" / "matches.jsonl"
VERDICTS_PATH = PROD_ROOT / "production" / "row_llm_verdicts.json"
BATCH_SIZE = 10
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

SPECIES_PROMPT = (
    "You are a micropaleontology expert. For each candidate species name below, "
    "determine if it is a valid radiolarian (polycystine) species name or genus name. "
    "Valid names follow binomial nomenclature or are genus-only with open nomenclature "
    "(sp., cf., aff., n. sp., ?). Answer for each:\n"
    'Respond with strict JSON only: {"name": "yes|no|uncertain", ...}'
)

CAPTION_PROMPT = (
    "You are a micropaleontology expert. Given the plate caption text below and a candidate "
    "species name, determine if this species is mentioned or implied in the caption. "
    'Respond with strict JSON only: {"answer": "yes|no|uncertain"}'
)


def load_vocab():
    v = json.load(open("/tmp/genus_vocab.json"))  # nosec B108 - operator-machine scratch
    lv = VERDICTS_PATH.parent / "genus_llm_verdicts.json"
    if lv.exists():
        llm_v = json.load(open(lv))
        for k, val in llm_v.items():
            if val == "yes":
                v[k] = 1  # add to vocab
    return v


def collect_targets():
    """收集需要 LLM 行级判别的唯一物种串/图注对。"""
    vocab = load_vocab()
    genus_llm = {}
    glp = VERDICTS_PATH.parent / "genus_llm_verdicts.json"
    if glp.exists():
        genus_llm = json.load(open(glp))

    heu_species = {}  # species_string -> row_count (heuristic "looks like name")
    llm_suspect = {}  # species_string -> row_count (llm_first no Linnaean match)
    t2c_papers = {}  # paper_id -> {"caption": str, "species": [str]}

    with open(SRC, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except ValueError:
                continue
            sp = r.get("species") or ""
            if not sp:
                continue
            md = r.get("metadata") or {}
            em = md.get("extraction_method") or ""
            nr = bool(md.get("needs_review"))

            if em == "heuristic":
                # heuristic 中结构像名但需复核的
                if nr and re.match(rf"^{GENUS_RE}\s+", sp):
                    heu_species[sp] = heu_species.get(sp, 0) + 1

            elif em == "llm_first" and nr:
                # llm 结构不过正则的
                matched = any(re.match(pat, sp.strip()) for pat in LINNAEAN)
                if not matched and len(sp) > 3:
                    llm_suspect[sp] = llm_suspect.get(sp, 0) + 1

                # T2c: 物种合法 + 无图 + caption_parse_incomplete / unresolved_unit_age
                pp = r.get("panel_path")
                if pp:
                    continue
                reasons = set(md.get("review_reasons") or [])
                if not (
                    reasons
                    & {
                        "caption_parse_incomplete",
                        "unresolved_unit_age",
                        "non_paleontological_paper",
                    }
                ):
                    continue
                # 物种合法(结构+词典)
                toks = sp.split()
                if not toks:
                    continue
                genus = toks[0].split("(")[0].rstrip("?").lower()
                st_ok = any(re.match(pat, sp.strip()) for pat in LINNAEAN)
                if not (st_ok and genus in vocab):
                    continue
                pid = r.get("paper_id")
                if pid not in t2c_papers:
                    cap = r.get("caption_snippet") or r.get("ocr_text") or ""
                    fip = md.get("figure_image_path") or md.get("image_path") or ""
                    t2c_papers[pid] = {"caption": cap[:2000], "species": set(), "fip": fip}
                t2c_papers[pid]["species"].add(sp)

    return heu_species, llm_suspect, t2c_papers, vocab, genus_llm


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


def batch_species_judge(backend, species_batch):
    """一次 LLM 调用判别一批物种名。"""
    user_lines = "\n".join(f"{i + 1}. {s}" for i, s in enumerate(species_batch))
    result = backend.infer_text(
        system_prompt=SPECIES_PROMPT,
        user_prompt=f"Classify each:\n{user_lines}",
    )
    raw = result.get("raw_text") or ""
    m = re.search(r"\{[^{}]+\}", raw, re.DOTALL)
    if not m:
        return {s: "uncertain" for s in species_batch}
    try:
        parsed = json.loads(m.group())
    except json.JSONDecodeError:
        return {s: "uncertain" for s in species_batch}
    verdicts = {}
    for s in species_batch:
        v = parsed.get(s, parsed.get(s.lower(), "uncertain"))
        v = str(v).lower().strip()
        verdicts[s] = v if v in ("yes", "no", "uncertain") else "uncertain"
    return verdicts


def judge_caption_species(backend, paper_id, info):
    """对单篇 T2c 论文判别图注是否含其物种。"""
    sp_list = list(info["species"])[:30]  # cap per paper
    sp_lines = "\n".join(f"- {s}" for s in sp_list)
    result = backend.infer_text(
        system_prompt=CAPTION_PROMPT,
        user_prompt=f"Caption text:\n{info['caption'][:1500]}\n\nSpecies to verify:\n{sp_lines}",
    )
    raw = result.get("raw_text") or ""
    verdicts = {}
    for s in sp_list:
        # 简单字符串包含检查 + LLM 辅助
        if s.lower() in info["caption"].lower():
            verdicts[s] = "yes"
        else:
            # LLM 辅助
            verdicts[s] = "uncertain"  # default
    # LLM 的批量结果
    m = re.search(r"\{[^{}]+\}", raw, re.DOTALL)
    if m:
        try:
            parsed = json.loads(m.group())
            for s in sp_list:
                v = str(parsed.get(s, parsed.get(s.lower(), ""))).lower().strip()
                if v in ("yes", "no"):
                    verdicts[s] = v
        except json.JSONDecodeError:
            pass
    return paper_id, verdicts


def main():
    VERDICTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    verdicts = {}
    if VERDICTS_PATH.exists():
        verdicts = json.load(open(VERDICTS_PATH))
        print(f"已有行级判定: {len(verdicts)} 条(断点续跑)")

    heu, llm_sus, t2c, vocab, genus_llm = collect_targets()
    print(
        f"待判: heuristic 唯一物种 {len(heu)}, llm 结构存疑唯一物种 {len(llm_sus)}, T2c 论文 {len(t2c)}"
    )

    backend = make_backend()
    t0 = time.time()

    # === 2a+2b: 批量物种判别 ===
    all_species = set()
    all_species.update(heu.keys())
    all_species.update(llm_sus.keys())
    todo_species = [s for s in sorted(all_species) if s not in verdicts]
    print(f"物种批量判别: {len(todo_species)} 唯一串")

    batches = [todo_species[i : i + BATCH_SIZE] for i in range(0, len(todo_species), BATCH_SIZE)]
    for bi, batch in enumerate(batches):
        vd = batch_species_judge(backend, batch)
        verdicts.update(vd)
        if (bi + 1) % 50 == 0 or bi == len(batches) - 1:
            VERDICTS_PATH.write_text(json.dumps(verdicts, ensure_ascii=False, indent=1))
            el = time.time() - t0
            yes = sum(1 for v in verdicts.values() if v == "yes")
            no = sum(1 for v in verdicts.values() if v == "no")
            print(
                f"  species batch {bi + 1}/{len(batches)} | {len(verdicts)} done | "
                f"yes={yes} no={no} | {el:.0f}s",
                flush=True,
            )

    # === 2c: T2c 论文图注判别 ===
    t2c_verdicts = {}
    T2C_PATH = VERDICTS_PATH.parent / "t2c_caption_verdicts.json"
    if T2C_PATH.exists():
        t2c_verdicts = json.load(open(T2C_PATH))
    todo_papers = [pid for pid in sorted(t2c) if pid not in t2c_verdicts]
    print(f"T2c 图注判别: {len(todo_papers)} 篇论文")

    for pi, pid in enumerate(todo_papers):
        paper_id, vd = judge_caption_species(backend, pid, t2c[pid])
        t2c_verdicts[paper_id] = vd
        if (pi + 1) % 20 == 0 or pi == len(todo_papers) - 1:
            T2C_PATH.write_text(json.dumps(t2c_verdicts, ensure_ascii=False, indent=1))
            el = time.time() - t0
            print(f"  t2c paper {pi + 1}/{len(todo_papers)} | {el:.0f}s", flush=True)

    T2C_PATH.write_text(json.dumps(t2c_verdicts, ensure_ascii=False, indent=1))
    VERDICTS_PATH.write_text(json.dumps(verdicts, ensure_ascii=False, indent=1))
    backend.close()

    yes = sum(1 for v in verdicts.values() if v == "yes")
    no = sum(1 for v in verdicts.values() if v == "no")
    unc = sum(1 for v in verdicts.values() if v == "uncertain")
    print(f"\n完成: 物种判定 {len(verdicts)} (yes={yes} no={no} uncertain={unc})")
    print(f"T2c 图注判定 {len(t2c_verdicts)} 篇")
    print(f"用时: {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
