#!/usr/bin/env python3
"""GBDB 上传准备 Stage A:从 v1_final_gated 收集唯一分类名清单并做结构归一。

输出 work/gbdb_prep/name_inventory.json:
  genera:  {属名: {n_rows, with_epithet, plain_genus_rows}}
  binomens:{'属 种': {n_rows, qualifiers:[...], authority:[...]}}
  others:  {可疑串: n_rows}   (结构不合规,待 LLM/人工分诊)
  qualifiers 统计 + 结构统计

结构规则(封闭域语法,不依赖语料):
- 限定词: cf. aff. ? s.l. s.s. sp. spp. indet. ex gr. gen. nov.
- 命名作者: 末尾 "Autor, 1890" / "(Autor, 1890)" 剥离
- 多名分隔: '/' '或' ' or ' ';' → 拆分记入 others 侧的 multi 标记
"""

import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

SRC = (
    Path(sys.argv[1])
    if len(sys.argv) > 1
    else Path(
        "/home/user/shenyaxuan/Radiolaria_Production/work/manifests/matches_v1_final_gated.jsonl"
    )
)
OUT = Path("/home/user/shenyaxuan/Radiolaria_Production/work/gbdb_prep")
OUT.mkdir(parents=True, exist_ok=True)

QUAL = re.compile(r"\b(cf|aff|s\.?\sl?|s\.?\ss?|sp|spp|indet|gen|nov|ex)\b\.?|\?", re.I)
AUTHOR = re.compile(
    r"[,\s]+(?:\(?[A-Z][A-Za-zü-]+(?:\s+(?:von|de|van|del|della))?\s*,?\s*\(?\.?\s*\d{3,4}\)?|\(?[A-Z][A-Za-zü-]+(?:\s*&\s*[A-Z][A-Za-zü-]+)?,?\s*\d{3,4}\)?)\s*$"
)
GENUS_RE = re.compile(r"^[A-Z][a-z]+(?:-u[mns]?|[a-z]*)$")  # 首词:首字母大写+拉丁小写(容连字符)
SEP = re.compile(r"\s*(?:/|;|\bor\b|或)\s*")


def parse_name(raw: str):
    """返回 dict(genus, epithet, qualifier, authority, multi, ok)。"""
    s = re.sub(r"\s+", " ", (raw or "").strip())
    if not s:
        return None
    multi = bool(SEP.search(s)) and len(SEP.split(s)) > 1
    parts = SEP.split(s) if multi else [s]
    out = {
        "genus": "",
        "epithet": "",
        "qualifier": "",
        "authority": "",
        "multi": multi,
        "ok": False,
    }
    if multi:
        return out | {"genus": s}  # 整串暂存,后续拆行处理
    m = AUTHOR.search(s)
    if m and len(s) - len(m.group(0)) > 5:
        out["authority"] = m.group(0).strip(" ,")
        s = s[: m.start()].strip(" ,-")
    # 限定词提取(常见位置:属后或种后)
    qtokens = []
    toks = s.split(" ")
    keep = []
    for t in toks:
        if re.fullmatch(r"\?+", t) or re.fullmatch(
            r"(cf|aff|s\.l|s\.s|s\.l|s\.s|sp|spp|indet|gen\.nov|nov)\.?", t, re.I
        ):
            qtokens.append(t)
        else:
            keep.append(t)
    s = " ".join(keep)
    toks = s.split(" ")
    if not toks or not toks[0]:
        return None
    g = toks[0]
    if not re.match(r"^[A-Z][a-z\-]+", g):
        out.update({"genus": s, "qualifier": " ".join(qtokens)})
        return out  # 首词不像属名(小写/数字/乱码)→ others
    out["genus"] = g
    out["qualifier"] = " ".join(qtokens)
    if len(toks) >= 2:
        out["epithet"] = " ".join(toks[1:])
        if re.match(r"^[a-z][a-z\-?]+", out["epithet"]):
            out["ok"] = True
    else:
        out["ok"] = True  # 纯属名
    return out


def main():
    genera_rows = Counter()  # 属名 → 行数
    genera_with_ep = Counter()  # 属名 → 带种名行数(=该属双名行数)
    binom_counter = Counter()  # "属 种" → 行数
    binom_qual = defaultdict(Counter)
    binom_auth = defaultdict(Counter)
    others = Counter()
    plain_genus = Counter()  # 纯属名(无种名)串 → 行数
    stats = Counter()

    with SRC.open(encoding="utf-8") as f:
        for line in f:
            try:
                r = json.loads(line)
            except Exception:
                continue
            sp = (r.get("species") or "").strip()
            if not sp:
                stats["no_species"] += 1
                continue
            p = parse_name(sp)
            if p is None:
                stats["empty_after_parse"] += 1
                continue
            if p["multi"]:
                others[sp] += 1
                stats["multi_name"] += 1
                continue
            if not p["genus"] or not re.match(r"^[A-Z]", p["genus"]):
                others[sp] += 1
                stats["suspect"] += 1
                continue
            genera_rows[p["genus"]] += 1
            if p["epithet"]:
                key = f"{p['genus']} {p['epithet']}"
                binom_counter[key] += 1
                if p["qualifier"]:
                    binom_qual[key][p["qualifier"]] += 1
                if p["authority"]:
                    binom_auth[key][p["authority"]] += 1
                genera_with_ep[p["genus"]] += 1
            else:
                plain_genus[sp] += 1
            if p["qualifier"]:
                stats["has_qualifier"] += 1
            if p["authority"]:
                stats["has_authority"] += 1
            if p["ok"]:
                stats["struct_ok"] += 1
            else:
                others[sp] += 1
                stats["bad_epithet"] += 1

    inv = {
        "genera": {
            g: {"n": n, "binom_n": genera_with_ep.get(g, 0)} for g, n in genera_rows.items()
        },
        "binomens": {
            k: {"n": n, "qual": dict(binom_qual[k]), "auth": dict(binom_auth[k])}
            for k, n in binom_counter.items()
        },
        "plain_genus_strings": dict(plain_genus),
        "others": dict(others),
        "stats": dict(stats),
    }
    (OUT / "name_inventory.json").write_text(
        json.dumps(inv, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    print(
        f"属(首词唯一): {len(genera_rows)} | 双名唯一: {len(binom_counter)} | 纯属名串: {len(plain_genus)} | 可疑/多名: {len(others)}"
    )
    print("stats:", dict(stats))
    print(f"输出: {OUT / 'name_inventory.json'}")


if __name__ == "__main__":
    main()
