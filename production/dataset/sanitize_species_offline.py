#!/usr/bin/env python3
"""C:离线 species 字段二次校验 — 复用 sanitize_species_value 已有 12 类规则。

输入 : A 阶段产出的 matches_deduped.jsonl (60,028 行)
输出 : 同目录下 matches_sanitized.jsonl + sanitize_offline_report.json

策略:
  * 对每行调一次 sanitize_species_value(species, caption=caption_text or caption_snippet)
  * drop -> species=None, 写 metadata.species_dropped_reason
  * flag -> needs_review=True, 追加 review_reason (与 _finalize_rows 一致)
  * keep -> 原值不变 (含 whitespace normalize)
  * 完全不引入新规则、新词表;反过拟合契约由
    tests/test_species_sanitizer_2026_09_26.py 16-positive 全 keep 守住。

回滚:
  删 matches_sanitized.jsonl + sanitize_offline_report.json 即可。
"""

import json
from collections import Counter
from pathlib import Path

ROOT = Path("/home/user/shenyaxuan/Radiolaria_Production")
SRC = ROOT / "work" / "manifests" / "matches_deduped.jsonl"
OUT = ROOT / "work" / "manifests" / "matches_sanitized.jsonl"
REPORT = ROOT / "work" / "manifests" / "sanitize_offline_report.json"


def main() -> None:
    if not SRC.exists():
        raise SystemExit(f"missing input: {SRC}")

    from rlpe.taxon import sanitize_species_value  # 复用既有 12 类规则

    actions = Counter()
    drop_reasons = Counter()
    flag_reasons = Counter()
    n = 0
    n_species_present = 0
    n_drop = 0
    n_flag = 0
    n_keep = 0

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with SRC.open(encoding="utf-8") as in_fh, OUT.open("w", encoding="utf-8") as out_fh:
        for line in in_fh:
            if not line.strip():
                continue
            n += 1
            try:
                r = json.loads(line)
            except ValueError:
                out_fh.write(line)
                continue

            sp_raw = r.get("species")
            if not sp_raw:
                out_fh.write(json.dumps(r, ensure_ascii=False) + "\n")
                continue
            n_species_present += 1
            cap = r.get("caption_text") or r.get("caption_snippet") or ""
            res = sanitize_species_value(str(sp_raw), caption=cap)
            actions[res.action] += 1
            md = r.setdefault("metadata", {})
            if res.action == "drop":
                n_drop += 1
                drop_reasons[res.reason or "unknown"] += 1
                md["species_dropped_reason"] = res.reason
                r["species"] = None
            elif res.action == "flag":
                n_flag += 1
                flag_reasons[res.reason or "unknown"] += 1
                md.setdefault("needs_review", True)
                reasons = list(md.get("review_reasons") or [])
                if res.reason not in reasons:
                    reasons.append(res.reason)
                md["review_reasons"] = reasons
            else:  # keep
                n_keep += 1
                # sanitize keep 时对原值做 whitespace normalize
                r["species"] = res.species

            out_fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    report = {
        "input_path": str(SRC),
        "output_path": str(OUT),
        "n_rows": n,
        "n_species_present": n_species_present,
        "action_counts": dict(actions),
        "n_drop": n_drop,
        "n_flag": n_flag,
        "n_keep": n_keep,
        "drop_reasons_top10": dict(drop_reasons.most_common(10)),
        "flag_reasons_top10": dict(flag_reasons.most_common(10)),
        "drop_rate_of_present": round(n_drop / max(n_species_present, 1), 4),
        "rules_source": "taxon.sanitize_species_value (12 封闭域词表 + RE 正则)",
        "anti_overfit_contract": "tests/test_species_sanitizer_2026_09_26.py 16-positive 全 keep",
    }
    REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
