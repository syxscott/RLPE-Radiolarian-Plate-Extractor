#!/usr/bin/env python3
"""亲验判定落账(二三叠纪窗口战役)—— production/personal/personal_ledger.py 的命令行入口。

判定文件(work/personal_verify/verdicts/*.json)由阅读者逐篇给出;本脚本只做
机械记账:按稳定键定位、校验论文、改值 / 涂色 / 备注 / 台账,并把文中鉴定列的
判定导出成金标准 JSONL。定位规则、判定文件格式与动词见 personal_ledger.py。

2026-11-24:此前本脚本按 sheet 名 + Excel 行号直接改格 —— 行号一旦错位,判定
就写到别的论文的行上;paper_id 校验只用来决定要不要追加备注;备注一律写
"本人逐页读PDF核对"。现在定位失败一律拒写,备注写判定文件声明的阅读者
(未声明则写"阅读者未声明")。

用法:
    python apply_personal_verdicts.py [一个或多个 verdict.json] [选项]
        不带文件 = 处理 verdicts 目录下全部 *.json(跳过 _ 开头的状态文件)
      --xlsx PATH          工作簿
      --verdicts DIR       判定文件目录(默认 $RLPE_PROD_ROOT/work/personal_verify/verdicts)
      --gold-out DIR       金标准导出目录(默认 <verdicts>/gold)
      --relabel OLD NEW    只更正备注里的口径,不落判定(例如把早先一律写入的
                           "本人逐页读PDF核对"改成实际阅读者)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

PROD = Path(__file__).resolve().parent
sys.path.insert(0, str(PROD))
import personal_ledger as PL  # noqa: E402

_PROD_ROOT = Path(os.environ.get("RLPE_PROD_ROOT", "/home/user/shenyaxuan/Radiolaria_Production"))
_EXPORT_ROOT = Path(
    os.environ.get("RLPE_EXPORT_ROOT", "/home/user/shenyaxuan/Radiolaria_Export_20260928")
)
XLSX = _EXPORT_ROOT / "放射虫提取数据库.xlsx"
VD = _PROD_ROOT / "work" / "personal_verify" / "verdicts"
LEDGER = XLSX.parent / "查验台账_二三叠纪窗口.csv"


def merge_gold(path: Path, records: list[dict]) -> int:
    """金标准文件是累积的:同一 KEY 以最新判定为准。返回写出的记录数。"""
    by_key: dict[str, dict] = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                by_key[rec["key"]] = rec
    # 2026-12-14 (audit scripts P1-2): two problems in one write.
    # (a) open("w") truncated the gold file first, so an interrupted run left
    #     a half file (the only non-atomic JSONL write in the repo).
    # (b) "newest key wins" had no time check, so replaying an OLD batch whose
    #     _processed.json had been cleared overwrote newer human verdicts.
    reverted = 0
    for rec in records:
        old = by_key.get(rec["key"])
        if old is not None:
            old_ts = str(old.get("updated_at") or "")
            new_ts = str(rec.get("updated_at") or "")
            if old_ts and new_ts and new_ts < old_ts:
                reverted += 1
                continue
        by_key[rec["key"]] = rec
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    with open(tmp, "w", encoding="utf-8") as fh:
        for rec in by_key.values():
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    os.replace(tmp, path)
    if reverted:
        print(
            f"!! 跳过 {reverted} 条比金标准更旧的判定(重放旧批次不会覆盖较新的人工结论)",
            file=sys.stderr,
        )
    return len(by_key)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="把逐格判定落进核查工作簿")
    parser.add_argument("files", nargs="*", help="verdict.json(默认:verdicts 目录下全部)")
    parser.add_argument("--xlsx", type=Path, default=XLSX)
    parser.add_argument("--verdicts", type=Path, default=VD)
    parser.add_argument("--gold-out", type=Path, default=None)
    parser.add_argument("--relabel", nargs=2, metavar=("OLD", "NEW"), help="只做备注口径更正")
    args = parser.parse_args(argv)

    if args.relabel:
        n = PL.relabel_notes(args.xlsx, old=args.relabel[0], new=args.relabel[1])
        print(f"备注口径更正:{n} 行 | {args.xlsx}")
        return 0

    files = [Path(f) for f in args.files]
    if not files:
        files = [
            p for p in sorted(Path(args.verdicts).glob("*.json")) if not p.name.startswith("_")
        ]
    if not files:
        print(f"没有判定文件:{args.verdicts}", file=sys.stderr)
        return 2
    result = PL.apply_docs(
        args.xlsx, files, LEDGER, state_path=Path(args.verdicts) / "_processed.json"
    )
    n = result["counts"]
    gold_out = args.gold_out or (Path(args.verdicts) / "gold")
    n_gold = (
        merge_gold(gold_out / "personal_verdicts.gold.jsonl", result["gold"])
        if result["gold"]
        else 0
    )
    print(
        f"落账完成:处理 {n['files']} 个文件(未变动 {n['unchanged']}),写入 {n['applied']} 格,"
        f"拒写 {n['skipped']},搬 sheet {n['moved']};金标准累计 {n_gold} 条"
    )
    print(f"工作簿: {args.xlsx} | 台账: {LEDGER} | 金标准: {gold_out}")
    if n["skipped"]:
        print("有判定未能定位(多为行号错位或论文不符),明细见台账的 SKIP 行", file=sys.stderr)
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
