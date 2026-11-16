#!/usr/bin/env python3
"""亲验判定落账器(二三叠纪窗口战役)。
我只写判定 JSON(work/personal_verify/verdicts/*.json,逐篇一份,
每格: [动词, 值, 亲读依据]),本脚本只做机械记账:改值/改色/备注/台账。
动词: SET=依原文改补(红) GREEN=亲读确认(绿) REDBG=确认有误但无法改(黑字红底)
用法: python apply_personal_verdicts.py [一个或多个verdict.json]
"""
import json
import sys
from pathlib import Path

import openpyxl
from openpyxl.styles import Font, PatternFill

XLSX = Path("/home/user/shenyaxuan/Radiolaria_Export_20260928/放射虫提取数据库.xlsx")
LEDGER = XLSX.parent / "查验台账_二三叠纪窗口.csv"
VD = Path("/home/user/shenyaxuan/Radiolaria_Production/work/personal_verify/verdicts")
TNR = "Times New Roman"
F_GREEN = Font(name=TNR, size=11, color="008000")
F_RED = Font(name=TNR, size=11, color="C00000")
F_BLACK = Font(name=TNR, size=11)
FILL_RED = PatternFill("solid", fgColor="FF8080")
HDRS = ["Modified stage", "Original stage", "Biozone", "Ref", "Country", "State",
        "Section", "样品号/层位", "经度", "纬度", "lng", "lat", "Lithology",
        "Formation", "Tectonic belt", "文中鉴定", "修改鉴定", "Genus", "Family",
        "Order", "Figure", "备注"]


def main(files):
    wb = openpyxl.load_workbook(XLSX)
    ledger_new = []
    done = []
    state_f = VD / "_processed.json"
    processed = set()
    if state_f.exists():
        processed = set(json.loads(state_f.read_text(encoding="utf-8")))
    todo = [f for f in files if Path(f).name not in processed]
    skip_note = f"跳过已处理 {len(files) - len(todo)} 篇" if len(todo) < len(files) else ""
    files = todo
    for fp in files:
        v = json.loads(Path(fp).read_text(encoding="utf-8"))
        paper = v["paper"]
        pdf = v.get("pdf", "")
        pages = v.get("pages", "")
        for vd in v["verdicts"]:
            sheet, row = vd["sheet"], vd["row"]
            if sheet not in wb.sheetnames:
                ledger_new.append([paper, pdf, pages, sheet, row, "?", "SKIP",
                                   "sheet 不存在"])
                continue
            ws = wb[sheet]
            note = ws.cell(row=row, column=22).value
            pid_ok = f"ID:{paper}" in str(note)
            for col, (verb, val, ev) in vd.get("cells", {}).items():
                cell = ws.cell(row=row, column=int(col) + 1)
                if verb == "SET":
                    cell.value = val
                    cell.font = F_RED
                elif verb == "GREEN":
                    cell.font = F_GREEN
                elif verb == "REDBG":
                    cell.font = F_BLACK
                    cell.fill = FILL_RED
                ledger_new.append([paper, pdf, pages, sheet, row, HDRS[int(col)],
                                   verb, str(val)[:40], str(ev)[:120]])
            mark = f"亲验:{v.get('batch','')}(本人逐页读PDF:{pdf} {pages})"
            if pid_ok and mark not in str(note):
                ws.cell(row=row, column=22).value = f"{note}; {mark}"
        done.append(str(Path(fp).name))
    wb.save(XLSX)
    processed |= {Path(fp).name for fp in files}
    if files:
        state_f.write_text(json.dumps(sorted(processed), ensure_ascii=False), encoding="utf-8")
    new_file = not LEDGER.exists()
    with open(LEDGER, "a", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        if new_file:
            w.writerow(["论文", "PDF", "亲读页", "sheet", "Excel行", "字段",
                        "判定", "值", "亲读依据"])
        w.writerows(ledger_new)
    print(f"落账完成: {len(done)} 篇判定文件, {len(ledger_new)} 格{('; ' + skip_note) if skip_note else ''}; 已处理: {done}")


import csv

if __name__ == "__main__":
    args = sys.argv[1:]
    if not args:
        args = [str(p) for p in sorted(VD.glob("*.json")) if not p.name.startswith("_")]
    main(args)
