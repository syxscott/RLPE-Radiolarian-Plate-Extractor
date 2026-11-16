#!/usr/bin/env python3
"""亲验批1b:补 batch1 脚本的两处实现疏漏(判定不变,判定已在批1台账)。
1) Tamba 行 species 值落格(批1 只写了台账依据,漏写值);
2) 4 行时代修正后真正搬到 Mississippian sheet。
"""
import csv
import sys
from pathlib import Path
import openpyxl
from openpyxl.styles import Font

XLSX = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(
    "/home/user/shenyaxuan/Radiolaria_Export_20260928/放射虫提取数据库.xlsx")
LEDGER = XLSX.parent / "查验台账_批1.csv"
TNR = "Times New Roman"
F_RED = Font(name=TNR, size=11, color="C00000")
GONC = "9811c6a5b37f1fcd"

# (sheet, row, species) — 判定依据同批1台账(Plate 图注)
SP = [
    ("Permian", 133, "Hegleria (?) sp."),
    ("Permian", 134, "Follicucullus sp. B"),
    ("Permian", 136, "Albaillella sp. G"),
    ("Permian", 137, "Archaeospongoprunidae gen. et sp. indet."),
    ("Permian", 138, "Follicucullus cf. charveti"),
    ("Permian", 139, "Albaillella yamakitai"),
    ("Permian", 140, "Follicucullus cf. flax"),
    ("Permian", 141, "Entactinosphaera sp. B"),
    ("Permian", 142, "Yujingella triacantha"),
    ("Permian", 143, "Staulonche (?) sp."),
    ("Permian", 144, "Albaillella cavitata"),
    ("Permian", 145, "Albaillella protolevis"),
    ("Permian", 146, "Albaillella protolevis"),
    ("Permian", 147, "Albaillella protolevis"),
    ("Permian", 148, "Follicucullus ventricosus"),
    ("Permian", 149, "Albaillella cavitata"),
    ("Permian", 150, "Follicucullus scholasticus"),
    ("Permian", 151, "Albaillella cavitata"),
    ("Permian", 152, "Pseudotormentus sp."),
    ("Permian", 153, "Raciditor gracilis"),
    ("Permian", 154, "Raciditor scalae"),
]

wb = openpyxl.load_workbook(XLSX)
extra = []
# 1) 物种落格
for sheet, row, sp in SP:
    ws = wb[sheet]
    cell = ws.cell(row=row, column=16)
    old = cell.value
    if not (old and str(old).strip()):
        cell.value = sp
        cell.font = F_RED
        extra.append({"批次": "批1b", "论文": "Tamba2009", "sheet": sheet, "Excel行": row,
                      "paper_id": "f44ab14c435e9ed4", "字段": 15, "处理后值": sp,
                      "判定": "SET", "亲读依据(页码/图注)": "Plate 图注(同批1台账同行依据)"})
# 2) 搬 sheet
moves = []
for sheet in ("Early Devonian", "未定时代"):
    ws = wb[sheet]
    idxs = []
    for i, row in enumerate(ws.iter_rows(min_row=2, values_only=True), start=2):
        note = str(row[21] or "")
        pid_ok = "9811c6a5b37f1fcd" in note
        if "亲验批1" in note and pid_ok and sheet != "Mississippian":
            idxs.append((i, list(row)))
    moves.extend((sheet, i, vals) for i, vals in idxs)
for sheet, i, vals in moves:
    wb["Mississippian"].append(vals)
for sheet in ("Early Devonian", "未定时代"):
    rows = sorted([i for s, i, v in moves if s == sheet], reverse=True)
    for i in rows:
        wb[sheet].delete_rows(i, 1)
wb.save(XLSX)
with open(LEDGER, "a", encoding="utf-8-sig", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["批次", "论文", "sheet", "Excel行", "paper_id",
                                      "字段", "处理后值", "判定", "亲读依据(页码/图注)"])
    for e in extra:
        w.writerow(e)
    for sheet, i, vals in moves:
        w.writerow({"批次": "批1b", "论文": "Goncuoglu2007", "sheet": f"{sheet}→Mississippian",
                    "Excel行": i, "paper_id": GONC, "字段": 0, "处理后值": "Mississippian",
                    "判定": "MOVE", "亲读依据(页码/图注)": "00CO系列=Nohutluk Tepe剖面晚图尔期-维宪期(p.437-438),移入正确时代sheet"})
print(f"批1b: 物种落格 {len(extra)} | 搬 sheet {len(moves)}")
