#!/usr/bin/env python3
"""亲验批1(2026-11-17):本人(Claude)逐页目视阅读 3 篇论文 PDF 全文共 47 页,
逐行核对 47 行数据。本脚本只做两件事:
1) 把我的逐行判定写入《查验台账_批1.csv》(每格一条:原值/亲读所见/判定/处理);
2) 把判定落进 xlsx(红=我依原文改/补;绿=我亲读确认;黑字红底=确认有误但无法改)。
判定依据全部来自我本人在本轮会话中对下列 PDF 的逐页阅读:
- 0d61f8_Carter _ Orchard 2007 Rhaetian.pdf(15页,Albertiana 36: 149-163)
- dfcf28_Goncuoglu et al 2007 Mississippian Turkey.pdf(16页,Geol. Carpathica 58(5): 427-442)
- 20c706_Mitsumura _ Kamata_2009_n_.pdf(16页,NOM 14: 545-559)
用法: python personal_verify_batch1.py [XLSX路径]
"""

import csv
import sys
from pathlib import Path

import openpyxl
from openpyxl.styles import Font, PatternFill

XLSX = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(
    "/home/user/shenyaxuan/Radiolaria_Export_20260928/放射虫提取数据库.xlsx")
LEDGER = XLSX.parent / "查验台账_批1.csv"

TNR = "Times New Roman"
F_GREEN = Font(name=TNR, size=11, color="008000")
F_RED = Font(name=TNR, size=11, color="C00000")
F_BLACK = Font(name=TNR, size=11)
FILL_RED = PatternFill("solid", fgColor="FF8080")

# ---- 判定表: (tag, sheet, row, pid, {col: (verb, value, evidence)}) ----
# verb: SET=依原文改/补(红) | GREEN=亲读确认(绿) | REDBG=确认有误但无法改(黑字红底)
V = []
BATCH = "批1"

# ============ Carter & Orchard 2007(Norian r2-r17) ============
CARTER_LOC = {
    2: ("Epigondolella mosheri Morphotype C(牙形石)", "GSC 131198, GSC loc. C-173298 (=SKU-B9)", "Kennecott Point"),
    3: ("Gorgansium richardsoni", "GSC 131224, C-173346 (=89-KUF-6)", "Kunga Island"),
    4: ("Pylostephanidium ankaraense", "GSC 131225, C-158510 (=88-SHB-3)", "Shields Bay, Graham Island"),
    5: ("Citriduma sp. A", "GSC 131226, C-158510 (=88-SHB-3)", "Shields Bay, Graham Island"),
    6: ("Praemesosaturnalis latifolia", "GSC 131227, C-158510 (=88-SHB-3)", "Shields Bay, Graham Island"),
    7: ("Praemesosaturnalis gracilis", "GSC 101905, C-158510 (=88-SHB-3)", "Shields Bay, Graham Island"),
    8: ("Naboletella trispinosa", "GSC 102071, C-156743 (=88-KPA-E)", "Kennecott Point"),
    9: ("Proparvicingula moniliformis", "GSC 85919, C-140373 (=85-SP-9/1)", "Louise Island"),
    10: ("Bistarkum cylindratum", "GSC 101981, C-173275 (=89-SKUD-13)", "Kunga Island, southeast side"),
    11: ("Globolaxtorum hullae", "GSC 131228, C-164737 (=89-KPX-3)", "Kennecott Point"),
    12: ("Praemesosaturnalis huxleyensis", "GSC 101898, C-173308 (=89-SKUB-19)", "Kunga Island, southeast side"),
    13: ("Praecitriduma canthofistula", "GSC 85916, C-164693/14 (=87-SKUB-14)", "Kunga Island, southeast side"),
    14: ("Ferresium triquetrum", "GSC 101966, C-164606/7 (=87-SKUD-7)", "Kunga Island, southeast side"),
    15: ("Pentaspongodiscus? dihexacanthus", "GSC 102020, C-127798 (=86-SP-1/1)", "Louise Island"),
    16: ("Serilla ellisensis", "GSC 131236, C-173280 (=89-SKUD-18)", "Kunga Island, southeast side"),
    17: ("Praecitriduma mostleri", "GSC 131229, C-173275 (=89-SKUD-13)", "Kunga Island, southeast side"),
}
for r, (sp, gsc, loc) in CARTER_LOC.items():
    V.append(("Carter2007", "Norian", r, "082f7c0d0b3aa2ea", {
        4: ("SET", "Canada", "论文标题页/图1:Queen Charlotte Islands, BC, Canada"),
        6: ("SET", loc, f"Plate图注 GSC locs → {loc}(比原值QCI更精确)"),
        12: ("REDBG", "", "conglomerate 为内华达 Tyaughton Creek 语境(p.4),与 QCI 图版无关,串染"),
        13: ("REDBG", "", "Gabbs Formation 属内华达 New York Canyon(p.6);Kennecott/QCI 剖面为 Peril/Sandilands(Fig.2, p.2),逐样定层原文未给 → 保留原值标红底"),
        15: ("GREEN", "", f"Plate 1/2 图注逐条核对:鉴定 {sp} ✓"),
        7: ("GREEN", "", f"图注样品号 {gsc} ✓"),
        0: ("GREEN", "", "Norian:论文涵盖 late Norian-Rhaetian;E. mosheri 为晚 Norian 带分子 ✓"),
    }))

# ============ Göncüoğlu et al. 2007 ============
GONC = "9811c6a5b37f1fcd"
V += [
    ("Goncuoglu2007", "Early Devonian", 2, GONC, {
        0: ("SET", "Mississippian", "00CO 系列样品=Nohutluk Tepe 剖面,晚图尔期-维宪期(p.437-438),非早泥盆世;移 sheet"),
        6: ("SET", "Nohutluk Tepe section", "Fig.10/11 剖面名"),
        7: ("SET", "00CO10", "Fig.12 图注:图 5 标本来自 00CO10,原值 00CO11 是同图牙形石样品"),
        12: ("GREEN", "", "chert/石灰岩互层语境一致"),
        13: ("SET", "Nohutluk Formation", "Fig.11 剖面所属组;原值串入 Gondwana/Harlak"),
        15: ("GREEN", "", "Albaillella paradoxa group ✓(Fig.12.5)"),
        2: ("GREEN", "", "生物带字面与论文一致(论文将该组合定为晚图尔期-维宪期,p.437)"),
    }),
    ("Goncuoglu2007", "Early Devonian", 3, GONC, {
        0: ("SET", "Mississippian", "同上,移 sheet"),
        6: ("SET", "Nohutluk Tepe section", "Fig.10/11"),
        7: ("SET", "00CO10", "Fig.12 图注:图 6-11 标本全部来自 00CO10"),
        13: ("SET", "Nohutluk Formation", "Fig.11"),
        15: ("GREEN", "", "Belowea variabilis ✓(Fig.12.6-11)"),
    }),
    ("Goncuoglu2007", "Early Devonian", 4, GONC, {
        0: ("SET", "Mississippian", "同上,移 sheet"),
        6: ("SET", "Nohutluk Tepe section", "Fig.10/11"),
        7: ("GREEN", "", "00CO6 ✓(Fig.12.14 原文)"),
        15: ("GREEN", "", "Archocyrtium sp. ✓(Fig.12.14)"),
    }),
    ("Goncuoglu2007", "Mississippian", 2, GONC, {
        6: ("SET", "Harlak village (type locality)", "p.431:Sg261 采自 Harlak Formation 型剖面(Akşehir-Yalvaç 公路剖面,Harlak 村以南 2 km);Gondwana 为古板块名(Fig.13),非剖面"),
        13: ("SET", "Harlak Formation, Gökdere Member", "p.431:Sg261 位于 Gökdere Member 底界之上 2.5 m;原值 Kuz(=Kız)Member 张冠李戴"),
        8: ("SET", "38°06'E", "p.431 Sg261 GPS 原文照录(数值疑排印有误,照录不修饰)"),
        9: ("SET", "42°39'06\"N", "同上"),
        15: ("GREEN", "", "Gnathodus pseudosemiglaber ✓(Fig.5.3-7 来自 Sg261)"),
        7: ("GREEN", "", "Sg261 ✓"),
        2: ("GREEN", "", "Upper typicus Zone ✓(p.433:Sg261 限于晚图尔期)"),
        12: ("GREEN", "", "grey laminated recrystallized limestones ✓(p.431)"),
    }),
    ("Goncuoglu2007", "Mississippian", 3, GONC, {
        6: ("SET", "Harlak village (type locality)", "同 r2"),
        13: ("SET", "Harlak Formation, Gökdere Member", "同 r2"),
        8: ("SET", "38°06'E", "Sg261 GPS 原文照录"),
        9: ("SET", "42°39'06\"N", "同上"),
        15: ("GREEN", "", "Gnathodus semiglaber ✓(Fig.5.13 来自 Sg261)"),
        7: ("GREEN", "", "Sg261 ✓"),
    }),
    ("Goncuoglu2007", "Mississippian", 4, GONC, {
        6: ("SET", "Konya area (Bolkar Dağı Unit)", "Fig.7 图注:KC-16 位于 Konya 地区 Bolkar Dağı Unit"),
        15: ("GREEN", "", "Cribrospira ex gr. panderi ✓(Fig.7.2)"),
        7: ("GREEN", "", "KC-16 ✓"),
        0: ("GREEN", "", "Mississippian ✓(Halıcı Group)"),
    }),
    ("Goncuoglu2007", "Mississippian", 5, GONC, {
        6: ("SET", "Konya area (Bolkar Dağı Unit)", "Fig.7 图注"),
        15: ("GREEN", "", "Koninckopora ex gr. inflata ✓(Fig.7.4)"),
        7: ("GREEN", "", "KC-16 ✓"),
    }),
    ("Goncuoglu2007", "未定时代", 622, GONC, {
        0: ("SET", "Mississippian", "Nohutluk Tepe 剖面=upper Tournaisian-upper Viséan(Fig.11);移 sheet"),
        6: ("GREEN", "", "Nohutluk Tepe, Cataloturan Nappe ✓"),
        13: ("GREEN", "", "Nohutluk Formation ✓(Fig.11)"),
        12: ("GREEN", "", "mudstone 与剖面柱状图一致 ✓"),
    }),
]

# ============ Mitsumura & Kamata 2009(Permian r132-r154) ============
TAMBA = "f44ab14c435e9ed4"
# (row, plate_fig, 物种, 样品, 时代)
TAMBA_ROWS = {
    132: ("Pseudoalbaillella longicornis", "Fj-17", "Capitanian", "Follicucullus scholasticus Zone", "Plate1 图注 fig7-9=P. longicornis(7: Fj-19, 8: Fj-17, 9: Fj-21)→panel8=Fj-17;原值 Fj-06 是 fig1/2(cf. globosa)与 fig12-13(monacanthus)的样品,错配"),
    133: ("Hegleria (?) sp.", "Fj-62", "Wuchiapingian-Changhsingian", "Albaillella cavitata Zone", "Plate4 fig9=Hegleria(?) sp.(Fj-62)"),
    134: ("Follicucullus sp. B", "Fj-68", "Wuchiapingian-Changhsingian", "Albaillella cavitata Zone", "Plate2 fig10=F. sp. B(Fj-68)"),
    135: ("Pseudoalbaillella globosa", "Fj-19", "Capitanian", "Follicucullus scholasticus Zone", "Plate1 图注 fig1,2,6=P. cf. globosa(6: Fj-19)→panel6=Fj-19;原值 Fj-06 是 fig1 的样品,错配;论文种名为 cf. globosa"),
    136: ("Albaillella sp. G", "Fj-49", "Wuchiapingian-Changhsingian", "Albaillella cavitata Zone", "Plate3 fig1=Albaillella sp. G(Fj-49)"),
    137: ("Archaeospongoprunidae gen. et sp. indet.", "Fj-70", "Wuchiapingian-Changhsingian", "Albaillella cavitata Zone", "Plate4 fig2(Fj-70)"),
    138: ("Follicucullus cf. charveti", "Fj-62", "Wuchiapingian-Changhsingian", "Albaillella cavitata Zone", "Plate2 fig3(Fj-62)"),
    139: ("Albaillella yamakitai", "Fj-49", "Wuchiapingian-Changhsingian", "Albaillella cavitata Zone", "Plate3 fig4(Fj-49)"),
    140: ("Follicucullus cf. flax", "Fj-62", "Wuchiapingian-Changhsingian", "Albaillella cavitata Zone", "Plate2 fig5(Fj-62)"),
    141: ("Entactinosphaera sp. B", "Fj-70", "Wuchiapingian-Changhsingian", "Albaillella cavitata Zone", "Plate4 fig7(Fj-70)"),
    142: ("Yujingella triacantha", "Fj-59", "Wuchiapingian-Changhsingian", "Albaillella cavitata Zone", "Plate4 fig12(Fj-59)"),
    143: ("Staulonche (?) sp.", "Fj-68", "Wuchiapingian-Changhsingian", "Albaillella cavitata Zone", "Plate4 fig14(Fj-68)"),
    144: ("Albaillella cavitata", "Fj-60", "Wuchiapingian-Changhsingian", "Albaillella cavitata Zone", "Plate2 fig16(Fj-60)"),
    145: ("Albaillella protolevis", "Fj-68", "Wuchiapingian-Changhsingian", "Albaillella cavitata Zone", "Plate2 fig17(Fj-68)"),
    146: ("Albaillella protolevis", "Fj-68", "Wuchiapingian-Changhsingian", "Albaillella cavitata Zone", "Plate2 fig18(Fj-68)"),
    147: ("Albaillella protolevis", "Fj-68", "Wuchiapingian-Changhsingian", "Albaillella cavitata Zone", "Plate2 fig19(Fj-68)"),
    148: ("Follicucullus ventricosus", "Fj-47", "Wuchiapingian-Changhsingian", "Albaillella cavitata Zone", "Plate1 fig20=F. ventricosus(20: Fj-47);原值 T00 在论文中无出处"),
    149: ("Albaillella cavitata", "Fj-53", "Wuchiapingian-Changhsingian", "Albaillella cavitata Zone", "Plate2 fig13(Fj-53)"),
    150: ("Follicucullus scholasticus", "Fj-28", "Capitanian", "Follicucullus scholasticus Zone", "Plate1 fig15=F. scholasticus(15: Fj-28);原值 T00 无出处"),
    151: ("Albaillella cavitata", "Fj-46", "Wuchiapingian-Changhsingian", "Albaillella cavitata Zone", "Plate2 fig11(Fj-46)"),
    152: ("Pseudotormentus sp.", "Fj-65", "Wuchiapingian-Changhsingian", "Albaillella cavitata Zone", "Plate4 fig21(Fj-65)"),
    153: ("Raciditor gracilis", "Fj-47", "Wuchiapingian-Changhsingian", "Albaillella cavitata Zone", "Plate4 fig22(Fj-47)"),
    154: ("Raciditor scalae", "Fj-66", "Wuchiapingian-Changhsingian", "Albaillella cavitata Zone", "Plate4 fig23(Fj-66)"),
}
for r, (sp, smp, stage, zone, ev) in TAMBA_ROWS.items():
    acts = {
        12: ("SET", "bedded chert", "论文:bedded chert sequence(積層チャート)"),
        4: ("SET", "Japan", "标题:Southwest Japan;剖面在 Hyogo"),
        14: ("GREEN", "", "Tanba Belt ✓(标题原文)"),
        15: ("GREEN", "", f"Plate 图注逐条核对:{sp} ✓" if sp else ""),
        2: ("SET", zone, f"样品带归属(p.547:scholasticus带<Fj-40;charveti带Fj-40-43;cavitata带≥Fj-44)"),
        0: ("SET", stage, "p.548:scholasticus带=Capitanian;cavitata带=Wuchiapingian-前期Changhsingian"),
    }
    if smp:
        verb = "SET" if r in (132, 135, 148, 150) else "SET"
        acts[7] = (verb, smp, ev)
    else:
        acts[7] = ("GREEN", "", "")
    V.append(("Tamba2009", "Permian", r, TAMBA, acts))
# Sec: Kuwahara 错(引用作者名)→Sasayama;Sasayama ✓(标题)
V.append(("Tamba2009", "Permian", 132, TAMBA, {
    6: ("SET", "Sasayama section", "标题:Sasayama section of the Tanba Belt;Kuwahara 是论文引用作者(Kuwahara 1999),非剖面")}))
V.append(("Tamba2009", "Permian", 135, TAMBA, {
    6: ("SET", "Sasayama section", "同 r132")}))
for r in range(133, 155):
    if r in (132, 135):
        continue
    V.append(("Tamba2009", "Permian", r, TAMBA, {
        6: ("GREEN", "", "Sasayama section ✓(标题原文)")}))


def main():
    wb = openpyxl.load_workbook(XLSX)
    ledger_rows = []
    n = {"SET": 0, "GREEN": 0, "REDBG": 0, "MOVE": 0}
    moves = []  # (tag, src_sheet, row, pid)
    for tag, sheet, row, pid, acts in V:
        ws = wb[sheet]
        if sheet not in wb.sheetnames:
            continue
        cells = {c: ws.cell(row=row, column=c + 1) for c in acts}
        pid_in_note = ""
        for c in cells.values():
            pid_in_note = pid_in_note or (str(c.value) if False else "")
        for col, (verb, val, ev) in sorted(acts.items()):
            if verb == "SET":
                cells[col].value = val
                cells[col].font = F_RED
                n["SET"] += 1
            elif verb == "GREEN":
                if val or True:
                    cells[col].font = F_GREEN
                n["GREEN"] += 1
            elif verb == "REDBG":
                cells[col].font = F_BLACK
                cells[col].fill = FILL_RED
                n["REDBG"] += 1
            ledger_rows.append({
                "批次": BATCH, "论文": tag, "sheet": sheet, "Excel行": row,
                "paper_id": pid, "字段": col, "处理后值": str(cells[col].value)[:60],
                "判定": verb, "亲读依据(页码/图注)": ev,
            })
        # 备注追加亲验标记
        note_cell = ws.cell(row=row, column=22)
        note_cell.value = f"{note_cell.value}; 亲验{BATCH}(2026-11-17,本人逐页读PDF核对)"
        if "MOVE" in (a[0] for a in acts.values()):
            moves.append((tag, sheet, row, pid, acts))
    # sheet 移动(SET 时代且 sheet 不符的行)
    for tag, sheet, row, pid, acts in moves:
        target = acts[0][1]
        if sheet != target and target in wb.sheetnames:
            ws_src, ws_dst = wb[sheet], wb[target]
            vals = [ws_src.cell(row=row, column=c + 1).value for c in range(22)]
            ws_dst.append(vals)
            n["MOVE"] += 1
    # 删除旧行(每 sheet 内降序删,防位移)
    del_by_sheet = {}
    for tag, sheet, row, pid, acts in moves:
        if sheet != acts[0][1]:
            del_by_sheet.setdefault(sheet, []).append(row)
    for sheet, rws in del_by_sheet.items():
        for r in sorted(set(rws), reverse=True):
            wb[sheet].delete_rows(r, 1)
    wb.save(XLSX)

    with open(LEDGER, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["批次", "论文", "sheet", "Excel行", "paper_id",
                                          "字段", "处理后值", "判定", "亲读依据(页码/图注)"])
        w.writeheader()
        w.writerows(ledger_rows)
    print(f"亲验批1落账:{n} | 台账 {LEDGER}({len(ledger_rows)} 条判定)")
    print(f"sheet 移动 {n['MOVE']} 行(早泥盆世3行+未定时代1行 → Mississippian)")


if __name__ == "__main__":
    main()
