#!/usr/bin/env python3
"""亲验批1(2026-11-17):AI 会话(Claude)逐页阅读 3 篇论文 PDF 共 47 页,逐行核对 47 行。

判定表(下方 CARTER_LOC / V / TAMBA_ROWS)原样保留;本脚本把它们交给共用落账器
production/personal/personal_ledger.py 去写:定位校验、改值 / 涂色、备注、台账,并把文中
鉴定列的判定导出成金标准 JSONL。

2026-11-24 重写引擎。旧版(及其补丁 batch1b)按 sheet+行号直接改格,且:
  * paper_id 校验是死代码(`if False`)—— 行号错位时判定会写到别的论文的行上;
  * 备注写"本人逐页读PDF核对",而判定来自 AI 会话读 PDF 页面;
  * 物种落格、搬 sheet 两处有实现疏漏,靠 batch1b 事后补。
现在:
  * 判定走共用落账器:定位失败或论文不符一律拒写并记台账;
  * 阅读者口径写 AI(reader.kind = "ai");
  * Carter 2007 的 16 行时代判定由 GREEN 改为 INFER —— 依据是"论文涵盖 late
    Norian–Rhaetian",这是按论文范围的推断,不是逐行确认(三色引擎对同类推断
    标的也是"补",不是"绿");
  * 物种用 READ(读到什么写什么:空则补,已一致则确认),样品号同理;
  * 搬 sheet 由判定里的 move_to 完成,不再需要 batch1b。
用法: python personal_verify_batch1.py [XLSX路径]
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

PROD = Path(__file__).resolve().parent
sys.path.insert(0, str(PROD))
import personal_ledger as PL  # noqa: E402

_EXPORT_ROOT = os.environ.get(
    "RLPE_EXPORT_ROOT", "/home/user/shenyaxuan/Radiolaria_Export_20260928"
)
XLSX = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(_EXPORT_ROOT) / "放射虫提取数据库.xlsx"
LEDGER = XLSX.parent / "查验台账_批1.csv"
BATCH = "批1"
READER = {"kind": "ai", "model": "Claude", "date": "2026-11-17"}
PAPERS = {
    "Carter2007": {
        "pid": "082f7c0d0b3aa2ea",
        "pdf": "0d61f8_Carter _ Orchard 2007 Rhaetian.pdf",
        "pages": "15 页",
    },
    "Goncuoglu2007": {
        "pid": "9811c6a5b37f1fcd",
        "pdf": "dfcf28_Goncuoglu et al 2007 Mississippian Turkey.pdf",
        "pages": "16 页",
    },
    "Tamba2009": {
        "pid": "f44ab14c435e9ed4",
        "pdf": "20c706_Mitsumura _ Kamata_2009_n_.pdf",
        "pages": "16 页",
    },
}


# ---- 判定表: (tag, sheet, row, pid, {col: (verb, value, evidence)}) ----
# verb: SET=依原文改/补(红) | READ=读到什么写什么(空或不同则写,一致则确认) |
#       GREEN=逐行确认现值(绿) | REDBG=确认有误但无法改(黑字红底) |
#       INFER=按论文范围推断,不算确认
V = []

# ============ Carter & Orchard 2007(Norian r2-r17) ============
CARTER_PID = PAPERS["Carter2007"]["pid"]
CARTER_LOC = {
    2: (
        "Epigondolella mosheri Morphotype C(牙形石)",
        "GSC 131198, GSC loc. C-173298 (=SKU-B9)",
        "Kennecott Point",
    ),
    3: ("Gorgansium richardsoni", "GSC 131224, C-173346 (=89-KUF-6)", "Kunga Island"),
    4: (
        "Pylostephanidium ankaraense",
        "GSC 131225, C-158510 (=88-SHB-3)",
        "Shields Bay, Graham Island",
    ),
    5: ("Citriduma sp. A", "GSC 131226, C-158510 (=88-SHB-3)", "Shields Bay, Graham Island"),
    6: (
        "Praemesosaturnalis latifolia",
        "GSC 131227, C-158510 (=88-SHB-3)",
        "Shields Bay, Graham Island",
    ),
    7: (
        "Praemesosaturnalis gracilis",
        "GSC 101905, C-158510 (=88-SHB-3)",
        "Shields Bay, Graham Island",
    ),
    8: ("Naboletella trispinosa", "GSC 102071, C-156743 (=88-KPA-E)", "Kennecott Point"),
    9: ("Proparvicingula moniliformis", "GSC 85919, C-140373 (=85-SP-9/1)", "Louise Island"),
    10: (
        "Bistarkum cylindratum",
        "GSC 101981, C-173275 (=89-SKUD-13)",
        "Kunga Island, southeast side",
    ),
    11: ("Globolaxtorum hullae", "GSC 131228, C-164737 (=89-KPX-3)", "Kennecott Point"),
    12: (
        "Praemesosaturnalis huxleyensis",
        "GSC 101898, C-173308 (=89-SKUB-19)",
        "Kunga Island, southeast side",
    ),
    13: (
        "Praecitriduma canthofistula",
        "GSC 85916, C-164693/14 (=87-SKUB-14)",
        "Kunga Island, southeast side",
    ),
    14: (
        "Ferresium triquetrum",
        "GSC 101966, C-164606/7 (=87-SKUD-7)",
        "Kunga Island, southeast side",
    ),
    15: ("Pentaspongodiscus? dihexacanthus", "GSC 102020, C-127798 (=86-SP-1/1)", "Louise Island"),
    16: (
        "Serilla ellisensis",
        "GSC 131236, C-173280 (=89-SKUD-18)",
        "Kunga Island, southeast side",
    ),
    17: (
        "Praecitriduma mostleri",
        "GSC 131229, C-173275 (=89-SKUD-13)",
        "Kunga Island, southeast side",
    ),
}
for r, (sp, gsc, loc) in CARTER_LOC.items():
    V.append(
        (
            "Carter2007",
            "Norian",
            r,
            CARTER_PID,
            {
                4: ("SET", "Canada", "论文标题页/图1:Queen Charlotte Islands, BC, Canada"),
                6: ("SET", loc, f"Plate图注 GSC locs → {loc}(比原值QCI更精确)"),
                12: (
                    "REDBG",
                    "",
                    "conglomerate 为内华达 Tyaughton Creek 语境(p.4),与 QCI 图版无关,串染",
                ),
                13: (
                    "REDBG",
                    "",
                    "Gabbs Formation 属内华达 New York Canyon(p.6);Kennecott/QCI 剖面为 Peril/Sandilands(Fig.2, p.2),逐样定层原文未给 → 保留原值标红底",
                ),
                # Carter 行的鉴定格原本就有值:这里只是逐条确认(不用 READ 覆写 ——
                # 判定表里的 sp 带"(牙形石)"这类注记,不是规范的种名)
                15: ("GREEN", "", f"Plate 1/2 图注逐条核对:鉴定 {sp}"),
                7: ("GREEN", "", f"图注样品号 {gsc}"),
                # 按论文范围的推断,不是逐行确认 → INFER
                0: (
                    "INFER",
                    "",
                    "Norian:论文涵盖 late Norian-Rhaetian;E. mosheri 为晚 Norian 带分子",
                ),
            },
        )
    )

# ============ Göncüoğlu et al. 2007 ============
GONC = PAPERS["Goncuoglu2007"]["pid"]
V += [
    (
        "Goncuoglu2007",
        "Early Devonian",
        2,
        GONC,
        {
            0: (
                "SET",
                "Mississippian",
                "00CO 系列样品=Nohutluk Tepe 剖面,晚图尔期-维宪期(p.437-438),非早泥盆世;移 sheet",
            ),
            6: ("SET", "Nohutluk Tepe section", "Fig.10/11 剖面名"),
            7: ("SET", "00CO10", "Fig.12 图注:图 5 标本来自 00CO10,原值 00CO11 是同图牙形石样品"),
            12: ("GREEN", "", "chert/石灰岩互层语境一致"),
            13: ("SET", "Nohutluk Formation", "Fig.11 剖面所属组;原值串入 Gondwana/Harlak"),
            15: ("GREEN", "", "Albaillella paradoxa group ✓(Fig.12.5)"),
            2: ("GREEN", "", "生物带字面与论文一致(论文将该组合定为晚图尔期-维宪期,p.437)"),
        },
    ),
    (
        "Goncuoglu2007",
        "Early Devonian",
        3,
        GONC,
        {
            0: ("SET", "Mississippian", "同上,移 sheet"),
            6: ("SET", "Nohutluk Tepe section", "Fig.10/11"),
            7: ("SET", "00CO10", "Fig.12 图注:图 6-11 标本全部来自 00CO10"),
            13: ("SET", "Nohutluk Formation", "Fig.11"),
            15: ("GREEN", "", "Belowea variabilis ✓(Fig.12.6-11)"),
        },
    ),
    (
        "Goncuoglu2007",
        "Early Devonian",
        4,
        GONC,
        {
            0: ("SET", "Mississippian", "同上,移 sheet"),
            6: ("SET", "Nohutluk Tepe section", "Fig.10/11"),
            7: ("GREEN", "", "00CO6 ✓(Fig.12.14 原文)"),
            15: ("GREEN", "", "Archocyrtium sp. ✓(Fig.12.14)"),
        },
    ),
    (
        "Goncuoglu2007",
        "Mississippian",
        2,
        GONC,
        {
            6: (
                "SET",
                "Harlak village (type locality)",
                "p.431:Sg261 采自 Harlak Formation 型剖面(Akşehir-Yalvaç 公路剖面,Harlak 村以南 2 km);Gondwana 为古板块名(Fig.13),非剖面",
            ),
            13: (
                "SET",
                "Harlak Formation, Gökdere Member",
                "p.431:Sg261 位于 Gökdere Member 底界之上 2.5 m;原值 Kuz(=Kız)Member 张冠李戴",
            ),
            8: ("SET", "38°06'E", "p.431 Sg261 GPS 原文照录(数值疑排印有误,照录不修饰)"),
            9: ("SET", "42°39'06\"N", "同上"),
            15: ("GREEN", "", "Gnathodus pseudosemiglaber ✓(Fig.5.3-7 来自 Sg261)"),
            7: ("GREEN", "", "Sg261 ✓"),
            2: ("GREEN", "", "Upper typicus Zone ✓(p.433:Sg261 限于晚图尔期)"),
            12: ("GREEN", "", "grey laminated recrystallized limestones ✓(p.431)"),
        },
    ),
    (
        "Goncuoglu2007",
        "Mississippian",
        3,
        GONC,
        {
            6: ("SET", "Harlak village (type locality)", "同 r2"),
            13: ("SET", "Harlak Formation, Gökdere Member", "同 r2"),
            8: ("SET", "38°06'E", "Sg261 GPS 原文照录"),
            9: ("SET", "42°39'06\"N", "同上"),
            15: ("GREEN", "", "Gnathodus semiglaber ✓(Fig.5.13 来自 Sg261)"),
            7: ("GREEN", "", "Sg261 ✓"),
        },
    ),
    (
        "Goncuoglu2007",
        "Mississippian",
        4,
        GONC,
        {
            6: (
                "SET",
                "Konya area (Bolkar Dağı Unit)",
                "Fig.7 图注:KC-16 位于 Konya 地区 Bolkar Dağı Unit",
            ),
            15: ("GREEN", "", "Cribrospira ex gr. panderi ✓(Fig.7.2)"),
            7: ("GREEN", "", "KC-16 ✓"),
            0: ("GREEN", "", "Mississippian ✓(Halıcı Group)"),
        },
    ),
    (
        "Goncuoglu2007",
        "Mississippian",
        5,
        GONC,
        {
            6: ("SET", "Konya area (Bolkar Dağı Unit)", "Fig.7 图注"),
            15: ("GREEN", "", "Koninckopora ex gr. inflata ✓(Fig.7.4)"),
            7: ("GREEN", "", "KC-16 ✓"),
        },
    ),
    (
        "Goncuoglu2007",
        "未定时代",
        622,
        GONC,
        {
            0: (
                "SET",
                "Mississippian",
                "Nohutluk Tepe 剖面=upper Tournaisian-upper Viséan(Fig.11);移 sheet",
            ),
            6: ("GREEN", "", "Nohutluk Tepe, Cataloturan Nappe ✓"),
            13: ("GREEN", "", "Nohutluk Formation ✓(Fig.11)"),
            12: ("GREEN", "", "mudstone 与剖面柱状图一致 ✓"),
        },
    ),
]

# ============ Mitsumura & Kamata 2009(Permian r132-r154) ============
TAMBA = PAPERS["Tamba2009"]["pid"]
# (row, plate_fig, 物种, 样品, 时代)
TAMBA_ROWS = {
    132: (
        "Pseudoalbaillella longicornis",
        "Fj-17",
        "Capitanian",
        "Follicucullus scholasticus Zone",
        "Plate1 图注 fig7-9=P. longicornis(7: Fj-19, 8: Fj-17, 9: Fj-21)→panel8=Fj-17;原值 Fj-06 是 fig1/2(cf. globosa)与 fig12-13(monacanthus)的样品,错配",
    ),
    133: (
        "Hegleria (?) sp.",
        "Fj-62",
        "Wuchiapingian-Changhsingian",
        "Albaillella cavitata Zone",
        "Plate4 fig9=Hegleria(?) sp.(Fj-62)",
    ),
    134: (
        "Follicucullus sp. B",
        "Fj-68",
        "Wuchiapingian-Changhsingian",
        "Albaillella cavitata Zone",
        "Plate2 fig10=F. sp. B(Fj-68)",
    ),
    135: (
        "Pseudoalbaillella globosa",
        "Fj-19",
        "Capitanian",
        "Follicucullus scholasticus Zone",
        "Plate1 图注 fig1,2,6=P. cf. globosa(6: Fj-19)→panel6=Fj-19;原值 Fj-06 是 fig1 的样品,错配;论文种名为 cf. globosa",
    ),
    136: (
        "Albaillella sp. G",
        "Fj-49",
        "Wuchiapingian-Changhsingian",
        "Albaillella cavitata Zone",
        "Plate3 fig1=Albaillella sp. G(Fj-49)",
    ),
    137: (
        "Archaeospongoprunidae gen. et sp. indet.",
        "Fj-70",
        "Wuchiapingian-Changhsingian",
        "Albaillella cavitata Zone",
        "Plate4 fig2(Fj-70)",
    ),
    138: (
        "Follicucullus cf. charveti",
        "Fj-62",
        "Wuchiapingian-Changhsingian",
        "Albaillella cavitata Zone",
        "Plate2 fig3(Fj-62)",
    ),
    139: (
        "Albaillella yamakitai",
        "Fj-49",
        "Wuchiapingian-Changhsingian",
        "Albaillella cavitata Zone",
        "Plate3 fig4(Fj-49)",
    ),
    140: (
        "Follicucullus cf. flax",
        "Fj-62",
        "Wuchiapingian-Changhsingian",
        "Albaillella cavitata Zone",
        "Plate2 fig5(Fj-62)",
    ),
    141: (
        "Entactinosphaera sp. B",
        "Fj-70",
        "Wuchiapingian-Changhsingian",
        "Albaillella cavitata Zone",
        "Plate4 fig7(Fj-70)",
    ),
    142: (
        "Yujingella triacantha",
        "Fj-59",
        "Wuchiapingian-Changhsingian",
        "Albaillella cavitata Zone",
        "Plate4 fig12(Fj-59)",
    ),
    143: (
        "Staulonche (?) sp.",
        "Fj-68",
        "Wuchiapingian-Changhsingian",
        "Albaillella cavitata Zone",
        "Plate4 fig14(Fj-68)",
    ),
    144: (
        "Albaillella cavitata",
        "Fj-60",
        "Wuchiapingian-Changhsingian",
        "Albaillella cavitata Zone",
        "Plate2 fig16(Fj-60)",
    ),
    145: (
        "Albaillella protolevis",
        "Fj-68",
        "Wuchiapingian-Changhsingian",
        "Albaillella cavitata Zone",
        "Plate2 fig17(Fj-68)",
    ),
    146: (
        "Albaillella protolevis",
        "Fj-68",
        "Wuchiapingian-Changhsingian",
        "Albaillella cavitata Zone",
        "Plate2 fig18(Fj-68)",
    ),
    147: (
        "Albaillella protolevis",
        "Fj-68",
        "Wuchiapingian-Changhsingian",
        "Albaillella cavitata Zone",
        "Plate2 fig19(Fj-68)",
    ),
    148: (
        "Follicucullus ventricosus",
        "Fj-47",
        "Wuchiapingian-Changhsingian",
        "Albaillella cavitata Zone",
        "Plate1 fig20=F. ventricosus(20: Fj-47);原值 T00 在论文中无出处",
    ),
    149: (
        "Albaillella cavitata",
        "Fj-53",
        "Wuchiapingian-Changhsingian",
        "Albaillella cavitata Zone",
        "Plate2 fig13(Fj-53)",
    ),
    150: (
        "Follicucullus scholasticus",
        "Fj-28",
        "Capitanian",
        "Follicucullus scholasticus Zone",
        "Plate1 fig15=F. scholasticus(15: Fj-28);原值 T00 无出处",
    ),
    151: (
        "Albaillella cavitata",
        "Fj-46",
        "Wuchiapingian-Changhsingian",
        "Albaillella cavitata Zone",
        "Plate2 fig11(Fj-46)",
    ),
    152: (
        "Pseudotormentus sp.",
        "Fj-65",
        "Wuchiapingian-Changhsingian",
        "Albaillella cavitata Zone",
        "Plate4 fig21(Fj-65)",
    ),
    153: (
        "Raciditor gracilis",
        "Fj-47",
        "Wuchiapingian-Changhsingian",
        "Albaillella cavitata Zone",
        "Plate4 fig22(Fj-47)",
    ),
    154: (
        "Raciditor scalae",
        "Fj-66",
        "Wuchiapingian-Changhsingian",
        "Albaillella cavitata Zone",
        "Plate4 fig23(Fj-66)",
    ),
}
for r, (sp, smp, stage, zone, ev) in TAMBA_ROWS.items():
    acts = {
        12: ("SET", "bedded chert", "论文:bedded chert sequence(積層チャート)"),
        4: ("SET", "Japan", "标题:Southwest Japan;剖面在 Hyogo"),
        14: ("GREEN", "", "Tanba Belt ✓(标题原文)"),
        15: ("READ", sp, f"Plate 图注逐条核对:{sp}"),
        2: (
            "SET",
            zone,
            "样品带归属(p.547:scholasticus带<Fj-40;charveti带Fj-40-43;cavitata带≥Fj-44)",
        ),
        0: (
            "SET",
            stage,
            "p.548:scholasticus带=Capitanian;cavitata带=Wuchiapingian-前期Changhsingian",
        ),
    }
    if smp:
        verb = "SET" if r in (132, 135, 148, 150) else "SET"
        acts[7] = (verb, smp, ev)
    else:
        acts[7] = ("GREEN", "", "")
    V.append(("Tamba2009", "Permian", r, TAMBA, acts))
# Sec: Kuwahara 错(引用作者名)→Sasayama;Sasayama ✓(标题)
V.append(
    (
        "Tamba2009",
        "Permian",
        132,
        TAMBA,
        {
            6: (
                "SET",
                "Sasayama section",
                "标题:Sasayama section of the Tanba Belt;Kuwahara 是论文引用作者(Kuwahara 1999),非剖面",
            )
        },
    )
)
V.append(("Tamba2009", "Permian", 135, TAMBA, {6: ("SET", "Sasayama section", "同 r132")}))
for r in range(133, 155):
    if r in (132, 135):
        continue
    V.append(("Tamba2009", "Permian", r, TAMBA, {6: ("GREEN", "", "Sasayama section ✓(标题原文)")}))


def build_docs():
    """判定表 → 落账器的判定文件(每篇论文一份)。"""
    docs = []
    for tag in ("Carter2007", "Goncuoglu2007", "Tamba2009"):
        meta = PAPERS[tag]
        verdicts = []
        for vtag, sheet, row, _pid, acts in V:
            if vtag != tag:
                continue
            vd = {
                "sheet": sheet,  # 旧式地址:落账器会校验该行的 ID 与论文一致
                "row": row,
                "cells": {
                    str(col): [verb, val, ev] for col, (verb, val, ev) in sorted(acts.items())
                },
            }
            if tag == "Goncuoglu2007" and sheet in ("Early Devonian", "未定时代"):
                vd["move_to"] = "Mississippian"
            verdicts.append(vd)
        docs.append(
            {
                "paper": meta["pid"],
                "pdf": meta["pdf"],
                "pages": meta["pages"],
                "batch": BATCH,
                "reader": READER,
                "verdicts": verdicts,
            }
        )
    return docs


def main():
    tmp = Path(XLSX).parent / "_batch1_verdicts"
    tmp.mkdir(parents=True, exist_ok=True)
    paths = []
    for doc in build_docs():
        path = tmp / f"{doc['paper']}.json"
        path.write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")
        paths.append(path)
    result = PL.apply_docs(XLSX, paths, LEDGER, state_path=tmp / "_processed.json")
    n = result["counts"]
    gold_path = PL.write_gold(result["gold"], tmp, BATCH)
    print(
        f"亲验批1落账:写入 {n['applied']} 格,拒写 {n['skipped']},搬 sheet {n['moved']}"
        f" | 台账 {LEDGER}({result['ledger_rows']} 行)"
    )
    print("阅读者口径: AI(判定来自 AI 会话读 PDF 页面)")
    if gold_path:
        print(f"金标准: {gold_path}({len(result['gold'])} 条)")
    return 3 if n["skipped"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
