"""Ics Data helpers for ``rlpe.stratigraphy``."""

from __future__ import annotations

from typing import Any

# ---------------------------------------------------------------------------
# Local ICS chart (subset).  Each row has:
#   - name:  English name (also the canonical key)
#   - cn:    Chinese name
#   - rank:  "eon" | "era" | "period" | "epoch" | "age"  (ICS term)
#   - parent: name of the parent rank (or None for "phanerozoic")
#   - ma_top / ma_base:  approximate age in Ma (top = young, base = old)
# ---------------------------------------------------------------------------

_ICS_ROWS_A: list[dict[str, Any]] = [
    # Eons
    {
        "name": "Phanerozoic",
        "cn": "显生宙",
        "rank": "eon",
        "parent": None,
        "ma_top": 0,
        "ma_base": 538.8,
    },
    # Eras
    {
        "name": "Paleozoic",
        "cn": "古生代",
        "rank": "era",
        "parent": "Phanerozoic",
        "ma_top": 251.902,
        "ma_base": 538.8,
    },
    {
        "name": "Mesozoic",
        "cn": "中生代",
        "rank": "era",
        "parent": "Phanerozoic",
        "ma_top": 66,
        "ma_base": 251.902,
    },
    {
        "name": "Cenozoic",
        "cn": "新生代",
        "rank": "era",
        "parent": "Phanerozoic",
        "ma_top": 0,
        "ma_base": 66,
    },
    # Paleozoic periods
    {
        "name": "Cambrian",
        "cn": "寒武纪",
        "rank": "period",
        "parent": "Paleozoic",
        "ma_top": 486.85,
        "ma_base": 538.8,
    },
    # Cambrian series / stages (ICS 2023/09) — phase 3A 2026-08-19
    # audit: these were missing entirely, so Paleozoic radiolarian papers
    # citing named Cambrian stages ("Wuliuan", "Drumian", "Guzhangian",
    # "Paibian", "Jiangshanian", "Stage 10") collapsed to the Cambrian
    # period level and lost ~50 Myr of resolution.
    {
        "name": "Terreneuvian",
        "cn": "纽芬兰统",
        "rank": "epoch",
        "parent": "Cambrian",
        "ma_top": 521,
        "ma_base": 538.8,
    },
    {
        "name": "Series 2",
        "cn": "第二统",
        "rank": "epoch",
        "parent": "Cambrian",
        "ma_top": 506.5,
        "ma_base": 521,
    },
    {
        "name": "Miaolingian",
        "cn": "苗岭统",
        "rank": "epoch",
        "parent": "Cambrian",
        "ma_top": 497,
        "ma_base": 506.5,
    },
    {
        "name": "Furongian",
        "cn": "芙蓉统",
        "rank": "epoch",
        "parent": "Cambrian",
        "ma_top": 486.85,
        "ma_base": 497,
    },
    {
        "name": "Fortunian",
        "cn": "幸运期",
        "rank": "age",
        "parent": "Terreneuvian",
        "ma_top": 529,
        "ma_base": 538.8,
    },
    {
        "name": "Stage 2",
        "cn": "第二期",
        "rank": "age",
        "parent": "Terreneuvian",
        "ma_top": 521,
        "ma_base": 529,
    },
    {
        "name": "Stage 3",
        "cn": "第三期",
        "rank": "age",
        "parent": "Series 2",
        "ma_top": 514.5,
        "ma_base": 521,
    },
    {
        "name": "Stage 4",
        "cn": "第四期",
        "rank": "age",
        "parent": "Series 2",
        "ma_top": 506.5,
        "ma_base": 514.5,
    },
    {
        "name": "Wuliuan",
        "cn": "乌溜期",
        "rank": "age",
        "parent": "Miaolingian",
        "ma_top": 504.5,
        "ma_base": 506.5,
    },
    {
        "name": "Drumian",
        "cn": "鼓山期",
        "rank": "age",
        "parent": "Miaolingian",
        "ma_top": 500.5,
        "ma_base": 504.5,
    },
    {
        "name": "Guzhangian",
        "cn": "古丈期",
        "rank": "age",
        "parent": "Miaolingian",
        "ma_top": 497,
        "ma_base": 500.5,
    },
    {
        "name": "Paibian",
        "cn": "排碧期",
        "rank": "age",
        "parent": "Furongian",
        "ma_top": 494.2,
        "ma_base": 497,
    },
    {
        "name": "Jiangshanian",
        "cn": "江山期",
        "rank": "age",
        "parent": "Furongian",
        "ma_top": 491,
        "ma_base": 494.2,
    },
    {
        "name": "Stage 10",
        "cn": "第十期",
        "rank": "age",
        "parent": "Furongian",
        "ma_top": 486.85,
        "ma_base": 491,
    },
    {
        "name": "Ordovician",
        "cn": "奥陶纪",
        "rank": "period",
        "parent": "Paleozoic",
        "ma_top": 443.1,
        "ma_base": 486.85,
    },
    # Ordovician series / stages (ICS 2023/09) — phase 3A 2026-08-19
    # audit: these were missing entirely, so papers citing "Tremadocian",
    # "Floian", "Darriwilian", "Sandbian", "Katian", "Hirnantian"
    # collapsed to the Ordovician period level and lost ~40 Myr.
    {
        "name": "Early Ordovician",
        "cn": "早奥陶世",
        "rank": "epoch",
        "parent": "Ordovician",
        "ma_top": 471.3,
        "ma_base": 486.85,
    },
    {
        "name": "Middle Ordovician",
        "cn": "中奥陶世",
        "rank": "epoch",
        "parent": "Ordovician",
        "ma_top": 458.2,
        "ma_base": 471.3,
    },
    {
        "name": "Late Ordovician",
        "cn": "晚奥陶世",
        "rank": "epoch",
        "parent": "Ordovician",
        "ma_top": 443.1,
        "ma_base": 458.2,
    },
    {
        "name": "Tremadocian",
        "cn": "特马豆克期",
        "rank": "age",
        "parent": "Early Ordovician",
        "ma_top": 477.1,
        "ma_base": 486.85,
    },
    {
        "name": "Floian",
        "cn": "弗洛期",
        "rank": "age",
        "parent": "Early Ordovician",
        "ma_top": 471.3,
        "ma_base": 477.1,
    },
    {
        "name": "Dapingian",
        "cn": "大坪期",
        "rank": "age",
        "parent": "Middle Ordovician",
        "ma_top": 469.4,
        "ma_base": 471.3,
    },
    {
        "name": "Darriwilian",
        "cn": "达瑞威尔期",
        "rank": "age",
        "parent": "Middle Ordovician",
        "ma_top": 458.2,
        "ma_base": 469.4,
    },
    {
        "name": "Sandbian",
        "cn": "桑比期",
        "rank": "age",
        "parent": "Late Ordovician",
        "ma_top": 452.8,
        "ma_base": 458.2,
    },
    {
        "name": "Katian",
        "cn": "凯迪期",
        "rank": "age",
        "parent": "Late Ordovician",
        "ma_top": 445.2,
        "ma_base": 452.8,
    },
    {
        "name": "Hirnantian",
        "cn": "赫南特期",
        "rank": "age",
        "parent": "Late Ordovician",
        "ma_top": 443.1,
        "ma_base": 445.2,
    },
    {
        "name": "Silurian",
        "cn": "志留纪",
        "rank": "period",
        "parent": "Paleozoic",
        "ma_top": 419.62,
        "ma_base": 443.1,
    },
    # Silurian series — audit 2026-07-31 fixed a one-slot shift (the
    # original bug); 2026-10-25 refreshed to the current chart
    # (Llandovery 432.9-443.1, Wenlock 426.7-432.9, Ludlow 422.7-426.7,
    # Pridoli 419.62-422.7).
    # Phase 3B 2026-08-19: ICS 2023 formally designates these as
    # "series" rank (not "epoch") — updated for rank-type fidelity.
    {
        "name": "Llandovery",
        "cn": "兰多弗里统",
        "rank": "series",
        "parent": "Silurian",
        "ma_top": 432.9,
        "ma_base": 443.1,
    },
    {
        "name": "Wenlock",
        "cn": "文洛克统",
        "rank": "series",
        "parent": "Silurian",
        "ma_top": 426.7,
        "ma_base": 432.9,
    },
    {
        "name": "Ludlow",
        "cn": "卢德洛统",
        "rank": "series",
        "parent": "Silurian",
        "ma_top": 422.7,
        "ma_base": 426.7,
    },
    {
        "name": "Pridoli",
        "cn": "普里多利统",
        "rank": "series",
        "parent": "Silurian",
        "ma_top": 419.62,
        "ma_base": 422.7,
    },
    {
        "name": "Devonian",
        "cn": "泥盆纪",
        "rank": "period",
        "parent": "Paleozoic",
        "ma_top": 358.86,
        "ma_base": 419.62,
    },
    # Devonian series / stages (ICS 2023/09) — phase 3A 2026-08-19
    # audit: these were missing entirely, so Paleozoic radiolarian
    # papers citing "Lochkovian", "Pragian", "Emsian", "Eifelian",
    # "Givetian", "Frasnian", "Famennian" collapsed to the Devonian
    # period level and lost ~30-50 Myr of resolution. Famennian in
    # particular is the index age for the Hangenberg Event at the
    # Devonian–Carboniferous boundary.
    {
        "name": "Early Devonian",
        "cn": "早泥盆世",
        "rank": "epoch",
        "parent": "Devonian",
        "ma_top": 393.47,
        "ma_base": 419.62,
    },
    {
        "name": "Middle Devonian",
        "cn": "中泥盆世",
        "rank": "epoch",
        "parent": "Devonian",
        "ma_top": 382.31,
        "ma_base": 393.47,
    },
    {
        "name": "Late Devonian",
        "cn": "晚泥盆世",
        "rank": "epoch",
        "parent": "Devonian",
        "ma_top": 358.86,
        "ma_base": 382.31,
    },
    {
        "name": "Lochkovian",
        "cn": "洛霍考夫期",
        "rank": "age",
        "parent": "Early Devonian",
        "ma_top": 413.02,
        "ma_base": 419.62,
    },
    {
        "name": "Pragian",
        "cn": "布拉格期",
        "rank": "age",
        "parent": "Early Devonian",
        "ma_top": 410.62,
        "ma_base": 413.02,
    },
    {
        "name": "Emsian",
        "cn": "埃姆斯期",
        "rank": "age",
        "parent": "Early Devonian",
        "ma_top": 393.47,
        "ma_base": 410.62,
    },
    {
        "name": "Eifelian",
        "cn": "艾菲尔期",
        "rank": "age",
        "parent": "Middle Devonian",
        "ma_top": 387.95,
        "ma_base": 393.47,
    },
    {
        "name": "Givetian",
        "cn": "吉维特期",
        "rank": "age",
        "parent": "Middle Devonian",
        "ma_top": 382.31,
        "ma_base": 387.95,
    },
    {
        "name": "Frasnian",
        "cn": "弗拉期",
        "rank": "age",
        "parent": "Late Devonian",
        "ma_top": 372.15,
        "ma_base": 382.31,
    },
    {
        "name": "Famennian",
        "cn": "法门期",
        "rank": "age",
        "parent": "Late Devonian",
        "ma_top": 358.86,
        "ma_base": 372.15,
    },
    {
        "name": "Carboniferous",
        "cn": "石炭纪",
        "rank": "period",
        "parent": "Paleozoic",
        "ma_top": 298.9,
        "ma_base": 358.86,
    },
    {
        "name": "Permian",
        "cn": "二叠纪",
        "rank": "period",
        "parent": "Paleozoic",
        "ma_top": 251.902,
        "ma_base": 298.9,
    },
    # Permian series (ICS 2023) — audit 2026-07-31: the three
    # Permian series were missing entirely, so "Lopingian" /
    # "Guadalupian" / "Cisuralian" fell through to the (often
    # unavailable) PBDB network fallback.
    # Phase 3B 2026-08-19: ICS 2023 formally designates these as
    # "series" rank (not "epoch") — updated for rank-type fidelity.
    {
        "name": "Cisuralian",
        "cn": "乌拉尔统",
        "rank": "series",
        "parent": "Permian",
        "ma_top": 274.4,
        "ma_base": 298.9,
    },
    {
        "name": "Guadalupian",
        "cn": "瓜德鲁普统",
        "rank": "series",
        "parent": "Permian",
        "ma_top": 259.857,
        "ma_base": 274.4,
    },
    {
        "name": "Lopingian",
        "cn": "乐平统",
        "rank": "series",
        "parent": "Permian",
        "ma_top": 251.902,
        "ma_base": 259.857,
    },
    # Carboniferous subsystems / ages (ICS 2023)
    # Mississippian (early Carboniferous subsystem)
    # Phase 3B 2026-08-19: ICS 2023 formally designates
    # Mississippian / Pennsylvanian as "subsystem" rank (below
    # system / period, above series / stage), not "epoch".
    {
        "name": "Mississippian",
        "cn": "密西西比纪",
        "rank": "subsystem",
        "parent": "Carboniferous",
        "ma_top": 323.4,
        "ma_base": 358.86,
    },
    {
        "name": "Tournaisian",
        "cn": "图内期",
        "rank": "age",
        "parent": "Mississippian",
        "ma_top": 346.7,
        "ma_base": 358.86,
    },
    {
        "name": "Visean",
        "cn": "维宪期",
        "rank": "age",
        "parent": "Mississippian",
        "ma_top": 330.3,
        "ma_base": 346.7,
    },
    {
        "name": "Serpukhovian",
        "cn": "谢尔普霍夫期",
        "rank": "age",
        "parent": "Mississippian",
        "ma_top": 323.4,
        "ma_base": 330.3,
    },
    # Pennsylvanian (late Carboniferous subsystem)
    {
        "name": "Pennsylvanian",
        "cn": "宾夕法尼亚纪",
        "rank": "subsystem",
        "parent": "Carboniferous",
        "ma_top": 298.9,
        "ma_base": 323.4,
    },
    {
        "name": "Bashkirian",
        "cn": "巴什基尔期",
        "rank": "age",
        "parent": "Pennsylvanian",
        "ma_top": 315.2,
        "ma_base": 323.4,
    },
    {
        "name": "Moscovian",
        "cn": "莫斯科期",
        "rank": "age",
        "parent": "Pennsylvanian",
        "ma_top": 307,
        "ma_base": 315.2,
    },
    {
        "name": "Kasimovian",
        "cn": "卡西莫夫期",
        "rank": "age",
        "parent": "Pennsylvanian",
        "ma_top": 303.7,
        "ma_base": 307,
    },
    {
        "name": "Gzhelian",
        "cn": "格热尔期",
        "rank": "age",
        "parent": "Pennsylvanian",
        "ma_top": 298.9,
        "ma_base": 303.7,
    },
    # Mesozoic periods
    {
        "name": "Triassic",
        "cn": "三叠纪",
        "rank": "period",
        "parent": "Mesozoic",
        "ma_top": 201.4,
        "ma_base": 251.902,
    },
    # Mesozoic epochs / series (ICS 2023) — audit 2026-07-31: without
    # these, "Late Triassic" / "Upper Cretaceous" etc. classified as the
    # whole period and the Early/Middle/Late modifier was silently
    # dropped, so Ma ranges were the full-period interval (up to
    # ~25 Myr too wide, midpoints off by ~20 Myr).
    {
        "name": "Early Triassic",
        "cn": "早三叠世",
        "rank": "epoch",
        "parent": "Triassic",
        "ma_top": 247,
        "ma_base": 251.902,
    },
    {
        "name": "Middle Triassic",
        "cn": "中三叠世",
        "rank": "epoch",
        "parent": "Triassic",
        "ma_top": 237,
        "ma_base": 247,
    },
    {
        "name": "Late Triassic",
        "cn": "晚三叠世",
        "rank": "epoch",
        "parent": "Triassic",
        "ma_top": 201.4,
        "ma_base": 237,
    },
    {
        "name": "Early Jurassic",
        "cn": "早侏罗世",
        "rank": "epoch",
        "parent": "Jurassic",
        "ma_top": 174.7,
        "ma_base": 201.4,
    },
    {
        "name": "Middle Jurassic",
        "cn": "中侏罗世",
        "rank": "epoch",
        "parent": "Jurassic",
        "ma_top": 161.5,
        "ma_base": 174.7,
    },
    {
        "name": "Late Jurassic",
        "cn": "晚侏罗世",
        "rank": "epoch",
        "parent": "Jurassic",
        "ma_top": 143.1,
        "ma_base": 161.5,
    },
    {
        "name": "Lower Cretaceous",
        "cn": "早白垩世",
        "rank": "epoch",
        "parent": "Cretaceous",
        "ma_top": 100.5,
        # 2026-10-25 (round-6 P1): was 139.8 (the Berriasian TOP),
        # excluding the Berriasian from its own series. Base = the
        # Cretaceous base — 145.0 on the v2023/09 chart the table was
        # anchored to; 143.1 after the 2026-10-25 current-chart refresh.
        "ma_base": 143.1,
    },
    {
        "name": "Upper Cretaceous",
        "cn": "晚白垩世",
        "rank": "epoch",
        "parent": "Cretaceous",
        "ma_top": 66.0,
        "ma_base": 100.5,
    },
    {
        "name": "Jurassic",
        "cn": "侏罗纪",
        "rank": "period",
        "parent": "Mesozoic",
        "ma_top": 143.1,
        "ma_base": 201.4,
    },
]
