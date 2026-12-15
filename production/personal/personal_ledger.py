#!/usr/bin/env python3
"""判定落账器(2026-11-24):把逐格判定写进核查工作簿的共用实现。

personal_verify_batch1.py / apply_personal_verdicts.py 此前各自按
"sheet 名 + Excel 行号"定位并直接改格,存在四个问题:

  1. 行号会变。工作簿重新生成、或行在 sheet 之间搬动之后,同一行号指向
     另一篇论文的行 —— 判定被写到别人的行上并涂成"已确认"。
  2. paper_id 校验形同虚设。batch1 的校验是死代码(`if False`);
     apply_personal_verdicts 算出了 pid_ok,却只用它决定要不要追加备注。
  3. 备注口径与事实不符。脚本注释写明判定者是 AI 会话,写进工作簿的却是
     "亲验…本人逐页读PDF核对"。
  4. 判定只以字体颜色和 CSV 存在,进不了评测。

本模块的规则:
  * 定位:优先用工作簿备注里的稳定键 ``KEY:<paper_id>|<figure_id>|<panel_id>``
    (export_stage_format.py 写入);只有旧格式判定文件才退回 sheet+行号,
    且该行的 ``ID:<paper_id>`` 必须与判定的论文一致 —— 不一致一律拒写并记 SKIP。
  * 阅读者:判定文件用 ``reader: {"kind": "ai"|"human", ...}`` 声明;备注写
    实际口径,未声明就写"阅读者未声明",绝不写"本人"。
  * 幂等:按文件内容哈希记录已处理的判定文件;内容没变不重复落账,变了才重做
    (备注不重复追加)。同一行同一格重复写入是安全的(SET 写同一个值)。
  * 金标准导出:文中鉴定列的判定转成 gold JSONL(``scripts/eval/evaluate.py`` 可直接
    读取),让这些逐格阅读进入评测,而不只是颜色。

判定文件格式(一篇论文一个 JSON):
    {"paper": "<paper_id>", "pdf": "...", "pages": "1-15", "batch": "批1",
     "reader": {"kind": "ai", "model": "...", "date": "2026-11-17"},
     "verdicts": [
       {"figure": "<figure_id>", "panel": "<panel_id 或省略>",
        "cells": {"6": ["SET", "Sasayama section", "标题原文"],
                  "15": ["READ", "Pseudoalbaillella longicornis", "Plate1 图注 fig8"]},
        "move_to": "Mississippian"}]}

动词:
    SET    依原文改 / 补(红字),无条件写入
    READ   "我读到的是这个值":格为空或不同 → 写入(红字,台账记 SET);
           已经一致 → 确认(绿字,台账记 GREEN)
    GREEN  逐行确认现值无误(绿字)
    REDBG  确认有误但无法修正(黑字红底),内容不动
    INFER  按论文范围推断、非逐行确认(灰色斜体,不算确认,不进金标准)
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
import shutil
import sys
from copy import copy
from pathlib import Path

import openpyxl
from openpyxl.styles import Font, PatternFill

TNR = "Times New Roman"
F_GREEN = Font(name=TNR, size=11, color="008000")
F_RED = Font(name=TNR, size=11, color="C00000")
F_BLACK = Font(name=TNR, size=11)
F_INFER = Font(name=TNR, size=11, italic=True, color="7F7F7F")
FILL_RED = PatternFill("solid", fgColor="FF8080")

HDRS = [
    "Modified stage",
    "Original stage",
    "Biozone",
    "Ref",
    "Country",
    "State",
    "Section",
    "样品号/层位",
    "经度",
    "纬度",
    "lng",
    "lat",
    "Lithology",
    "Formation",
    "Tectonic belt",
    "文中鉴定",
    "修改鉴定",
    "Genus",
    "Family",
    "Order",
    "Figure",
    "备注",
]
N_COLS = len(HDRS)
COL_NOTE = 21  # 0 基列号
COL_SPECIES = 15
VERBS = ("SET", "READ", "GREEN", "REDBG", "INFER")
READER_KINDS = ("human", "ai")
LEDGER_FIELDS = [
    "阅读者",
    "论文",
    "PDF",
    "亲读页",
    "sheet",
    "Excel行",
    "字段",
    "判定",
    "处理后值",
    "依据",
    "KEY",
]

_KEY_RE = re.compile(r"KEY:([^;|]*)\|([^;|]*)\|([^;|]*)")
_NOTE_SHEET = "说明"


def row_key(paper_id, figure_id, panel_id) -> str:
    return f"KEY:{paper_id}|{figure_id or ''}|{panel_id or ''}"


def index_workbook(wb) -> dict[str, list[tuple[str, int]]]:
    """KEY → [(sheet, Excel 行号)]。备注列(第 22 列)里带 KEY 的行都被索引。"""
    index: dict[str, list[tuple[str, int]]] = {}
    for ws in wb.worksheets:
        if ws.title == _NOTE_SHEET:
            continue
        for row in range(2, ws.max_row + 1):
            note = ws.cell(row=row, column=COL_NOTE + 1).value
            if not note:
                continue
            for m in _KEY_RE.finditer(str(note)):
                index.setdefault(f"KEY:{m.group(1)}|{m.group(2)}|{m.group(3)}", []).append(
                    (ws.title, row)
                )
    return index


def _note_of(ws, row) -> str:
    return str(ws.cell(row=row, column=COL_NOTE + 1).value or "")


class Locator:
    """判定 → 工作簿里的那一行。定位不到或论文对不上一律返回 None。"""

    def __init__(self, wb):
        self.wb = wb
        self.by_key = index_workbook(wb)

    def resolve(self, paper, figure=None, panel=None, sheet=None, row=None):
        # 稳定键优先
        if figure is not None:
            hits = self.by_key.get(row_key(paper, figure, panel)) or []
            if len(hits) == 1:
                return hits[0]
            return None  # 没有这个键,或同一个键出现多次(无法确定指哪一行)
        # 旧格式:只有 sheet + 行号。行号可能已经错位,所以这一行的
        # ID 必须就是判定的论文 —— 这正是旧实现漏掉的一步。
        if sheet is None or row is None or sheet not in self.wb.sheetnames:
            return None
        ws = self.wb[sheet]
        if not isinstance(row, int) or row < 2 or row > ws.max_row:
            return None
        if f"ID:{paper}" not in _note_of(ws, row):
            return None
        return (sheet, row)


def reader_mark(reader, batch, pdf, pages) -> str:
    """写进备注的核验标记 —— 与实际阅读者一致。"""
    reader = reader if isinstance(reader, dict) else {}
    kind = str(reader.get("kind") or "")
    where = f"PDF {pdf}" + (f" 页 {pages}" if pages else "")
    tag = batch or ""
    if kind == "human":
        return f"亲验:{tag}(人工逐页读PDF核对;{where})"
    if kind == "ai":
        who = " ".join(str(reader.get(k)) for k in ("model", "date") if reader.get(k))
        return f"核验:{tag}(AI阅读{(' ' + who) if who else ''};{where})"
    return f"核验:{tag}(阅读者未声明;{where})"


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _copy_cell(src, dst) -> None:
    dst.value = src.value
    dst.font = copy(src.font)
    dst.fill = copy(src.fill)
    dst.number_format = src.number_format


def _species_gold(gold: list, key: str, paper: str, cell, done: str, kind: str, val) -> None:
    """文中鉴定列的判定 → 一条金标准记录(只收带图板标签的图板行)。"""
    m = _KEY_RE.match(key)
    if not m or not m.group(3):
        return
    if done == "SET":
        species, verdict = str(val), "corrected"
    elif done == "GREEN":
        species, verdict = ("" if cell.value is None else str(cell.value)), "confirmed"
    elif done == "REDBG":
        species, verdict = "", "wrong"  # 提取的种名是错的,正确名称未知
    else:
        return  # INFER 不进金标准
    gold.append(
        {
            "paper_id": paper,
            "figure_id": m.group(2),
            "panel_id": m.group(3),
            "species": species,
            "source": f"personal-{kind}",
            "verdict": verdict,
            "key": key,
        }
    )


def _apply_moves(wb, moves: list[tuple[str, int, str]], n: dict) -> None:
    """把行追加到目标 sheet,再从原 sheet 删除。按源 sheet 分组、行号降序删除,
    免得删一行之后其余行号错位。"""
    by_src: dict[str, list[tuple[int, str]]] = {}
    seen: dict[tuple[str, int], str] = {}
    for sheet, row, target in moves:
        key = (sheet, row)
        if key in seen:
            if seen[key] != target:
                raise ValueError(f"conflicting move_to targets for {sheet}!{row}")
            continue
        seen[key] = target
        by_src.setdefault(sheet, []).append((row, target))
    for sheet, items in by_src.items():
        if sheet not in wb.sheetnames:
            continue
        ws = wb[sheet]
        for row, target in sorted(items, reverse=True):
            if target == sheet:
                continue  # 已经在目标 sheet
            if target not in wb.sheetnames:
                # 首批行搬进某个阶时,该 sheet 通常还不存在:建表并复制表头
                new_ws = wb.create_sheet(title=target[:31])
                for col in range(1, N_COLS + 1):
                    _copy_cell(ws.cell(row=1, column=col), new_ws.cell(row=1, column=col))
            dst = wb[target]
            new_row = dst.max_row + 1
            for col in range(1, N_COLS + 1):
                _copy_cell(ws.cell(row=row, column=col), dst.cell(row=new_row, column=col))
            ws.delete_rows(row, 1)
            n["moved"] += 1


def apply_docs(xlsx_path, docs, ledger_csv, state_path=None) -> dict:
    """把判定文件落进工作簿。返回 {"counts", "gold", "ledger_rows"}。"""
    xlsx_path, ledger_csv = Path(xlsx_path), Path(ledger_csv)
    wb = openpyxl.load_workbook(xlsx_path)
    locator = Locator(wb)
    state: dict[str, str] = {}
    if state_path and Path(state_path).exists():
        try:
            loaded = json.loads(Path(state_path).read_text(encoding="utf-8"))
            state = loaded if isinstance(loaded, dict) else {}
        except ValueError:
            state = {}
    n = {"files": 0, "applied": 0, "unchanged": 0, "skipped": 0, "moved": 0}
    ledger_rows: list[list] = []
    gold: list[dict] = []
    moves: list[tuple[str, int, str]] = []
    for doc_path in docs:
        doc_path = Path(doc_path)
        text = doc_path.read_text(encoding="utf-8")
        digest = sha256_text(text)
        if state.get(doc_path.name) == digest:
            n["unchanged"] += 1
            continue
        try:
            doc = json.loads(text)
        except ValueError as exc:
            ledger_rows.append(
                [
                    "",
                    doc_path.name,
                    "",
                    "",
                    "",
                    "",
                    "",
                    "SKIP",
                    f"判定文件不是合法 JSON: {exc}",
                    "",
                    "",
                ]
            )
            n["skipped"] += 1
            continue
        if not isinstance(doc, dict) or not doc.get("paper"):
            ledger_rows.append(
                ["", doc_path.name, "", "", "", "", "", "SKIP", "判定文件缺少 paper 字段", "", ""]
            )
            n["skipped"] += 1
            continue
        n["files"] += 1
        paper = str(doc["paper"])
        pdf = str(doc.get("pdf") or "")
        pages = doc.get("pages") or ""
        batch = str(doc.get("batch") or "")
        reader = doc.get("reader") if isinstance(doc.get("reader"), dict) else {}
        kind = str(reader.get("kind") or "undeclared")
        if kind not in READER_KINDS:
            kind = "undeclared"
        mark = reader_mark(reader, batch, pdf, pages)
        for vd in doc.get("verdicts") or []:
            if not isinstance(vd, dict):
                continue
            addr = locator.resolve(
                paper,
                figure=vd.get("figure"),
                panel=vd.get("panel"),
                sheet=vd.get("sheet"),
                row=vd.get("row"),
            )
            if addr is None:
                ledger_rows.append(
                    [
                        kind,
                        paper,
                        pdf,
                        pages,
                        str(vd.get("sheet", "")),
                        str(vd.get("row", "")),
                        "",
                        "SKIP",
                        "定位不到该行(稳定键缺失 / 行号错位 / 论文不符)",
                        "",
                        row_key(paper, vd.get("figure"), vd.get("panel")),
                    ]
                )
                n["skipped"] += 1
                continue
            sheet, row = addr
            ws = wb[sheet]
            note = _note_of(ws, row)
            key_m = _KEY_RE.search(note)
            key = key_m.group(0) if key_m else row_key(paper, vd.get("figure"), vd.get("panel"))
            for col_name, action in (vd.get("cells") or {}).items():
                try:
                    col = int(col_name)
                except (TypeError, ValueError):
                    col = -1
                if not 0 <= col < N_COLS or not isinstance(action, (list, tuple)) or not action:
                    ledger_rows.append(
                        [
                            kind,
                            paper,
                            pdf,
                            pages,
                            sheet,
                            row,
                            str(col_name),
                            "SKIP",
                            "列号越界或判定格式不对",
                            "",
                            key,
                        ]
                    )
                    n["skipped"] += 1
                    continue
                verb = str(action[0]).upper()
                val = action[1] if len(action) > 1 else ""
                ev = str(action[2]) if len(action) > 2 else ""
                if verb not in VERBS:
                    ledger_rows.append(
                        [
                            kind,
                            paper,
                            pdf,
                            pages,
                            sheet,
                            row,
                            HDRS[col],
                            "SKIP",
                            f"未知动词 {verb}",
                            ev,
                            key,
                        ]
                    )
                    n["skipped"] += 1
                    continue
                cell = ws.cell(row=row, column=col + 1)
                before = "" if cell.value is None else str(cell.value)
                if verb == "SET":
                    cell.value = val
                    cell.font = F_RED
                    done = "SET"
                elif verb == "READ":
                    if before.strip() == str(val).strip():
                        cell.font = F_GREEN
                        done = "GREEN"
                    else:
                        cell.value = val
                        cell.font = F_RED
                        done = "SET"
                elif verb == "GREEN":
                    cell.font = F_GREEN
                    done = "GREEN"
                elif verb == "REDBG":
                    cell.font = F_BLACK
                    cell.fill = FILL_RED
                    done = "REDBG"
                else:  # INFER
                    cell.font = F_INFER
                    done = "INFER"
                n["applied"] += 1
                ledger_rows.append(
                    [
                        kind,
                        paper,
                        pdf,
                        pages,
                        sheet,
                        row,
                        HDRS[col],
                        done,
                        str(cell.value)[:40] if cell.value is not None else "",
                        ev[:120],
                        key,
                    ]
                )
                if col == COL_SPECIES:
                    _species_gold(gold, key, paper, cell, done, kind, val)
            if mark not in note:
                ws.cell(row=row, column=COL_NOTE + 1).value = f"{note}; {mark}"
            if vd.get("move_to"):
                moves.append((sheet, row, str(vd["move_to"])))
        state[doc_path.name] = digest
    # —— 搬 sheet 放在最后:搬动会改变行号,所有定位须在此之前完成 ——
    if moves:
        _apply_moves(wb, moves, n)
    _backup_workbook(xlsx_path)
    wb.save(xlsx_path)
    if state_path is not None:
        Path(state_path).parent.mkdir(parents=True, exist_ok=True)
        Path(state_path).write_text(
            json.dumps(state, ensure_ascii=False, indent=1, sort_keys=True), encoding="utf-8"
        )
    ledger_csv.parent.mkdir(parents=True, exist_ok=True)
    new_file = not ledger_csv.exists()
    with open(ledger_csv, "a", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        if new_file:
            w.writerow(LEDGER_FIELDS)
        w.writerows(ledger_rows)
    return {"counts": n, "gold": gold, "ledger_rows": len(ledger_rows)}


def write_gold(gold: list, out_dir, name: str) -> Path | None:
    if not gold:
        return None
    out = Path(out_dir) / f"{name}.gold.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        for rec in gold:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return out


def _backup_workbook(xlsx_path) -> None:
    """Copy the workbook next to itself before an in-place save.

    2026-12-14 (audit scripts P1-1): this module is the only writer of the
    human-reviewed 放射虫提取数据库.xlsx, and it saved straight over it with no
    backup, no dry run and no rollback - one bad run (or an interrupted
    save) destroyed the previous verdicts and notes.
    """
    src_path = Path(xlsx_path)
    if not src_path.exists():
        return
    backup = src_path.with_name(src_path.name + ".bak")
    shutil.copy2(src_path, backup)
    print(f"personal_ledger: backed up {src_path} -> {backup}", file=sys.stderr)


def relabel_notes(xlsx_path, old: str, new: str) -> int:
    """把备注里与事实不符的核验口径改成实际口径。返回改动的行数。"""
    wb = openpyxl.load_workbook(xlsx_path)
    n = 0
    for ws in wb.worksheets:
        for row in range(2, ws.max_row + 1):
            cell = ws.cell(row=row, column=COL_NOTE + 1)
            if cell.value and old in str(cell.value):
                cell.value = str(cell.value).replace(old, new)
                n += 1
    _backup_workbook(xlsx_path)
    wb.save(xlsx_path)
    return n
