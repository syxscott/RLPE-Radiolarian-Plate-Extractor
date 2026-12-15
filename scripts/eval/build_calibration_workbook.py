#!/usr/bin/env python3
"""Build the pilot calibration annotation workbook (W1 B3, 2026-11-01).

Samples papers from the corpus-composition survey across the three
morphologies the 10-paper audit found in the real corpus:

  composite_plate  a plate whose caption lists many printed panels
                   (figs 1-24 style) — Baxter 2010 archetype
  sparse_plate     plate with few/no panel labels in the caption —
                   Saito 1993 archetype (explanation elsewhere)
  table_paper      species lists / range charts, no micrographs —
                   Bak & Bak 2019 archetype

For every sampled paper it parses plate captions, expands printed
panel labels ("figs 1-6" → 1..6), and writes an xlsx the human
annotators fill (species verbatim incl. cf./aff., uncertainty notes).
Two annotators get separate sheets; disagreements are resolved into
the "arbitrated" sheet.

This is the CODE half of B3 — the annotation itself is the human L0.

Usage:
    python scripts/eval/build_calibration_workbook.py \
        --survey docs/corpus/composition_2026_11_01.json \
        --root /path/to/pdf_corpus \
        --out data/gold_calibration/calibration_pilot_2026_11_01.xlsx
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path

import fitz

try:
    import openpyxl
    from openpyxl.styles import Alignment, Font, PatternFill
except ImportError:  # pragma: no cover
    print("openpyxl required: pip install openpyxl", file=sys.stderr)
    raise SystemExit(2)

PLATE_CAPTION_RE = re.compile(
    r"(?:^|\n)\s*(?:Plate|Pl\.|Tafel|图版|図版)\s*([0-9]{1,3}|[IVXL]{1,6})\b"
    r"[^\n]{0,600}",
    re.I,
)
FIGS_RANGE_RE = re.compile(r"\bfigs?\.\s*([0-9]{1,3})\s*[-–]\s*([0-9]{1,3})", re.I)
FIG_ONE_RE = re.compile(r"\bfigs?\.\s*([0-9]{1,3})\b", re.I)


def expand_panels(caption: str) -> list[str]:
    """Printed panel labels referenced by a caption, expanded."""
    labels: list[str] = []
    for m in FIGS_RANGE_RE.finditer(caption):
        a, b = int(m.group(1)), int(m.group(2))
        if 1 <= a <= b <= 60:
            labels.extend(str(i) for i in range(a, b + 1))
    for m in FIG_ONE_RE.finditer(caption):
        labels.append(m.group(1))
    # dedup preserving order
    seen: set[str] = set()
    out = []
    for l in labels:
        if l not in seen:
            seen.add(l)
            out.append(l)
    return out


def harvest(paper_path: Path, max_plates: int = 2, scan_pages: int = 80):
    """Plate captions + expanded panel labels for one PDF."""
    doc = fitz.open(paper_path)
    plates: list[dict] = []
    seen_labels: set[str] = set()
    for i in range(min(doc.page_count, scan_pages)):
        text = doc[i].get_text()
        for m in PLATE_CAPTION_RE.finditer(text):
            plate_label = m.group(1)
            caption = " ".join(m.group(0).split())[:500]
            panels = expand_panels(caption)
            key = plate_label.upper()
            if key in seen_labels:
                continue
            seen_labels.add(key)
            plates.append(
                {
                    "plate": plate_label,
                    "page": i + 1,  # 1-based for humans
                    "caption": caption,
                    "n_panels_parsed": len(panels),
                    "panels": panels,
                }
            )
            if len(plates) >= max_plates:
                break
        if len(plates) >= max_plates:
            break
    doc.close()
    return plates


def pick_papers(survey: dict, root: Path, seed: int) -> list[dict]:
    """Stratified picks: composite plates, sparse plates, table papers."""
    rng = random.Random(seed)
    by_class: dict[str, list[dict]] = {}
    for s in survey["sample"]:
        if s.get("class") in ("plate_paper", "table_paper", "uncertain"):
            by_class.setdefault(s["class"], []).append(s)

    picks: list[dict] = []

    def take(cls: str, cond, n: int, morphology: str):
        pool = [p for p in by_class.get(cls, []) if cond(p)]
        rng.shuffle(pool)
        chosen = 0
        for p in pool:
            if chosen >= n:
                break
            path = root / p["file"]
            if not path.exists():
                continue
            picks.append({**p, "morphology": morphology, "abs_path": str(path)})
            chosen += 1

    # composite plates: plate papers with a caption naming >=6 panels
    take(
        "plate_paper",
        lambda p: p.get("n_plate_captions", 0) >= 2 and p.get("n_binomials_in_captions", 0) >= 5,
        3,
        "composite_plate",
    )
    # sparse plates: plate papers with few caption binomials
    take("plate_paper", lambda p: p.get("n_binomials_in_captions", 0) < 5, 3, "sparse_plate")
    # table papers
    take("table_paper", lambda p: True, 3, "table_paper")
    # uncertain (needs human triage anyway — include a few)
    take("uncertain", lambda p: p.get("text_layer", False), 2, "uncertain")
    return picks


HEADERS = [
    "论文路径",
    "图版",
    "页码",
    "panel印刷标签",
    "图注摘录",
    "物种(逐字,保留cf./aff./sp.)",
    "属级即可?",
    "不确定/备注",
    "标注人",
    "仲裁结果",
    "仲裁备注",
]


def build_workbook(picks: list[dict], out_path: Path) -> int:
    wb = openpyxl.Workbook()
    header_fill = PatternFill("solid", fgColor="4472C4")
    header_font = Font(color="FFFFFF", bold=True)

    def sheet_with_headers(name: str) -> openpyxl.worksheet.worksheet.Worksheet:
        ws = wb.create_sheet(name)
        for ci, h in enumerate(HEADERS, 1):
            cell = ws.cell(row=1, column=ci, value=h)
            cell.fill = header_fill
            cell.font = header_font
            cell.alignment = Alignment(wrap_text=True, vertical="center")
        ws.freeze_panes = "A2"
        return ws

    instructions = wb.active
    instructions.title = "说明"
    instructions.column_dimensions["A"].width = 110
    notes = [
        "RLPE 人工标定工作簿（试点，2026-11-01）",
        "",
        "目的：为自动接受带（auto-accept band）提供人工真值。每个 panel 一行；",
        "标注人打开『论文路径』PDF 到『页码』页，对照图版上的印刷标签逐格填写：",
        "",
        "1. 物种(逐字)：图注/说明里该 panel 的学名，保留 cf./aff./sp./spp. 原样，",
        "   不要补全；图注没给则留空（不要猜）。",
        "2. 属级即可?：只能可靠鉴定到属时填 是。",
        "3. 不确定/备注：印刷标签不清、比例尺异常、panel 疑似非微照图等。",
        "4. 标注人：姓名缩写。两位标注人独立填『标注A』『标注B』两表，",
        "   仲裁后填『仲裁』表（不一致的行）。",
        "",
        "覆盖率要求：试点 15 篇 × ≤2 图版；正式集 300-500 panel 按",
        "三形态 × 置信度十分位分层扩展。",
    ]
    for i, line in enumerate(notes, 1):
        instructions.cell(row=i, column=1, value=line)

    n_rows = 0
    for ws_name in ("标注A", "标注B"):
        ws = sheet_with_headers(ws_name)
        r = 2
        for p in picks:
            plates = harvest(Path(p["abs_path"]))
            if not plates and p["morphology"] == "table_paper":
                # table papers: one row per paper asking for the
                # species×section table transcription instead of panels
                ws.cell(row=r, column=1, value=p["abs_path"])
                ws.cell(row=r, column=2, value="(表格)")
                ws.cell(row=r, column=4, value="(逐物种)")
                ws.cell(row=r, column=5, value="表格型论文：请转录种×剖面×年代表")
                r += 1
                n_rows += 1
                continue
            for plate in plates:
                panels = plate["panels"] or [""]
                for panel in panels:
                    ws.cell(row=r, column=1, value=p["abs_path"])
                    ws.cell(row=r, column=2, value=plate["plate"])
                    ws.cell(row=r, column=3, value=plate["page"])
                    ws.cell(row=r, column=4, value=panel)
                    ws.cell(row=r, column=5, value=plate["caption"])
                    r += 1
                    n_rows += 1
    sheet_with_headers("仲裁")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(out_path)
    return n_rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--survey",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "docs/corpus/composition_2026_11_01.json",
    )
    # 2026-12-14 (scripts P2-12): the default pointed at one operator's D: drive,
    # so the script either read someone else's corpus or failed with a confusing
    # "not a directory". The corpus root is now explicit.
    parser.add_argument(
        "--root",
        type=Path,
        required=True,
        help="Corpus PDF root (previously defaulted to a machine-specific path)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parents[2]
        / "data/gold_calibration/calibration_pilot_2026_11_01.xlsx",
    )
    parser.add_argument("--seed", type=int, default=20261101)
    args = parser.parse_args()

    if not args.survey.exists():
        print(
            f"survey not found: {args.survey} — run scripts/eval/corpus_composition.py first",
            file=sys.stderr,
        )
        return 2
    survey = json.loads(args.survey.read_text(encoding="utf-8"))
    picks = pick_papers(survey, args.root, args.seed)
    n_rows = build_workbook(picks, args.out)
    manifest = {
        "seed": args.seed,
        "n_papers": len(picks),
        "n_annotation_rows": n_rows,
        "morphologies": {},
        "papers": [{k: p[k] for k in ("file", "class", "morphology", "abs_path")} for p in picks],
    }
    for p in picks:
        manifest["morphologies"][p["morphology"]] = (
            manifest["morphologies"].get(p["morphology"], 0) + 1
        )
    manifest_path = args.out.with_suffix(".manifest.json")
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"papers picked: {len(picks)} ({manifest['morphologies']})")
    print(f"annotation rows: {n_rows}")
    print(f"workbook: {args.out}")
    print(f"manifest: {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
