#!/usr/bin/env python3
"""Corpus composition survey (W1 S1, 2026-11-01).

Stratified sample of the production PDF corpus, classified per paper
with programmatic heuristics:

  plate_paper    caption-parsed plate labels + species binomials in
                 captions (RLPE's primary target)
  table_paper    species lists / range charts in tables, few or no
                 specimen micrographs — the A13.5 occurrence path's
                 feedstock
  non_target     other discipline (geochemistry, sedimentology…) or
                 non-paper document (map-sheet explanations, atlases)
  uncertain      heuristics disagree — needs human glance

The classifier is heuristic (text-layer only, no vision); every paper
keeps its evidence counts so the classification can be audited.  The
output seeds the B3 calibration sampling frame.

Usage:
    python scripts/eval/corpus_composition.py \
        --root /path/to/pdf_corpus \
        --n 100 --seed 20261101 \
        --output docs/corpus/composition_2026_11_01.json
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

import fitz

AGE_RE = re.compile(
    r"\b(Permian|Triassic|Jurassic|Cretaceous|Paleogene|Neogene|Quaternary|"
    r"Carboniferous|Devonian|Silurian|Ordovician|Cambrian|Eocene|Oligocene|"
    r"Miocene|Pliocene|Pleistocene|Holocene)\b",
    re.I,
)
PLATE_LABEL_RE = re.compile(
    r"(?:^|\n)\s*(?:Plate|Pl\.|Taf\.|Tafel|图版|図版|Plates)\s*"
    r"([0-9]{1,3}|[IVXL]{1,6})\b[.\s,;:—-]*[^\n]{0,400}",
)
BINOMIAL_RE = re.compile(r"\b[A-Z][a-z]{3,}\s+(?:[a-z]{4,}|sp\.|spp\.|cf\.|aff\.)", re.I)
UM_RE = re.compile(r"\b\d{1,3}\s?[uµμ]m\b", re.I)
COORD_RE = re.compile(r"\d{1,3}[°º]\s*\d{1,2}(?:[.,]\d+)?\s*['′¢`]", re.I)
FORMATIONS_RE = re.compile(
    r"\b[A-Z][a-z]{2,}(?:\s+[A-Z][a-z]+){0,2}\s+(?:Formation|Group|Member|Fm\.|Fm)\b"
)
# Non-target disciplines: strong signature words in title/abstract context
NON_TARGET_RE = re.compile(
    r"\b(geochem|basalt|ophiolite|sedimentolog|magnetostrat|tektite|"
    r"mineralog|petrolog|isotop(?:e|ic) composition|amino acid|"
    r"seismic|gravity core|manganese nodule)\b",
    re.I,
)
RADIOLARIAN_RE = re.compile(r"\bradiolar(?:ia|ian|ians)\b", re.I)


def classify(doc: fitz.Document, text: str, n_pages_scanned: int) -> dict:
    # text layer quality
    per_page_chars = []
    for i in range(n_pages_scanned):
        per_page_chars.append(len(doc[i].get_text()))
    avg_chars = sum(per_page_chars) / max(1, len(per_page_chars))

    plate_captions = PLATE_LABEL_RE.findall(text)
    n_plate_captions = len(plate_captions)
    # species binomials INSIDE plate captions (the RLPE caption-pairing target)
    caption_text = "\n".join(m.group(0) for m in PLATE_LABEL_RE.finditer(text))
    n_binomials_in_captions = len(set(BINOMIAL_RE.findall(caption_text)))
    n_binomials_total = len(set(BINOMIAL_RE.findall(text)))
    n_um = len(set(UM_RE.findall(text)))
    n_coords = len(COORD_RE.findall(text))
    formations = sorted(set(FORMATIONS_RE.findall(text)))
    n_radiolarian = len(RADIOLARIAN_RE.findall(text))
    non_target_hits = len(NON_TARGET_RE.findall(text))
    has_range_chart_words = bool(
        re.search(
            r"\b(range chart|FAD|LAD|stratigraphic (?:range|distribution)|"
            r"延限|分布表)\b",
            text,
            re.I,
        )
    )

    # micrograph evidence: pages dominated by embedded images
    micrograph_pages = 0
    for i in range(n_pages_scanned):
        page = doc[i]
        area = page.rect.get_area() or 1.0
        img_area = 0.0
        try:
            for info in page.get_image_info():
                x0, y0, x1, y1 = info["bbox"]
                img_area += (x1 - x0) * (y1 - y0)
        except Exception:
            continue
        if img_area / area > 0.5:
            micrograph_pages += 1

    # classification (ordered, first match wins)
    if n_radiolarian < 3 and non_target_hits >= 2 and n_binomials_in_captions == 0:
        cls = "non_target"
        why = f"radiolarian mentions={n_radiolarian}, non-target hits={non_target_hits}"
    elif n_plate_captions >= 2 and n_binomials_in_captions >= 3:
        cls = "plate_paper"
        why = f"plate captions={n_plate_captions}, caption binomials={n_binomials_in_captions}"
    elif has_range_chart_words and n_binomials_total >= 10 and micrograph_pages == 0:
        cls = "table_paper"
        why = "range-chart words + many binomials + no micrograph pages"
    elif n_radiolarian >= 5 and n_binomials_total >= 15 and micrograph_pages == 0:
        cls = "table_paper"
        why = f"radiolarian={n_radiolarian}, binomials={n_binomials_total}, no micrograph pages"
    elif micrograph_pages >= 1 and n_radiolarian >= 3:
        cls = "plate_paper"
        why = f"micrograph pages={micrograph_pages}, radiolarian={n_radiolarian}"
    elif non_target_hits >= 1 and n_radiolarian < 3:
        cls = "non_target"
        why = f"non-target hits={non_target_hits}, radiolarian={n_radiolarian}"
    else:
        cls = "uncertain"
        why = (
            f"plates={n_plate_captions}, cap_binomials={n_binomials_in_captions}, "
            f"binomials={n_binomials_total}, micrograph_pages={micrograph_pages}, "
            f"radiolarian={n_radiolarian}"
        )

    return {
        "class": cls,
        "why": why,
        "pages": doc.page_count,
        "avg_chars_per_page": round(avg_chars),
        "text_layer": avg_chars > 400,
        "n_plate_captions": n_plate_captions,
        "n_binomials_in_captions": n_binomials_in_captions,
        "n_binomials_total": n_binomials_total,
        "n_um_scalebars": n_um,
        "n_coord_hits": n_coords,
        "formations": formations[:8],
        "n_micrograph_pages": micrograph_pages,
        "radiolarian_mentions": n_radiolarian,
        "non_target_hits": non_target_hits,
        "has_range_chart_words": has_range_chart_words,
    }


def survey(root: Path, n: int, seed: int, scan_pages: int) -> dict:
    # 2026-11-01: junk filter — the corpus contains OS-generated
    # thumbnail PDFs (e.g. "Boltovskoy1998/.thumbnails/text.pdf") that
    # are not papers; they would poison the sampling frame.
    pdfs = [
        p
        for p in sorted(root.rglob("*.pdf"))
        if ".thumbnails" not in p.parts and "__MACOSX" not in p.parts
    ]
    strata: dict[str, list[Path]] = {}
    for p in pdfs:
        strata.setdefault(p.parent.name, []).append(p)

    # allocation: proportional with minimum 1 per stratum
    rng = random.Random(seed)
    weights = {k: len(v) for k, v in strata.items()}
    total = sum(weights.values())
    alloc = {k: max(1, round(n * v / total)) for k, v in weights.items()}
    # trim/extend to hit n exactly
    while sum(alloc.values()) > n:
        k = max(alloc, key=lambda k: alloc[k] / weights[k])
        if alloc[k] <= 1:
            break
        alloc[k] -= 1
    while sum(alloc.values()) < n:
        k = max(weights, key=lambda k: weights[k])
        alloc[k] += 1

    sample: list[dict] = []
    errors = 0
    for stratum, files in sorted(strata.items()):
        take = min(alloc.get(stratum, 0), len(files))
        if take <= 0:
            continue
        for path in rng.sample(files, take):
            try:
                doc = fitz.open(path)
                npages = min(doc.page_count, scan_pages)
                text = "\n".join(doc[i].get_text() for i in range(npages))
                d = classify(doc, text, npages)
                d.update(
                    file=str(path.relative_to(root)),
                    stratum=stratum,
                )
                sample.append(d)
                doc.close()
            except Exception as e:  # noqa: BLE001 — survey must not die on one PDF
                errors += 1
                sample.append(
                    {
                        "file": str(path.relative_to(root)),
                        "stratum": stratum,
                        "class": "error",
                        "why": f"{type(e).__name__}: {e}",
                    }
                )

    class_counts = Counter(s["class"] for s in sample)
    strat_class = {}
    for s in sample:
        strat_class.setdefault(s["stratum"], Counter())[s["class"]] += 1

    return {
        "root": str(root),
        "n_pdfs_total": len(pdfs),
        "n_sampled": len(sample),
        "n_errors": errors,
        "seed": seed,
        "scan_pages_per_pdf": scan_pages,
        "strata_allocation": alloc,
        "class_counts": dict(class_counts),
        "class_fraction": {k: round(v / max(1, len(sample)), 4) for k, v in class_counts.items()},
        "stratum_by_class": {k: dict(v) for k, v in sorted(strat_class.items())},
        "sample": sample,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    # 2026-12-14 (scripts P2-12): the default was one operator's D: drive path.
    parser.add_argument(
        "--root",
        type=Path,
        required=True,
        help="Corpus PDF root (previously defaulted to a machine-specific path)",
    )
    parser.add_argument("--n", type=int, default=100)
    parser.add_argument("--seed", type=int, default=20261101)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scan-pages", type=int, default=60)
    args = parser.parse_args()

    if not args.root.is_dir():
        print(f"corpus root not found: {args.root}", file=sys.stderr)
        return 2
    result = survey(args.root, args.n, args.seed, args.scan_pages)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"total PDFs: {result['n_pdfs_total']}")
    print(f"sampled:    {result['n_sampled']} (errors {result['n_errors']})")
    for k, v in sorted(result["class_fraction"].items()):
        print(f"  {k:>12}: {v:6.1%}  ({result['class_counts'][k]})")
    print(f"written: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
