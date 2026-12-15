"""9-paper gold eval v4: gold-anchored.

For each paper, take the gold figure_id with the most panels, use that
figure_id as the predicted figure_id (so panel-level matching is direct),
and hand the LLM the page text plus the rendered page image.

2026-12-14 (audit scripts P1-3): this module used to run that whole
9-paper loop at import time. Every item below was a live consequence:

  * Importing it - which tests/test_gold_eval_integration.py and
    tests/test_run_research_eval_wiring.py do at pytest collection -
    issued real LLM calls and slept 60 s between papers, so collection
    alone took minutes and wrote a file into the temp dir.
  * The backend was constructed from os.environ["ANTHROPIC_API_KEY"], so
    any environment without a key turned the import into a KeyError.
  * os.environ.pop("ANTHROPIC_API_KEY") after the loop deleted the
    PROCESS-level variable, so every module imported afterwards saw no
    key. scripts/eval/run_research_eval.py still carries a hand-written
    "reload .env because a sibling import cleared the key" patch.
  * The prediction dump used the fixed <tempdir>/gold_eval_v4_preds.jsonl
    name, so two concurrent runs silently overwrote each other.
  * Both data directories were hardcoded as /home/user/shenyaxuan/...,
    so the script only ran on one machine.

Now the loop lives in main(), which runs only under __main__; the data
directories derive from the repository root with CLI overrides; the
prediction dump goes to a fresh unique temp directory; and the module
never mutates os.environ. The pure helpers (load_split,
compute_aggregate_with_ci, run_5fold_cv) stay importable because
run_research_eval imports two of them.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import random
import re
import shutil
import statistics
import sys
import tempfile
import time
import uuid
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[2]
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

from rlpe.env_loader import load_env_file  # noqa: E402
from rlpe.evaluation.metrics import _norm_species  # noqa: E402

DEFAULT_PAPERS_DIR = REPO / "data" / "pdfs"
DEFAULT_GOLD_DIR = REPO / "data" / "gold"

SLUGS = [
    "bandini2011",
    "baumgartner2008",
    "beccaro2006",
    "boughdiri2007",
    "bragin2025",
    "danelian2006",
    "feng2007",
    "hollis2006",
    "pouille2014",
]

LLM_ENV_KEYS = ("ANTHROPIC_API_KEY", "ANTHROPIC_BASE_URL", "ANTHROPIC_MODEL")

_FIGURE_PAGE_RE = re.compile(r"_p(\d{3})_pl(\d+)")
_PARAGRAPH_RE = re.compile(r"\n\s*\n")


def load_dotenv_shared() -> int:
    """Load the repo .env with the shared project-key override rules.

    Calls rlpe.env_loader rather than python-dotenv directly so this script
    agrees with the CLI and the web server about which keys the project
    owns: a globally exported ANTHROPIC_BASE_URL from some other tool must
    not win over the one in .env.
    """
    env_file = REPO / ".env"
    if not env_file.exists():
        return 0
    return load_env_file(env_file)


def missing_llm_env() -> list[str]:
    """Names of the LLM env vars that are still unset."""
    return [k for k in LLM_ENV_KEYS if not os.environ.get(k)]


def _read_gold(path: Path) -> list[dict[str, Any]]:
    text = Path(path).read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def _target_figure(gold: list[dict[str, Any]]) -> tuple[str | None, int]:
    """Gold figure carrying the most panels, plus its panel count."""
    counts: dict[str, int] = {}
    for row in gold:
        fid = row.get("figure_id", "")
        counts[fid] = counts.get(fid, 0) + 1
    if not counts:
        return None, 0
    fid = max(counts, key=lambda k: counts[k])
    return fid, counts[fid]


def _page_and_plate(figure_id: str) -> tuple[int, str | None]:
    """Split od_plate_X_pNNN_plNN into (page number, plate number).

    The plate number comes back with leading zeros stripped so the caption
    anchor matches "Plate 5", "Plate 05" and "Plate V"-free spellings.
    """
    m = _FIGURE_PAGE_RE.search(figure_id)
    if not m:
        return 0, None
    return int(m.group(1)), str(int(m.group(2)))


def _first_paragraph(
    paragraphs: list[str],
    anchor_re: re.Pattern[str] | None,
    min_len: int,
) -> str | None:
    """First paragraph that matches the anchor (when given) and fits the length window."""
    for p in paragraphs:
        if anchor_re is not None and not anchor_re.match(p):
            continue
        if len(p) < min_len or len(p) > 4000:
            continue
        best_para = p
        break
    else:
        best_para = None
    return best_para


def _select_caption(full_text: str, plate_anchor: str | None, fallback: str) -> str:
    """Pick the caption paragraph using STRUCTURAL cues only.

    Audit 2026-09-04 eval-4: the earlier selector ranked candidate
    paragraphs by how many gold species each one contained. That is
    circular - it always picked whichever paragraph already mentioned the
    gold answers, so a "Comparison with Bandini 2011 plate 5: Genus
    alpha, Genus beta..." paragraph beat the real caption and inflated F1.
    Ranking must not look at gold: anchor match first, then the first
    paragraph inside the length window, then the page text.
    """
    paragraphs = _PARAGRAPH_RE.split(full_text)
    if plate_anchor:
        anchor_re = re.compile(
            rf"^\s*(?:Plate|Fig)\.?\s*0?{plate_anchor}\b\.?",
            re.IGNORECASE,
        )
        found = _first_paragraph(paragraphs, anchor_re, 50)
        if found is not None:
            return found
    found = _first_paragraph(paragraphs, None, 100)
    return found if found is not None else fallback


def _preds_out_path(out_dir: Path | None) -> Path:
    """Where the prediction dump goes; pure, never touches the filesystem.

    A fixed <tempdir>/gold_eval_v4_preds.jsonl name let two concurrent runs
    silently overwrite each other, so a unique directory per run is used.

    2026-12-14: this helper used to ``mkdir`` the directory just for being
    called, so every caller that only asked for the path -- a run that
    raised before the dump was written, or a test asserting uniqueness --
    left an empty ``<tempdir>/gold_eval_v4_*`` directory behind forever
    (11 of them on the dev box). The name is now minted with ``uuid4`` and
    only the writer creates the directory.
    """
    if out_dir is not None:
        base = Path(out_dir)
    else:
        base = Path(tempfile.gettempdir()) / f"gold_eval_v4_{uuid.uuid4().hex[:12]}"
    return base / "preds.jsonl"


def _purge_stale_preds_dirs(max_age_sec: float = 7 * 86400.0) -> int:
    """Delete leftover ``<tempdir>/gold_eval_v4_*`` directories of our own.

    The prefix is minted only by ``_preds_out_path``, so the sweep cannot
    touch anything else in the temp directory. The directory a run just
    created stays (its mtime is now, far inside the cutoff). Returns the
    number of directories removed.
    """
    removed = 0
    cutoff = time.time() - max_age_sec
    try:
        candidates = list(Path(tempfile.gettempdir()).glob("gold_eval_v4_*"))
    except OSError:
        return 0
    for stale in candidates:
        try:
            if not stale.is_dir() or stale.stat().st_mtime > cutoff:
                continue
            shutil.rmtree(stale, ignore_errors=True)
            removed += 1
        except OSError:
            continue
    return removed


def run_eval(
    papers_dir: Path,
    gold_dir: Path,
    *,
    slugs: Sequence[str] | None = None,
    out_dir: Path | None = None,
    pause_sec: float = 60.0,
) -> dict[str, Any]:
    """Run the anchored eval and return the predictions plus the aggregate.

    Returns {"preds": [...], "preds_path": str, "aggregate": {...}, "gold_n": int}.
    """
    import pymupdf
    from PIL import Image

    from rlpe.evaluation.gold import GoldPanel
    from rlpe.evaluation.metrics import evaluate
    from rlpe.llm_backends import AnthropicCompatBackend
    from rlpe.utils import stable_id

    missing = missing_llm_env()
    if missing:
        raise RuntimeError("missing LLM environment: " + ", ".join(missing))

    papers_dir = Path(papers_dir)
    gold_dir = Path(gold_dir)
    wanted = list(slugs) if slugs is not None else list(SLUGS)

    def _to_gold_panels(rows: list[dict[str, Any]]) -> list[Any]:
        return [
            GoldPanel(
                paper_id=g["paper_id"],
                figure_id=g.get("figure_id", ""),
                panel_id=g.get("panel_id"),
                species=g.get("species"),
            )
            for g in rows
        ]

    backend = AnthropicCompatBackend(
        api_key=os.environ["ANTHROPIC_API_KEY"],
        base_url=os.environ["ANTHROPIC_BASE_URL"],
        model=os.environ["ANTHROPIC_MODEL"],
        timeout_sec=60,
    )
    system_prompt = (
        "You are an expert radiolarian paleontologist. Given a figure caption and "
        "image, extract every specimen panel. Return strict JSON array of objects "
        "with {label, species, confidence}."
    )

    all_preds: list[dict[str, Any]] = []
    t0 = time.time()
    for i, slug in enumerate(wanted):
        pdf_path = papers_dir / f"{slug}.pdf"
        gold_path = gold_dir / f"{slug}.jsonl"
        if not pdf_path.exists() or not gold_path.exists():
            print(f"\n[{i + 1}/{len(wanted)}] {slug}: missing, skip")
            continue
        pid = stable_id(pdf_path)
        print(f"\n[{i + 1}/{len(wanted)}] {slug} (paper_id={pid})")

        gold = _read_gold(gold_path)
        target_fig, n_gold_panels = _target_figure(gold)
        if target_fig is None:
            print("  no gold figures, skip")
            continue
        print(f"  target figure: {target_fig} ({n_gold_panels} gold panels)")

        page_num, plate_anchor = _page_and_plate(target_fig)
        if not page_num:
            print(f"  cannot parse page from {target_fig}, skip")
            continue

        doc = pymupdf.open(str(pdf_path))
        try:
            if page_num > len(doc):
                print(f"  page {page_num} OOR, skip")
                continue
            page = doc[page_num - 1]
            page_text = page.get_text()
            full_text = "\n".join(p.get_text() for p in doc)
            caption = _select_caption(full_text, plate_anchor, page_text)
            if pause_sec > 0 and i > 0:
                print(f"  sleeping {pause_sec:.0f}s...")
                time.sleep(pause_sec)
            pix = page.get_pixmap(dpi=150)
            img = Image.open(io.BytesIO(pix.tobytes("png")))
        finally:
            doc.close()

        print(f"  caption ({len(caption)} chars): {caption[:120]}...")
        user_prompt = f"Caption:\n{caption}\n\nReturn JSON array."
        try:
            result = backend.infer_panel(
                panel_image=img,
                caption_text=caption,
                ocr_labels=[],
                system_prompt=system_prompt,
                user_prompt=user_prompt,
            )
        except Exception as exc:  # noqa: BLE001 - one bad paper must not kill the run
            print(f"  EXC: {type(exc).__name__}: {exc}")
            continue
        if result.get("error") or result.get("fallback_used"):
            print(f"  API error: {str(result.get('error', '?'))[:80]}")
            continue
        multi = result.get("_is_multi_panel") and isinstance(result.get("panels"), list)
        panels = result["panels"] if multi else [result]
        print(f"  -> {len(panels)} panels extracted")
        for panel in panels:
            all_preds.append(
                {
                    "paper_id": pid,
                    "figure_id": target_fig,
                    "panel_id": str(panel.get("label", "")),
                    "species": panel.get("species"),
                    "confidence": panel.get("confidence", 0.0),
                }
            )

    elapsed = time.time() - t0
    print(f"\n=== Total: {len(all_preds)} preds in {elapsed:.1f}s ===")

    target_figures = {p["paper_id"]: p["figure_id"] for p in all_preds}
    print("\n--- Per-paper F1 (target figure only) ---")
    gold_for_eval: list[dict[str, Any]] = []
    for slug in wanted:
        gold_path = gold_dir / f"{slug}.jsonl"
        pdf_path = papers_dir / f"{slug}.pdf"
        if not gold_path.exists() or not pdf_path.exists():
            continue
        pid = stable_id(pdf_path)
        paper_preds = [p for p in all_preds if p["paper_id"] == pid]
        target_fig = target_figures.get(pid)
        if not paper_preds or target_fig is None:
            continue
        gold_filtered = [g for g in _read_gold(gold_path) if g.get("figure_id") == target_fig]
        agg = evaluate(paper_preds, _to_gold_panels(gold_filtered)).aggregate
        print(
            f"  {slug:20s} preds={len(paper_preds):3d} gold={len(gold_filtered):3d} | "
            f"F1={agg.get('species_f1_micro', 0):.3f} P={agg.get('species_precision', 0):.3f} "
            f"R={agg.get('species_recall', 0):.3f} panel={agg.get('panel_match_rate', 0):.3f}"
        )
        gold_for_eval.extend(gold_filtered)

    combined = evaluate(all_preds, _to_gold_panels(gold_for_eval)).aggregate
    print("\n--- COMBINED (target figures only) ---")
    print(f"preds={len(all_preds)}, gold={len(gold_for_eval)}")
    for key, value in combined.items():
        print(f"  {key}: {value:.4f}" if isinstance(value, float) else f"  {key}: {value}")

    preds_path = _preds_out_path(out_dir)
    preds_path.parent.mkdir(parents=True, exist_ok=True)
    preds_path.write_text("\n".join(json.dumps(p) for p in all_preds), encoding="utf-8")
    # Bounded housekeeping: a successful run is the only thing that ever
    # creates one of these directories, so sweeping here keeps the temp
    # dir from accumulating one per eval run forever.
    _purge_stale_preds_dirs()
    print(f"\npreds saved to {preds_path}")
    return {
        "preds": all_preds,
        "preds_path": str(preds_path),
        "aggregate": dict(combined),
        "gold_n": len(gold_for_eval),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="9-paper gold-anchored eval")
    parser.add_argument("--pdfs", type=Path, default=DEFAULT_PAPERS_DIR)
    parser.add_argument("--gold", type=Path, default=DEFAULT_GOLD_DIR)
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="prediction dump directory (default: a fresh directory under the temp dir)",
    )
    parser.add_argument("--slugs", nargs="*", default=None, help="override the paper list")
    parser.add_argument(
        "--pause",
        type=float,
        default=60.0,
        help="seconds to wait between papers (0 disables the rate-limit pause)",
    )
    args = parser.parse_args(argv)

    loaded = load_dotenv_shared()
    if loaded:
        print(f"loaded {loaded} keys from {REPO / '.env'}")
    missing = missing_llm_env()
    if missing:
        print("missing LLM environment: " + ", ".join(missing), file=sys.stderr)
        print(f"set them in {REPO / '.env'} (see .env.example) or export them", file=sys.stderr)
        return 2

    report = run_eval(
        args.pdfs,
        args.gold,
        slugs=args.slugs,
        out_dir=args.out,
        pause_sec=args.pause,
    )
    print(f"\nf1_micro={report['aggregate'].get('species_f1_micro', 0):.4f}")
    return 0


# === Added for research-grade eval (Task 5) ===
#
# These helpers do NOT depend on the LLM backend above. They are
# pure-Python, import-light, and safe to call from unit tests.
# load_split reads a JSON split file. compute_aggregate_with_ci groups
# predictions + gold by paper, computes the micro F1 point estimate, then
# derives a 95% bootstrap CI by resampling papers with replacement.
# run_5fold_cv performs 5-fold CV over the paper list and reports per-fold
# plus aggregate F1.


def load_split(path: str | Path) -> dict[str, list[str]]:
    """Load train/test split from a JSON file."""
    with open(path) as f:
        return json.load(f)


def compute_aggregate_with_ci(
    preds: list[dict],
    gold: list[dict],
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> tuple[float, tuple[float, float]]:
    """Compute micro F1 with 95% bootstrap CI.

    Returns (f1_micro, (ci_low, ci_high)).
    """
    # Group by paper. Predict all papers that appear in either preds or
    # gold, so a prediction on a paper without gold rows still counts
    # as an FP (rather than being silently dropped).
    by_paper: dict[str, tuple[list, list]] = {}
    for g in gold:
        by_paper.setdefault(g.get("paper_id", ""), ([], []))[1].append(g)
    for p in preds:
        pid = p.get("paper_id", "")
        if not pid:
            continue
        if pid not in by_paper:
            by_paper[pid] = ([], [])
        by_paper[pid][0].append(p)
    papers = list(by_paper.keys())

    def f1_micro() -> float:
        total_tp = total_fp = total_fn = 0
        for p in papers:
            pp, gp = by_paper[p]
            pset = {
                (_norm_species(x.get("species")), x.get("figure_id"), x.get("panel_id"))
                for x in pp
                if x.get("species")
            }
            gset = {
                (_norm_species(x.get("species")), x.get("figure_id"), x.get("panel_id"))
                for x in gp
                if x.get("species")
            }
            tp = len(pset & gset)
            fp = len(pset - gset)
            fn = len(gset - pset)
            total_tp += tp
            total_fp += fp
            total_fn += fn
        if total_tp == 0:
            return 0.0
        p_val = total_tp / (total_tp + total_fp)
        r_val = total_tp / (total_tp + total_fn)
        if p_val + r_val == 0:
            return 0.0
        return 2 * p_val * r_val / (p_val + r_val)

    rng = random.Random(seed)
    point = f1_micro()
    if not papers or n_bootstrap <= 0:
        return point, (point, point)
    bootstraps: list[float] = []
    for _ in range(n_bootstrap):
        sample = rng.choices(papers, k=len(papers))
        bt = total_fp_b = total_fn_b = 0
        for p in sample:
            pp, gp = by_paper[p]
            pset = {
                (_norm_species(x.get("species")), x.get("figure_id"), x.get("panel_id"))
                for x in pp
                if x.get("species")
            }
            gset = {
                (_norm_species(x.get("species")), x.get("figure_id"), x.get("panel_id"))
                for x in gp
                if x.get("species")
            }
            tp = len(pset & gset)
            fp = len(pset - gset)
            fn = len(gset - pset)
            bt += tp
            total_fp_b += fp
            total_fn_b += fn
        if bt == 0:
            bootstraps.append(0.0)
            continue
        p_v = bt / (bt + total_fp_b)
        r_v = bt / (bt + total_fn_b)
        bootstraps.append(2 * p_v * r_v / (p_v + r_v) if (p_v + r_v) > 0 else 0.0)
    bootstraps.sort()
    n_b = len(bootstraps)
    lo = bootstraps[int(0.025 * n_b)]
    hi = bootstraps[int(0.975 * n_b)]
    return point, (lo, hi)


def run_5fold_cv(
    preds_by_paper: dict[str, list[dict]],
    gold_by_paper: dict[str, list[dict]],
    all_papers: list[str],
    n_folds: int = 5,
) -> dict[str, Any]:
    """Run 5-fold cross-validation. Returns per-fold and aggregate F1.

    Each fold reports the F1 of the held-out test fold (the unseen
    generalization slice), not the train complement. Folds are produced
    via numpy.array_split so an N-paper corpus always yields exactly
    n_folds folds regardless of divisibility.
    """
    rng = random.Random(42)
    papers = sorted(all_papers)
    rng.shuffle(papers)
    folds: list[list[str]] = [list(f) for f in np.array_split(papers, n_folds) if len(f) > 0]
    fold_metrics = []
    for i, fold in enumerate(folds):
        # Score the HELD-OUT fold (test slice), not the train complement.
        preds = [x for p in fold for x in preds_by_paper.get(p, [])]
        gold = [x for p in fold for x in gold_by_paper.get(p, [])]
        f1, ci = compute_aggregate_with_ci(preds, gold, n_bootstrap=100)
        fold_metrics.append({"fold": i, "papers": list(fold), "f1": f1, "ci": ci})
    f1s = [m["f1"] for m in fold_metrics]
    return {
        "folds": fold_metrics,
        "mean_f1": statistics.mean(f1s) if f1s else 0.0,
        "std_f1": statistics.stdev(f1s) if len(f1s) > 1 else 0.0,
    }


if __name__ == "__main__":
    raise SystemExit(main())
