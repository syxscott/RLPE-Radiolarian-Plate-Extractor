#!/usr/bin/env python3
"""Batch-vs-sequential accuracy gate (Task 1.5 of the backend-extraction plan).

The plan adds an opt-in multi-panel LLM batching path
(PipelineConfig.llm_match_batch_size). This probe is the acceptance gate:
it runs the *same* paper twice through the production pipeline -- once with
llm_match_batch_size=1 (sequential, one match_panel call per panel) and once
with llm_match_batch_size=4 (batched, one match_panels_batch call per group
of four) -- joins the emitted rows by (paper_id, figure_id, panel_id) and
prints

    panels=N  label_agreement=0.XX  species_agreement=0.XX  species_delta=+0.0X

Metric definitions (the plan fixes the field names but not the arithmetic, so
they are pinned here and repeated in the report):

* panels            -- rows present in BOTH runs under the join key.
* label_agreement   -- share of joined rows whose label (label_text, falling
  back to panel_id) is identical in both runs.
* species_agreement -- share of joined rows whose species is identical in both
  runs (None == None counts as agreement; a species vs None counts as a
  disagreement).
* species_delta     -- species_agreement - label_agreement. Because the join
  key is panel_id, rows present in only one run are excluded from the join;
  their counts are reported separately as unmatched.

Acceptance: species_agreement >= 0.95 and species_delta >= -0.02.

Modes
-----
real (default) shells out to python -m rlpe for every run, so the probe
exercises the exact production entry point (OCR + GROBID/OpenDataLoader + the
real LLM backend resolved from the saved provider). mock runs an in-process
harness with a deterministic fake backend that returns fixed per-panel JSON,
which isolates the batch plumbing from network / OCR / provider availability.
stage4 loads one reference run rows, rebuilds the pre-Stage-4 inputs (panel
crops + caption pairs) and runs the real Stage-4 loop twice with the real
backend -- the only variable is llm_match_batch_size. Use it when the whole-
pipeline diff is confounded by pipeline non-determinism (its LLM stages
re-decide the panel set on every run).

Examples
--------
    python scripts/ops/batch_accuracy_probe.py --papers beccaro2006
    python scripts/ops/batch_accuracy_probe.py --papers beccaro2006 danelian2006 --llm-profile Minimax
    python scripts/ops/batch_accuracy_probe.py --mode mock
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / "src"

ACCEPT_SPECIES_AGREEMENT = 0.95
ACCEPT_SPECIES_DELTA = -0.02

# Fixed per-panel vocabulary for the mock backend. Real radiolarian binomials
# so the pipeline species-plausibility gate accepts them.
MOCK_SPECIES = (
    "Emiluvia orea",
    "Eucyrtidiellum unumaense",
    "Stylocapsa oblongula",
    "Unuma echinatus",
    "Stichocapsa robusta",
    "Triactoma parablakei",
    "Tricolocapsa plicarum",
    "Podobursa vannae",
    "Xitus magnus",
    "Tritrabs hayi",
    "Napora lospensis",
    "Mirifusus dianae",
)


# ---------------------------------------------------------------------------
# Row loading / scoring
# ---------------------------------------------------------------------------


def _norm_species(value: Any) -> str | None:
    """Normalise a species cell: None/blank -> None, else stripped."""
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _row_label(row: dict[str, Any]) -> str | None:
    """The panel label: label_text with a panel_id fallback."""
    label = row.get("label_text")
    if label is None or not str(label).strip():
        label = row.get("panel_id")
    return None if label is None else str(label).strip()


def _row_key(row: dict[str, Any]) -> tuple[str, str, str] | None:
    """Join key (paper_id, figure_id, panel_id); None when unkeyable."""
    paper = str(row.get("paper_id") or "").strip()
    figure = str(row.get("figure_id") or "").strip()
    panel = row.get("panel_id")
    if panel is None or not str(panel).strip():
        return None
    if not paper or not figure:
        return None
    return (paper, figure, str(panel).strip())


def load_rows(work_dir: Path) -> list[dict[str, Any]]:
    """Read <work_dir>/output/manifests/matches.jsonl (empty if absent)."""
    path = work_dir / "output" / "manifests" / "matches.jsonl"
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def score(
    rows_seq: list[dict[str, Any]],
    rows_batch: list[dict[str, Any]],
) -> dict[str, Any]:
    """Join two runs by panel key and compute the agreement metrics."""
    seq: dict[tuple[str, str, str], dict[str, Any]] = {}
    for row in rows_seq:
        key = _row_key(row)
        if key is not None and key not in seq:
            seq[key] = row
    bat: dict[tuple[str, str, str], dict[str, Any]] = {}
    for row in rows_batch:
        key = _row_key(row)
        if key is not None and key not in bat:
            bat[key] = row
    joined = sorted(set(seq) & set(bat))
    panels = len(joined)
    label_ok = 0
    species_ok = 0
    for key in joined:
        if _row_label(seq[key]) == _row_label(bat[key]):
            label_ok += 1
        if _norm_species(seq[key].get("species")) == _norm_species(bat[key].get("species")):
            species_ok += 1
    label_agreement = (label_ok / panels) if panels else 1.0
    species_agreement = (species_ok / panels) if panels else 0.0
    return {
        "panels": panels,
        "label_agreement": label_agreement,
        "species_agreement": species_agreement,
        "species_delta": species_agreement - label_agreement,
        "unmatched_seq": len(set(seq) - set(bat)),
        "unmatched_batch": len(set(bat) - set(seq)),
    }


# ---------------------------------------------------------------------------
# Real mode: production pipeline via python -m rlpe
# ---------------------------------------------------------------------------


def _subprocess_env() -> dict[str, str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(SRC)
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env["QT_QPA_PLATFORM"] = "offscreen"
    return env


def run_real(
    paper: str,
    pdf_dir: Path,
    work_dir: Path,
    batch_size: int,
    python: str,
    llm_profile: str | None,
    llm_match_samples: int,
) -> list[dict[str, Any]]:
    """Run the production pipeline on paper with the given batch size."""
    pdf = pdf_dir / f"{paper}.pdf"
    if not pdf.is_file():
        raise FileNotFoundError(f"missing PDF for paper {paper!r}: {pdf}")
    work_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        python,
        "-m",
        "rlpe",
        "--pdf-dir",
        str(pdf_dir),
        "--work-dir",
        str(work_dir),
        "--llm-enhanced-mode",
        "--llm-match-samples",
        str(llm_match_samples),
        "--llm-match-batch-size",
        str(batch_size),
        "--num-workers",
        "1",
    ]
    if llm_profile:
        cmd += ["--llm-profile", llm_profile]
    proc = subprocess.run(
        cmd,
        cwd=str(REPO),
        env=_subprocess_env(),
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        tail = ((proc.stdout or "")[-2000:]) + ((proc.stderr or "")[-2000:])
        raise RuntimeError(
            f"pipeline run failed (rc={proc.returncode}) for {paper} batch={batch_size}:\n{tail}"
        )
    return load_rows(work_dir)


# ---------------------------------------------------------------------------
# Mock mode: deterministic fake backend through the real Stage-4 loop
# ---------------------------------------------------------------------------


def _mock_panel_dict(image: Any, index: int) -> dict[str, Any]:
    """Deterministic per-image verdict.

    The same image bytes always map to the same label/species, so a batch path
    that mis-maps results back to images disagrees with the sequential path.
    """
    # usedforsecurity=False: this is a deterministic CONTENT digest used to
    # pick a mock label/species, not a cryptographic signature. The mock
    # backend only needs "same bytes -> same verdict", so MD5 is the right
    # (cheap) tool here; switching to SHA256 would change the mock outputs
    # for every image without making anything safer.
    digest = hashlib.md5(image.tobytes(), usedforsecurity=False).hexdigest()
    slot = int(digest[:8], 16) % len(MOCK_SPECIES)
    return {
        "index": index,
        "label": str(int(digest[8:16], 16) % 999 + 1),
        "species": MOCK_SPECIES[slot],
        "confidence": 0.9,
        "is_radiolarian": True,
        "reasoning": "mock backend",
    }


def run_mock(paper: str, batch_size: int, panel_cap: int) -> list[dict[str, Any]]:
    """Run the real Stage-4 loop with a deterministic fake backend."""
    if str(SRC) not in sys.path:
        sys.path.insert(0, str(SRC))

    from PIL import Image

    from rlpe.config import PipelineConfig
    from rlpe.pipeline import RadiolarianPipeline
    from rlpe.semantic_engine import SemanticEngine
    from rlpe.types import MatchResult

    class _FakeBackend:
        model = "fake-batch-model"
        enable_thinking = False

        def infer_panels(
            self,
            panel_images: list[Any],
            system_prompt: str,
            user_prompt: str,
            caption_text: str = "",
            ocr_labels: list[str] | None = None,
        ) -> list[dict[str, Any]]:
            panels = [_mock_panel_dict(img, i) for i, img in enumerate(panel_images, start=1)]
            payload = json.dumps({"panels": panels}, ensure_ascii=False)
            return [{"raw_text": payload, "usage": None}]

        def infer_panel(
            self,
            panel_image: Any,
            caption_text: str,
            ocr_labels: list[str],
            system_prompt: str,
            user_prompt: str,
            extra_image: Any = None,
        ) -> dict[str, Any]:
            payload = json.dumps(_mock_panel_dict(panel_image, 1), ensure_ascii=False)
            return {"raw_text": payload, "usage": None}

    engine = SemanticEngine(
        _FakeBackend(),
        config={"llm_skip_match_on_empty_caption": False},
    )
    count = panel_cap if panel_cap > 0 else 12
    tmp = Path(tempfile.mkdtemp(prefix=f"rlpe-probe-mock-{paper}-"))
    rows: list[MatchResult] = []
    for i in range(count):
        path = tmp / f"panel_{i + 1:03d}.png"
        Image.new("RGB", (8, 8), ((i * 7) % 256, (i * 13) % 256, (i * 29) % 256)).save(path)
        rows.append(
            MatchResult(
                paper_id=paper,
                figure_id="fig1",
                panel_id=str(i + 1),
                species=None,
                panel_path=str(path),
                bbox=[0, 0, 8, 8],
                confidence=0.5,
                metadata={},
            )
        )
    config = PipelineConfig(
        pdf_dir=Path("."),
        work_dir=Path("."),
        llm_match_batch_size=batch_size,
    )
    pipe = RadiolarianPipeline.__new__(RadiolarianPipeline)
    pipe.config = config
    pipe.semantic_engine = engine
    pipe._cancel_event = threading.Event()
    # The caption text carries every mock binomial so the pipeline genus-
    # attestation gate accepts the fake verdicts.
    caption_text = " ".join(MOCK_SPECIES)
    out = pipe._apply_llm_stage4(
        rows,
        caption_pairs=[],
        caption_text=caption_text,
        region_img=None,
    )
    return [match.to_dict() for match in out]


def _resolve_provider_extra(profile: str | None) -> dict[str, Any]:
    """Materialise a saved LLM provider into the backend extra dict."""
    settings_path = Path.home() / ".rlpe" / "llm_api.json"
    if not settings_path.is_file():
        return {}
    data = json.loads(settings_path.read_text(encoding="utf-8"))
    providers = data.get("providers") or []
    if isinstance(providers, dict):
        providers = list(providers.values())
    chosen: dict[str, Any] | None = None
    if profile:
        for provider in providers:
            if isinstance(provider, dict) and str(provider.get("name") or "") == profile:
                chosen = provider
                break
        if chosen is None:
            raise SystemExit(f"llm profile {profile!r} not found in saved settings")
    else:
        current = str(data.get("current") or "")
        for provider in providers:
            if isinstance(provider, dict) and str(provider.get("id") or "") == current:
                chosen = provider
                break
    if chosen is None:
        return {}
    return {
        "llm_api_key": chosen.get("api_key"),
        "llm_base_url": chosen.get("base_url"),
        "llm_model": chosen.get("model"),
        "data_outbound_policy": "api_redacted",
    }


def run_stage4(
    reference_work_dir: Path,
    batch_size: int,
    llm_profile: str | None,
) -> list[dict[str, Any]]:
    """Controlled comparison: hold the panel set fixed and run Stage 4 twice.

    The full pipeline is non-deterministic (its LLM stages re-decide the panel
    set on every run), so a whole-pipeline batch-vs-sequential diff is confounded.
    This mode loads one reference run's rows, rebuilds the pre-Stage-4 inputs
    (panel crops + caption pairs), and runs the real Stage-4 loop twice with the
    real backend -- the only variable is llm_match_batch_size.
    """
    if str(SRC) not in sys.path:
        sys.path.insert(0, str(SRC))

    from rlpe.config import PipelineConfig
    from rlpe.llm_backends import build_anthropic_compat_backend
    from rlpe.pipeline import RadiolarianPipeline
    from rlpe.semantic_engine import CaptionPair, SemanticEngine
    from rlpe.types import MatchResult

    rows = load_rows(reference_work_dir)
    if not rows:
        raise RuntimeError(f"no rows in reference work dir: {reference_work_dir}")
    matches: list[MatchResult] = []
    for row in rows:
        matches.append(
            MatchResult(
                paper_id=str(row.get("paper_id") or ""),
                figure_id=str(row.get("figure_id") or ""),
                panel_id=row.get("panel_id"),
                species=None,
                panel_path=row.get("panel_path"),
                bbox=row.get("bbox"),
                confidence=float(row.get("confidence") or 0.0),
                label_text=row.get("label_text"),
                caption_snippet=row.get("caption_snippet"),
                caption_text=row.get("caption_text"),
                metadata=dict(row.get("metadata") or {}),
            )
        )
    pairs_raw = (matches[0].metadata or {}).get("caption_pairs") or []
    caption_pairs = [
        CaptionPair(
            labels=[str(x) for x in (pair.get("labels") or [])],
            species=str(pair.get("species") or ""),
            modifier=str(pair.get("modifier") or ""),
            confidence=float(pair.get("confidence") or 0.0),
            notes=str(pair.get("notes") or ""),
            raw_text=str(pair.get("raw_text") or ""),
        )
        for pair in pairs_raw
        if isinstance(pair, dict)
    ]
    caption_text = str(matches[0].caption_text or matches[0].caption_snippet or "")
    backend = build_anthropic_compat_backend(_resolve_provider_extra(llm_profile))
    engine = SemanticEngine(backend, config={"llm_skip_match_on_empty_caption": False})
    config = PipelineConfig(
        pdf_dir=Path("."),
        work_dir=Path("."),
        llm_match_batch_size=batch_size,
    )
    pipe = RadiolarianPipeline.__new__(RadiolarianPipeline)
    pipe.config = config
    pipe.semantic_engine = engine
    pipe._cancel_event = threading.Event()
    out = pipe._apply_llm_stage4(
        matches,
        caption_pairs=caption_pairs,
        caption_text=caption_text,
        region_img=None,
    )
    return [match.to_dict() for match in out]


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------


def format_line(metrics: dict[str, Any]) -> str:
    """The plan one-line summary."""
    return (
        f"panels={metrics['panels']} "
        f"label_agreement={metrics['label_agreement']:.2f} "
        f"species_agreement={metrics['species_agreement']:.2f} "
        f"species_delta={metrics['species_delta']:+.2f}"
    )


def verdict(metrics: dict[str, Any]) -> bool:
    """Acceptance: species agreement high and within tolerance of label agreement."""
    return (
        metrics["species_agreement"] >= ACCEPT_SPECIES_AGREEMENT
        and metrics["species_delta"] >= ACCEPT_SPECIES_DELTA
    )


def render_report(results: list[dict[str, Any]], args: argparse.Namespace) -> str:
    """Render the markdown report body."""
    lines = [
        "# Batch-vs-sequential accuracy gate",
        "",
        f"- mode: **{args.mode}**",
        f"- papers: {', '.join(args.papers)}",
        f"- batch sizes: {args.batch_sizes[0]} (sequential) vs {args.batch_sizes[-1]} (batched)",
        f"- llm_match_samples: {args.llm_match_samples}",
        f"- llm profile: {args.llm_profile or '(saved current)'}",
        "",
        "## Metric definitions",
        "",
        "Rows from the two runs are joined by (paper_id, figure_id, panel_id).",
        "",
        "- panels -- rows present in both runs under the join key.",
        "- label_agreement -- share of joined rows whose label (label_text,",
        "  falling back to panel_id) is identical in both runs.",
        "- species_agreement -- share of joined rows whose species is identical",
        "  in both runs (None == None counts as agreement; a species vs None",
        "  counts as a disagreement).",
        "- species_delta -- species_agreement - label_agreement.",
        "",
        f"Acceptance: species_agreement >= {ACCEPT_SPECIES_AGREEMENT} and ",
        f"species_delta >= {ACCEPT_SPECIES_DELTA}.",
        "",
        "## Results",
        "",
        "| paper | panels | label_agreement | species_agreement | species_delta | verdict |",
        "|-------|--------|-----------------|-------------------|---------------|---------|",
    ]
    for item in results:
        m = item["metrics"]
        lines.append(
            f"| {item['paper']} | {m['panels']} | {m['label_agreement']:.2f} | "
            f"{m['species_agreement']:.2f} | {m['species_delta']:+.2f} | "
            f"{'PASS' if item['ok'] else 'FAIL'} |"
        )
    overall = all(item["ok"] for item in results)
    lines += [
        "",
        f"**Overall verdict: {'PASS' if overall else 'FAIL'}**",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--papers", nargs="+", default=["beccaro2006"])
    parser.add_argument("--pdf-dir", type=Path, default=REPO / "data" / "pdfs")
    parser.add_argument("--work-root", type=Path, default=None)
    parser.add_argument("--batch-sizes", nargs="+", type=int, default=[1, 4])
    parser.add_argument("--mode", choices=["real", "mock", "stage4"], default="real")
    parser.add_argument("--llm-profile", default=None)
    parser.add_argument("--llm-match-samples", type=int, default=1)
    parser.add_argument("--panel-cap", type=int, default=0)
    parser.add_argument("--reference-work-dir", type=Path, default=None)
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--report", type=Path, default=None)
    args = parser.parse_args(argv)

    work_root = args.work_root or Path(tempfile.mkdtemp(prefix="rlpe-batch-accuracy-"))
    work_root.mkdir(parents=True, exist_ok=True)

    seq_size = min(args.batch_sizes)
    batch_size = max(args.batch_sizes)
    results: list[dict[str, Any]] = []
    for paper in args.papers:
        paper_dir = work_root / paper
        paper_pdf_dir = paper_dir / "pdfs"
        paper_pdf_dir.mkdir(parents=True, exist_ok=True)
        src_pdf = args.pdf_dir / f"{paper}.pdf"
        if not src_pdf.is_file():
            print(f"ERROR: missing PDF for paper {paper!r}: {src_pdf}", file=sys.stderr)
            return 2
        # Copy the single PDF so the pipeline sees exactly one paper.
        shutil.copy2(src_pdf, paper_pdf_dir / src_pdf.name)

        runs: dict[int, list[dict[str, Any]]] = {}
        for size in args.batch_sizes:
            run_dir = paper_dir / f"batch{size}"
            if args.mode == "real":
                runs[size] = run_real(
                    paper,
                    paper_pdf_dir,
                    run_dir,
                    size,
                    args.python,
                    args.llm_profile,
                    args.llm_match_samples,
                )
            elif args.mode == "stage4":
                reference = args.reference_work_dir or (paper_dir / f"batch{size}")
                runs[size] = run_stage4(reference, size, args.llm_profile)
            else:
                runs[size] = run_mock(paper, size, args.panel_cap)

        metrics = score(runs.get(seq_size, []), runs.get(batch_size, []))
        ok = verdict(metrics)
        results.append({"paper": paper, "metrics": metrics, "ok": ok})
        print(
            f"[{paper}] {format_line(metrics)}  "
            f"unmatched(seq={metrics['unmatched_seq']},batch={metrics['unmatched_batch']})  "
            f"verdict={'PASS' if ok else 'FAIL'}"
        )

    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(render_report(results, args), encoding="utf-8")
        print(f"report written: {args.report}")

    overall = all(item["ok"] for item in results)
    print(
        f"ACCEPTANCE: {'PASS' if overall else 'FAIL'} "
        f"(species_agreement >= {ACCEPT_SPECIES_AGREEMENT}, "
        f"species_delta >= {ACCEPT_SPECIES_DELTA})"
    )
    return 0 if overall else 1


if __name__ == "__main__":
    raise SystemExit(main())
