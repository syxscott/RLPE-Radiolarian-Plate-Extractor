"""Live-test fix Task 11: per-figure checkpoint for crash retries.

A retried paper (same work_dir, no .done marker yet) replays figures
whose rows were already checkpointed instead of re-running their LLM
chains. The .done marker path invalidates a stale checkpoint on a
deliberate re-run.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def _write_img(path: Path) -> str:
    import cv2

    img = np.full((64, 64, 3), 240, dtype=np.uint8)
    assert cv2.imwrite(str(path), img)
    return str(path)


@pytest.fixture
def pipe(tmp_path):
    from rlpe.config import PipelineConfig
    from rlpe.pipeline import RadiolarianPipeline

    with (
        patch("rlpe.pipeline.GrobidClient"),
        patch("rlpe.pipeline.OCRBackend"),
        patch("rlpe.pipeline.TaxonRecognizer"),
        patch("rlpe.pipeline.PanelSegmenter"),
    ):
        cfg = PipelineConfig(pdf_dir=tmp_path, work_dir=tmp_path / "w")
        cfg.extra["disable_grobid"] = True
        cfg.extra["verify_panel_readback"] = False
        cfg.extra["use_caption_unit_geology"] = False
        cfg.extra["use_paper_geology_anchor"] = False
        cfg.extra["cross_figure_linker_enabled"] = False
        p = RadiolarianPipeline(cfg)
        p._od_extractor = MagicMock()
        yield p


def _od_result(figures):
    from rlpe.opendataloader_extractor import OpenDataLoaderResult

    return OpenDataLoaderResult(
        paper_id="p1",
        json_data={"kids": [{"type": "image"}]},
        output_dir=Path("od"),
        figures=figures,
        fulltext_sections=[],
        success=True,
    )


def _two_figures(tmp_path):
    from rlpe.opendataloader_extractor import FigureCaptionPair

    img1 = _write_img(tmp_path / "fig1.png")
    img2 = _write_img(tmp_path / "fig2.png")
    f1 = FigureCaptionPair(
        figure_id="figA",
        page_number=1,
        image_paths=[img1],
        caption_text="Plate 1. Late Triassic radiolarians.",
        merged_bbox=None,
    )
    f2 = FigureCaptionPair(
        figure_id="figB",
        page_number=2,
        image_paths=[img2],
        caption_text="Plate 2. Early Jurassic radiolarians.",
        merged_bbox=None,
    )
    return [f1, f2]


def _row(fid: str, sentinel: str) -> dict:
    return {
        "paper_id": "p1",
        "figure_id": fid,
        "panel_id": "1",
        "species": "Genus species",
        "panel_path": None,
        "bbox": [1, 2, 3, 4],
        "confidence": 0.8,
        "label_text": "1",
        "caption_snippet": "Plate. Genus species",
        "ocr_text": None,
        "paper_metadata": None,
        "metadata": {"sentinel": sentinel},
    }


def test_checkpoint_roundtrip_skips_corrupt_line_and_last_wins(tmp_path):
    from rlpe.pipeline import (
        _append_figure_checkpoint,
        _figure_checkpoint_path,
        _load_figure_checkpoint,
    )

    path = _figure_checkpoint_path(tmp_path, "paper1")
    _append_figure_checkpoint(path, "figA", [_row("figA", "v1")])
    assert path.name == "paper1.figures.jsonl"
    # simulate a torn write + a newer completed record for the same figure
    with path.open("a", encoding="utf-8") as fh:
        fh.write('{"figure_id": "figB", "rows": [')
        fh.write("\n")
    _append_figure_checkpoint(path, "figA", [_row("figA", "v2")])
    cached = _load_figure_checkpoint(path)
    assert set(cached) == {"figA"}
    assert cached["figA"][0]["metadata"]["sentinel"] == "v2"


def test_retry_replays_first_figure_and_only_processes_the_second(pipe, tmp_path):
    from rlpe.pipeline import _figure_checkpoint_path, _load_figure_checkpoint

    figures = _two_figures(tmp_path)
    pipe.od_extractor.extract.return_value = _od_result(figures)
    calls: list[str] = []
    state = {"run": 1}

    def fake_process_region(**kw):
        fid = kw["figure_id"]
        calls.append(fid)
        if state["run"] == 1 and fid == "figB":
            raise RuntimeError("simulated mid-paper crash")
        return [_row(fid, f"run{state['run']}-{fid}")]

    pipe._process_region = fake_process_region
    pdf = tmp_path / "paper.pdf"

    # --- run 1: figA completes and is checkpointed, figB crashes ---
    pipe._process_one_pdf_od_inner("p1", pdf)
    assert sorted(calls) == ["figA", "figB"]
    ckpt_path = _figure_checkpoint_path(pipe.config.work_dir, "p1")
    assert ckpt_path.exists()
    cached = _load_figure_checkpoint(ckpt_path)
    assert set(cached) == {"figA"}
    assert cached["figA"][0]["metadata"]["sentinel"] == "run1-figA"

    # --- run 2 (retry): figA replays from checkpoint, only figB runs ---
    calls.clear()
    state["run"] = 2
    rows = pipe._process_one_pdf_od_inner("p1", pdf)
    assert calls == ["figB"], f"expected figA to be replayed, got calls={calls}"
    sentinels = {
        r["figure_id"]: (r.get("metadata") or {}).get("sentinel") for r in rows
    }
    assert sentinels.get("figA") == "run1-figA"
    assert sentinels.get("figB") == "run2-figB"
    cached2 = _load_figure_checkpoint(ckpt_path)
    assert set(cached2) == {"figA", "figB"}


def test_done_marker_invalidates_stale_checkpoint_for_fresh_rerun(pipe, tmp_path):
    from rlpe.pipeline import _append_figure_checkpoint, _figure_checkpoint_path

    figures = _two_figures(tmp_path)
    pipe.od_extractor.extract.return_value = _od_result(figures)
    work_dir = pipe.config.work_dir
    ckpt_path = _figure_checkpoint_path(work_dir, "p1")
    _append_figure_checkpoint(ckpt_path, "figA", [_row("figA", "stale")])
    done = work_dir / "_checkpoints" / "p1.done"
    done.parent.mkdir(parents=True, exist_ok=True)
    done.write_text("completed_at=0\nn_rows=1\n", encoding="utf-8")

    calls: list[str] = []

    def fake_process_region(**kw):
        calls.append(kw["figure_id"])
        return [_row(kw["figure_id"], "fresh")]

    pipe._process_region = fake_process_region
    pipe._process_one_pdf_od_inner("p1", tmp_path / "paper.pdf")
    assert sorted(calls) == ["figA", "figB"], "stale checkpoint must not be replayed after .done"


def test_done_marker_write_removes_figure_checkpoint(tmp_path):
    """Writing the paper .done marker drops the now-obsolete figures file."""
    from rlpe.config import PipelineConfig
    from rlpe.pipeline import (
        RadiolarianPipeline,
        _append_figure_checkpoint,
        _figure_checkpoint_path,
    )
    from rlpe.utils import stable_id

    pdf = tmp_path / "paper.pdf"
    pdf.write_bytes(b"%PDF-1.4 dummy")
    pid = stable_id(pdf)
    with (
        patch("rlpe.pipeline.GrobidClient"),
        patch("rlpe.pipeline.OCRBackend"),
        patch("rlpe.pipeline.TaxonRecognizer"),
        patch("rlpe.pipeline.PanelSegmenter"),
    ):
        cfg = PipelineConfig(pdf_dir=tmp_path, work_dir=tmp_path / "w")
        cfg.extra["use_opendataloader"] = True
        p = RadiolarianPipeline(cfg)
    ckpt_path = _figure_checkpoint_path(cfg.work_dir, pid)
    _append_figure_checkpoint(ckpt_path, "figA", [_row("figA", "x")])
    assert ckpt_path.exists()
    p._process_one_pdf_od = lambda paper_id, pdf_path: [_row("figA", "x")]
    rows = p._process_one_pdf(pdf)
    assert rows
    assert (cfg.work_dir / "_checkpoints" / f"{pid}.done").exists()
    assert not ckpt_path.exists()
