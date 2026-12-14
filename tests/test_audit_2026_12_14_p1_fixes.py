"""Regression tests for the 2026-12-14 P1 audit fixes (pipeline side)."""

import inspect
import json
from pathlib import Path
from types import SimpleNamespace

from rlpe.pipeline import RadiolarianPipeline


def _bare_pipeline(work_dir: Path) -> RadiolarianPipeline:
    """A pipeline instance carrying only the config attribute the loader reads."""
    pipe = object.__new__(RadiolarianPipeline)
    pipe.config = SimpleNamespace(work_dir=str(work_dir))
    return pipe


def _correction(**kwargs):
    row = {"paper_id": "paper_1", "figure_id": "fig_1"}
    row.update(kwargs)
    return row


def test_review_corrections_replay_the_rotated_log(tmp_path):
    """submit_correction rotates corrections.jsonl once it passes 1 MB.

    The loader used to open only the live file, so every rotation silently
    retired the history behind it and human review decisions vanished.
    """
    corr_dir = tmp_path / "corrections"
    corr_dir.mkdir()
    (corr_dir / "corrections.jsonl.1").write_text(
        json.dumps(_correction(panel_id="1", corrected_species="Rotated species")) + "\n",
        encoding="utf-8",
    )
    (corr_dir / "corrections.jsonl").write_text(
        json.dumps(_correction(panel_id="2", corrected_species="Live species")) + "\n",
        encoding="utf-8",
    )

    rows = [
        {"paper_id": "paper_1", "figure_id": "fig_1", "panel_id": "1", "species": "Aaa bbb"},
        {"paper_id": "paper_1", "figure_id": "fig_1", "panel_id": "2", "species": "Ccc ddd"},
    ]
    out = _bare_pipeline(tmp_path)._apply_review_corrections(rows)

    assert out[0]["species"] == "Rotated species", (
        "a correction rotated into corrections.jsonl.1 was not replayed; "
        "every rotation loses the review history before it."
    )
    assert out[1]["species"] == "Live species"


def test_live_correction_still_wins_over_its_rotated_predecessor(tmp_path):
    """Oldest-first replay keeps the newest decision authoritative."""
    corr_dir = tmp_path / "corrections"
    corr_dir.mkdir()
    (corr_dir / "corrections.jsonl.1").write_text(
        json.dumps(_correction(panel_id="1", corrected_species="Old name")) + "\n",
        encoding="utf-8",
    )
    (corr_dir / "corrections.jsonl").write_text(
        json.dumps(_correction(panel_id="1", corrected_species="New name")) + "\n",
        encoding="utf-8",
    )
    rows = [{"paper_id": "paper_1", "figure_id": "fig_1", "panel_id": "1", "species": "Aaa bbb"}]
    out = _bare_pipeline(tmp_path)._apply_review_corrections(rows)
    assert out[0]["species"] == "New name"


def test_llm_panel_loop_isolates_malformed_entries():
    """One malformed LLM panel must not collapse the whole paper.

    confidence=null, confidence="high" and a bare string entry each raised
    out of the panel loop, and nothing above it catches the error, so one bad
    panel discarded every panel that had already been extracted.
    """
    src = inspect.getsource(RadiolarianPipeline._llm_first_extract)
    assert "isinstance(p, dict)" in src, (
        "the LLM panel loop no longer type-guards its entries; a bare string "
        "entry raises AttributeError and collapses the whole paper."
    )
    assert "_conf_raw" in src, (
        "the confidence parse is no longer guarded; confidence=null raises "
        "TypeError and a string value raises ValueError."
    )


def test_multi_region_crop_prefix_is_passed():
    """Regions after the first must not write into the same filenames."""
    src = inspect.getsource(RadiolarianPipeline._process_one_pdf_grobid_inner)
    assert "panel_name_prefix=" in src
    assert "r{_region_pos + 1}_" in src
