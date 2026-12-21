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


# ---------------------------------------------------------------------------
# api P1-3: the image_verified flip + matches.jsonl rewrite is one critical
# section, so an interleaved delete cannot resurrect rows from a stale
# snapshot (and the opposite order cannot drop the human bit).
# ---------------------------------------------------------------------------


def test_correction_flip_persists_inside_the_result_lock(monkeypatch):
    from rlpe.api import app as api_app

    rows = [{"paper_id": "p1", "figure_id": "f1", "panel_id": "1", "metadata": {}}]
    monkeypatch.setattr(api_app, "RESULT_CACHE", {"jobA": {"_root": "r", "result": rows}})
    held: list[bool] = []

    def _fake_persist(job_id, root, snapshot):
        held.append(api_app.RESULT_LOCK.locked())
        return True

    monkeypatch.setattr(api_app, "_persist_results_to_disk", _fake_persist)
    payload = api_app.ReviewCorrection(
        paper_id="p1", figure_id="f1", panel_id="1", job_id="jobA", image_verified=True
    )

    assert api_app._flip_image_verified_in_cache(payload) == 1
    assert held == [True], (
        "matches.jsonl is rewritten from the in-memory snapshot; outside "
        "RESULT_LOCK a concurrent DELETE /results/batch rewrites the file "
        "first and our stale snapshot resurrects the deleted rows"
    )


# ---------------------------------------------------------------------------
# api P1-2: queued_timeout is a terminal "never started" state. The upload
# response cannot carry a 503 (Starlette runs background tasks after it is
# sent), so the state has to be machine-readable on the polling endpoints.
# ---------------------------------------------------------------------------


def test_queued_timeout_is_reported_as_retryable(monkeypatch):
    from rlpe.api import app as api_app

    monkeypatch.setattr(
        api_app,
        "RESULT_CACHE",
        {"j1": {"status": "queued_timeout", "detail": "no slot", "progress": 0}},
    )
    payload = api_app._job_status_payload("j1")
    assert payload is not None
    assert payload["retryable"] is True, (
        "queued_timeout means the job never started; a client must be able to "
        "tell that apart from a real failure without parsing detail"
    )
    assert api_app.JobStatus(job_id="j1", status="done").retryable is False


# ---------------------------------------------------------------------------
# pipeline_a P1-4: the caption head check must accept the "Pl. N"
# abbreviation it documents, and count what it rejects.
# ---------------------------------------------------------------------------


def test_plate_head_accepts_the_pl_abbreviation():
    from rlpe.pipeline import _PLATE_HEAD_RE

    accepted = [
        "Plate 4. Radiolarians from the X section",
        "Pl. 4. Radiolarians from the X section",
        "PL. 12. Radiolaria",
        "Plates 2-3. Explanation",
        "Fig. 3. Fossil radiolarians from Sample 7",
        "Figure 4. Scanning electron micrographs",
        "Explanation of Plates 9. All figures x200",
    ]
    for cap in accepted:
        assert _PLATE_HEAD_RE.match(cap), "caption head rejected: " + cap

    rejected = [
        "Horizontally lined",
        "(Plate 4) Radiolarians discussed in the text",
        "Scanning electron micrograph",
    ]
    for cap in rejected:
        assert not _PLATE_HEAD_RE.match(cap), "caption head wrongly accepted: " + cap


def test_dedup_plate_figures_counts_its_drops():
    from rlpe.pipeline import _dedup_plate_figures

    src = inspect.getsource(_dedup_plate_figures)
    assert "dropped_no_head" in src, (
        "the head check dropped plate captures silently at info level; "
        "an operator could not tell a real plate from a rejected one"
    )


# ---------------------------------------------------------------------------
# pipeline_a P1-3: range-chart dedup is per paper, not per run.
# ---------------------------------------------------------------------------


def test_range_chart_dedup_is_scoped_per_paper():
    src = inspect.getsource(RadiolarianPipeline._process_one_pdf_in_context)
    assert "_seen_range_chart_captions.pop(paper_id" in src
    assert "_seen_range_chart_captions.clear()" not in src, (
        "clearing the whole mapping wipes a sibling worker thread's dedup "
        "state mid-paper (inprocess isolation shares one pipeline instance)"
    )
    inner = inspect.getsource(RadiolarianPipeline._od_collect_figure_work)
    assert "setdefault(paper_id, set())" in inner


# ---------------------------------------------------------------------------
# pipeline_a P1-2: an aborted paper must not earn a .done marker.
# ---------------------------------------------------------------------------


def test_od_guard_abandonment_is_recorded(tmp_path):
    pipe = _bare_pipeline(tmp_path)
    pipe._od_abandoned_papers = set()
    pipe._enter_od_grobid_guard = lambda paper_id, kind: False

    assert pipe._process_one_pdf_od("p_abandoned", tmp_path / "x.pdf") == []
    assert "p_abandoned" in pipe._od_abandoned_papers, (
        "the depth guard's empty return becomes an _ingestion_zero_rows stub "
        "upstream, and that id IS allowed to write .done, so the abandonment "
        "has to be recorded somewhere the marker check can see it"
    )


def test_completion_marker_checks_aborts():
    src = inspect.getsource(RadiolarianPipeline._process_one_pdf_in_context)
    assert "_od_abandoned = paper_id in self._od_abandoned_papers" in src
    assert "_aborted_now" in src, (
        "a mid-paper Cancel leaves a partial figure set (non-empty rows, no "
        "stub), so the stub-id list alone still writes a .done marker"
    )


# ---------------------------------------------------------------------------
# pipeline_a P1-1: the cancel path persists what it returns.
# ---------------------------------------------------------------------------


def test_cancel_path_drains_writers_before_persisting():
    # The pool path lives in run_streaming(); run() delegates to it.
    src = inspect.getsource(RadiolarianPipeline.run_streaming)
    assert "_compat._drain_pool_writers(futures, _compat._CANCEL_DRAIN_TIMEOUT)" in src, (
        "returning straight from the cancel branch skips the merge/stamp/"
        "write tail, so the returned rows are not the rows on disk"
    )


def test_drain_pool_writers_tracks_submitted_papers():
    import threading
    import time
    from concurrent.futures import ThreadPoolExecutor

    from rlpe.pipeline import _drain_pool_writers, _pending_futures

    pool = ThreadPoolExecutor(max_workers=1)
    ev = threading.Event()
    try:
        fut = pool.submit(lambda: ev.wait(5))
        time.sleep(0.05)
        assert _pending_futures([fut]) == 1
        assert _drain_pool_writers([fut], 0.05) is False, (
            "a paper that is still running can still append to "
            "matches.jsonl, so replacing the file must not be reported safe"
        )
        ev.set()
        assert _drain_pool_writers([fut], 5.0) is True, (
            "pool THREADS stay alive after their task returns, so liveness "
            "of the pool is not a usable signal - the futures are"
        )
        assert _pending_futures([fut]) == 0
    finally:
        ev.set()
        pool.shutdown(wait=True)
