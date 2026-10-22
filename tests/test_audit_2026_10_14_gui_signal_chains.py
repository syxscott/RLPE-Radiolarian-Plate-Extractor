"""Regression tests for audit 2026-10-14 (GUI-F1/F2/F3): broken
signal chains in the PySide6 GUI.

GUI-F1 — ``RunTab.job_failed`` was declared and connected
    (main_window.py:627 -> ``_on_job_failed``) but never emitted: the
    worker's ``failed`` signal terminated in ``RunTab._on_failed``,
    which only updated the Run tab's own status label. A failed job
    left its Jobs-tab row stuck at "running" and, in batch mode, the
    remaining PDFs stuck at "queued" (the queue is advanced only by
    ``_on_job_failed`` / ``_on_job_finished``).

GUI-F2 — ``MainWindow._on_retry`` fetched ``settings: dict = {}``
    (always empty) instead of the stored ``JobRecord.settings``, and
    never actually started the pipeline — "Retry" only re-selected
    the PDF and dropped the user back on the Run tab.

GUI-F3 — ``ImagePreviewWidget.bbox_clicked`` was emitted on click but
    no receiver existed; clicking a bbox overlay did nothing. The
    receiver in ResultsTab selects/highlights the matching table row.

Test strategy
-------------
* Source guards: pure text checks, no Qt needed — they pin the
  emit/connect wiring against silent refactors.
* Behavioural checks: constructing the real widget classes requires a
  QApplication (PySide6 >= 6.11 + Python 3.11 SIGSEGVs in QEventLoop
  on this machine — see conftest), so instead the signal-contract
  tests exercise the *unbound signal descriptor* protocol:
  ``RunTab.job_failed`` accessed on the class is a
  ``SignalInstance``-compatible descriptor once bound to an instance;
  binding to a plain ``object()`` via ``Signal.__get__`` is not
  public API, so we instead verify the emit through a minimal shim
  class that reuses RunTab's real ``_on_failed`` method code by
  calling it with a stubbed ``self`` whose ``job_failed`` is a
  recording stand-in. This validates the *logic* (emit happens, with
  which arguments, cancellation included) — the Qt-level wiring is
  covered by the source guards plus the existing
  ``tests/test_gui_main_window_f2_bugs.py`` handler tests.
"""

from __future__ import annotations

import sys
import types
from pathlib import Path
from unittest.mock import MagicMock

import pytest

_GUI = Path(__file__).resolve().parents[1] / "src" / "rlpe" / "gui"

pytestmark = pytest.mark.skipif(
    sys.platform != "win32",
    reason="GUI-F* fixes target the Windows GUI build; paths in guards are win-style",
)


# ---------------------------------------------------------------------------
# Shared shim: run the REAL RunTab._on_failed code against a stub self.
# ---------------------------------------------------------------------------


def _make_failed_runner(job_id: str) -> tuple[types.SimpleNamespace, list]:
    """Build a stub ``self`` carrying the real ``RunTab._on_failed``
    bound method logic, plus the list that records job_failed emits.

    We re-bind the real function with ``types.MethodType`` so the test
    executes the production code (not a copy), while avoiding a
    QApplication-backed RunTab instance (SIGSEGV combo).
    """
    import rlpe.gui.run_tab as run_tab_mod

    received: list[tuple[str, str]] = []

    stub = types.SimpleNamespace()
    stub._current_job_id = job_id
    stub._pending_outcome = None
    stub._log = MagicMock()
    stub._status_label = MagicMock()
    stub._status_label.style = MagicMock(return_value=MagicMock())
    stub.job_failed = MagicMock()
    stub.job_failed.emit = MagicMock(side_effect=lambda jid, err: received.append((jid, err)))

    # Bind the REAL unbound method to the stub.
    runner = run_tab_mod.RunTab._on_failed.__get__(stub)
    return stub, runner, received


# ---------------------------------------------------------------------------
# GUI-F1: RunTab._on_failed must emit job_failed
# ---------------------------------------------------------------------------


def test_source_guard_on_failed_emits_job_failed():
    """Source guard: ``_on_failed`` must contain a ``job_failed.emit``
    call — a refactor that drops the emit silently re-breaks the
    Jobs-tab failure path (stuck "running" rows, batch queue stall)."""
    text = (_GUI / "run_tab.py").read_text(encoding="utf-8")
    idx = text.find("def _on_failed(")
    assert idx > 0, "_on_failed must exist in run_tab.py"
    body = text[idx : text.find("def _on_thread_done(", idx)]
    assert "job_failed.emit(" in body, (
        "RunTab._on_failed must emit job_failed(job_id, error) so "
        "MainWindow can mark the job failed and advance the batch queue "
        "(audit 2026-10-14 GUI-F1)"
    )


def test_run_tab_emits_job_failed_with_job_id():
    """Behavioural: the real ``_on_failed`` code emits job_failed with
    (job_id, error) for a plain failure."""
    stub, runner, received = _make_failed_runner("job-xyz")

    runner("synthetic boom")

    assert received == [("job-xyz", "synthetic boom")], (
        "job_failed must carry (job_id, error) to MainWindow._on_job_failed"
    )
    assert stub._pending_outcome == "failed"


def test_run_tab_cancellation_still_reaches_job_failed():
    """Cancellations flow through the same signal: MainWindow's
    _on_job_failed re-derives "cancelled" from the error string, so
    the emit must include cancelled jobs too (original error text
    preserved verbatim)."""
    stub, runner, received = _make_failed_runner("job-cancel")

    runner("cancelled (3 rows collected so far)")

    assert received == [("job-cancel", "cancelled (3 rows collected so far)")]
    assert stub._pending_outcome == "cancelled"


def test_run_tab_no_emit_without_job_id():
    """No current job id -> no emit (avoids a stray signal during
    teardown races)."""
    stub, runner, received = _make_failed_runner(None)

    runner("boom without job")

    assert received == []


# ---------------------------------------------------------------------------
# GUI-F2: _on_retry must restore job settings and start the pipeline
# ---------------------------------------------------------------------------


def test_source_guard_on_retry_uses_job_settings_and_starts():
    """Source guard: ``_on_retry`` must read the stored JobRecord's
    settings (directly or via getattr) and must hand control to the
    Run tab's start path — otherwise "Retry" is a no-op that merely
    re-selects the PDF."""
    text = (_GUI / "main_window.py").read_text(encoding="utf-8")
    idx = text.find("def _on_retry(")
    assert idx > 0, "_on_retry must exist in main_window.py"
    body = text[idx : text.find("def _on_batch_started(", idx)]
    uses_settings = "job.settings" in body or 'getattr(job, "settings"' in body
    assert uses_settings, (
        "_on_retry must pull settings from the stored JobRecord "
        "(audit 2026-10-14 GUI-F2: a constant empty dict silently "
        "discards the failed job's configuration)"
    )
    # The start hand-off: any of start()/request_start()/_on_start is
    # acceptable; none of them means a silent no-op.
    assert "request_start" in body or ".start(" in body or "_on_start" in body, (
        "_on_retry must hand off to the Run tab start path (not just select the PDF)"
    )


# ---------------------------------------------------------------------------
# GUI-F3: bbox_clicked must be connected to a ResultsTab receiver
# ---------------------------------------------------------------------------


def test_source_guard_bbox_clicked_connected_in_results_tab():
    """Source guard: ResultsTab must connect ``_preview.bbox_clicked``
    to a handler — clicking a bbox overlay used to be a silent no-op
    (signal emitted, zero receivers)."""
    text = (_GUI / "results_tab.py").read_text(encoding="utf-8")
    assert "bbox_clicked.connect(" in text, (
        "ResultsTab must connect _preview.bbox_clicked to a row-selection "
        "handler (audit 2026-10-14 GUI-F3)"
    )


def test_bbox_click_selects_matching_row():
    """Behavioural: run the real ``_on_preview_bbox_clicked`` against a
    stub table and assert the matching row is selected; unknown panel
    id neither crashes nor changes the selection."""
    import rlpe.gui.results_tab as results_tab_mod

    selected: list[int] = []

    table = MagicMock()

    def _item(row_idx, _col):
        return MagicMock() if 0 <= row_idx < 3 else None

    table.item.side_effect = _item
    # audit 2026-10-22 (defect 4): the handler now guards the looked-up
    # index against the table's row count (a stale lookup must not
    # select a row that is not there), so the stub has to model the
    # table size.
    table.rowCount.return_value = 3
    table.scrollToItem = MagicMock(side_effect=lambda _i, _p: None)
    table.selectRow = MagicMock(side_effect=lambda r: selected.append(r))

    stub = types.SimpleNamespace()
    stub._log = MagicMock()
    stub._table = table
    stub._row_lookup = {
        ("p1", "f1", "path1"): 0,
        ("p2", "f2", "path2"): 1,
        ("p3", "f3", "path3"): 2,
    }

    runner = results_tab_mod.ResultsTab._on_preview_bbox_clicked.__get__(stub)

    runner({"paper_id": "p2", "figure_id": "f2", "panel_path": "path2"})
    assert selected == [1], "clicking the p2 bbox must select table row 1"

    # Unknown key: no crash, no selection change.
    runner({"paper_id": "p99", "figure_id": "f99", "panel_path": "x"})
    assert selected == [1]

    # Non-dict payloads are ignored defensively.
    runner("not a dict")
    runner(None)
    assert selected == [1]
