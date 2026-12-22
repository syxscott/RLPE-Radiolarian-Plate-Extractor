"""Runtime behavior for RunTab."""

from __future__ import annotations

import datetime as _dt
import functools
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any

from PySide6.QtWidgets import (
    QMessageBox,
)

from .. import i18n
from ..thread_lifecycle import detach_thread, wait_for_thread
from . import _compat
from .helpers import _STATUS_LABEL_MAX_LEN


class _RunRuntimeMixin:
    if TYPE_CHECKING:
        _cancel_btn: Any
        _grobid_edit: Any
        _hint_label: Any
        _log: Any
        _out_edit: Any
        _path_edit: Any
        _progress: Any
        _progress_msg: Any
        _set_inputs_locked: Any
        _settings: Any
        _start_btn: Any
        _status_label: Any
        _validate_pdf_path: Any
        collect_settings: Any
        job_cancelled: Any
        job_failed: Any
        job_finished: Any
        job_progress: Any
        job_started: Any
        _worker: Any
        _current_job_id: str | None

    def _on_start(self) -> bool:
        # Start. Without this guard, two _compat.PipelineWorker threads could
        # be created, the second overwriting self._worker and leaking
        # the first. QThread can only be started() once; re-starting
        # raises RuntimeError which we surface to the user.
        if self._worker is not None and self._worker.isRunning():
            self._log.warning("Start clicked while another job is running; ignored.")
            return False
        pdf = self._path_edit.text().strip()
        out_dir = self._out_edit.text().strip()
        # M-19: validate PDF path (must be a real .pdf file)
        pdf_error = self._validate_pdf_path(pdf)
        if pdf_error:
            QMessageBox.critical(self, i18n._tr("runtab.prompt.no_pdf.title"), pdf_error)
            self._log.warning("Invalid PDF path: %s", pdf)
            return False
        if not out_dir:
            QMessageBox.warning(
                self,
                i18n._tr("runtab.prompt.no_outdir.title"),
                i18n._tr("runtab.prompt.no_outdir.body"),
            )
            return False
        # M-19: validate GROBID URL format
        if not self._grobid_edit.hasAcceptableInput():
            QMessageBox.critical(
                self,
                i18n._tr("runtab.prompt.no_pdf.title"),
                i18n._tr("runtab.error.invalid_grobid_url"),
            )
            self._log.warning("Invalid GROBID URL: %s", self._grobid_edit.text())
            return False
        out_path = Path(out_dir)
        work_dir = out_path / "work"
        # M-17: both mkdir calls in the same try/except so OSError from
        # either the output dir or the work sub-dir is caught uniformly.
        try:
            out_path.mkdir(parents=True, exist_ok=True)
            work_dir.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            self._log.error("Cannot create output dir %s: %s", work_dir, exc, exc_info=True)
            QMessageBox.critical(
                self,
                i18n._tr("runtab.prompt.no_pdf.title"),
                f"{type(exc).__name__}: {exc}",
            )
            self._start_btn.setEnabled(bool(self._path_edit.text().strip()))
            self._status_label.setText(i18n._tr("runtab.status.idle"))
            return False
        self._settings["last_export_dir"] = str(out_path)
        self._settings["last_pdf_dir"] = str(Path(pdf).parent)
        # Audit 2026-09-03 (Agent B): persist the output dir so the
        # disk scan can pick up PySide6 output dirs after a restart.
        # Without this, the ``io/last_export_dir`` key is empty until
        # the user manually visits the Settings tab and clicks Save.
        from PySide6.QtCore import QSettings as _QS2

        from ..constants import APP_AUTHOR as _AA2
        from ..constants import APP_NAME as _AN2
        from ..constants import QS_KEY_LAST_EXPORT_DIR as _KE

        _qs2 = _QS2(_AA2, _AN2)
        _qs2.setValue(_KE, str(out_path))

        settings = self.collect_settings()
        # audit 2026-10-22 (defect 4): the job id must be known BEFORE
        # the worker is constructed — the worker carries it so the
        # ``cancelled_with_rows`` signal can attribute the partial rows
        # to the right job.
        current_job_id = self._make_job_id(pdf)
        self._current_job_id = current_job_id
        self._worker = _compat.PipelineWorker(
            settings,
            Path(pdf),
            work_dir,
            parent=self,
            job_id=current_job_id,
        )
        # Wire signals
        self._worker.progress.connect(self._on_progress)
        self._worker.log_line.connect(self._log_to_statusbar)
        self._worker.status_changed.connect(self._on_status)
        self._worker.finished_ok.connect(self._on_finished)
        self._worker.failed.connect(self._on_failed)
        # audit 2026-10-22 (defect 4): carry the rows the pipeline had
        # already extracted when the user cancelled the job.
        self._worker.cancelled_with_rows.connect(self._on_worker_cancelled)
        # audit 2026-07-31: bind the worker instance into the slot.
        # The plain ``self._on_thread_done`` was connected WITHOUT the
        # worker reference; in batch mode MainWindow starts the next
        # worker synchronously from ``_on_job_finished``, so by the
        # time THIS worker's ``finished`` fires, ``self._worker``
        # already points at the next job — and the old handler
        # quit()+terminate()d the *new* worker (batch job 2 died
        # ~2s in). The partial carries the owning worker so the
        # handler can only ever touch its own thread.
        self._worker.finished.connect(functools.partial(self._on_thread_done, self._worker))
        # Toggle buttons + lock inputs
        self._start_btn.setEnabled(False)
        self._cancel_btn.setEnabled(True)
        self._set_inputs_locked(True)
        self._progress.setRange(0, 0)
        self._progress.setFormat(i18n._tr("runtab.progress.starting"))
        self._show_live_progress(i18n._tr("runtab.progress.init"))
        self._status_label.setText(i18n._tr("runtab.status.starting"))
        self._status_label.setProperty("status", "running")
        self._log.info("Starting job %s on %s", self._current_job_id, pdf)
        # Phase F-2 (M-10/M-16): emit the actual output_dir so MainWindow
        # can record it on JobRecord. output_dir = <out_path>/work;
        # _compat.PipelineWorker sets ``cfg.output_dir = self._work_dir`` (see
        # pipeline_worker.py:312-313) and ``resolved_output_dir()`` is what
        # every ``ensure_dir(...)`` and ``cv2.imwrite(...)`` actually
        # creates files under — so the JobRecord.output_dir MUST match
        # ``out_path / "work"``, NOT ``out_path / "output"``.
        #
        # Audit 2026-09-01 BL-5: the previous ``out_path / "output"`` was
        # the legacy (CLI / single-PDF) layout where the worker wrote
        # directly under ``<user_dir>/output``. The GUI worker code path
        # changed in Phase F-2 to nest under ``work/``, but RunTab kept
        # the old string → every GUI-launched job's "Open output
        # directory" button pointed at a non-existent path.
        output_dir = str(out_path / "work")
        self.job_started.emit(self._current_job_id, pdf, output_dir)
        self._worker.start()
        return True

    def _on_cancel(self) -> None:
        if self._worker is None:
            return
        self._log.info("Cancellation requested for %s", self._current_job_id)
        # cancel event AND calls requestInterruption. The pipeline
        # polls cancel_event between PDFs and short-circuits the
        # run; previously this only stopped progress forwarding.
        self._worker.request_cancel()
        self._cancel_btn.setEnabled(False)
        self._status_label.setText(i18n._tr("runtab.status.cancelling"))
        self._status_label.setProperty("status", "cancelling")
        self._status_label.style().unpolish(self._status_label)
        self._status_label.style().polish(self._status_label)

    def _wait_worker(self, worker: _compat.PipelineWorker, timeout_ms: int) -> bool:
        """Wait for ``worker`` to finish while keeping the GUI responsive.

        audit 2026-10-22 (defect 2): a blocking ``worker.wait(30000)``
        on the GUI thread froze the window.  The shared helper performs
        one bounded wait in a helper thread while this thread pumps the
        Qt event loop, so the status bar keeps painting without spinning.

        Returns True when the thread is no longer running.
        """
        return wait_for_thread(worker, timeout_ms, label="_compat.PipelineWorker")

    def shutdown(self) -> None:
        """M-27: Clean shutdown of the pipeline worker.

        Called from MainWindow.closeEvent. Requests worker interruption,
        waits up to 30s for it to exit, and clears state. Unlike the
        internal _on_thread_done path this does NOT restore buttons or
        unlock inputs — that is the caller's responsibility after this
        returns.

        audit 2026-10-22 (defect 2): the old code waited with a single
        blocking ``wait(30000)`` and then gave up, logging "process
        exit will reclaim it" — that comment was WRONG: the
        _compat.PipelineWorker is parented to this widget, so the QThread's C++
        destructor runs when the *widget tree* is destroyed, i.e. while
        the thread may still be alive → ``QThread: Destroyed while
        thread is still running`` → abort (0xC0000409 / exit code
        -1073740791). Two changes fix that:

          * ``requestInterruption()`` is now overridden by
            ``_compat.PipelineWorker`` to ALSO set the pipeline's cancel_event,
            so the cooperative stop actually works and the thread ends
            by itself;
          * a thread that STILL refuses to die after the grace period is
            **detached** from the widget tree (and drained at process
            exit) instead of being killed. Killing the thread would
            orphan the OpenDataLoader JVM and any in-flight LLM
            request — audit 2026-08-01 D20 forbids it. See
            :mod:`rlpe.gui.thread_lifecycle` for the measurements
            behind this.
        """
        worker = self._worker
        if worker is None:
            return
        try:
            if worker.isRunning():
                worker.requestInterruption()
                if not self._wait_worker(worker, 30000):
                    self._log.critical(
                        "_compat.PipelineWorker did not exit within 30s after "
                        "requestInterruption in shutdown(); detaching it so "
                        "the widget tree can be destroyed safely (a QThread "
                        "destroyed while running aborts the process with "
                        "0xC0000409). It keeps stopping cooperatively and is "
                        "drained at process exit."
                    )
                    detach_thread(worker, log=self._log, label="_compat.PipelineWorker")
        except Exception as exc:  # pragma: no cover — defensive
            self._log.warning("RunTab.shutdown failed: %s", exc)

    @staticmethod
    def _make_job_id(pdf_path: str | Path) -> str:
        stem = Path(pdf_path).stem
        safe = "".join(c if c.isalnum() or c in "-_." else "_" for c in stem)[:40]
        return f"{safe}-{_dt.datetime.now().strftime('%H%M%S')}"

    def _on_progress(self, current: int, total: int, message: str) -> None:
        if total > 0:
            if self._progress.maximum() != total:
                self._progress.setRange(0, total)
            self._progress.setValue(current)
            # a format specifier. Progress messages can contain '%'
            # (e.g. "matched 95% of panels") which would raise
            # ValueError from the underlying QString formatter. Escape
            # any literal '%' before passing the message in.
            # audit 2026-07-31: QProgressBar.setFormat does NOT
            # interpret % in the message text (only the %v/%m tokens);
            # escaping to %% made the user see "matched 95%% of
            # panels". Pass the message through unchanged.
            safe_message = message or ""
            self._progress.setFormat(
                "{value} / {maxValue}  ·  {message}".replace("{value}", "%v")
                .replace("{maxValue}", "%m")
                .replace("{message}", safe_message)
            )
        else:
            self._progress.setRange(0, 0)
        self._show_live_progress(message or i18n._tr("runtab.progress.working"))
        if self._current_job_id:
            self.job_progress.emit(self._current_job_id, current, total, message)

    def _log_to_statusbar(self, line: str) -> None:
        # Append to the status label (truncate to last _STATUS_LABEL_MAX_LEN chars)
        existing = self._status_label.text()
        new = (existing + "  »  " + line)[-_STATUS_LABEL_MAX_LEN:]
        self._status_label.setText(new)

    def _show_live_progress(self, message: str) -> None:
        """Write a live status message to the progress label.

        The static hint label is hidden while a job is running and
        re-shown by ``_reset_to_idle`` when the job completes.
        """
        self._hint_label.hide()
        self._progress_msg.setText(message or "")
        self._progress_msg.show()

    def _reset_to_idle(self) -> None:
        """Restore the empty-state hint and hide the live label.

        Called from ``_on_thread_done`` (the worker is gone) and
        from ``_clear_form`` (the user picked a new PDF).
        """
        self._progress_msg.clear()
        self._progress_msg.hide()
        self._hint_label.show()

    def _on_status(self, status: str) -> None:
        self._status_label.setText(status)

    def _on_finished(self, results: list) -> None:
        # M-22: mark terminal outcome so _on_thread_done knows this succeeded
        self._pending_outcome = "success"
        self._log.info("Job %s finished with %d rows", self._current_job_id, len(results))
        # Phase 56 audit: clear live progress message so it doesn't linger
        self._reset_to_idle()
        if self._current_job_id:
            self.job_finished.emit(self._current_job_id, results)

    def _on_worker_cancelled(self, job_id: str, rows: list) -> None:
        """audit 2026-10-22 (defect 4): forward the partial result of a
        cancelled job.

        The pipeline writes ``matches.jsonl`` *before* it returns on the
        cancel path, so the rows the job had already extracted are real
        data — dropping them (the old behaviour) showed the operator an
        empty Results table after cancelling a long run. The rows are
        handed to MainWindow, which loads them into the Results tab.
        """
        self._pending_outcome = "cancelled"
        jid = job_id or self._current_job_id
        if not jid:
            return
        payload = list(rows or [])
        self._log.info("Job %s cancelled with %d partial row(s)", jid, len(payload))
        self.job_cancelled.emit(jid, payload)

    def _on_failed(self, error: str) -> None:
        # M-22: mark terminal outcome so _on_thread_done knows this failed/cancelled.
        # The worker's explicit cancellation flag is authoritative.  Text is
        # only a legacy fallback when no worker is available; substring checks
        # misclassify real errors such as "无法取消" (cannot cancel).
        worker = getattr(self, "_worker", None)
        if worker is not None and hasattr(worker, "was_cancelled"):
            cancelled = bool(worker.was_cancelled())
        else:
            cancelled = bool(re.search(r"\bcancelled\b|\bcanceled\b", error or "", re.IGNORECASE))
        self._pending_outcome = "cancelled" if cancelled else "failed"
        self._log.error("Job %s failed: %s", self._current_job_id, error)
        # audit 2026-10-14 (GUI-F1): propagate the terminal outcome to
        # MainWindow. ``job_failed`` was declared (run_tab.py:92) and
        # connected (main_window.py:627 -> _on_job_failed, which marks
        # the Jobs-tab row, applies batch stop-on-error policy and
        # advances the batch queue) but NEVER emitted — a failed job
        # left its Jobs-tab row stuck at "running" and, in batch mode,
        # every remaining PDF stuck at "queued" (the queue is only
        # advanced by _on_job_failed / _on_job_finished). Cancellations
        # are deliberately NOT re-emitted: MainWindow's
        # ``_on_job_failed`` re-derives "cancelled" from the same error
        # string and calls mark_cancelled, so passing the error through
        # unchanged preserves the cancellation path end to end.
        if self._current_job_id:
            self.job_failed.emit(self._current_job_id, error or "")
        # audit 2026-07-31: a user cancellation is not a pipeline
        # failure — no red error dialog, status shows "cancelled".
        if cancelled:
            self._status_label.setProperty("status", "cancelled")
            self._status_label.style().unpolish(self._status_label)
            self._status_label.style().polish(self._status_label)
            self._status_label.setText(i18n._tr("runtab.status.cancelled"))
        else:
            # Phase 56 audit: set status QSS property to "failed" before
            # dialog so the label colour reflects the failed state.
            self._status_label.setProperty("status", "failed")
            self._status_label.style().unpolish(self._status_label)
            self._status_label.style().polish(self._status_label)

    def _on_thread_done(self, worker: _compat.PipelineWorker | None = None) -> None:
        # audit 2026-07-31: the handler now receives the worker that
        # actually finished (bound via functools.partial at connect
        # time). It must NEVER touch ``self._worker`` — in batch mode
        # MainWindow starts the next job synchronously from
        # ``_on_job_finished``, so by the time this slot runs
        # ``self._worker`` points at the NEXT job. Acting on
        # ``self._worker`` quit()+terminate()d the next job (batch
        # job 2 died ~2s in) and disconnected its signals.
        if worker is None:
            return
        # M-22: read the terminal outcome set by _on_finished / _on_failed.
        # If neither ran (shouldn't happen), treat as cancelled.
        outcome = getattr(self, "_pending_outcome", "cancelled")
        # Phase 56 audit: disconnect signals before cleanup so late
        # signals from a dying thread don't reach stale slots.
        try:
            worker.progress.disconnect(self._on_progress)
            worker.log_line.disconnect(self._log_to_statusbar)
            worker.status_changed.disconnect(self._on_status)
            worker.finished_ok.disconnect(self._on_finished)
            worker.failed.disconnect(self._on_failed)
            worker.finished.disconnect()
        except (TypeError, RuntimeError):
            pass  # already disconnected or worker partially deleted
        if worker.isRunning():
            # audit 2026-08-01 D20: never kill the QThread mid-Python
            # execution — that can orphan subprocesses (OpenDataLoader
            # JVM, in-flight LLM HTTP requests) and leave partial temp
            # dirs like ``od_output/<paper_id>/`` behind. Instead ask it
            # to stop and wait; the 30s wait gives it time to flush and
            # clean up. If it is still running after that, detach it
            # from the widget tree (audit 2026-10-22 defect 2) so its
            # QThread destructor cannot run on a live thread — the
            # widget teardown would abort the process with 0xC0000409.
            worker.requestInterruption()
            try:
                if not wait_for_thread(worker, 30000, label="_compat.PipelineWorker"):
                    self._log.warning(
                        "_compat.PipelineWorker did not exit within 30s after "
                        "requestInterruption; detaching it from the widget "
                        "tree so it cannot be destroyed while running. "
                        "OpenDataLoader JVM or LLM HTTP request may still be "
                        "in flight."
                    )
                    detach_thread(worker, log=self._log, label="_compat.PipelineWorker")
            except RuntimeError:
                # M-27: wait() raises RuntimeError if the thread has already
                # finished or is being finished by another means. Ignore it.
                pass
        # Only reset the shared state when this worker is still the
        # active one (single-job mode). In batch mode the next worker
        # is already running; clearing its bookkeeping would corrupt
        # the batch state machine.
        if self._worker is worker:
            self._worker = None
            self._current_job_id = None
            self._start_btn.setEnabled(bool(self._path_edit.text().strip()))
            self._cancel_btn.setEnabled(False)
            self._set_inputs_locked(False)
            # M-22: set UI state based on terminal outcome
            if outcome == "success":
                self._progress.setRange(0, 1)
                self._progress.setValue(1)
                self._status_label.setProperty("status", "idle")
                self._status_label.style().unpolish(self._status_label)
                self._status_label.style().polish(self._status_label)
                self._status_label.setText(i18n._tr("runtab.status.done"))
                # audit 2026-10-22 (defect 12): ``_on_finished`` calls
                # ``_reset_to_idle()`` FIRST, which hides the live
                # progress label — the "finished" message was written
                # to a hidden widget and never reached the user. Show
                # it again, and hide the "no PDF selected" hint, which
                # is no longer true.
                self._hint_label.hide()
                self._progress_msg.setText(i18n._tr("runtab.progress.done"))
                self._progress_msg.show()
            elif outcome == "cancelled":
                self._progress.setRange(0, 1)
                self._progress.setValue(0)
                self._status_label.setProperty("status", "cancelled")
                self._status_label.style().unpolish(self._status_label)
                self._status_label.style().polish(self._status_label)
                self._status_label.setText(i18n._tr("runtab.status.cancelled"))
                self._hint_label.hide()
                self._progress_msg.setText(i18n._tr("runtab.status.cancelled"))
                self._progress_msg.show()
            else:  # "failed"
                # audit 2026-10-22 (defect 12): the failure branch was
                # missing ``setRange(0, 1)`` — the bar kept the
                # indeterminate range set by ``_on_start``
                # (``setRange(0, 0)``) and kept spinning forever after
                # the job had already died.
                self._progress.setRange(0, 1)
                self._progress.setValue(0)
                self._status_label.setProperty("status", "failed")
                self._status_label.style().unpolish(self._status_label)
                self._status_label.style().polish(self._status_label)
                self._hint_label.hide()
                self._progress_msg.setText(i18n._tr("runtab.status.failed"))
                self._progress_msg.show()
        # audit 2026-10-24 (frontend audit F11): release the finished
        # worker. Every other worker in the GUI (jobs/results export,
        # flip-verified, disk scan) connects ``finished → deleteLater``;
        # the _compat.PipelineWorker never did, so each run left one more
        # QThread child parked under this widget for the rest of the
        # session. deleteLater only ever runs on a thread that has
        # actually stopped — a still-running (detached) worker must
        # keep its wrapper alive or Qt aborts the process.
        try:
            if not worker.isRunning():
                worker.deleteLater()
        except RuntimeError:
            # C++ object already gone — nothing to release.
            pass
