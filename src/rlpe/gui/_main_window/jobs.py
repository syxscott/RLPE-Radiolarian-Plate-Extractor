"""Jobs behavior for MainWindow."""

from __future__ import annotations

import re
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

from PySide6.QtCore import (
    QTimer,
)
from PySide6.QtWidgets import (
    QMessageBox,
)

from .. import i18n
from ..constants import (
    STATUS_DONE,
    STATUS_RUNNING,
    TAB_JOBS,
    TAB_RESULTS,
    TAB_RUN,
)
from ..jobs_tab import JobRecord
from .helpers import _retry_export_root


class _MainWindowJobsMixin:
    if TYPE_CHECKING:
        _batch_index: Any
        _batch_job_ids: Any
        _batch_settings: Any
        _jobs_tab: Any
        _log: Any
        _mini_progress: Any
        _results_tab: Any
        _run_tab: Any
        _set_status: Any
        _settings: Any
        _start_next_batch_job: Any
        _tabs: Any
        statusBar: Any
        _batch_pdfs: list[Path]

    def _load_recent_jobs(self) -> None:
        """Phase 49: kick off the async disk scan for completed jobs.

        The actual JSONL parse runs on a :class:`_DiskScanWorker`
        ``QThread`` (Phase F-1 / B-15) so the GUI event loop is never
        blocked. The number returned here is the *candidate* count
        (how many ``matches.jsonl`` files the synchronous directory
        walk found). The actual rows arrive via the worker's
        ``job_loaded`` signal; the final list arrives via
        ``_compat.JobsTab.scan_finished`` which is connected to
        :meth:`_on_disk_scan_done` in :meth:`__init__`.

        Phase 51: the auto-open-to-Results-tab logic used to live
        here synchronously. That stopped working once B-15 made the
        scan async — by the time this function returned, the worker
        hadn't emitted any ``job_loaded`` signals yet, so
        ``self._jobs_tab._jobs`` was empty and the auto-open never
        fired. The fix moves the auto-open to
        :meth:`_on_disk_scan_done`, which runs after the scan
        truly completes.

        Logs a status-bar message summarising how many were loaded.
        """
        try:
            n = self._jobs_tab.load_recent_jobs_from_disk()
        except Exception as exc:  # never let startup scan block the GUI
            self._log.warning("Phase 49 startup scan failed: %s", exc)
            return
        if not n:
            return
        self._log.info("Loaded %d recent job(s) from disk", n)
        # Show a transient status bar message in the user's language.
        self.statusBar().showMessage(i18n._tr("main.recent_loaded").format(n=n), 5000)

    def _on_disk_scan_done(self, records: list[JobRecord]) -> None:
        """Phase F-1 (B-3): auto-open the latest done job in Results.

        Connected to :attr:`_compat.JobsTab.scan_finished` (which fires AFTER
        every ``job_loaded`` signal has been dispatched and the worker
        has finished). The previous synchronous auto-open logic in
        :meth:`_load_recent_jobs` was a no-op once B-15 moved the parse
        to a ``QThread`` because the worker hadn't finished yet by the
        time the function returned.

        Behaviour:
          * ``len(records) == 0`` (no candidates, or shutdown
            interrupt) → keep the current tab (Run on a fresh install).
          * Otherwise → pick the most recent ``STATUS_DONE`` job with
            a non-empty ``rows`` list, load it into the Results tab,
            and switch to the Results tab.

        Defensive: every step is wrapped in try/except so a misformatted
        JobRecord can never crash the GUI startup path.
        """
        try:
            if not records:
                # No candidates / graceful shutdown — keep the default tab.
                return
            finished = [
                j
                for j in records
                if getattr(j, "status", None) == STATUS_DONE and getattr(j, "rows", None)
            ]
            if not finished:
                return
            latest = max(finished, key=lambda j: getattr(j, "finished_at", 0) or 0)
            self._results_tab.load_job(latest.job_id, latest.rows, latest.output_dir)
            self._tabs.setCurrentIndex(TAB_RESULTS)
        except Exception as exc:  # pragma: no cover — defensive
            self._log.warning("Phase F-1 B-3 auto-open failed: %s", exc)

    def _on_disk_scan_failed(self, reason: str) -> None:
        """Phase F-1 (B-3): log (do not crash) when the async scan fails.

        The scan worker is best-effort: a corrupt manifest, a defunct
        path, or a transient race should never block the GUI from
        starting. We log at WARNING so the operator can see it in the
        log file, then leave the ``_jobs`` state as-is (whatever the
        scan did manage to load before it failed). The default tab
        (Run) stays selected.
        """
        self._log.warning("Phase F-1 B-3: disk scan failed: %s", reason)

    def _on_job_started(self, job_id: str, pdf_path: str, output_dir: str) -> None:
        # Phase F-2 (M-10/M-16): output_dir now comes from the signal
        # (_compat.RunTab computes it as <out_path>/output where out_path is the
        # user-selected directory). Previously MainWindow re-derived it
        # from pdf_path/stem which was wrong for batch jobs (which use
        # <batch_out_dir>/<stem>_rlpe_out/work/output, not
        # <pdf_parent>/<stem>_rlpe_out).
        stem = Path(pdf_path).stem
        placeholder_ids = getattr(self, "_batch_placeholder_by_stem", {})
        ph = placeholder_ids.get(stem)
        if ph:
            self._jobs_tab.remove_job(ph)
        job = JobRecord(
            job_id=job_id,
            pdf_path=pdf_path,
            output_dir=output_dir,
            status=STATUS_RUNNING,
            started_at=time.time(),
            settings=self._run_tab.collect_settings(),
        )
        self._jobs_tab.add_or_update_job(job)
        # audit 2026-10-22 (defect 9): remember the real job id of
        # every job started while a batch is in flight, so the
        # consolidated .xlsx can be restricted to THIS batch.
        if getattr(self, "_batch_pdfs", None) and job_id not in self._batch_job_ids:
            self._batch_job_ids.append(job_id)
        self._set_status("main.running", id=job_id)
        self._mini_progress.setRange(0, 0)  # indeterminate
        self._mini_progress.setVisible(True)
        # audit 2026-07-31: cancel any pending hide timer from the
        # previous job so it can't hide THIS job's progress bar.
        prev_timer = getattr(self, "_mini_progress_timer", None)
        if prev_timer is not None:
            prev_timer.stop()
            self._mini_progress_timer = None
        # Auto-switch to Jobs tab
        self._tabs.setCurrentIndex(TAB_JOBS)

    def _on_job_progress(self, job_id: str, current: int, total: int, msg: str) -> None:
        self._jobs_tab.update_progress(job_id, current, total, msg)
        if total > 0:
            self._mini_progress.setRange(0, total)
            self._mini_progress.setValue(current)
        # Phase F-2 (M-8): use _set_status so the i18n key is preserved.
        # Previously this wrote directly to _status_perm.setText(),
        # bypassing _status_key / _status_kwargs — after that, a
        # language switch would jump back to the stale key's text.
        self._set_status("main.progress", msg=msg, current=current, total=total)

    def _on_job_finished(self, job_id: str, rows: list[dict[str, Any]]) -> None:
        # Update jobs tab
        self._jobs_tab.mark_done(job_id, rows)
        # Update results tab
        # Phase 54 audit: M8 — prefer the per-job output_dir recorded on
        # the JobRecord (if any) over the global ``last_export_dir``
        # setting. The previous code always used the global setting, so
        # a batch job with per-job output dirs opened the wrong
        # folder's exports. Fall back to the global setting for legacy
        # single-PDF jobs that never recorded their own output_dir.
        job_record = self._jobs_tab._jobs.get(job_id) if hasattr(self, "_jobs_tab") else None
        job_dir = getattr(job_record, "output_dir", None) or self._settings.get(
            "last_export_dir", ""
        )
        self._results_tab.load_job(job_id, rows, job_dir)
        # Status
        self._set_status("main.done", id=job_id, rows=f"{len(rows):,}")
        self._mini_progress.setRange(0, 1)
        self._mini_progress.setValue(1)
        # audit 2026-07-31: the 2s hide timer raced the next batch job
        # (which setVisible(True) immediately) — the timer then hid the
        # NEXT job's progress bar. Track the timer and only hide if no
        # job started since; also stop auto-switching to the Results
        # tab during a batch (the tab-jacking interrupted the operator
        # 10× on a 10-paper batch).
        prev_timer = getattr(self, "_mini_progress_timer", None)
        if prev_timer is not None:
            prev_timer.stop()
        new_timer = QTimer(self)
        new_timer.setSingleShot(True)
        new_timer.timeout.connect(lambda: self._mini_progress.setVisible(False))
        new_timer.start(2000)
        self._mini_progress_timer = new_timer
        if not getattr(self, "_batch_pdfs", None):
            # Auto-switch to results tab (single-job mode only)
            self._tabs.setCurrentIndex(TAB_RESULTS)
        # Phase 54 audit: LLM — advance the serial batch queue. The
        # previous version declared a batch helper at line 702-719 that
        # started the *first* job and bumped the index, but nothing
        # invoked ``_start_next_batch_job`` on completion. The dangling
        # comment at line 719 ("Patch into the run tab to advance the
        # batch on each completion") was never implemented, so a
        # 10-PDF batch would actually only run the first one. We now
        # re-enter the helper here whenever a batch is in flight and
        # there are still PDFs to process.
        #
        # audit 2026-10-22 (defect 6): the "still PDFs to process"
        # guard (``_batch_index < len(_batch_pdfs)``) was FALSE for the
        # LAST job of the batch, so the batch-finished branch (the
        # "Batch complete." status + the consolidated .xlsx) was never
        # reached and ``_batch_pdfs`` was never cleared. Advance
        # whenever a batch is in flight; the helper itself detects the
        # end of the queue.
        if getattr(self, "_batch_pdfs", None):
            self._start_next_batch_job()

    def _on_job_cancelled(self, job_id: str, rows: list[dict[str, Any]]) -> None:
        """audit 2026-10-22 (defect 4): show the rows a cancelled job produced.

        The pipeline writes ``matches.jsonl`` *before* it returns on the
        cancel path (``pipeline.run()``: ``write_jsonl(...)`` then
        ``return rows``), so the rows the job had already extracted are
        real data. They used to be dropped on the floor — the Results
        table stayed empty after a cancellation and the operator had no
        way to see what had been extracted before they hit Cancel.

        _compat.ResultsTab API (verified against the current ``results_tab.py``):
        ``load_job(job_id, rows, output_dir=None)`` — replaces the
        displayed result set with ``rows``.
        """
        if not rows:
            return
        # Keep the partial rows on the job record as well, so the Jobs
        # tab's "open in results" shows them too.
        job_record = self._jobs_tab._jobs.get(job_id) if hasattr(self, "_jobs_tab") else None
        if job_record is not None:
            try:
                job_record.rows = list(rows)
            except Exception:  # pragma: no cover — defensive
                pass
        job_dir = getattr(job_record, "output_dir", None) or self._settings.get(
            "last_export_dir", ""
        )
        self._results_tab.load_job(job_id, list(rows), job_dir)
        # Don't steal the tab from the operator during a batch.
        if not getattr(self, "_batch_pdfs", None):
            self._tabs.setCurrentIndex(TAB_RESULTS)

    def _on_job_failed(self, job_id: str, error: str) -> None:
        # Phase F-2 (M-7): check the worker's was_cancelled() flag FIRST.
        # The pipeline emits a "cancelled (...)" message via the failed signal
        # for both genuine user cancellations AND exceptions where the error
        # string contains the word "cancelled" (e.g. "cannot cancel: worker
        # still running"). Substring matching was falsely classifying the
        # latter as a user cancellation.
        # Fall back to word-boundary regex only when the worker is not
        # accessible (e.g. race condition between job start and failure).
        cancelled = False
        worker = getattr(self._run_tab, "_worker", None)
        if worker is not None and hasattr(worker, "was_cancelled"):
            cancelled = worker.was_cancelled()
        if not cancelled:
            # Word-boundary check as fallback for legacy / cross-process calls.
            # Chinese "取消" substring is deliberately excluded: it matches
            # "无法取消" (cannot cancel) which is a real error, not a
            # user-initiated cancellation. When the pipeline genuinely cancels,
            # worker.was_cancelled() is True and this branch is never reached.
            e = error or ""
            cancelled = bool(re.search(r"\bcancelled\b|\bcanceled\b", e, re.IGNORECASE))
        if cancelled:
            # audit 2026-07-31: a user-initiated cancellation is NOT a
            # failure — mark_cancelled and don't treat it as a batch
            # error (previously it showed a red "failed" row AND, with
            # _stop_on_error, silently halted the whole batch).
            self._jobs_tab.mark_cancelled(job_id)
            self._set_status("main.cancelled", id=job_id)
        else:
            self._jobs_tab.mark_failed(job_id, error)
            self._set_status("main.failed", id=job_id)
        self._mini_progress.setVisible(False)
        # for "stop on first error", halt the batch here. The
        # _batch_pdfs list is reset so the next _start_next_batch_job
        # call returns immediately. A user cancellation halts the batch
        # too (see below) — it is an explicit "stop", not a skip.
        if (
            not cancelled
            and getattr(self, "_batch_pdfs", None)
            and getattr(self, "_batch_settings", None)
            and self._batch_settings.get("_stop_on_error", False)
        ):
            remaining = len(self._batch_pdfs) - self._batch_index
            self._batch_pdfs = []  # halt
            self._set_status("main.batch_stopped_on_error", failed=job_id, remaining=remaining)
        # audit 2026-07-31: when NOT stopping on error, advance the
        # batch — the previous code left every remaining PDF stuck in
        # "queued" after the first failure (only _on_job_finished
        # advanced the queue).
        #
        # audit 2026-10-22 (defect 8): a user-initiated CANCEL now
        # STOPS the whole batch. The old code deliberately advanced the
        # queue ("cancellation skips the current PDF"), which is the
        # exact opposite of what the operator expects when they press
        # Cancel: the next PDF of the batch started running right away.
        if cancelled and getattr(self, "_batch_pdfs", None):
            remaining = len(self._batch_pdfs) - self._batch_index
            self._batch_pdfs = []  # halt the batch
            self._set_status(
                "main.batch_cancelled",
                "Batch stopped — job {id} was cancelled ({remaining} PDF(s) left).",
                id=job_id,
                remaining=remaining,
            )
            self._log.info(
                "Batch stopped: job %s was cancelled by the user (%d PDF(s) left)",
                job_id,
                remaining,
            )
        elif (
            not cancelled
            and getattr(self, "_batch_pdfs", None)
            and not self._batch_settings.get("_stop_on_error", False)
        ):
            self._start_next_batch_job()

    def _on_retry(self, job_id: str) -> None:
        # Re-run the job with the same PDF + (possibly updated) settings.
        #
        # Audit 2026-09-01 BL-6: the previous signature was
        # ``_on_retry(self, job_id: str, settings: dict)`` but
        # ``_compat.JobsTab.retry_requested = Signal(str)`` only emits the job_id
        # — every right-click on a finished job raised
        # ``TypeError: missing 1 required positional argument: 'settings'``
        # and crashed the Qt main window. Fetch settings from the stored
        # JobRecord instead of accepting them through the signal.
        #
        # Audit 2026-10-14 (GUI-F2): the previous implementation used a
        # constant ``settings: dict = {}`` (the JobRecord lookup below
        # never fed it) and never started the pipeline — "Retry" merely
        # re-selected the PDF and dropped the user on the Run tab with
        # default settings, silently discarding the failed job's
        # configuration. Now: restore the job's settings, then hand off
        # to the Run tab's start path (the same code path as the Start
        # button, so all its guards — running-worker check, path
        # validation — still apply).
        jobs = getattr(self._jobs_tab, "_jobs", {})
        if job_id not in jobs:
            return
        job = jobs[job_id]
        path = Path(job.pdf_path)
        if not path.exists():
            # audit 2026-08-17 (GUI-D2): use the canonical
            # ``common.retry.title`` i18n key for the dialog title
            # and ``common.retry.body`` for the body so the message
            # localises on language switch. Previously
            # ``main.retry`` was undefined and silently rendered as
            # ``⟦main.retry⟧``.
            QMessageBox.warning(
                self,
                i18n._tr("common.retry.title"),
                i18n._tr("common.retry.body").format(path=str(path)),
            )
            return
        # Re-push the PDF + settings into Run tab, switch to it, start.
        self._run_tab._set_pdf_path(path)
        self._run_tab.apply_settings(dict(getattr(job, "settings", None) or {}))
        # 2026-10-21 (B13): the retry restored the PDF and the settings
        # but NOT the output directory, so the retried job was written
        # to whatever folder the Run tab happened to be pointing at
        # instead of the failed job's own output folder. The
        # ``jobs_tab.retry_requested`` contract (see the comment block
        # next to that signal) expects the output dir to be restored
        # too.
        out_root = _retry_export_root(getattr(job, "output_dir", "") or "")
        if out_root:
            # ``_out_edit`` is the Run tab's export root — the same
            # widget the batch path already writes to (see
            # ``_on_batch_started`` below).
            self._run_tab._out_edit.setText(out_root)
        self._tabs.setCurrentIndex(TAB_RUN)
        # GUI-F2: actually re-run. ``_on_start`` is the Start button's
        # handler; routing through it keeps the single-flight guard
        # (run_tab.py:793) and path validation between the user and a
        # double-start.
        self._run_tab._on_start()
