"""Batch behavior for MainWindow."""

from __future__ import annotations

import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

from PySide6.QtWidgets import (
    QMessageBox,
)

from .. import i18n
from ..constants import (
    STATUS_QUEUED,
)
from . import _compat


class _MainWindowBatchMixin:
    if TYPE_CHECKING:
        _batch_export_workers: Any
        _jobs_tab: Any
        _log: Any
        _run_tab: Any
        _set_status: Any
        sender: Any

    def _on_batch_started(self, pdfs: list[Path], batch_settings: dict) -> None:
        # Build a list of job_id placeholders
        from ..jobs_tab import JobRecord

        # audit 2026-07-31: placeholder ids ("batch-00-<stem>") NEVER
        # matched the Run tab's real ids ("<stem>-HHMMSS"), so the
        # placeholder rows stayed "queued" forever while a SECOND row
        # with the real id appeared. Record the stem→placeholder map
        # so _on_job_started can promote the placeholder row instead.
        self._batch_placeholder_by_stem: dict[str, str] = {}
        # audit 2026-10-22 (defect 9): a new batch starts with an
        # empty job-id list — the consolidated .xlsx must only contain
        # the jobs of THIS batch, never the historical ones.
        self._batch_job_ids: list[str] = []
        for i, p in enumerate(pdfs):
            jid = f"batch-{i:02d}-{p.stem}"
            self._batch_placeholder_by_stem[p.stem] = jid
            # Phase F-2 (M-10/M-16): output_dir must be <stem>_rlpe_out/work/output
            # to match what _compat.RunTab computes (out_path / "work" is the PipelineWorker's
            # work_dir; actual results live at <work_dir>/output). Previously this was
            # just <stem>_rlpe_out (missing /work/output), so "open output dir"
            # opened the wrong folder for every batch job.
            out_root = Path(batch_settings["last_export_dir"]) / f"{p.stem}_rlpe_out"
            job = JobRecord(
                job_id=jid,
                pdf_path=str(p),
                output_dir=str(out_root / "work" / "output"),
                status=STATUS_QUEUED,
                started_at=time.time(),
                settings=batch_settings,
            )
            self._jobs_tab.add_or_update_job(job)
        # Hand off to Run tab; the Run tab worker is single-job
        # so we currently run serially via a small orchestrator:
        self._batch_run(pdfs, batch_settings)

    def _batch_run(self, pdfs: list[Path], batch_settings: dict) -> None:
        """Serial-batch runner: for each PDF, start a PipelineWorker and
        wait for ``finished_ok`` / ``failed`` before starting the next.
        """
        if not pdfs:
            return
        self._batch_pdfs: list[Path] = list(pdfs)
        self._batch_settings = batch_settings
        self._batch_index = 0
        self._start_next_batch_job()

    def _start_next_batch_job(self) -> None:
        # audit 2026-10-22 (defect 6): an EMPTY ``_batch_pdfs`` means
        # "no batch in flight" — the old code fell through into the
        # "batch finished" branch and fired the batch-complete status
        # + the consolidated .xlsx export even when no batch had ever
        # been started. Guard on emptiness first.
        if not self._batch_pdfs:
            return
        if self._batch_index >= len(self._batch_pdfs):
            # Phase 55 audit M2 — honour the batch's "produce a
            # consolidated .xlsx at the end" checkbox. The previous
            # code never read ``_xlsx_at_end`` so the _compat.BatchDialog
            # checkbox was silently ignored. When the flag is set
            # and we have a valid output_dir, ask the Results tab
            # to export a workbook combining every batch job's rows.
            self._set_status("main.batch_complete")
            batch_settings = getattr(self, "_batch_settings", {}) or {}
            if batch_settings.get("_xlsx_at_end"):
                try:
                    self._export_batch_xlsx()
                except Exception as exc:  # pragma: no cover
                    self._log.warning("batch xlsx_at_end export failed: %s", exc)
            # audit 2026-10-22 (defect 6): the batch is over — clear the
            # queue. The list used to stay populated forever, and
            # ``_on_job_finished`` used ``if not self._batch_pdfs`` to
            # decide "single-job mode" (auto-switch to the Results
            # tab). With a stale non-empty list that test was
            # permanently false, so a single extraction after a batch
            # never jumped to the Results tab any more.
            self._batch_pdfs = []
            return
        pdf = self._batch_pdfs[self._batch_index]
        # Use the existing Run tab mechanism to start a job
        self._run_tab._set_pdf_path(pdf)
        # audit 2026-07-31: each batch job MUST get its own output
        # directory. _set_pdf_path only defaults _out_edit when it is
        # EMPTY — after job 1 it stays set, so every later job wrote
        # into <pdf1_stem>_rlpe_out; the shared work/input then
        # accumulated every processed PDF and job k re-processed all
        # previous papers (O(N²) work, duplicated rows, and the last
        # job's matches.jsonl overwrote the earlier ones).
        stem = pdf.stem
        base = Path(self._batch_settings.get("last_export_dir") or pdf.parent)
        self._run_tab._out_edit.setText(str(base / f"{stem}_rlpe_out"))
        self._run_tab.apply_settings(self._batch_settings)
        # Force start
        # The Run tab has a private _on_start(); we emulate it
        # by setting the path, settings, and calling _on_start.
        # For simplicity we directly call:
        if self._run_tab._on_start():
            self._batch_index += 1

    def _export_batch_xlsx(self) -> None:
        """Phase F-2 (M-25): export a single workbook combining all
        batch job rows on a background thread so the GUI never freezes.
        """
        import datetime as _dt

        from PySide6.QtWidgets import QFileDialog

        # audit 2026-10-22 (defect 9): restrict the workbook to the
        # jobs of THIS batch. The old code took every job the Jobs tab
        # knew about (``_jobs_tab._jobs``), and that dict also holds
        # the historical jobs the startup disk scan loaded — so the
        # "batch" workbook silently mixed old papers into the export.
        batch_ids = set(getattr(self, "_batch_job_ids", []) or [])
        all_jobs = list(getattr(self._jobs_tab, "_jobs", {}).values())
        if batch_ids:
            jobs = [j for j in all_jobs if getattr(j, "job_id", None) in batch_ids]
        else:
            # No batch bookkeeping (e.g. the export was triggered
            # outside the batch flow) — fall back to every job rather
            # than exporting an empty workbook.
            jobs = all_jobs
        if not jobs:
            return
        default_dir = (self._batch_settings or {}).get("last_export_dir") or str(Path.home())
        default_name = f"rlpe_batch_{_dt.datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx"
        path, _ = QFileDialog.getSaveFileName(
            self,
            i18n._tr("restab.export.xlsx_title"),
            str(Path(default_dir) / default_name),
            "Excel files (*.xlsx)",
        )
        if not path:
            return
        self._set_status("main.batch_exporting")
        # Kick off background worker; terminal slots handle completion / error.
        worker = _compat._BatchExportWorker(jobs, path, parent=self)
        # audit 2026-10-22 (defect 15): keep a reference to EVERY export
        # worker. The single ``_batch_export_worker`` attribute lost the
        # last Python reference to a still-running worker as soon as a
        # second export started — the GC then destroyed the C++ QThread
        # while its thread was alive → process abort.
        self._batch_export_workers.append(worker)
        self._batch_export_worker = worker
        worker.progress.connect(lambda msg: self._set_status("main.batch_exporting", msg=msg))
        worker.finished_ok.connect(self._on_batch_export_ok)
        worker.failed.connect(self._on_batch_export_failed)
        worker.start()

    def _on_batch_export_ok(self, path: str, row_count: int = 0) -> None:
        """Phase F-2 (M-25): called on GUI thread when the export succeeds.

        2026-10-24 (frontend audit F13): the dialog used to format the
        i18n template with ``count="?"`` because the row count never
        left the worker; ``finished_ok`` now carries it.
        """
        self._log.info("Batch export succeeded: %s", path)
        self._set_status("main.batch_complete")
        QMessageBox.information(
            self,
            i18n._tr("jobstab.export.xlsx_title"),
            i18n._tr("jobstab.export.saved").format(count=f"{row_count:,}", path=path),
        )
        # audit 2026-10-22 (defect 15): the old code deleted
        # ``self._batch_export_worker`` — but that attribute may already
        # point at ANOTHER export (a second batch started while the
        # first was still writing), so finishing export A deleted the
        # still-running worker B (abort risk) and left A itself
        # dangling. Locate the sender instead: only THAT worker is
        # cleaned up.
        worker = self.sender()
        if isinstance(worker, _compat._BatchExportWorker):
            worker.deleteLater()
            if worker in self._batch_export_workers:
                self._batch_export_workers.remove(worker)
            if getattr(self, "_batch_export_worker", None) is worker:
                del self._batch_export_worker

    def _on_batch_export_failed(self, error: str) -> None:
        """Phase F-2 (M-25): called on GUI thread when the export fails."""
        self._log.error("Batch export failed: %s", error)
        self._set_status("main.idle")
        QMessageBox.warning(
            self,
            i18n._tr("common.error"),
            i18n._tr("jobstab.export.failed").format(error=error),
        )
        # audit 2026-10-22 (defect 15): same as in _on_batch_export_ok —
        # only the worker that actually emitted the signal is cleaned up.
        worker = self.sender()
        if isinstance(worker, _compat._BatchExportWorker):
            worker.deleteLater()
            if worker in self._batch_export_workers:
                self._batch_export_workers.remove(worker)
            if getattr(self, "_batch_export_worker", None) is worker:
                del self._batch_export_worker
