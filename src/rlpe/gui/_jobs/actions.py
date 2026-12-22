"""Actions behavior for JobsTab."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

from PySide6.QtCore import QUrl
from PySide6.QtGui import (
    QAction,
    QDesktopServices,
)
from PySide6.QtWidgets import (
    QFileDialog,
    QMenu,
)

from .. import i18n
from ..constants import (
    STATUS_CANCELLED,
    STATUS_DONE,
    STATUS_FAILED,
)
from . import _compat
from .models import (
    JobRecord,
)


class _JobsActionsMixin:
    if TYPE_CHECKING:
        _ctx_actions: Any
        _export_workers: Any
        _find_row: Any
        _hidden_jids: Any
        _jobs: Any
        _log: Any
        _save_hidden_jids: Any
        _selected_job: Any
        _table: Any
        _update_summary: Any
        open_results_requested: Any
        retry_requested: Any

    def _show_context_menu(self, pos) -> None:
        job = self._selected_job()
        if job is None:
            return
        # Phase 6A (NIT-4): parent the menu to ``None`` (not ``self``) so
        # the QMenu + its QAction children don't accumulate as dangling
        # children of the JobsTab across repeated right-clicks. The old
        # ``QMenu(self)`` kept every previously-shown menu alive because
        # Qt's parent-child ownership transfers to the parent widget.
        # We ``deleteLater()`` after ``exec_`` returns so the next event
        # loop tick actually frees the widgets.
        menu = QMenu()
        self._ctx_actions.clear()

        def _add_action(key: str) -> QAction:
            act = QAction(i18n._tr(key), menu)
            i18n.register_widget_text(f"jobstab.action.{key}", "text", key)
            self._ctx_actions.append((act, key))
            menu.addAction(act)
            return act

        act_open_results = _add_action("jobstab.menu.open_results")
        act_open_results.triggered.connect(lambda: self.open_results_requested.emit(job.job_id))

        act_open_out = _add_action("jobstab.menu.open_out")
        act_open_out.triggered.connect(
            lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(job.output_dir))
        )

        # Phase F-2 (M-24): Retry action — enabled only for failed/cancelled jobs.
        # Emits ``retry_requested(job_id)`` so MainWindow can restart the pipeline
        # with the original settings. The action text carries the 🔁 icon.
        act_retry = _add_action("jobstab.action.retry")
        act_retry.setEnabled(job.status in (STATUS_FAILED, STATUS_CANCELLED))
        act_retry.triggered.connect(lambda: self.retry_requested.emit(job.job_id))

        menu.addSeparator()

        act_export_xlsx = _add_action("jobstab.menu.export_xlsx")
        act_export_xlsx.triggered.connect(lambda: self._export_xlsx(job))

        act_export_json = _add_action("jobstab.menu.export_json")
        act_export_json.triggered.connect(lambda: self._export_json(job))

        menu.addSeparator()

        act_remove = _add_action("jobstab.menu.remove")
        act_remove.triggered.connect(lambda: self._remove_job(job.job_id))

        try:
            # Phase 6A (NIT-4): use ``exec_`` (the Python-friendly alias)
            # rather than ``exec`` — the latter is a C++-bound builtin that
            # shadows the Python builtin and is not monkey-patchable from
            # tests. ``exec_`` resolves to the same Qt modal-popup call.
            menu.exec_(self._table.viewport().mapToGlobal(pos))
        finally:
            # Drop both the actions list and the menu object so Qt can
            # free them. ``deleteLater`` queues a deletion on the next
            # event loop tick, which is safe because ``exec_`` already
            # returned (no nested event loop active).
            self._ctx_actions.clear()
            menu.deleteLater()

    def _on_row_double_clicked(self, index) -> None:
        item = self._table.item(index.row(), 0)
        if item is None:
            return
        job_id = item.text()
        self.open_results_requested.emit(job_id)

    def _export_xlsx(self, job: JobRecord) -> None:
        if not job.rows:
            _compat.QMessageBox.information(
                self,
                i18n._tr("jobstab.menu.export_xlsx"),
                i18n._tr("jobstab.export.no_rows"),
            )
            return
        default_path = str(Path(job.output_dir) / f"{job.job_id}.xlsx")
        path, _ = QFileDialog.getSaveFileName(
            self,
            i18n._tr("jobstab.export.xlsx_title"),
            default_path,
            "Excel files (*.xlsx)",
        )
        if not path:
            return
        # Snapshot the run_output on the GUI thread before kicking off
        # the worker so subsequent row mutations (filtering, edits) don't
        # race with the write.
        run_output = self._build_run_output(job)
        self._run_export_worker("xlsx", run_output, path)

    def _export_json(self, job: JobRecord) -> None:
        if not job.rows:
            _compat.QMessageBox.information(
                self,
                i18n._tr("jobstab.menu.export_json"),
                i18n._tr("jobstab.export.no_rows"),
            )
            return
        default_path = str(Path(job.output_dir) / f"{job.job_id}.json")
        path, _ = QFileDialog.getSaveFileName(
            self,
            i18n._tr("jobstab.export.json_title"),
            default_path,
            "JSON files (*.json)",
        )
        if not path:
            return
        run_output = self._build_run_output(job)
        self._run_export_worker("json", run_output, path)

    def _run_export_worker(
        self,
        fmt: str,
        run_output: dict[str, Any],
        path: str,
    ) -> None:
        """Spin up an :class:`_ExportWorker` for ``fmt`` and wire it up.

        Phase F-2 (M-13): moves the write off the GUI thread so
        large jobs (50k+ rows) don't freeze the UI. Phase F-2
        (M-26): both XLSX and JSON go through the same worker so
        the error path is unified — log at ERROR level with exc_info
        AND surface a popup to the user.
        """
        worker = _compat._JobsExportWorker(fmt, run_output, path)
        # Keep every worker alive until ITS OWN terminal signal arrives.
        self._export_workers.append(worker)
        # Backwards-compatible alias for callers/tests that inspect the
        # most recently started export.
        self._export_worker = worker

        discarded = False

        def _discard_worker() -> None:
            nonlocal discarded
            if discarded:
                return
            discarded = True
            if worker in self._export_workers:
                self._export_workers.remove(worker)
            if getattr(self, "_export_worker", None) is worker:
                self._export_worker = self._export_workers[-1] if self._export_workers else None
            worker.deleteLater()

        def _on_success(saved_path: str) -> None:
            _discard_worker()
            self._log.info("Export succeeded: %s → %s", fmt, saved_path)

        def _on_error(msg: str) -> None:
            _discard_worker()
            # M-26: log AND popup — same pattern as results_tab.
            self._log.error(
                "Export failed (%s → %s): %s",
                fmt,
                path,
                msg,
                exc_info=True,
            )
            label_key = f"jobstab.export.{fmt}_title"
            _compat.QMessageBox.warning(
                self,
                i18n._tr(label_key),
                i18n._tr("jobstab.export.failed").format(error=msg),
            )

        worker.finished_ok.connect(_on_success)
        worker.failed.connect(_on_error)
        # Also covers cancellation before run() emits a terminal signal.
        worker.finished.connect(_discard_worker)
        worker.start()

    def _build_run_output(self, job: JobRecord) -> dict[str, Any]:
        """Build a RunOutput-compatible dict for the exporters."""
        panels = job.rows
        # Collect distinct figures / localities / geology
        figure_ids = sorted({p.get("figure_id") for p in panels if p.get("figure_id")})
        localities: list[dict[str, Any]] = []
        geo: list[dict[str, Any]] = []
        seen_loc: set[tuple] = set()
        for p in panels:
            md = p.get("metadata") or {}
            for g in md.get("geology_links") or []:
                geo.append(g)
            for occ in (md.get("paleodb") or {}).get("occurrences") or []:
                key = (occ.get("country"), occ.get("locality"))
                if key not in seen_loc:
                    seen_loc.add(key)
                    localities.append(
                        {"country": occ.get("country"), "locality": occ.get("locality")}
                    )
        return {
            "schema_version": "1.0.0",
            "provenance": {"job_id": job.job_id, "source": "rlpe-gui"},
            "papers": [{"pdf_path": job.pdf_path}],
            "figures": [{"figure_id": fid} for fid in figure_ids],
            "panels": panels,
            "taxa": [],
            "samples": [],
            "geology_contexts": geo,
            "localities": localities,
            "paleo_coordinates": [],
            "warnings": [],
        }

    def _remove_job(self, job_id: str) -> None:
        self._jobs.pop(job_id, None)
        row = self._find_row(job_id)
        if row >= 0:
            self._table.removeRow(row)
        self._update_summary()

    def _clear_finished(self) -> None:
        # Remove all jobs whose status is done / failed / cancelled.
        # Phase 56 audit: batch removal avoids O(N²) repeated _find_row +
        # _update_summary; collect rows first, remove bottom-to-top.
        statuses = {STATUS_DONE, STATUS_FAILED, STATUS_CANCELLED}
        to_remove = [j for j, job in self._jobs.items() if job.status in statuses]
        if not to_remove:
            return
        rows_to_remove = sorted(
            {self._find_row(j) for j in to_remove if self._find_row(j) >= 0},
            reverse=True,
        )
        for r in rows_to_remove:
            self._table.removeRow(r)
        for jid in to_remove:
            self._jobs.pop(jid, None)
        self._ctx_actions.clear()
        self._update_summary()

    def _clear_all(self) -> None:
        # Audit 2026-09-03 (user-reported): previously this just
        # cleared ``self._jobs`` in memory. Because the disk scan
        # re-populates from ``manifests/matches.jsonl`` on every
        # restart, the cleared jobs came back. Now we SOFT-HIDE:
        # add every currently-loaded job_id to the persisted
        # ``io/hidden_job_ids`` list so the disk scan filters them
        # out on the next restart. Disk artifacts are untouched —
        # use the new "Delete permanently..." button to wipe them.
        currently_visible = list(self._jobs.keys())
        for jid in currently_visible:
            self._hidden_jids.add(jid)
        self._save_hidden_jids(self._hidden_jids)
        self._jobs.clear()
        self._table.setRowCount(0)
        self._ctx_actions.clear()
        self._update_summary()
