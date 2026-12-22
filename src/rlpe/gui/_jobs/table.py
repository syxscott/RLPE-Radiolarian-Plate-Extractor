"""Table behavior for JobsTab."""

from __future__ import annotations

import collections
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

from PySide6.QtCore import Qt
from PySide6.QtGui import (
    QAction,
)
from PySide6.QtWidgets import (
    QAbstractItemView,
    QHBoxLayout,
    QHeaderView,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from .. import i18n
from ..constants import (
    MAX_RECENT_JOBS_IN_LIST,
    STATUS_CANCELLED,
    STATUS_DONE,
    STATUS_FAILED,
    STATUS_QUEUED,
    STATUS_RUNNING,
)
from ..i18n_widgets import tr_button, tr_label
from ..styles import SPACE_M, SPACE_S
from ..utils import (
    fmt_count,
    fmt_duration,
    get_gui_logger,
    short_path,
)
from . import _compat
from .delegates import _ProgressCellDelegate
from .models import (
    _STATUS_BG_COLORS,
    MAX_JOBS,
    JobRecord,
)


class _JobsTableMixin:
    if TYPE_CHECKING:
        _clear_all: Any
        _clear_finished: Any
        _delete_permanently: Any
        _load_hidden_jids: Any
        _on_row_double_clicked: Any
        _on_show_hidden_toggled: Any
        _show_context_menu: Any

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)  # type: ignore[call-arg]
        self._log = get_gui_logger()
        # Phase F-2 (M-12): OrderedDict so _trim_old_jobs can pop the
        # oldest (first) entry deterministically and keep dict ordering
        # aligned with table row order (oldest = row 0).
        self._jobs: collections.OrderedDict[str, JobRecord] = collections.OrderedDict()
        self._ctx_actions: list[tuple[QAction, str]] = []
        # Phase F-1 (B-1): keep a strong ref to the disk-scan worker
        # so it doesn't get GC'd mid-flight; ``shutdown()`` clears it
        # after a graceful interrupt + wait.
        self._disk_scan_worker: _compat._DiskScanWorker | None = None
        # Keep a strong reference to EVERY in-flight export.  A single
        # ``_export_worker`` slot loses older workers as soon as a second
        # export starts, allowing Qt to destroy a live QThread.
        self._export_workers: list[_compat._JobsExportWorker] = []
        self._export_worker: _compat._JobsExportWorker | None = None
        self._build_ui()
        # Register as an i18n listener so column headers, context menus,
        # and status labels auto-translate on language switch. Using a bound
        # method (not a lambda) lets closeEvent remove the listener by
        # identity without accumulating stale references.
        self._i18n_listener = self._on_language_changed
        i18n.add_listener(self._i18n_listener)

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(SPACE_M, SPACE_M, SPACE_M, SPACE_M)
        outer.setSpacing(SPACE_S)

        # ---- Toolbar ----
        bar = QHBoxLayout()
        bar.setSpacing(SPACE_S)

        clear_done_btn = tr_button("jobstab.clear_finished")
        clear_done_btn.clicked.connect(self._clear_finished)
        bar.addWidget(clear_done_btn)

        # Phase 37 audit fix: use setProperty("class", ...) instead
        # of setObjectName("flat") so the i18n registry's objectName
        # key isn't clobbered (QSS still styles the button via the
        # class property).
        clear_all_btn = tr_button("jobstab.clear_all")
        clear_all_btn.setProperty("class", "flat")
        clear_all_btn.clicked.connect(self._clear_all)
        bar.addWidget(clear_all_btn)

        # Audit 2026-09-03 (user-reported): "Clear all" used to be a
        # no-op across restarts because the disk scan re-populates
        # every job from ``manifests/matches.jsonl``. Add a
        # Show-Hidden toggle (checkable button) that lets the
        # operator peek at jobs they've hidden via `` Clear all
        # so far and a "Delete permanently" button that wipes the
        # on-disk data after a confirmation dialog. The hidden
        # jid list is persisted in QSettings under
        # ``QS_KEY_HIDDEN_JOB_IDS`` (audit bug-fix to satisfy
        # QSettings's strict typing — must be ``list[str]`` not
        # ``set[str]``).
        from PySide6.QtCore import QSettings as _QSettings

        from ..constants import APP_AUTHOR as _AA
        from ..constants import APP_NAME as _AN
        from ..constants import (
            QS_KEY_SHOW_HIDDEN_JOBS as _QS_SHOW_HIDDEN,
        )

        self._qsettings = _QSettings(_AA, _AN)
        self._hidden_jids: set[str] = self._load_hidden_jids()
        # The "show hidden" preference survives restarts so the
        # operator doesn't have to re-enable it after every restart.
        try:
            self._show_hidden: bool = bool(int(self._qsettings.value(_QS_SHOW_HIDDEN, "0") or "0"))
        except Exception:
            self._show_hidden = False

        self._show_hidden_btn = tr_button("jobstab.show_hidden")
        self._show_hidden_btn.setCheckable(True)
        self._show_hidden_btn.setChecked(self._show_hidden)
        self._show_hidden_btn.setProperty("class", "flat")
        self._show_hidden_btn.toggled.connect(self._on_show_hidden_toggled)
        bar.addWidget(self._show_hidden_btn)

        delete_perm_btn = tr_button("jobstab.delete_permanently")
        delete_perm_btn.setProperty("class", "flat")
        delete_perm_btn.clicked.connect(self._delete_permanently)
        bar.addWidget(delete_perm_btn)

        bar.addStretch(1)
        self._count_label = tr_label("jobstab.no_jobs")
        self._count_label.setObjectName("metric")
        bar.addWidget(self._count_label)

        outer.addLayout(bar)

        # ---- Table ----
        self._table = QTableWidget(0, 7)
        # Column headers use i18n keys so they translate on language switch.
        self._table.setHorizontalHeaderLabels(
            [
                i18n._tr("jobstab.col.id"),
                i18n._tr("jobstab.col.pdf"),
                i18n._tr("jobstab.col.status"),
                i18n._tr("jobstab.col.progress"),
                i18n._tr("jobstab.col.rows"),
                i18n._tr("jobstab.col.elapsed"),
                i18n._tr("jobstab.col.out"),
            ]
        )
        # Configure selection / behaviour
        self._table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self._table.setSelectionMode(QAbstractItemView.SingleSelection)
        self._table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self._table.setAlternatingRowColors(True)
        self._table.setSortingEnabled(False)
        self._table.setShowGrid(False)
        # Resize columns to fit content
        header = self._table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.Stretch)
        header.setSectionResizeMode(2, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(3, QHeaderView.Fixed)
        self._table.setColumnWidth(3, 180)
        header.setSectionResizeMode(4, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(5, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(6, QHeaderView.Stretch)
        self._table.verticalHeader().setVisible(False)
        self._table.verticalHeader().setDefaultSectionSize(26)
        # Progress column custom delegate
        self._progress_delegate = _ProgressCellDelegate(self._table)
        self._table.setItemDelegateForColumn(3, self._progress_delegate)
        # Context menu
        self._table.setContextMenuPolicy(Qt.CustomContextMenu)
        self._table.customContextMenuRequested.connect(self._show_context_menu)
        self._table.doubleClicked.connect(self._on_row_double_clicked)
        outer.addWidget(self._table, 1)

        # ---- Status row ----
        status_row = QHBoxLayout()
        self._summary = tr_label("jobstab.no_jobs")
        self._summary.setObjectName("metricLabel")
        status_row.addWidget(self._summary, 1)
        outer.addLayout(status_row)

    def add_or_update_job(self, job: JobRecord) -> None:
        """Insert or update a job record in the table.

        Phase F-2 (M-12): ordering matters here. ``_refresh_row`` evicts
        the oldest entry from both ``_jobs`` and the table when the
        MAX_JOBS cap is hit. We add to ``_jobs`` AFTER ``_refresh_row``
        trims so the eviction pop and the new insert land at the same
        length, preserving the ``len(_jobs) == rowCount()`` invariant.
        """
        self._refresh_row(job)
        self._jobs[job.job_id] = job
        self._update_summary()
        self._trim_old_jobs()

    def remove_job(self, job_id: str) -> None:
        """Remove a job row from the table.

        audit 2026-07-31: used by the batch flow to promote a
        placeholder row to the real job id (the placeholder id never
        matched the Run tab's generated id).

        audit 2026-10-22 (defect 3): the method only dropped the
        ``_jobs`` entry — the TABLE row stayed behind, so after a
        batch run the table showed 2N rows (N ``queued`` placeholders
        + N real jobs). The leftover row was a ghost: its status was
        ``queued`` so "Clear finished" could not remove it, and its
        context menu refused to open (``_selected_job`` looks the id
        up in ``_jobs`` and got ``None``). Remove the table row too,
        so the ``len(_jobs) == rowCount()`` invariant holds.
        """
        if job_id not in self._jobs:
            return
        del self._jobs[job_id]
        # The row index must be looked up in the TABLE (not derived
        # from the ``_jobs`` dict position) — the two orders are not
        # guaranteed to match.
        row = self._find_row(job_id)
        if row >= 0:
            self._table.removeRow(row)
        self._update_summary()

    def update_progress(self, job_id: str, current: int, total: int, msg: str) -> None:
        # Audit 2026-09-03 (user-reported zhang2014 follow-up): the
        # historical ``if job_id not in self._jobs: return`` made
        # the JobsTab invisible to ANY run that completed between
        # two consecutive GUI restarts. If the operator started a
        # job AFTER the GUI booted and BEFORE any disk-scan re-run,
        # ``mark_done / mark_failed / mark_cancelled / update_progress``
        # would all no-op because the in-memory ``_jobs`` dict
        # didn't yet contain the entry. The pipeline.log showed
        # "Job ... finished with 0 rows" (INFO) but the operator
        # saw an empty Jobs tab + empty Results tab.
        #
        # Fix: create a placeholder JobRecord on the fly when the
        # job_id is unknown so the operator can SEE the run in the
        # Jobs tab immediately. pdf_path / output_dir are best-effort
        # — empty when we can't derive them; the user can still
        # open the work/ directory via the on-disk link in the
        # JobsTab toolbar to find the actual outputs.
        if job_id not in self._jobs:
            self._jobs[job_id] = JobRecord(
                job_id=job_id,
                pdf_path="",
                output_dir="",
                status=STATUS_RUNNING,
                started_at=time.time(),
                finished_at=0.0,
                rows=[],
            )
        job = self._jobs[job_id]
        job.progress_current = current
        job.progress_total = total
        job.progress_msg = msg
        self._refresh_row(job)
        # audit 2026-10-22 (defect 9): every other state transition
        # (``add_or_update_job`` / ``mark_done`` / ``mark_failed`` /
        # ``mark_cancelled`` / ``_remove_job``) refreshes the summary
        # counters — ``update_progress`` did not, so a RUNNING job was
        # invisible in the "N jobs" label (it showed 0 while the table
        # already had a row).
        self._update_summary()

    def mark_done(self, job_id: str, rows: list[dict[str, Any]]) -> None:
        # See ``update_progress`` for the rationale behind creating
        # a placeholder JobRecord when the id is unknown.
        if job_id not in self._jobs:
            self._jobs[job_id] = JobRecord(
                job_id=job_id,
                pdf_path="",
                output_dir="",
                status=STATUS_DONE,
                started_at=time.time(),
                finished_at=time.time(),
                rows=list(rows),
            )
            # Audit 2026-09-03 22:16 zhang2014: log so the operator
            # can see in the GUI log that the placeholder was created
            # and the job is now in the table.
            try:
                import logging as _lg

                _lg.getLogger("rlpe.gui.jobs_tab").info(
                    "mark_done: created placeholder for unknown id %s (rows=%d)",
                    job_id,
                    len(rows),
                )
            except Exception:
                pass
        job = self._jobs[job_id]
        job.status = STATUS_DONE
        job.rows = rows
        job.progress_current = job.progress_total
        job.finished_at = time.time()
        self._refresh_row(job)
        self._update_summary()
        # Phase 56 audit: trim after terminal state transition
        self._trim_old_jobs()

    def mark_failed(self, job_id: str, error: str) -> None:
        # See ``update_progress`` for the rationale behind creating
        # a placeholder JobRecord when the id is unknown.
        if job_id not in self._jobs:
            self._jobs[job_id] = JobRecord(
                job_id=job_id,
                pdf_path="",
                output_dir="",
                status=STATUS_FAILED,
                started_at=time.time(),
                finished_at=time.time(),
                error=error,
            )
        job = self._jobs[job_id]
        job.status = STATUS_FAILED
        job.error = error
        job.finished_at = time.time()
        self._refresh_row(job)
        self._update_summary()
        # Phase 56 audit: trim after terminal state transition
        self._trim_old_jobs()

    def mark_cancelled(self, job_id: str) -> None:
        # See ``update_progress`` for the rationale behind creating
        # a placeholder JobRecord when the id is unknown.
        if job_id not in self._jobs:
            self._jobs[job_id] = JobRecord(
                job_id=job_id,
                pdf_path="",
                output_dir="",
                status=STATUS_CANCELLED,
                started_at=time.time(),
                finished_at=time.time(),
            )
        job = self._jobs[job_id]
        job.status = STATUS_CANCELLED
        job.finished_at = time.time()
        self._refresh_row(job)
        self._update_summary()
        # Phase 56 audit: trim after terminal state transition
        self._trim_old_jobs()

    def _find_row(self, job_id: str) -> int:
        for r in range(self._table.rowCount()):
            item = self._table.item(r, 0)
            if item and item.text() == job_id:
                return r
        return -1

    def _refresh_row(self, job: JobRecord) -> None:
        row = self._find_row(job.job_id)
        if row < 0:
            # Phase F-2 (M-12): both _jobs (MAX_JOBS=500) and the table
            # (MAX_RECENT_JOBS_IN_LIST=200) must stay in sync.
            #
            # Evict oldest entries as a PAIR (one dict pop + one table
            # removeRow) so the two structures never drift apart.
            # This loop runs at most once per insert in steady state
            # (the second condition only triggers during the gap between
            # when the dict hits 500 and the table catches up to 200).
            while len(self._jobs) >= MAX_JOBS or (
                self._table.rowCount() >= MAX_RECENT_JOBS_IN_LIST
            ):
                self._jobs.popitem(last=False)
                self._table.removeRow(0)
            row = self._table.rowCount()
            self._table.insertRow(row)

        # Column 0: Job ID (monospace)
        item_id = QTableWidgetItem(job.job_id)
        item_id.setData(Qt.UserRole, job.job_id)
        font = item_id.font()
        font.setFamily("JetBrains Mono, Cascadia Code, Menlo, Consolas, monospace")
        item_id.setFont(font)
        self._table.setItem(row, 0, item_id)

        # Column 1: PDF (short path tooltip). Hold a local reference to
        # the QTableWidgetItem instead of re-fetching from the model —
        # row indices can shift if cap evicts during a later insert.
        pdf_item = QTableWidgetItem(short_path(Path(job.pdf_path), 50))
        pdf_item.setToolTip(job.pdf_path)
        self._table.setItem(row, 1, pdf_item)

        # Column 2: Status (coloured via QSS objectName)
        status_item = QTableWidgetItem(job.status)
        status_item.setData(Qt.UserRole, job.status)
        # Map status → objectName for QSS colour (see styles.py).
        object_name_map = {
            STATUS_QUEUED: "statusQueued",
            STATUS_RUNNING: "statusRunning",
            STATUS_DONE: "statusDone",
            STATUS_FAILED: "statusFailed",
            STATUS_CANCELLED: "statusCancelled",
        }
        status_item.setTextAlignment(Qt.AlignCenter)
        # Use a font weight + role for visual hierarchy
        font = status_item.font()
        font.setBold(True)
        status_item.setFont(font)
        status_item.setData(Qt.AccessibleTextRole, job.status)
        self._table.setItem(row, 2, status_item)

        # Column 3: Progress (via custom delegate)
        progress_item = QTableWidgetItem()
        progress_item.setData(Qt.UserRole, job.progress_total)  # max
        progress_item.setData(Qt.UserRole + 1, job.progress_current)  # value
        progress_item.setToolTip(job.progress_msg)
        self._table.setItem(row, 3, progress_item)

        # Column 4: Rows
        rows_item = QTableWidgetItem(fmt_count(len(job.rows)))
        rows_item.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self._table.setItem(row, 4, rows_item)

        # Column 5: Elapsed
        elapsed_item = QTableWidgetItem(fmt_duration(job.elapsed))
        elapsed_item.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self._table.setItem(row, 5, elapsed_item)

        # Column 6: Output (short path tooltip)
        out_item = QTableWidgetItem(short_path(Path(job.output_dir), 50))
        out_item.setToolTip(job.output_dir)
        self._table.setItem(row, 6, out_item)

        # Apply status row colour via QSS — set background colour
        # via a per-cell role object name. We use setData with
        # Qt.AccessibleDescriptionRole + a small CSS hack: each
        # status column gets the matching QSS objectName set via
        # QTreeWidget.setObjectName — but QTableWidgetItem has no
        # setObjectName; instead we set the item background colour.
        # Phase F-3 NIT: ``bg_map`` is now the module-level
        # ``_STATUS_BG_COLORS`` constant (QColor imported at module
        # scope), so we don't re-import on every row refresh.
        bg_map = _STATUS_BG_COLORS
        if job.status in bg_map:
            for col in range(self._table.columnCount()):
                it = self._table.item(row, col)
                if it is not None:
                    it.setBackground(bg_map[job.status])

    def _update_summary(self) -> None:
        total = len(self._jobs)
        running = sum(1 for j in self._jobs.values() if j.status == STATUS_RUNNING)
        done = sum(1 for j in self._jobs.values() if j.status == STATUS_DONE)
        failed = sum(1 for j in self._jobs.values() if j.status == STATUS_FAILED)
        self._count_label.setText(
            i18n._tr("jobstab.summary.count_label").format(
                total=total,
                running=running,
                done=done,
                failed=failed,
            )
        )
        self._summary.setText(
            i18n._tr("jobstab.summary.count").format(
                total=total,
                running=running,
                done=done,
                failed=failed,
            )
        )

    def _trim_old_jobs(self) -> None:
        """Cap the table at MAX_RECENT_JOBS_IN_LIST rows (safety net).

        Phase F-2 (M-12): _jobs dict trimming is handled exclusively in
        _refresh_row (before insert) so the two stay in sync.
        _trim_old_jobs is only called after terminal state transitions
        (done/failed/cancelled) as a safety net — it only removes table
        rows; _jobs is already correct.
        """
        while self._table.rowCount() > MAX_RECENT_JOBS_IN_LIST:
            self._table.removeRow(0)

    def get_job(self, job_id: str) -> JobRecord | None:
        """Return the JobRecord for ``job_id``, or None if not found."""
        return self._jobs.get(job_id)

    def _selected_job(self) -> JobRecord | None:
        rows = self._table.selectionModel().selectedRows()
        if not rows:
            return None
        item = self._table.item(rows[0].row(), 0)
        if not item:
            return None
        return self._jobs.get(item.text())

    def _refresh_texts(self) -> None:
        """Re-apply column headers and context-menu actions after language switch."""
        headers = [
            i18n._tr("jobstab.col.id"),
            i18n._tr("jobstab.col.pdf"),
            i18n._tr("jobstab.col.status"),
            i18n._tr("jobstab.col.progress"),
            i18n._tr("jobstab.col.rows"),
            i18n._tr("jobstab.col.elapsed"),
            i18n._tr("jobstab.col.out"),
        ]
        for i, h in enumerate(headers):
            item = self._table.horizontalHeaderItem(i)
            if item is not None:
                item.setText(h)
            else:
                # Phase 56 audit fix: horizontalHeaderItem() can return None
                # after setHorizontalHeaderLabels(). Use the header view
                # model directly to refresh header text safely.
                self._table.horizontalHeader().model().setHeaderData(
                    i,
                    Qt.Horizontal,
                    h,
                    Qt.DisplayRole,
                )
        # Translate any active context menu actions (QAction isn't
        # a QWidget so the i18n registry's allWidgets() loop misses
        # them — we update them here explicitly). GUI-llm fix: just clear
        # the stale list; _show_context_menu rebuilds it fresh.
        ctx_actions = getattr(self, "_ctx_actions", None)
        if ctx_actions:
            ctx_actions.clear()

    def _on_language_changed(self, _lang: str) -> None:
        """Rebuild UI texts on language switch (i18n listener)."""
        self._refresh_texts()

    def _remove_i18n_listener(self) -> None:
        """Remove our i18n listener when the widget is destroyed."""
        listener = getattr(self, "_i18n_listener", None)
        if listener is not None:
            try:
                i18n.remove_listener(listener)
            except Exception:
                pass
