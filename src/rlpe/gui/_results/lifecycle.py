"""Lifecycle behavior for ResultsTab."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QSplitter,
    QTableWidget,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from .. import i18n
from ..constants import (
    INPUT_WIDTH_LONG,
    RESULT_COLUMNS,
)
from ..i18n_widgets import tr_button, tr_combobox, tr_label
from ..image_preview import ImagePreviewWidget
from ..styles import SPACE_M, SPACE_S
from ..thread_lifecycle import detach_thread, wait_for_thread
from ..utils import get_gui_logger
from .helpers import (
    _CONFIDENCE_COL_INDEX,
)


class _ResultsLifecycleMixin:
    if TYPE_CHECKING:
        _do_refresh_view: Any
        _export_csv: Any
        _export_dwca: Any
        _export_json: Any
        _export_xlsx: Any
        _flip_image_verified: Any
        _on_preview_bbox_clicked: Any
        _on_row_selected: Any
        _refresh_filter_options: Any
        _refresh_view: Any

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)  # type: ignore[call-arg]
        self._log = get_gui_logger()
        self._all_rows: list[dict[str, Any]] = []
        self._filtered_rows: list[dict[str, Any]] = []
        # M-6: stable key → index mapping for live-row lookup in
        # _on_row_selected. Built in load_job / append_rows / clear.
        self._row_lookup: dict[tuple, int] = {}
        self._current_job_id: str | None = None
        self._current_job_dir: str | None = None
        # M-14: debounce timer so search / filter changes don't rebuild
        # the full table on every keystroke / every selection change.
        self._view_rebuild_timer = QTimer()
        self._view_rebuild_timer.setSingleShot(True)
        self._view_rebuild_timer.setInterval(200)
        self._view_rebuild_timer.timeout.connect(self._do_refresh_view)
        self._build_ui()
        # headers + filter labels + count label auto-translate on
        # language switch (was: MainWindow had to manually walk every
        # tab and call _refresh_texts, which it didn't).
        # closeEvent can remove the listener by identity.
        self._i18n_listener = self._on_language_changed
        i18n.add_listener(self._i18n_listener)
        # audit 2026-10-22 (defect 2): Qt does NOT dispatch a close
        # event to CHILD widgets when the parent window closes, so
        # ``ResultsTab.closeEvent`` — and therefore ``shutdown()`` —
        # never ran on the real "close the GUI" path. The export /
        # flip QThreads were then reaped by the interpreter while
        # still running → "QThread: Destroyed while thread is still
        # running" → abort (0xC0000409 / exit code
        # -1073740791). ``MainWindow.closeEvent`` now calls
        # ``self._results_tab.shutdown()`` explicitly, and this
        # ``aboutToQuit`` connection is the belt-and-braces safety net
        # for the case where it does not.
        self._app = QApplication.instance()
        if self._app is not None:
            try:
                self._app.aboutToQuit.connect(self.shutdown)
            except Exception:
                self._app = None

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(SPACE_M, SPACE_M, SPACE_M, SPACE_M)
        outer.setSpacing(SPACE_S)

        # ---- Header ----
        header = QHBoxLayout()
        header.setSpacing(SPACE_S)

        self._title = tr_label("restab.no_job")
        self._title.setObjectName("sectionTitle")
        header.addWidget(self._title, 1)

        header.addWidget(tr_label("restab.search.label"))
        self._search_edit = QLineEdit()
        self._search_edit.setObjectName("restab.search.placeholder")
        i18n.register_widget_text(
            "restab.search.placeholder", "placeholderText", "restab.search.placeholder"
        )
        self._search_edit.setPlaceholderText(i18n._tr("restab.search.placeholder"))
        self._search_edit.setMaximumWidth(INPUT_WIDTH_LONG + 80)  # was 360, +80 for CN text
        self._search_edit.textChanged.connect(self._refresh_view)
        header.addWidget(self._search_edit)

        outer.addLayout(header)

        # ---- Filter row ----
        # Filter combos store sentinel userData ("__ALL__", "__ANY__", etc.)
        # so filter logic compares against the sentinel, not translated text.
        filter_row = QHBoxLayout()
        filter_row.setSpacing(SPACE_S)

        self._species_filter = tr_combobox(
            "restab.filter.species",
            min_width=160,
        )
        self._species_filter.addItem(i18n._tr("restab.filter.all"), userData="__ALL__")
        self._species_filter.setCurrentIndex(0)
        self._species_filter.currentIndexChanged.connect(self._refresh_view)
        filter_row.addWidget(tr_label("restab.filter.species"))
        filter_row.addWidget(self._species_filter)

        self._family_filter = tr_combobox(
            "restab.filter.family",
            min_width=160,
        )
        self._family_filter.addItem(i18n._tr("restab.filter.all"), userData="__ALL__")
        self._family_filter.setCurrentIndex(0)
        self._family_filter.currentIndexChanged.connect(self._refresh_view)
        filter_row.addWidget(tr_label("restab.filter.family"))
        filter_row.addWidget(self._family_filter)

        self._has_pbdb = tr_combobox(
            "restab.filter.has_pbdb",
            min_width=110,
        )
        self._has_pbdb.addItem(i18n._tr("restab.filter.any"), userData="__ANY__")
        self._has_pbdb.addItem(i18n._tr("restab.filter.yes"), userData="yes")
        self._has_pbdb.addItem(i18n._tr("restab.filter.no"), userData="no")
        self._has_pbdb.setCurrentIndex(0)
        self._has_pbdb.currentIndexChanged.connect(self._refresh_view)
        filter_row.addWidget(tr_label("restab.filter.has_pbdb"))
        filter_row.addWidget(self._has_pbdb)

        filter_row.addStretch(1)

        self._count_label = tr_label("restab.count")  # default text comes from i18n
        self._count_label.setObjectName("metric")
        filter_row.addWidget(self._count_label)

        outer.addLayout(filter_row)

        # ---- Splitter: table on top, image+detail on bottom ----
        splitter = QSplitter(Qt.Vertical)
        splitter.setChildrenCollapsible(False)
        outer.addWidget(splitter, 1)

        # ---- Top: results table ----
        self._table = QTableWidget(0, len(RESULT_COLUMNS))
        # Before this fix, headers showed the hardcoded English label
        # ("Species (Latin)", "Panel ID", etc.) regardless of locale
        # because ``c.label`` is a constant in ``constants.py``.
        # Translation only happened later via _refresh_texts(), but
        # that's triggered by i18n.add_listener — first-paint users
        # saw English even with zh_CN as their preferred language.
        self._table.setHorizontalHeaderLabels(
            [i18n._tr(f"restab.col.{c.key}") for c in RESULT_COLUMNS]
        )
        # The confidence cell carries a PERCENTAGE (audit 2026-10-22,
        # defect 11) — state the unit in the header tooltip.
        self._apply_confidence_header_tooltip()
        self._table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self._table.setSelectionMode(QAbstractItemView.SingleSelection)
        self._table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self._table.setAlternatingRowColors(True)
        self._table.setShowGrid(False)
        self._table.verticalHeader().setVisible(False)
        self._table.verticalHeader().setDefaultSectionSize(22)
        header_view = self._table.horizontalHeader()
        for i, col in enumerate(RESULT_COLUMNS):
            header_view.setSectionResizeMode(i, QHeaderView.Interactive)
            self._table.setColumnWidth(i, col.width)
        self._table.itemSelectionChanged.connect(self._on_row_selected)
        splitter.addWidget(self._table)

        # ---- Bottom: detail panel (image + caption + PBDB) ----
        # Horizontal splitter: image on the left, detail text on the right.
        # Added directly to the outer vertical splitter (not wrapped in
        # another layout) so it receives the full width.
        self._preview = ImagePreviewWidget()
        # audit 2026-10-14 (GUI-F3): wire up the bbox click signal. The
        # signal was emitted by ImagePreviewWidget on every bbox click
        # but had zero receivers — clicking an overlay did nothing.
        # ``set_bboxes([row])`` stores the whole row dict as the item's
        # data(0), so the clicked dict carries the same
        # (paper_id, figure_id, panel_path) triple ``_row_lookup`` is
        # keyed on; the receiver scrolls to and selects the matching
        # row (which re-renders the detail pane via _on_row_selected).
        self._preview.bbox_clicked.connect(self._on_preview_bbox_clicked)
        right_panel = QWidget()
        right_panel.setMinimumWidth(500)
        right_layout = QVBoxLayout(right_panel)
        right_layout.setContentsMargins(SPACE_M, 0, 0, 0)
        right_layout.setSpacing(SPACE_S)

        right_layout.addWidget(tr_label("restab.detail.title"))
        self._detail_browser = QTextBrowser()
        self._detail_browser.setOpenExternalLinks(False)
        right_layout.addWidget(self._detail_browser, 1)

        bottom_splitter = QSplitter(Qt.Horizontal)
        bottom_splitter.setChildrenCollapsible(False)
        bottom_splitter.addWidget(self._preview)
        bottom_splitter.addWidget(right_panel)
        # Phase 64: image:detail ~30:70 (still user-draggable).
        # Fix (Phase audit 2026-07-25): detail pane was collapsing when
        # clicked because setSizes was called before the window was shown,
        # giving Qt wrong base geometry. Also right_panel had no min-width
        # so the splitter could squeeze it to ~0. Use only stretch factors
        # here (no setSizes) and let right_panel.setMinimumWidth guard
        # the collapse threshold.
        bottom_splitter.setStretchFactor(0, 3)
        bottom_splitter.setStretchFactor(1, 7)
        splitter.addWidget(bottom_splitter)

        # Phase 64 (round 2): the table-on-top splitter was given
        # setSizes([600, 300]) which makes the detail bottom pane
        # only 1/3 of vertical space (~358px on a 1000px window).
        # Detail content (species + metadata + caption + evidence +
        # geology + PBDB + sample IDs) needs ~600-800px vertical to
        # be readable. Flip to 40:60 (table:detail) and add stretch
        # so when the user drags the splitter the detail grows.
        splitter.setStretchFactor(0, 4)
        splitter.setStretchFactor(1, 6)
        splitter.setSizes([400, 600])

        # ---- Footer: export buttons ----
        footer = QHBoxLayout()
        footer.setSpacing(SPACE_S)

        # language switch. Use ``setProperty("class", ...)`` rather
        # than ``setObjectName`` for the primary button so the
        # i18n registry's objectName key isn't clobbered.
        # Audit 2026-08-19 (Phase 5A, M-15): keep references to the
        # export buttons on the instance so the export worker can
        # disable / re-enable them while the IO is in flight. Without
        # these references the buttons were local-only, which made
        # double-click protection impossible.
        self._btn_export_xlsx = tr_button("restab.export.xlsx")
        self._btn_export_xlsx.setProperty("class", "primary")
        self._btn_export_xlsx.clicked.connect(self._export_xlsx)
        footer.addWidget(self._btn_export_xlsx)

        self._btn_export_json = tr_button("restab.export.json")
        self._btn_export_json.clicked.connect(self._export_json)
        footer.addWidget(self._btn_export_json)

        self._btn_export_csv = tr_button("restab.export.csv")
        self._btn_export_csv.clicked.connect(self._export_csv)
        footer.addWidget(self._btn_export_csv)

        self._btn_export_dwca = tr_button("restab.export.dwca")
        self._btn_export_dwca.clicked.connect(self._export_dwca)
        footer.addWidget(self._btn_export_dwca)

        # audit 2026-08-17 (GUI-A4): "Mark verified" / "Mark
        # unverified" buttons. POST the (paper_id, figure_id,
        # panel_path) triple to /review/correction so the operator
        # can flip image_verified without leaving the desktop app.
        # The button label and accessibility tooltip refresh on
        # language switch via the standard i18n widget registry.
        self._mark_verified_btn = tr_button("restab.detail.mark_verified")
        self._mark_verified_btn.setObjectName("restab.detail.mark_verified")
        self._mark_verified_btn.setProperty(
            "class",
            "primary",
        )
        self._mark_verified_btn.clicked.connect(
            lambda: self._flip_image_verified(True),
        )
        footer.addWidget(self._mark_verified_btn)

        self._mark_unverified_btn = tr_button("restab.detail.mark_unverified")
        self._mark_unverified_btn.setObjectName("restab.detail.mark_unverified")
        self._mark_unverified_btn.clicked.connect(
            lambda: self._flip_image_verified(False),
        )
        footer.addWidget(self._mark_unverified_btn)

        footer.addStretch(1)

        self._status = QLabel("")
        self._status.setObjectName("metricLabel")
        footer.addWidget(self._status)

        outer.addLayout(footer)

    def _reset_detail_pane(self) -> None:
        """Clear the preview image and detail browser (not the title).

        M-15 fix: called from ``load_job`` so the operator never sees
        the previous job's detail HTML after loading a new job.
        """
        self._preview.clear()
        self._detail_browser.clear()

    def load_job(
        self, job_id: str, rows: list[dict[str, Any]], output_dir: str | None = None
    ) -> None:
        """Replace the current results with a new job's rows."""
        # M-15: clear the detail pane FIRST so an empty-job load never
        # shows the previous job's HTML while the table is rebuilding.
        self._reset_detail_pane()
        # Phase 56 audit: reset search and filters so stale state doesn't leak
        self._search_edit.blockSignals(True)
        self._search_edit.clear()
        self._search_edit.blockSignals(False)
        self._species_filter.blockSignals(True)
        self._species_filter.setCurrentIndex(0)
        self._species_filter.blockSignals(False)
        self._family_filter.blockSignals(True)
        self._family_filter.setCurrentIndex(0)
        self._family_filter.blockSignals(False)
        # Phase 56 extended: also reset _has_pbdb filter (was missing)
        self._has_pbdb.blockSignals(True)
        self._has_pbdb.setCurrentIndex(0)
        self._has_pbdb.blockSignals(False)
        self._current_job_id = job_id
        self._current_job_dir = output_dir
        self._all_rows = list(rows)
        # audit 2026-08-17 (GUI-A7): use i18n key restab.done with
        # {id} / {rows} placeholders so the title localises on
        # language switch. Previously the English literal was
        # always shown.
        self._title.setText(
            i18n._tr("restab.done", "Job {id}  ·  {rows} rows").format(
                id=job_id, rows=f"{len(self._all_rows):,}"
            )
        )
        self._refresh_filter_options()
        self._do_refresh_view()

    def append_rows(self, rows: list[dict[str, Any]], job_id: str | None = None) -> None:
        """Stream-add rows from a running job (live update).

        Phase 56 audit: job_id guard prevents rows from a stale job
        accumulating under a new job's ID.
        """
        if job_id is not None and job_id != self._current_job_id:
            self._log.warning(
                "append_rows called for different job_id %s (current %s), ignoring",
                job_id,
                self._current_job_id,
            )
            return
        self._all_rows.extend(rows)
        # audit 2026-08-17 (GUI-A7): use the i18n key restab.live so
        # the live-update title localises.
        self._title.setText(
            i18n._tr("restab.live", "Job {id}  ·  {rows} rows (live)").format(
                id=self._current_job_id or "?",
                rows=f"{len(self._all_rows):,}",
            )
        )
        self._refresh_filter_options()
        self._do_refresh_view()

    def _apply_confidence_header_tooltip(self) -> None:
        """State the confidence unit in the column-header tooltip.

        audit 2026-10-22 (defect 11): the table renders the pipeline
        confidence (0..1) as a PERCENTAGE so it matches the detail
        pane. Without a hint the "85%" cell looks like it could be an
        out-of-range 0..1 score, so the unit is spelled out in the
        tooltip. The tooltip is translated, so it is re-applied on
        every language switch.
        """
        item = self._table.horizontalHeaderItem(_CONFIDENCE_COL_INDEX)
        if item is None:
            return
        item.setToolTip(
            i18n._tr(
                "restab.col.confidence_pct",
                "Pipeline confidence, 0-100% (higher is better)",
            )
        )

    def _refresh_texts(self) -> None:
        """Re-translate column headers + filter labels."""
        for i, col in enumerate(RESULT_COLUMNS):
            item = self._table.horizontalHeaderItem(i)
            if item is not None:
                item.setText(i18n._tr(f"restab.col.{col.key}"))
        self._apply_confidence_header_tooltip()
        # "all"/"any" labels. We update only the *displayed text*
        # at the existing index rather than clearing + rebuilding,
        # which would lose the per-species / per-family items.
        for combo, key, sentinel in (
            (self._species_filter, "restab.filter.all", "__ALL__"),
            (self._family_filter, "restab.filter.all", "__ALL__"),
        ):
            for i in range(combo.count()):
                if combo.itemData(i) == sentinel:
                    combo.setItemText(i, i18n._tr(key))
        # The PBDB dropdown is the ONLY one carrying the yes/no
        # items. audit 2026-10-22: the species / family items now
        # hold the raw taxon name as their userData, so the yes/no
        # branch must not be applied to them (a taxon literally
        # named "yes" would be renamed).
        for i in range(self._has_pbdb.count()):
            ud = self._has_pbdb.itemData(i)
            if ud == "__ANY__":
                self._has_pbdb.setItemText(i, i18n._tr("restab.filter.any"))
            elif ud == "yes":
                self._has_pbdb.setItemText(i, i18n._tr("restab.filter.yes"))
            elif ud == "no":
                self._has_pbdb.setItemText(i, i18n._tr("restab.filter.no"))
        # Phase 56 audit: refresh search placeholder on language switch
        self._search_edit.setPlaceholderText(i18n._tr("restab.search.placeholder"))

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

    def closeEvent(self, event) -> None:  # noqa: N802
        """Phase 56 audit: remove i18n listener on widget destruction.

        Audit 2026-08-20 (B-2): also call :meth:`shutdown` so any
        in-flight ``_compat._FlipVerifiedWorker`` / ``_compat._ExportWorker`` QThread
        gets a chance to exit before the Qt destructor walks the
        children list. Without this the GUI close path raised
        ``QThread: Destroyed while thread is still running`` (exit
        code 134) on every close after a mark-verified click or an
        export.

        audit 2026-10-22 (defect 2): drop the ``aboutToQuit``
        connection installed in ``__init__`` so a later application
        quit does not call back into a half-destroyed widget.
        """
        self.shutdown()
        self._remove_i18n_listener()
        self._disconnect_app_signal()
        super().closeEvent(event)  # type: ignore[misc]

    def _disconnect_app_signal(self) -> None:
        """Disconnect the ``aboutToQuit`` → ``shutdown`` connection."""
        app = getattr(self, "_app", None)
        if app is None:
            return
        try:
            app.aboutToQuit.disconnect(self.shutdown)
        except (RuntimeError, TypeError):
            pass
        self._app = None

    def shutdown(self) -> None:
        """Cancel and wait for any background workers to drain.

        Audit 2026-08-20 (B-2). Both the ``_compat._FlipVerifiedWorker`` and
        the ``_compat._ExportWorker`` are :class:`QThread` instances captured
        on ``self`` so the GC can't reap them mid-flight (PySide6
        footgun). They must be cancelled and ``wait()``ed for before
        the host widget is destroyed, otherwise Qt raises
        ``QThread: Destroyed while thread is still running`` and the
        process exits with code 134.

        For each worker we:

        1. No-op if the attribute is missing or ``None``.
        2. Skip if ``isRunning()`` is False (worker already finished).
        3. Flip the worker's ``_cancelled`` flag via ``cancel()`` so
           ``run()`` exits at the next checkpoint instead of being
           forcibly killed (``QThread.terminate()`` orphans
           subprocesses and is forbidden by the 2026-08-01 D20
           contract).
        4. ``wait(30000)`` with a finite timeout — a 30s cap matches
           the rest of the GUI shutdown paths. We swallow the
           ``RuntimeError`` that Qt raises if the QThread C++ object
           has already been deleted under us; that's a no-op race.
        5. Log a WARNING if ``wait`` timed out — the thread is then
           DETACHED from the widget tree and drained at process exit
           (a QThread destroyed while running aborts the process with
           0xC0000409, so it must outlive the widget teardown).
        6. Drop the reference (``self._flip_worker = None`` /
           ``self._export_worker = None``) so a subsequent start
           rebuilds a fresh worker rather than racing with the
           deleted one — **but only when the thread actually
           stopped**. audit 2026-10-22 (defect 2): dropping the
           reference of a STILL-RUNNING QThread lets the GC reap it
           → "QThread: Destroyed while thread is still running" →
           abort (0xC0000409). On a timeout the thread is detached
           instead, so a module-level reference keeps it alive until
           the process exits.

        The method is idempotent — repeated calls after the workers
        have already drained are a no-op.
        """
        for attr in ("_flip_worker", "_export_worker"):
            worker = getattr(self, attr, None)
            if worker is None:
                continue
            try:
                running = bool(worker.isRunning())
            except Exception:
                # QThread C++ object already deleted under us —
                # nothing we can wait on.
                setattr(self, attr, None)
                continue
            if not running:
                # Already finished. Drop the reference so the next
                # export / flip constructs a fresh worker.
                setattr(self, attr, None)
                continue
            try:
                worker.cancel()
            except Exception as exc:
                self._log.warning(
                    "ResultsTab.shutdown: cancel() raised on %s: %s",
                    attr,
                    exc,
                )
            try:
                finished = wait_for_thread(worker, 30000, label=attr)
            except RuntimeError:
                # Qt: "QThread: Destroyed while thread is still
                # running" — the C++ object is gone already. We can
                # only drop our reference and hope.
                setattr(self, attr, None)
                continue
            except Exception as exc:
                self._log.warning(
                    "ResultsTab.shutdown: wait() raised on %s: %s",
                    attr,
                    exc,
                )
                setattr(self, attr, None)
                continue
            if not finished:
                # 30s wasn't enough. We refuse to kill the thread
                # (D20 contract — it would orphan the subprocesses it
                # owns). Instead we DETACH it from the widget tree and
                # let :mod:`rlpe.gui.thread_lifecycle` drain it at
                # process exit: a QThread that is destroyed while
                # running aborts the process with 0xC0000409, so the
                # reference must outlive the widget tree.
                #
                # audit 2026-10-22 (defect 2): the reference must be
                # held somewhere that survives the widget teardown —
                # keeping it only on ``self`` is not enough, because
                # ``self`` is exactly what is being destroyed.
                self._log.warning(
                    "ResultsTab.shutdown: %s did not finish within 30s; "
                    "detaching it from the widget tree and draining it at "
                    "process exit",
                    attr,
                )
                detach_thread(worker, log=self._log, label=attr)
                setattr(self, attr, None)
                continue
            setattr(self, attr, None)

    def clear(self) -> None:
        self._all_rows = []
        self._filtered_rows = []
        self._current_job_id = None
        self._current_job_dir = None
        self._title.setText(i18n._tr("restab.no_job"))
        self._table.setRowCount(0)
        self._preview.clear()
        self._detail_browser.clear()
        # Format with {shown=0, total=0} so the empty-state shows
        # "0 / 0 rows" / "0 / 0 行" in the right language.
        self._count_label.setText(i18n._tr("restab.count").format(shown=0, total=0))

    def _set_status(self, text: str) -> None:
        self._status.setText(text)
