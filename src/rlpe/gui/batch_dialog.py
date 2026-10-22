"""Batch manager — queue and run multiple PDFs in serial.

The CLI has a ``--num-workers`` flag for parallel batch. The GUI
implements serial batch (one job at a time) because:
  * Parallel batch + Qt's signal/slot model + cv2/torch has
    measurable deadlock risk. We don't want to debug a GUI freeze
    the day before a demo.
  * Single-GPU machines (which is most radiolarian researchers)
    don't benefit much from parallel OCR anyway.
  * Serial batch is the safest UX: each job completes before
    the next starts, so per-job error handling is simple.

The batch dialog is launched from the main window's File menu.
It reuses the existing ``PipelineWorker`` (one job at a time) plus
the Jobs / Results tabs.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QAbstractItemView,
    QDialog,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QVBoxLayout,
    QWidget,
)

from . import i18n
from .constants import BATCH_DIALOG_DEFAULT_SIZE
from .i18n_widgets import tr_button, tr_checkbox, tr_groupbox, tr_label
from .outdir_probe import probe_output_dir_writable
from .styles import SPACE_M, SPACE_S
from .utils import file_size_human, get_gui_logger


class BatchDialog(QDialog):
    """Modal dialog for queuing multiple PDFs."""

    batch_started = Signal(list, dict)  # list[Path], settings
    # audit 2026-10-15: ``batch_closed`` was REMOVED — never emitted,
    # never connected. Close notifications already flow through
    # ``batch_started`` / the job signals that MainWindow watches.
    # Re-add it only together with a real receiver.

    def __init__(self, settings: dict[str, Any], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._log = get_gui_logger()
        self._settings = settings
        self._pdfs: list[Path] = []  # ordered list for UI display
        self._pdfs_set: set[Path] = set()  # Phase 56 audit: O(1) duplicate-check + remove
        self._build_ui()

    def _build_ui(self) -> None:
        # Phase 54 audit m5: window title was hardcoded English. Use
        # the i18n key batch.title so the title translates on
        # language switch.
        self.setWindowTitle(i18n._tr("batch.title"))
        self.resize(*BATCH_DIALOG_DEFAULT_SIZE)
        outer = QVBoxLayout(self)
        outer.setSpacing(SPACE_M)
        outer.setContentsMargins(SPACE_M, SPACE_M, SPACE_M, SPACE_M)

        # ---- File list ----
        # Phase 54 audit m5: group title was hardcoded English. Use
        # tr_groupbox("batch.files") so it translates on language
        # switch.
        files_group = tr_groupbox("batch.files")
        fg_layout = QVBoxLayout(files_group)
        fg_layout.setSpacing(SPACE_S)

        # File list + buttons
        list_row = QHBoxLayout()
        self._file_list = QListWidget()
        self._file_list.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self._file_list.setAlternatingRowColors(True)
        list_row.addWidget(self._file_list, 1)

        file_btns = QVBoxLayout()
        add_btn = tr_button("batch.add")
        add_btn.clicked.connect(self._on_add)
        file_btns.addWidget(add_btn)

        add_dir_btn = tr_button("batch.add_dir")
        add_dir_btn.clicked.connect(self._on_add_dir)
        file_btns.addWidget(add_dir_btn)

        file_btns.addSpacing(SPACE_S)

        remove_btn = tr_button("batch.remove")
        remove_btn.clicked.connect(self._on_remove)
        file_btns.addWidget(remove_btn)

        clear_btn = tr_button("batch.clear")
        clear_btn.clicked.connect(self._on_clear_all)
        file_btns.addWidget(clear_btn)

        file_btns.addStretch(1)
        list_row.addLayout(file_btns)
        fg_layout.addLayout(list_row)

        # Drag & drop support
        self._file_list.setAcceptDrops(True)
        self._file_list.viewport().setAcceptDrops(True)
        self._file_list.setDragDropMode(QAbstractItemView.DropOnly)
        self._file_list.dragEnterEvent = self._drag_enter  # type: ignore[assignment]
        self._file_list.dragMoveEvent = self._drag_enter  # type: ignore[assignment]
        self._file_list.dropEvent = self._drop_files  # type: ignore[assignment]

        outer.addWidget(files_group, 1)

        # ---- Options ----
        # Phase 54 audit m5: group title was hardcoded English. Use
        # tr_groupbox("batch.options") so it translates on language
        # switch.
        opts_group = tr_groupbox("batch.options")
        og = QFormLayout(opts_group)
        og.setHorizontalSpacing(SPACE_M)
        og.setVerticalSpacing(SPACE_S)

        self._out_dir_edit = QLineEdit(
            self._settings.get("last_export_dir", str(Path.home() / "rlpe_batch_out"))
        )
        # audit 2026-10-22: the line edit used to be added to the form
        # TWICE — once via ``addRow(label, edit)`` and once via
        # ``out_row.addWidget(edit)``. Qt moves a widget to the layout
        # that claims it last, so the "输出目录：" row ended up with an
        # empty field column while the input sat in the row below.
        # The edit is now added exactly once, as the field of the
        # labelled row.
        og.addRow(tr_label("batch.outdir"), self._out_dir_edit)

        out_row = QHBoxLayout()
        out_btn = tr_button("common.browse")
        out_btn.clicked.connect(self._on_pick_out)
        out_row.addWidget(out_btn)
        out_row.addStretch(1)
        og.addRow("", _wrap(out_row))

        self._stop_on_error = tr_checkbox("batch.stop_on_error")
        self._stop_on_error.setChecked(False)
        og.addRow("", self._stop_on_error)

        self._xlsx_at_end = tr_checkbox("batch.xlsx_at_end")
        self._xlsx_at_end.setChecked(True)
        og.addRow("", self._xlsx_at_end)

        outer.addWidget(opts_group)

        # ---- Bottom action bar ----
        bar = QHBoxLayout()
        bar.setSpacing(SPACE_S)

        self._count_label = tr_label("batch.count.zero")
        self._count_label.setObjectName("metric")
        bar.addWidget(self._count_label)

        bar.addStretch(1)

        cancel_btn = tr_button("batch.cancel")
        cancel_btn.clicked.connect(self.reject)
        bar.addWidget(cancel_btn)

        start_btn = tr_button("batch.start")
        # Phase 54 audit m5: setObjectName("primary") was clobbered by
        # tr_button which sets the object name to the i18n key. Use
        # setProperty("class", "primary") so the stylesheet can still
        # target the start button.
        start_btn.setProperty("class", "primary")
        start_btn.clicked.connect(self._on_start)
        bar.addWidget(start_btn)

        outer.addLayout(bar)

    # ------------------------------------------------------------------
    # Drag & drop
    # ------------------------------------------------------------------
    def _drag_enter(self, event) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
        else:
            event.ignore()

    def _drop_files(self, event) -> None:
        # audit 2026-10-22: the drop event was never accepted, so the
        # drag source received IgnoreAction and Windows showed the
        # "no drop" feedback (and played the refusal sound) even
        # though the PDFs were queued. ``dragEnterEvent`` already
        # called acceptProposedAction() — the drop must as well.
        for url in event.mimeData().urls():
            if url.isLocalFile():
                p = Path(url.toLocalFile())
                if p.is_file() and p.suffix.lower() == ".pdf":
                    self._add_pdf(p)
                elif p.is_dir():
                    for sub in sorted(p.glob("*.pdf")):
                        self._add_pdf(sub)
        event.acceptProposedAction()

    # ------------------------------------------------------------------
    # File management
    # ------------------------------------------------------------------
    def _add_pdf(self, path: Path) -> None:
        if not path.exists():
            # Phase 56 audit: log a warning so silent failures are traceable
            self._log.warning("Skipping non-existent PDF: %s", path)
            return
        if path in self._pdfs_set:  # Phase 56 audit: O(1) via set
            return
        self._pdfs.append(path)
        self._pdfs_set.add(path)
        item = QListWidgetItem(f"{path.name}  ·  {file_size_human(path)}")
        item.setData(Qt.UserRole, str(path))
        item.setToolTip(str(path))
        self._file_list.addItem(item)
        # Phase 56 audit: use i18n template (was bare English f-string)
        self._count_label.setText(i18n._tr("batch.count").format(n=len(self._pdfs)))

    def _on_add(self) -> None:
        last_dir = self._settings.get("last_pdf_dir", str(Path.home()))
        paths, _ = QFileDialog.getOpenFileNames(
            self,
            i18n._tr("batch.add.title"),
            last_dir,
            "PDF files (*.pdf)",
        )
        for p in paths:
            self._add_pdf(Path(p))
        # Phase 56 audit: persist last browsed directory
        if paths:
            self._settings["last_pdf_dir"] = str(Path(paths[0]).parent)

    def _on_add_dir(self) -> None:
        last_dir = self._settings.get("last_pdf_dir", str(Path.home()))
        path = QFileDialog.getExistingDirectory(
            self,
            i18n._tr("batch.add_dir.title"),
            last_dir,
        )
        if not path:
            return
        # Phase 56 audit: persist last browsed directory
        self._settings["last_pdf_dir"] = path
        for sub in sorted(Path(path).glob("*.pdf")):
            self._add_pdf(sub)

    def _on_remove(self) -> None:
        # Phase 56 audit: collect rows first, remove bottom-to-top to avoid
        # index shifting; also guard against None UserRole data.
        items = self._file_list.selectedItems()
        if not items:
            return
        rows = [self._file_list.row(item) for item in items]
        for row in sorted(rows, reverse=True):
            item = self._file_list.takeItem(row)
            if item is None:
                continue
            data = item.data(Qt.UserRole)
            if data is None:
                continue
            path = Path(data)
            self._pdfs_set.discard(path)
            if path in self._pdfs:
                self._pdfs.remove(path)
        self._count_label.setText(i18n._tr("batch.count").format(n=len(self._pdfs)))

    def _on_clear_all(self) -> None:
        """Clear all PDFs from the list and the output directory."""
        self._file_list.clear()
        self._pdfs.clear()
        self._pdfs_set.clear()  # Phase 56 audit: clear the set too
        self._count_label.setText(i18n._tr("batch.count").format(n=0))

    def _on_pick_out(self) -> None:
        path = QFileDialog.getExistingDirectory(
            self,
            i18n._tr("batch.outdir.title"),
            self._out_dir_edit.text() or str(Path.home()),
        )
        if path:
            self._out_dir_edit.setText(path)

    # ------------------------------------------------------------------
    # Start
    # ------------------------------------------------------------------
    def _on_start(self) -> None:
        if not self._pdfs:
            QMessageBox.information(
                self,
                i18n._tr("batch.title"),
                i18n._tr("batch.no_pdfs"),
            )
            return
        out_dir = self._out_dir_edit.text().strip()
        if not out_dir:
            QMessageBox.warning(
                self,
                i18n._tr("batch.no_outdir.title"),
                i18n._tr("batch.no_outdir.body"),
            )
            return
        # Phase 56 audit: verify out_dir is not an existing file
        if Path(out_dir).is_file():
            QMessageBox.warning(
                self,
                i18n._tr("batch.no_outdir.title"),
                i18n._tr("batch.no_outdir.body"),
            )
            return
        try:
            Path(out_dir).mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            QMessageBox.warning(
                self,
                i18n._tr("batch.no_outdir.title"),
                f"{i18n._tr('batch.no_outdir.body')}\n\n{type(exc).__name__}: {exc}",
            )
            return
        # Phase 55 audit m4 — verify the chosen directory is actually
        # writable BEFORE the batch starts. ``mkdir`` succeeds on a
        # read-only mount or a directory where the user lacks write
        # permission; the failure would surface only when the first
        # job tries to write a JSON, which is harder to recover from.
        # audit 2026-07-31: the probe moved to ``outdir_probe`` (pure
        # function, unit-testable without Qt). The old inline probe
        # used ``os.getpid()`` (never imported — NameError) and
        # ``out_dir / ...`` on a ``str`` (TypeError), crashing the
        # dialog before ``batch_started`` could emit.
        probe_err = probe_output_dir_writable(out_dir)
        if probe_err is not None:
            QMessageBox.warning(
                self,
                i18n._tr("batch.no_outdir.title"),
                i18n._tr("batch.outdir.not_writable").format(
                    path=out_dir,
                    error=probe_err,
                ),
            )
            return
        self._settings["last_export_dir"] = out_dir
        # Settings to pass to each PipelineWorker
        batch_settings = dict(self._settings)
        batch_settings["last_export_dir"] = out_dir
        batch_settings["_stop_on_error"] = self._stop_on_error.isChecked()
        batch_settings["_xlsx_at_end"] = self._xlsx_at_end.isChecked()
        self.batch_started.emit(list(self._pdfs), batch_settings)
        self.accept()


def _wrap(layout) -> QWidget:
    """Wrap a layout in a QWidget so it can be used as a form-row child."""
    w = QWidget()
    w.setLayout(layout)
    return w
