"""Form behavior for RunTab."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

from PySide6.QtCore import QRegularExpression, QUrl
from PySide6.QtGui import (
    QDesktopServices,
    QRegularExpressionValidator,
)
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QProgressBar,
    QScrollArea,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from .. import i18n
from ..constants import (
    BUTTON_MIN_HEIGHT,
    BUTTON_PRIMARY_HEIGHT,
    DEFAULT_GROBID_MAX_RETRIES,
    DEFAULT_GROBID_TIMEOUT,
    DEFAULT_GROBID_URL,
    DEFAULT_LLM_BACKEND,
    DEFAULT_LLM_PROMPT_LANG,
    DEFAULT_LLM_TIMEOUT,
    DEFAULT_OCR_BACKEND,
    DEFAULT_OCR_LANG,
    DEFAULT_PALEO_MAX_OCC,
    DEFAULT_RENDER_DPI,
    INPUT_WIDTH_LONG,
    INPUT_WIDTH_OCR_LANG,
    INPUT_WIDTH_PATH,
    INPUT_WIDTH_SHORT,
    RANGE_DPI,
    RANGE_GROBID_MAX_RETRIES,
    RANGE_GROBID_TIMEOUT,
    RANGE_LLM_BUDGET,
    RANGE_LLM_MAX_RETRIES,
    RANGE_LLM_OUTPUT_TOKENS,
    RANGE_LLM_TIMEOUT,
    RANGE_OD_CAPTION_WINDOW,
    RANGE_PALEO_OCC,
)
from ..i18n_widgets import (
    tr_button,
    tr_checkbox,
    tr_doublespinbox,
    tr_form_row,
    tr_groupbox,
    tr_label,
    tr_lineedit,
    tr_spinbox,
)
from ..styles import SPACE_L, SPACE_M, SPACE_S
from ..utils import get_gui_logger
from .helpers import _URL_RX


class _RunFormMixin:
    if TYPE_CHECKING:
        _on_cancel: Any
        _on_start: Any
        setStyleSheet: Any

    def __init__(self, settings: dict[str, Any], parent: QWidget | None = None) -> None:
        super().__init__(parent)  # type: ignore[call-arg]
        self._settings = settings
        self._log = get_gui_logger()
        self._worker: Any = None
        self._current_job_id: str | None = None
        # M-21: saved widget references for run-time input locking
        self._browse_pdf_btn: QWidget | None = None
        self._clear_pdf_btn: QWidget | None = None
        self._output_browse_btn: QWidget | None = None
        self._open_output_btn: QWidget | None = None
        self._build_ui()
        self._connect_signals()
        # Register an i18n listener so progress format strings re-render
        # on language switch. Use a bound method so closeEvent can remove
        # the listener by identity without accumulating stale references.
        self._i18n_listener = self._on_language_changed
        i18n.add_listener(self._i18n_listener)

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(SPACE_L, SPACE_L, SPACE_L, SPACE_L)
        outer.setSpacing(SPACE_M)

        # ---- File picker row ----
        file_group = tr_groupbox("runtab.input_group")
        file_layout = QHBoxLayout(file_group)
        file_layout.setSpacing(SPACE_S)

        self._path_edit = tr_lineedit(
            "runtab.input.placeholder",
            min_width=INPUT_WIDTH_PATH * 2,  # paths are long
        )
        self._path_edit.setReadOnly(True)
        file_layout.addWidget(self._path_edit, 1)

        browse_btn = tr_button("runtab.browse", object_name="runtab.browse")
        browse_btn.setMinimumHeight(BUTTON_MIN_HEIGHT)
        browse_btn.clicked.connect(self._on_browse)
        file_layout.addWidget(browse_btn)
        self._browse_pdf_btn = browse_btn

        clear_btn = tr_button("runtab.clear", object_name="runtab.clear")
        clear_btn.setProperty("class", "flat")  # QSS object-name selector
        clear_btn.setMinimumHeight(BUTTON_MIN_HEIGHT)
        clear_btn.clicked.connect(self._on_clear)
        file_layout.addWidget(clear_btn)
        self._clear_pdf_btn = clear_btn

        outer.addWidget(file_group)

        # ---- Output dir row ----
        out_group = tr_groupbox("runtab.out_group")
        out_layout = QHBoxLayout(out_group)
        out_layout.setSpacing(SPACE_S)
        self._out_edit = tr_lineedit(
            "runtab.out.placeholder",
            min_width=INPUT_WIDTH_PATH * 2,
        )
        self._out_edit.setReadOnly(True)
        out_layout.addWidget(self._out_edit, 1)
        out_btn = tr_button("runtab.out.choose", object_name="runtab.out.choose")
        out_btn.setMinimumHeight(BUTTON_MIN_HEIGHT)
        out_btn.clicked.connect(self._on_pick_outdir)
        out_layout.addWidget(out_btn)
        self._output_browse_btn = out_btn
        open_btn = tr_button("runtab.out.open", object_name="runtab.out.open")
        open_btn.setMinimumHeight(BUTTON_MIN_HEIGHT)
        open_btn.clicked.connect(self._on_open_outdir)
        out_layout.addWidget(open_btn)
        self._open_output_btn = open_btn
        outer.addWidget(out_group)

        # ---- Config form (split into Basic / Advanced sections) ----
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)

        cfg_widget = QWidget()
        cfg_layout = QVBoxLayout(cfg_widget)
        cfg_layout.setContentsMargins(0, 0, 0, 0)
        cfg_layout.setSpacing(SPACE_M)

        # Basic config grid
        basic = tr_groupbox("runtab.basic_group")
        basic_layout = QGridLayout(basic)
        basic_layout.setHorizontalSpacing(SPACE_L)
        basic_layout.setVerticalSpacing(SPACE_S)
        row = 0

        # OCR backend — friendly names shown in the UI, raw code stored in userData.
        from PySide6.QtWidgets import QSizePolicy

        from ..constants import ocr_backend_friendly_options

        basic_layout.addWidget(tr_label("runtab.label.ocr_backend"), row, 0)
        self._ocr_combo = QComboBox()
        self._ocr_combo.setObjectName("runtab.ocr_backend")
        self._ocr_combo.setMinimumHeight(32)
        self._ocr_combo.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)
        from ..i18n_widgets import populate_friendly_combo

        populate_friendly_combo(
            self._ocr_combo,
            ocr_backend_friendly_options,
            default_code=DEFAULT_OCR_BACKEND,
        )
        basic_layout.addWidget(self._ocr_combo, row, 1)

        basic_layout.addWidget(tr_label("runtab.label.ocr_lang"), row, 2)
        # Friendly language names in the combo; ISO codes stored in userData.
        # setEditable allows custom comma-separated lists (e.g. "en,ja").
        from ..constants import ocr_lang_friendly_options

        self._ocr_lang_edit = QComboBox()
        self._ocr_lang_edit.setObjectName("runtab.ocr_lang")
        self._ocr_lang_edit.setEditable(True)
        from PySide6.QtWidgets import QSizePolicy

        self._ocr_lang_edit.setMinimumHeight(32)
        self._ocr_lang_edit.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)
        self._ocr_lang_edit.lineEdit().setMinimumHeight(32)
        from ..i18n_widgets import populate_friendly_combo

        populate_friendly_combo(
            self._ocr_lang_edit,
            ocr_lang_friendly_options,
            default_code=DEFAULT_OCR_LANG,
        )
        self._ocr_lang_edit.setMinimumWidth(INPUT_WIDTH_OCR_LANG)
        # Translate tooltip via the i18n registry.
        from .. import i18n as _i18n_tooltip

        self._ocr_lang_edit.setObjectName("runtab.ocr_lang")
        _i18n_tooltip.register_widget_text(
            "runtab.ocr_lang",
            "toolTip",
            "runtab.ocr_lang.tooltip",
        )
        self._ocr_lang_edit.setToolTip(_i18n_tooltip._tr("runtab.ocr_lang.tooltip"))
        basic_layout.addWidget(self._ocr_lang_edit, row, 3)
        row += 1

        # GROBID
        basic_layout.addWidget(tr_label("runtab.label.grobid_url"), row, 0)
        self._grobid_edit = tr_lineedit(
            "runtab.label.grobid_url",
            min_width=INPUT_WIDTH_LONG,
            text=DEFAULT_GROBID_URL,
        )
        basic_layout.addWidget(self._grobid_edit, row, 1, 1, 3)
        self._grobid_edit.setValidator(
            QRegularExpressionValidator(QRegularExpression(_URL_RX), self._grobid_edit)
        )
        row += 1

        basic_layout.addWidget(tr_label("runtab.label.grobid_retries"), row, 0)
        self._grobid_retries = tr_spinbox(
            "runtab.label.grobid_retries",
            min_width=INPUT_WIDTH_SHORT,
            min_val=RANGE_GROBID_MAX_RETRIES[0],
            max_val=RANGE_GROBID_MAX_RETRIES[1],
            value=DEFAULT_GROBID_MAX_RETRIES,
        )
        basic_layout.addWidget(self._grobid_retries, row, 1)
        basic_layout.addWidget(tr_label("runtab.label.grobid_timeout"), row, 2)
        self._grobid_timeout = tr_spinbox(
            "runtab.label.grobid_timeout",
            min_width=INPUT_WIDTH_SHORT,
            min_val=RANGE_GROBID_TIMEOUT[0],
            max_val=RANGE_GROBID_TIMEOUT[1],
            value=DEFAULT_GROBID_TIMEOUT,
        )
        basic_layout.addWidget(self._grobid_timeout, row, 3)
        row += 1

        # Caption windows
        basic_layout.addWidget(tr_label("runtab.label.caption_window"), row, 0)
        self._caption_window = tr_spinbox(
            "runtab.label.caption_window",
            min_width=INPUT_WIDTH_SHORT,
            min_val=1,
            max_val=50,
            value=2,
        )
        # fmt: off
        # Source-guard test (test_gui_f3_minor_nit.py::test_tooltips_use_i18n)
        # asserts on the literal multi-line setToolTip call below. Do not
        # collapse to single line; ruff format must leave this multi-line.
        self._caption_window.setToolTip(
            i18n._tr("runtab.label.caption_window.tooltip")
        )
        # fmt: on
        basic_layout.addWidget(self._caption_window, row, 1)
        basic_layout.addWidget(tr_label("runtab.label.od_caption_window"), row, 2)
        self._od_caption_window = tr_spinbox(
            "runtab.label.od_caption_window",
            min_width=INPUT_WIDTH_SHORT,
            min_val=RANGE_OD_CAPTION_WINDOW[0],
            max_val=RANGE_OD_CAPTION_WINDOW[1],
            value=5,
        )
        # fmt: off
        # Source-guard test (test_gui_f3_minor_nit.py::test_tooltips_use_i18n)
        # asserts on the literal multi-line setToolTip call below. Do not
        # collapse to single line; ruff format must leave this multi-line.
        self._od_caption_window.setToolTip(
            i18n._tr("runtab.label.od_caption_window.tooltip")
        )
        # fmt: on
        basic_layout.addWidget(self._od_caption_window, row, 3)
        row += 1

        # Workers
        basic_layout.addWidget(tr_label("runtab.label.workers"), row, 0)
        self._workers = tr_spinbox(
            "runtab.label.workers",
            min_width=INPUT_WIDTH_SHORT,
            min_val=1,
            max_val=32,
            value=1,
        )
        basic_layout.addWidget(self._workers, row, 1)
        basic_layout.addWidget(tr_label("runtab.label.panel_score"), row, 2)
        self._panel_score = tr_doublespinbox(
            min_width=INPUT_WIDTH_SHORT,
            min_val=0.0,
            max_val=1.0,
            value=0.80,
            step=0.05,
        )
        basic_layout.addWidget(self._panel_score, row, 3)
        row += 1

        # Use GPU
        basic_layout.addWidget(tr_label("runtab.label.use_gpu"), row, 0)
        self._gpu_check = tr_checkbox(
            "runtab.gpu_check",
            checked=True,
        )
        basic_layout.addWidget(self._gpu_check, row, 1, 1, 3)

        cfg_layout.addWidget(basic)

        # Advanced config
        adv = tr_groupbox("runtab.adv_group")
        adv_layout = QFormLayout(adv)
        adv_layout.setHorizontalSpacing(SPACE_L)
        adv_layout.setVerticalSpacing(SPACE_S)

        self._llm_combo = QComboBox()
        # Friendly backend names — stored as userData, displayed as itemText.
        from PySide6.QtWidgets import QSizePolicy

        from ..constants import llm_backend_friendly_options

        self._llm_combo.setMinimumHeight(32)
        self._llm_combo.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)
        from ..i18n_widgets import populate_friendly_combo

        populate_friendly_combo(
            self._llm_combo,
            llm_backend_friendly_options,
            default_code=DEFAULT_LLM_BACKEND,
        )
        lbl, w = tr_form_row("runtab.label.llm_backend", self._llm_combo)
        adv_layout.addRow(lbl, w)

        self._llm_lang = QComboBox()
        from PySide6.QtWidgets import QSizePolicy

        from ..constants import llm_prompt_lang_friendly_options

        self._llm_lang.setMinimumHeight(32)
        self._llm_lang.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)
        populate_friendly_combo(
            self._llm_lang,
            llm_prompt_lang_friendly_options,
            default_code=DEFAULT_LLM_PROMPT_LANG,
        )
        lbl, w = tr_form_row("runtab.label.llm_lang", self._llm_lang)
        adv_layout.addRow(lbl, w)

        # F18: the model name lives in the provider preset (API tab),
        # not here — removing the field avoids a stale cached model
        # overriding a provider switch.

        self._llm_budget = QSpinBox()
        self._llm_budget.setRange(*RANGE_LLM_BUDGET)
        self._llm_budget.setValue(1024)
        lbl, w = tr_form_row("runtab.label.llm_budget", self._llm_budget)
        adv_layout.addRow(lbl, w)

        self._llm_output = QSpinBox()
        self._llm_output.setRange(*RANGE_LLM_OUTPUT_TOKENS)
        self._llm_output.setValue(2048)
        lbl, w = tr_form_row("runtab.label.llm_output", self._llm_output)
        adv_layout.addRow(lbl, w)

        self._llm_timeout = QSpinBox()
        self._llm_timeout.setRange(*RANGE_LLM_TIMEOUT)
        self._llm_timeout.setValue(DEFAULT_LLM_TIMEOUT)
        lbl, w = tr_form_row("runtab.label.llm_timeout", self._llm_timeout)
        adv_layout.addRow(lbl, w)

        self._llm_max_retries = QSpinBox()
        self._llm_max_retries.setRange(*RANGE_LLM_MAX_RETRIES)
        self._llm_max_retries.setValue(3)
        lbl, w = tr_form_row("runtab.label.llm_max_retries", self._llm_max_retries)
        adv_layout.addRow(lbl, w)

        self._paleodb_check = tr_checkbox("runtab.use_pbdb", checked=True)
        adv_layout.addRow("", self._paleodb_check)

        self._paleodb_occ = QSpinBox()
        self._paleodb_occ.setRange(*RANGE_PALEO_OCC)
        self._paleodb_occ.setValue(DEFAULT_PALEO_MAX_OCC)
        lbl, w = tr_form_row("runtab.label.paleodb_occ", self._paleodb_occ)
        adv_layout.addRow(lbl, w)

        self._geo_vision = tr_checkbox("runtab.geo_vision", checked=True)
        adv_layout.addRow("", self._geo_vision)

        self._llm_stage3 = tr_checkbox("runtab.llm_stage3", checked=True)
        adv_layout.addRow("", self._llm_stage3)

        self._llm_multi_plate = tr_checkbox("runtab.llm_multi_plate", checked=True)
        adv_layout.addRow("", self._llm_multi_plate)

        self._od_fallback = tr_checkbox("runtab.od_fallback", checked=True)
        adv_layout.addRow("", self._od_fallback)

        self._save_intermediate = tr_checkbox("runtab.save_intermediate", checked=False)
        adv_layout.addRow("", self._save_intermediate)

        self._dpi = QSpinBox()
        self._dpi.setRange(*RANGE_DPI)
        self._dpi.setValue(DEFAULT_RENDER_DPI)
        lbl, w = tr_form_row("runtab.label.dpi", self._dpi)
        adv_layout.addRow(lbl, w)

        cfg_layout.addWidget(adv)
        cfg_layout.addStretch(1)
        scroll.setWidget(cfg_widget)
        outer.addWidget(scroll, 1)

        # ---- Action bar ----
        action_bar = QFrame()
        action_bar.setObjectName("actionBar")
        action_layout = QHBoxLayout(action_bar)
        action_layout.setContentsMargins(0, SPACE_M, 0, 0)
        action_layout.setSpacing(SPACE_S)

        self._start_btn = tr_button("runtab.start", object_name="runtab.start")
        self._start_btn.setProperty("class", "primary")
        self._start_btn.setMinimumHeight(BUTTON_PRIMARY_HEIGHT)
        self._start_btn.clicked.connect(self._on_start)
        action_layout.addWidget(self._start_btn)

        self._cancel_btn = tr_button("runtab.cancel", object_name="runtab.cancel")
        self._cancel_btn.setProperty("class", "danger")
        self._cancel_btn.setMinimumHeight(BUTTON_MIN_HEIGHT)
        self._cancel_btn.setEnabled(False)
        self._cancel_btn.clicked.connect(self._on_cancel)
        action_layout.addWidget(self._cancel_btn)

        action_layout.addStretch(1)

        self._status_label = tr_label("runtab.status.idle", object_name="runtab.status_label")
        self._status_label.setProperty("class", "status")
        action_layout.addWidget(self._status_label)

        outer.addWidget(action_bar)

        # ---- Progress bar ----
        self._progress = QProgressBar()
        self._progress.setValue(0)
        self._progress.setFormat(i18n._tr("runtab.progress.idle"))
        self._progress.setMinimumHeight(20)
        outer.addWidget(self._progress)

        # static empty-state hint. The live status is rewritten on
        # every progress tick and on the worker's `status_changed`
        # signal; registering it in the i18n registry (via tr_label)
        # would cause the next ``set_language`` call to overwrite
        # the live text with the "no PDF selected" hint translation
        # mid-job, even though the pipeline is happily running.
        #
        # Instead we keep TWO labels stacked:
        #   * ``_hint_label``  — static empty-state hint (translatable)
        #   * ``_progress_msg`` — live status (NOT in i18n registry)
        self._hint_label = tr_label("runtab.prompt.no_pdf.body")
        self._hint_label.setWordWrap(True)
        outer.addWidget(self._hint_label)

        self._progress_msg = QLabel("")
        self._progress_msg.setWordWrap(True)
        self._progress_msg.setObjectName("runtab_progress_msg")
        outer.addWidget(self._progress_msg)
        # The live status starts hidden — once the pipeline emits its
        # first status_changed we show it and hide the hint.
        self._progress_msg.hide()

    def _connect_signals(self) -> None:
        """Wire file picker path → enable start button."""
        self._path_edit.textChanged.connect(self._on_path_changed)

    def _refresh_formats(self) -> None:
        """Refresh status / progress / idle / start strings after
        a language switch. Called by the parent MainWindow."""
        self._progress.setFormat(i18n._tr("runtab.progress.idle"))
        # Toggle button enabled state so the trigger text updates
        has = bool(self._path_edit.text().strip())
        if self._worker is None:
            self._start_btn.setEnabled(has)

    def _on_language_changed(self, _lang: str) -> None:
        """Rebuild format strings on language switch (i18n listener)."""
        # Phase 56 audit: defer refresh to next event loop iteration so
        # it doesn't race with worker signal handlers on the main thread.
        from PySide6.QtCore import QTimer as _QTimer

        _QTimer.singleShot(0, self._refresh_formats)

    def _remove_i18n_listener(self) -> None:
        """Remove our i18n listener when the widget is destroyed."""
        listener = getattr(self, "_i18n_listener", None)
        if listener is not None:
            try:
                i18n.remove_listener(listener)
            except Exception:
                pass

    def closeEvent(self, event) -> None:  # noqa: N802
        """Phase 56 audit: stop worker and remove i18n listener on tab close."""
        if self._worker is not None and self._worker.isRunning():
            self._worker.request_cancel()
            self._worker.quit()
            # Do NOT wait() synchronously — it blocks the GUI thread for up
            # to 2 s.  _on_thread_done (connected to finished) handles the
            # synchronous wait when the thread actually exits.
        self._remove_i18n_listener()
        super().closeEvent(event)  # type: ignore[misc]

    def _on_path_changed(self, text: str) -> None:
        has = bool(text and Path(text).exists())
        self._start_btn.setEnabled(has and self._worker is None)

    def _on_browse(self) -> None:
        settings = self._settings
        last_dir = settings.get("last_pdf_dir", str(Path.home()))
        path, _ = QFileDialog.getOpenFileName(
            self,
            i18n._tr("runtab.browse.title"),
            last_dir,
            "PDF files (*.pdf);;All files (*)",
        )
        if not path:
            return
        self._set_pdf_path(Path(path))
        settings["last_pdf_dir"] = str(Path(path).parent)
        # Audit 2026-09-03 (Agent B): the in-memory dict write above
        # never reaches QSettings, so a GUI restart loses the path
        # the disk scan needs to pick up PySide6 output dirs. Persist
        # to the canonical ``io/last_pdf_dir`` key here, matching the
        # behaviour of ``main_window._on_open_pdf``.
        from PySide6.QtCore import QSettings as _QS

        from ..constants import APP_AUTHOR, APP_NAME
        from ..constants import QS_KEY_LAST_DIR as _K

        _qs = _QS(APP_AUTHOR, APP_NAME)
        _qs.setValue(_K, settings["last_pdf_dir"])

    def _on_clear(self) -> None:
        self._path_edit.clear()
        self._out_edit.clear()

    def _on_pick_outdir(self) -> None:
        settings = self._settings
        last_dir = settings.get("last_export_dir", str(Path.home()))
        path = QFileDialog.getExistingDirectory(
            self,
            i18n._tr("runtab.out.choose.title"),
            last_dir,
        )
        if not path:
            return
        self._out_edit.setText(path)
        settings["last_export_dir"] = path

    def _on_open_outdir(self) -> None:
        path = self._out_edit.text().strip()
        if not path:
            QMessageBox.information(
                self,
                i18n._tr("runtab.out.no_outdir.title"),
                i18n._tr("runtab.out.no_outdir.body"),
            )
            return
        QDesktopServices.openUrl(QUrl.fromLocalFile(path))

    def _set_pdf_path(self, path: Path) -> None:
        self._path_edit.setText(str(path))
        # If no out dir yet, default to <path_parent>/<stem>_rlpe_out
        if not self._out_edit.text().strip():
            stem = path.stem
            default_out = path.parent / f"{stem}_rlpe_out"
            self._out_edit.setText(str(default_out))

    @staticmethod
    def _validate_pdf_path(p: str) -> str | None:
        """Return None if valid, an error message string if invalid."""
        if not p:
            return i18n._tr("runtab.error.invalid_pdf")
        path = Path(p)
        if not path.is_file():
            return i18n._tr("runtab.error.invalid_pdf")
        if path.suffix.lower() != ".pdf":
            return i18n._tr("runtab.error.invalid_pdf")
        return None

    def _set_inputs_locked(self, locked: bool) -> None:
        """Disable (or re-enable) all input widgets while pipeline runs.

        audit 2026-10-22 (defect 13): the lock used to cover only the
        file pickers and the GROBID URL. Every parameter control
        (OCR / LLM / PBDB / DPI / workers / GPU …) stayed editable,
        which was actively misleading: ``collect_settings()`` snapshots
        the values when the job STARTS, so a change made during the run
        had no effect on the running job and no warning either — the
        operator believed a new setting was applied. All parameter
        controls are locked together with the file pickers now.
        """
        state = not locked
        for w in (
            self._browse_pdf_btn,
            self._clear_pdf_btn,
            self._output_browse_btn,
            self._open_output_btn,
            self._path_edit,
            self._out_edit,
            self._grobid_edit,
        ):
            if w is not None:
                w.setEnabled(state)
        # Also lock spinboxes/combos that are not already disabled
        for w in (self._caption_window, self._od_caption_window):
            try:
                w.setEnabled(state)
            except AttributeError:
                pass  # not all callers have these spinboxes
        # audit 2026-10-22 (defect 13): the remaining parameter
        # controls — a change to any of them during a run is silently
        # ignored (the settings were snapshotted at start), so they are
        # locked for the duration of the job.
        for w in (
            self._ocr_combo,
            self._ocr_lang_edit,
            self._grobid_retries,
            self._grobid_timeout,
            self._workers,
            self._panel_score,
            self._gpu_check,
            self._llm_combo,
            self._llm_lang,
            self._llm_budget,
            self._llm_output,
            self._llm_timeout,
            self._llm_max_retries,
            self._paleodb_check,
            self._paleodb_occ,
            self._geo_vision,
            self._llm_stage3,
            self._llm_multi_plate,
            self._od_fallback,
            self._save_intermediate,
            self._dpi,
        ):
            try:
                w.setEnabled(state)
            except AttributeError:
                pass  # not all callers have these widgets
        if locked:
            self.setStyleSheet("RunTab QWidget:disabled { background-color: #f0f0f0; }")
        else:
            self.setStyleSheet("")
