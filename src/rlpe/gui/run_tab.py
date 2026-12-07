"""Run tab — pick a PDF, configure pipeline, start a job."""

from __future__ import annotations

import datetime as _dt
import functools
import re
from pathlib import Path
from typing import Any

from PySide6.QtCore import QRegularExpression, QUrl, Signal
from PySide6.QtGui import QDesktopServices, QRegularExpressionValidator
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

from . import i18n
from .constants import (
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
from .i18n_widgets import (
    tr_button,
    tr_checkbox,
    tr_doublespinbox,
    tr_form_row,
    tr_groupbox,
    tr_label,
    tr_lineedit,
    tr_spinbox,
)
from .pipeline_worker import PipelineWorker
from .styles import SPACE_L, SPACE_M, SPACE_S
from .thread_lifecycle import detach_thread, wait_for_thread
from .utils import (
    get_gui_logger,
)

# URL regex used for GROBID URL validation (same pattern as settings_tab).
_URL_RX = r"^https?://[^\s/$.?#].[^\s]*$"

# Status label truncation length. Keeps the status bar readable when
# many log lines stream in during a long run (Phase F-3 NIT fix:
# magic number 200 extracted as named constant).
_STATUS_LABEL_MAX_LEN = 200


class RunTab(QWidget):
    """First tab — configure + start a single-paper pipeline run."""

    # Emitted to the parent (MainWindow) to broadcast job state.
    # Phase F-2 (M-10/M-16): job_started now carries output_dir (str)
    # so MainWindow can record the correct path on JobRecord without
    # re-deriving it from pdf_path / stem. The output_dir is
    # <work_dir>/output where work_dir = <user_selected>/work.
    job_started = Signal(str, str, str)  # job_id, pdf_path, output_dir
    job_progress = Signal(str, int, int, str)  # job_id, cur, total, msg
    job_finished = Signal(str, list)  # job_id, results
    job_failed = Signal(str, str)  # job_id, error
    # audit 2026-10-22 (defect 4): a cancelled job still produced rows
    # (the pipeline writes the jsonl before it returns on the cancel
    # path). ``job_failed`` cannot carry them, so the partial result is
    # forwarded on its own signal — MainWindow pushes them into the
    # Results tab.
    job_cancelled = Signal(str, list)  # job_id, rows collected so far

    def __init__(self, settings: dict[str, Any], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._settings = settings
        self._log = get_gui_logger()
        self._worker: PipelineWorker | None = None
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

    # ------------------------------------------------------------------
    # UI
    # ------------------------------------------------------------------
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

        from .constants import ocr_backend_friendly_options

        basic_layout.addWidget(tr_label("runtab.label.ocr_backend"), row, 0)
        self._ocr_combo = QComboBox()
        self._ocr_combo.setObjectName("runtab.ocr_backend")
        self._ocr_combo.setMinimumHeight(32)
        self._ocr_combo.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)
        from .i18n_widgets import populate_friendly_combo

        populate_friendly_combo(
            self._ocr_combo,
            ocr_backend_friendly_options,
            default_code=DEFAULT_OCR_BACKEND,
        )
        basic_layout.addWidget(self._ocr_combo, row, 1)

        basic_layout.addWidget(tr_label("runtab.label.ocr_lang"), row, 2)
        # Friendly language names in the combo; ISO codes stored in userData.
        # setEditable allows custom comma-separated lists (e.g. "en,ja").
        from .constants import ocr_lang_friendly_options

        self._ocr_lang_edit = QComboBox()
        self._ocr_lang_edit.setObjectName("runtab.ocr_lang")
        self._ocr_lang_edit.setEditable(True)
        from PySide6.QtWidgets import QSizePolicy

        self._ocr_lang_edit.setMinimumHeight(32)
        self._ocr_lang_edit.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)
        self._ocr_lang_edit.lineEdit().setMinimumHeight(32)
        from .i18n_widgets import populate_friendly_combo

        populate_friendly_combo(
            self._ocr_lang_edit,
            ocr_lang_friendly_options,
            default_code=DEFAULT_OCR_LANG,
        )
        self._ocr_lang_edit.setMinimumWidth(INPUT_WIDTH_OCR_LANG)
        # Translate tooltip via the i18n registry.
        from . import i18n as _i18n_tooltip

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

        from .constants import llm_backend_friendly_options

        self._llm_combo.setMinimumHeight(32)
        self._llm_combo.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)
        from .i18n_widgets import populate_friendly_combo

        populate_friendly_combo(
            self._llm_combo,
            llm_backend_friendly_options,
            default_code=DEFAULT_LLM_BACKEND,
        )
        lbl, w = tr_form_row("runtab.label.llm_backend", self._llm_combo)
        adv_layout.addRow(lbl, w)

        self._llm_lang = QComboBox()
        from PySide6.QtWidgets import QSizePolicy

        from .constants import llm_prompt_lang_friendly_options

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

    # ------------------------------------------------------------------
    # Public API used by the parent MainWindow
    # ------------------------------------------------------------------

    def collect_settings(self) -> dict[str, Any]:
        """Return the current settings as a flat dict (worker-ready)."""
        # audit 2026-10-22 (defect 5): Qt6's editable
        # ``QComboBox.setCurrentText()`` writes ONLY the line edit —
        # ``currentIndex()`` (and therefore ``currentData()``) keeps
        # pointing at the previous item. Typing ``en,ja`` into the combo
        # therefore left ``currentData() == "en"`` and
        # ``currentIndex() == 0``, so the old ``currentData() or
        # currentText()`` chain silently dropped the user's custom value
        # and the run did ENGLISH-ONLY OCR on a Japanese plate — no
        # error, no warning, just missing rows.
        #
        # The combo holds friendly names in ``itemText`` and the ISO
        # codes in ``userData``. A selection therefore has
        # ``currentText() == itemText(currentIndex())``; a hand-typed
        # value does not. Comparing the two tells the cases apart.
        ocr_combo = self._ocr_lang_edit
        ocr_index = ocr_combo.currentIndex()
        ocr_item_text = ocr_combo.itemText(ocr_index) if ocr_index >= 0 else ""
        ocr_text = (ocr_combo.currentText() or "").strip()
        if ocr_text and ocr_text != ocr_item_text:
            # The user typed / pasted a value that is not one of the
            # offered items (e.g. "en,ja") — honour it verbatim.
            ocr_lang = ocr_text
        else:
            ocr_lang = str(ocr_combo.currentData() or ocr_text or DEFAULT_OCR_LANG)
        return {
            "ocr_backend": self._ocr_combo.currentData() or self._ocr_combo.currentText(),
            "ocr_lang": ocr_lang,
            "grobid_url": self._grobid_edit.text().strip(),
            "grobid_max_retries": self._grobid_retries.value(),
            "grobid_timeout": self._grobid_timeout.value(),
            "caption_window": self._caption_window.value(),
            "od_caption_window": self._od_caption_window.value(),
            # Audit 2026-07-26 M5: forward YOLO config from the shared
            # Settings-tab dict. YOLO controls live in SettingsTab, not
            # here, so read from self._settings (populated by
            # SettingsTab.apply_to_run_settings + MainWindow.
            # _load_settings_cache). Without this the worker received
            # use_yolo_figures=False regardless of GUI state.
            "use_yolo_figures": bool(self._settings.get("use_yolo_figures", False)),
            "yolo_model_path": str(self._settings.get("yolo_model_path", "")),
            "yolo_conf_threshold": float(self._settings.get("yolo_conf_threshold", 0.25)),
            "yolo_iou_threshold": float(self._settings.get("yolo_iou_threshold", 0.45)),
            "num_workers": self._workers.value(),
            "min_panel_score": self._panel_score.value(),
            "use_gpu": self._gpu_check.isChecked(),
            "llm_backend": self._llm_combo.currentData() or self._llm_combo.currentText(),
            # F18: the API key / base URL / model are NOT collected
            # here any more — runs resolve the ACTIVE provider preset
            # from ~/.rlpe/llm_api.json at pipeline-build time (managed
            # in the API tab), so a provider switch is never shadowed by
            # a stale cached key. The outbound policy still rides along.
            "data_outbound_policy": str(
                self._settings.get("data_outbound_policy", "auto") or "auto"
            ),
            "llm_prompt_lang": self._llm_lang.currentData() or self._llm_lang.currentText(),
            "llm_thinking_budget": self._llm_budget.value(),
            "llm_max_output_tokens": self._llm_output.value(),
            "llm_timeout_sec": self._llm_timeout.value(),
            "llm_max_retries": self._llm_max_retries.value(),
            "use_paleodb": self._paleodb_check.isChecked(),
            "paleodb_max_occurrences": self._paleodb_occ.value(),
            # audit 2026-10-22 (defect 10): the Settings tab persists a
            # custom PBDB endpoint (``paleodb_endpoint``) and echoes it
            # back, but the key never reached the pipeline — the worker
            # fell back to the built-in default and the user's endpoint
            # was silently ignored. Forward it; the worker applies the
            # default when the value is empty.
            "paleodb_endpoint": str(self._settings.get("paleodb_endpoint", "") or ""),
            "use_geo_vision": self._geo_vision.isChecked(),
            "use_llm_stage3": self._llm_stage3.isChecked(),
            "llm_multi_plate_enrich": self._llm_multi_plate.isChecked(),
            # NOTE: _od_fallback checkbox is "use OD fallback" (positive),
            # but the pipeline config key is "disable_od_fallback" (negative).
            # Invert here; matched by apply_settings below.
            "disable_od_fallback": not self._od_fallback.isChecked(),
            "save_intermediate": self._save_intermediate.isChecked(),
            "render_dpi": self._dpi.value(),
        }

    def apply_settings(self, settings: dict[str, Any]) -> None:
        """Restore settings from the QSettings tab on startup."""
        s = dict(settings)
        if "ocr_backend" in s:
            # and ISO codes ("paddleocr" / "easyocr") in userData.
            # Use findData first, fall back to findText for legacy
            # configs that stored the friendly name.
            backend = str(s["ocr_backend"])
            ix = self._ocr_combo.findData(backend)
            if ix < 0:
                ix = self._ocr_combo.findText(backend)
            if ix >= 0:
                self._ocr_combo.setCurrentIndex(ix)
        if "ocr_lang" in s:
            # userData first (e.g. "en", "ch_sim"). If not found
            # (e.g. legacy config with comma-separated "en,ja"),
            # setText so the user sees their custom string.
            lang_str = str(s["ocr_lang"])
            ix = self._ocr_lang_edit.findData(lang_str)
            if ix >= 0:
                self._ocr_lang_edit.setCurrentIndex(ix)
            else:
                self._ocr_lang_edit.setCurrentText(lang_str)
        if "grobid_url" in s:
            self._grobid_edit.setText(str(s["grobid_url"]))
        if "grobid_max_retries" in s:
            self._grobid_retries.setValue(int(s["grobid_max_retries"]))
        if "grobid_timeout" in s:
            self._grobid_timeout.setValue(int(s["grobid_timeout"]))
        if "caption_window" in s:
            self._caption_window.setValue(int(s["caption_window"]))
        if "od_caption_window" in s:
            self._od_caption_window.setValue(int(s["od_caption_window"]))
        if "num_workers" in s:
            self._workers.setValue(int(s["num_workers"]))
        if "min_panel_score" in s:
            self._panel_score.setValue(float(s["min_panel_score"]))
        if "use_gpu" in s:
            self._gpu_check.setChecked(bool(s["use_gpu"]))
        if "llm_backend" in s:
            # findData (the ISO code) instead of findText, otherwise
            # settings saved with a pre-F17 alias value ("minimax")
            # don't match the new friendly label mapping below.
            backend = str(s["llm_backend"])
            ix = self._llm_combo.findData(backend)
            if ix < 0:
                ix = self._llm_combo.findText(backend)
            if ix >= 0:
                self._llm_combo.setCurrentIndex(ix)
        if "llm_prompt_lang" in s:
            # uses friendly names in itemText + ISO codes in userData.
            lang = str(s["llm_prompt_lang"])
            ix = self._llm_lang.findData(lang)
            if ix < 0:
                ix = self._llm_lang.findText(lang)
            if ix >= 0:
                self._llm_lang.setCurrentIndex(ix)
        for k, sb in (
            ("llm_thinking_budget", self._llm_budget),
            ("llm_max_output_tokens", self._llm_output),
            ("llm_timeout_sec", self._llm_timeout),
            ("llm_max_retries", self._llm_max_retries),
            ("paleodb_max_occurrences", self._paleodb_occ),
            ("render_dpi", self._dpi),
        ):
            if k in s:
                sb.setValue(int(s[k]))
        for k, cb in (
            ("use_paleodb", self._paleodb_check),
            ("use_geo_vision", self._geo_vision),
            ("use_llm_stage3", self._llm_stage3),
            ("llm_multi_plate_enrich", self._llm_multi_plate),
            ("save_intermediate", self._save_intermediate),
        ):
            if k in s:
                cb.setChecked(bool(s[k]))
        # OD fallback checkbox is inverse-named (it's "allow")
        if "disable_od_fallback" in s:
            self._od_fallback.setChecked(not bool(s["disable_od_fallback"]))

    # ------------------------------------------------------------------
    # Slots
    # ------------------------------------------------------------------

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
        super().closeEvent(event)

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

        from .constants import APP_AUTHOR, APP_NAME
        from .constants import QS_KEY_LAST_DIR as _K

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

    # M-19: PDF path validation helper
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

    # M-21: lock/unlock input widgets during pipeline execution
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

    def _on_start(self) -> bool:
        # Start. Without this guard, two PipelineWorker threads could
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

        from .constants import APP_AUTHOR as _AA2
        from .constants import APP_NAME as _AN2
        from .constants import QS_KEY_LAST_EXPORT_DIR as _KE

        _qs2 = _QS2(_AA2, _AN2)
        _qs2.setValue(_KE, str(out_path))

        settings = self.collect_settings()
        # audit 2026-10-22 (defect 4): the job id must be known BEFORE
        # the worker is constructed — the worker carries it so the
        # ``cancelled_with_rows`` signal can attribute the partial rows
        # to the right job.
        current_job_id = self._make_job_id(pdf)
        self._current_job_id = current_job_id
        self._worker = PipelineWorker(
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
        # PipelineWorker sets ``cfg.output_dir = self._work_dir`` (see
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

    def _wait_worker(self, worker: PipelineWorker, timeout_ms: int) -> bool:
        """Wait for ``worker`` to finish while keeping the GUI responsive.

        audit 2026-10-22 (defect 2): a blocking ``worker.wait(30000)``
        on the GUI thread froze the window.  The shared helper performs
        one bounded wait in a helper thread while this thread pumps the
        Qt event loop, so the status bar keeps painting without spinning.

        Returns True when the thread is no longer running.
        """
        return wait_for_thread(worker, timeout_ms, label="PipelineWorker")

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
        PipelineWorker is parented to this widget, so the QThread's C++
        destructor runs when the *widget tree* is destroyed, i.e. while
        the thread may still be alive → ``QThread: Destroyed while
        thread is still running`` → abort (0xC0000409 / exit code
        -1073740791). Two changes fix that:

          * ``requestInterruption()`` is now overridden by
            ``PipelineWorker`` to ALSO set the pipeline's cancel_event,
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
                        "PipelineWorker did not exit within 30s after "
                        "requestInterruption in shutdown(); detaching it so "
                        "the widget tree can be destroyed safely (a QThread "
                        "destroyed while running aborts the process with "
                        "0xC0000409). It keeps stopping cooperatively and is "
                        "drained at process exit."
                    )
                    detach_thread(worker, log=self._log, label="PipelineWorker")
        except Exception as exc:  # pragma: no cover — defensive
            self._log.warning("RunTab.shutdown failed: %s", exc)

    @staticmethod
    def _make_job_id(pdf_path: str | Path) -> str:
        stem = Path(pdf_path).stem
        safe = "".join(c if c.isalnum() or c in "-_." else "_" for c in stem)[:40]
        return f"{safe}-{_dt.datetime.now().strftime('%H%M%S')}"

    # ------------------------------------------------------------------
    # Worker signal handlers
    # ------------------------------------------------------------------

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
        # Status colour via property is QSS-driven — see styles.py.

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

    def _on_thread_done(self, worker: PipelineWorker | None = None) -> None:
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
                if not wait_for_thread(worker, 30000, label="PipelineWorker"):
                    self._log.warning(
                        "PipelineWorker did not exit within 30s after "
                        "requestInterruption; detaching it from the widget "
                        "tree so it cannot be destroyed while running. "
                        "OpenDataLoader JVM or LLM HTTP request may still be "
                        "in flight."
                    )
                    detach_thread(worker, log=self._log, label="PipelineWorker")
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
        # the PipelineWorker never did, so each run left one more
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
