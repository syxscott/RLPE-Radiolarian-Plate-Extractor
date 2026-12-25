"""Form behavior for SettingsTab."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

from PySide6.QtCore import QSettings, Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from .. import i18n
from ..constants import (
    APP_AUTHOR,
    APP_NAME,
    APP_VERSION,
    COMBO_MIN_WIDTH,
    DEFAULT_GROBID_MAX_RETRIES,
    DEFAULT_GROBID_TIMEOUT,
    DEFAULT_GROBID_URL,
    DEFAULT_HARDWARE_PROFILE,
    DEFAULT_LLM_BUDGET,
    DEFAULT_LLM_TIMEOUT,
    DEFAULT_OCR_LANG,
    DEFAULT_PALEO_MAX_OCC,
    DEFAULT_RENDER_DPI,
    DEFAULT_YOLO_CONF,
    DEFAULT_YOLO_IOU,
    RANGE_CAPTION_WINDOW,
    RANGE_DPI,
    RANGE_GROBID_MAX_RETRIES,
    RANGE_GROBID_TIMEOUT,
    RANGE_LLM_BUDGET,
    RANGE_LLM_MAX_RETRIES,
    RANGE_LLM_OUTPUT_TOKENS,
    RANGE_LLM_TIMEOUT,
    RANGE_OD_CAPTION_WINDOW,
    RANGE_PALEO_OCC,
    RANGE_YOLO_CONF,
    RANGE_YOLO_IOU,
)
from ..i18n_widgets import (
    _ensure_size_hint,
    tr_button,
    tr_checkbox,
    tr_combobox,
    tr_groupbox,
    tr_label,
)
from ..styles import (
    SPACE_L,
    SPACE_M,
    SPACE_S,
)
from ..utils import get_gui_logger
from . import _compat
from .validators import (
    _DEFAULT_YOLO_MODEL_PATH,
    _YOLO_MODEL_PLACEHOLDER,
    _validate_api_url,
    _validate_ocr_lang,
    _validate_yolo_model_path,
)


class _SettingsFormMixin:
    if TYPE_CHECKING:
        _INVALID_BORDER_QSS: Any
        _VALID_BORDER_QSS: Any
        _load: Any
        _reset_defaults: Any
        _save: Any
        findChildren: Any
        window: Any

    def __init__(self, settings: dict[str, Any], parent: QWidget | None = None) -> None:
        super().__init__(parent)  # type: ignore[call-arg]
        self._qsettings = QSettings(APP_AUTHOR, APP_NAME)
        self._settings = settings  # in-memory cache (Run tab reads/writes this)
        self._log = get_gui_logger()
        # audit 2026-10-22 (defect 11): snapshot of the two "last used
        # directory" fields as they were loaded. A field is written
        # back only when it differs from the snapshot — i.e. when the
        # operator actually changed it in THIS tab. Without this the
        # Settings tab overwrote the Run tab's freshly remembered
        # directories with its own start-up snapshot on every Save.
        self._pdf_dir_snapshot: str = ""
        self._out_dir_snapshot: str = ""
        self._build_ui()
        self._load()

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        # Wrap the body in a QScrollArea so on short / 150% DPI
        # windows the user can scroll instead of having the Save
        # button clipped off the bottom.
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        scroll = QScrollArea(self)
        scroll.setObjectName("settab.scroll")
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        scroll.setFrameShape(QScrollArea.NoFrame)

        body = QWidget()
        body.setObjectName("settab.body")
        # cumulative widths, which underestimates when the scroll
        # area viewport is wide. Force a minimum width matching the
        # viewport so groupboxes expand to fill the visible space
        # rather than getting squashed into half-width.
        from PySide6.QtWidgets import QSizePolicy

        body.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        body.setMinimumWidth(700)  # matches main window min width - margins
        body_layout = QVBoxLayout(body)
        # and 150% DPI don't clip QSpinBox / QComboBox value text.
        # Called at the end of _build_ui via _normalise_input_heights().
        body_layout.setContentsMargins(SPACE_L, SPACE_L, SPACE_L, SPACE_L)
        body_layout.setSpacing(SPACE_M)

        # Title
        # We do NOT use tr_label or i18n.register_widget_text for the
        # title because both would substitute APP_NAME (the Python
        # constant) into the template, locking the language. Instead
        # the _refresh_texts method calls i18n._tr("app.name") so the
        # ZH title says "RLPE - 放射虫图版提取系统" rather than the
        # EN constant.
        title = QLabel(self)
        title.setObjectName("settab.title")
        title.setProperty("class", "sectionTitle")
        self._title_label = title
        body_layout.addWidget(title)

        # ---- Appearance ----
        appearance = tr_groupbox("settab.appearance")
        alayout = QFormLayout(appearance)
        alayout.setHorizontalSpacing(SPACE_L)
        alayout.setVerticalSpacing(SPACE_S)

        self._theme_combo = QComboBox()
        from PySide6.QtWidgets import QSizePolicy

        self._theme_combo.setMinimumHeight(32)
        self._theme_combo.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)
        # Phase 55 audit M8 — use the i18n-aware helper so the
        # labels refresh on language switch.
        from ..constants import theme_friendly_options
        from ..i18n_widgets import populate_friendly_combo

        populate_friendly_combo(self._theme_combo, theme_friendly_options)
        # Phase 54 audit: M2 — ``currentIndexChanged`` emits the
        # *index* (int), not the userData. The previous direct
        # connection passed that int to ``_on_theme_change(theme: str)``,
        # which then compared ``theme == "dark"`` (False for any int)
        # and silently routed every selection to the system theme.
        # Use a lambda to forward the userData string instead. The
        # saved value was already correct because ``_save`` reads
        # ``currentData()``; only the live preview was broken.
        self._theme_combo.currentIndexChanged.connect(
            lambda _idx: self._on_theme_change(self._theme_combo.currentData())
        )
        alayout.addRow(tr_label("settab.theme"), self._theme_combo)

        # Language picker (Phase 33 — bilingual UI)
        self._lang_combo = tr_combobox(
            "settab.lang",
            min_width=COMBO_MIN_WIDTH,
        )
        # Phase 55 audit M8 — use the i18n-aware helper so the
        # language labels ("English" / "中文") refresh on switch.
        # Note: this is called from the language picker itself; the
        # helper preserves currentData() across rebuilds so picking
        # English keeps English selected even after switching back.
        from ..i18n_widgets import populate_friendly_combo

        populate_friendly_combo(
            self._lang_combo,
            i18n.available_languages,
            default_code=i18n.current_language(),
        )
        self._lang_combo.currentIndexChanged.connect(self._on_lang_change)
        alayout.addRow(tr_label("settab.lang"), self._lang_combo)

        # Phase 54 audit M24: do NOT add self._title_label again
        # here. The title QLabel is already inserted at the top of
        # ``body_layout`` above. Re-adding it would put the title in
        # the layout twice and crash Qt with "QLabel already has a
        # parent / is already a child of the layout".
        body_layout.addWidget(appearance)

        # ---- Default directories ----
        dirs_group = tr_groupbox("settab.dirs")
        dlayout = QFormLayout(dirs_group)
        dlayout.setHorizontalSpacing(SPACE_L)
        dlayout.setVerticalSpacing(SPACE_S)

        self._pdf_dir_edit = QLineEdit()
        self._pdf_dir_edit.setReadOnly(True)
        dlayout.addRow(
            tr_label("settab.dir.pdf"), self._build_file_row(self._pdf_dir_edit, "pdf_dir")
        )

        self._out_dir_edit = QLineEdit()
        self._out_dir_edit.setReadOnly(True)
        dlayout.addRow(
            tr_label("settab.dir.out"), self._build_file_row(self._out_dir_edit, "output_dir")
        )

        body_layout.addWidget(dirs_group)

        # ---- GROBID defaults ----
        grobid = tr_groupbox("settab.grobid")
        glayout = QFormLayout(grobid)
        glayout.setHorizontalSpacing(SPACE_L)
        glayout.setVerticalSpacing(SPACE_S)

        self._grobid_url = QLineEdit(DEFAULT_GROBID_URL)
        # Phase 56 audit: validate URL format (must start with http:// or https://)
        # PySide6 ≥ 6.5 removed QRegExpValidator in favour of
        # QRegularExpressionValidator (Qt6's regex engine). Wrap the
        # re.Pattern so we keep the same semantics; the wildcard `.`
        # matches any char (incl. newline-free URL chars) the same way.
        from PySide6.QtCore import QRegularExpression
        from PySide6.QtGui import QRegularExpressionValidator

        self._grobid_url.setValidator(
            QRegularExpressionValidator(
                QRegularExpression(r"^https?://[^\s/$.?#].[^\s]*$"),
                self._grobid_url,
            )
        )
        # Phase F-1 (audit 2026-08-20): live-validate on every keystroke
        # so the user sees a red border when the GROBID URL is malformed.
        # Save() also re-checks via ``hasAcceptableInput``.
        self._grobid_url.textChanged.connect(self._on_grobid_url_changed)
        glayout.addRow(tr_label("settab.grobid.url"), self._grobid_url)

        self._grobid_retries = QSpinBox()
        self._grobid_retries.setRange(*RANGE_GROBID_MAX_RETRIES)
        self._grobid_retries.setValue(DEFAULT_GROBID_MAX_RETRIES)
        glayout.addRow(tr_label("settab.grobid.retries"), self._grobid_retries)

        self._grobid_timeout = QSpinBox()
        self._grobid_timeout.setRange(*RANGE_GROBID_TIMEOUT)
        self._grobid_timeout.setValue(DEFAULT_GROBID_TIMEOUT)
        glayout.addRow(tr_label("settab.grobid.timeout"), self._grobid_timeout)

        body_layout.addWidget(grobid)

        # ---- OCR defaults ----
        ocr = tr_groupbox("settab.ocr")
        olayout = QFormLayout(ocr)
        olayout.setHorizontalSpacing(SPACE_L)
        olayout.setVerticalSpacing(SPACE_S)

        self._ocr_backend = QComboBox()
        self._ocr_backend.setMinimumHeight(32)
        self._ocr_backend.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)
        # Phase 55 audit M8 — i18n-aware populate helper.
        from ..constants import ocr_backend_friendly_options
        from ..i18n_widgets import populate_friendly_combo

        populate_friendly_combo(self._ocr_backend, ocr_backend_friendly_options)
        olayout.addRow(tr_label("settab.ocr.backend"), self._ocr_backend)

        self._ocr_lang = QLineEdit(DEFAULT_OCR_LANG)
        self._ocr_lang.setPlaceholderText("en,ch_sim,ja")
        # Phase 56 audit: validate ocr_lang to prevent arbitrary strings
        # being saved and passed to the OCR engine. Valid inputs look
        # like "en", "ch_sim", "en,ja" (comma-separated ISO codes).
        import re

        from PySide6.QtCore import QRegularExpression
        from PySide6.QtGui import QRegularExpressionValidator

        # Digits allowed for codes like en_GB_sim (future-proofing).
        ocr_lang_rx = re.compile(r"^[a-zA-Z0-9_]+(\s*,\s*[a-zA-Z0-9_]+)*$")
        validator = QRegularExpressionValidator(
            QRegularExpression(ocr_lang_rx.pattern), self._ocr_lang
        )
        self._ocr_lang.setValidator(validator)
        # Phase F-1 (audit 2026-08-20): live-validate against the allow-list
        # (the regex only checks shape; the save handler additionally
        # checks each token against OCR_LANGUAGE_OPTIONS).
        self._ocr_lang.textChanged.connect(self._on_ocr_lang_changed)
        olayout.addRow(tr_label("settab.ocr.lang"), self._ocr_lang)

        self._caption_window = QSpinBox()
        self._caption_window.setRange(*RANGE_CAPTION_WINDOW)
        self._caption_window.setValue(2)
        olayout.addRow(tr_label("settab.ocr.caption_window"), self._caption_window)

        self._od_caption_window = QSpinBox()
        self._od_caption_window.setRange(*RANGE_OD_CAPTION_WINDOW)
        self._od_caption_window.setValue(5)
        olayout.addRow(tr_label("settab.ocr.od_caption_window"), self._od_caption_window)

        body_layout.addWidget(ocr)

        # ---- Hardware profile ----
        hardware = tr_groupbox("settab.hardware")
        hlayout = QFormLayout(hardware)
        hlayout.setHorizontalSpacing(SPACE_L)
        hlayout.setVerticalSpacing(SPACE_S)

        self._hardware_profile = QComboBox()
        self._hardware_profile.setMinimumHeight(32)
        self._hardware_profile.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)
        from ..constants import hardware_profile_friendly_options

        populate_friendly_combo(
            self._hardware_profile,
            hardware_profile_friendly_options,
            default_code=DEFAULT_HARDWARE_PROFILE,
        )
        hlayout.addRow(tr_label("settab.hardware.profile"), self._hardware_profile)

        body_layout.addWidget(hardware)

        # ---- LLM defaults ----
        llm = tr_groupbox("settab.llm")
        llayout = QFormLayout(llm)
        llayout.setHorizontalSpacing(SPACE_L)
        llayout.setVerticalSpacing(SPACE_S)

        self._llm_backend = QComboBox()
        self._llm_backend.setMinimumHeight(32)
        self._llm_backend.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)
        # Phase 55 audit M8 — i18n-aware populate helper.
        from ..constants import llm_backend_friendly_options

        populate_friendly_combo(self._llm_backend, llm_backend_friendly_options)
        llayout.addRow(tr_label("settab.llm.backend"), self._llm_backend)

        # F18: the provider presets (base URL / API key / model) moved
        # to the dedicated API tab (gui/api_tab.py); the shared
        # ~/.rlpe/llm_api.json is the single source of truth. This tab
        # keeps the run-level knobs (backend choice, outbound policy,
        # prompt language, budget, ...).
        self._data_outbound = QComboBox()
        self._data_outbound.setMinimumHeight(32)
        self._data_outbound.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)
        from ..constants import data_outbound_friendly_options

        populate_friendly_combo(self._data_outbound, data_outbound_friendly_options)
        llayout.addRow(tr_label("settab.llm.outbound"), self._data_outbound)

        self._llm_prompt_lang = QComboBox()
        self._llm_prompt_lang.setMinimumHeight(32)
        self._llm_prompt_lang.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)
        # Phase 55 audit M8 — i18n-aware populate helper.
        from ..constants import llm_prompt_lang_friendly_options

        populate_friendly_combo(self._llm_prompt_lang, llm_prompt_lang_friendly_options)
        llayout.addRow(tr_label("settab.llm.lang"), self._llm_prompt_lang)

        self._llm_budget = QSpinBox()
        self._llm_budget.setRange(*RANGE_LLM_BUDGET)
        self._llm_budget.setValue(DEFAULT_LLM_BUDGET)
        llayout.addRow(tr_label("settab.llm.budget"), self._llm_budget)

        self._llm_output = QSpinBox()
        self._llm_output.setRange(*RANGE_LLM_OUTPUT_TOKENS)
        self._llm_output.setValue(2048)
        llayout.addRow(tr_label("settab.llm.output"), self._llm_output)

        self._llm_timeout = QSpinBox()
        self._llm_timeout.setRange(*RANGE_LLM_TIMEOUT)
        self._llm_timeout.setValue(DEFAULT_LLM_TIMEOUT)
        llayout.addRow(tr_label("settab.llm.timeout"), self._llm_timeout)

        self._llm_max_retries = QSpinBox()
        self._llm_max_retries.setRange(*RANGE_LLM_MAX_RETRIES)
        self._llm_max_retries.setValue(3)
        llayout.addRow(tr_label("settab.llm.max_retries"), self._llm_max_retries)

        body_layout.addWidget(llm)

        # ---- PBDB defaults ----
        pbdb = tr_groupbox("settab.pbdb")
        playout = QFormLayout(pbdb)
        playout.setHorizontalSpacing(SPACE_L)
        playout.setVerticalSpacing(SPACE_S)

        self._use_pbdb = tr_checkbox("settab.pbdb.use", checked=True)
        playout.addRow("", self._use_pbdb)

        self._pbdb_max_occ = QSpinBox()
        self._pbdb_max_occ.setRange(*RANGE_PALEO_OCC)
        self._pbdb_max_occ.setValue(DEFAULT_PALEO_MAX_OCC)
        playout.addRow(tr_label("settab.pbdb.occ"), self._pbdb_max_occ)

        self._pbdb_endpoint = QLineEdit("https://paleobiodb.org/data1.2")
        self._pbdb_endpoint.setPlaceholderText("(leave blank for default)")
        # Phase 56 audit: validate URL format; empty is OK (uses default).
        # PySide6 ≥ 6.5: QRegExpValidator removed; use QRegularExpressionValidator.
        from PySide6.QtCore import QRegularExpression
        from PySide6.QtGui import QRegularExpressionValidator

        self._pbdb_endpoint.setValidator(
            QRegularExpressionValidator(
                QRegularExpression(r"^$|^https?://[^\s/$.?#].[^\s]*$"),
                self._pbdb_endpoint,
            )
        )
        # Phase F-1 (audit 2026-08-20): live-validate. Empty is OK
        # (uses built-in default), but a non-empty non-URL is flagged.
        self._pbdb_endpoint.textChanged.connect(self._on_pbdb_endpoint_changed)
        playout.addRow(tr_label("settab.pbdb.endpoint"), self._pbdb_endpoint)

        body_layout.addWidget(pbdb)

        # ---- Diagnostics ----
        diag = tr_groupbox("settab.diag")
        dlayout = QFormLayout(diag)
        dlayout.setHorizontalSpacing(SPACE_L)
        dlayout.setVerticalSpacing(SPACE_S)

        self._dpi = QSpinBox()
        self._dpi.setRange(*RANGE_DPI)
        self._dpi.setValue(DEFAULT_RENDER_DPI)
        dlayout.addRow(tr_label("settab.diag.dpi"), self._dpi)

        self._save_intermediate = tr_checkbox("settab.diag.save_intermediate")
        dlayout.addRow("", self._save_intermediate)

        self._open_log_btn = tr_button("settab.diag.log_btn")
        self._open_log_btn.clicked.connect(self._open_log_file)
        dlayout.addRow(tr_label("settab.diag.log_label"), self._open_log_btn)

        body_layout.addWidget(diag)

        # ---- YOLO figure detection ----
        self._yolo_gb = tr_groupbox("settab.yolo")
        ylayout = QFormLayout(self._yolo_gb)
        ylayout.setHorizontalSpacing(SPACE_L)
        ylayout.setVerticalSpacing(SPACE_S)

        self._yolo_enable = tr_checkbox("settab.yolo.enable")
        # Audit 2026-07-26 M4: do NOT disable the parent groupbox - the
        # checkbox lives inside _yolo_gb, so setEnabled(False) on the
        # groupbox would lock the user out of re-enabling YOLO (the
        # 306e427 "fix" regression). Disable only the child inputs.
        self._yolo_enable.toggled.connect(self._sync_yolo_children_enabled)
        ylayout.addRow("", self._yolo_enable)

        # audit 2026-10-22 (defect 1): the default is EMPTY — the
        # shipped constant pointed at a model file that is not in the
        # repository, which made every save fail (see
        # ``_DEFAULT_YOLO_MODEL_PATH``). The path is only validated
        # when the YOLO checkbox is ON.
        self._yolo_model_path = QLineEdit(_DEFAULT_YOLO_MODEL_PATH)
        self._yolo_model_path.setPlaceholderText(_YOLO_MODEL_PLACEHOLDER)
        # Phase F-1 (audit 2026-08-20): live-validate the path on every
        # keystroke so the user sees a red border + warning tooltip when
        # they type a bad path. Save() also re-validates defensively.
        self._yolo_model_path.textChanged.connect(self._on_yolo_model_path_changed)
        yolo_row = QHBoxLayout()
        yolo_row.setSpacing(SPACE_S)
        yolo_row.addWidget(self._yolo_model_path, 1)
        self._yolo_browse_btn = tr_button("settab.yolo.browse")
        self._yolo_browse_btn.clicked.connect(
            lambda: self._pick_file(
                self._yolo_model_path,
                "settab.yolo.model_path",
                "YOLO model (*.pt *.pth);;All files (*)",
            )
        )
        yolo_row.addWidget(self._yolo_browse_btn)
        ylayout.addRow(tr_label("settab.yolo.model_path"), yolo_row)

        self._yolo_conf = QDoubleSpinBox()
        self._yolo_conf.setRange(*RANGE_YOLO_CONF)
        self._yolo_conf.setDecimals(2)
        self._yolo_conf.setSingleStep(0.05)
        self._yolo_conf.setValue(DEFAULT_YOLO_CONF)
        ylayout.addRow(tr_label("settab.yolo.conf"), self._yolo_conf)

        self._yolo_iou = QDoubleSpinBox()
        self._yolo_iou.setRange(*RANGE_YOLO_IOU)
        self._yolo_iou.setDecimals(2)
        self._yolo_iou.setSingleStep(0.05)
        self._yolo_iou.setValue(DEFAULT_YOLO_IOU)
        ylayout.addRow(tr_label("settab.yolo.iou"), self._yolo_iou)

        body_layout.addWidget(self._yolo_gb)

        # ---- Action bar ----
        actions = QHBoxLayout()
        actions.setSpacing(SPACE_S)
        actions.addStretch(1)

        reset_btn = tr_button("settab.reset")
        reset_btn.setProperty("class", "flat")
        reset_btn.clicked.connect(self._reset_defaults)
        actions.addWidget(reset_btn)

        save_btn = tr_button("settab.save")
        save_btn.setProperty("class", "primary")
        save_btn.clicked.connect(self._save)
        actions.addWidget(save_btn)

        body_layout.addLayout(actions)

        # body fills the tab and becomes scrollable when the window
        # is shorter than the body.
        scroll.setWidget(body)
        outer.addWidget(scroll)

        # minimum height so the value is visible. This runs once
        # at construction; for runtime dynamic widgets, call
        # ``_normalise_input_heights()`` after adding them.
        self._normalise_input_heights()

    def _build_file_row(self, line_edit: QLineEdit, kind: str) -> QHBoxLayout:
        """Build a QLineEdit + browse button row."""
        row = QHBoxLayout()
        row.setSpacing(SPACE_S)
        row.addWidget(line_edit, 1)
        btn = tr_button("common.browse")
        btn.clicked.connect(lambda: self._pick_dir(line_edit, kind))
        row.addWidget(btn)
        return row

    def _pick_dir(self, line_edit: QLineEdit, kind: str) -> None:
        # Phase 54 audit m20 — ``str(__file__)`` is a .py file path
        # inside the source tree; handing it to a directory chooser
        # was a small bug. Fall back to the user's home directory,
        # which is a sensible default for "where do I want to point
        # the PDF folder" dialogs.
        from pathlib import Path

        initial = line_edit.text()
        # Validate the saved path still exists; fall back to home if not.
        if not initial or not Path(initial).is_dir():
            initial = str(Path.home())
        path = QFileDialog.getExistingDirectory(
            self,
            i18n._tr("common.choose_dir").format(kind=kind),
            initial,
        )
        if path:
            line_edit.setText(path)

    def _pick_file(self, line_edit: QLineEdit, file_kind: str, file_filter: str) -> None:
        """Open a file picker dialog for a specific file type."""
        from pathlib import Path

        initial = line_edit.text()
        if not initial or not Path(initial).is_file():
            initial = str(Path.home())
        path, _ = QFileDialog.getOpenFileName(
            self,
            i18n._tr(file_kind),
            initial,
            file_filter,
        )
        if path:
            line_edit.setText(path)

    def _open_log_file(self) -> None:
        import os
        import subprocess
        import sys

        from ..utils import LOG_FILE_NAME

        # Phase F-3 MINOR: the log directory was a hard-coded string
        # ``~/.cache/rlpe/gui/`` which would silently drift if the
        # path ever changed. Compute it via ``platformdirs`` when
        # available and fall back to the legacy path otherwise.
        try:
            from platformdirs import user_log_dir as _user_log_dir

            # ``roaming=`` was added in platformdirs 4.x; older 3.x
            # releases don't accept it. ``type: ignore[call-arg]`` lets
            # mypy stay quiet across both versions without an import-
            # time version probe.
            log_dir = Path(_user_log_dir("rlpe", "RLPE", roaming=False))  # type: ignore[call-arg]
        except ImportError:
            log_dir = Path(os.path.expanduser("~/.cache/rlpe/gui"))
        log_path = log_dir / LOG_FILE_NAME
        try:
            # subprocess.Popen is always available — no hasattr check.
            if sys.platform == "darwin":
                subprocess.Popen(["open", log_path])
            elif sys.platform.startswith("win"):
                os.startfile(log_path)  # type: ignore[attr-defined]
            else:
                subprocess.Popen(["xdg-open", log_path])
            QMessageBox.information(
                self,
                i18n._tr("settab.diag.log_btn"),
                i18n._tr("settab.log.path").format(path=log_path),
            )
        except Exception as exc:
            QMessageBox.warning(
                self,
                i18n._tr("settab.diag.log_btn"),
                i18n._tr("settab.log.open_fail").format(error=exc, path=log_path),
            )

    def _sync_yolo_children_enabled(self, checked: bool) -> None:
        """Toggle only the YOLO child inputs, not the groupbox itself.

        Audit 2026-07-26 M4: the previous ``setEnabled`` on ``_yolo_gb``
        disabled the checkbox too (it is a child of the groupbox),
        locking users out of re-enabling YOLO after unchecking it.

        audit 2026-10-22 (defect 1): the model-path field and its
        browse button used to be disabled together with the two
        threshold spinboxes while YOLO was off. The path is a plain
        *file* setting: the operator must be able to edit it — and to
        CLEAR it (e.g. to get rid of a stale, non-existent path) —
        without first enabling YOLO. A disabled field cannot be
        cleared, so the stale value could never be removed. Both stay
        editable now; only the numeric thresholds follow the checkbox.
        """
        for w in (self._yolo_conf, self._yolo_iou):
            w.setEnabled(bool(checked))
        self._yolo_model_path.setEnabled(True)
        self._yolo_browse_btn.setEnabled(True)

    def _mark_lineedit_invalid(self, le: QLineEdit, message: str) -> None:
        """Apply the invalid-red QSS + tooltip to a QLineEdit."""
        le.setStyleSheet(self._INVALID_BORDER_QSS)
        le.setToolTip(message)

    def _mark_lineedit_valid(self, le: QLineEdit) -> None:
        """Reset the QLineEdit to the default QSS (clears the red border)."""
        le.setStyleSheet(self._VALID_BORDER_QSS)
        le.setToolTip("")

    def _on_yolo_model_path_changed(self, text: str) -> None:
        """Live-validate the YOLO model path on every keystroke.

        Empty is treated as valid (YOLO is optional). Any non-empty
        value must pass ``_validate_yolo_model_path`` — otherwise we
        paint a red border so the user knows before clicking Save.
        """
        if not text.strip():
            self._mark_lineedit_valid(self._yolo_model_path)
            return
        if _validate_yolo_model_path(text) is None:
            self._mark_lineedit_invalid(
                self._yolo_model_path,
                "YOLO model file does not exist or has an unsupported "
                "extension. Allowed: .pt, .pth, .onnx, .weights",
            )
        else:
            self._mark_lineedit_valid(self._yolo_model_path)

    def _on_grobid_url_changed(self, text: str) -> None:
        """Live-validate the GROBID URL on every keystroke."""
        if _validate_api_url(text, allow_empty=False) is None:
            self._mark_lineedit_invalid(
                self._grobid_url,
                "GROBID URL must be a valid http(s) URL.",
            )
        else:
            self._mark_lineedit_valid(self._grobid_url)

    def _on_pbdb_endpoint_changed(self, text: str) -> None:
        """Live-validate the PBDB endpoint on every keystroke.

        Empty is OK (uses built-in default); a non-empty value must
        be a valid http(s) URL.
        """
        if not text.strip():
            self._mark_lineedit_valid(self._pbdb_endpoint)
            return
        if _validate_api_url(text, allow_empty=True) is None:
            self._mark_lineedit_invalid(
                self._pbdb_endpoint,
                "PBDB endpoint must be empty (uses default) or a valid http(s) URL.",
            )
        else:
            self._mark_lineedit_valid(self._pbdb_endpoint)

    def _on_ocr_lang_changed(self, text: str) -> None:
        """Live-validate OCR language list against the allow-list.

        The shape regex is enforced by the QValidator on the
        QLineEdit; this handler enforces *content*.
        """
        if _validate_ocr_lang(text) is None:
            self._mark_lineedit_invalid(
                self._ocr_lang,
                "OCR language list contains an unknown code. "
                "Expected comma-separated ISO codes (en, ch_sim, ch_tra, "
                "ja, ko, fr, de, ru).",
            )
        else:
            self._mark_lineedit_valid(self._ocr_lang)

    def _on_lang_change(self, idx: int) -> None:
        lang = self._lang_combo.itemData(idx)
        if not lang:
            return
        i18n.set_language(lang)
        # uses the same language. This is a live preference (no
        # Save button click required).
        self._qsettings.setValue("ui/language", lang)
        self._qsettings.sync()
        # Phase 37 audit fix: ``self.parent()`` is the QTabWidget's
        # tab page wrapper, NOT the MainWindow. The MainWindow owns
        # ``_tabs``. Walk up the parent chain with ``self.window()``
        # (returns the top-level QWidget) which is always the
        # MainWindow for a normal QMainWindow GUI.
        win = self.window()
        if win is not None and hasattr(win, "_tabs"):
            for i in range(win._tabs.count()):
                w = win._tabs.widget(i)
                # already register an i18n listener that calls their
                # own _refresh_texts via i18n.set_language listeners —
                # so we don't need to manually walk and call. But
                # call _refresh_texts() explicitly here as a belt-and-
                # suspenders fallback in case a tab hasn't registered
                # a listener yet.
                if hasattr(w, "_refresh_texts"):
                    try:
                        w._refresh_texts()
                    except Exception:
                        pass
        # No-op theme refresh (keep current theme).
        from PySide6.QtWidgets import QApplication

        app = QApplication.instance()
        if app is not None and hasattr(self, "_theme_combo"):
            # name; _compat.apply_theme() needs "light" / "dark" / "system",
            # not "浅色" / "深色" / "跟随系统".
            theme_code = self._theme_combo.currentData() or self._theme_combo.currentText()
            _compat.apply_theme(app, theme_code)

    def _on_theme_change(self, theme: str) -> None:
        from PySide6.QtWidgets import QApplication

        app = QApplication.instance()
        if app is not None:
            _compat.apply_theme(app, theme)

    def _normalise_input_heights(self, min_height: int = 32) -> None:
        """Phase 34/35/36: clamp every input widget's minimum height.

        QFormLayout collapses a row to the height of its smallest
        child, so a QSpinBox with default 22-px height clips the value
        text in the QSS dark theme and at 150% DPI. This walks all
        descendants once after _build_ui() and forces each input
        widget (SpinBox / DoubleSpinBox / ComboBox / LineEdit /
        PushButton / CheckBox) to have a minimum height of ``min_height``.

        Phase 35 added QCheckBox — long checkbox labels such as
        "Enable PBDB enrichment (taxonomy + occurrences)" or
        "Save intermediate panels (large disk usage)" would otherwise
        wrap / clip at the QSS-imposed 22-px checkbox height.

        Phase 36 also patches ``sizeHint()`` so QFormLayout's row
        calculation uses ``min_height`` rather than the widget's
        intrinsic 22-26 px height. Without this, ``setMinimumHeight(30)``
        is ignored when computing row heights because Qt layouts read
        ``sizeHint()`` first.
        """
        for w in self.findChildren(QWidget):
            if isinstance(
                w,
                (QSpinBox, QDoubleSpinBox, QComboBox, QLineEdit, QPushButton, QCheckBox),
            ):
                if w.minimumHeight() < min_height:
                    w.setMinimumHeight(min_height)
                _ensure_size_hint(w, min_height)

    def _refresh_texts(self) -> None:
        # Re-translate the appearance + section labels.
        # Most settings widgets are QLabel/QComboBox/QLineEdit and
        # would be retexted by the global i18n._apply_registry()
        # sweep; this method exists so the parent MainWindow can
        # call back into us after a language switch.
        # + app.version so the ZH title says "RLPE - 放射虫图版提取系统"
        # rather than the EN constant. ``APP_NAME`` and ``APP_VERSION``
        # are language-independent (e.g. version numbers) so we use
        # them as-is.
        for w in self.findChildren(QLabel):
            if w.objectName() == "settab.title":
                w.setText(
                    i18n._tr("settab.title").format(
                        app=i18n._tr("app.name"),
                        version=APP_VERSION,
                    )
                )
