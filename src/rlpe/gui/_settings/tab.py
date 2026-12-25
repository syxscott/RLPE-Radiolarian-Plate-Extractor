"""Public SettingsTab assembly."""

from __future__ import annotations

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QWidget,
)

from ..constants import (
    QS_KEY_THEME,
)
from .form import _SettingsFormMixin
from .persistence import _SettingsPersistenceMixin


class SettingsTab(_SettingsFormMixin, _SettingsPersistenceMixin, QWidget):
    """Application-wide configuration tab."""

    settings_changed = Signal()  # emitted when settings saved (so other tabs refresh)
    _INVALID_BORDER_COLOR = "#dc3545"
    _INVALID_BORDER_QSS = (
        f"QLineEdit {{ border: 2px solid {_INVALID_BORDER_COLOR}; border-radius: 3px; }}"
    )
    _VALID_BORDER_QSS = "QLineEdit {}"
    _OWNED_QSETTINGS_KEYS: tuple[str, ...] = (
        QS_KEY_THEME,
        "grobid_url",
        "grobid_max_retries",
        "grobid_timeout",
        "ocr_backend",
        "ocr_lang",
        "caption_window",
        "od_caption_window",
        "hardware_profile",
        "llm_backend",
        "data_outbound_policy",
        "llm_prompt_lang",
        "llm_thinking_budget",
        "llm_max_output_tokens",
        "llm_timeout_sec",
        "llm_max_retries",
        "use_paleodb",
        "paleodb_max_occurrences",
        "paleodb_endpoint",
        "render_dpi",
        "save_intermediate",
        "use_yolo_figures",
        "yolo_model_path",
        "yolo_conf_threshold",
        "yolo_iou_threshold",
    )
