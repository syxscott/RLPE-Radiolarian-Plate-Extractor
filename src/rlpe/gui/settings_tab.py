"""Compatibility facade for :mod:`rlpe.gui.settings_tab`."""

from __future__ import annotations

from pathlib import Path as Path
from typing import Any as Any
from urllib.parse import urlparse as urlparse

from PySide6.QtCore import QSettings as QSettings
from PySide6.QtCore import Qt as Qt
from PySide6.QtCore import Signal as Signal
from PySide6.QtWidgets import (
    QCheckBox as QCheckBox,
)
from PySide6.QtWidgets import (
    QComboBox as QComboBox,
)
from PySide6.QtWidgets import (
    QDoubleSpinBox as QDoubleSpinBox,
)
from PySide6.QtWidgets import (
    QFileDialog as QFileDialog,
)
from PySide6.QtWidgets import (
    QFormLayout as QFormLayout,
)
from PySide6.QtWidgets import (
    QHBoxLayout as QHBoxLayout,
)
from PySide6.QtWidgets import (
    QLabel as QLabel,
)
from PySide6.QtWidgets import (
    QLineEdit as QLineEdit,
)
from PySide6.QtWidgets import (
    QMessageBox as QMessageBox,
)
from PySide6.QtWidgets import (
    QPushButton as QPushButton,
)
from PySide6.QtWidgets import (
    QScrollArea as QScrollArea,
)
from PySide6.QtWidgets import (
    QSpinBox as QSpinBox,
)
from PySide6.QtWidgets import (
    QVBoxLayout as QVBoxLayout,
)
from PySide6.QtWidgets import (
    QWidget as QWidget,
)

from . import i18n as i18n
from ._settings.tab import SettingsTab as SettingsTab
from ._settings.validators import (
    _ALLOWED_OCR_LANGS as _ALLOWED_OCR_LANGS,
)
from ._settings.validators import (
    _DEFAULT_YOLO_MODEL_PATH as _DEFAULT_YOLO_MODEL_PATH,
)
from ._settings.validators import (
    _YOLO_ALLOWED_EXTS as _YOLO_ALLOWED_EXTS,
)
from ._settings.validators import (
    _YOLO_MODEL_PLACEHOLDER as _YOLO_MODEL_PLACEHOLDER,
)
from ._settings.validators import (
    _validate_api_url as _validate_api_url,
)
from ._settings.validators import (
    _validate_ocr_lang as _validate_ocr_lang,
)
from ._settings.validators import (
    _validate_yolo_model_path as _validate_yolo_model_path,
)
from .constants import (
    APP_AUTHOR as APP_AUTHOR,
)
from .constants import (
    APP_NAME as APP_NAME,
)
from .constants import (
    APP_VERSION as APP_VERSION,
)
from .constants import (
    COMBO_MIN_WIDTH as COMBO_MIN_WIDTH,
)
from .constants import (
    DEFAULT_GROBID_MAX_RETRIES as DEFAULT_GROBID_MAX_RETRIES,
)
from .constants import (
    DEFAULT_GROBID_TIMEOUT as DEFAULT_GROBID_TIMEOUT,
)
from .constants import (
    DEFAULT_GROBID_URL as DEFAULT_GROBID_URL,
)
from .constants import (
    DEFAULT_LLM_BACKEND as DEFAULT_LLM_BACKEND,
)
from .constants import (
    DEFAULT_LLM_BUDGET as DEFAULT_LLM_BUDGET,
)
from .constants import (
    DEFAULT_LLM_MAX_RETRIES as DEFAULT_LLM_MAX_RETRIES,
)
from .constants import (
    DEFAULT_LLM_PROMPT_LANG as DEFAULT_LLM_PROMPT_LANG,
)
from .constants import (
    DEFAULT_LLM_TIMEOUT as DEFAULT_LLM_TIMEOUT,
)
from .constants import (
    DEFAULT_OCR_LANG as DEFAULT_OCR_LANG,
)
from .constants import (
    DEFAULT_PALEO_MAX_OCC as DEFAULT_PALEO_MAX_OCC,
)
from .constants import (
    DEFAULT_RENDER_DPI as DEFAULT_RENDER_DPI,
)
from .constants import (
    DEFAULT_THEME as DEFAULT_THEME,
)
from .constants import (
    DEFAULT_YOLO_CONF as DEFAULT_YOLO_CONF,
)
from .constants import (
    DEFAULT_YOLO_IOU as DEFAULT_YOLO_IOU,
)
from .constants import (
    OCR_LANGUAGE_OPTIONS as OCR_LANGUAGE_OPTIONS,
)
from .constants import (
    QS_KEY_LAST_DIR as QS_KEY_LAST_DIR,
)
from .constants import (
    QS_KEY_LAST_EXPORT_DIR as QS_KEY_LAST_EXPORT_DIR,
)
from .constants import (
    QS_KEY_THEME as QS_KEY_THEME,
)
from .constants import (
    RANGE_CAPTION_WINDOW as RANGE_CAPTION_WINDOW,
)
from .constants import (
    RANGE_DPI as RANGE_DPI,
)
from .constants import (
    RANGE_GROBID_MAX_RETRIES as RANGE_GROBID_MAX_RETRIES,
)
from .constants import (
    RANGE_GROBID_TIMEOUT as RANGE_GROBID_TIMEOUT,
)
from .constants import (
    RANGE_LLM_BUDGET as RANGE_LLM_BUDGET,
)
from .constants import (
    RANGE_LLM_MAX_RETRIES as RANGE_LLM_MAX_RETRIES,
)
from .constants import (
    RANGE_LLM_OUTPUT_TOKENS as RANGE_LLM_OUTPUT_TOKENS,
)
from .constants import (
    RANGE_LLM_TIMEOUT as RANGE_LLM_TIMEOUT,
)
from .constants import (
    RANGE_OD_CAPTION_WINDOW as RANGE_OD_CAPTION_WINDOW,
)
from .constants import (
    RANGE_PALEO_OCC as RANGE_PALEO_OCC,
)
from .constants import (
    RANGE_YOLO_CONF as RANGE_YOLO_CONF,
)
from .constants import (
    RANGE_YOLO_IOU as RANGE_YOLO_IOU,
)
from .constants import (
    THEME_DARK as THEME_DARK,
)
from .constants import (
    THEME_LIGHT as THEME_LIGHT,
)
from .constants import (
    THEME_SYSTEM as THEME_SYSTEM,
)
from .i18n_widgets import (
    _ensure_size_hint as _ensure_size_hint,
)
from .i18n_widgets import (
    tr_button as tr_button,
)
from .i18n_widgets import (
    tr_checkbox as tr_checkbox,
)
from .i18n_widgets import (
    tr_combobox as tr_combobox,
)
from .i18n_widgets import (
    tr_groupbox as tr_groupbox,
)
from .i18n_widgets import (
    tr_label as tr_label,
)
from .styles import (
    SPACE_L as SPACE_L,
)
from .styles import (
    SPACE_M as SPACE_M,
)
from .styles import (
    SPACE_S as SPACE_S,
)
from .styles import (
    apply_theme as apply_theme,
)
from .utils import get_gui_logger as get_gui_logger

_validate_yolo_model_path.__module__ = __name__
_validate_api_url.__module__ = __name__
_validate_ocr_lang.__module__ = __name__
SettingsTab.__module__ = __name__
