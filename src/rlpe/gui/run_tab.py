"""Compatibility facade for :mod:`rlpe.gui.run_tab`."""

from __future__ import annotations

import datetime as _dt  # noqa: F401
import functools as functools
import re as re
from pathlib import Path as Path
from typing import Any as Any

from PySide6.QtCore import QRegularExpression as QRegularExpression
from PySide6.QtCore import QUrl as QUrl
from PySide6.QtCore import Signal as Signal
from PySide6.QtGui import (
    QDesktopServices as QDesktopServices,
)
from PySide6.QtGui import (
    QRegularExpressionValidator as QRegularExpressionValidator,
)
from PySide6.QtWidgets import (
    QComboBox as QComboBox,
)
from PySide6.QtWidgets import (
    QFileDialog as QFileDialog,
)
from PySide6.QtWidgets import (
    QFormLayout as QFormLayout,
)
from PySide6.QtWidgets import (
    QFrame as QFrame,
)
from PySide6.QtWidgets import (
    QGridLayout as QGridLayout,
)
from PySide6.QtWidgets import (
    QHBoxLayout as QHBoxLayout,
)
from PySide6.QtWidgets import (
    QLabel as QLabel,
)
from PySide6.QtWidgets import (
    QMessageBox as QMessageBox,
)
from PySide6.QtWidgets import (
    QProgressBar as QProgressBar,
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
from ._run.helpers import _STATUS_LABEL_MAX_LEN as _STATUS_LABEL_MAX_LEN
from ._run.helpers import _URL_RX as _URL_RX
from ._run.tab import RunTab as RunTab
from .constants import (
    BUTTON_MIN_HEIGHT as BUTTON_MIN_HEIGHT,
)
from .constants import (
    BUTTON_PRIMARY_HEIGHT as BUTTON_PRIMARY_HEIGHT,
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
    DEFAULT_LLM_PROMPT_LANG as DEFAULT_LLM_PROMPT_LANG,
)
from .constants import (
    DEFAULT_LLM_TIMEOUT as DEFAULT_LLM_TIMEOUT,
)
from .constants import (
    DEFAULT_OCR_BACKEND as DEFAULT_OCR_BACKEND,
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
    INPUT_WIDTH_LONG as INPUT_WIDTH_LONG,
)
from .constants import (
    INPUT_WIDTH_OCR_LANG as INPUT_WIDTH_OCR_LANG,
)
from .constants import (
    INPUT_WIDTH_PATH as INPUT_WIDTH_PATH,
)
from .constants import (
    INPUT_WIDTH_SHORT as INPUT_WIDTH_SHORT,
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
from .i18n_widgets import (
    tr_button as tr_button,
)
from .i18n_widgets import (
    tr_checkbox as tr_checkbox,
)
from .i18n_widgets import (
    tr_doublespinbox as tr_doublespinbox,
)
from .i18n_widgets import (
    tr_form_row as tr_form_row,
)
from .i18n_widgets import (
    tr_groupbox as tr_groupbox,
)
from .i18n_widgets import (
    tr_label as tr_label,
)
from .i18n_widgets import (
    tr_lineedit as tr_lineedit,
)
from .i18n_widgets import (
    tr_spinbox as tr_spinbox,
)
from .pipeline_worker import PipelineWorker as PipelineWorker
from .styles import SPACE_L as SPACE_L
from .styles import SPACE_M as SPACE_M
from .styles import SPACE_S as SPACE_S
from .thread_lifecycle import detach_thread as detach_thread
from .thread_lifecycle import wait_for_thread as wait_for_thread
from .utils import get_gui_logger as get_gui_logger

RunTab.__module__ = __name__
