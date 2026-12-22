"""Compatibility facade for :mod:`rlpe.gui.results_tab`."""

from __future__ import annotations

import json as json
import os as os
from pathlib import Path as Path
from typing import Any as Any
from urllib.parse import urlparse as urlparse
from PySide6.QtCore import Qt as Qt, QThread as QThread, Signal as Signal
from PySide6.QtCore import QTimer as QTimer
from PySide6.QtWidgets import (
    QAbstractItemView as QAbstractItemView,
    QApplication as QApplication,
    QFileDialog as QFileDialog,
    QHBoxLayout as QHBoxLayout,
    QHeaderView as QHeaderView,
    QLabel as QLabel,
    QLineEdit as QLineEdit,
    QMessageBox as QMessageBox,
    QSplitter as QSplitter,
    QTableWidget as QTableWidget,
    QTableWidgetItem as QTableWidgetItem,
    QTextBrowser as QTextBrowser,
    QVBoxLayout as QVBoxLayout,
    QWidget as QWidget,
)
from . import i18n as i18n
from .constants import (
    DEFAULT_API_URL as DEFAULT_API_URL,
    INPUT_WIDTH_LONG as INPUT_WIDTH_LONG,
    RESULT_COLUMNS as RESULT_COLUMNS,
)
from .i18n_widgets import tr_button as tr_button, tr_combobox as tr_combobox, tr_label as tr_label
from .image_preview import ImagePreviewWidget as ImagePreviewWidget
from .styles import SPACE_M as SPACE_M, SPACE_S as SPACE_S
from .thread_lifecycle import detach_thread as detach_thread, wait_for_thread as wait_for_thread
from .utils import get_gui_logger as get_gui_logger, html_escape as html_escape

from ._results.helpers import (
    _SCOPE_KEYS as _SCOPE_KEYS,
    _SCOPE_CLASSES as _SCOPE_CLASSES,
    _LINK_SOURCE_PREFIX as _LINK_SOURCE_PREFIX,
    _LINK_SOURCE_CHIP_CLASSES as _LINK_SOURCE_CHIP_CLASSES,
    _LINK_SOURCE_LABEL_KEYS as _LINK_SOURCE_LABEL_KEYS,
    _fmt_float as _fmt_float,
    _LOOPBACK_HOSTS as _LOOPBACK_HOSTS,
    _CAPTION_SNIPPET_MAX as _CAPTION_SNIPPET_MAX,
    _CONFIDENCE_COL_INDEX as _CONFIDENCE_COL_INDEX,
    _row_key as _row_key,
    _DETAIL_BADGE_CSS as _DETAIL_BADGE_CSS,
    _DETAIL_HEADING_COLOR as _DETAIL_HEADING_COLOR,
    _validate_api_url as _validate_api_url,
    _emit_link_source_badge as _emit_link_source_badge,
    _emit_link_summary_badge as _emit_link_summary_badge,
    _OCR_KEYS as _OCR_KEYS,
    _OCR_CLASSES as _OCR_CLASSES,
    _format_bbox as _format_bbox,
)

from ._results.workers import (
    _FlipVerifiedWorker as _FlipVerifiedWorker,
    _ExportWorker as _ExportWorker,
)

from ._results.tab import ResultsTab as ResultsTab

_fmt_float.__module__ = __name__
_row_key.__module__ = __name__
_validate_api_url.__module__ = __name__
_emit_link_source_badge.__module__ = __name__
_emit_link_summary_badge.__module__ = __name__
_format_bbox.__module__ = __name__
_FlipVerifiedWorker.__module__ = __name__
_ExportWorker.__module__ = __name__
ResultsTab.__module__ = __name__
