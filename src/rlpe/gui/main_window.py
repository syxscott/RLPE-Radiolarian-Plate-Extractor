"""Compatibility facade for :mod:`rlpe.gui.main_window`."""

from __future__ import annotations

import re as re
import time as time
from pathlib import Path as Path
from typing import Any as Any

from PySide6.QtCore import (
    QObject as QObject,
)
from PySide6.QtCore import (
    QSettings as QSettings,
)
from PySide6.QtCore import (
    Qt as Qt,
)
from PySide6.QtCore import (
    QThread as QThread,
)
from PySide6.QtCore import (
    QTimer as QTimer,
)
from PySide6.QtCore import (
    Signal as Signal,
)
from PySide6.QtGui import (
    QCloseEvent as QCloseEvent,
)
from PySide6.QtGui import (
    QColor as QColor,
)
from PySide6.QtGui import (
    QIcon as QIcon,
)
from PySide6.QtGui import (
    QKeySequence as QKeySequence,
)
from PySide6.QtGui import (
    QPainter as QPainter,
)
from PySide6.QtGui import (
    QPixmap as QPixmap,
)
from PySide6.QtWidgets import (
    QApplication as QApplication,
)
from PySide6.QtWidgets import (
    QFileDialog as QFileDialog,
)
from PySide6.QtWidgets import (
    QLabel as QLabel,
)
from PySide6.QtWidgets import (
    QMainWindow as QMainWindow,
)
from PySide6.QtWidgets import (
    QMessageBox as QMessageBox,
)
from PySide6.QtWidgets import (
    QProgressBar as QProgressBar,
)
from PySide6.QtWidgets import (
    QStatusBar as QStatusBar,
)
from PySide6.QtWidgets import (
    QTabWidget as QTabWidget,
)
from PySide6.QtWidgets import (
    QToolBar as QToolBar,
)
from PySide6.QtWidgets import (
    QWidget as QWidget,
)

from . import i18n as i18n
from ._main_window.helpers import (
    _make_app_icon as _make_app_icon,
)
from ._main_window.helpers import (
    _retry_export_root as _retry_export_root,
)
from ._main_window.tab import MainWindow as MainWindow
from ._main_window.workers import _BatchExportWorker as _BatchExportWorker
from .api_tab import ApiTab as ApiTab
from .batch_dialog import BatchDialog as BatchDialog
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
    MAIN_WINDOW_DEFAULT_SIZE as MAIN_WINDOW_DEFAULT_SIZE,
)
from .constants import (
    MAIN_WINDOW_MIN_SIZE as MAIN_WINDOW_MIN_SIZE,
)
from .constants import (
    QS_KEY_GEOMETRY as QS_KEY_GEOMETRY,
)
from .constants import (
    QS_KEY_LAST_DIR as QS_KEY_LAST_DIR,
)
from .constants import (
    QS_KEY_LAST_EXPORT_DIR as QS_KEY_LAST_EXPORT_DIR,
)
from .constants import (
    QS_KEY_STATE as QS_KEY_STATE,
)
from .constants import (
    QS_KEY_THEME as QS_KEY_THEME,
)
from .constants import (
    STATUS_DONE as STATUS_DONE,
)
from .constants import (
    STATUS_QUEUED as STATUS_QUEUED,
)
from .constants import (
    STATUS_RUNNING as STATUS_RUNNING,
)
from .constants import (
    TAB_API as TAB_API,
)
from .constants import (
    TAB_JOBS as TAB_JOBS,
)
from .constants import (
    TAB_RESULTS as TAB_RESULTS,
)
from .constants import (
    TAB_RUN as TAB_RUN,
)
from .constants import (
    TAB_SETTINGS as TAB_SETTINGS,
)
from .constants import (
    THEME_LIGHT as THEME_LIGHT,
)
from .jobs_tab import JobRecord as JobRecord
from .jobs_tab import JobsTab as JobsTab
from .results_tab import ResultsTab as ResultsTab
from .run_tab import RunTab as RunTab
from .settings_tab import SettingsTab as SettingsTab
from .styles import apply_theme as apply_theme
from .thread_lifecycle import (
    detach_thread as detach_thread,
)
from .thread_lifecycle import (
    is_detached as is_detached,
)
from .thread_lifecycle import (
    wait_for_thread as wait_for_thread,
)
from .utils import get_gui_logger as get_gui_logger
from .utils import is_macos as is_macos
from .utils import is_windows as is_windows

_make_app_icon.__module__ = __name__
_retry_export_root.__module__ = __name__
_BatchExportWorker.__module__ = __name__
MainWindow.__module__ = __name__
