"""Compatibility facade for :mod:`rlpe.gui.jobs_tab`."""

from __future__ import annotations

import collections as collections
import json as json
import time as time
from dataclasses import dataclass as dataclass
from dataclasses import field as field
from pathlib import Path as Path
from typing import Any as Any
from typing import Final as Final

from PySide6.QtCore import Qt as Qt
from PySide6.QtCore import QThread as QThread
from PySide6.QtCore import QUrl as QUrl
from PySide6.QtCore import Signal as Signal
from PySide6.QtGui import QAction as QAction
from PySide6.QtGui import QColor as QColor
from PySide6.QtGui import QDesktopServices as QDesktopServices
from PySide6.QtWidgets import (
    QAbstractItemView as QAbstractItemView,
)
from PySide6.QtWidgets import (
    QApplication as QApplication,
)
from PySide6.QtWidgets import (
    QFileDialog as QFileDialog,
)
from PySide6.QtWidgets import (
    QHBoxLayout as QHBoxLayout,
)
from PySide6.QtWidgets import (
    QHeaderView as QHeaderView,
)
from PySide6.QtWidgets import (
    QMenu as QMenu,
)
from PySide6.QtWidgets import (
    QMessageBox as QMessageBox,
)
from PySide6.QtWidgets import (
    QStyle as QStyle,
)
from PySide6.QtWidgets import (
    QStyledItemDelegate as QStyledItemDelegate,
)
from PySide6.QtWidgets import (
    QStyleOptionProgressBar as QStyleOptionProgressBar,
)
from PySide6.QtWidgets import (
    QTableWidget as QTableWidget,
)
from PySide6.QtWidgets import (
    QTableWidgetItem as QTableWidgetItem,
)
from PySide6.QtWidgets import (
    QVBoxLayout as QVBoxLayout,
)
from PySide6.QtWidgets import (
    QWidget as QWidget,
)

from . import i18n as i18n
from ._jobs.delegates import _ProgressCellDelegate as _ProgressCellDelegate
from ._jobs.models import (
    _STATUS_BG_COLORS as _STATUS_BG_COLORS,
)
from ._jobs.models import (
    MAX_JOBS as MAX_JOBS,
)
from ._jobs.models import (
    MAX_JSONL_SIZE as MAX_JSONL_SIZE,
)
from ._jobs.models import (
    MAX_LINE_SIZE as MAX_LINE_SIZE,
)
from ._jobs.models import (
    JobRecord as JobRecord,
)
from ._jobs.tab import JobsTab as JobsTab
from ._jobs.workers import (
    _DiskScanWorker as _DiskScanWorker,
)
from ._jobs.workers import (
    _JobsExportWorker as _JobsExportWorker,
)
from ._jobs.workers import (
    _PendingDiskScan as _PendingDiskScan,
)
from .constants import (
    MAX_RECENT_JOBS_IN_LIST as MAX_RECENT_JOBS_IN_LIST,
)
from .constants import (
    STATUS_CANCELLED as STATUS_CANCELLED,
)
from .constants import (
    STATUS_DONE as STATUS_DONE,
)
from .constants import (
    STATUS_FAILED as STATUS_FAILED,
)
from .constants import (
    STATUS_QUEUED as STATUS_QUEUED,
)
from .constants import (
    STATUS_RUNNING as STATUS_RUNNING,
)
from .i18n_widgets import tr_button as tr_button
from .i18n_widgets import tr_label as tr_label
from .styles import SPACE_M as SPACE_M
from .styles import SPACE_S as SPACE_S
from .thread_lifecycle import detach_thread as detach_thread
from .thread_lifecycle import wait_for_thread as wait_for_thread
from .utils import (
    fmt_count as fmt_count,
)
from .utils import (
    fmt_duration as fmt_duration,
)
from .utils import (
    get_gui_logger as get_gui_logger,
)
from .utils import (
    short_path as short_path,
)

JobRecord.__module__ = __name__
_PendingDiskScan.__module__ = __name__
_DiskScanWorker.__module__ = __name__
_JobsExportWorker.__module__ = __name__
JobRecord.__module__ = __name__
_ProgressCellDelegate.__module__ = __name__
JobsTab.__module__ = __name__
