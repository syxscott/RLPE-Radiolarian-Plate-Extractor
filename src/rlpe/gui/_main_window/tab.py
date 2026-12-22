"""Public MainWindow assembly."""

from __future__ import annotations

from PySide6.QtWidgets import (
    QMainWindow,
)

from .batch import _MainWindowBatchMixin
from .jobs import _MainWindowJobsMixin
from .lifecycle import _MainWindowLifecycleMixin
from .settings import _MainWindowSettingsMixin
from .ui import _MainWindowUiMixin


class MainWindow(
    _MainWindowUiMixin,
    _MainWindowSettingsMixin,
    _MainWindowJobsMixin,
    _MainWindowBatchMixin,
    _MainWindowLifecycleMixin,
    QMainWindow,
):
    """Top-level window for the RLPE GUI."""
