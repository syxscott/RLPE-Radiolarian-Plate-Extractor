"""Public RunTab assembly."""

from __future__ import annotations

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QWidget,
)

from .form import _RunFormMixin
from .runtime import _RunRuntimeMixin
from .settings import _RunSettingsMixin


class RunTab(_RunFormMixin, _RunSettingsMixin, _RunRuntimeMixin, QWidget):
    """First tab — configure + start a single-paper pipeline run."""

    job_started = Signal(str, str, str)  # job_id, pdf_path, output_dir
    job_progress = Signal(str, int, int, str)  # job_id, cur, total, msg
    job_finished = Signal(str, list)  # job_id, results
    job_failed = Signal(str, str)  # job_id, error
    job_cancelled = Signal(str, list)  # job_id, rows collected so far
