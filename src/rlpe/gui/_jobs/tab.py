"""Public JobsTab assembly."""

from __future__ import annotations

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QWidget,
)

from .actions import _JobsActionsMixin
from .disk import _JobsDiskMixin
from .lifecycle import _JobsLifecycleMixin
from .table import _JobsTableMixin


class JobsTab(_JobsTableMixin, _JobsDiskMixin, _JobsActionsMixin, _JobsLifecycleMixin, QWidget):
    """Job queue + history. Updated reactively from ``RunTab`` signals."""

    open_results_requested = Signal(str)  # job_id
    retry_requested = Signal(str)  # job_id
    scan_finished = Signal(list)  # list[JobRecord]
    scan_failed = Signal(str)  # error reason
