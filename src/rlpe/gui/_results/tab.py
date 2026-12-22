"""Public ResultsTab assembly."""

from __future__ import annotations

from PySide6.QtWidgets import (
    QWidget,
)

from .details import _ResultsDetailsMixin
from .export import _ResultsExportMixin
from .lifecycle import _ResultsLifecycleMixin
from .table import _ResultsTableMixin
from .verification import _ResultsVerificationMixin


class ResultsTab(
    _ResultsLifecycleMixin,
    _ResultsTableMixin,
    _ResultsDetailsMixin,
    _ResultsExportMixin,
    _ResultsVerificationMixin,
    QWidget,
):
    """Row-by-row results browser with image preview + detail panel."""
