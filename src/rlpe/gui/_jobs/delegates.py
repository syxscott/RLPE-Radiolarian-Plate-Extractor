"""Delegates objects for JobsTab."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QApplication,
    QStyle,
    QStyledItemDelegate,
    QStyleOptionProgressBar,
)


class _ProgressCellDelegate(QStyledItemDelegate):
    """Paints a small QProgressBar inside the progress column.

    Delegates to the base class for the cell background + selection
    state, then overlays a progress bar on top.
    """

    def paint(self, painter, option, index) -> None:  # type: ignore[override]
        # Delegate to the base class for the cell background +
        # selection state. This is what Qt's docs say is required
        # for custom delegates.
        super().paint(painter, option, index)
        # Now overlay a progress bar.
        painter.save()
        try:
            progress_bar_option = QStyleOptionProgressBar()
            progress_bar_option.rect = option.rect
            progress_bar_option.state = option.state
            progress_bar_option.palette = option.palette
            progress_bar_option.minimum = 0
            progress_bar_option.maximum = max(1, index.data(Qt.UserRole) or 0)
            progress_bar_option.progress = index.data(Qt.UserRole + 1) or 0
            progress_bar_option.text = (
                f"{progress_bar_option.progress} / {progress_bar_option.maximum}"
            )
            progress_bar_option.textVisible = True
            # CE_ProgressBar (value 10) is the correct ControlElement for
            # QStyle.drawControl — not PrimitiveElement which doesn't exist.
            QApplication.style().drawControl(
                QStyle.CE_ProgressBar,
                progress_bar_option,
                painter,
            )
        finally:
            painter.restore()
