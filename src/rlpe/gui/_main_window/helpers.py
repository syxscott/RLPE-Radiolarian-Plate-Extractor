"""Focused helpers for MainWindow."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import (
    Qt,
)
from PySide6.QtGui import (
    QColor,
    QIcon,
    QPainter,
    QPixmap,
)


def _make_app_icon() -> QIcon:
    """Build a simple programmatic app icon (no PNG asset needed).

    We draw a microscope-on-circle SVG to avoid shipping binary
    assets. The icon is rendered into a QPixmap at the requested
    size so it works on all platforms including the system tray.
    """
    from PySide6.QtCore import QRectF

    pm = QPixmap(64, 64)
    pm.fill(Qt.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.Antialiasing)
    # Background circle
    p.setBrush(QColor("#1f77b4"))
    p.setPen(QColor("#14507a"))
    p.drawEllipse(QRectF(2, 2, 60, 60))
    # Inner accent
    p.setPen(QColor("#ffffff"))
    f = p.font()
    f.setPointSize(28)
    f.setBold(True)
    p.setFont(f)
    p.drawText(QRectF(0, 0, 64, 64), Qt.AlignCenter, "R")
    p.end()
    return QIcon(pm)


def _retry_export_root(job_output_dir: str) -> str:
    """Derive the Run tab's export root from a job's recorded output dir.

    2026-10-21 (B13): the retry handler restored the PDF and the
    settings but NOT the output directory, so a retried job was
    written to whatever folder the Run tab happened to be pointing at
    instead of the failed job's own folder.

    The Run tab's ``_out_edit`` holds the EXPORT ROOT and appends
    ``/work`` itself (``RunTab._on_start``:
    ``output_dir = str(out_path / "work")``), while
    ``JobRecord.output_dir`` stores the resolved results directory.
    The shapes recorded in the wild are ``<root>/work`` (GUI-launched
    job), ``<root>/work/output`` (batch placeholder) and
    ``<root>/output`` (on-disk job scan), so the export root is
    recovered by stripping the known trailing ``output`` / ``work``
    components.
    """
    if not job_output_dir:
        return ""
    p = Path(job_output_dir)
    if p.name == "output":
        p = p.parent
    if p.name == "work":
        p = p.parent
    return str(p)
