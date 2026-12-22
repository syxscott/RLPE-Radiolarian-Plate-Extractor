"""Focused helpers for JobsTab."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Final

from PySide6.QtGui import (
    QColor,
)

from ..constants import (
    STATUS_CANCELLED,
    STATUS_DONE,
    STATUS_FAILED,
    STATUS_QUEUED,
    STATUS_RUNNING,
)

MAX_JOBS: Final[int] = 500

MAX_JSONL_SIZE: Final[int] = 100 * 1024 * 1024  # 100 MB

MAX_LINE_SIZE: Final[int] = 1 * 1024 * 1024  # 1 MB

_STATUS_BG_COLORS: Final[dict[str, QColor]] = {
    STATUS_RUNNING: QColor("#d6e4ff"),
    STATUS_DONE: QColor("#d8f5d0"),
    STATUS_FAILED: QColor("#ffe0e0"),
    STATUS_CANCELLED: QColor("#ffe9d6"),
    STATUS_QUEUED: QColor("#eef1f6"),
}


@dataclass
class JobRecord:
    """In-memory representation of a single pipeline run."""

    job_id: str
    pdf_path: str
    output_dir: str
    status: str = STATUS_QUEUED
    progress_current: int = 0
    progress_total: int = 0
    progress_msg: str = ""
    rows: list[dict[str, Any]] = field(default_factory=list)
    error: str = ""
    started_at: float = field(default_factory=time.time)
    finished_at: float = 0.0
    settings: dict[str, Any] = field(default_factory=dict)
    # F19: persisted duration from ``job_meta.json`` (written by the
    # pipeline at the end of a run). Disk-loaded jobs have no wall-clock
    # start/finish pair — their started_at/finished_at both come from
    # the file mtime — so without this override they displayed a fake
    # "00:00:00".
    duration_sec: float | None = None

    @property
    def elapsed(self) -> float | None:
        if self.duration_sec is not None:
            return self.duration_sec
        if self.started_at <= 0:
            return None
        end = self.finished_at if self.finished_at > 0 else time.time()
        return max(0.0, end - self.started_at)

    def to_summary(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "pdf": self.pdf_path,
            "out": self.output_dir,
            "status": self.status,
            "rows": len(self.rows),
            "elapsed": self.elapsed,
        }
