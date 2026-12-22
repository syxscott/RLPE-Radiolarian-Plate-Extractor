"""Workers objects for MainWindow."""

from __future__ import annotations

from typing import Any

from PySide6.QtCore import (
    QObject,
    QThread,
    Signal,
)


class _BatchExportWorker(QThread):
    """Phase F-2 (M-25): run the heavy XLSX write on a background
    QThread so the GUI never freezes during a large batch export.

    Signals
    -------
    progress(str) — human-readable progress message
    finished_ok(str, int) — absolute path of the written file + the
        number of panel rows it contains (2026-10-24, frontend audit
        F13: the success dialog used to show a literal "?" because the
        count never left the worker) on success
    failed(str) — error message on failure
    """

    progress = Signal(str)
    finished_ok = Signal(str, int)
    failed = Signal(str)

    def __init__(
        self,
        jobs: list,  # snapshot of JobRecord list
        out_path: str,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._jobs = jobs
        self._out_path = out_path
        self._cancelled = False

    def run(self) -> None:
        try:
            all_rows: list[dict[str, Any]] = []
            for job in self._jobs:
                for row in getattr(job, "rows", None) or []:
                    all_rows.append(row)
            if not all_rows:
                self.failed.emit("No rows to export")
                return

            self.progress.emit(f"Writing {len(all_rows):,} rows…")
            run_output = {
                "schema_version": "1.0.0",
                "provenance": {"job_id": "batch", "source": "rlpe-gui"},
                "papers": [],
                "figures": [],
                "panels": all_rows,
                "taxa": [],
                "samples": [],
                "geology_contexts": [
                    g
                    for r in all_rows
                    for g in ((r.get("metadata") or {}).get("geology_links") or [])
                ],
                "localities": [
                    {"country": g.get("country"), "locality": g.get("locality")}
                    for r in all_rows
                    for g in ((r.get("metadata") or {}).get("geology_links") or [])
                    if g.get("country") or g.get("locality")
                ],
                "paleo_coordinates": [],
                "warnings": [],
            }
            from ...exporters.xlsx import write_xlsx

            write_xlsx(run_output, self._out_path)
            self.finished_ok.emit(self._out_path, len(all_rows))
        except Exception as exc:
            self.failed.emit(f"{type(exc).__name__}: {exc}")
