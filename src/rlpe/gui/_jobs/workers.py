"""Workers objects for JobsTab."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from PySide6.QtCore import QThread, Signal

from .. import i18n
from ..constants import (
    STATUS_DONE,
    STATUS_FAILED,
)
from ..utils import (
    get_gui_logger,
)
from . import _compat
from .models import (
    JobRecord,
)


class _PendingDiskScan:
    """One ``matches.jsonl`` found during the synchronous directory scan.

    The async worker consumes these in a continuation off the main thread.
    """

    __slots__ = ("jid", "root", "matches_path", "complete_flag")

    def __init__(
        self,
        jid: str,
        root: Path,
        matches_path: Path,
        complete_flag: Path,
    ) -> None:
        self.jid = jid
        self.root = root
        self.matches_path = matches_path
        self.complete_flag = complete_flag


class _DiskScanWorker(QThread):
    """Background worker that parses ``matches.jsonl`` files.

    Emits ``job_loaded(JobRecord)`` for every successfully parsed job
    so the GUI thread can fold them into ``_jobs`` one at a time, and
    a final ``completed(list[JobRecord])`` carrying the records
    produced by the scan (so callers can await the final loaded set
    via the ``JobsTab.scan_finished`` signal). ``failed(str)`` is
    emitted if the whole scan aborts with an unrecoverable error.

    Phase F-1 (B-1 / B-3): ``completed`` replaces the previous
    ``finished_ok`` count-only signal so callers no longer have to
    re-walk ``_jobs`` to know when the scan truly finished.
    """

    job_loaded = Signal(object)  # carries a JobRecord
    completed = Signal(list)  # list[JobRecord]; fired when run() returns
    failed = Signal(str)  # error reason; fired when run() raises

    def __init__(self, pending: list[_PendingDiskScan]) -> None:
        super().__init__()
        self._pending = pending
        # Each thread gets its own logger capture so a misformatted line
        # in one job doesn't kill the whole scan.
        self._log = get_gui_logger()

    def run(self) -> None:  # noqa: D401 - QThread contract
        loaded: list[JobRecord] = []
        try:
            for entry in self._pending:
                # Phase F-1 (B-1): honour shutdown requests between
                # entries so a closing GUI doesn't keep scanning
                # another 149 jobs. The worker still emits
                # ``completed`` with whatever it had loaded so the
                # caller can release the thread cleanly.
                if self.isInterruptionRequested():
                    self._log.info(
                        "load_recent_jobs: disk scan interrupted after %d entries",
                        len(loaded),
                    )
                    self.completed.emit(loaded)
                    return
                try:
                    job = self._parse_one(entry)
                except Exception as exc:
                    # Defensive: never let one bad job kill the whole scan.
                    self._log.warning(
                        "load_recent_jobs: failed to parse %s: %s",
                        entry.matches_path,
                        exc,
                    )
                    continue
                if job is not None:
                    self.job_loaded.emit(job)
                    loaded.append(job)
            self.completed.emit(loaded)
        except Exception as exc:
            # Top-level guard: if the loop itself blows up (e.g. an
            # OS error before we entered the for), surface the
            # reason so JobsTab.scan_failed can forward it.
            self.failed.emit(f"{type(exc).__name__}: {exc}")

    def _parse_one(self, entry: _PendingDiskScan) -> JobRecord | None:
        """Parse a single ``matches.jsonl`` into a :class:`JobRecord`.

        Returns ``None`` if the file is empty / unreadable / 0-row, so the
        worker can skip it without the caller crashing.
        """
        mp = entry.matches_path
        # Phase F-1 (M-4): DoS guard. A 10 GB JSONL would OOM the GUI
        # thread if we tried to read it; bail out cheaply via stat().
        try:
            mp_size = mp.stat().st_size
        except OSError:
            return None
        if mp_size > _compat.MAX_JSONL_SIZE:
            self._log.warning(
                "load_recent_jobs: skipping %s (matches.jsonl exceeds %d MB; %d bytes)",
                mp,
                _compat.MAX_JSONL_SIZE // (1024 * 1024),
                mp_size,
            )
            return None

        rows: list[dict[str, Any]] = []
        try:
            with mp.open(encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    # Phase F-1 (M-4): truncate any pathological line
                    # (e.g. a 2 GB single line with no newline) before
                    # json.loads so we don't allocate gigabytes.
                    line = line[: _compat.MAX_LINE_SIZE]
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        row = json.loads(line)
                    except json.JSONDecodeError:
                        # audit 2026-07-31: skip the BROKEN LINE,
                        # not the whole job — a partially-written
                        # matches.jsonl (crash mid-write) used to
                        # hide every panel of the job.
                        self._log.debug(
                            "load_recent_jobs: skipping bad line in %s",
                            mp,
                        )
                        continue
                    if not isinstance(row, dict):
                        self._log.debug(
                            "load_recent_jobs: skipping non-dict line in %s",
                            mp,
                        )
                        continue
                    rows.append(row)
        except OSError:
            self._log.warning(
                "load_recent_jobs: skipping %s (read error)",
                mp,
            )
            return None
        if not rows:
            return None

        # Locate the original PDF (best-effort).
        pdf_path = ""
        pdfs_dir = entry.root / "pdfs"
        if pdfs_dir.exists():
            pdfs = list(pdfs_dir.glob("*.pdf"))
            if pdfs:
                pdf_path = str(pdfs[0])
        # Try to get a creation timestamp from filesystem.
        try:
            finished_at = mp.stat().st_mtime
        except OSError:
            finished_at = time.time()
        # F19: prefer the persisted duration (job_meta.json, written by
        # the pipeline at the end of a run) over the mtime-derived 0.
        duration_sec: float | None = None
        try:
            meta_path = mp.parent / "job_meta.json"
            if meta_path.exists():
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                value = meta.get("elapsed_sec")
                if isinstance(value, (int, float)) and value >= 0:
                    duration_sec = float(value)
        except (OSError, ValueError):
            duration_sec = None
        # audit 2026-08-17 (jobs_tab C1): disk-scan honesty. A
        # matches.jsonl that exists but lacks the API's
        # ``complete.flag`` is a PARTIAL run — the pipeline was
        # killed (OOM, ctrl-C, segfault) before it could finish.
        # The previous code stamped every disk-loaded job as
        # STATUS_DONE regardless, so the operator saw a green
        # "done" row in the Jobs tab for jobs that needed a
        # retry. Honour the same flag the API uses (see
        # api/app.py:775-798) and only fall back to STATUS_DONE
        # if no ``manifests/`` directory exists at all (legacy
        # pre-flag runs in ad-hoc CLI scratch dirs).
        manifests_dir = entry.root / "output" / "manifests"
        try:
            if entry.complete_flag.exists():
                job_status = STATUS_DONE
                progress_msg = i18n._tr("jobstab.loaded_from_disk")
            elif manifests_dir.exists():
                # Phase F-1 (M-partial): a ``manifests/`` directory
                # with rows but no ``complete.flag`` means the run
                # was interrupted (OOM/ctrl-C/segfault) before the
                # pipeline could finish. Mark as FAILED so the
                # operator sees a red row instead of a misleading
                # green "done" row that needs a retry anyway.
                # The API uses the same ``"partial"`` label in
                # ``api/app.py:_load_existing_jobs_from_disk``.
                job_status = STATUS_FAILED
                progress_msg = i18n._tr("jobstab.partial_no_complete_flag")
            else:
                # Legacy CLI run outside the standard manifests/ tree;
                # treat as done so old runs don't all show as red.
                job_status = STATUS_DONE
                progress_msg = i18n._tr("jobstab.loaded_from_disk")
        except OSError:
            job_status = STATUS_FAILED
            progress_msg = i18n._tr("jobstab.loaded_from_disk")
        return JobRecord(
            job_id=entry.jid,
            pdf_path=pdf_path,
            output_dir=str(entry.root / "output"),
            status=job_status,
            progress_current=1,
            progress_total=1,
            progress_msg=progress_msg,
            rows=rows,
            # No persisted duration (legacy job) → started_at=0 so
            # ``elapsed`` reports None and the UI shows "—" instead of
            # a fake "00:00:00" (mtime - mtime == 0).
            started_at=finished_at if duration_sec is not None else 0.0,
            finished_at=finished_at,
            duration_sec=duration_sec,
        )


class _JobsExportWorker(QThread):
    """Background worker that writes one XLSX or JSON export file.

    Phase F-2 (M-13): runs on a QThread so the GUI stays responsive
    during large exports (50k+ rows). The ``run_output`` dict is
    captured on the GUI thread before the worker starts, so the worker
    is side-effect-free with respect to the job record.

    Signals
    -------
    finished_ok(str) — destination path on success.
    failed(str) — error message on failure (never re-raises).
    progress(int) — 0-100 progress percentage for status-bar updates.
    """

    finished_ok = Signal(str)
    failed = Signal(str)
    progress = Signal(int)

    _VALID_FMTS: frozenset[str] = frozenset({"xlsx", "json"})

    def __init__(
        self,
        fmt: str,
        run_output: dict[str, Any],
        path: str,
    ) -> None:
        super().__init__()
        if fmt not in self._VALID_FMTS:
            raise ValueError(f"unknown export format {fmt!r}")
        self._fmt = fmt
        self._run_output = run_output
        self._path = path
        # Phase F-2 (M-13): cancellation support.
        self._cancelled: bool = False

    def cancel(self) -> None:
        """Ask :meth:`run` to bail out at the next checkpoint."""
        self._cancelled = True

    def run(self) -> None:  # noqa: D401 — QThread contract
        try:
            if self._cancelled:
                return
            self.progress.emit(10)
            if self._fmt == "xlsx":
                from ...exporters.xlsx import write_xlsx

                write_xlsx(self._run_output, self._path)
            elif self._fmt == "json":
                self.progress.emit(30)
                with open(self._path, "w", encoding="utf-8") as fh:
                    json.dump(
                        self._run_output,
                        fh,
                        indent=2,
                        ensure_ascii=False,
                        default=str,
                    )
            self.progress.emit(100)
            self.finished_ok.emit(self._path)
        except Exception as exc:
            self.failed.emit(f"{type(exc).__name__}: {exc}")
