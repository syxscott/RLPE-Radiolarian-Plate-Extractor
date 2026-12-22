"""Lifecycle behavior for JobsTab."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from . import _compat


class _JobsLifecycleMixin:
    if TYPE_CHECKING:
        _log: Any
        _remove_i18n_listener: Any

    def shutdown(self) -> None:
        """Interrupt and wait for the background workers (if any).

        Phase F-1 (B-1): closing the GUI mid-scan used to leave the
        ``_compat._DiskScanWorker`` QThread running; the Python interpreter
        then tried to GC the wrapped C++ object and crashed with
        exit code 134 (SIGABRT). We now:

        1. Call ``requestInterruption()`` on the worker so its
           ``run()`` loop breaks at the next entry boundary.
        2. ``wait(30000)`` for it to exit gracefully (30 s matches
           the pipeline-worker's shutdown budget in ``main_window``).
        3. Log a warning if the wait timed out — we deliberately
           do NOT ``terminate()`` because the worker only reads
           files. Instead the thread is DETACHED from the widget
           tree and drained at process exit: a QThread destroyed
           while it is still running aborts the process with
           0xC0000409, so it must outlive the widget teardown
           (audit 2026-10-22 defect 2).

        The strong reference is then cleared so the worker can be
        collected normally. We never ``del`` a still-running QThread
        (a known PySide6 footgun), so we leave ``None``-ing it as
        the only safe disposal.

        audit 2026-10-22 (defect 2): the ``_compat._JobsExportWorker`` (the
        right-click "Export XLSX / JSON" thread) was NOT covered by
        this method at all — the source had no ``_export_worker``
        mention — so a right-click export that was still writing when
        the operator closed the GUI left a running QThread behind →
        "QThread: Destroyed while thread is still running" → abort
        (0xC0000409 / exit code -1073740791). It is now cancelled and
        waited for as well, and — like the scan worker — the strong
        reference is KEPT when the wait times out so the GC cannot
        reap a running thread.

        Safe to call multiple times; safe to call when the worker
        has already finished and been ``deleteLater()``-d (a
        ``RuntimeError`` from the deleted C++ object is treated as
        "already gone" and the ref is dropped).
        """
        self._shutdown_disk_scan_worker()
        self._shutdown_export_worker()

    def _shutdown_disk_scan_worker(self) -> None:
        """Cancel + wait for the ``_compat._DiskScanWorker`` (idempotent)."""
        worker = getattr(self, "_disk_scan_worker", None)
        if worker is None:
            return
        try:
            running = worker.isRunning()
        except RuntimeError as exc:
            # The worker's ``finished`` signal has already fired and
            # its ``deleteLater`` has executed — the C++ object is
            # gone but the Python ref lingers. Just drop the ref.
            self._log.debug(
                "shutdown: worker C++ already deleted (%s); dropping ref",
                exc,
            )
            self._disk_scan_worker = None
            return
        if not running:
            # Already finished but the C++ object is still around.
            # Just drop the ref.
            self._disk_scan_worker = None
            return
        try:
            worker.requestInterruption()
        except RuntimeError as exc:
            # Already finished between the isRunning() check and now.
            self._log.debug(
                "shutdown: requestInterruption failed (race): %s",
                exc,
            )
            self._disk_scan_worker = None
            return
        try:
            if not _compat.wait_for_thread(worker, 30000, label="_compat._DiskScanWorker"):
                self._log.warning(
                    "shutdown: _compat._DiskScanWorker did not exit within 30s; "
                    "detaching it from the widget tree so its QThread "
                    "destructor cannot run on a live thread (that aborts "
                    "the process with 0xC0000409)"
                )
                _compat.detach_thread(worker, log=self._log, label="_compat._DiskScanWorker")
            else:
                self._log.debug("shutdown: disk scan worker stopped cleanly")
        except RuntimeError as exc:
            # wait() raised if the underlying QThread is already destroyed.
            self._log.debug("shutdown: worker.wait() raised: %s", exc)
        # Drop the strong reference so Qt can free it. Never call
        # ``del`` here — a still-running QThread raises on destruction.
        # (``detach_thread`` holds its own module-level reference when
        # the thread refused to stop, and drains it at process exit.)
        self._disk_scan_worker = None

    def _shutdown_export_worker(self) -> None:
        """Cancel + wait for all ``_compat._JobsExportWorker`` instances (idempotent).

        audit 2026-10-22 (defect 2) — see :meth:`shutdown`. The export
        worker cannot be interrupted mid-write (the XLSX/JSON writer
        owns the file), so the only lever is the cancellation flag
        (checked before the write starts) plus the 30 s wait.
        """
        workers = list(getattr(self, "_export_workers", []) or [])
        # Include the legacy singular slot for objects created by older
        # callers or tests that predate the worker list.
        current = getattr(self, "_export_worker", None)
        if current is not None and not any(worker is current for worker in workers):
            workers.append(current)
        for worker in workers:
            try:
                running = worker.isRunning()
            except RuntimeError as exc:
                self._log.debug(
                    "shutdown: export worker C++ already deleted (%s); dropping ref",
                    exc,
                )
                continue
            if not running:
                continue
            try:
                worker.cancel()
            except Exception as exc:
                self._log.warning("shutdown: export worker cancel() raised: %s", exc)
            try:
                finished = _compat.wait_for_thread(worker, 30000, label="_compat._JobsExportWorker")
            except RuntimeError as exc:
                self._log.debug("shutdown: export worker wait() raised: %s", exc)
                continue
            except Exception as exc:
                self._log.warning("shutdown: export worker wait() raised: %s", exc)
                continue
            if not finished:
                # Detach it: a QThread must never be destroyed while it is
                # still running (that aborts the process with 0xC0000409).
                # ``detach_thread`` keeps a module-level reference and
                # drains the thread at process exit.
                self._log.warning(
                    "shutdown: _compat._JobsExportWorker did not exit within 30s; "
                    "detaching it from the widget tree and draining it at "
                    "process exit"
                )
                _compat.detach_thread(worker, log=self._log, label="_compat._JobsExportWorker")
        self._export_workers: list[Any] = []
        self._export_worker = None

    def closeEvent(self, event) -> None:  # noqa: N802
        """Phase 56 audit: remove i18n listener on widget destruction.

        Phase F-1 (B-1): also call ``shutdown()`` to interrupt the
        disk-scan QThread so we don't crash on GUI close (exit 134).
        """
        self._remove_i18n_listener()
        self.shutdown()
        super().closeEvent(event)  # type: ignore[misc]
