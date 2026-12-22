"""Lifecycle behavior for MainWindow."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from PySide6.QtCore import (
    QThread,
)
from PySide6.QtGui import (
    QCloseEvent,
)

from .. import i18n
from ..thread_lifecycle import (
    detach_thread,
    is_detached,
    wait_for_thread,
)


class _MainWindowLifecycleMixin:
    if TYPE_CHECKING:
        _flush_settings: Any
        _jobs_tab: Any
        _log: Any
        _results_tab: Any
        _run_tab: Any
        _save_window_state: Any
        _set_status: Any

    def closeEvent(self, event: QCloseEvent) -> None:  # noqa: N802
        self._remove_i18n_listeners()
        self._save_window_state()
        # audit 2026-10-22 (defect 2): Qt does NOT deliver a closeEvent
        # to child widgets when the parent window closes — only the
        # top-level window gets one. ``_compat.ResultsTab.shutdown()`` (which
        # cancels + waits for its flip-verified / export workers) was
        # therefore DEAD CODE on the real exit path: the workers were
        # still running when the widget tree was destroyed, their QThread
        # destructors ran while the threads were alive, and the process
        # aborted with ``QThread: Destroyed while thread is still
        # running`` (0xC0000409 / exit code -1073740791). Call it
        # explicitly here.
        try:
            self._results_tab.shutdown()
        except Exception as exc:  # pragma: no cover — defensive
            self._log.warning("audit 2026-10-22: results_tab shutdown failed: %s", exc)
        # audit 2026-10-22 (defect 2): the batch-export worker is a
        # QThread parented to THIS window — it was never waited for at
        # all, so a batch export in flight aborted the process on exit.
        self._stop_batch_export_worker()
        # Phase F-1 (B-1): the Jobs tab's ``_DiskScanWorker`` is a
        # QThread that runs the async JSONL parse. Closing the GUI
        # mid-scan used to leave the thread running; when the Python
        # interpreter tried to GC the wrapped C++ object on window
        # destroy, it crashed with exit code 134 (SIGABRT) and the
        # ``QThread: Destroyed while thread is still running``
        # warning. Ask the Jobs tab to shut the worker down BEFORE we
        # try to stop the heavier pipeline worker below — the disk
        # scan completes in <100 ms on a typical install and is the
        # faster of the two to release.
        try:
            self._jobs_tab.shutdown()
        except Exception as exc:  # pragma: no cover — defensive
            self._log.warning("Phase F-1 B-1: jobs_tab shutdown failed: %s", exc)
        # Phase F-2 (M-9+M-27): also shut down _compat.RunTab (cancels any
        # in-flight pipeline via request_cancel) before stopping the
        # worker thread. _compat.RunTab.shutdown is a graceful no-op if there
        # is no active job.
        #
        # audit 2026-10-22 (defect 2): ``_compat.RunTab.shutdown()`` now waits
        # in 100 ms slices (the event loop keeps running, so the window
        # does not look frozen) and detaches a thread that refuses to
        # stop from the widget tree. Without the detach the QThread
        # destructor below could still run on a live thread → process
        # abort.
        try:
            run_shutdown = getattr(self._run_tab, "shutdown", None)
            if run_shutdown:
                run_shutdown()
        except Exception as exc:  # pragma: no cover — defensive
            self._log.warning("Phase F-2 M-9: run_tab shutdown failed: %s", exc)
        self._stop_pipeline_worker()
        self._flush_settings()
        event.accept()
        super().closeEvent(event)  # type: ignore[misc]

    def _stop_batch_export_worker(self) -> None:
        """audit 2026-10-22 (defect 2): wait for the batch-export workers.

        Every export worker is a :class:`QThread` parented to this
        window. If one is still writing the .xlsx when the window is
        destroyed, its C++ destructor runs while the thread is alive →
        ``QThread: Destroyed while thread is still running`` → process
        abort. Wait for them (in slices, so the GUI stays responsive)
        and detach the ones that refuse to finish — never kill them
        (audit 2026-08-01 D20): a killed thread orphans whatever
        subprocess it had started.
        """
        workers = list(getattr(self, "_batch_export_workers", []) or [])
        current = getattr(self, "_batch_export_worker", None)
        if current is not None and current not in workers:
            workers.append(current)
        for worker in workers:
            try:
                if worker.isRunning():
                    self._set_status(
                        "main.closing", "Closing — waiting for the running jobs to stop…"
                    )
                    if not self._wait_thread(worker, 10000):
                        self._log.critical(
                            "Batch export worker did not exit within 10s; "
                            "detaching it so the window can be destroyed safely."
                        )
                        detach_thread(worker, log=self._log, label="BatchExportWorker")
            except Exception as exc:  # pragma: no cover — defensive
                self._log.warning("audit 2026-10-22: batch export worker stop failed: %s", exc)
        self._batch_export_workers: list[Any] = []
        if hasattr(self, "_batch_export_worker"):
            del self._batch_export_worker

    def _wait_thread(self, thread: QThread, timeout_ms: int) -> bool:
        """Wait for ``thread`` to finish, keeping the event loop alive.

        audit 2026-10-22 (defect 2): a single blocking
        ``thread.wait(timeout_ms)`` freezes the window for the whole
        timeout with no feedback. Slicing the wait into 100 ms chunks
        and pumping the event loop in between keeps the UI painting.
        """
        return wait_for_thread(thread, timeout_ms, label="QThread")

    def _remove_i18n_listeners(self) -> None:
        """Drop all i18n listeners registered on construction.

        Phase 55 audit B4: without this, every MainWindow construction
        accumulated one dead listener that fired on language switch after
        the widget was destroyed (RuntimeError: wrapped C/C++ object
        has been deleted).
        """
        listener = getattr(self, "_i18n_listener", None)
        if listener is not None:
            i18n.remove_listener(listener)
        status_listener = getattr(self, "_status_i18n_listener", None)
        if status_listener is not None:
            i18n.remove_listener(status_listener)
        jobs_remove = getattr(self._jobs_tab, "_remove_i18n_listener", None)
        if jobs_remove:
            jobs_remove()
        results_remove = getattr(self._results_tab, "_remove_i18n_listener", None)
        if results_remove:
            results_remove()
        run_remove = getattr(self._run_tab, "_remove_i18n_listener", None)
        if run_remove:
            run_remove()

    def _stop_pipeline_worker(self) -> None:
        """Stop the PipelineWorker QThread synchronously on shutdown.

        Phase 44: the worker's ``finished`` signal only fires when the
        thread exits normally; closing mid-job would leave it running
        with the parent widget destroyed → RuntimeError.  We request
        cancel, wait up to 30 s, then detach the thread from the widget
        tree if it still refuses to stop (never kill it — see
        :mod:`rlpe.gui.thread_lifecycle`).
        Phase 55 audit B2: capture the job id before requesting cancel
        so the Jobs tab row can be stamped STATUS_CANCELLED and the
        disk-scan zombie-job problem (Phase 49) is avoided.
        """
        worker = getattr(self._run_tab, "_worker", None)
        if worker is None or not worker.isRunning():
            return
        current_job_id = getattr(self._run_tab, "_current_job_id", None)
        # audit 2026-10-22 (defect 2, follow-up): ask the worker to stop
        # BEFORE the "already detached" short-circuit below. The
        # short-circuit exists only to avoid a SECOND 30 s wait — but
        # as written it also skipped the stop request, so a worker that
        # ``_compat.RunTab.shutdown()`` had detached kept running until the
        # process died. ``request_cancel()`` is idempotent and cheap, so
        # it is always safe (and required) to issue it.
        try:
            worker.request_cancel()
        except RuntimeError:
            pass
        if is_detached(worker):
            # ``_compat.RunTab.shutdown()`` already gave this thread its grace
            # period and detached it; waiting another 30 s here would
            # only double the time the window spends closing.
            return
        # audit 2026-08-01 D20: never kill the QThread mid-Python
        # execution — that can orphan subprocesses (OpenDataLoader JVM,
        # in-flight LLM HTTP requests) and leave partial temp dirs like
        # ``od_output/<paper_id>/`` behind. Instead: ask it to stop,
        # then wait; if it still will not stop, detach it from the
        # widget tree and drain it at process exit.
        # ``request_cancel()`` above already called
        # ``requestInterruption()``; the 30s wait gives the pipeline
        # time to finish its current stage and clean up.
        # Phase F-2 (M-9+M-27): the wait() call can raise RuntimeError
        # if the QThread C++ object was already destroyed by the time
        # we call wait() (e.g. the GUI is closing and the Qt event
        # loop has already cleaned up the thread). Catch it and proceed
        # gracefully — the process is exiting anyway.
        #
        # audit 2026-10-22 (defect 2): the old code merely LOGGED a
        # warning and let the process exit with the thread still alive
        # ("process exit will reclaim it" — that comment was wrong: the
        # worker is parented to the _compat.RunTab widget, so its QThread
        # destructor runs when the *widget tree* is destroyed, i.e.
        # while the thread may still be running → ``QThread: Destroyed
        # while thread is still running`` → abort 0xC0000409). The wait
        # is now sliced (the event loop keeps running) and a thread
        # that refuses to die is DETACHED from the widget tree and
        # drained at process exit — never killed: killing it would
        # orphan the OpenDataLoader JVM and any in-flight LLM request
        # (audit 2026-08-01 D20).
        try:
            if not self._wait_thread(worker, 30000):
                self._log.critical(
                    "PipelineWorker did not exit within 30s after "
                    "request_cancel; detaching it so the widget tree can be "
                    "destroyed safely (otherwise Qt aborts the process with "
                    "0xC0000409). It keeps stopping cooperatively and is "
                    "drained at process exit."
                )
                detach_thread(worker, log=self._log, label="PipelineWorker")
        except RuntimeError as exc:
            self._log.warning(
                "Phase F-2 M-9: worker.wait() raised RuntimeError "
                "(thread already gone): %s. Proceeding with close.",
                exc,
            )
        if current_job_id:
            try:
                self._jobs_tab.mark_cancelled(current_job_id)
            except Exception:  # pragma: no cover — defensive
                pass
