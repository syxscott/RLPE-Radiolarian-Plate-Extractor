"""Safe shutdown helpers for the GUI worker threads.

audit 2026-10-22 (defect 2): the GUI shutdown path had two failure
modes, and the obvious fix for either one trips the other:

* audit 2026-08-01 D20 forbids ``QThread.terminate()`` in the cleanup
  path. ``terminate()`` kills the thread in the middle of a Python
  frame, so anything that frame started is orphaned — the
  OpenDataLoader JVM, an in-flight LLM HTTP request — and half-written
  output directories are left behind.
* Qt aborts the process — ``QThread: Destroyed while thread is still
  running`` → exit code 0xC0000409 (-1073740791) on Windows — when a
  QThread's C++ object is destroyed while the thread is still running.
  The workers are parented to widgets, so the widget-tree teardown
  destroys them.

Measured on this machine (2026-10-22, PySide6 6.11.2 / Python 3.11.16,
offscreen platform plugin):

===================================  ==========================
scenario                              process exit code
===================================  ==========================
parented thread, no detach             -1073740791 (abort)
detached, no atexit drain              -1073740791 (abort)
detached + atexit drain                     0 (clean)
detached, thread STUCK at drain       -1073740791 (abort)
  + leave-without-teardown                   1 (failure)
===================================  ==========================

So the fix is **detach and drain**, never terminate:

1. ask the thread to stop cooperatively — the caller's job; the
   workers override ``requestInterruption()`` so it also sets the
   pipeline's cancel event;
2. wait for it, in slices, pumping the event loop between slices so
   the window keeps painting instead of freezing;
3. if it still has not exited, **detach** it: ``setParent(None)`` plus
   a module-level strong reference, so the widget-tree teardown can no
   longer destroy the QThread;
4. drain the detached threads in an ``atexit`` hook, so the thread is
   finished before the interpreter destroys its wrapper.

Step 4 is what actually closes the hole: without it the interpreter
tears the wrapper down at exit and the very same abort happens (see
the table above).

Step 4 has a hard limit, measured on this machine (2026-10-22): if the
detached thread is STILL running when the drain window closes, the
interpreter teardown destroys its wrapper anyway — keeping the
reference in a module global does not help, because module globals are
cleared during interpreter shutdown too. The only remaining option
that neither kills the thread (audit 2026-08-01 D20) nor lets Qt
abort is to skip the interpreter's finalizers and leave the process
directly. That is what :func:`_leave_without_teardown` does, and it
only runs when the drain was entered as the interpreter's exit hook
(so a manual call from a test cannot kill the process).
"""

from __future__ import annotations

import atexit
import logging
import os
import sys
import threading
import time
from typing import Any

__all__ = [
    "wait_for_thread",
    "detach_thread",
    "is_detached",
    "drain_detached_threads",
]

# Detached threads are kept alive here on purpose: the strong Python
# reference is what stops the wrapper from being collected (and its C++
# object deleted) while the thread is still running.
_DETACHED: list[Any] = []
_ATEXIT_REGISTERED = False
# True only while the drain runs as the interpreter's exit hook. It is
# NOT ``sys.is_finalizing()``: that flag is still False while the
# atexit handlers run (measured on CPython 3.11), so it cannot be used
# to tell "we are leaving the process" from "somebody called the drain
# by hand" — and a manual call must never be able to end the process.
_DRAIN_FROM_ATEXIT = False

# How long the exit hook waits for a detached thread before it gives up
# and leaves the process without running the interpreter's finalizers.
# The environment variable exists so the regression test does not have
# to burn the full 15 s, and so an operator can shorten it on a machine
# where the GUI should close as fast as possible.
_DRAIN_TIMEOUT_ENV = "RLPE_GUI_DRAIN_TIMEOUT_MS"
_DEFAULT_DRAIN_TIMEOUT_MS = 15000


def _drain_timeout_ms() -> int:
    """The drain window, in milliseconds."""
    raw = os.environ.get(_DRAIN_TIMEOUT_ENV, "")
    if raw:
        try:
            value = int(raw)
        except ValueError:
            value = _DEFAULT_DRAIN_TIMEOUT_MS
        else:
            value = max(0, min(value, 600000))
    else:
        value = _DEFAULT_DRAIN_TIMEOUT_MS
    return value


def wait_for_thread(
    thread: Any,
    timeout_ms: int,
    *,
    log: logging.Logger | None = None,
    label: str = "QThread",
) -> bool:
    """Wait for ``thread`` to finish, keeping the Qt event loop alive.

    A single blocking ``thread.wait(timeout_ms)`` on the GUI thread
    freezes the whole window for the whole timeout.  Run that one bounded
    wait in a short-lived helper thread while the GUI thread pumps the Qt
    event loop, so status updates keep painting without a busy-spin loop.

    Returns True when the thread is no longer running.
    """
    from PySide6.QtWidgets import QApplication

    outcome: list[bool] = []
    errors: list[Exception] = []

    def _wait_once() -> None:
        try:
            outcome.append(bool(thread.wait(timeout_ms)))
        except Exception as exc:  # propagated on the GUI thread below
            errors.append(exc)

    waiter = threading.Thread(
        target=_wait_once,
        name=f"rlpe-wait-{label}",
        daemon=True,
    )
    waiter.start()
    app = QApplication.instance()
    deadline = time.monotonic() + max(0, timeout_ms) / 1000.0
    while waiter.is_alive() and time.monotonic() < deadline:
        if app is not None:
            app.processEvents()
        waiter.join(0.01)
    if errors:
        raise errors[0]
    stopped = bool(outcome and outcome[0]) or not thread.isRunning()
    if not stopped and log is not None:
        log.warning("%s did not exit within %d ms", label, timeout_ms)
    return stopped


def detach_thread(
    thread: Any,
    *,
    log: logging.Logger | None = None,
    label: str = "QThread",
) -> None:
    """Detach ``thread`` from the widget tree so it cannot be destroyed
    while it is still running.

    The thread keeps running cooperatively (it was asked to stop) and
    is drained by :func:`drain_detached_threads` at process exit.
    Calling this twice for the same thread is a no-op.
    """
    global _ATEXIT_REGISTERED

    try:
        thread.setParent(None)
    except RuntimeError:
        # The C++ object is already gone — nothing to detach.
        return

    if not any(t is thread for t in _DETACHED):
        _DETACHED.append(thread)

    if not _ATEXIT_REGISTERED:
        atexit.register(_atexit_drain)
        _ATEXIT_REGISTERED = True

    if log is not None:
        log.critical(
            "%s is still running; detached it from the widget tree so the "
            "QThread destructor cannot run on a live thread (that aborts "
            "the process with 0xC0000409). The thread keeps stopping "
            "cooperatively and is drained at process exit.",
            label,
        )


def is_detached(thread: Any) -> bool:
    """True when ``thread`` was already handed to :func:`detach_thread`."""
    return any(t is thread for t in _DETACHED)


def drain_detached_threads(timeout_ms: int | None = None, *, exit_code: int = 0) -> None:
    """Wait for the detached threads (bounded) before the interpreter
    tears their wrappers down.

    Registered as the interpreter's exit hook by :func:`detach_thread`
    (through :func:`_atexit_drain`). Runs while the module globals are
    still alive, so the strong references are valid here.

    If a thread is still running when the window closes there is
    nothing left to do for it: killing it is forbidden (audit
    2026-08-01 D20) and letting the interpreter destroy its wrapper
    aborts the process (0xC0000409). When this runs as the exit hook,
    the process is therefore left directly via
    :func:`_leave_without_teardown` — see that function for the
    reasoning.

    A *manual* call (from a test, or from code that only wants to
    wait) never ends the process: it just leaves the still-running
    threads referenced.
    """
    if not _DETACHED:
        return
    if timeout_ms is None:
        timeout_ms = _drain_timeout_ms()
    deadline = time.monotonic() + timeout_ms / 1000.0
    still_running: list[Any] = []
    for thread in list(_DETACHED):
        remaining = deadline - time.monotonic()
        if remaining > 0:
            try:
                thread.wait(int(remaining * 1000))
            except RuntimeError:
                pass
        try:
            running = bool(thread.isRunning())
        except RuntimeError:
            running = False
        if running:
            still_running.append(thread)
    # Keep the still-running ones referenced: dropping the reference
    # would destroy the wrapper (and abort) right here instead of at
    # the very end of the interpreter teardown.
    _DETACHED[:] = still_running
    if still_running and _DRAIN_FROM_ATEXIT:
        _leave_without_teardown(exit_code)


def _atexit_drain() -> None:
    """The interpreter's exit hook: drain the detached threads.

    It sets :data:`_DRAIN_FROM_ATEXIT` so that :func:`drain_detached_threads`
    knows it may leave the process (see
    :func:`_leave_without_teardown`). A manual call to
    :func:`drain_detached_threads` leaves the flag alone and therefore
    never ends the process.
    """
    global _DRAIN_FROM_ATEXIT
    _DRAIN_FROM_ATEXIT = True
    # A detached worker that is still running means shutdown did not
    # complete cleanly.  CPython does not expose the pending SystemExit
    # code to atexit callbacks, so use a generic failure status instead of
    # letting os._exit(0) mask a non-zero process result as success.
    drain_detached_threads(exit_code=1)


def _leave_without_teardown(exit_code: int) -> None:
    """Leave the process without running the interpreter's finalizers.

    Only called from :func:`drain_detached_threads` while it runs as
    the interpreter's exit hook, and only when a detached thread
    refused to stop.

    Why this is necessary: a ``QThread`` whose C++ object is destroyed
    while the thread is still running makes Qt call ``qFatal`` →
    ``QThread: Destroyed while thread is still running`` → the process
    aborts with 0xC0000409 (exit code -1073740791 on Windows). The
    wrapper *will* be destroyed during interpreter shutdown no matter
    how it is referenced — module globals are cleared on the way out —
    so the only way to avoid the abort is to not run the finalizers at
    all.

    Why this is safe here: the GUI has already been closed and every
    worker has been asked to stop cooperatively. What is left in the
    finalizers is the widget teardown (already done) and the standard
    library's own cleanup. The streams and the logging handlers are
    flushed explicitly first, so nothing that was written is lost.
    """
    logger = logging.getLogger("rlpe.gui")
    try:
        logger.critical(
            "A detached worker is still running after the shutdown grace "
            "period; leaving the process without running the interpreter "
            "finalizers, because the QThread destructor would abort the "
            "process with 0xC0000409. The worker was asked to stop "
            "cooperatively and was never killed."
        )
    except Exception:  # pragma: no cover — defensive
        pass
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.flush()
        except Exception:  # pragma: no cover — defensive
            pass
    try:
        logging.shutdown()
    except Exception:  # pragma: no cover — defensive
        pass
    os._exit(exit_code)
