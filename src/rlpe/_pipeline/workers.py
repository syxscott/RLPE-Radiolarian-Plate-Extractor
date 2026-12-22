from __future__ import annotations

from pathlib import Path
from typing import Any

from . import _compat


def _pending_futures(futures) -> int:
    return sum(1 for f in futures if not f.done())


def _drain_pool_writers(futures, timeout: float) -> bool:
    """Wait up to timeout seconds for every submitted paper to finish.

    Returns True only when no worker can still append to matches.jsonl, so
    replacing the file is safe. Worker THREADS are useless as a signal -
    ThreadPoolExecutor threads stay alive after their task returns - so the
    futures themselves are the witness: a future is done only after its
    callable (append + checkpoint marker included) returned.
    """
    import time as _time

    pending = [f for f in futures if not f.done()]
    if not pending:
        return True
    deadline = _time.monotonic() + timeout
    for f in pending:
        remaining = deadline - _time.monotonic()
        if remaining <= 0:
            return False
        try:
            f.result(timeout=remaining)
        except Exception:
            # A failed/cancelled paper is still a FINISHED paper: it cannot
            # append anything more.
            pass
    return all(f.done() for f in futures)


def _worker_timeout_for(pdf_path: Path | str, configured: int | None) -> int:
    """Resolve the per-paper worker subprocess timeout.

    2026-09-15 (v4 rerun diagnosis): the flat 3600s default killed 4
    workers that were all chewing on 3-7 MB scanned books — head-of-line
    blocking starved the whole batch while every small paper queued
    behind them. An explicit ``batch_worker_timeout_sec`` stays
    authoritative (user override); the default now scales with page
    count: 3600s + 120s/page, capped at 14400s, falling back to the
    flat 3600s when the page count cannot be read.
    """
    if configured is not None:
        try:
            return max(1, int(configured))
        except (TypeError, ValueError):
            pass
    pages = _compat._pdf_page_count(pdf_path)
    if not pages:
        return _compat._WORKER_TIMEOUT_BASE_SEC
    return min(
        _compat._WORKER_TIMEOUT_MAX_SEC,
        _compat._WORKER_TIMEOUT_BASE_SEC + _compat._WORKER_TIMEOUT_PER_PAGE_SEC * int(pages),
    )


def _total_physical_memory_mb() -> int | None:
    """Total physical RAM in MB, or ``None`` when it cannot be determined.

    Windows uses ``GlobalMemoryStatusEx``; POSIX uses ``sysconf``. Any
    failure returns ``None`` so the memory guard degrades to a no-op
    rather than blocking a batch on a probe.
    """
    try:
        if _compat.sys.platform == "win32":
            import ctypes

            class _MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = _MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
            windll = getattr(ctypes, "windll", None)
            if windll is not None and windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                return int(stat.ullTotalPhys // (1024 * 1024))
        else:
            pages = _compat.os.sysconf("SC_PHYS_PAGES")
            page_size = _compat.os.sysconf("SC_PAGE_SIZE")
            return int(pages * page_size // (1024 * 1024))
    except Exception:
        return None
    return None


def _memory_capped_workers(num_workers: int, total_mem_mb: int | None, per_worker_mb: int) -> int:
    """Cap the batch worker count to what physical RAM supports.

    Each subprocess worker is a full python stack (torch + PaddleOCR +
    SAM2 + LLM client, observed 1.5-2.5 GB); ``num_workers`` beyond
    what RAM supports just thrashes the page file and OOM-kills
    workers mid-paper. Effective workers = min(num_workers,
    0.8 × total / per_worker) — the 20% headroom covers the OS, the
    parent process, and per-worker transient peaks. ``per_worker_mb <= 0``
    disables the guard; an unknown total memory is a no-op. Purely a
    cap: never raises the count above what the user asked for.
    """
    if per_worker_mb <= 0 or not total_mem_mb or total_mem_mb <= 0:
        return num_workers
    budget = int(total_mem_mb * 0.8 // per_worker_mb)
    return max(1, min(num_workers, budget))


def _effective_spawn_stagger(stagger_sec: float, isolation: str, pool_workers: int) -> float:
    """Resolve the worker spawn stagger (seconds) from config + defaults.

    ``-1`` (auto) staggers initial submissions by 15s when 8+ subprocess
    workers are in flight — N simultaneous ``import torch`` + OCR/SAM2
    checkpoint loads thrash disk and antivirus scanning and can trip
    the Arrow Lake native crashes the isolation mode exists to contain.
    Anything >= 0 is used as-is (0 = no stagger, the historic default
    for small pools and inprocess mode).
    """
    if not _compat.math.isfinite(stagger_sec):
        raise ValueError("batch_spawn_stagger_sec must be finite")
    if stagger_sec >= 0:
        return float(stagger_sec)
    return 15.0 if (isolation == "subprocess" and pool_workers >= 8) else 0.0


def _run_worker_process(cmd: list[str], *, timeout: float, **kwargs) -> Any:
    """Run a worker and kill its whole process tree on timeout.

    ``subprocess.run(timeout=...)`` kills only the direct child. RLPE workers
    spawn Java/Python grandchildren (OpenDataLoader, rescue OCR), which would
    otherwise keep consuming CPU and writing after the parent records a
    timeout. POSIX uses a new session + killpg; Windows uses taskkill /T.
    """
    import signal
    import subprocess

    popen_kwargs = dict(kwargs)
    if popen_kwargs.pop("capture_output", False):
        popen_kwargs["stdout"] = subprocess.PIPE
        popen_kwargs["stderr"] = subprocess.PIPE
    if _compat.sys.platform == "win32":
        popen_kwargs["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    else:
        popen_kwargs["start_new_session"] = True
    proc = subprocess.Popen(cmd, **popen_kwargs)
    try:
        stdout, stderr = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        try:
            if _compat.sys.platform == "win32":
                subprocess.run(
                    ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                    capture_output=True,
                    check=False,
                )
            else:
                _compat.os.killpg(proc.pid, getattr(signal, "SIGKILL", 9))
        except (OSError, ProcessLookupError):
            pass
        try:
            proc.communicate(timeout=5)
        except Exception:
            pass
        raise
    return subprocess.CompletedProcess(cmd, proc.returncode, stdout, stderr)
