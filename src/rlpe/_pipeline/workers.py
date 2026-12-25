from __future__ import annotations

import math
import os
import sys
from pathlib import Path
from typing import Any

from . import _compat


class WorkerCancelled(RuntimeError):
    """Raised when a worker subprocess is killed because the run was cancelled.

    2026-12-26 (review fix 2): cancelling a batch used to leave the worker
    subprocess running until its natural end (or the 3600-14400 s worker
    timeout). The child kept holding its physical GPU and the parent's
    gpu_pool.release(gpu_id) never ran, so the slot stayed busy forever and
    later jobs waited in acquire() without any timeout. The parent
    translates this into the pipeline-level cancellation error.
    """


def _build_worker_env(
    base_env: dict[str, str],
    *,
    gpu_id: int | None,
    torch_threads: int = 0,
    hardware_profile: str | None = None,
) -> dict[str, str]:
    """Build the environment for one batch worker subprocess.

    GPU placement (2026-12-26 review fix 3): ``CUDA_VISIBLE_DEVICES`` is
    addressed with the nvidia-smi index, but CUDA's default enumeration
    order is FASTEST_FIRST, which is NOT necessarily the driver's PCI
    order. Pinning ``CUDA_DEVICE_ORDER=PCI_BUS_ID`` makes the CUDA
    enumeration match the nvidia-smi index RLPE scheduled on, so a worker
    told to use "physical GPU 2" really lands on that card instead of
    sharing one with another worker.

    ``torch_threads`` is the EFFECTIVE thread count the parent process
    already resolved. ``0`` means "unlimited": the three thread-limit
    variables are then removed from the child environment so the child
    inherits the parent's settings instead of being pinned to a hardcoded
    ``"1"``.
    """
    env = dict(base_env)
    if gpu_id is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
        # Align the CUDA enumeration with the nvidia-smi PCI order (see
        # the docstring) so the scheduler's physical GPU id is honoured.
        env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        env["RLPE_GPU_ID"] = str(gpu_id)
        env["RLPE_HARDWARE_PROFILE"] = "gpu"
    elif hardware_profile != "off":
        # A CPU worker must not inherit a parent CUDA mask that makes every
        # GPU visible. Empty CUDA_VISIBLE_DEVICES is the portable CUDA opt-out.
        # "off" deliberately preserves legacy device selection.
        env["CUDA_VISIBLE_DEVICES"] = ""
        env.pop("RLPE_GPU_ID", None)
        env["RLPE_HARDWARE_PROFILE"] = "cpu"
    try:
        resolved_threads = int(torch_threads)
    except (TypeError, ValueError):
        resolved_threads = 0
    if resolved_threads > 0:
        limit = str(resolved_threads)
        env["OMP_NUM_THREADS"] = limit
        env["MKL_NUM_THREADS"] = limit
        env["OPENBLAS_NUM_THREADS"] = limit
    else:
        # 0 == unlimited: let the child inherit the parent's thread setup
        # instead of forcing a single thread.
        env.pop("OMP_NUM_THREADS", None)
        env.pop("MKL_NUM_THREADS", None)
        env.pop("OPENBLAS_NUM_THREADS", None)
    return env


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
        if sys.platform == "win32":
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
            pages = os.sysconf("SC_PHYS_PAGES")
            page_size = os.sysconf("SC_PAGE_SIZE")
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
    if not math.isfinite(stagger_sec):
        raise ValueError("batch_spawn_stagger_sec must be finite")
    if stagger_sec >= 0:
        return float(stagger_sec)
    return 15.0 if (isolation == "subprocess" and pool_workers >= 8) else 0.0


def _kill_process_tree(proc: Any) -> None:
    """Kill a worker subprocess AND its whole process tree.

    RLPE workers spawn Java/Python grandchildren (OpenDataLoader, rescue
    OCR). Killing only the direct child leaves those grandchildren
    consuming CPU and writing output after the parent gave up on the
    worker. POSIX uses a new session + killpg; Windows uses taskkill /T.
    """
    import signal
    import subprocess

    try:
        if sys.platform == "win32":
            subprocess.run(
                ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                capture_output=True,
                check=False,
            )
        else:
            os.killpg(proc.pid, getattr(signal, "SIGKILL", 9))
    except (OSError, ProcessLookupError):
        pass
    try:
        proc.communicate(timeout=5)
    except Exception:
        pass


def _communicate_until_done(
    proc: Any,
    cmd: list[str],
    timeout: float,
    cancel_event: Any = None,
) -> tuple[Any, Any]:
    """Wait for the worker, honouring the cancel event.

    ``proc.communicate(timeout=...)`` is polled in short slices so a cancel
    is noticed within a fraction of a second instead of after the full
    (up to 4 h) worker timeout. Re-calling communicate() after a
    TimeoutExpired keeps the already-read output, so nothing is lost.
    """
    import subprocess
    import time

    deadline = time.monotonic() + timeout
    while True:
        if cancel_event is not None and cancel_event.is_set():
            raise WorkerCancelled("worker subprocess cancelled")
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise subprocess.TimeoutExpired(cmd, timeout)
        try:
            return proc.communicate(timeout=min(0.2, remaining))
        except subprocess.TimeoutExpired:
            continue


def _run_worker_process(
    cmd: list[str],
    *,
    timeout: float,
    cancel_event: Any = None,
    **kwargs,
) -> Any:
    """Run a worker and kill its whole process tree on timeout or cancel.

    ``subprocess.run(timeout=...)`` kills only the direct child. RLPE workers
    spawn Java/Python grandchildren (OpenDataLoader, rescue OCR), which would
    otherwise keep consuming CPU and writing after the parent records a
    timeout. POSIX uses a new session + killpg; Windows uses taskkill /T.

    ``cancel_event`` (2026-12-26 review fix 2): when it is set the worker
    is killed through the very same tree-kill path and WorkerCancelled is
    raised, so a cancelled batch frees its GPU slot right away instead of
    after the worker timeout.
    """
    import subprocess

    popen_kwargs = dict(kwargs)
    if popen_kwargs.pop("capture_output", False):
        popen_kwargs["stdout"] = subprocess.PIPE
        popen_kwargs["stderr"] = subprocess.PIPE
    if sys.platform == "win32":
        popen_kwargs["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    else:
        popen_kwargs["start_new_session"] = True
    proc = subprocess.Popen(cmd, **popen_kwargs)
    try:
        stdout, stderr = _communicate_until_done(proc, cmd, timeout, cancel_event)
    except subprocess.TimeoutExpired:
        _kill_process_tree(proc)
        raise
    except WorkerCancelled:
        _kill_process_tree(proc)
        raise
    return subprocess.CompletedProcess(cmd, proc.returncode, stdout, stderr)
