"""Hardware detection using only the standard library and optional vendor tools."""

from __future__ import annotations

import os
import re
import subprocess
import sys
from dataclasses import dataclass


@dataclass(frozen=True)
class GpuDevice:
    index: int
    name: str
    memory_total_mb: int
    driver_version: str | None = None


@dataclass(frozen=True)
class HardwareProfile:
    logical_cpus: int
    physical_cpus: int
    available_cpus: int
    total_memory_mb: int
    memory_limit_mb: int | None
    gpus: tuple[GpuDevice, ...]
    cuda_toolkit_version: str | None
    source: str


def _run_capture(cmd: list[str]) -> str:
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=10, check=False)
    except (OSError, subprocess.SubprocessError):
        return ""
    return proc.stdout if proc.returncode == 0 else ""


def _parse_nvidia_smi(output: str) -> tuple[GpuDevice, ...]:
    devices: list[GpuDevice] = []
    for line in output.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) < 3:
            continue
        try:
            index = int(parts[0])
            memory_mb = int(float(parts[2]))
        except ValueError:
            continue
        devices.append(GpuDevice(index, parts[1], memory_mb, parts[3] if len(parts) > 3 else None))
    return tuple(devices)


def _parse_proc_cpuinfo(text: str) -> tuple[int, int]:
    logical = 0
    cores: set[tuple[str, str]] = set()
    physical_id = "0"
    for line in text.splitlines():
        key, separator, value = line.partition(":")
        if not separator:
            continue
        key = key.strip()
        value = value.strip()
        if key == "processor":
            logical += 1
        elif key == "physical id":
            physical_id = value
        elif key == "core id":
            cores.add((physical_id, value))
    return logical, len(cores) or max(1, logical // 2)


def _available_cpus() -> int:
    try:
        return len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        return os.cpu_count() or 1


def _windows_total_memory_mb() -> int:
    try:
        import ctypes
        from ctypes import wintypes

        class MemoryStatusEx(ctypes.Structure):
            _fields_ = [
                ("dwLength", wintypes.DWORD),
                ("dwMemoryLoad", wintypes.DWORD),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        status = MemoryStatusEx()
        status.dwLength = ctypes.sizeof(status)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return 0
        return int(status.ullTotalPhys // (1024 * 1024))
    except (AttributeError, OSError, ValueError):
        return 0


def _total_memory_mb() -> int:
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
        if pages > 0 and page_size > 0:
            return int(pages * page_size // (1024 * 1024))
    except (AttributeError, ValueError, OSError):
        pass
    if sys.platform == "win32":
        return _windows_total_memory_mb()
    return 0


def _cgroup_memory_limit_mb() -> int | None:
    for path in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
        try:
            with open(path, encoding="utf-8") as handle:
                raw = handle.read().strip()
        except OSError:
            continue
        if raw.isdigit() and int(raw) < 2**60:
            return int(raw) // (1024 * 1024)
    return None


def detect_hardware() -> HardwareProfile:
    logical = os.cpu_count() or 1
    physical = max(1, logical // 2)
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as handle:
            text = handle.read()
        parsed_logical, parsed_physical = _parse_proc_cpuinfo(text)
        logical = parsed_logical or logical
        physical = parsed_physical or physical
    except OSError:
        pass

    gpu_output = _run_capture(
        [
            "nvidia-smi",
            "--query-gpu=index,name,memory.total,driver_version",
            "--format=csv,noheader,nounits",
        ]
    )
    gpus = _parse_nvidia_smi(gpu_output)
    allowed = os.environ.get("RLPE_GPU_IDS", "").strip()
    if allowed:
        wanted = {int(item) for item in allowed.split(",") if item.strip().isdigit()}
        gpus = tuple(gpu for gpu in gpus if gpu.index in wanted)

    nvcc = _run_capture(["nvcc", "--version"])
    match = re.search(r"release (\d+\.\d+)", nvcc)
    total = _total_memory_mb()
    limit = _cgroup_memory_limit_mb()
    effective = min(total, limit) if total and limit else total or limit or 0
    return HardwareProfile(
        logical_cpus=logical,
        physical_cpus=physical,
        available_cpus=_available_cpus(),
        total_memory_mb=effective,
        memory_limit_mb=limit,
        gpus=gpus,
        cuda_toolkit_version=match.group(1) if match else None,
        source="nvidia-smi" if gpus else "cpu",
    )
