"""Hardware detection and runtime profile resolution using optional vendor tools."""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class GpuDevice:
    index: int
    name: str
    memory_total_mb: int
    driver_version: str | None = None
    uuid: str | None = None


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


@dataclass(frozen=True)
class RuntimeProfile:
    mode: str
    num_workers: int
    workers_per_gpu: int
    torch_threads: int | None
    cv2_threads: int | None
    decode_cache_mb: int
    batch_worker_memory_mb: int
    llm_global_max_concurrent: int
    gpu_ids: tuple[int, ...]


def _clamp(value: int, low: int, high: int) -> int:
    return max(low, min(high, value))


def _validate_override(
    name: str, value: int | None, minimum: int, maximum: int | None = None
) -> None:
    if value is None:
        return
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}")
    if maximum is not None and value > maximum:
        raise ValueError(f"{name} must be <= {maximum}")


def resolve_runtime_profile(
    hardware: HardwareProfile | None,
    *,
    mode: str = "auto",
    num_workers: int | None = None,
    gpu_workers: int | None = None,
    workers_per_gpu: int = 1,
    torch_threads: int | None = None,
    cv2_threads: int | None = None,
    decode_cache_mb: int | None = None,
    cuda_available: bool | None = None,
    default_num_workers: int = 4,
    default_decode_cache_mb: int = 256,
) -> RuntimeProfile:
    if mode not in {"auto", "gpu", "cpu", "off"}:
        raise ValueError(f"hardware_profile must be auto, gpu, cpu, or off; got {mode!r}")
    if workers_per_gpu < 1:
        raise ValueError("workers_per_gpu must be >= 1")
    _validate_override("num_workers", num_workers, 1, 32)
    _validate_override("default_num_workers", default_num_workers, 1, 32)
    _validate_override("gpu_workers", gpu_workers, 1)
    _validate_override("torch_threads", torch_threads, 1, 64)
    _validate_override("cv2_threads", cv2_threads, 1, 64)
    _validate_override("decode_cache_mb", decode_cache_mb, 0, 8192)
    _validate_override("default_decode_cache_mb", default_decode_cache_mb, 0, 8192)

    # "off" means legacy fixed defaults: no hardware detection, no GPU
    # scheduling, and no thread/cache auto-recommendations. Explicit values,
    # including decode_cache_mb=0, still win.
    if mode == "off":
        return RuntimeProfile(
            mode="cpu",
            num_workers=int(default_num_workers if num_workers is None else num_workers),
            workers_per_gpu=1,
            torch_threads=torch_threads,
            cv2_threads=cv2_threads,
            decode_cache_mb=int(
                default_decode_cache_mb if decode_cache_mb is None else decode_cache_mb
            ),
            batch_worker_memory_mb=4096,
            llm_global_max_concurrent=32,
            gpu_ids=(),
        )

    if hardware is None:
        raise ValueError("hardware profile is required unless mode='off'")
    if mode == "gpu" and not hardware.gpus:
        raise ValueError("hardware_profile='gpu' requested but no NVIDIA GPU was detected")
    if mode == "gpu" and cuda_available is False:
        raise ValueError("hardware_profile='gpu' requested but PyTorch CUDA is unavailable")

    use_gpu = mode == "gpu" or (
        mode == "auto" and bool(hardware.gpus) and cuda_available is not False
    )
    if use_gpu:
        # GPU-count upper bounds are irrelevant once CPU mode has been chosen.
        _validate_override("gpu_workers", gpu_workers, 1, len(hardware.gpus))
        detected_gpu_workers = min(len(hardware.gpus), max(1, hardware.physical_cpus // 8))
        gpu_count = (
            _clamp(detected_gpu_workers, 1, len(hardware.gpus))
            if gpu_workers is None
            else gpu_workers
        )
        workers = _clamp(gpu_count * workers_per_gpu, 1, 32) if num_workers is None else num_workers
        default_torch = _clamp(hardware.physical_cpus // (gpu_count * 3), 2, 8)
        gpu_ids = tuple(gpu.index for gpu in hardware.gpus[:gpu_count])
    else:
        # The process may only be allowed to use a subset of the machine
        # (CPU affinity, cgroup quota); never oversubscribe it.
        usable_cpus = max(1, min(hardware.physical_cpus, hardware.available_cpus))
        workers = _clamp(usable_cpus // 2, 4, 32) if num_workers is None else num_workers
        default_torch = 2
        gpu_ids = ()

    workers = int(workers)
    total_mb = max(1, hardware.total_memory_mb)
    default_cache = _clamp(total_mb // max(1, workers * 32), 256, 1024)
    return RuntimeProfile(
        mode="gpu" if use_gpu else "cpu",
        num_workers=workers,
        workers_per_gpu=workers_per_gpu,
        torch_threads=int(default_torch if torch_threads is None else torch_threads),
        cv2_threads=int(2 if cv2_threads is None else cv2_threads),
        decode_cache_mb=int(default_cache if decode_cache_mb is None else decode_cache_mb),
        batch_worker_memory_mb=4096,
        llm_global_max_concurrent=32,
        gpu_ids=gpu_ids,
    )


def _env_optional_int(name: str) -> int | None:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return None
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer, got {raw!r}") from exc


def _cuda_runtime_available() -> bool:
    """Lazily probe PyTorch CUDA without making hardware detection import torch."""
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False


def apply_hardware_profile(
    config: Any,
    *,
    mode: str | None = None,
    explicit_num_workers: int | None = None,
    gpu_workers: int | None = None,
    workers_per_gpu: int | None = None,
    torch_threads: int | None = None,
    cv2_threads: int | None = None,
    decode_cache_mb: int | None = None,
    use_gpu: bool | None = None,
) -> RuntimeProfile:
    from .config import AUTO_MANAGED_CONFIG_FIELDS

    mode = mode or os.environ.get("RLPE_HARDWARE_PROFILE", "auto")
    explicit_before = set(getattr(config, "_explicit_fields", set()))
    if use_gpu is None and "use_gpu" in explicit_before:
        use_gpu = bool(config.use_gpu)
    if use_gpu is True and mode == "cpu":
        raise ValueError("hardware_profile='cpu' conflicts with use_gpu=True")
    if use_gpu is False and mode == "gpu":
        raise ValueError("hardware_profile='gpu' conflicts with use_gpu=False")
    if use_gpu is False and mode == "auto":
        mode = "cpu"
    explicit_num_workers = (
        explicit_num_workers
        if explicit_num_workers is not None
        else _env_optional_int("RLPE_NUM_WORKERS")
    )
    gpu_workers = gpu_workers if gpu_workers is not None else _env_optional_int("RLPE_GPU_WORKERS")
    workers_per_gpu = (
        workers_per_gpu
        if workers_per_gpu is not None
        else _env_optional_int("RLPE_WORKERS_PER_GPU")
    )
    torch_threads = (
        torch_threads if torch_threads is not None else _env_optional_int("RLPE_TORCH_THREADS")
    )
    cv2_threads = cv2_threads if cv2_threads is not None else _env_optional_int("RLPE_CV2_THREADS")
    decode_cache_mb = (
        decode_cache_mb
        if decode_cache_mb is not None
        else _env_optional_int("RLPE_DECODE_CACHE_MB")
    )

    hardware = None
    cuda_available = None
    if mode in {"auto", "gpu", "cpu"}:
        hardware = detect_hardware()
        if mode in {"auto", "gpu"} and hardware.gpus:
            cuda_available = _cuda_runtime_available()
    profile = resolve_runtime_profile(
        hardware,
        mode=mode,
        num_workers=explicit_num_workers,
        gpu_workers=gpu_workers,
        workers_per_gpu=workers_per_gpu if workers_per_gpu is not None else 1,
        torch_threads=torch_threads,
        cv2_threads=cv2_threads,
        decode_cache_mb=decode_cache_mb,
        cuda_available=cuda_available,
        default_num_workers=int(config.num_workers),
        default_decode_cache_mb=int(config.image_decode_cache_mb),
    )
    config.num_workers = profile.num_workers
    config.image_decode_cache_mb = profile.decode_cache_mb
    config.extra["hardware_profile"] = "off" if mode == "off" else profile.mode
    config.extra["gpu_ids"] = list(profile.gpu_ids)
    config.extra["workers_per_gpu"] = profile.workers_per_gpu
    if profile.torch_threads is None:
        config.extra.pop("torch_threads", None)
    else:
        config.extra["torch_threads"] = profile.torch_threads
    if profile.cv2_threads is None:
        config.extra.pop("cv2_threads", None)
    else:
        config.extra["cv2_threads"] = profile.cv2_threads
    if hardware is not None:
        config.extra["effective_memory_mb"] = int(hardware.total_memory_mb)
        # "gpu_count" is the number of GPUs THIS run was assigned (the
        # length of gpu_ids), not how many cards the host happens to have.
        # The host total is kept separately so the two can never be
        # confused again.
        config.extra["gpu_count"] = len(profile.gpu_ids)
        config.extra["gpu_detected_count"] = len(hardware.gpus)
    else:
        config.extra.pop("effective_memory_mb", None)
        config.extra.pop("gpu_count", None)
        config.extra.pop("gpu_detected_count", None)

    # The resolved profile is authoritative for the automatic device
    # selection: a profile that resolved to GPUs must not leave the OCR
    # backend on the CPU. "off" keeps the legacy device selection, and a
    # CPU profile never inherits a CUDA-visible parent environment.
    if mode == "off":
        # "off" keeps the legacy device selection untouched.
        pass
    elif profile.mode == "cpu":
        config.use_gpu = False
        config.yolo_device = "cpu"
        config.sam2_device = "cpu"
    else:
        # The profile resolved to GPUs, so OCR must not stay on the CPU.
        config.use_gpu = True

    for key, env_name, default in (
        ("batch_worker_memory_mb", "RLPE_BATCH_WORKER_MEMORY_MB", profile.batch_worker_memory_mb),
        (
            "llm_global_max_concurrent",
            "RLPE_LLM_GLOBAL_MAX_CONCURRENT",
            profile.llm_global_max_concurrent,
        ),
    ):
        value = config.extra.get(key)
        if value is None:
            value = _env_optional_int(env_name)
        if value is None:
            value = default
        config.extra[key] = value
    if "batch_spawn_stagger_sec" not in config.extra and os.environ.get(
        "RLPE_BATCH_SPAWN_STAGGER_SEC"
    ):
        config.extra["batch_spawn_stagger_sec"] = float(os.environ["RLPE_BATCH_SPAWN_STAGGER_SEC"])
    if profile.mode == "gpu" and config.extra.get("batch_isolation") is None:
        config.extra["batch_isolation"] = "subprocess"

    # Auto-resolution mutates values but must not make them explicit overrides
    # when the config is saved again.
    explicit_fields = getattr(config, "_explicit_fields", None)
    if explicit_fields is not None and hasattr(explicit_fields, "discard"):
        for key in AUTO_MANAGED_CONFIG_FIELDS:
            if key not in explicit_before:
                explicit_fields.discard(key)
    return profile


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
            memory_value = float(parts[2])
            if not math.isfinite(memory_value):
                continue
            memory_mb = int(memory_value)
        except (ValueError, OverflowError):
            continue
        driver_version = parts[3] if len(parts) > 3 else None
        uuid = parts[4] if len(parts) > 4 and parts[4] not in ("", "N/A") else None
        devices.append(GpuDevice(index, parts[1], memory_mb, driver_version, uuid))
    return tuple(devices)


def _parse_cuda_visible_devices(value: str) -> tuple[set[int], set[str]]:
    """Split a CUDA_VISIBLE_DEVICES mask into index and UUID selectors.

    Entries that are neither a device index nor a GPU-UUID are ignored
    instead of raising: a typo must not break hardware detection.
    """
    indexes: set[int] = set()
    uuids: set[str] = set()
    for item in value.split(","):
        item = item.strip()
        if not item:
            continue
        if item.isdigit():
            indexes.add(int(item))
        elif item.startswith("GPU-"):
            uuids.add(item)
    return indexes, uuids


def _filter_gpus_by_visible_devices(
    gpus: tuple[GpuDevice, ...], mask: str
) -> tuple[GpuDevice, ...]:
    """Keep only the GPUs selected by a CUDA_VISIBLE_DEVICES mask."""
    indexes, uuids = _parse_cuda_visible_devices(mask)
    return tuple(
        gpu for gpu in gpus if gpu.index in indexes or (gpu.uuid is not None and gpu.uuid in uuids)
    )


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
        available = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        available = os.cpu_count() or 1
    quota = _cgroup_cpu_quota_cores()
    if quota is not None:
        available = min(available, quota)
    return max(1, available)


def _windows_total_memory_mb() -> int:
    # Keep Windows-only ctypes APIs out of non-Windows type checking.
    if sys.platform != "win32":
        return 0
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


def _read_text_file(path: Path) -> str | None:
    """Best-effort read of a small text file.

    /proc and /sys/fs/cgroup are pseudo filesystems: a read can fail for
    many reasons (missing entry, permission, unreadable content). Hardware
    detection must never break because of them, so every failure is
    reported as "not available".
    """
    try:
        with open(path, encoding="utf-8") as handle:
            return handle.read().strip()
    except Exception:
        return None


def _parse_proc_self_cgroup(text: str) -> tuple[str | None, str | None, str | None]:
    """Return (v2 path, v1 memory path, v1 cpu path) from /proc/self/cgroup.

    Each line reads "hierarchy-ID:controller-list:cgroup-path". An empty
    controller list means the unified hierarchy (cgroup v2).
    """
    v2_path: str | None = None
    memory_path: str | None = None
    cpu_path: str | None = None
    for line in text.splitlines():
        parts = line.split(":", 2)
        if len(parts) < 3:
            continue
        controllers = [item for item in parts[1].split(",") if item]
        cgroup_path = parts[2].strip()
        if not controllers:
            if v2_path is None:
                v2_path = cgroup_path
        elif "memory" in controllers and memory_path is None:
            memory_path = cgroup_path
        elif "cpu" in controllers and cpu_path is None:
            cpu_path = cgroup_path
    return v2_path, memory_path, cpu_path


def _parse_proc_mounts(text: str) -> tuple[str | None, str | None, str | None]:
    """Return (cgroup2 mount point, cgroup memory mount, cgroup cpu mount)."""
    v2_mount: str | None = None
    memory_mount: str | None = None
    cpu_mount: str | None = None
    for line in text.splitlines():
        fields = line.split()
        if len(fields) < 4:
            continue
        mount_point, fstype, options = fields[1], fields[2], fields[3]
        if fstype == "cgroup2" and v2_mount is None:
            v2_mount = mount_point
        elif fstype == "cgroup":
            controller_names = options.split(",")
            if "memory" in controller_names and memory_mount is None:
                memory_mount = mount_point
            elif "cpu" in controller_names and cpu_mount is None:
                cpu_mount = mount_point
    return v2_mount, memory_mount, cpu_mount


def _parse_cgroup_bytes(raw: str) -> int | None:
    """Parse a cgroup byte limit; "max" and huge sentinels mean unlimited."""
    if not raw.isdigit():
        return None
    value = int(raw)
    return value if value < 2**60 else None


def _parse_cgroup_v2_cpu_max(raw: str) -> int | None:
    """Parse a cgroup v2 cpu.max value ("200000 100000" means 2 CPUs)."""
    fields = raw.split()
    if not fields or fields[0] == "max":
        return None
    try:
        quota = int(fields[0])
        period = int(fields[1]) if len(fields) > 1 else 100000
    except ValueError:
        return None
    if quota <= 0 or period <= 0:
        return None
    return max(1, quota // period)


def _parse_cgroup_v1_cpu_quota(quota_raw: str | None, period_raw: str | None) -> int | None:
    """Parse the cgroup v1 cpu.cfs_quota_us / cpu.cfs_period_us pair."""
    if quota_raw is None or not quota_raw.lstrip("-").isdigit():
        return None
    quota = int(quota_raw)
    if quota <= 0:
        return None
    if period_raw is None or not period_raw.isdigit():
        return None
    period = int(period_raw)
    if period <= 0:
        return None
    return max(1, quota // period)


def _read_cgroup_limits(root: Path = Path("/")) -> tuple[int | None, int | None]:
    """Return (memory limit in bytes, CPU quota in cores) for this process.

    root is the filesystem root used to look up the procfs and cgroupfs
    entries; tests pass a temporary directory holding a fake file tree.
    """
    cgroup_text = _read_text_file(root / "proc" / "self" / "cgroup")
    mounts_text = _read_text_file(root / "proc" / "self" / "mounts")
    if not cgroup_text or not mounts_text:
        return None, None

    v2_path, memory_path, cpu_path = _parse_proc_self_cgroup(cgroup_text)
    v2_mount, memory_mount, cpu_mount = _parse_proc_mounts(mounts_text)

    memory_bytes: int | None = None
    cpu_cores: int | None = None

    if v2_mount and v2_path is not None:
        base = Path(v2_mount) / v2_path.lstrip("/")
        raw_memory = _read_text_file(base / "memory.max")
        if raw_memory is not None:
            memory_bytes = _parse_cgroup_bytes(raw_memory)
        raw_cpu = _read_text_file(base / "cpu.max")
        if raw_cpu is not None:
            cpu_cores = _parse_cgroup_v2_cpu_max(raw_cpu)

    if memory_bytes is None and memory_mount and memory_path is not None:
        base = Path(memory_mount) / memory_path.lstrip("/")
        raw_memory = _read_text_file(base / "memory.limit_in_bytes")
        if raw_memory is not None:
            memory_bytes = _parse_cgroup_bytes(raw_memory)

    if cpu_cores is None and cpu_mount and cpu_path is not None:
        base = Path(cpu_mount) / cpu_path.lstrip("/")
        cpu_cores = _parse_cgroup_v1_cpu_quota(
            _read_text_file(base / "cpu.cfs_quota_us"),
            _read_text_file(base / "cpu.cfs_period_us"),
        )

    return memory_bytes, cpu_cores


def _cgroup_cpu_quota_cores() -> int | None:
    """CPU quota (in cores) that the cgroup imposes on this process."""
    _memory_bytes, cpu_cores = _read_cgroup_limits()
    return cpu_cores


def _cgroup_memory_limit_mb() -> int | None:
    limit_bytes, _cpu_cores = _read_cgroup_limits()
    if limit_bytes is not None:
        return limit_bytes // (1024 * 1024)
    # Fall back to the cgroup root: the process cgroup path cannot always
    # be resolved (no procfs, unusual mount layout).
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
            "--query-gpu=index,name,memory.total,driver_version,uuid",
            "--format=csv,noheader,nounits",
        ]
    )
    gpus = _parse_nvidia_smi(gpu_output)
    # A shared host pins the usable GPUs through CUDA_VISIBLE_DEVICES.
    # An unset variable means "no restriction", an empty value means
    # "no GPU at all". Ignoring the mask would dispatch work to the
    # cards the operator explicitly hid.
    visible_devices = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible_devices is not None:
        gpus = _filter_gpus_by_visible_devices(gpus, visible_devices)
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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Inspect RLPE CPU/GPU hardware profile")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    hardware = detect_hardware()
    mode = os.environ.get("RLPE_HARDWARE_PROFILE", "auto")
    cuda_available = _cuda_runtime_available() if mode in {"auto", "gpu"} else None
    workers_per_gpu = _env_optional_int("RLPE_WORKERS_PER_GPU")
    # A broken hardware profile is an operator error: report it instead
    # of dumping a traceback. Invalid worker counts, thread limits or
    # malformed environment values keep raising (documented behaviour).
    profile_error = (
        mode not in {"auto", "gpu", "cpu", "off"}
        or (mode == "gpu" and not hardware.gpus)
        or (mode == "gpu" and cuda_available is False)
    )
    try:
        profile = resolve_runtime_profile(
            hardware,
            mode=mode,
            cuda_available=cuda_available,
            num_workers=_env_optional_int("RLPE_NUM_WORKERS"),
            gpu_workers=_env_optional_int("RLPE_GPU_WORKERS"),
            workers_per_gpu=workers_per_gpu if workers_per_gpu is not None else 1,
            torch_threads=_env_optional_int("RLPE_TORCH_THREADS"),
            cv2_threads=_env_optional_int("RLPE_CV2_THREADS"),
            decode_cache_mb=_env_optional_int("RLPE_DECODE_CACHE_MB"),
            default_num_workers=4,
            default_decode_cache_mb=256,
        )
    except ValueError as exc:
        if not profile_error:
            raise
        # This is an operations diagnostic command: report the problem
        # instead of dumping a traceback on the operator console.
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if args.json:
        print(
            json.dumps(
                {"hardware": asdict(hardware), "runtime": asdict(profile)},
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0
    print(f"CPU: {hardware.physical_cpus} physical / {hardware.logical_cpus} logical")
    print(f"Available CPUs: {hardware.available_cpus}")
    print(f"Memory: {hardware.total_memory_mb} MiB")
    print(f"GPUs: {len(hardware.gpus)}")
    for gpu in hardware.gpus:
        print(f"  GPU {gpu.index}: {gpu.name}, {gpu.memory_total_mb} MiB")
    print(f"CUDA Toolkit: {hardware.cuda_toolkit_version or 'not detected'}")
    print(
        f"Recommended mode: {profile.mode}, workers={profile.num_workers}, "
        f"torch_threads={profile.torch_threads}, decode_cache_mb={profile.decode_cache_mb}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
