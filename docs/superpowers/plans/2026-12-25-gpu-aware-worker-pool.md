# GPU-Aware Worker Pool Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add hardware-aware CPU/GPU worker scheduling so RLPE uses a 48-core, 251 GiB, 4 × RTX 4090 Ubuntu server efficiently while preserving CPU-only compatibility.

**Architecture:** A new hardware module detects CPU affinity, physical cores, memory/cgroup limits, and NVIDIA GPUs. CLI/API/GUI resolve a runtime profile, then the batch scheduler assigns each PDF subprocess to one GPU through `CUDA_VISIBLE_DEVICES` and per-GPU semaphores. Model device selection, thread counts, decode cache, and deployment templates consume the resolved profile.

**Tech Stack:** Python 3.11+, PyTorch, OpenCV, PaddleOCR/EasyOCR, SAM2, Ultralytics YOLO, Transformers/Accelerate, nvidia-smi, systemd, pytest.

## Global Constraints

- Target server: 2 × Intel Xeon Gold 5418Y, 48 physical cores / 96 logical threads, 251 GiB RAM, 57 GiB swap.
- Target GPUs: 4 × NVIDIA GeForce RTX 4090, 24564 MiB VRAM each.
- NVIDIA driver 570.195.03; driver supports CUDA 12.8; installed CUDA Toolkit is 12.4.131.
- Local validation uses conda environment `rlpe` because the user authorized repairing torch only there: `D:/Program Files/ananconda3/envs/rlpe/python.exe`. Do not modify `dev`.
- Ruff must be 0.13.0: `D:/Program Files/ananconda3/envs/rlpe/Scripts/ruff.exe`.
- Coverage gates remain line >= 70% and branch >= 60%; do not lower them.
- Preserve existing public imports, function signatures, config compatibility, and CLI behavior under `hardware_profile="off"`.
- Do not touch the parallel annotation changes in README, pyproject, api/app.py, api/security.py, annotation modules, annotation tests, or web annotation assets.
- Do not create a GitHub Release and do not force-push or rewrite published history.
- All new hardware logic must be testable without a physical GPU.
- Multi-GPU requires subprocess isolation; never assign different GPUs to threads inside one Python process.
- The implementation must not claim true out-of-core row streaming; `run_streaming()` still retains the aggregate in this phase.

---

## File Structure

### New files

- `src/rlpe/hardware.py` — hardware detection, runtime profile resolution, profile application, and `python -m rlpe.hardware` CLI.
- `src/rlpe/_pipeline/gpu_scheduler.py` — round-robin GPU slot assignment and per-GPU semaphores.
- `tests/test_hardware_detection.py` — CPU/RAM/GPU/cgroup detection tests.
- `tests/test_hardware_profile.py` — recommendation algorithm and override tests.
- `tests/test_gpu_scheduler.py` — GPU assignment, semaphore, and environment tests.
- `tests/test_hardware_cli.py` — CLI/config/API wiring tests.
- `tests/test_sam2_device.py` — SAM2 device selection and CPU fallback tests.
- `deploy/ubuntu/rlpe.service` — systemd template for the 4-GPU host.
- `deploy/ubuntu/rlpe-hardware.env.example` — documented environment overrides.
- `docs/guides/GPU_ACCELERATION.md` — Ubuntu deployment, validation, and benchmark guide.

### Modified files

- `src/rlpe/config.py` — typed hardware fields and validation.
- `src/rlpe/config_io.py` — save/load/dump/load worker config round-trip.
- `src/rlpe/_cli/_parser_build.py` — new CLI flags and auto worker default.
- `src/rlpe/_cli/config.py` — example config and dry-run output for hardware fields.
- `src/rlpe/_cli/runtime.py` — resolve and apply hardware profile before pipeline construction.
- `src/rlpe/api/schemas.py` — JobOptions fields and validators.
- `src/rlpe/api/job_execution.py` — forward hardware options and apply profile.
- `src/rlpe/gui/pipeline_worker.py` — optional hardware profile settings and auto mode.
- `src/rlpe/gui/constants.py` — GUI defaults/ranges for hardware profile.
- `src/rlpe/_pipeline/runtime_streaming.py` — create GPU slot pool and wrap subprocess submission.
- `src/rlpe/_pipeline/batch.py` — accept GPU/runtime profile and build child environment.
- `src/rlpe/worker.py` — accept `--gpu-id` and normalize worker device config.
- `src/rlpe/_pipeline/runtime_init.py` — apply torch/OpenCV thread counts and SAM2 device.
- `src/rlpe/_segmentation/config.py` — add `sam2_device` field.
- `src/rlpe/_segmentation/segmenter.py` — use configured SAM2 device instead of hardcoded CUDA.
- `bin/deploy_ubuntu.sh` — optionally install the hardware-aware systemd template.
- `docs/guides/UBUNTU_DEPLOY.md` — link to GPU acceleration guide and update service example.

---

### Task 1: Hardware Detection Core

**Files:**
- Create: `src/rlpe/hardware.py`
- Test: `tests/test_hardware_detection.py`

**Interfaces:**
- Consumes: stdlib only; optional `nvidia-smi` and `nvcc` executables.
- Produces:
  - `GpuDevice(index: int, name: str, memory_total_mb: int, driver_version: str | None = None)`
  - `HardwareProfile(logical_cpus: int, physical_cpus: int, available_cpus: int, total_memory_mb: int, memory_limit_mb: int | None, gpus: tuple[GpuDevice, ...], cuda_toolkit_version: str | None, source: str)`
  - `detect_hardware() -> HardwareProfile`

- [ ] **Step 1: Write failing detection tests**

```python
from rlpe.hardware import detect_hardware, _parse_nvidia_smi, _parse_proc_cpuinfo


def test_parse_nvidia_smi_four_4090():
    output = "\n".join([
        "0, NVIDIA GeForce RTX 4090, 24564, 570.195.03",
        "1, NVIDIA GeForce RTX 4090, 24564, 570.195.03",
        "2, NVIDIA GeForce RTX 4090, 24564, 570.195.03",
        "3, NVIDIA GeForce RTX 4090, 24564, 570.195.03",
    ])
    devices = _parse_nvidia_smi(output)
    assert [d.index for d in devices] == [0, 1, 2, 3]
    assert all(d.memory_total_mb == 24564 for d in devices)


def test_parse_proc_cpuinfo_deduplicates_physical_cores():
    text = "\n".join([
        "processor : 0", "physical id : 0", "core id : 0",
        "processor : 1", "physical id : 0", "core id : 0",
        "processor : 2", "physical id : 0", "core id : 1",
    ])
    logical, physical = _parse_proc_cpuinfo(text)
    assert (logical, physical) == (3, 2)


def test_detect_hardware_returns_finite_profile(monkeypatch):
    monkeypatch.setattr("rlpe.hardware._run_capture", lambda *a, **k: "")
    profile = detect_hardware()
    assert profile.available_cpus >= 1
    assert profile.physical_cpus >= 1
    assert profile.total_memory_mb >= 1
```

- [ ] **Step 2: Run tests and verify failure**

Run: `D:/Program Files/ananconda3/envs/rlpe/python.exe -m pytest tests/test_hardware_detection.py -q`
Expected: FAIL with `ModuleNotFoundError: No module named 'rlpe.hardware'`.

- [ ] **Step 3: Implement detection module**

```python
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from dataclasses import asdict, dataclass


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
    core_id: str | None = None
    for line in text.splitlines():
        if line.startswith("processor"):
            logical += 1
        elif line.startswith("physical id"):
            physical_id = line.split(":", 1)[1].strip()
        elif line.startswith("core id"):
            core_id = line.split(":", 1)[1].strip()
            cores.add((physical_id, core_id))
    return logical, len(cores) or max(1, logical // 2)


def _available_cpus() -> int:
    try:
        return len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        return os.cpu_count() or 1


def _total_memory_mb() -> int:
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
        return int(pages * page_size // (1024 * 1024))
    except (AttributeError, ValueError, OSError):
        return 0


def _cgroup_memory_limit_mb() -> int | None:
    for path in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
        try:
            raw = open(path, encoding="utf-8").read().strip()
        except OSError:
            continue
        if raw.isdigit() and int(raw) < 2**60:
            return int(raw) // (1024 * 1024)
    return None


def detect_hardware() -> HardwareProfile:
    logical = os.cpu_count() or 1
    physical = max(1, logical // 2)
    try:
        text = open("/proc/cpuinfo", encoding="utf-8").read()
        parsed_logical, parsed_physical = _parse_proc_cpuinfo(text)
        logical = parsed_logical or logical
        physical = parsed_physical or physical
    except OSError:
        pass

    gpu_output = _run_capture([
        "nvidia-smi", "--query-gpu=index,name,memory.total,driver_version",
        "--format=csv,noheader,nounits",
    ])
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
```

- [ ] **Step 4: Run detection tests**

Run: `D:/Program Files/ananconda3/envs/rlpe/python.exe -m pytest tests/test_hardware_detection.py -q`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/rlpe/hardware.py tests/test_hardware_detection.py
git commit -m "feat: detect CPU memory and GPU hardware profile"
```

---

### Task 2: Runtime Profile Resolution

**Files:**
- Modify: `src/rlpe/hardware.py`
- Test: `tests/test_hardware_profile.py`

**Interfaces:**
- Consumes: `HardwareProfile` from Task 1.
- Produces:
  - `RuntimeProfile(mode: str, num_workers: int, workers_per_gpu: int, torch_threads: int | None, cv2_threads: int | None, decode_cache_mb: int, batch_worker_memory_mb: int, llm_global_max_concurrent: int, gpu_ids: tuple[int, ...])`
  - `resolve_runtime_profile(hardware, *, mode="auto", num_workers=None, gpu_workers=None, workers_per_gpu=1, torch_threads=None, cv2_threads=None, decode_cache_mb=None) -> RuntimeProfile`

- [ ] **Step 1: Write failing profile tests**

```python
from rlpe.hardware import GpuDevice, HardwareProfile, resolve_runtime_profile


def _profile(gpus=()):
    return HardwareProfile(96, 48, 96, 251 * 1024, None, tuple(gpus), "12.4", "test")


def _gpus(count=4):
    return [GpuDevice(i, "NVIDIA GeForce RTX 4090", 24564, "570.195.03") for i in range(count)]


def test_target_server_gpu_profile():
    profile = resolve_runtime_profile(_profile(_gpus()))
    assert profile.mode == "gpu"
    assert profile.num_workers == 4
    assert profile.workers_per_gpu == 1
    assert profile.torch_threads == 4
    assert profile.cv2_threads == 2
    assert profile.decode_cache_mb == 1024
    assert profile.gpu_ids == (0, 1, 2, 3)


def test_cpu_profile_scales_to_24_workers():
    profile = resolve_runtime_profile(_profile())
    assert profile.mode == "cpu"
    assert profile.num_workers == 24
    assert profile.torch_threads == 2


def test_explicit_overrides_win():
    profile = resolve_runtime_profile(
        _profile(_gpus()), num_workers=2, torch_threads=8, decode_cache_mb=512
    )
    assert profile.num_workers == 2
    assert profile.torch_threads == 8
    assert profile.decode_cache_mb == 512


def test_workers_per_gpu_two():
    profile = resolve_runtime_profile(_profile(_gpus()), workers_per_gpu=2)
    assert profile.num_workers == 8
```

- [ ] **Step 2: Run tests and verify failure**

Run: `D:/Program Files/ananconda3/envs/rlpe/python.exe -m pytest tests/test_hardware_profile.py -q`
Expected: FAIL because `RuntimeProfile` and `resolve_runtime_profile` do not exist.

- [ ] **Step 3: Implement profile resolver**

```python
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


def resolve_runtime_profile(
    hardware: HardwareProfile,
    *,
    mode: str = "auto",
    num_workers: int | None = None,
    gpu_workers: int | None = None,
    workers_per_gpu: int = 1,
    torch_threads: int | None = None,
    cv2_threads: int | None = None,
    decode_cache_mb: int | None = None,
) -> RuntimeProfile:
    if mode not in {"auto", "gpu", "cpu", "off"}:
        raise ValueError(f"hardware_profile must be auto, gpu, cpu, or off; got {mode!r}")
    if workers_per_gpu < 1:
        raise ValueError("workers_per_gpu must be >= 1")

    use_gpu = mode == "gpu" or (mode == "auto" and bool(hardware.gpus))
    if mode == "gpu" and not hardware.gpus:
        raise ValueError("hardware_profile='gpu' requested but no NVIDIA GPU was detected")

    if use_gpu:
        detected_gpu_workers = min(len(hardware.gpus), max(1, hardware.physical_cpus // 8))
        gpu_count = gpu_workers or detected_gpu_workers
        gpu_count = _clamp(gpu_count, 1, len(hardware.gpus))
        workers = num_workers or gpu_count * workers_per_gpu
        default_torch = _clamp(hardware.physical_cpus // (gpu_count * 3), 2, 8)
        gpu_ids = tuple(gpu.index for gpu in hardware.gpus[:gpu_count])
    else:
        workers = num_workers or _clamp(hardware.physical_cpus // 2, 4, 32)
        default_torch = 2
        gpu_ids = ()

    workers = _clamp(int(workers), 1, 32)
    total_mb = max(1, hardware.total_memory_mb)
    default_cache = _clamp(total_mb // max(1, workers * 32), 256, 1024)
    return RuntimeProfile(
        mode="gpu" if use_gpu else "cpu",
        num_workers=workers,
        workers_per_gpu=workers_per_gpu,
        torch_threads=_clamp(int(torch_threads or default_torch), 1, 64),
        cv2_threads=_clamp(int(cv2_threads or 2), 1, 64),
        decode_cache_mb=_clamp(int(decode_cache_mb or default_cache), 0, 8192),
        batch_worker_memory_mb=4096,
        llm_global_max_concurrent=32,
        gpu_ids=gpu_ids,
    )
```

- [ ] **Step 4: Run profile tests**

Run: `D:/Program Files/ananconda3/envs/rlpe/python.exe -m pytest tests/test_hardware_profile.py -q`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/rlpe/hardware.py tests/test_hardware_profile.py
git commit -m "feat: resolve hardware-aware runtime profiles"
```

---

### Task 3: PipelineConfig, Config IO, and CLI Wiring

**Files:**
- Modify: `src/rlpe/config.py`
- Modify: `src/rlpe/config_io.py`
- Modify: `src/rlpe/_cli/_parser_build.py`
- Modify: `src/rlpe/_cli/config.py`
- Modify: `src/rlpe/_cli/runtime.py`
- Test: `tests/test_hardware_cli.py`

**Interfaces:**
- Consumes: `detect_hardware()`, `resolve_runtime_profile()` from Tasks 1-2.
- Produces:
  - `PipelineConfig.hardware_profile: str = "auto"`
  - `PipelineConfig.gpu_workers: int | None = None`
  - `PipelineConfig.workers_per_gpu: int = 1`
  - `PipelineConfig.torch_threads: int | None = None`
  - `PipelineConfig.cv2_threads: int | None = None`
  - `PipelineConfig.sam2_device: str = "auto"`
  - `apply_hardware_profile(config, *, explicit_num_workers=None) -> RuntimeProfile`

- [ ] **Step 1: Write failing CLI/config tests**

```python
from pathlib import Path
from rlpe.config import PipelineConfig
from rlpe.config_io import load_config, save_config
from rlpe.hardware import apply_hardware_profile


def _cfg(tmp_path: Path):
    return PipelineConfig(pdf_dir=tmp_path, work_dir=tmp_path / "work", hardware_profile="off")


def test_config_round_trip_hardware_fields(tmp_path):
    cfg = _cfg(tmp_path)
    cfg.hardware_profile = "gpu"
    cfg.gpu_workers = 4
    cfg.workers_per_gpu = 1
    cfg.torch_threads = 4
    cfg.cv2_threads = 2
    cfg.sam2_device = "cuda"
    path = tmp_path / "config.json"
    save_config(cfg, path)
    loaded = load_config(path)
    assert loaded.hardware_profile == "gpu"
    assert loaded.gpu_workers == 4
    assert loaded.torch_threads == 4
    assert loaded.sam2_device == "cuda"


def test_apply_hardware_profile_off_preserves_workers(tmp_path):
    cfg = _cfg(tmp_path)
    cfg.num_workers = 3
    profile = apply_hardware_profile(cfg, explicit_num_workers=3)
    assert profile.mode == "cpu"
    assert cfg.num_workers == 3


def test_cli_parser_exposes_hardware_flags():
    from rlpe._cli.parser import build_parser
    args = build_parser().parse_args([
        "--pdf-dir", ".", "--work-dir", "wk", "--hardware-profile", "gpu",
        "--gpu-workers", "4", "--workers-per-gpu", "1", "--torch-threads", "4",
    ])
    assert args.hardware_profile == "gpu"
    assert args.gpu_workers == 4
    assert args.workers_per_gpu == 1
    assert args.torch_threads == 4
```

- [ ] **Step 2: Run tests and verify failure**

Run: `D:/Program Files/ananconda3/envs/rlpe/python.exe -m pytest tests/test_hardware_cli.py -q`
Expected: FAIL with missing fields or unexpected CLI arguments.

- [ ] **Step 3: Add typed fields and validation**

In `src/rlpe/config.py`, add fields next to `num_workers` and `image_decode_cache_mb`:

```python
hardware_profile: str = "auto"
gpu_workers: int | None = None
workers_per_gpu: int = 1
torch_threads: int | None = None
cv2_threads: int | None = None
sam2_device: str = "auto"
```

In `__post_init__`, add:

```python
if self.hardware_profile not in {"auto", "gpu", "cpu", "off"}:
    raise ValueError("hardware_profile must be auto, gpu, cpu, or off")
if self.gpu_workers is not None and self.gpu_workers < 1:
    raise ValueError("gpu_workers must be >= 1")
if self.workers_per_gpu < 1:
    raise ValueError("workers_per_gpu must be >= 1")
if self.torch_threads is not None and self.torch_threads < 1:
    raise ValueError("torch_threads must be >= 1")
if self.cv2_threads is not None and self.cv2_threads < 1:
    raise ValueError("cv2_threads must be >= 1")
if self.sam2_device not in {"auto", "cpu", "cuda"}:
    raise ValueError("sam2_device must be auto, cpu, or cuda")
```

- [ ] **Step 4: Persist fields in config IO**

In `save_config`, add payload keys:

```python
"hardware_profile": config.hardware_profile,
"gpu_workers": config.gpu_workers,
"workers_per_gpu": config.workers_per_gpu,
"torch_threads": config.torch_threads,
"cv2_threads": config.cv2_threads,
"sam2_device": config.sam2_device,
```

In `load_config`, pass the same keys through `_coerce`. Preserve `num_workers` default 4 for `hardware_profile="off"`.

- [ ] **Step 5: Add CLI flags**

In `src/rlpe/_cli/_parser_build.py`:

```python
p.add_argument("--hardware-profile", choices=("auto", "gpu", "cpu", "off"), default=None)
p.add_argument("--gpu-workers", type=int, default=None)
p.add_argument("--workers-per-gpu", type=int, default=None)
p.add_argument("--torch-threads", type=int, default=None)
p.add_argument("--cv2-threads", type=int, default=None)
p.add_argument("--sam2-device", choices=("auto", "cpu", "cuda"), default=None)
```

Change `--num-workers` default to `None` and update help to say automatic when omitted. Keep clamping when a value is supplied.

- [ ] **Step 6: Apply profile in CLI runtime**

In `src/rlpe/_cli/runtime.py`, clamp only when `args.num_workers` is not `None`:

```python
if args.num_workers is not None:
    args.num_workers = max(MIN_NUM_WORKERS, min(MAX_NUM_WORKERS, int(args.num_workers)))
```

Because `_coerce(None)` returns the dataclass default, `_maybe_load_config` must also read the raw JSON and attach `_config_explicit_fields = {key for key, value in raw_payload.items() if value is not None}`. In `_prepare_run`, merge the auto-managed fields `{num_workers, hardware_profile, gpu_workers, workers_per_gpu, torch_threads, cv2_threads, sam2_device}` into `args` only when the key is in `_config_explicit_fields`; otherwise leave the parser's `None` intact so environment variables can apply. A non-`None` value here therefore means “CLI or config file explicitly set it”. After building `cfg` and before constructing `RadiolarianPipeline`:

```python
from ..hardware import apply_hardware_profile

profile = apply_hardware_profile(
    cfg,
    mode=args.hardware_profile,
    explicit_num_workers=args.num_workers,
    gpu_workers=args.gpu_workers,
    workers_per_gpu=args.workers_per_gpu,
    torch_threads=args.torch_threads,
    cv2_threads=args.cv2_threads,
    decode_cache_mb=args.image_decode_cache_mb,
)
if args.sam2_device is not None:
    cfg.sam2_device = args.sam2_device
```

Update `EXAMPLE_CONFIG_BODY` in `_cli/config.py` so auto-managed fields are JSON `null`: `num_workers`, `hardware_profile`, `gpu_workers`, `workers_per_gpu`, `torch_threads`, `cv2_threads`, and `sam2_device`. This prevents the generated default config from masking `RLPE_HARDWARE_PROFILE` / `RLPE_NUM_WORKERS`. Add a regression test that loads the generated default config with `RLPE_HARDWARE_PROFILE=off` and `RLPE_NUM_WORKERS=2` and asserts CPU/off profile with two workers. Update the dry-run print to show the resolved values after `_run_pipeline` applies the profile.

Implement `apply_hardware_profile` in `hardware.py`:

```python
def _env_optional_int(name: str) -> int | None:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return None
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer, got {raw!r}") from exc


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
) -> RuntimeProfile:
    mode = mode or os.environ.get("RLPE_HARDWARE_PROFILE", "auto")
    explicit_num_workers = explicit_num_workers if explicit_num_workers is not None else _env_optional_int("RLPE_NUM_WORKERS")
    gpu_workers = gpu_workers if gpu_workers is not None else _env_optional_int("RLPE_GPU_WORKERS")
    workers_per_gpu = workers_per_gpu if workers_per_gpu is not None else _env_optional_int("RLPE_WORKERS_PER_GPU")
    torch_threads = torch_threads if torch_threads is not None else _env_optional_int("RLPE_TORCH_THREADS")
    cv2_threads = cv2_threads if cv2_threads is not None else _env_optional_int("RLPE_CV2_THREADS")
    decode_cache_mb = decode_cache_mb if decode_cache_mb is not None else _env_optional_int("RLPE_DECODE_CACHE_MB")
    if mode == "off":
        if explicit_num_workers is not None:
            _validate_override("num_workers", explicit_num_workers, 1, 32)
        workers = explicit_num_workers if explicit_num_workers is not None else config.num_workers
        profile = RuntimeProfile("cpu", int(workers), 1, 1, 1,
                                 int(config.image_decode_cache_mb), 4096, 32, ())
        config.num_workers = profile.num_workers
        config.extra["hardware_profile"] = "off"
        config.extra["gpu_ids"] = []
        config.extra["workers_per_gpu"] = 1
        config.extra.pop("torch_threads", None)
        config.extra.pop("cv2_threads", None)
        return profile
    hardware = detect_hardware()
    profile = resolve_runtime_profile(
        hardware, mode=mode, num_workers=explicit_num_workers,
        gpu_workers=gpu_workers,
        workers_per_gpu=workers_per_gpu if workers_per_gpu is not None else 1,
        torch_threads=torch_threads, cv2_threads=cv2_threads,
        decode_cache_mb=decode_cache_mb,
    )
    config.num_workers = profile.num_workers
    config.image_decode_cache_mb = profile.decode_cache_mb
    config.extra["hardware_profile"] = profile.mode
    config.extra["gpu_ids"] = list(profile.gpu_ids)
    config.extra["workers_per_gpu"] = profile.workers_per_gpu
    config.extra["torch_threads"] = profile.torch_threads
    config.extra["cv2_threads"] = profile.cv2_threads
    if config.extra.get("batch_worker_memory_mb") is None:
        config.extra["batch_worker_memory_mb"] = _env_optional_int("RLPE_BATCH_WORKER_MEMORY_MB")
    if config.extra["batch_worker_memory_mb"] is None:
        config.extra["batch_worker_memory_mb"] = profile.batch_worker_memory_mb
    if config.extra.get("llm_global_max_concurrent") is None:
        config.extra["llm_global_max_concurrent"] = _env_optional_int("RLPE_LLM_GLOBAL_MAX_CONCURRENT")
    if config.extra["llm_global_max_concurrent"] is None:
        config.extra["llm_global_max_concurrent"] = profile.llm_global_max_concurrent
    if "batch_spawn_stagger_sec" not in config.extra and os.environ.get("RLPE_BATCH_SPAWN_STAGGER_SEC"):
        config.extra["batch_spawn_stagger_sec"] = float(os.environ["RLPE_BATCH_SPAWN_STAGGER_SEC"])
    if profile.mode == "gpu" and config.extra.get("batch_isolation") is None:
        config.extra["batch_isolation"] = "subprocess"
    return profile
```

- [ ] **Step 7: Run CLI/config tests**

Run: `D:/Program Files/ananconda3/envs/rlpe/python.exe -m pytest tests/test_hardware_cli.py -q`
Expected: PASS.

- [ ] **Step 8: Commit**

```bash
git add src/rlpe/config.py src/rlpe/config_io.py src/rlpe/_cli/_parser_build.py src/rlpe/_cli/config.py src/rlpe/_cli/runtime.py src/rlpe/hardware.py tests/test_hardware_cli.py
git commit -m "feat: wire hardware profiles into config and CLI"
```

---

### Task 4: API and GUI Wiring

**Files:**
- Modify: `src/rlpe/api/schemas.py`
- Modify: `src/rlpe/api/job_execution.py`
- Modify: `src/rlpe/gui/constants.py`
- Modify: `src/rlpe/gui/pipeline_worker.py`
- Test: `tests/test_hardware_api_gui.py`

**Interfaces:**
- Consumes: `apply_hardware_profile()` from Task 3.
- Produces:
  - `JobOptions.hardware_profile: str | None = None`
  - `JobOptions.gpu_workers: int | None = None`
  - `JobOptions.workers_per_gpu: int | None = None`
  - `JobOptions.torch_threads: int | None = None`
  - `JobOptions.cv2_threads: int | None = None`
  - GUI setting `hardware_profile` with values `auto|cpu|gpu|off`.

- [ ] **Step 1: Write failing API/GUI tests**

```python
import pytest
from pydantic import ValidationError
from rlpe.api.schemas import JobOptions


def test_job_options_accepts_hardware_profile():
    opts = JobOptions(hardware_profile="gpu", gpu_workers=4, workers_per_gpu=1,
                      torch_threads=4, cv2_threads=2)
    assert opts.hardware_profile == "gpu"
    assert opts.gpu_workers == 4


def test_job_options_rejects_bad_hardware_profile():
    with pytest.raises(ValidationError):
        JobOptions(hardware_profile="magic")


def test_job_options_rejects_zero_workers_per_gpu():
    with pytest.raises(ValidationError):
        JobOptions(workers_per_gpu=0)


def test_default_job_options_gpu_profile_uses_subprocess(monkeypatch, tmp_path):
    from rlpe.config import PipelineConfig
    from rlpe.hardware import GpuDevice, HardwareProfile, apply_hardware_profile

    hardware = HardwareProfile(
        logical_cpus=96,
        physical_cpus=48,
        available_cpus=96,
        total_memory_mb=251 * 1024,
        memory_limit_mb=None,
        gpus=tuple(GpuDevice(i, "NVIDIA GeForce RTX 4090", 24564, "570.195.03") for i in range(4)),
        cuda_toolkit_version="12.4",
        source="test",
    )
    monkeypatch.setattr("rlpe.hardware.detect_hardware", lambda: hardware)
    opts = JobOptions()
    cfg = PipelineConfig(pdf_dir=tmp_path, work_dir=tmp_path / "work")
    cfg.extra["batch_isolation"] = opts.batch_isolation
    apply_hardware_profile(
        cfg,
        mode=opts.hardware_profile,
        explicit_num_workers=opts.num_workers,
        workers_per_gpu=opts.workers_per_gpu,
        decode_cache_mb=opts.image_decode_cache_mb,
    )
    assert cfg.extra["batch_isolation"] == "subprocess"


def test_default_job_options_honors_env_off(monkeypatch, tmp_path):
    from rlpe.config import PipelineConfig
    from rlpe.hardware import apply_hardware_profile

    monkeypatch.setenv("RLPE_HARDWARE_PROFILE", "off")
    opts = JobOptions()
    cfg = PipelineConfig(pdf_dir=tmp_path, work_dir=tmp_path / "work")
    profile = apply_hardware_profile(
        cfg,
        mode=opts.hardware_profile,
        explicit_num_workers=opts.num_workers,
        workers_per_gpu=opts.workers_per_gpu,
        decode_cache_mb=opts.image_decode_cache_mb,
    )
    assert profile.mode == "cpu"
    assert profile.gpu_ids == ()


def test_explicit_zero_decode_cache_survives_api_profile(monkeypatch, tmp_path):
    from rlpe.config import PipelineConfig
    from rlpe.hardware import GpuDevice, HardwareProfile, apply_hardware_profile

    hardware = HardwareProfile(
        logical_cpus=96,
        physical_cpus=48,
        available_cpus=96,
        total_memory_mb=251 * 1024,
        memory_limit_mb=None,
        gpus=tuple(GpuDevice(i, "NVIDIA GeForce RTX 4090", 24564, "570.195.03") for i in range(4)),
        cuda_toolkit_version="12.4",
        source="test",
    )
    monkeypatch.setattr("rlpe.hardware.detect_hardware", lambda: hardware)
    opts = JobOptions(image_decode_cache_mb=0)
    cfg = PipelineConfig(pdf_dir=tmp_path, work_dir=tmp_path / "work")
    apply_hardware_profile(
        cfg,
        mode=opts.hardware_profile,
        explicit_num_workers=opts.num_workers,
        workers_per_gpu=opts.workers_per_gpu,
        decode_cache_mb=opts.image_decode_cache_mb,
    )
    assert cfg.image_decode_cache_mb == 0
```

- [ ] **Step 2: Run tests and verify failure**

Run: `D:/Program Files/ananconda3/envs/rlpe/python.exe -m pytest tests/test_hardware_api_gui.py -q`
Expected: FAIL because JobOptions does not declare the fields.

- [ ] **Step 3: Add API fields and validators**

In `JobOptions`:

```python
hardware_profile: str | None = None
gpu_workers: int | None = None
workers_per_gpu: int | None = None
torch_threads: int | None = None
cv2_threads: int | None = None
```

Add validators:

```python
@field_validator("hardware_profile")
@classmethod
def _validate_hardware_profile(cls, v: str | None) -> str | None:
    if v is None:
        return None
    if v not in {"auto", "gpu", "cpu", "off"}:
        raise ValueError("hardware_profile must be auto, gpu, cpu, or off")
    return v

@field_validator("gpu_workers", "workers_per_gpu", "torch_threads", "cv2_threads")
@classmethod
def _validate_positive_hardware_int(cls, v: int | None) -> int | None:
    if v is not None and v < 1:
        raise ValueError("hardware worker/thread values must be >= 1")
    return v
```

- [ ] **Step 4: Forward and apply API options**

In `job_execution.py`, extend the forwarded key tuple with the five new keys. After `PipelineConfig` construction and before `RadiolarianPipeline(cfg)`:

```python
from ..hardware import apply_hardware_profile

profile = apply_hardware_profile(
    cfg,
    mode=options.get("hardware_profile"),
    explicit_num_workers=options.get("num_workers"),
    gpu_workers=options.get("gpu_workers"),
    workers_per_gpu=options.get("workers_per_gpu"),
    torch_threads=options.get("torch_threads"),
    cv2_threads=options.get("cv2_threads"),
    decode_cache_mb=options.get("image_decode_cache_mb"),
)
if profile.mode == "gpu" and options.get("batch_isolation") is None:
    cfg.extra["batch_isolation"] = "subprocess"
```

- [ ] **Step 5: Add GUI profile setting**

In `gui/constants.py`:

```python
DEFAULT_HARDWARE_PROFILE: Final[str] = "auto"
HARDWARE_PROFILES: Final[tuple[str, ...]] = ("auto", "gpu", "cpu", "off")
```

In `gui/pipeline_worker.py`, read `hardware_raw = s.get("hardware_profile")` and convert `None` or `"auto"` to `None` before calling `apply_hardware_profile`, so environment variables can apply. If the value is `None` or `"auto"` and the stored `num_workers` equals `DEFAULT_NUM_WORKERS`, pass `explicit_num_workers=None`; otherwise pass the stored value. Pass `workers_per_gpu=s.get("workers_per_gpu")` and `decode_cache_mb=s.get("image_decode_cache_mb")` without replacing `None` with defaults. Call `apply_hardware_profile` after constructing `cfg`.

- [ ] **Step 6: Run API/GUI tests**

Run: `D:/Program Files/ananconda3/envs/rlpe/python.exe -m pytest tests/test_hardware_api_gui.py -q`
Expected: PASS.

- [ ] **Step 7: Commit**

```bash
git add src/rlpe/api/schemas.py src/rlpe/api/job_execution.py src/rlpe/gui/constants.py src/rlpe/gui/pipeline_worker.py tests/test_hardware_api_gui.py
git commit -m "feat: expose hardware profiles through API and GUI"
```

---

### Task 5: GPU-Aware Batch Scheduler

**Files:**
- Create: `src/rlpe/_pipeline/gpu_scheduler.py`
- Modify: `src/rlpe/_pipeline/runtime_streaming.py`
- Modify: `src/rlpe/_pipeline/batch.py`
- Modify: `src/rlpe/worker.py`
- Test: `tests/test_gpu_scheduler.py`

**Interfaces:**
- Consumes: `RuntimeProfile.gpu_ids`, `RuntimeProfile.workers_per_gpu`.
- Produces:
  - `GpuSlotCancelled(RuntimeError)`
  - `GpuSlotPool(gpu_ids: tuple[int, ...], workers_per_gpu: int = 1)`
  - `GpuSlotPool.acquire(cancel_event: threading.Event | None = None) -> int | None`
  - `GpuSlotPool.release(gpu_id: int | None) -> None`
  - `shared_gpu_slot_pool(gpu_ids: tuple[int, ...], workers_per_gpu: int = 1) -> GpuSlotPool`
  - Shared pools canonicalize GPU IDs and coordinate capacity per physical GPU across overlapping collections; conflicting capacities on any shared GPU raise `ValueError`, and empty CPU pools ignore capacity.
  - `_build_worker_env(base_env: dict[str, str], *, gpu_id: int | None, torch_threads: int) -> dict[str, str]`
  - `RadiolarianPipeline._process_one_pdf_in_subprocess(pdf_path, worker_config_path, *, gpu_id=None, runtime_profile=None)`
  - `rlpe.worker --gpu-id`

- [ ] **Step 1: Write failing scheduler tests**

```python
from rlpe._pipeline.gpu_scheduler import GpuSlotPool


def test_round_robin_gpu_ids_without_blocking():
    import threading
    pool = GpuSlotPool((0, 1, 2, 3), workers_per_gpu=2)
    assert [pool.acquire() for _ in range(4)] == [0, 1, 2, 3]
    acquired = []
    thread = threading.Thread(target=lambda: acquired.append(pool.acquire()))
    thread.start()
    thread.join(timeout=2)
    assert not thread.is_alive()
    assert acquired == [0]


def test_per_gpu_limit_blocks_only_the_busy_gpu():
    pool = GpuSlotPool((0, 1), workers_per_gpu=1)
    assert pool.acquire() == 0
    assert pool.acquire() == 1
    pool.release(1)
    assert pool.acquire() == 1


def test_out_of_order_completion_reuses_the_freed_gpu():
    pool = GpuSlotPool((0, 1, 2, 3), workers_per_gpu=1)
    assert [pool.acquire() for _ in range(4)] == [0, 1, 2, 3]
    pool.release(1)
    assert pool.acquire() == 1


def test_empty_gpu_pool_returns_none():
    pool = GpuSlotPool(())
    assert pool.acquire() is None
    pool.release(None)


def test_acquire_can_be_cancelled_while_all_gpus_are_busy():
    import threading
    from rlpe._pipeline.gpu_scheduler import GpuSlotCancelled

    pool = GpuSlotPool((0,), workers_per_gpu=1)
    assert pool.acquire() == 0
    cancel = threading.Event()
    errors = []

    def waiter():
        try:
            pool.acquire(cancel_event=cancel)
        except GpuSlotCancelled as exc:
            errors.append(exc)

    thread = threading.Thread(target=waiter)
    thread.start()
    cancel.set()
    thread.join(timeout=2)
    assert not thread.is_alive()
    assert len(errors) == 1


def test_build_worker_env_masks_gpu_and_threads():
    from rlpe._pipeline.batch import _build_worker_env

    env = _build_worker_env({}, gpu_id=2, torch_threads=4)
    assert env["CUDA_VISIBLE_DEVICES"] == "2"
    assert env["RLPE_GPU_ID"] == "2"
    assert env["RLPE_HARDWARE_PROFILE"] == "gpu"
    assert env["OMP_NUM_THREADS"] == "4"
    assert env["MKL_NUM_THREADS"] == "4"
    assert env["OPENBLAS_NUM_THREADS"] == "4"


def test_build_worker_env_cpu_path_keeps_base_env():
    from rlpe._pipeline.batch import _build_worker_env

    env = _build_worker_env({"KEEP": "yes"}, gpu_id=None, torch_threads=2)
    assert env["KEEP"] == "yes"
    assert "CUDA_VISIBLE_DEVICES" not in env
    assert env["OMP_NUM_THREADS"] == "2"


def test_shared_gpu_pool_canonicalizes_gpu_order():
    from rlpe._pipeline.gpu_scheduler import shared_gpu_slot_pool

    first = shared_gpu_slot_pool((3, 4), workers_per_gpu=1)
    second = shared_gpu_slot_pool((4, 3), workers_per_gpu=1)
    assert first is second


def test_shared_gpu_pool_overlap_shares_physical_capacity():
    from rlpe._pipeline.gpu_scheduler import shared_gpu_slot_pool

    first = shared_gpu_slot_pool((5, 6), workers_per_gpu=1)
    second = shared_gpu_slot_pool((6, 7), workers_per_gpu=1)
    assert first.acquire() == 5
    assert first.acquire() == 6
    assert second.acquire() == 7
    first.release(6)
    assert second.acquire() == 6
    first.release(5)
    second.release(7)
    second.release(6)


def test_shared_gpu_pool_rejects_conflicting_capacity_on_overlap():
    import pytest
    from rlpe._pipeline.gpu_scheduler import shared_gpu_slot_pool

    shared_gpu_slot_pool((8, 9), workers_per_gpu=1)
    with pytest.raises(ValueError, match="workers_per_gpu"):
        shared_gpu_slot_pool((9, 10), workers_per_gpu=2)


def test_shared_gpu_pool_allows_disjoint_capacities():
    from rlpe._pipeline.gpu_scheduler import shared_gpu_slot_pool

    shared_gpu_slot_pool((11,), workers_per_gpu=1)
    shared_gpu_slot_pool((12,), workers_per_gpu=2)


def test_shared_empty_pool_ignores_capacity():
    from rlpe._pipeline.gpu_scheduler import shared_gpu_slot_pool

    first = shared_gpu_slot_pool((), workers_per_gpu=1)
    second = shared_gpu_slot_pool((), workers_per_gpu=2)
    assert first is second
    assert first.acquire() is None


def test_inprocess_gpu_rejection_does_not_register_pool(tmp_path):
    import pytest

    from rlpe._pipeline.gpu_scheduler import shared_gpu_slot_pool
    from rlpe.config import PipelineConfig
    from rlpe.pipeline import RadiolarianPipeline

    pdf = tmp_path / "paper.pdf"
    pdf.write_bytes(b"%PDF-1.4 stub")
    pipe = RadiolarianPipeline(
        PipelineConfig(
            pdf_dir=tmp_path,
            work_dir=tmp_path / "w",
            extra={
                "gpu_ids": [13],
                "workers_per_gpu": 2,
                "batch_isolation": "inprocess",
                "batch_spawn_stagger_sec": 0,
            },
        )
    )
    with pytest.raises(ValueError, match="subprocess"):
        list(pipe.run_streaming())
    pool = shared_gpu_slot_pool((13,), workers_per_gpu=1)
    assert pool.acquire() == 13
    pool.release(13)
```

- [ ] **Step 2: Run tests and verify failure**

Run: `D:/Program Files/ananconda3/envs/rlpe/python.exe -m pytest tests/test_gpu_scheduler.py -q`
Expected: FAIL with missing module.

- [ ] **Step 3: Implement GPU slot pool**

```python
from __future__ import annotations

import threading


class GpuSlotCancelled(RuntimeError):
    pass


class GpuSlotPool:
    def __init__(
        self,
        gpu_ids: tuple[int, ...],
        workers_per_gpu: int = 1,
        *,
        _condition: threading.Condition | None = None,
        _in_use: dict[int, int] | None = None,
    ) -> None:
        if workers_per_gpu < 1:
            raise ValueError("workers_per_gpu must be >= 1")
        self._gpu_ids = tuple(gpu_ids)
        self.workers_per_gpu = workers_per_gpu
        self._condition = _condition or threading.Condition()
        self._next = 0
        self._in_use = (
            _in_use
            if _in_use is not None
            else {gpu_id: 0 for gpu_id in self._gpu_ids}
        )

    def acquire(self, cancel_event: threading.Event | None = None) -> int | None:
        if cancel_event is not None and cancel_event.is_set():
            raise GpuSlotCancelled("cancelled while waiting for GPU slot")
        if not self._gpu_ids:
            return None
        with self._condition:
            while True:
                if cancel_event is not None and cancel_event.is_set():
                    raise GpuSlotCancelled("cancelled while waiting for GPU slot")
                count = len(self._gpu_ids)
                for offset in range(count):
                    index = (self._next + offset) % count
                    gpu_id = self._gpu_ids[index]
                    if self._in_use[gpu_id] < self.workers_per_gpu:
                        self._in_use[gpu_id] += 1
                        self._next = (index + 1) % count
                        return gpu_id
                self._condition.wait(timeout=0.1)

    def release(self, gpu_id: int | None) -> None:
        if gpu_id is None:
            return
        with self._condition:
            self._in_use[gpu_id] -= 1
            self._condition.notify_all()


_EMPTY_POOL = GpuSlotPool(())
_POOLS: dict[tuple[int, ...], GpuSlotPool] = {}
_GPU_CAPACITIES: dict[int, int] = {}
_GPU_IN_USE: dict[int, int] = {}
_GPU_CONDITION = threading.Condition()
_POOLS_LOCK = threading.Lock()


def shared_gpu_slot_pool(
    gpu_ids: tuple[int, ...], workers_per_gpu: int = 1
) -> GpuSlotPool:
    if workers_per_gpu < 1:
        raise ValueError("workers_per_gpu must be >= 1")
    key = tuple(sorted(set(gpu_ids)))
    if not key:
        return _EMPTY_POOL
    with _POOLS_LOCK:
        for gpu_id in key:
            existing = _GPU_CAPACITIES.get(gpu_id)
            if existing is not None and existing != workers_per_gpu:
                raise ValueError(
                    f"GPU {gpu_id} already has workers_per_gpu={existing}; "
                    f"requested {workers_per_gpu}"
                )
        pool = _POOLS.get(key)
        if pool is None:
            for gpu_id in key:
                _GPU_CAPACITIES[gpu_id] = workers_per_gpu
                _GPU_IN_USE.setdefault(gpu_id, 0)
            pool = GpuSlotPool(
                key,
                workers_per_gpu,
                _condition=_GPU_CONDITION,
                _in_use=_GPU_IN_USE,
            )
            _POOLS[key] = pool
        return pool
```

- [ ] **Step 4: Wrap subprocess submission**

In `runtime_streaming.py`, after resolving `isolation` and `pool_workers`:

```python
from .gpu_scheduler import GpuSlotCancelled, shared_gpu_slot_pool

gpu_ids = tuple(int(item) for item in self.config.extra.get("gpu_ids", []))
workers_per_gpu = int(self.config.extra.get("workers_per_gpu", 1))
if gpu_ids and isolation != "subprocess":
    raise ValueError("multi-GPU scheduling requires batch_isolation='subprocess'")
gpu_pool = shared_gpu_slot_pool(gpu_ids, workers_per_gpu)
```

Before defining the closure, restore the worker config handoff:

```python
worker_config_path = (
    self._dump_worker_config(effective_workers=pool_workers)
    if isolation == "subprocess"
    else None
)
```

Replace the `submit_fn` block with:

```python
def _submit_with_gpu(pdf_path: Path) -> list[dict[str, Any]]:
    if cancel_event is not None and cancel_event.is_set():
        raise _compat.PipelineCancelledError("cancelled before GPU slot acquisition")
    try:
        gpu_id = gpu_pool.acquire(cancel_event=cancel_event)
    except GpuSlotCancelled as exc:
        raise _compat.PipelineCancelledError("cancelled while waiting for GPU slot") from exc
    try:
        if cancel_event is not None and cancel_event.is_set():
            raise _compat.PipelineCancelledError("cancelled after GPU slot acquisition")
        if isolation == "subprocess":
            return self._process_one_pdf_in_subprocess(
                pdf_path,
                worker_config_path,
                gpu_id=gpu_id,
                runtime_profile=self.config.extra,
            )
        return self._process_one_pdf(pdf_path)
    finally:
        gpu_pool.release(gpu_id)

submit_fn = _submit_with_gpu
```

Keep the existing spawn-stagger and cancellation logic unchanged.

- [ ] **Step 5: Add child environment and worker argument**

In `batch.py`, extend the signature:

```python
def _process_one_pdf_in_subprocess(
    self,
    pdf_path: Path,
    worker_config_path: Path,
    *,
    gpu_id: int | None = None,
    runtime_profile: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
```

Add a module-level pure helper in `batch.py`:

```python
def _build_worker_env(
    base_env: dict[str, str],
    *,
    gpu_id: int | None,
    torch_threads: int,
) -> dict[str, str]:
    env = dict(base_env)
    if gpu_id is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
        env["RLPE_GPU_ID"] = str(gpu_id)
        env["RLPE_HARDWARE_PROFILE"] = "gpu"
    threads = str(max(1, int(torch_threads)))
    env["OMP_NUM_THREADS"] = threads
    env["MKL_NUM_THREADS"] = threads
    env["OPENBLAS_NUM_THREADS"] = threads
    return env
```

In `_process_one_pdf_in_subprocess`, replace `env = os.environ.copy()` with:

```python
profile = runtime_profile or self.config.extra
env = _build_worker_env(
    os.environ.copy(),
    gpu_id=gpu_id,
    torch_threads=int(profile.get("torch_threads", 1)),
)
```

Add `--gpu-id` to the worker command only when `gpu_id is not None`.

Add behavior regressions that call `run_streaming()` with mocked `_dump_worker_config` and `_process_one_pdf_in_subprocess` for both no-GPU and `gpu_ids=(0,)` subprocess paths. Assert the worker is called, no `UnboundLocalError` occurs, and the GPU path receives `gpu_id=0`.

In `worker.py`:

```python
parser.add_argument("--gpu-id", type=int, default=None)
...
if args.gpu_id is not None:
    config.yolo_device = "0"
    config.sam2_device = "cuda"
    config.extra["gpu_id"] = args.gpu_id
```

- [ ] **Step 6: Run scheduler tests**

Run: `D:/Program Files/ananconda3/envs/rlpe/python.exe -m pytest tests/test_gpu_scheduler.py -q`
Expected: PASS.

- [ ] **Step 7: Commit**

```bash
git add src/rlpe/_pipeline/gpu_scheduler.py src/rlpe/_pipeline/runtime_streaming.py src/rlpe/_pipeline/batch.py src/rlpe/worker.py tests/test_gpu_scheduler.py
git commit -m "feat: schedule PDF workers across available GPUs"
```

---

### Task 6: Model Device Plumbing

**Files:**
- Modify: `src/rlpe/_segmentation/config.py`
- Modify: `src/rlpe/_segmentation/segmenter.py`
- Modify: `src/rlpe/_pipeline/runtime_init.py`
- Modify: `src/rlpe/worker.py`
- Test: `tests/test_sam2_device.py`

**Interfaces:**
- Consumes: `PipelineConfig.sam2_device`.
- Produces:
  - `SegmentationConfig.sam2_device: str = "auto"`
  - `PanelSegmenter._resolve_sam2_device() -> str`
  - `rlpe.worker._apply_gpu_id(config, gpu_id) -> None`
  - SAM2 `build_sam2(..., device=<resolved>)`

- [ ] **Step 1: Write failing SAM2 device tests**

```python
import sys
import types
from unittest.mock import MagicMock

from rlpe._segmentation.config import SegmentationConfig
from rlpe._segmentation.segmenter import PanelSegmenter


def _install_fake_sam2(monkeypatch):
    sam2 = types.ModuleType("sam2")
    sam2.__path__ = []
    build_module = types.ModuleType("sam2.build_sam")
    build_module.build_sam2 = MagicMock()
    predictor_module = types.ModuleType("sam2.sam2_image_predictor")
    predictor_module.SAM2ImagePredictor = MagicMock()
    monkeypatch.setitem(sys.modules, "sam2", sam2)
    monkeypatch.setitem(sys.modules, "sam2.build_sam", build_module)
    monkeypatch.setitem(sys.modules, "sam2.sam2_image_predictor", predictor_module)
    return build_module.build_sam2


def test_sam2_explicit_cpu_device(monkeypatch):
    build = _install_fake_sam2(monkeypatch)
    seg = PanelSegmenter(config=SegmentationConfig(use_sam2=True, sam2_device="cpu"))
    seg._lazy_init_sam2()
    assert build.call_args.kwargs["device"] == "cpu"


def test_sam2_auto_uses_cuda_when_available(monkeypatch):
    build = _install_fake_sam2(monkeypatch)
    fake_torch = types.ModuleType("torch")
    fake_torch.cuda = types.SimpleNamespace(is_available=lambda: True)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    seg = PanelSegmenter(config=SegmentationConfig(use_sam2=True, sam2_device="auto"))
    seg._lazy_init_sam2()
    assert build.call_args.kwargs["device"] == "cuda"
```

- [ ] **Step 2: Run tests and verify failure**

Run: `D:/Program Files/ananconda3/envs/rlpe/python.exe -m pytest tests/test_sam2_device.py -q`
Expected: FAIL because `SegmentationConfig` has no `sam2_device`.

- [ ] **Step 3: Implement device selection**

Append to the end of `SegmentationConfig` so existing positional constructor arguments keep their order:

```python
sam2_device: str = "auto"
```

In `PanelSegmenter`:

```python
def _resolve_sam2_device(self) -> str:
    if self.config.sam2_device != "auto":
        return self.config.sam2_device
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"
```

Replace `device="cuda"` with `device=self._resolve_sam2_device()`.

In `runtime_init.py`, pass `sam2_device=config.sam2_device` into `SegmentationConfig`.

- [ ] **Step 4: Implement and verify worker GPU normalization**

In `src/rlpe/worker.py`, add:

```python
def _apply_gpu_id(config: Any, gpu_id: int | None) -> None:
    if gpu_id is None:
        return
    config.yolo_device = "0"
    config.sam2_device = "cuda"
    config.extra["gpu_id"] = gpu_id
```

Call `_apply_gpu_id(config, args.gpu_id)` immediately after `load_worker_config`.

Add a concrete test:

```python
from rlpe.config import PipelineConfig
from rlpe.worker import _apply_gpu_id


def test_worker_gpu_id_normalizes_devices(tmp_path):
    cfg = PipelineConfig(pdf_dir=tmp_path, work_dir=tmp_path / "work")
    _apply_gpu_id(cfg, 2)
    assert cfg.yolo_device == "0"
    assert cfg.sam2_device == "cuda"
    assert cfg.extra["gpu_id"] == 2
```

For OCR and the local LLM, the scheduler tests assert that the child environment contains `CUDA_VISIBLE_DEVICES=<physical_id>`; no model code change is required because both libraries honor the mask.

- [ ] **Step 5: Run device tests**

Run: `D:/Program Files/ananconda3/envs/rlpe/python.exe -m pytest tests/test_sam2_device.py tests/test_gpu_scheduler.py -q`
Expected: PASS.

- [ ] **Step 6: Commit**

```bash
git add src/rlpe/_segmentation/config.py src/rlpe/_segmentation/segmenter.py src/rlpe/_pipeline/runtime_init.py src/rlpe/worker.py tests/test_sam2_device.py
git commit -m "fix: make SAM2 device configurable with CPU fallback"
```

---

### Task 7: Thread and Memory Runtime Tuning

**Files:**
- Modify: `src/rlpe/_pipeline/runtime_init.py`
- Modify: `src/rlpe/_pipeline/runtime_streaming.py`
- Modify: `src/rlpe/hardware.py`
- Modify: `src/rlpe/_cli/config.py`
- Test: `tests/test_hardware_runtime.py`
- Test: `tests/test_hardware_cli.py`

**Interfaces:**
- Consumes: `config.extra["torch_threads"]`, `config.extra["cv2_threads"]`, `config.image_decode_cache_mb`.
- Produces: deterministic per-worker thread limits and memory-capped worker count.

- [ ] **Step 1: Write failing runtime tests**

```python
from unittest.mock import patch
from rlpe.config import PipelineConfig


def test_runtime_applies_torch_and_cv2_threads(tmp_path):
    cfg = PipelineConfig(
        pdf_dir=tmp_path,
        work_dir=tmp_path / "w",
        hardware_profile="off",
        extra={"torch_threads": 4, "cv2_threads": 2, "clamp_torch_threads": False},
    )
    with patch("torch.set_num_threads") as torch_threads, patch("cv2.setNumThreads") as cv2_threads:
        from rlpe.pipeline import RadiolarianPipeline
        RadiolarianPipeline(cfg)
        torch_threads.assert_called_once_with(4)
        cv2_threads.assert_called_once_with(2)


def test_runtime_off_without_thread_overrides_preserves_legacy_clamp(tmp_path):
    cfg = PipelineConfig(
        pdf_dir=tmp_path,
        work_dir=tmp_path / "w",
        hardware_profile="off",
        extra={"clamp_torch_threads": 3},
    )
    with patch("torch.set_num_threads") as torch_threads, patch("cv2.setNumThreads") as cv2_threads:
        from rlpe.pipeline import RadiolarianPipeline
        RadiolarianPipeline(cfg)
        torch_threads.assert_called_once_with(3)
        cv2_threads.assert_not_called()


def test_runtime_memory_guard_uses_resolved_profile(tmp_path, monkeypatch):
    from unittest.mock import Mock
    from rlpe.pipeline import RadiolarianPipeline

    pdf = tmp_path / "paper.pdf"
    pdf.write_bytes(b"%PDF-1.4 stub")
    cfg = PipelineConfig(
        pdf_dir=tmp_path,
        work_dir=tmp_path / "w",
        num_workers=8,
        extra={
            "gpu_ids": [],
            "workers_per_gpu": 1,
            "batch_isolation": "subprocess",
            "batch_worker_memory_mb": 4096,
            "batch_spawn_stagger_sec": 0,
        },
    )
    pipe = RadiolarianPipeline(cfg)
    dump = Mock(return_value=tmp_path / "worker.json")
    monkeypatch.setattr(pipe, "_dump_worker_config", dump)
    monkeypatch.setattr(pipe, "_process_one_pdf_in_subprocess", lambda *args, **kwargs: [])
    capped = Mock(return_value=3)
    monkeypatch.setattr("rlpe._pipeline.runtime_streaming._compat._memory_capped_workers", capped)
    monkeypatch.setattr(
        "rlpe._pipeline.runtime_streaming._compat._total_physical_memory_mb", lambda: 251 * 1024
    )
    assert list(pipe.run_streaming()) == []
    capped.assert_called_once_with(8, 251 * 1024, 4096)
    dump.assert_called_once_with(effective_workers=3)


def test_runtime_warns_when_cv2_import_fails(tmp_path):
    import sys
    from unittest.mock import patch
    from rlpe.pipeline import RadiolarianPipeline

    cfg = PipelineConfig(
        pdf_dir=tmp_path,
        work_dir=tmp_path / "w",
        extra={"cv2_threads": 2, "clamp_torch_threads": False},
    )
    with (
        patch.dict(sys.modules, {"cv2": None}),
        patch("rlpe._pipeline.runtime_init._compat.logger.warning") as warning,
    ):
        RadiolarianPipeline(cfg)
    assert any("OpenCV thread limit not applied" in str(call) for call in warning.call_args_list)
```

- [ ] **Step 2: Run tests and verify failure**

Run: `D:/Program Files/ananconda3/envs/rlpe/python.exe -m pytest tests/test_hardware_runtime.py -q`
Expected: FAIL because current runtime only reads `clamp_torch_threads`.

- [ ] **Step 3: Apply thread settings before model initialization**

In `runtime_init.py`, replace the `clamp_torch_threads` block with:

```python
torch_threads = self.config.extra.get("torch_threads")
cv2_threads = self.config.extra.get("cv2_threads")
if torch_threads is None:
    clamp = self.config.extra.get("clamp_torch_threads", True)
    torch_threads = 1 if clamp is True else int(clamp or 0)
if torch_threads is not None and int(torch_threads) > 0:
    try:
        import torch
        torch.set_num_threads(int(torch_threads))
    except Exception:
        pass
if cv2_threads is not None and int(cv2_threads) > 0:
    try:
        import cv2
    except Exception as exc:
        _compat.logger.warning("OpenCV thread limit not applied: %s", exc)
    else:
        try:
            cv2.setNumThreads(int(cv2_threads))
        except Exception as exc:
            _compat.logger.warning("OpenCV thread limit not applied: %s", exc)
```

Keep `clamp_torch_threads` as a backward-compatible fallback when `torch_threads` is absent. When `cv2_threads` is absent (including `hardware_profile="off"`), leave OpenCV's existing thread setting unchanged rather than forcing one thread.

In `hardware.py`, the `mode == "off"` branch must preserve explicit/environment thread overrides while clearing stale resolved metadata when no override exists. Validate overrides with the same 1..64 bounds as other modes, store them in both `RuntimeProfile` and `config.extra`, and use `None` in the profile when the legacy runtime behavior should remain in effect:

```python
_validate_override("torch_threads", torch_threads, 1, 64)
_validate_override("cv2_threads", cv2_threads, 1, 64)
profile = RuntimeProfile(
    "cpu", int(workers), 1, torch_threads, cv2_threads,
    int(config.image_decode_cache_mb), 4096, 32, (),
)
if torch_threads is None:
    config.extra.pop("torch_threads", None)
else:
    config.extra["torch_threads"] = torch_threads
if cv2_threads is None:
    config.extra.pop("cv2_threads", None)
else:
    config.extra["cv2_threads"] = cv2_threads
```

Update `test_off_mode_clears_stale_gpu_metadata_but_preserves_resource_guards` to assert both thread keys are absent and both profile thread fields are `None`. Add a real CLI regression using `--hardware-profile off --torch-threads 4 --cv2-threads 2 --dry-run` and assert the output reports `4` and `2`.

In `_cli/config.py`, render absent profile thread values as `legacy-clamp` for torch and `unchanged` for OpenCV instead of printing a false fixed value.

- [ ] **Step 4: Ensure memory guard uses resolved profile**

In `runtime_streaming.py`, when `isolation == "subprocess"`:

```python
per_worker_mb = int(self.config.extra.get("batch_worker_memory_mb", 2048))
total_mb = _compat._total_physical_memory_mb()
capped = _compat._memory_capped_workers(pool_workers, total_mb, per_worker_mb)
```

The resolved profile writes `batch_worker_memory_mb=4096`; explicit user values still win.

- [ ] **Step 5: Run runtime tests**

Run: `D:/Program Files/ananconda3/envs/rlpe/python.exe -m pytest tests/test_hardware_runtime.py tests/test_hardware_cli.py tests/test_high_parallelism_2026_09_13.py -q`
Expected: PASS.

- [ ] **Step 6: Commit**

```bash
git add src/rlpe/_pipeline/runtime_init.py src/rlpe/_pipeline/runtime_streaming.py src/rlpe/hardware.py src/rlpe/_cli/config.py tests/test_hardware_runtime.py tests/test_hardware_cli.py
git commit -m "perf: apply hardware-aware thread and memory limits"
```

---

### Task 8: Deployment Templates and Hardware Check CLI

**Files:**
- Create: `deploy/ubuntu/rlpe.service`
- Create: `deploy/ubuntu/rlpe-hardware.env.example`
- Create: `docs/guides/GPU_ACCELERATION.md`
- Modify: `src/rlpe/hardware.py`
- Modify: `bin/deploy_ubuntu.sh`
- Modify: `docs/guides/UBUNTU_DEPLOY.md`
- Test: `tests/test_hardware_check_cli.py`

**Interfaces:**
- Consumes: `detect_hardware()`, `resolve_runtime_profile()`.
- Produces:
  - `python -m rlpe.hardware --check`
  - `python -m rlpe.hardware --json`
  - systemd template and environment example.

- [ ] **Step 1: Write failing CLI tests**

```python
import pytest
from rlpe.hardware import main


def test_hardware_json_output(capsys):
    assert main(["--json"]) == 0
    output = capsys.readouterr().out
    assert '"logical_cpus"' in output
    assert '"gpus"' in output


def test_hardware_check_output(capsys):
    assert main(["--check"]) == 0
    output = capsys.readouterr().out
    assert "CPU" in output
    assert "Memory" in output


def test_hardware_check_honors_env_overrides(monkeypatch, capsys):
    from rlpe.hardware import GpuDevice, HardwareProfile

    hardware = HardwareProfile(
        96, 48, 96, 251 * 1024, None,
        (GpuDevice(0, "NVIDIA GeForce RTX 4090", 24564, "570.195.03"),),
        "12.4", "test",
    )
    monkeypatch.setattr("rlpe.hardware.detect_hardware", lambda: hardware)
    monkeypatch.setenv("RLPE_HARDWARE_PROFILE", "cpu")
    monkeypatch.setenv("RLPE_NUM_WORKERS", "7")
    monkeypatch.setenv("RLPE_TORCH_THREADS", "3")
    assert main(["--check"]) == 0
    output = capsys.readouterr().out
    assert "workers=7" in output
    assert "torch_threads=3" in output


def test_hardware_check_rejects_zero_workers_per_gpu(monkeypatch):
    monkeypatch.setenv("RLPE_WORKERS_PER_GPU", "0")
    with pytest.raises(ValueError, match="workers_per_gpu"):
        main(["--check"])
```

- [ ] **Step 2: Run tests and verify failure**

Run: `D:/Program Files/ananconda3/envs/rlpe/python.exe -m pytest tests/test_hardware_check_cli.py -q`
Expected: FAIL because `main` does not exist.

- [ ] **Step 3: Implement hardware CLI**

Add to `hardware.py`:

```python
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Inspect RLPE CPU/GPU hardware profile")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    hardware = detect_hardware()
    workers_per_gpu = _env_optional_int("RLPE_WORKERS_PER_GPU")
    profile = resolve_runtime_profile(
        hardware,
        mode=os.environ.get("RLPE_HARDWARE_PROFILE", "auto"),
        num_workers=_env_optional_int("RLPE_NUM_WORKERS"),
        gpu_workers=_env_optional_int("RLPE_GPU_WORKERS"),
        workers_per_gpu=workers_per_gpu if workers_per_gpu is not None else 1,
        torch_threads=_env_optional_int("RLPE_TORCH_THREADS"),
        cv2_threads=_env_optional_int("RLPE_CV2_THREADS"),
        decode_cache_mb=_env_optional_int("RLPE_DECODE_CACHE_MB"),
    )
    if args.json:
        print(json.dumps({"hardware": asdict(hardware), "runtime": asdict(profile)},
                         ensure_ascii=False, indent=2))
        return 0
    print(f"CPU: {hardware.physical_cpus} physical / {hardware.logical_cpus} logical")
    print(f"Available CPUs: {hardware.available_cpus}")
    print(f"Memory: {hardware.total_memory_mb} MiB")
    print(f"GPUs: {len(hardware.gpus)}")
    for gpu in hardware.gpus:
        print(f"  GPU {gpu.index}: {gpu.name}, {gpu.memory_total_mb} MiB")
    print(f"CUDA Toolkit: {hardware.cuda_toolkit_version or 'not detected'}")
    print(f"Recommended mode: {profile.mode}, workers={profile.num_workers}, "
          f"torch_threads={profile.torch_threads}, decode_cache_mb={profile.decode_cache_mb}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
```

- [ ] **Step 4: Add systemd template**

`deploy/ubuntu/rlpe.service`:

```ini
[Unit]
Description=RLPE GPU-aware Backend
After=network.target docker.service
Wants=docker.service

[Service]
Type=simple
User=root
Group=root
WorkingDirectory=/opt/rlpe
EnvironmentFile=-/etc/rlpe-hardware.env
Environment="RLPE_HARDWARE_PROFILE=auto"
Environment="RLPE_NUM_WORKERS=4"
Environment="RLPE_WORKERS_PER_GPU=1"
Environment="RLPE_TORCH_THREADS=4"
Environment="RLPE_CV2_THREADS=2"
Environment="RLPE_DECODE_CACHE_MB=1024"
Environment="RLPE_BATCH_WORKER_MEMORY_MB=4096"
Environment="RLPE_LLM_GLOBAL_MAX_CONCURRENT=32"
ExecStart=/root/miniconda3/envs/rlpe/bin/python -m uvicorn rlpe.api.app:app --host 0.0.0.0 --port 8000 --workers 1
Restart=always
RestartSec=10

[Install]
WantedBy=multi-user.target
```

Use one uvicorn worker because GPU scheduling and in-process job state are owned by the RLPE process. Horizontal API scaling is out of scope.

- [ ] **Step 5: Add environment example and guide**

`deploy/ubuntu/rlpe-hardware.env.example`:

```ini
RLPE_HARDWARE_PROFILE=auto
RLPE_GPU_IDS=0,1,2,3
RLPE_NUM_WORKERS=4
RLPE_WORKERS_PER_GPU=1
RLPE_TORCH_THREADS=4
RLPE_CV2_THREADS=2
RLPE_DECODE_CACHE_MB=1024
RLPE_BATCH_WORKER_MEMORY_MB=4096
RLPE_LLM_GLOBAL_MAX_CONCURRENT=32
RLPE_BATCH_SPAWN_STAGGER_SEC=2
```

`docs/guides/GPU_ACCELERATION.md` must include:

- Target hardware profile and expected auto-detected values.
- CUDA driver vs Toolkit vs PyTorch wheel explanation.
- CPU-only fallback command.
- `python -m rlpe.hardware --check` and `--json`.
- `nvidia-smi` validation commands.
- Benchmark procedure for CPU vs GPU profile.
- Troubleshooting for OOM, missing nvidia-smi, wrong PyTorch CUDA build, and same-GPU contention.

- [ ] **Step 6: Update deploy script and Ubuntu guide**

In `bin/deploy_ubuntu.sh`, after the existing systemd prompt, add an optional prompt to install `deploy/ubuntu/rlpe.service` and `rlpe-hardware.env.example`. Default to the existing two-worker API template only when the user declines GPU-aware deployment.

In `docs/guides/UBUNTU_DEPLOY.md`, replace the two-worker API recommendation with a link to the GPU guide and explain that the GPU-aware template uses one API process plus four internal PDF workers.

- [ ] **Step 7: Run CLI tests**

Run: `D:/Program Files/ananconda3/envs/rlpe/python.exe -m pytest tests/test_hardware_check_cli.py -q`
Expected: PASS.

- [ ] **Step 8: Commit**

```bash
git add src/rlpe/hardware.py deploy/ubuntu/rlpe.service deploy/ubuntu/rlpe-hardware.env.example docs/guides/GPU_ACCELERATION.md bin/deploy_ubuntu.sh docs/guides/UBUNTU_DEPLOY.md tests/test_hardware_check_cli.py
git commit -m "docs: add Ubuntu GPU-aware deployment templates"
```

---

### Task 9: Full Regression, Coverage, and Server Acceptance Package

**Files:**
- Modify: any test or source file only if a regression is found.
- Create: `docs/guides/GPU_ACCELERATION.md` benchmark section if missing.

**Interfaces:**
- Consumes: all previous tasks.
- Produces: verified implementation and server acceptance commands.

- [ ] **Step 1: Run focused hardware tests**

```bash
D:/Program Files/ananconda3/envs/rlpe/python.exe -m pytest \
  tests/test_hardware_detection.py \
  tests/test_hardware_profile.py \
  tests/test_hardware_cli.py \
  tests/test_hardware_api_gui.py \
  tests/test_gpu_scheduler.py \
  tests/test_sam2_device.py \
  tests/test_hardware_runtime.py \
  tests/test_hardware_check_cli.py -q
```

Expected: all PASS.

- [ ] **Step 2: Run existing concurrency and worker regressions**

```bash
D:/Program Files/ananconda3/envs/rlpe/python.exe -m pytest \
  tests/test_high_parallelism_2026_09_13.py \
  tests/test_phase59_cancel_fast.py \
  tests/test_phase69_sam2_unload.py \
  tests/test_stage4_5_m3_per_panel.py \
  tests/test_audit_2026_12_19_stream_rows.py -q
```

Expected: all PASS.

- [ ] **Step 3: Run ruff and format checks**

```bash
D:/Program Files/ananconda3/envs/rlpe/Scripts/ruff.exe check src tests scripts production
D:/Program Files/ananconda3/envs/rlpe/Scripts/ruff.exe format --check src tests scripts
```

Expected: all checks pass.

- [ ] **Step 4: Run mypy**

```bash
D:/Program Files/ananconda3/envs/rlpe/python.exe -m mypy src/rlpe/ --ignore-missing-imports --no-strict-optional --platform linux
```

Expected: `Success: no issues found`.

- [ ] **Step 5: Run full coverage in a clean worktree**

Use the existing clean-worktree coverage procedure. Do not use the main working directory because the annotation session has parallel changes. Before validation, align the local `rlpe` environment with the CI pins `fastapi==0.136.3` and `starlette==1.0.0`; otherwise route/OpenAPI snapshot failures are environment drift rather than branch regressions.

Expected: line coverage >= 70%, branch coverage >= 60%; all four shards pass.

- [ ] **Step 6: Add server acceptance commands to the guide**

```bash
RLPE_HARDWARE_PROFILE=cpu python -m rlpe.hardware --check
RLPE_HARDWARE_PROFILE=cpu python -m rlpe.hardware --json
RLPE_HARDWARE_PROFILE=gpu python -m rlpe.hardware --check
RLPE_HARDWARE_PROFILE=gpu python -m rlpe.hardware --json

nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv

python - <<'PY'
import torch
print("torch", torch.__version__)
print("cuda", torch.version.cuda)
print("available", torch.cuda.is_available())
print("devices", torch.cuda.device_count())
PY

# CPU baseline
python -m rlpe --pdf-dir /data/pdfs --work-dir /data/rlpe-cpu --hardware-profile cpu

# GPU profile
python -m rlpe --pdf-dir /data/pdfs --work-dir /data/rlpe-gpu --hardware-profile gpu --gpu-workers 4 --workers-per-gpu 1 --torch-threads 4 --cv2-threads 2

# Before starting the GPU benchmark, open another terminal and run:
# watch -n 1 nvidia-smi
# Keep it running while the four PDF workers are in flight.
```

- [ ] **Step 7: Verify acceptance criteria**

- Hardware check reports 48 physical / 96 logical CPUs, 251 GiB RAM, four GPUs.
- GPU profile resolves to 4 workers, 4 torch threads, 1024 MiB cache.
- Worker logs show `CUDA_VISIBLE_DEVICES=0,1,2,3` across four concurrent PDFs.
- No two PDF workers occupy the same GPU when `workers_per_gpu=1`.
- CPU profile resolves to 24 workers and 2 torch threads.
- Cancellation and worker crash release GPU slots.
- Existing coverage/static gates pass.

- [ ] **Step 8: Commit final fixes**

```bash
git status --short
git diff --name-only
# Stage only this implementation's files; never use git add . or git add -A.
git add -- \
  src/rlpe/hardware.py src/rlpe/config.py src/rlpe/config_io.py \
  src/rlpe/_cli/_parser_build.py src/rlpe/_cli/config.py src/rlpe/_cli/runtime.py \
  src/rlpe/api/schemas.py src/rlpe/api/job_execution.py \
  src/rlpe/gui/constants.py src/rlpe/gui/pipeline_worker.py \
  src/rlpe/_pipeline/gpu_scheduler.py src/rlpe/_pipeline/runtime_streaming.py \
  src/rlpe/_pipeline/batch.py src/rlpe/worker.py src/rlpe/_pipeline/runtime_init.py \
  src/rlpe/_segmentation/config.py src/rlpe/_segmentation/segmenter.py \
  deploy/ubuntu/rlpe.service deploy/ubuntu/rlpe-hardware.env.example \
  docs/guides/GPU_ACCELERATION.md bin/deploy_ubuntu.sh docs/guides/UBUNTU_DEPLOY.md \
  tests/test_hardware_detection.py tests/test_hardware_profile.py \
  tests/test_hardware_cli.py tests/test_hardware_api_gui.py tests/test_gpu_scheduler.py \
  tests/test_sam2_device.py tests/test_hardware_runtime.py tests/test_hardware_check_cli.py
git commit -m "test: complete GPU-aware worker pool validation"
```

If a regression fix touches another file, review `git diff -- <path>` and append that exact path to the `git add --` command.

---

## Self-Review Checklist

- Spec sections 1-3 are covered by Tasks 1-2.
- Spec section 4 hardware detection is covered by Task 1.
- Spec section 5 CLI/config/API is covered by Tasks 3-4.
- Spec section 6 GPU scheduling is covered by Task 5.
- Spec section 6.3 model device paths are covered by Task 6.
- Spec section 7 memory/thread strategy is covered by Task 7.
- Spec section 8 deployment is covered by Task 8.
- Spec sections 9-10 testing and acceptance are covered by Task 9.
- Spec section 11 implementation order matches Tasks 1-9.
- Spec section 12 risks are addressed by CPU fallback, per-GPU semaphores, explicit wheel diagnostics, and one API process.
