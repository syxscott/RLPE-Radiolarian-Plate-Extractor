"""Regression tests for the 2026-12-26 hardware-layer review fixes.

Defect A: an "auto" profile that resolves to GPUs must switch config.use_gpu
on (OCR stayed on the CPU otherwise).
Defect B: detect_hardware() must honour the CUDA_VISIBLE_DEVICES mask
(shared hosts pin their GPU subset that way).
Defect C: the detected available_cpus must drive the CPU worker count.
Defect D: the cgroup memory limit must follow the process' real cgroup path
(systemd units and nested cgroups limit the child, not the root).
"""

from __future__ import annotations

import os
from pathlib import Path

from rlpe.config import PipelineConfig
from rlpe.hardware import (
    GpuDevice,
    HardwareProfile,
    _available_cpus,
    _cgroup_memory_limit_mb,
    _parse_nvidia_smi,
    _read_cgroup_limits,
    apply_hardware_profile,
    detect_hardware,
    resolve_runtime_profile,
)


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def _gpu_csv(count: int = 4) -> str:
    return "\n".join(
        f"{index}, NVIDIA GeForce RTX 4090, 24564, 570.195.03, "
        f"GPU-{index:08d}-1111-2222-3333-444444444444"
        for index in range(count)
    )


def _fake_nvidia_smi(monkeypatch, gpu_output: str) -> list[list[str]]:
    """Patch _run_capture with a fake nvidia-smi and record the commands."""
    commands: list[list[str]] = []

    def fake_run(cmd):
        commands.append(cmd)
        if cmd[0] == "nvidia-smi":
            return gpu_output
        return "Cuda compilation tools, release 12.4, V12.4.131"

    monkeypatch.setattr("rlpe.hardware._run_capture", fake_run)
    return commands


def _gpu_hardware(count: int = 4) -> HardwareProfile:
    return HardwareProfile(
        96,
        48,
        96,
        251 * 1024,
        None,
        tuple(
            GpuDevice(index, "NVIDIA GeForce RTX 4090", 24564, "570.195.03")
            for index in range(count)
        ),
        "12.4",
        "test",
    )


def _cpu_only_hardware() -> HardwareProfile:
    return HardwareProfile(96, 48, 96, 251 * 1024, None, (), "12.4", "test")


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _fake_cgroup_tree(root: Path, *, cgroup_lines: str, mount_lines: list[str]) -> None:
    _write(root / "proc" / "self" / "cgroup", cgroup_lines)
    _write(root / "proc" / "self" / "mounts", "\n".join(mount_lines) + "\n")


# --------------------------------------------------------------------------
# Defect A - auto profile with GPUs must enable config.use_gpu
# --------------------------------------------------------------------------
def test_auto_profile_with_detected_gpu_enables_use_gpu(tmp_path, monkeypatch):
    monkeypatch.setattr("rlpe.hardware.detect_hardware", _gpu_hardware)
    monkeypatch.setattr("rlpe.hardware._cuda_runtime_available", lambda: True)
    cfg = PipelineConfig(pdf_dir=tmp_path, work_dir=tmp_path / "work", use_gpu=False)
    # The CLI resolves use_gpu implicitly: it is not an explicit override.
    cfg._explicit_fields.discard("use_gpu")

    profile = apply_hardware_profile(cfg, mode="auto")

    assert profile.mode == "gpu"
    assert cfg.use_gpu is True


def test_auto_profile_without_gpu_keeps_use_gpu_false(tmp_path, monkeypatch):
    monkeypatch.setattr("rlpe.hardware.detect_hardware", _cpu_only_hardware)
    cfg = PipelineConfig(pdf_dir=tmp_path, work_dir=tmp_path / "work", use_gpu=False)
    cfg._explicit_fields.discard("use_gpu")

    profile = apply_hardware_profile(cfg, mode="auto")

    assert profile.mode == "cpu"
    assert cfg.use_gpu is False
    assert cfg.yolo_device == "cpu"
    assert cfg.sam2_device == "cpu"


def test_auto_profile_routes_ocr_to_gpu(tmp_path, monkeypatch):
    from unittest.mock import patch

    from rlpe.pipeline import RadiolarianPipeline

    monkeypatch.setattr("rlpe.hardware.detect_hardware", _gpu_hardware)
    monkeypatch.setattr("rlpe.hardware._cuda_runtime_available", lambda: True)
    cfg = PipelineConfig(
        pdf_dir=tmp_path,
        work_dir=tmp_path / "work",
        use_gpu=False,
        yolo_device="auto",
        sam2_device="auto",
        extra={"clamp_torch_threads": False},
    )
    cfg._explicit_fields.discard("use_gpu")
    apply_hardware_profile(cfg, mode="auto")

    with (
        patch("rlpe.pipeline.GrobidClient"),
        patch("rlpe.pipeline.OCRBackend") as ocr_cls,
        patch("rlpe.pipeline.TaxonRecognizer"),
        patch("rlpe.pipeline.PanelSegmenter"),
        patch.object(RadiolarianPipeline, "_try_init_gemma"),
    ):
        RadiolarianPipeline(cfg)

    assert ocr_cls.call_args.kwargs["use_gpu"] is True


def test_off_profile_keeps_legacy_device_selection(tmp_path):
    cfg = PipelineConfig(
        pdf_dir=tmp_path,
        work_dir=tmp_path / "work",
        use_gpu=True,
        yolo_device="auto",
        sam2_device="auto",
    )

    apply_hardware_profile(cfg, mode="off")

    assert cfg.use_gpu is True
    assert cfg.yolo_device == "auto"
    assert cfg.sam2_device == "auto"


def test_cli_auto_profile_reports_use_gpu_true(tmp_path, monkeypatch, capsys):
    from rlpe._cli.config import _prepare_run
    from rlpe._cli.parser import build_parser

    pdf_dir = tmp_path / "pdfs"
    pdf_dir.mkdir()
    (pdf_dir / "stub.pdf").write_bytes(b"%PDF-1.4 stub")
    monkeypatch.setattr("rlpe.hardware.detect_hardware", _gpu_hardware)
    monkeypatch.setattr("rlpe.hardware._cuda_runtime_available", lambda: True)
    monkeypatch.delenv("RLPE_HARDWARE_PROFILE", raising=False)
    args = build_parser().parse_args(
        [
            "--pdf-dir",
            str(pdf_dir),
            "--work-dir",
            str(tmp_path / "work"),
            "--config",
            str(tmp_path / "missing-config.json"),
            "--dry-run",
        ]
    )

    assert _prepare_run(args) == 0

    out = capsys.readouterr().out
    assert "--use-gpu     : True" in out
    assert "--hardware-profile : gpu" in out


# --------------------------------------------------------------------------
# Defect B - CUDA_VISIBLE_DEVICES must mask the detected GPU inventory
# --------------------------------------------------------------------------
def test_parse_nvidia_smi_reads_uuid_column():
    devices = _parse_nvidia_smi("0, NVIDIA GeForce RTX 4090, 24564, 570.195.03, GPU-aaaa-1111")

    assert devices[0].uuid == "GPU-aaaa-1111"
    assert devices[0].driver_version == "570.195.03"


def test_parse_nvidia_smi_without_uuid_column_keeps_uuid_none():
    devices = _parse_nvidia_smi("0, NVIDIA GeForce RTX 4090, 24564, 570.195.03")

    assert devices[0].uuid is None


def test_detect_hardware_masks_gpus_by_cuda_visible_devices_indexes(monkeypatch):
    _fake_nvidia_smi(monkeypatch, _gpu_csv())
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    monkeypatch.delenv("RLPE_GPU_IDS", raising=False)

    profile = detect_hardware()

    assert [gpu.index for gpu in profile.gpus] == [0, 1]


def test_detect_hardware_empty_cuda_visible_devices_disables_all_gpus(monkeypatch):
    _fake_nvidia_smi(monkeypatch, _gpu_csv())
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.delenv("RLPE_GPU_IDS", raising=False)

    profile = detect_hardware()

    assert profile.gpus == ()


def test_detect_hardware_masks_gpus_by_cuda_visible_devices_uuid(monkeypatch):
    _fake_nvidia_smi(monkeypatch, _gpu_csv())
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-00000002-1111-2222-3333-444444444444")
    monkeypatch.delenv("RLPE_GPU_IDS", raising=False)

    profile = detect_hardware()

    assert [gpu.index for gpu in profile.gpus] == [2]


def test_detect_hardware_intersects_cuda_mask_with_rlpe_gpu_ids(monkeypatch):
    _fake_nvidia_smi(monkeypatch, _gpu_csv())
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1,2")
    monkeypatch.setenv("RLPE_GPU_IDS", "1,2,3")

    profile = detect_hardware()

    assert [gpu.index for gpu in profile.gpus] == [1, 2]


def test_detect_hardware_ignores_invalid_cuda_visible_devices_items(monkeypatch):
    _fake_nvidia_smi(monkeypatch, _gpu_csv())
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,not-a-device")
    monkeypatch.delenv("RLPE_GPU_IDS", raising=False)

    profile = detect_hardware()

    assert [gpu.index for gpu in profile.gpus] == [0]


def test_detect_hardware_without_cuda_visible_devices_keeps_all_gpus(monkeypatch):
    _fake_nvidia_smi(monkeypatch, _gpu_csv())
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.delenv("RLPE_GPU_IDS", raising=False)

    profile = detect_hardware()

    assert [gpu.index for gpu in profile.gpus] == [0, 1, 2, 3]


def test_detect_hardware_queries_gpu_uuid_from_nvidia_smi(monkeypatch):
    commands = _fake_nvidia_smi(monkeypatch, _gpu_csv())
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.delenv("RLPE_GPU_IDS", raising=False)

    detect_hardware()

    assert commands[0] == [
        "nvidia-smi",
        "--query-gpu=index,name,memory.total,driver_version,uuid",
        "--format=csv,noheader,nounits",
    ]


# --------------------------------------------------------------------------
# Defect C - available_cpus must drive the CPU worker count
# --------------------------------------------------------------------------
def test_cpu_profile_worker_count_respects_available_cpus():
    hardware = HardwareProfile(96, 48, 8, 251 * 1024, None, (), "12.4", "test")

    profile = resolve_runtime_profile(hardware, mode="cpu")

    assert profile.num_workers == 4


def test_cpu_profile_worker_count_unchanged_when_all_cpus_available():
    hardware = HardwareProfile(96, 48, 96, 251 * 1024, None, (), "12.4", "test")

    profile = resolve_runtime_profile(hardware, mode="cpu")

    assert profile.num_workers == 24


def test_available_cpus_applies_cgroup_cpu_quota(monkeypatch):
    monkeypatch.setattr("rlpe.hardware._read_cgroup_limits", lambda *a, **k: (None, 2))
    monkeypatch.setattr(os, "sched_getaffinity", lambda _pid: set(range(96)), raising=False)

    assert _available_cpus() == 2


def test_available_cpus_keeps_affinity_when_quota_is_larger(monkeypatch):
    monkeypatch.setattr("rlpe.hardware._read_cgroup_limits", lambda *a, **k: (None, 256))
    monkeypatch.setattr(os, "sched_getaffinity", lambda _pid: set(range(8)), raising=False)

    assert _available_cpus() == 8


def test_read_cgroup_limits_parses_v2_cpu_max(tmp_path):
    mount = tmp_path / "sys" / "fs" / "cgroup"
    _fake_cgroup_tree(
        tmp_path,
        cgroup_lines="0::/system.slice/rlpe.service\n",
        mount_lines=[f"cgroup2 {mount.as_posix()} cgroup2 rw,relatime - cgroup2"],
    )
    _write(mount / "system.slice" / "rlpe.service" / "cpu.max", "200000 100000")

    _memory_bytes, cpu_cores = _read_cgroup_limits(tmp_path)

    assert cpu_cores == 2


# --------------------------------------------------------------------------
# Defect D - cgroup memory limit must follow the process cgroup path
# --------------------------------------------------------------------------
def test_read_cgroup_limits_follows_process_cgroup_path(tmp_path):
    mount = tmp_path / "sys" / "fs" / "cgroup"
    _fake_cgroup_tree(
        tmp_path,
        cgroup_lines="0::/system.slice/rlpe.service\n",
        mount_lines=[f"cgroup2 {mount.as_posix()} cgroup2 rw,relatime - cgroup2"],
    )
    _write(
        mount / "system.slice" / "rlpe.service" / "memory.max",
        str(32 * 1024**3),
    )

    memory_bytes, cpu_cores = _read_cgroup_limits(tmp_path)

    assert memory_bytes == 32 * 1024**3
    assert cpu_cores is None


def test_read_cgroup_limits_follows_v1_memory_controller(tmp_path):
    root = tmp_path / "sys" / "fs" / "cgroup"
    memory_mount = root / "memory"
    cpu_mount = root / "cpu"
    _fake_cgroup_tree(
        tmp_path,
        cgroup_lines="5:memory:/docker/abc\n2:cpu,cpuacct:/docker/abc\n",
        mount_lines=[
            f"cgroup {memory_mount.as_posix()} cgroup rw,memory - cgroup memory",
            f"cgroup {cpu_mount.as_posix()} cgroup rw,cpu,cpuacct - cgroup cpu,cpuacct",
        ],
    )
    _write(memory_mount / "docker" / "abc" / "memory.limit_in_bytes", str(8 * 1024**3))
    _write(cpu_mount / "docker" / "abc" / "cpu.cfs_quota_us", "200000")
    _write(cpu_mount / "docker" / "abc" / "cpu.cfs_period_us", "100000")

    memory_bytes, cpu_cores = _read_cgroup_limits(tmp_path)

    assert memory_bytes == 8 * 1024**3
    assert cpu_cores == 2


def test_read_cgroup_limits_treats_v2_max_as_unlimited(tmp_path):
    mount = tmp_path / "sys" / "fs" / "cgroup"
    _fake_cgroup_tree(
        tmp_path,
        cgroup_lines="0::/system.slice/rlpe.service\n",
        mount_lines=[f"cgroup2 {mount.as_posix()} cgroup2 rw,relatime - cgroup2"],
    )
    _write(mount / "system.slice" / "rlpe.service" / "memory.max", "max")

    memory_bytes, _cpu_cores = _read_cgroup_limits(tmp_path)

    assert memory_bytes is None


def test_read_cgroup_limits_without_procfs_returns_none(tmp_path):
    assert _read_cgroup_limits(tmp_path) == (None, None)


def test_cgroup_memory_limit_mb_uses_process_cgroup_path(monkeypatch):
    monkeypatch.setattr("rlpe.hardware._read_cgroup_limits", lambda *a, **k: (32 * 1024**3, None))

    assert _cgroup_memory_limit_mb() == 32 * 1024


# --------------------------------------------------------------------------
# CLI diagnostics must not raise a traceback
# --------------------------------------------------------------------------
def test_hardware_cli_reports_invalid_profile_without_traceback(monkeypatch, capsys):
    from rlpe.hardware import main

    monkeypatch.setenv("RLPE_HARDWARE_PROFILE", "turbo")

    assert main([]) == 2

    captured = capsys.readouterr()
    assert "hardware_profile must be auto, gpu, cpu, or off" in captured.err
    assert "Traceback" not in captured.err


def test_hardware_cli_reports_missing_gpu_without_traceback(monkeypatch, capsys):
    from rlpe.hardware import main

    monkeypatch.setenv("RLPE_HARDWARE_PROFILE", "gpu")
    monkeypatch.setattr("rlpe.hardware.detect_hardware", _cpu_only_hardware)

    assert main(["--json"]) == 2

    captured = capsys.readouterr()
    assert "no NVIDIA GPU was detected" in captured.err
    assert "Traceback" not in captured.err
