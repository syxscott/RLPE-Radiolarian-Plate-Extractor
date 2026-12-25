import json
from pathlib import Path

import pytest

from rlpe._cli.parser import build_parser
from rlpe.config import PipelineConfig
from rlpe.config_io import dump_worker_config, load_config, load_worker_config, save_config
from rlpe.hardware import GpuDevice, HardwareProfile, apply_hardware_profile


@pytest.fixture(autouse=True)
def _cuda_runtime_available(monkeypatch):
    monkeypatch.setattr("rlpe.hardware._cuda_runtime_available", lambda: True)


def _cfg(tmp_path: Path, **kwargs):
    return PipelineConfig(pdf_dir=tmp_path, work_dir=tmp_path / "work", **kwargs)


def _gpu_hardware():
    gpus = tuple(GpuDevice(i, "NVIDIA GeForce RTX 4090", 24564, "570.195.03") for i in range(4))
    return HardwareProfile(96, 48, 96, 251 * 1024, None, gpus, "12.4", "test")


def test_config_round_trip_hardware_fields(tmp_path):
    cfg = _cfg(tmp_path, hardware_profile="off")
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
    assert loaded.workers_per_gpu == 1
    assert loaded.torch_threads == 4
    assert loaded.cv2_threads == 2
    assert loaded.sam2_device == "cuda"


def test_apply_hardware_profile_off_preserves_workers(tmp_path):
    cfg = _cfg(tmp_path, hardware_profile="off")
    cfg.num_workers = 3
    profile = apply_hardware_profile(cfg, explicit_num_workers=3)
    assert profile.mode == "cpu"
    assert cfg.num_workers == 3


def test_cli_parser_exposes_hardware_flags():
    args = build_parser().parse_args(
        [
            "--pdf-dir",
            ".",
            "--work-dir",
            "wk",
            "--hardware-profile",
            "gpu",
            "--gpu-workers",
            "4",
            "--workers-per-gpu",
            "1",
            "--torch-threads",
            "4",
            "--cv2-threads",
            "2",
            "--sam2-device",
            "cuda",
        ]
    )
    assert args.hardware_profile == "gpu"
    assert args.gpu_workers == 4
    assert args.workers_per_gpu == 1
    assert args.torch_threads == 4
    assert args.cv2_threads == 2
    assert args.sam2_device == "cuda"


def test_cli_hardware_flags_default_to_none():
    args = build_parser().parse_args(["--pdf-dir", ".", "--work-dir", "wk"])
    assert args.num_workers is None
    assert args.hardware_profile is None
    assert args.gpu_workers is None
    assert args.workers_per_gpu is None
    assert args.torch_threads is None
    assert args.cv2_threads is None
    assert args.sam2_device is None


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"hardware_profile": "invalid"}, "hardware_profile must be auto, gpu, cpu, or off"),
        ({"gpu_workers": 0}, "gpu_workers must be >= 1"),
        ({"workers_per_gpu": 0}, "workers_per_gpu must be >= 1"),
        ({"torch_threads": 0}, "torch_threads must be >= 1"),
        ({"cv2_threads": 0}, "cv2_threads must be >= 1"),
        ({"sam2_device": "invalid"}, "sam2_device must be auto, cpu, or cuda"),
    ],
)
def test_pipeline_config_validates_hardware_fields(tmp_path, kwargs, message):
    with pytest.raises(ValueError, match=message):
        _cfg(tmp_path, **kwargs)


def test_apply_hardware_profile_env_fallback_and_zero_cache(tmp_path, monkeypatch):
    monkeypatch.setattr("rlpe.hardware.detect_hardware", _gpu_hardware)
    monkeypatch.setenv("RLPE_HARDWARE_PROFILE", "gpu")
    monkeypatch.setenv("RLPE_NUM_WORKERS", "6")
    monkeypatch.setenv("RLPE_GPU_WORKERS", "2")
    monkeypatch.setenv("RLPE_WORKERS_PER_GPU", "2")
    monkeypatch.setenv("RLPE_TORCH_THREADS", "4")
    monkeypatch.setenv("RLPE_CV2_THREADS", "3")
    monkeypatch.setenv("RLPE_DECODE_CACHE_MB", "0")
    monkeypatch.setenv("RLPE_BATCH_WORKER_MEMORY_MB", "3072")
    monkeypatch.setenv("RLPE_LLM_GLOBAL_MAX_CONCURRENT", "12")
    monkeypatch.setenv("RLPE_BATCH_SPAWN_STAGGER_SEC", "1.5")
    cfg = _cfg(tmp_path)

    profile = apply_hardware_profile(cfg)

    assert profile.mode == "gpu"
    assert profile.num_workers == 6
    assert profile.workers_per_gpu == 2
    assert profile.torch_threads == 4
    assert profile.cv2_threads == 3
    assert profile.decode_cache_mb == 0
    assert profile.gpu_ids == (0, 1)
    assert cfg.num_workers == 6
    assert cfg.image_decode_cache_mb == 0
    assert cfg.extra["hardware_profile"] == "gpu"
    assert cfg.extra["gpu_ids"] == [0, 1]
    assert cfg.extra["workers_per_gpu"] == 2
    assert cfg.extra["torch_threads"] == 4
    assert cfg.extra["cv2_threads"] == 3
    assert cfg.extra["batch_worker_memory_mb"] == 3072
    assert cfg.extra["llm_global_max_concurrent"] == 12
    assert cfg.extra["batch_spawn_stagger_sec"] == 1.5
    assert cfg.extra["batch_isolation"] == "subprocess"


def test_apply_hardware_profile_explicit_values_win_over_env(tmp_path, monkeypatch):
    monkeypatch.setattr("rlpe.hardware.detect_hardware", _gpu_hardware)
    monkeypatch.setenv("RLPE_HARDWARE_PROFILE", "gpu")
    monkeypatch.setenv("RLPE_NUM_WORKERS", "8")
    monkeypatch.setenv("RLPE_GPU_WORKERS", "4")
    monkeypatch.setenv("RLPE_WORKERS_PER_GPU", "4")
    monkeypatch.setenv("RLPE_TORCH_THREADS", "8")
    monkeypatch.setenv("RLPE_CV2_THREADS", "8")
    monkeypatch.setenv("RLPE_DECODE_CACHE_MB", "512")
    cfg = _cfg(tmp_path)

    profile = apply_hardware_profile(
        cfg,
        mode="gpu",
        explicit_num_workers=3,
        gpu_workers=2,
        workers_per_gpu=1,
        torch_threads=2,
        cv2_threads=1,
        decode_cache_mb=0,
    )

    assert profile.num_workers == 3
    assert profile.workers_per_gpu == 1
    assert profile.torch_threads == 2
    assert profile.cv2_threads == 1
    assert profile.decode_cache_mb == 0
    assert profile.gpu_ids == (0, 1)


def test_apply_hardware_profile_preserves_explicit_inprocess(tmp_path, monkeypatch):
    monkeypatch.setattr("rlpe.hardware.detect_hardware", _gpu_hardware)
    cfg = _cfg(tmp_path, extra={"batch_isolation": "inprocess"})

    profile = apply_hardware_profile(cfg, mode="gpu")

    assert profile.mode == "gpu"
    assert cfg.extra["batch_isolation"] == "inprocess"


def test_apply_hardware_profile_rejects_invalid_env_int(tmp_path, monkeypatch):
    monkeypatch.setenv("RLPE_NUM_WORKERS", "not-an-int")
    cfg = _cfg(tmp_path)
    with pytest.raises(ValueError, match="RLPE_NUM_WORKERS must be an integer"):
        apply_hardware_profile(cfg, mode="cpu")


def test_dry_run_shows_resolved_hardware_profile(tmp_path, monkeypatch, capsys):
    from rlpe._cli.config import _prepare_run

    pdf_dir = tmp_path / "pdfs"
    pdf_dir.mkdir()
    (pdf_dir / "stub.pdf").write_bytes(b"%PDF-1.4 stub")
    monkeypatch.setattr("rlpe.hardware.detect_hardware", _gpu_hardware)
    monkeypatch.setenv("RLPE_BATCH_SPAWN_STAGGER_SEC", "2.5")
    args = build_parser().parse_args(
        [
            "--pdf-dir",
            str(pdf_dir),
            "--work-dir",
            str(tmp_path / "work"),
            "--config",
            str(tmp_path / "missing-config.json"),
            "--dry-run",
            "--hardware-profile",
            "gpu",
            "--gpu-workers",
            "2",
            "--workers-per-gpu",
            "2",
            "--torch-threads",
            "3",
            "--cv2-threads",
            "1",
            "--image-decode-cache-mb",
            "0",
        ]
    )

    assert _prepare_run(args) == 0

    out = capsys.readouterr().out
    assert "--hardware-profile : gpu" in out
    assert "--num-workers : 4" in out
    assert "--gpu-workers : 2" in out
    assert "--workers-per-gpu : 2" in out
    assert "--torch-threads : 3" in out
    assert "--cv2-threads : 1" in out
    assert "--image-decode-cache-mb : 0" in out
    assert "--gpu-ids : [0, 1]" in out
    assert "--batch-isolation : subprocess" in out
    assert "--batch-spawn-stagger-sec : 2.5" in out


def test_applied_hardware_extra_round_trips_in_strict_mode(tmp_path, monkeypatch):
    monkeypatch.setattr("rlpe.hardware.detect_hardware", _gpu_hardware)
    monkeypatch.setenv("RLPE_STRICT_EXTRA", "1")
    cfg = _cfg(tmp_path)
    apply_hardware_profile(cfg, mode="gpu", gpu_workers=2)
    path = tmp_path / "config.json"

    save_config(cfg, path)
    loaded = load_config(path)

    assert loaded.extra["hardware_profile"] == "gpu"
    assert loaded.extra["gpu_ids"] == [0, 1]
    assert loaded.extra["workers_per_gpu"] == 1
    assert loaded.extra["torch_threads"] == 8
    assert loaded.extra["cv2_threads"] == 2


def test_config_file_hardware_fields_reach_dry_run(tmp_path, monkeypatch, capsys):
    from rlpe._cli.config import _prepare_run

    pdf_dir = tmp_path / "pdfs"
    pdf_dir.mkdir()
    (pdf_dir / "stub.pdf").write_bytes(b"%PDF-1.4 stub")
    cfg = _cfg(
        pdf_dir,
        hardware_profile="gpu",
        num_workers=6,
        gpu_workers=2,
        workers_per_gpu=2,
        torch_threads=3,
        cv2_threads=1,
        sam2_device="cuda",
    )
    config_path = tmp_path / "config.json"
    save_config(cfg, config_path)
    monkeypatch.setattr("rlpe.hardware.detect_hardware", _gpu_hardware)
    args = build_parser().parse_args(
        [
            "--pdf-dir",
            str(pdf_dir),
            "--work-dir",
            str(tmp_path / "work"),
            "--config",
            str(config_path),
            "--dry-run",
        ]
    )

    assert _prepare_run(args) == 0

    out = capsys.readouterr().out
    assert "--hardware-profile : gpu" in out
    assert "--num-workers : 6" in out
    assert "--gpu-workers : 2" in out
    assert "--workers-per-gpu : 2" in out
    assert "--torch-threads : 3" in out
    assert "--cv2-threads : 1" in out
    assert "--sam2-device : cuda" in out


@pytest.mark.parametrize(
    ("env_mode", "expected_workers"),
    [("off", 4), ("cpu", 24)],
)
def test_cli_hardware_profile_env_fallback_without_flag(
    tmp_path, monkeypatch, capsys, env_mode, expected_workers
):
    from rlpe._cli.config import _prepare_run

    pdf_dir = tmp_path / "pdfs"
    pdf_dir.mkdir()
    (pdf_dir / "stub.pdf").write_bytes(b"%PDF-1.4 stub")
    monkeypatch.setattr("rlpe.hardware.detect_hardware", _gpu_hardware)
    monkeypatch.setenv("RLPE_HARDWARE_PROFILE", env_mode)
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
    assert "--hardware-profile : cpu" in out
    assert f"--num-workers : {expected_workers}" in out


@pytest.mark.parametrize(
    ("memory_mb", "max_concurrent"),
    [(0, 0), (3072, 12)],
)
def test_apply_hardware_profile_preserves_explicit_resource_guards(
    tmp_path, monkeypatch, memory_mb, max_concurrent
):
    monkeypatch.setattr("rlpe.hardware.detect_hardware", _gpu_hardware)
    monkeypatch.setenv("RLPE_BATCH_WORKER_MEMORY_MB", "8192")
    monkeypatch.setenv("RLPE_LLM_GLOBAL_MAX_CONCURRENT", "64")
    cfg = _cfg(
        tmp_path,
        extra={
            "batch_worker_memory_mb": memory_mb,
            "llm_global_max_concurrent": max_concurrent,
        },
    )

    apply_hardware_profile(cfg, mode="cpu")

    assert cfg.extra["batch_worker_memory_mb"] == memory_mb
    assert cfg.extra["llm_global_max_concurrent"] == max_concurrent


def test_apply_hardware_profile_preserves_zero_resource_guard_env(tmp_path, monkeypatch):
    monkeypatch.setattr("rlpe.hardware.detect_hardware", _gpu_hardware)
    monkeypatch.setenv("RLPE_BATCH_WORKER_MEMORY_MB", "0")
    monkeypatch.setenv("RLPE_LLM_GLOBAL_MAX_CONCURRENT", "0")
    cfg = _cfg(tmp_path)

    apply_hardware_profile(cfg, mode="cpu")

    assert cfg.extra["batch_worker_memory_mb"] == 0
    assert cfg.extra["llm_global_max_concurrent"] == 0


def test_cli_resource_guard_env_zero_fallback(tmp_path, monkeypatch, capsys):
    from rlpe._cli.config import _prepare_run

    pdf_dir = tmp_path / "pdfs"
    pdf_dir.mkdir()
    (pdf_dir / "stub.pdf").write_bytes(b"%PDF-1.4 stub")
    monkeypatch.setenv("RLPE_HARDWARE_PROFILE", "cpu")
    monkeypatch.setenv("RLPE_BATCH_WORKER_MEMORY_MB", "0")
    monkeypatch.setenv("RLPE_LLM_GLOBAL_MAX_CONCURRENT", "0")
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
    assert "--batch-worker-memory-mb : 0" in out
    assert "--llm-global-max-concurrent : 0" in out


def test_cli_explicit_resource_guards_win_over_zero_env(tmp_path, monkeypatch, capsys):
    from rlpe._cli.config import _prepare_run

    pdf_dir = tmp_path / "pdfs"
    pdf_dir.mkdir()
    (pdf_dir / "stub.pdf").write_bytes(b"%PDF-1.4 stub")
    monkeypatch.setenv("RLPE_HARDWARE_PROFILE", "cpu")
    monkeypatch.setenv("RLPE_BATCH_WORKER_MEMORY_MB", "0")
    monkeypatch.setenv("RLPE_LLM_GLOBAL_MAX_CONCURRENT", "0")
    args = build_parser().parse_args(
        [
            "--pdf-dir",
            str(pdf_dir),
            "--work-dir",
            str(tmp_path / "work"),
            "--config",
            str(tmp_path / "missing-config.json"),
            "--dry-run",
            "--batch-worker-memory-mb",
            "3072",
            "--llm-global-max-concurrent",
            "12",
        ]
    )

    assert _prepare_run(args) == 0

    out = capsys.readouterr().out
    assert "--batch-worker-memory-mb : 3072" in out
    assert "--llm-global-max-concurrent : 12" in out


def test_config_file_zero_resource_guards_win_over_env(tmp_path, monkeypatch, capsys):
    from rlpe._cli.config import _prepare_run

    pdf_dir = tmp_path / "pdfs"
    pdf_dir.mkdir()
    (pdf_dir / "stub.pdf").write_bytes(b"%PDF-1.4 stub")
    cfg = _cfg(
        pdf_dir,
        hardware_profile="cpu",
        extra={"batch_worker_memory_mb": 0, "llm_global_max_concurrent": 0},
    )
    config_path = tmp_path / "config.json"
    save_config(cfg, config_path)
    monkeypatch.setenv("RLPE_BATCH_WORKER_MEMORY_MB", "8192")
    monkeypatch.setenv("RLPE_LLM_GLOBAL_MAX_CONCURRENT", "64")
    args = build_parser().parse_args(
        [
            "--pdf-dir",
            str(pdf_dir),
            "--work-dir",
            str(tmp_path / "work"),
            "--config",
            str(config_path),
            "--dry-run",
        ]
    )

    assert _prepare_run(args) == 0

    out = capsys.readouterr().out
    assert "--batch-worker-memory-mb : 0" in out
    assert "--llm-global-max-concurrent : 0" in out


def test_config_file_without_hardware_profile_uses_env(tmp_path, monkeypatch, capsys):
    from rlpe._cli.config import _prepare_run

    pdf_dir = tmp_path / "pdfs"
    pdf_dir.mkdir()
    (pdf_dir / "stub.pdf").write_bytes(b"%PDF-1.4 stub")
    config_path = tmp_path / "config.json"
    config_path.write_text(
        json.dumps({"pdf_dir": str(pdf_dir), "work_dir": str(tmp_path / "work")}),
        encoding="utf-8",
    )
    monkeypatch.setattr("rlpe.hardware.detect_hardware", _gpu_hardware)
    monkeypatch.setenv("RLPE_HARDWARE_PROFILE", "cpu")
    args = build_parser().parse_args(
        [
            "--pdf-dir",
            str(pdf_dir),
            "--work-dir",
            str(tmp_path / "work"),
            "--config",
            str(config_path),
            "--dry-run",
        ]
    )

    assert _prepare_run(args) == 0

    out = capsys.readouterr().out
    assert "--hardware-profile : cpu" in out
    assert "--num-workers : 24" in out


def test_generated_default_config_allows_hardware_env(tmp_path, monkeypatch, capsys):
    from rlpe._cli.config import _prepare_run, ensure_default_config

    pdf_dir = tmp_path / "pdfs"
    pdf_dir.mkdir()
    (pdf_dir / "stub.pdf").write_bytes(b"%PDF-1.4 stub")
    config_path = tmp_path / "config.json"
    ensure_default_config(config_path)
    payload = json.loads(config_path.read_text(encoding="utf-8"))
    payload["pdf_dir"] = str(pdf_dir)
    payload["work_dir"] = str(tmp_path / "work")
    config_path.write_text(json.dumps(payload), encoding="utf-8")
    monkeypatch.setattr("rlpe.hardware.detect_hardware", _gpu_hardware)
    monkeypatch.setenv("RLPE_HARDWARE_PROFILE", "off")
    monkeypatch.setenv("RLPE_NUM_WORKERS", "2")
    args = build_parser().parse_args(["--config", str(config_path), "--dry-run"])

    assert _prepare_run(args) == 0

    out = capsys.readouterr().out
    assert "--hardware-profile : cpu" in out
    assert "--num-workers : 2" in out


def test_explicit_config_hardware_fields_override_env(tmp_path, monkeypatch, capsys):
    from rlpe._cli.config import _prepare_run

    pdf_dir = tmp_path / "pdfs"
    pdf_dir.mkdir()
    (pdf_dir / "stub.pdf").write_bytes(b"%PDF-1.4 stub")
    cfg = _cfg(pdf_dir, hardware_profile="gpu", num_workers=6, gpu_workers=2)
    config_path = tmp_path / "config.json"
    save_config(cfg, config_path)
    monkeypatch.setattr("rlpe.hardware.detect_hardware", _gpu_hardware)
    monkeypatch.setenv("RLPE_HARDWARE_PROFILE", "off")
    monkeypatch.setenv("RLPE_NUM_WORKERS", "2")
    args = build_parser().parse_args(["--config", str(config_path), "--dry-run"])

    assert _prepare_run(args) == 0

    assert "hardware_profile" in args._config_explicit_fields
    assert "num_workers" in args._config_explicit_fields
    out = capsys.readouterr().out
    assert "--hardware-profile : gpu" in out
    assert "--num-workers : 6" in out


def test_off_mode_clears_stale_gpu_metadata_but_preserves_resource_guards(tmp_path):
    cfg = _cfg(
        tmp_path,
        extra={
            "hardware_profile": "gpu",
            "gpu_ids": [0, 1, 2, 3],
            "workers_per_gpu": 2,
            "torch_threads": 8,
            "cv2_threads": 4,
            "batch_worker_memory_mb": 0,
            "llm_global_max_concurrent": 0,
        },
    )

    profile = apply_hardware_profile(cfg, mode="off")

    assert profile.mode == "cpu"
    assert profile.gpu_ids == ()
    assert profile.torch_threads is None
    assert profile.cv2_threads is None
    assert cfg.extra["hardware_profile"] == "off"
    assert cfg.extra["gpu_ids"] == []
    assert cfg.extra["workers_per_gpu"] == 1
    assert "torch_threads" not in cfg.extra
    assert "cv2_threads" not in cfg.extra
    assert cfg.extra["batch_worker_memory_mb"] == 0
    assert cfg.extra["llm_global_max_concurrent"] == 0


def test_off_mode_preserves_explicit_thread_overrides(tmp_path, monkeypatch):
    monkeypatch.setenv("RLPE_TORCH_THREADS", "8")
    monkeypatch.setenv("RLPE_CV2_THREADS", "4")
    cfg = _cfg(tmp_path, extra={"torch_threads": 8, "cv2_threads": 4})

    profile = apply_hardware_profile(cfg, mode="off", torch_threads=4, cv2_threads=2)

    assert profile.torch_threads == 4
    assert profile.cv2_threads == 2
    assert cfg.extra["torch_threads"] == 4
    assert cfg.extra["cv2_threads"] == 2


def test_off_mode_preserves_thread_overrides_from_env(tmp_path, monkeypatch):
    monkeypatch.setenv("RLPE_TORCH_THREADS", "4")
    monkeypatch.setenv("RLPE_CV2_THREADS", "2")
    cfg = _cfg(tmp_path, extra={"torch_threads": 8, "cv2_threads": 4})

    profile = apply_hardware_profile(cfg, mode="off")

    assert profile.torch_threads == 4
    assert profile.cv2_threads == 2
    assert cfg.extra["torch_threads"] == 4
    assert cfg.extra["cv2_threads"] == 2


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"torch_threads": 0}, "torch_threads must be >= 1"),
        ({"torch_threads": 65}, "torch_threads must be <= 64"),
        ({"cv2_threads": 0}, "cv2_threads must be >= 1"),
        ({"cv2_threads": 65}, "cv2_threads must be <= 64"),
    ],
)
def test_off_mode_validates_thread_overrides(tmp_path, kwargs, message):
    cfg = _cfg(tmp_path)
    with pytest.raises(ValueError, match=message):
        apply_hardware_profile(cfg, mode="off", **kwargs)


def test_off_mode_cli_preserves_explicit_thread_overrides_in_dry_run(tmp_path, monkeypatch, capsys):
    from rlpe._cli.config import _prepare_run

    pdf_dir = tmp_path / "pdfs"
    pdf_dir.mkdir()
    (pdf_dir / "stub.pdf").write_bytes(b"%PDF-1.4 stub")
    monkeypatch.setenv("RLPE_TORCH_THREADS", "8")
    monkeypatch.setenv("RLPE_CV2_THREADS", "4")
    args = build_parser().parse_args(
        [
            "--pdf-dir",
            str(pdf_dir),
            "--work-dir",
            str(tmp_path / "work"),
            "--config",
            str(tmp_path / "missing-config.json"),
            "--dry-run",
            "--hardware-profile",
            "off",
            "--torch-threads",
            "4",
            "--cv2-threads",
            "2",
        ]
    )

    assert _prepare_run(args) == 0

    out = capsys.readouterr().out
    assert "--hardware-profile : cpu" in out
    assert "--torch-threads : 4" in out
    assert "--cv2-threads : 2" in out


def test_off_mode_cli_dry_run_reports_legacy_thread_behavior(tmp_path, monkeypatch, capsys):
    from rlpe._cli.config import _prepare_run

    pdf_dir = tmp_path / "pdfs"
    pdf_dir.mkdir()
    (pdf_dir / "stub.pdf").write_bytes(b"%PDF-1.4 stub")
    monkeypatch.delenv("RLPE_TORCH_THREADS", raising=False)
    monkeypatch.delenv("RLPE_CV2_THREADS", raising=False)
    args = build_parser().parse_args(
        [
            "--pdf-dir",
            str(pdf_dir),
            "--work-dir",
            str(tmp_path / "work"),
            "--config",
            str(tmp_path / "missing-config.json"),
            "--dry-run",
            "--hardware-profile",
            "off",
        ]
    )

    assert _prepare_run(args) == 0

    out = capsys.readouterr().out
    assert "--torch-threads : legacy-clamp" in out
    assert "--cv2-threads : unchanged" in out


@pytest.mark.parametrize("source", ["env", "explicit"])
def test_workers_per_gpu_zero_is_rejected(tmp_path, monkeypatch, source):
    monkeypatch.setattr("rlpe.hardware.detect_hardware", _gpu_hardware)
    kwargs = {}
    if source == "env":
        monkeypatch.setenv("RLPE_WORKERS_PER_GPU", "0")
    else:
        monkeypatch.setenv("RLPE_WORKERS_PER_GPU", "2")
        kwargs["workers_per_gpu"] = 0
    cfg = _cfg(tmp_path)

    with pytest.raises(ValueError, match="workers_per_gpu must be >= 1"):
        apply_hardware_profile(cfg, mode="gpu", **kwargs)


def test_pipeline_config_preserves_legacy_positional_order(tmp_path):
    cfg = PipelineConfig(
        tmp_path,
        tmp_path / "work",
        "http://localhost:8070",
        None,
        False,
        "paddleocr",
        "en_eco",
        0.8,
        2,
        3,
        5,
        2.0,
        False,
        "",
        0.25,
        0.45,
        "auto",
        7,
        123,
    )

    assert cfg.num_workers == 7
    assert cfg.render_dpi == 123
    assert cfg.hardware_profile == "auto"


def test_cpu_profile_forces_use_gpu_sam2_and_yolo_to_cpu(tmp_path, monkeypatch):
    from rlpe._pipeline.batch import _build_worker_env

    monkeypatch.setattr("rlpe.hardware.detect_hardware", _gpu_hardware)
    cfg = _cfg(tmp_path, yolo_device="auto", sam2_device="auto")

    apply_hardware_profile(cfg, mode="cpu")

    assert cfg.use_gpu is False
    assert cfg.sam2_device == "cpu"
    assert cfg.yolo_device == "cpu"
    env = _build_worker_env({"CUDA_VISIBLE_DEVICES": "0,1"}, gpu_id=None, torch_threads=2)
    assert env["CUDA_VISIBLE_DEVICES"] == ""
    assert "RLPE_GPU_ID" not in env


def test_cpu_profile_does_not_probe_torch(tmp_path, monkeypatch):
    monkeypatch.setattr("rlpe.hardware.detect_hardware", _gpu_hardware)

    def unexpected_probe():
        raise AssertionError("CPU profile must not import torch")

    monkeypatch.setattr("rlpe.hardware._cuda_runtime_available", unexpected_probe)
    profile = apply_hardware_profile(_cfg(tmp_path), mode="cpu")
    assert profile.mode == "cpu"


def test_auto_profile_falls_back_when_pytorch_cuda_unavailable(tmp_path, monkeypatch):
    monkeypatch.setattr("rlpe.hardware.detect_hardware", _gpu_hardware)
    monkeypatch.setattr("rlpe.hardware._cuda_runtime_available", lambda: False)
    cfg = _cfg(tmp_path, use_gpu=True, yolo_device="auto", sam2_device="auto")

    profile = apply_hardware_profile(cfg, mode="auto")

    assert profile.mode == "cpu"
    assert profile.gpu_ids == ()
    assert cfg.use_gpu is False
    assert cfg.sam2_device == "cpu"
    assert cfg.yolo_device == "cpu"


def test_auto_profile_respects_explicit_use_gpu_false(tmp_path, monkeypatch):
    monkeypatch.setattr("rlpe.hardware.detect_hardware", _gpu_hardware)
    cfg = _cfg(tmp_path)

    profile = apply_hardware_profile(cfg, mode="auto", use_gpu=False)

    assert profile.mode == "cpu"
    assert profile.gpu_ids == ()
    assert cfg.use_gpu is False


def test_explicit_gpu_profile_rejects_use_gpu_false(tmp_path, monkeypatch):
    monkeypatch.setattr("rlpe.hardware.detect_hardware", _gpu_hardware)
    with pytest.raises(ValueError, match="conflicts with use_gpu=False"):
        apply_hardware_profile(_cfg(tmp_path), mode="gpu", use_gpu=False)


def test_explicit_cpu_profile_rejects_use_gpu_true(tmp_path, monkeypatch):
    monkeypatch.setattr("rlpe.hardware.detect_hardware", _gpu_hardware)
    with pytest.raises(ValueError, match="conflicts with use_gpu=True"):
        apply_hardware_profile(_cfg(tmp_path), mode="cpu", use_gpu=True)


def test_explicit_gpu_profile_rejects_unavailable_pytorch_cuda(tmp_path, monkeypatch):
    monkeypatch.setattr("rlpe.hardware.detect_hardware", _gpu_hardware)
    monkeypatch.setattr("rlpe.hardware._cuda_runtime_available", lambda: False)
    cfg = _cfg(tmp_path)

    with pytest.raises(ValueError, match="PyTorch CUDA is unavailable"):
        apply_hardware_profile(cfg, mode="gpu")


def test_off_mode_preserves_legacy_device_selection(tmp_path):
    cfg = _cfg(tmp_path, use_gpu=True, yolo_device="auto", sam2_device="auto")

    apply_hardware_profile(cfg, mode="off")

    assert cfg.use_gpu is True
    assert cfg.yolo_device == "auto"
    assert cfg.sam2_device == "auto"


def test_off_mode_preserves_zero_decode_cache_override(tmp_path, monkeypatch):
    monkeypatch.setenv("RLPE_DECODE_CACHE_MB", "0")
    cfg = _cfg(tmp_path, image_decode_cache_mb=512)

    profile = apply_hardware_profile(cfg, mode="off")

    assert profile.decode_cache_mb == 0
    assert cfg.image_decode_cache_mb == 0


def test_hardware_cli_off_uses_legacy_resolution_semantics(monkeypatch, capsys):
    from rlpe.hardware import main

    monkeypatch.setenv("RLPE_HARDWARE_PROFILE", "off")
    monkeypatch.setenv("RLPE_NUM_WORKERS", "7")
    monkeypatch.setenv("RLPE_DECODE_CACHE_MB", "0")
    monkeypatch.delenv("RLPE_TORCH_THREADS", raising=False)
    monkeypatch.delenv("RLPE_CV2_THREADS", raising=False)

    assert main(["--json"]) == 0

    payload = json.loads(capsys.readouterr().out)
    runtime = payload["runtime"]
    assert runtime["mode"] == "cpu"
    assert runtime["num_workers"] == 7
    assert runtime["workers_per_gpu"] == 1
    assert runtime["torch_threads"] is None
    assert runtime["cv2_threads"] is None
    assert runtime["decode_cache_mb"] == 0
    assert runtime["gpu_ids"] == []


def test_hardware_cli_auto_uses_cuda_fallback(monkeypatch, capsys):
    from rlpe.hardware import main

    monkeypatch.setattr("rlpe.hardware.detect_hardware", _gpu_hardware)
    monkeypatch.setattr("rlpe.hardware._cuda_runtime_available", lambda: False)
    monkeypatch.setenv("RLPE_HARDWARE_PROFILE", "auto")

    assert main(["--json"]) == 0

    runtime = json.loads(capsys.readouterr().out)["runtime"]
    assert runtime["mode"] == "cpu"
    assert runtime["gpu_ids"] == []


def test_config_explicit_no_use_gpu_overrides_auto_profile(tmp_path, monkeypatch, capsys):
    from rlpe._cli.config import _prepare_run

    pdf_dir = tmp_path / "pdfs"
    pdf_dir.mkdir()
    (pdf_dir / "stub.pdf").write_bytes(b"%PDF-1.4 stub")
    monkeypatch.setattr("rlpe.hardware.detect_hardware", _gpu_hardware)
    config_path = tmp_path / "config.json"
    save_config(_cfg(pdf_dir, use_gpu=False), config_path)
    args = build_parser().parse_args(["--config", str(config_path), "--dry-run"])

    assert _prepare_run(args) == 0
    out = capsys.readouterr().out
    assert "--use-gpu     : False" in out
    assert "--hardware-profile : cpu" in out


def test_dry_run_use_gpu_matches_cuda_fallback(tmp_path, monkeypatch, capsys):
    from rlpe._cli.config import _prepare_run

    pdf_dir = tmp_path / "pdfs"
    pdf_dir.mkdir()
    (pdf_dir / "stub.pdf").write_bytes(b"%PDF-1.4 stub")
    monkeypatch.setattr("rlpe.hardware.detect_hardware", _gpu_hardware)
    monkeypatch.setattr("rlpe.hardware._cuda_runtime_available", lambda: False)
    args = build_parser().parse_args(
        [
            "--pdf-dir",
            str(pdf_dir),
            "--work-dir",
            str(tmp_path / "work"),
            "--config",
            str(tmp_path / "missing-config.json"),
            "--dry-run",
            "--hardware-profile",
            "auto",
        ]
    )

    assert _prepare_run(args) == 0
    assert "--use-gpu     : False" in capsys.readouterr().out


def test_save_config_persists_implicit_auto_fields_as_null(tmp_path):
    cfg = _cfg(tmp_path)
    path = tmp_path / "config.json"

    save_config(cfg, path)

    payload = json.loads(path.read_text(encoding="utf-8"))
    for key in (
        "use_gpu",
        "num_workers",
        "hardware_profile",
        "workers_per_gpu",
        "sam2_device",
        "yolo_device",
        "image_decode_cache_mb",
    ):
        assert payload[key] is None
    loaded = load_config(path)
    assert "num_workers" not in loaded._explicit_fields
    assert "hardware_profile" not in loaded._explicit_fields
    assert "yolo_device" not in loaded._explicit_fields


def test_cpu_auto_yolo_device_round_trip_stays_auto_for_gpu(tmp_path, monkeypatch):
    monkeypatch.setattr("rlpe.hardware.detect_hardware", _gpu_hardware)
    cfg = _cfg(tmp_path)
    apply_hardware_profile(cfg, mode="cpu")
    assert cfg.yolo_device == "cpu"
    path = tmp_path / "config.json"

    save_config(cfg, path)

    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["yolo_device"] is None
    loaded = load_config(path)
    assert loaded.yolo_device == "auto"
    assert "yolo_device" not in loaded._explicit_fields

    import sys
    import types

    fake_torch = types.ModuleType("torch")
    fake_torch.set_num_threads = lambda _value: None
    fake_torch.cuda = types.SimpleNamespace(is_available=lambda: True)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    loaded.extra.update(
        {
            "gpu_ids": [0],
            "gpu_count": 1,
            "workers_per_gpu": 1,
            "batch_isolation": "inprocess",
            "batch_spawn_stagger_sec": 0,
            "clamp_torch_threads": False,
        }
    )
    (tmp_path / "stub.pdf").write_bytes(b"%PDF-1.4 stub")
    from rlpe.pipeline import RadiolarianPipeline

    pipe = RadiolarianPipeline(loaded)
    monkeypatch.setattr(pipe, "_process_one_pdf", lambda _pdf: [])
    assert list(pipe.run_streaming()) == []
    assert loaded.yolo_device == "0"


def test_worker_dump_preserves_resolved_auto_values(tmp_path, monkeypatch):
    monkeypatch.setattr("rlpe.hardware.detect_hardware", _gpu_hardware)
    cfg = _cfg(tmp_path)
    profile = apply_hardware_profile(cfg, mode="gpu", gpu_workers=2, decode_cache_mb=0)
    path = tmp_path / "worker.json"

    dump_worker_config(cfg, path)
    loaded = load_worker_config(path)

    assert loaded.num_workers == profile.num_workers
    assert loaded.image_decode_cache_mb == 0
    assert loaded.extra["gpu_ids"] == [0, 1]


def test_save_config_preserves_explicit_auto_defaults(tmp_path):
    cfg = _cfg(
        tmp_path,
        num_workers=4,
        hardware_profile="auto",
        workers_per_gpu=1,
        sam2_device="auto",
        yolo_device="auto",
        image_decode_cache_mb=256,
    )
    path = tmp_path / "config.json"

    save_config(cfg, path)

    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["num_workers"] == 4
    assert payload["hardware_profile"] == "auto"
    assert payload["workers_per_gpu"] == 1
    assert payload["sam2_device"] == "auto"
    assert payload["yolo_device"] == "auto"
    assert payload["image_decode_cache_mb"] == 256
    loaded = load_config(path)
    assert "num_workers" in loaded._explicit_fields
    assert "workers_per_gpu" in loaded._explicit_fields
    assert "yolo_device" in loaded._explicit_fields


def test_saved_default_config_allows_env_precedence(tmp_path, monkeypatch, capsys):
    from rlpe._cli.config import _prepare_run

    pdf_dir = tmp_path / "pdfs"
    pdf_dir.mkdir()
    (pdf_dir / "stub.pdf").write_bytes(b"%PDF-1.4 stub")
    config_path = tmp_path / "config.json"
    save_config(_cfg(pdf_dir), config_path)
    monkeypatch.setenv("RLPE_HARDWARE_PROFILE", "off")
    monkeypatch.setenv("RLPE_NUM_WORKERS", "2")
    monkeypatch.setenv("RLPE_DECODE_CACHE_MB", "0")
    args = build_parser().parse_args(["--config", str(config_path), "--dry-run"])

    assert _prepare_run(args) == 0

    out = capsys.readouterr().out
    assert "--hardware-profile : cpu" in out
    assert "--num-workers : 2" in out
    assert "--image-decode-cache-mb : 0" in out
