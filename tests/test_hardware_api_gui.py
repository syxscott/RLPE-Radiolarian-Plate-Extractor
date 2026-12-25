from __future__ import annotations

from importlib import import_module
from pathlib import Path

import pytest
from pydantic import ValidationError

from rlpe.api.schemas import JobOptions
from rlpe.config import PipelineConfig
from rlpe.gui.constants import DEFAULT_NUM_WORKERS
from rlpe.hardware import GpuDevice, HardwareProfile, apply_hardware_profile


@pytest.fixture(autouse=True)
def _clear_hardware_env(monkeypatch):
    monkeypatch.setattr("rlpe.hardware._cuda_runtime_available", lambda: True)
    for name in (
        "RLPE_HARDWARE_PROFILE",
        "RLPE_NUM_WORKERS",
        "RLPE_GPU_WORKERS",
        "RLPE_WORKERS_PER_GPU",
        "RLPE_TORCH_THREADS",
        "RLPE_CV2_THREADS",
        "RLPE_DECODE_CACHE_MB",
    ):
        monkeypatch.delenv(name, raising=False)


def _gpu_hardware():
    gpus = tuple(GpuDevice(i, "NVIDIA GeForce RTX 4090", 24564, "570.195.03") for i in range(4))
    return HardwareProfile(96, 48, 96, 251 * 1024, None, gpus, "12.4", "test")


def _cfg(tmp_path: Path) -> PipelineConfig:
    return PipelineConfig(pdf_dir=tmp_path, work_dir=tmp_path / "work")


def _run_api_job(monkeypatch, tmp_path: Path, options: dict) -> PipelineConfig:
    app = pytest.importorskip("rlpe.api.app")
    job_id = "hardware-job"
    work_dir = tmp_path / "api-work"
    monkeypatch.setattr(app, "WORK_DIR", work_dir)
    monkeypatch.setattr(app, "APP_ROOT", tmp_path / "api-app")
    upload = tmp_path / "upload.pdf"
    upload.write_bytes(b"%PDF-1.4 stub")

    def _fake_store(src, dst, _job_id):
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(Path(src).read_bytes())

    monkeypatch.setattr(app, "_store_uploaded_pdf", _fake_store)
    captured = {}

    class _FakeSegmenter:
        def unload_sam2(self):
            return None

    class _FakePipeline:
        def __init__(self, cfg, progress_callback=None):
            captured["cfg"] = cfg
            self.segmenter = _FakeSegmenter()

        def run(self):
            return []

    monkeypatch.setattr(app, "RadiolarianPipeline", _FakePipeline)
    app.RESULT_CACHE[job_id] = {
        "status": "queued",
        "result": None,
        "error": None,
        "detail": None,
        "created_at": "2026-12-25T00:00:00",
        "filename": upload.name,
        "progress": 0,
        "_root": str(work_dir / job_id),
    }
    try:
        app._run_job(job_id, upload, options)
        assert app.RESULT_CACHE[job_id]["status"] == "done", app.RESULT_CACHE[job_id]
    finally:
        app.RESULT_CACHE.pop(job_id, None)
    return captured["cfg"]


def _gui_config(monkeypatch, tmp_path: Path, settings: dict) -> PipelineConfig:
    try:
        import_module("PySide6.QtCore")
    except ImportError:
        pytest.skip("PySide6 is not installed")
    from rlpe.gui.pipeline_worker import PipelineWorker

    source = tmp_path / "paper.pdf"
    source.write_bytes(b"%PDF-1.4 stub")
    worker = PipelineWorker.__new__(PipelineWorker)
    worker._settings = {"use_gpu": None, "data_outbound_policy": "local_only", **settings}
    worker._work_dir = tmp_path / "gui-work"
    worker._pdf_path = source
    return worker._build_config()


def test_job_options_accepts_hardware_profile():
    opts = JobOptions(
        hardware_profile="gpu",
        gpu_workers=4,
        workers_per_gpu=1,
        torch_threads=4,
        cv2_threads=2,
    )
    assert opts.hardware_profile == "gpu"
    assert opts.gpu_workers == 4
    assert opts.workers_per_gpu == 1
    assert opts.torch_threads == 4
    assert opts.cv2_threads == 2


def test_job_options_hardware_fields_default_to_none():
    opts = JobOptions()
    assert opts.hardware_profile is None
    assert opts.gpu_workers is None
    assert opts.workers_per_gpu is None
    assert opts.torch_threads is None
    assert opts.cv2_threads is None


def test_job_options_rejects_bad_hardware_profile():
    with pytest.raises(ValidationError):
        JobOptions(hardware_profile="magic")


def test_job_options_rejects_zero_workers_per_gpu():
    with pytest.raises(ValidationError):
        JobOptions(workers_per_gpu=0)


def test_default_job_options_gpu_profile_uses_subprocess(monkeypatch, tmp_path):
    monkeypatch.setattr("rlpe.hardware.detect_hardware", _gpu_hardware)
    opts = JobOptions()
    cfg = _cfg(tmp_path)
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
    monkeypatch.setenv("RLPE_HARDWARE_PROFILE", "off")
    opts = JobOptions()
    cfg = _cfg(tmp_path)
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
    monkeypatch.setattr("rlpe.hardware.detect_hardware", _gpu_hardware)
    opts = JobOptions(image_decode_cache_mb=0)
    cfg = _cfg(tmp_path)
    apply_hardware_profile(
        cfg,
        mode=opts.hardware_profile,
        explicit_num_workers=opts.num_workers,
        workers_per_gpu=opts.workers_per_gpu,
        decode_cache_mb=opts.image_decode_cache_mb,
    )
    assert cfg.image_decode_cache_mb == 0


def test_explicit_api_profile_values_win_over_env(monkeypatch, tmp_path):
    monkeypatch.setattr("rlpe.hardware.detect_hardware", _gpu_hardware)
    monkeypatch.setenv("RLPE_HARDWARE_PROFILE", "cpu")
    monkeypatch.setenv("RLPE_NUM_WORKERS", "8")
    monkeypatch.setenv("RLPE_GPU_WORKERS", "4")
    monkeypatch.setenv("RLPE_WORKERS_PER_GPU", "4")
    monkeypatch.setenv("RLPE_TORCH_THREADS", "8")
    monkeypatch.setenv("RLPE_CV2_THREADS", "8")
    monkeypatch.setenv("RLPE_DECODE_CACHE_MB", "512")
    opts = JobOptions(
        hardware_profile="gpu",
        num_workers=3,
        gpu_workers=2,
        workers_per_gpu=1,
        torch_threads=2,
        cv2_threads=1,
        image_decode_cache_mb=0,
    )
    cfg = _cfg(tmp_path)
    profile = apply_hardware_profile(
        cfg,
        mode=opts.hardware_profile,
        explicit_num_workers=opts.num_workers,
        gpu_workers=opts.gpu_workers,
        workers_per_gpu=opts.workers_per_gpu,
        torch_threads=opts.torch_threads,
        cv2_threads=opts.cv2_threads,
        decode_cache_mb=opts.image_decode_cache_mb,
    )
    assert profile.mode == "gpu"
    assert profile.num_workers == 3
    assert profile.gpu_ids == (0, 1)
    assert profile.workers_per_gpu == 1
    assert profile.torch_threads == 2
    assert profile.cv2_threads == 1
    assert profile.decode_cache_mb == 0


@pytest.mark.parametrize(
    ("batch_isolation", "expected"),
    [(None, "subprocess"), ("inprocess", "inprocess")],
)
def test_api_job_applies_hardware_options(monkeypatch, tmp_path, batch_isolation, expected):
    monkeypatch.setattr("rlpe.hardware.detect_hardware", _gpu_hardware)
    opts = JobOptions(
        hardware_profile="gpu",
        num_workers=3,
        gpu_workers=2,
        workers_per_gpu=1,
        torch_threads=2,
        cv2_threads=1,
        image_decode_cache_mb=0,
        batch_isolation=batch_isolation,
    )
    cfg = _run_api_job(monkeypatch, tmp_path, opts.model_dump(exclude_none=True))
    assert cfg.num_workers == 3
    assert cfg.image_decode_cache_mb == 0
    assert cfg.extra["hardware_profile"] == "gpu"
    assert cfg.extra["gpu_workers"] == 2
    assert cfg.extra["workers_per_gpu"] == 1
    assert cfg.extra["torch_threads"] == 2
    assert cfg.extra["cv2_threads"] == 1
    assert cfg.extra["batch_isolation"] == expected


def test_gui_auto_profile_allows_env_and_default_workers(monkeypatch, tmp_path):
    monkeypatch.setattr("rlpe.hardware.detect_hardware", _gpu_hardware)
    monkeypatch.setenv("RLPE_HARDWARE_PROFILE", "off")
    monkeypatch.setenv("RLPE_NUM_WORKERS", "7")
    cfg = _gui_config(
        monkeypatch,
        tmp_path,
        {"hardware_profile": "auto", "num_workers": DEFAULT_NUM_WORKERS},
    )
    assert cfg.num_workers == 7
    assert cfg.extra["hardware_profile"] == "off"
    assert cfg.extra["gpu_ids"] == []


def test_gui_missing_hardware_profile_allows_env_default_workers(monkeypatch, tmp_path):
    monkeypatch.setattr("rlpe.hardware.detect_hardware", _gpu_hardware)
    monkeypatch.setenv("RLPE_HARDWARE_PROFILE", "off")
    monkeypatch.setenv("RLPE_NUM_WORKERS", "7")
    cfg = _gui_config(
        monkeypatch,
        tmp_path,
        {"num_workers": DEFAULT_NUM_WORKERS},
    )
    assert cfg.num_workers == 7
    assert cfg.extra["hardware_profile"] == "off"
    assert cfg.extra["gpu_ids"] == []


def test_gui_auto_profile_preserves_none_overrides(monkeypatch, tmp_path):
    monkeypatch.setattr("rlpe.hardware.detect_hardware", _gpu_hardware)
    monkeypatch.setenv("RLPE_HARDWARE_PROFILE", "gpu")
    monkeypatch.setenv("RLPE_NUM_WORKERS", "6")
    monkeypatch.setenv("RLPE_WORKERS_PER_GPU", "2")
    monkeypatch.setenv("RLPE_DECODE_CACHE_MB", "0")
    cfg = _gui_config(
        monkeypatch,
        tmp_path,
        {
            "hardware_profile": "auto",
            "num_workers": DEFAULT_NUM_WORKERS,
            "workers_per_gpu": None,
            "image_decode_cache_mb": None,
        },
    )
    assert cfg.num_workers == 6
    assert cfg.extra["workers_per_gpu"] == 2
    assert cfg.image_decode_cache_mb == 0


# 2026-12-26 (review fix, GUI defect 2): an UNTOUCHED Workers spin box
# is no longer promoted to an explicit override. ``stored_workers=None``
# means the operator never changed the spin box, so the environment
# variable RLPE_NUM_WORKERS=8 wins (the GUI default of 1 used to shadow
# it). ``stored_workers=3`` is a real user choice and still wins over the
# environment.
@pytest.mark.parametrize(("stored_workers", "expected"), [(None, 8), (3, 3)])
def test_gui_explicit_profile_and_workers_win_over_env(
    monkeypatch, tmp_path, stored_workers, expected
):
    monkeypatch.setattr("rlpe.hardware.detect_hardware", _gpu_hardware)
    monkeypatch.setenv("RLPE_HARDWARE_PROFILE", "gpu")
    monkeypatch.setenv("RLPE_NUM_WORKERS", "8")
    monkeypatch.setenv("RLPE_WORKERS_PER_GPU", "4")
    monkeypatch.setenv("RLPE_DECODE_CACHE_MB", "512")
    settings = {
        "hardware_profile": "cpu",
        "workers_per_gpu": 1,
        "image_decode_cache_mb": 0,
    }
    if stored_workers is not None:
        settings["num_workers"] = stored_workers
    cfg = _gui_config(monkeypatch, tmp_path, settings)
    assert cfg.num_workers == expected
    assert cfg.extra["hardware_profile"] == "cpu"
    assert cfg.extra["workers_per_gpu"] == 1
    assert cfg.image_decode_cache_mb == 0


def test_api_cpu_profile_forces_cpu_devices(monkeypatch, tmp_path):
    monkeypatch.setattr("rlpe.hardware.detect_hardware", _gpu_hardware)
    opts = JobOptions(hardware_profile="cpu", yolo_device="auto")

    cfg = _run_api_job(monkeypatch, tmp_path, opts.model_dump(exclude_none=True))

    assert cfg.use_gpu is False
    assert cfg.sam2_device == "cpu"
    assert cfg.yolo_device == "cpu"
    assert cfg.extra["gpu_ids"] == []


def test_gui_settings_persist_hardware_profile_into_worker(monkeypatch, tmp_path):
    pytest.importorskip("PySide6")
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QApplication, QMessageBox

    app = QApplication.instance() or QApplication([])

    from rlpe.gui.settings_tab import SettingsTab

    qsettings = QSettings(str(tmp_path / "settings.ini"), QSettings.IniFormat)
    monkeypatch.setattr("rlpe.gui._settings.form.QSettings", lambda *args: qsettings)
    monkeypatch.setattr(
        QMessageBox,
        "information",
        staticmethod(lambda *args, **kwargs: QMessageBox.Ok),
    )
    cache = {}
    tab = SettingsTab(cache)
    assert tab._hardware_profile.currentData() == "auto"
    assert tab._hardware_profile.count() == 4
    index = tab._hardware_profile.findData("cpu")
    assert index >= 0
    tab._hardware_profile.setCurrentIndex(index)

    tab._save()

    reloaded_cache = {}
    reloaded = SettingsTab(reloaded_cache)
    assert reloaded._hardware_profile.currentData() == "cpu"
    reloaded.apply_to_run_settings()
    assert reloaded_cache["hardware_profile"] == "cpu"

    cfg = _gui_config(monkeypatch, tmp_path, reloaded_cache)
    assert cfg.extra["hardware_profile"] == "cpu"
    assert cfg.use_gpu is False
    assert cfg.sam2_device == "cpu"
    assert cfg.yolo_device == "cpu"
