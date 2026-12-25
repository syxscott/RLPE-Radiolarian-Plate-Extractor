"""Regression tests for the 2026-12-26 GUI hardware-profile review.

Three broken links in the GUI layer, all reproduced end-to-end here:

1. Dead hardware-profile combo (severe). RunTab.collect_settings() never
   emitted 'hardware_profile', so the Settings-tab choice
   ("auto" / "gpu" / "cpu" / "off") never reached
   PipelineWorker._build_config(). The worker always fell back to
   RLPE_HARDWARE_PROFILE / "auto".
2. Explicit profile pinned the worker count (major). The worker used the
   hardware profile to decide whether the Run-tab Workers spin box counted
   as an explicit override. With an explicit profile the *untouched* spin
   box (default 1) became an explicit override, so num_workers was pinned
   to 1 and RLPE_NUM_WORKERS was shadowed.
3. Profile lost on restart (minor). MainWindow._load_settings_cache() did
   not mirror 'hardware_profile' out of QSettings, so an explicit choice
   only became effective after the operator visited Settings and pressed
   Save again *in the same session*.

The tests below deliberately drive the real widgets / the real worker entry
point instead of injecting a settings dict behind their back: the
pre-existing test in tests/test_hardware_api_gui.py
(test_gui_settings_persist_hardware_profile_into_worker) bypassed
collect_settings(), which is exactly why defect 1 stayed green.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from rlpe.config import PipelineConfig
from rlpe.gui.constants import DEFAULT_NUM_WORKERS
from rlpe.hardware import GpuDevice, HardwareProfile


@pytest.fixture(autouse=True)
def _clear_hardware_env(monkeypatch):
    """Ignore the operator's real RLPE_* environment for these tests."""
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
    """Fake host: 48 physical cores, 4x RTX 4090."""
    gpus = tuple(GpuDevice(i, "NVIDIA GeForce RTX 4090", 24564, "570.195.03") for i in range(4))
    return HardwareProfile(96, 48, 96, 251 * 1024, None, gpus, "12.4", "test")


def _worker_config(tmp_path: Path, settings: dict) -> PipelineConfig:
    """Build a PipelineConfig through the real GUI worker entry point."""
    from rlpe.gui.pipeline_worker import PipelineWorker

    source = tmp_path / "paper.pdf"
    source.write_bytes(b"%PDF-1.4 stub")
    worker = PipelineWorker.__new__(PipelineWorker)
    worker._settings = {"use_gpu": False, "data_outbound_policy": "local_only", **settings}
    worker._work_dir = tmp_path / "gui-work"
    worker._pdf_path = source
    return worker._build_config()


def _qt_app():
    """Return the process-wide QApplication (headless)."""
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


def _main_window_cache(qsettings) -> dict:
    """Build the MainWindow settings cache from a QSettings object.

    The mixin only needs self._qsettings plus its own _qint/_qfloat/
    _qbool helpers, so a tiny subclass is enough - no real MainWindow
    (and no real user config directory) is involved.
    """
    from rlpe.gui._main_window.settings import _MainWindowSettingsMixin

    class _Owner(_MainWindowSettingsMixin):
        def __init__(self, qs):
            self._qsettings = qs

    return _MainWindowSettingsMixin._load_settings_cache(_Owner(qsettings))


# ---------------------------------------------------------------------------
# Defect 1 - the hardware-profile combo never reached the worker
# ---------------------------------------------------------------------------


def test_run_tab_collect_settings_forwards_hardware_profile_to_worker():
    """collect_settings() must forward the Settings-tab profile."""
    _qt_app()
    from rlpe.gui.run_tab import RunTab

    shared = {"hardware_profile": "cpu"}
    tab = RunTab(shared)

    collected = tab.collect_settings()

    assert collected["hardware_profile"] == "cpu"


def test_run_tab_collect_settings_falls_back_to_auto_hardware_profile_for_worker():
    """No profile in the shared cache => "auto", never a stray None or empty."""
    _qt_app()
    from rlpe.gui.run_tab import RunTab

    tab = RunTab({})

    collected = tab.collect_settings()

    assert collected["hardware_profile"] == "auto"


def test_collected_hardware_profile_reaches_the_pipeline_worker(monkeypatch, tmp_path):
    """End-to-end: Settings cache -> collect_settings() -> worker config."""
    _qt_app()
    from rlpe.gui.run_tab import RunTab

    # Fake a GPU box so that "auto" and "cpu" are distinguishable.
    monkeypatch.setattr("rlpe.hardware.detect_hardware", _gpu_hardware)

    tab = RunTab({"hardware_profile": "cpu"})
    collected = tab.collect_settings()

    cfg = _worker_config(tmp_path, collected)

    assert cfg.extra["hardware_profile"] == "cpu"
    assert cfg.use_gpu is False
    assert cfg.sam2_device == "cpu"
    assert cfg.yolo_device == "cpu"


# ---------------------------------------------------------------------------
# Defect 2 - an explicit profile must not pin num_workers to the GUI default
# ---------------------------------------------------------------------------


def test_explicit_gpu_profile_keeps_detected_worker_count_for_gui_worker(monkeypatch, tmp_path):
    """Untouched spin box + explicit "gpu" => 4 GPUs x 1 worker, not 1."""
    monkeypatch.setattr("rlpe.hardware.detect_hardware", _gpu_hardware)
    cfg = _worker_config(
        tmp_path,
        {"hardware_profile": "gpu", "num_workers": DEFAULT_NUM_WORKERS},
    )
    assert cfg.extra["hardware_profile"] == "gpu"
    assert cfg.num_workers == 4


def test_explicit_cpu_profile_keeps_detected_worker_count_for_gui_worker(monkeypatch, tmp_path):
    """Untouched spin box + explicit "cpu" => physical_cpus // 2, not 1."""
    monkeypatch.setattr("rlpe.hardware.detect_hardware", _gpu_hardware)
    cfg = _worker_config(
        tmp_path,
        {"hardware_profile": "cpu", "num_workers": DEFAULT_NUM_WORKERS},
    )
    assert cfg.extra["hardware_profile"] == "cpu"
    assert cfg.num_workers == 24


def test_env_num_workers_not_shadowed_by_gui_default_for_gui_worker(monkeypatch, tmp_path):
    """RLPE_NUM_WORKERS must survive an explicit profile + untouched spin box."""
    monkeypatch.setattr("rlpe.hardware.detect_hardware", _gpu_hardware)
    monkeypatch.setenv("RLPE_NUM_WORKERS", "7")
    cfg = _worker_config(
        tmp_path,
        {"hardware_profile": "cpu", "num_workers": DEFAULT_NUM_WORKERS},
    )
    assert cfg.num_workers == 7


def test_user_set_worker_count_still_overrides_profile_for_gui_worker(monkeypatch, tmp_path):
    """A worker count the operator actually typed still wins."""
    monkeypatch.setattr("rlpe.hardware.detect_hardware", _gpu_hardware)
    monkeypatch.setenv("RLPE_NUM_WORKERS", "7")
    cfg = _worker_config(tmp_path, {"hardware_profile": "cpu", "num_workers": 3})
    assert cfg.num_workers == 3


# ---------------------------------------------------------------------------
# Defect 3 - the profile must survive a restart
# ---------------------------------------------------------------------------


def test_settings_cache_mirrors_persisted_hardware_profile_for_gui_worker(tmp_path):
    """MainWindow._load_settings_cache() must mirror the QSettings value."""
    pytest.importorskip("PySide6")
    from PySide6.QtCore import QSettings

    ini = tmp_path / "settings.ini"
    qsettings = QSettings(str(ini), QSettings.IniFormat)
    qsettings.setValue("hardware_profile", "gpu")
    qsettings.sync()

    cache = _main_window_cache(qsettings)

    assert cache["hardware_profile"] == "gpu"


def test_restart_keeps_explicit_hardware_profile_for_gui_worker(monkeypatch, tmp_path):
    """Save in Settings -> quit -> restart -> run keeps the explicit profile."""
    pytest.importorskip("PySide6")
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QMessageBox

    from rlpe.gui.run_tab import RunTab
    from rlpe.gui.settings_tab import SettingsTab

    _qt_app()
    monkeypatch.setattr(
        QMessageBox,
        "information",
        staticmethod(lambda *args, **kwargs: QMessageBox.Ok),
    )
    # Fake a GPU box so the explicit "gpu" profile is satisfiable.
    monkeypatch.setattr("rlpe.hardware.detect_hardware", _gpu_hardware)

    ini = tmp_path / "settings.ini"
    qsettings = QSettings(str(ini), QSettings.IniFormat)
    monkeypatch.setattr("rlpe.gui._settings.form.QSettings", lambda *args: qsettings)

    tab = SettingsTab({})
    index = tab._hardware_profile.findData("gpu")
    assert index >= 0
    tab._hardware_profile.setCurrentIndex(index)
    tab._save()
    qsettings.sync()

    # "Restart": a brand-new QSettings on the same file + a fresh MainWindow cache.
    reloaded_qsettings = QSettings(str(ini), QSettings.IniFormat)
    restarted_cache = _main_window_cache(reloaded_qsettings)
    assert restarted_cache["hardware_profile"] == "gpu"

    # ...and the Run tab of the restarted session must forward it to the worker.
    collected = RunTab(restarted_cache).collect_settings()
    assert collected["hardware_profile"] == "gpu"

    cfg = _worker_config(tmp_path, collected)
    assert cfg.extra["hardware_profile"] == "gpu"
    assert cfg.use_gpu is True
