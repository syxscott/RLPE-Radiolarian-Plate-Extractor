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
        96,
        48,
        96,
        251 * 1024,
        None,
        (GpuDevice(0, "NVIDIA GeForce RTX 4090", 24564, "570.195.03"),),
        "12.4",
        "test",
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
