import pytest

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


def test_zero_decode_cache_override_is_preserved():
    profile = resolve_runtime_profile(_profile(_gpus()), decode_cache_mb=0)
    assert profile.decode_cache_mb == 0


def test_gpu_worker_override_limits_gpu_ids():
    profile = resolve_runtime_profile(_profile(_gpus()), gpu_workers=2)
    assert profile.num_workers == 2
    assert profile.gpu_ids == (0, 1)


def test_cpu_mode_ignores_detected_gpus():
    profile = resolve_runtime_profile(_profile(_gpus()), mode="cpu")
    assert profile.mode == "cpu"
    assert profile.num_workers == 24
    assert profile.gpu_ids == ()


def test_gpu_mode_without_gpu_raises_clear_error():
    with pytest.raises(ValueError, match="no NVIDIA GPU was detected"):
        resolve_runtime_profile(_profile(), mode="gpu")


def test_cpu_mode_ignores_gpu_worker_upper_bound():
    profile = resolve_runtime_profile(_profile(_gpus()), mode="cpu", gpu_workers=999)
    assert profile.mode == "cpu"
    assert profile.gpu_ids == ()


def test_auto_mode_falls_back_when_cuda_runtime_unavailable():
    profile = resolve_runtime_profile(_profile(_gpus()), cuda_available=False, gpu_workers=999)
    assert profile.mode == "cpu"
    assert profile.gpu_ids == ()


def test_explicit_gpu_mode_rejects_unavailable_cuda_runtime():
    with pytest.raises(ValueError, match="PyTorch CUDA is unavailable"):
        resolve_runtime_profile(_profile(_gpus()), mode="gpu", cuda_available=False)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"mode": "invalid"}, "hardware_profile must be auto, gpu, cpu, or off"),
        ({"workers_per_gpu": 0}, "workers_per_gpu must be >= 1"),
        ({"num_workers": 0}, "num_workers must be >= 1"),
        ({"gpu_workers": 0}, "gpu_workers must be >= 1"),
        ({"torch_threads": 0}, "torch_threads must be >= 1"),
        ({"cv2_threads": 0}, "cv2_threads must be >= 1"),
        ({"decode_cache_mb": -1}, "decode_cache_mb must be >= 0"),
    ],
)
def test_invalid_values_raise_clear_errors(kwargs, message):
    with pytest.raises(ValueError, match=message):
        resolve_runtime_profile(_profile(_gpus()), **kwargs)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"num_workers": 33}, "num_workers must be <= 32"),
        ({"gpu_workers": 5}, "gpu_workers must be <= 4"),
        ({"torch_threads": 65}, "torch_threads must be <= 64"),
        ({"cv2_threads": 65}, "cv2_threads must be <= 64"),
        ({"decode_cache_mb": 8193}, "decode_cache_mb must be <= 8192"),
    ],
)
def test_explicit_values_above_maximum_raise_clear_errors(kwargs, message):
    with pytest.raises(ValueError, match=message):
        resolve_runtime_profile(_profile(_gpus()), **kwargs)
