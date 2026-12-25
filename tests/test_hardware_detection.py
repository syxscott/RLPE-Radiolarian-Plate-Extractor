import io

from rlpe.hardware import (
    _cgroup_memory_limit_mb,
    _parse_nvidia_smi,
    _parse_proc_cpuinfo,
    detect_hardware,
)


def test_parse_nvidia_smi_four_4090():
    output = "\n".join(
        [
            "0, NVIDIA GeForce RTX 4090, 24564, 570.195.03",
            "1, NVIDIA GeForce RTX 4090, 24564, 570.195.03",
            "2, NVIDIA GeForce RTX 4090, 24564, 570.195.03",
            "3, NVIDIA GeForce RTX 4090, 24564, 570.195.03",
        ]
    )
    devices = _parse_nvidia_smi(output)
    assert [d.index for d in devices] == [0, 1, 2, 3]
    assert all(d.memory_total_mb == 24564 for d in devices)


def test_parse_proc_cpuinfo_deduplicates_physical_cores():
    text = "\n".join(
        [
            "processor : 0",
            "physical id : 0",
            "core id : 0",
            "processor : 1",
            "physical id : 0",
            "core id : 0",
            "processor : 2",
            "physical id : 0",
            "core id : 1",
        ]
    )
    logical, physical = _parse_proc_cpuinfo(text)
    assert (logical, physical) == (3, 2)


def test_detect_hardware_returns_finite_profile(monkeypatch):
    monkeypatch.setattr("rlpe.hardware._run_capture", lambda *a, **k: "")
    profile = detect_hardware()
    assert profile.available_cpus >= 1
    assert profile.physical_cpus >= 1
    assert profile.total_memory_mb >= 1


def test_parse_nvidia_smi_skips_malformed_rows():
    devices = _parse_nvidia_smi("bad row\n1, RTX 6000 Ada, 49152.0\n2, Broken, nope")
    assert len(devices) == 1
    assert devices[0].index == 1
    assert devices[0].memory_total_mb == 49152
    assert devices[0].driver_version is None


def test_parse_nvidia_smi_rejects_non_finite_and_overflowing_memory():
    output = "\n".join(
        [
            "0, RTX, nan",
            "1, RTX, inf",
            "2, RTX, 1e309",
            "3, RTX, 24564",
        ]
    )
    devices = _parse_nvidia_smi(output)
    assert [device.index for device in devices] == [3]


def test_parse_proc_cpuinfo_distinguishes_sockets():
    text = "\n".join(
        [
            "processor : 0",
            "physical id : 0",
            "core id : 0",
            "processor : 1",
            "physical id : 1",
            "core id : 0",
        ]
    )
    assert _parse_proc_cpuinfo(text) == (2, 2)


def test_cgroup_memory_limit_handles_v2_and_v1(monkeypatch):
    cases = (
        ({"v2": "1073741824\n", "v1": "2147483648\n"}, 1024),
        ({"v2": "max\n", "v1": "2147483648\n"}, 2048),
        ({"v2": "max\n", "v1": "max\n"}, None),
    )
    paths = {
        "/sys/fs/cgroup/memory.max": "v2",
        "/sys/fs/cgroup/memory/memory.limit_in_bytes": "v1",
    }

    def make_fake_open(case_values):
        def fake_open(path, *, encoding):
            assert encoding == "utf-8"
            return io.StringIO(case_values[paths[path]])

        return fake_open

    for values, expected in cases:
        monkeypatch.setattr("rlpe.hardware.open", make_fake_open(values), raising=False)
        assert _cgroup_memory_limit_mb() == expected


def test_detect_hardware_parses_gpus_cuda_and_effective_memory(monkeypatch):
    commands = []

    def fake_run(cmd):
        commands.append(cmd)
        if cmd[0] == "nvidia-smi":
            return "\n".join(
                [
                    "0, NVIDIA GeForce RTX 4090, 24564, 570.195.03",
                    "1, NVIDIA GeForce RTX 4090, 24564, 570.195.03",
                    "2, NVIDIA GeForce RTX 4090, 24564, 570.195.03",
                ]
            )
        return "Cuda compilation tools, release 12.4, V12.4.131"

    monkeypatch.setattr("rlpe.hardware._run_capture", fake_run)
    monkeypatch.setattr("rlpe.hardware._total_memory_mb", lambda: 16384)
    monkeypatch.setattr("rlpe.hardware._cgroup_memory_limit_mb", lambda: 8192)
    monkeypatch.setattr("rlpe.hardware._available_cpus", lambda: 6)
    monkeypatch.setenv("RLPE_GPU_IDS", "0,2")

    profile = detect_hardware()

    assert [gpu.index for gpu in profile.gpus] == [0, 2]
    assert profile.total_memory_mb == 8192
    assert profile.memory_limit_mb == 8192
    assert profile.cuda_toolkit_version == "12.4"
    assert profile.available_cpus == 6
    assert profile.source == "nvidia-smi"
    assert commands[0] == [
        "nvidia-smi",
        # 2026-12-26 (review fix): the query also asks for the GPU UUID so
        # a CUDA_VISIBLE_DEVICES mask may select cards by UUID.
        "--query-gpu=index,name,memory.total,driver_version,uuid",
        "--format=csv,noheader,nounits",
    ]
