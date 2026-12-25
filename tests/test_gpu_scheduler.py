import pytest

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


def test_shared_gpu_pool_reuses_process_wide_capacity():
    from rlpe._pipeline.gpu_scheduler import shared_gpu_slot_pool

    first = shared_gpu_slot_pool((0, 1), workers_per_gpu=1)
    second = shared_gpu_slot_pool((0, 1), workers_per_gpu=1)
    assert first.pool is second.pool
    assert first.acquire() == 0
    assert second.acquire() == 1
    first.release(0)
    second.release(1)
    first.close()
    second.close()


def test_closing_lease_wakes_blocked_acquire_without_closing_shared_pool(monkeypatch):
    import threading

    from rlpe._pipeline.gpu_scheduler import GpuSlotCancelled, shared_gpu_slot_pool

    first = shared_gpu_slot_pool((23,), workers_per_gpu=1)
    second = shared_gpu_slot_pool((23,), workers_per_gpu=1)
    waiting = threading.Event()
    outcomes = []
    original_wait = first.pool._condition.wait

    def observed_wait(timeout=None):
        waiting.set()
        return original_wait(timeout)

    monkeypatch.setattr(first.pool._condition, "wait", observed_wait)

    def blocked_acquire():
        try:
            second.acquire()
        except BaseException as exc:
            outcomes.append(exc)
        else:
            outcomes.append("unexpected acquisition")

    assert first.acquire() == 23
    thread = threading.Thread(target=blocked_acquire, daemon=True)
    try:
        thread.start()
        assert waiting.wait(timeout=2)
        second.close()
        thread.join(timeout=1)

        assert not thread.is_alive()
        assert len(outcomes) == 1
        assert isinstance(outcomes[0], GpuSlotCancelled)
        assert first.pool._in_use[23] == 1
        first.release(23)
        assert first.acquire() == 23
        first.release(23)
    finally:
        second.close()
        first.close()
        thread.join(timeout=1)


def test_shared_gpu_pool_lease_close_is_idempotent():
    from rlpe._pipeline import gpu_scheduler
    from rlpe._pipeline.gpu_scheduler import GpuSlotCancelled, shared_gpu_slot_pool

    first = shared_gpu_slot_pool((22,), workers_per_gpu=1)
    second = shared_gpu_slot_pool((22,), workers_per_gpu=1)
    assert first.pool is second.pool
    try:
        first.close()
        first.close()

        assert second.acquire() == 22
        second.release(22)
        second.close()

        with pytest.raises(GpuSlotCancelled, match="closed"):
            second.acquire()
        assert (22,) not in gpu_scheduler._POOLS
        assert (22,) not in gpu_scheduler._POOL_REGISTRATIONS
        assert 22 not in gpu_scheduler._GPU_REGISTRATIONS
        assert 22 not in gpu_scheduler._GPU_CAPACITIES
        assert 22 not in gpu_scheduler._GPU_IN_USE

        third = shared_gpu_slot_pool((22,), workers_per_gpu=2)
        try:
            assert third.acquire() == 22
            third.release(22)
        finally:
            third.close()
    finally:
        first.close()
        second.close()


@pytest.mark.parametrize(
    ("initial_ids", "registered_ids"),
    [((77,), (77,)), ((77, 78), (78, 79))],
    ids=["same-pool", "overlapping-pools"],
)
def test_close_register_race_preserves_leases_and_cleans_capacity(initial_ids, registered_ids):
    import dis
    import sys
    import threading

    from rlpe._pipeline import gpu_scheduler

    initial = gpu_scheduler.shared_gpu_slot_pool(initial_ids, workers_per_gpu=1)
    initial_key = tuple(sorted(set(initial_ids)))
    registered_key = tuple(sorted(set(registered_ids)))
    paused = threading.Event()
    resume = threading.Event()
    registered = threading.Event()
    errors = []
    active_store_offsets = {
        instruction.offset
        for instruction in dis.get_instructions(GpuSlotPool.close)
        if instruction.opname == "STORE_ATTR" and instruction.argval == "_active_registrations"
    }

    # Pause close() after it has computed the decrement but before it stores
    # _active_registrations. A concurrent registration can then expose the
    # old cross-lock read/modify/write race without relying on scheduler luck.
    def trace(frame, event, arg):
        if frame.f_code is GpuSlotPool.close.__code__:
            if event == "call":
                frame.f_trace_opcodes = True
            elif event == "opcode" and frame.f_lasti in active_store_offsets:
                paused.set()
                if not resume.wait(timeout=2):
                    errors.append("close trace was not resumed")
        return trace

    def close_initial():
        sys.settrace(trace)
        try:
            initial.close()
        except BaseException as exc:
            errors.append(exc)
        finally:
            sys.settrace(None)

    closer = threading.Thread(target=close_initial, daemon=True)
    extra = None
    register_thread = None
    try:
        closer.start()
        if paused.wait(timeout=0.5):

            def register():
                nonlocal extra
                try:
                    extra = gpu_scheduler.shared_gpu_slot_pool(registered_ids, workers_per_gpu=1)
                except BaseException as exc:
                    errors.append(exc)
                finally:
                    registered.set()

            register_thread = threading.Thread(target=register, daemon=True)
            register_thread.start()
            # A correct lock discipline blocks this registration until close()
            # finishes. The old discipline lets it finish and loses the count.
            registered.wait(timeout=0.2)
            resume.set()
        else:
            closer.join(timeout=2)
            extra = gpu_scheduler.shared_gpu_slot_pool(registered_ids, workers_per_gpu=1)

        closer.join(timeout=2)
        if register_thread is not None:
            register_thread.join(timeout=2)
        assert not closer.is_alive()
        assert register_thread is None or not register_thread.is_alive()
        assert not errors
        assert extra is not None
        assert extra.pool._active_registrations == 1
        assert not extra.pool._closed
        assert gpu_scheduler._POOL_REGISTRATIONS[registered_key] == 1
        for gpu_id in registered_key:
            assert gpu_scheduler._GPU_REGISTRATIONS[gpu_id] == 1

        gpu_id = extra.acquire()
        assert gpu_id in registered_ids
        extra.release(gpu_id)
        extra.close()

        assert initial_key not in gpu_scheduler._POOLS
        assert registered_key not in gpu_scheduler._POOL_REGISTRATIONS
        for gpu_id in set(initial_ids) | set(registered_ids):
            assert gpu_id not in gpu_scheduler._GPU_REGISTRATIONS
            assert gpu_id not in gpu_scheduler._GPU_CAPACITIES
            assert gpu_id not in gpu_scheduler._GPU_IN_USE
    finally:
        resume.set()
        closer.join(timeout=2)
        if register_thread is not None:
            register_thread.join(timeout=2)
        if extra is not None:
            extra.close()
        for registry in (
            gpu_scheduler._POOLS,
            gpu_scheduler._POOL_REGISTRATIONS,
            gpu_scheduler._GPU_REGISTRATIONS,
            gpu_scheduler._GPU_CAPACITIES,
            gpu_scheduler._GPU_IN_USE,
        ):
            for key in (initial_key, registered_key, *initial_ids, *registered_ids):
                registry.pop(key, None)


def test_shared_gpu_pool_rejects_conflicting_capacity():
    import pytest

    from rlpe._pipeline.gpu_scheduler import shared_gpu_slot_pool

    first = shared_gpu_slot_pool((2,), workers_per_gpu=1)
    with pytest.raises(ValueError, match="workers_per_gpu"):
        shared_gpu_slot_pool((2,), workers_per_gpu=2)
    first.close()


def test_shared_gpu_pool_canonicalizes_gpu_order():
    from rlpe._pipeline.gpu_scheduler import shared_gpu_slot_pool

    first = shared_gpu_slot_pool((3, 4), workers_per_gpu=1)
    second = shared_gpu_slot_pool((4, 3), workers_per_gpu=1)
    assert first.pool is second.pool
    first.close()
    second.close()


def test_shared_gpu_pool_overlap_shares_physical_capacity(monkeypatch):
    import threading

    from rlpe._pipeline.gpu_scheduler import shared_gpu_slot_pool

    first = shared_gpu_slot_pool((5, 6), workers_per_gpu=1)
    second = shared_gpu_slot_pool((6, 7), workers_per_gpu=1)
    assert first.acquire() == 5
    assert first.acquire() == 6
    assert second.acquire() == 7
    acquired = []
    blocking = threading.Event()
    original_wait = second.pool._condition.wait

    def observed_wait(timeout=None):
        blocking.set()
        return original_wait(timeout)

    monkeypatch.setattr(second.pool._condition, "wait", observed_wait)

    def waiter():
        acquired.append(second.acquire())

    thread = threading.Thread(target=waiter, daemon=True)
    thread.start()
    assert blocking.wait(timeout=2)
    thread.join(timeout=0.1)
    blocked = thread.is_alive()
    first.release(6)
    thread.join(timeout=2)
    assert blocked
    assert not thread.is_alive()
    assert acquired == [6]
    first.release(5)
    second.release(7)
    second.release(6)
    first.close()
    second.close()


def test_shared_gpu_pool_rejects_conflicting_capacity_on_overlap():
    import pytest

    from rlpe._pipeline.gpu_scheduler import shared_gpu_slot_pool

    first = shared_gpu_slot_pool((8, 9), workers_per_gpu=1)
    with pytest.raises(ValueError, match="workers_per_gpu"):
        shared_gpu_slot_pool((9, 10), workers_per_gpu=2)
    first.close()


def test_shared_gpu_pool_allows_disjoint_capacities():
    from rlpe._pipeline.gpu_scheduler import shared_gpu_slot_pool

    first = shared_gpu_slot_pool((11,), workers_per_gpu=1)
    second = shared_gpu_slot_pool((12,), workers_per_gpu=2)
    first.close()
    second.close()


def test_shared_empty_pool_ignores_capacity():
    import pytest

    from rlpe._pipeline.gpu_scheduler import shared_gpu_slot_pool

    first = shared_gpu_slot_pool((), workers_per_gpu=1)
    second = shared_gpu_slot_pool((), workers_per_gpu=2)
    assert first.pool is second.pool
    assert first.acquire() is None
    with pytest.raises(ValueError, match="workers_per_gpu"):
        shared_gpu_slot_pool((), workers_per_gpu=0)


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
    pool.close()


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


def test_build_worker_env_off_preserves_legacy_cuda_visibility():
    from rlpe._pipeline.batch import _build_worker_env

    env = _build_worker_env(
        {"CUDA_VISIBLE_DEVICES": "0,1"},
        gpu_id=None,
        torch_threads=2,
        hardware_profile="off",
    )
    assert env["CUDA_VISIBLE_DEVICES"] == "0,1"


def test_build_worker_env_cpu_path_keeps_base_env():
    from rlpe._pipeline.batch import _build_worker_env

    env = _build_worker_env({"KEEP": "yes"}, gpu_id=None, torch_threads=2)
    assert env["KEEP"] == "yes"
    assert env["CUDA_VISIBLE_DEVICES"] == ""
    assert env["RLPE_HARDWARE_PROFILE"] == "cpu"
    assert env["OMP_NUM_THREADS"] == "2"


def test_subprocess_receives_physical_gpu_and_thread_env(tmp_path, monkeypatch):
    import json
    from pathlib import Path

    from rlpe.config import PipelineConfig
    from rlpe.pipeline import RadiolarianPipeline

    pdf = tmp_path / "paper.pdf"
    pdf.write_bytes(b"%PDF-1.4 stub")
    pipe = RadiolarianPipeline(PipelineConfig(pdf_dir=tmp_path, work_dir=tmp_path / "w"))
    captured = {}

    class DoneProc:
        returncode = 0
        stdout = ""
        stderr = ""

    def fake_run(cmd, **kwargs):
        captured["cmd"] = cmd
        captured["env"] = kwargs["env"]
        out = Path(cmd[cmd.index("--out") + 1])
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps([]), encoding="utf-8")
        return DoneProc()

    monkeypatch.setattr("rlpe.pipeline._run_worker_process", fake_run)
    rows = pipe._process_one_pdf_in_subprocess(
        pdf,
        tmp_path / "worker.json",
        gpu_id=2,
        runtime_profile={"torch_threads": 4},
    )

    assert rows == []
    assert captured["cmd"][-2:] == ["--gpu-id", "2"]
    assert captured["env"]["CUDA_VISIBLE_DEVICES"] == "2"
    assert captured["env"]["RLPE_GPU_ID"] == "2"
    assert captured["env"]["OMP_NUM_THREADS"] == "4"


def test_runtime_converts_gpu_slot_cancellation(tmp_path, monkeypatch):
    from rlpe._pipeline.gpu_scheduler import GpuSlotCancelled, GpuSlotPool
    from rlpe.config import PipelineConfig
    from rlpe.grobid import PipelineCancelledError
    from rlpe.pipeline import RadiolarianPipeline

    pdf = tmp_path / "paper.pdf"
    pdf.write_bytes(b"%PDF-1.4 stub")
    pipe = RadiolarianPipeline(
        PipelineConfig(
            pdf_dir=tmp_path,
            work_dir=tmp_path / "w",
            extra={
                "gpu_ids": [0],
                "workers_per_gpu": 1,
                "batch_isolation": "subprocess",
                "batch_spawn_stagger_sec": 0,
            },
        )
    )
    worker_started = False

    def fake_subprocess(*args, **kwargs):
        nonlocal worker_started
        worker_started = True
        return []

    def cancelled_acquire(self, cancel_event=None, *, close_event=None):
        raise GpuSlotCancelled("cancelled while waiting for GPU slot")

    monkeypatch.setattr(pipe, "_process_one_pdf_in_subprocess", fake_subprocess)
    monkeypatch.setattr(GpuSlotPool, "acquire", cancelled_acquire)

    with pytest.raises(PipelineCancelledError, match="cancelled while waiting for GPU slot"):
        list(pipe.run_streaming())
    assert worker_started is False


def test_worker_gpu_id_normalizes_to_masked_local_zero(tmp_path, monkeypatch, caplog):
    from types import SimpleNamespace

    import rlpe.config_io as config_io
    import rlpe.llm_usage as llm_usage
    import rlpe.pipeline as pipeline
    from rlpe.worker import main

    config = SimpleNamespace(yolo_device="3", sam2_device="cuda", extra={})
    captured = {}
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2")
    caplog.set_level("INFO", logger="rlpe.worker")

    class FakePipeline:
        gemma_runtime = None
        semantic_engine = None
        _paper_range_charts = {}
        _paper_knowledge_graphs = {}

        def __init__(self, loaded_config):
            captured["config"] = loaded_config

        def _process_one_pdf(self, pdf_path):
            return []

    monkeypatch.setattr(config_io, "load_worker_config", lambda path: config)
    monkeypatch.setattr(pipeline, "RadiolarianPipeline", FakePipeline)
    monkeypatch.setattr(llm_usage, "collect_llm_usage", lambda backend: None)
    monkeypatch.setattr(llm_usage, "merge_llm_usage", lambda summaries: None)
    config_path = tmp_path / "worker.json"
    config_path.write_text("{}", encoding="utf-8")
    pdf = tmp_path / "paper.pdf"
    pdf.write_bytes(b"%PDF-1.4 stub")
    out = tmp_path / "rows.json"

    assert (
        main(
            [
                "--config",
                str(config_path),
                "--pdf",
                str(pdf),
                "--out",
                str(out),
                "--gpu-id",
                "2",
            ]
        )
        == 0
    )
    assert config.yolo_device == "0"
    assert config.sam2_device == "cuda"
    assert config.extra["gpu_id"] == 2
    assert any(
        "worker placement: physical_gpu_id=2 CUDA_VISIBLE_DEVICES='2'" in record.getMessage()
        for record in caplog.records
    )


@pytest.mark.parametrize("gpu_ids", [[], [0]], ids=["cpu-subprocess", "gpu-subprocess"])
def test_run_streaming_subprocess_with_and_without_gpu(tmp_path, monkeypatch, gpu_ids):
    import json
    from pathlib import Path
    from unittest import mock

    from rlpe.config import PipelineConfig
    from rlpe.pipeline import RadiolarianPipeline

    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    pdf = tmp_path / "paper.pdf"
    pdf.write_bytes(b"%PDF-1.4 stub")
    pipe = RadiolarianPipeline(
        PipelineConfig(
            pdf_dir=tmp_path,
            work_dir=tmp_path / "w",
            extra={
                "gpu_ids": gpu_ids,
                "workers_per_gpu": 1,
                "torch_threads": 2,
                "batch_isolation": "subprocess",
                "batch_spawn_stagger_sec": 0,
            },
        )
    )
    worker_config_path = tmp_path / "worker.json"
    dump_mock = mock.Mock(return_value=worker_config_path)
    worker_mock = mock.Mock(wraps=pipe._process_one_pdf_in_subprocess)
    monkeypatch.setattr(pipe, "_dump_worker_config", dump_mock)
    monkeypatch.setattr(pipe, "_process_one_pdf_in_subprocess", worker_mock)
    captured = {}

    class DoneProc:
        returncode = 0
        stdout = ""
        stderr = ""

    def fake_run(cmd, **kwargs):
        captured["cmd"] = cmd
        captured["env"] = kwargs["env"]
        out = Path(cmd[cmd.index("--out") + 1])
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps([]), encoding="utf-8")
        return DoneProc()

    run_mock = mock.Mock(side_effect=fake_run)
    monkeypatch.setattr("rlpe.pipeline._run_worker_process", run_mock)

    assert list(pipe.run_streaming()) == []
    dump_mock.assert_called_once_with(effective_workers=pipe.config.num_workers)
    worker_mock.assert_called_once()
    run_mock.assert_called_once()
    assert worker_mock.call_args.kwargs["gpu_id"] == (0 if gpu_ids else None)
    if gpu_ids:
        assert captured["cmd"][-2:] == ["--gpu-id", "0"]
        assert captured["env"]["CUDA_VISIBLE_DEVICES"] == "0"
    else:
        assert "--gpu-id" not in captured["cmd"]
        assert captured["env"]["CUDA_VISIBLE_DEVICES"] == ""


def test_closed_gpu_pool_rejects_new_acquisitions():
    from rlpe._pipeline.gpu_scheduler import GpuSlotCancelled, shared_gpu_slot_pool

    pool = shared_gpu_slot_pool((21,), workers_per_gpu=1)
    pool.close()
    with pytest.raises(GpuSlotCancelled, match="closed"):
        pool.acquire()


def test_shared_gpu_pool_sequential_capacities_release_registration():
    from rlpe._pipeline.gpu_scheduler import shared_gpu_slot_pool

    first = shared_gpu_slot_pool((20,), workers_per_gpu=2)
    first.close()

    second = shared_gpu_slot_pool((20,), workers_per_gpu=1)
    assert second.acquire() == 20
    second.release(20)
    second.close()


def test_overlapping_pools_retain_capacity_until_all_registrations_close():
    from rlpe._pipeline.gpu_scheduler import shared_gpu_slot_pool

    first = shared_gpu_slot_pool((30, 31), workers_per_gpu=1)
    second = shared_gpu_slot_pool((31, 32), workers_per_gpu=1)
    first.close()

    with pytest.raises(ValueError, match="workers_per_gpu"):
        shared_gpu_slot_pool((31,), workers_per_gpu=2)

    second.close()
    third = shared_gpu_slot_pool((31,), workers_per_gpu=2)
    third.close()


def test_single_gpu_zero_allows_inprocess_and_normalizes_devices(tmp_path, monkeypatch):
    import sys
    import types

    from rlpe.config import PipelineConfig
    from rlpe.pipeline import RadiolarianPipeline

    fake_torch = types.ModuleType("torch")
    fake_torch.set_num_threads = lambda _value: None
    fake_torch.cuda = types.SimpleNamespace(is_available=lambda: True)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    pdf = tmp_path / "paper.pdf"
    pdf.write_bytes(b"%PDF-1.4 stub")
    cfg = PipelineConfig(
        pdf_dir=tmp_path,
        work_dir=tmp_path / "w",
        yolo_device="auto",
        sam2_device="auto",
        extra={
            "gpu_ids": [0],
            "gpu_count": 1,
            "workers_per_gpu": 1,
            "batch_isolation": "inprocess",
            "batch_spawn_stagger_sec": 0,
            "clamp_torch_threads": False,
        },
    )
    pipe = RadiolarianPipeline(cfg)
    monkeypatch.setattr(pipe, "_process_one_pdf", lambda _pdf: [])

    assert list(pipe.run_streaming()) == []
    assert cfg.yolo_device == "0"
    assert cfg.sam2_device == "cuda"


def test_multi_gpu_inprocess_is_rejected_before_registration(tmp_path, monkeypatch):
    import sys
    import types

    from rlpe._pipeline.gpu_scheduler import shared_gpu_slot_pool
    from rlpe.config import PipelineConfig
    from rlpe.pipeline import RadiolarianPipeline

    fake_torch = types.ModuleType("torch")
    fake_torch.set_num_threads = lambda _value: None
    fake_torch.cuda = types.SimpleNamespace(is_available=lambda: True)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    pdf = tmp_path / "paper.pdf"
    pdf.write_bytes(b"%PDF-1.4 stub")
    pipe = RadiolarianPipeline(
        PipelineConfig(
            pdf_dir=tmp_path,
            work_dir=tmp_path / "w",
            extra={
                "gpu_ids": [0, 1],
                "gpu_count": 2,
                "workers_per_gpu": 1,
                "batch_isolation": "inprocess",
                "batch_spawn_stagger_sec": 0,
                "clamp_torch_threads": False,
            },
        )
    )

    with pytest.raises(ValueError, match="subprocess"):
        list(pipe.run_streaming())

    pool = shared_gpu_slot_pool((0,), workers_per_gpu=1)
    assert pool.acquire() == 0
    pool.release(0)
    pool.close()


def test_run_failure_releases_gpu_slot_and_registration(tmp_path, monkeypatch):
    import sys
    import types
    from unittest.mock import Mock

    from rlpe._pipeline.gpu_scheduler import shared_gpu_slot_pool
    from rlpe.config import PipelineConfig
    from rlpe.pipeline import RadiolarianPipeline

    fake_torch = types.ModuleType("torch")
    fake_torch.set_num_threads = lambda _value: None
    fake_torch.cuda = types.SimpleNamespace(is_available=lambda: True)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    pdf = tmp_path / "paper.pdf"
    pdf.write_bytes(b"%PDF-1.4 stub")
    pipe = RadiolarianPipeline(
        PipelineConfig(
            pdf_dir=tmp_path,
            work_dir=tmp_path / "w",
            extra={
                "gpu_ids": [40],
                "workers_per_gpu": 2,
                "batch_isolation": "subprocess",
                "batch_spawn_stagger_sec": 0,
                "clamp_torch_threads": False,
            },
        )
    )
    monkeypatch.setattr(pipe, "_dump_worker_config", Mock(return_value=tmp_path / "worker.json"))

    def fail_worker(*args, **kwargs):
        raise RuntimeError("worker crashed")

    monkeypatch.setattr(pipe, "_process_one_pdf_in_subprocess", fail_worker)

    assert list(pipe.run_streaming()) == []
    later = shared_gpu_slot_pool((40,), workers_per_gpu=1)
    assert later.acquire() == 40
    later.release(40)
    later.close()


def test_legacy_deploy_unit_forces_cpu_single_process():
    from pathlib import Path

    script = Path(__file__).resolve().parents[1] / "bin" / "deploy_ubuntu.sh"
    text = script.read_text(encoding="utf-8")
    legacy = text.split("cat > /etc/systemd/system/rlpe.service << 'UNIT'", 1)[1].split("UNIT", 1)[
        0
    ]
    assert 'Environment="RLPE_HARDWARE_PROFILE=cpu"' in legacy
    assert "--workers 1" in legacy
    assert "--workers 2" not in legacy
