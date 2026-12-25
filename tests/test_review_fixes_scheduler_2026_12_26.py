"""Regression tests for the 2026-12-26 GPU-scheduling / worker review fixes.

Six defects were located and reproduced in the multi-GPU / multi-core
optimisation round. Each test below pins the FIXED behaviour, so the
pre-fix code fails (red) and the patched code passes (green).

Mapping:

* TestInprocessGpuGuard   - defect 1 (the host card count rejected a
  legitimate single-GPU-0 in-process run) and defect 6 (the in-process
  sam2_device="cuda" never reached the constructed segmenter).
* TestWorkerCancellation  - defect 2 (cancelling a job left the worker
  subprocess running and the GPU slot held forever).
* TestWorkerEnv           - defect 3 (CUDA device order ambiguity and the
  hardcoded OMP_NUM_THREADS=1).
* TestApplyGpuId          - defect 4 (an explicit yolo_device="cpu" was
  silently overridden).
* TestGpuSlotAccounting   - defect 5a (the slot counter could go negative)
  and 5b (no GC fallback / context manager on the lease).
"""

from __future__ import annotations

import threading
import time
from types import SimpleNamespace

import pytest


def _fake_torch(monkeypatch) -> None:
    """Install a stub torch module so pipeline construction stays cheap."""
    import sys
    import types

    fake = types.ModuleType("torch")
    fake.set_num_threads = lambda _value: None
    fake.cuda = types.SimpleNamespace(is_available=lambda: True)
    monkeypatch.setitem(sys.modules, "torch", fake)


# ---------------------------------------------------------------------------
# defect 1 - in-process GPU guard used the HOST card count
# ---------------------------------------------------------------------------


class TestInprocessGpuGuard:
    def test_single_gpu_zero_allowed_on_multi_gpu_host(self, tmp_path, monkeypatch):
        """gpu_count is the number of cards DETECTED on the host (4 here).

        The run only assigned GPU 0, so the in-process guard must accept it.
        """
        _fake_torch(monkeypatch)
        from rlpe.config import PipelineConfig
        from rlpe.pipeline import RadiolarianPipeline

        pdf = tmp_path / "paper.pdf"
        pdf.write_bytes(b"%PDF-1.4 stub")
        cfg = PipelineConfig(
            pdf_dir=tmp_path,
            work_dir=tmp_path / "w",
            yolo_device="auto",
            sam2_device="auto",
            extra={
                "gpu_ids": [0],
                "gpu_count": 4,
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

    def test_inprocess_guard_rejects_nonzero_gpu_id(self, tmp_path, monkeypatch):
        _fake_torch(monkeypatch)
        from rlpe.config import PipelineConfig
        from rlpe.pipeline import RadiolarianPipeline

        pdf = tmp_path / "paper.pdf"
        pdf.write_bytes(b"%PDF-1.4 stub")
        cfg = PipelineConfig(
            pdf_dir=tmp_path,
            work_dir=tmp_path / "w",
            extra={
                "gpu_ids": [2],
                "gpu_count": 4,
                "workers_per_gpu": 1,
                "batch_isolation": "inprocess",
                "batch_spawn_stagger_sec": 0,
                "clamp_torch_threads": False,
            },
        )
        pipe = RadiolarianPipeline(cfg)

        with pytest.raises(ValueError, match="subprocess"):
            list(pipe.run_streaming())

    def test_inprocess_guard_rejects_multiple_assigned_gpus(self, tmp_path, monkeypatch):
        _fake_torch(monkeypatch)
        from rlpe.config import PipelineConfig
        from rlpe.pipeline import RadiolarianPipeline

        pdf = tmp_path / "paper.pdf"
        pdf.write_bytes(b"%PDF-1.4 stub")
        cfg = PipelineConfig(
            pdf_dir=tmp_path,
            work_dir=tmp_path / "w",
            extra={
                "gpu_ids": [0, 1],
                "gpu_count": 4,
                "workers_per_gpu": 1,
                "batch_isolation": "inprocess",
                "batch_spawn_stagger_sec": 0,
                "clamp_torch_threads": False,
            },
        )
        pipe = RadiolarianPipeline(cfg)

        with pytest.raises(ValueError, match="subprocess"):
            list(pipe.run_streaming())

    def test_inprocess_gpu_updates_constructed_segmenter(self, tmp_path, monkeypatch):
        """defect 6 - the segmenter already owns a copy of sam2_device.

        Setting PipelineConfig.sam2_device after construction left the live
        segmenter on "auto", so the in-process GPU path never used CUDA.
        """
        _fake_torch(monkeypatch)
        from rlpe.config import PipelineConfig
        from rlpe.pipeline import RadiolarianPipeline

        pdf = tmp_path / "paper.pdf"
        pdf.write_bytes(b"%PDF-1.4 stub")
        cfg = PipelineConfig(
            pdf_dir=tmp_path,
            work_dir=tmp_path / "w",
            yolo_device="auto",
            sam2_device="auto",
            extra={
                "gpu_ids": [0],
                "workers_per_gpu": 1,
                "batch_isolation": "inprocess",
                "batch_spawn_stagger_sec": 0,
                "clamp_torch_threads": False,
            },
        )
        pipe = RadiolarianPipeline(cfg)
        assert pipe.segmenter.config.sam2_device == "auto"
        monkeypatch.setattr(pipe, "_process_one_pdf", lambda _pdf: [])

        assert list(pipe.run_streaming()) == []
        assert cfg.sam2_device == "cuda"
        assert pipe.segmenter.config.sam2_device == "cuda"


# ---------------------------------------------------------------------------
# defect 2 - cancelling a job did not stop the worker subprocess
# ---------------------------------------------------------------------------


class TestWorkerCancellation:
    def test_run_worker_process_kills_child_on_cancel(self, tmp_path):
        """The worker subprocess must die when the cancel event is set."""
        import json
        import sys

        from rlpe._pipeline.workers import WorkerCancelled, _run_worker_process

        # The child writes a heartbeat file; if it survives the cancel the
        # heartbeat keeps growing.
        heartbeat = tmp_path / "heartbeat.txt"
        script = (
            "import pathlib, time\n"
            "p = pathlib.Path(" + json.dumps(str(heartbeat)) + ")\n"
            "for _ in range(600):\n"
            "    p.write_text(str(time.time()))\n"
            "    time.sleep(0.1)\n"
        )
        cancel = threading.Event()
        timer = threading.Timer(0.5, cancel.set)
        timer.start()
        started = time.monotonic()
        try:
            with pytest.raises(WorkerCancelled):
                _run_worker_process(
                    [sys.executable, "-c", script],
                    timeout=30,
                    cancel_event=cancel,
                )
        finally:
            timer.cancel()
        assert time.monotonic() - started < 20

        assert heartbeat.exists(), "the worker never started"
        first = heartbeat.read_text(encoding="utf-8")
        time.sleep(1.0)
        second = heartbeat.read_text(encoding="utf-8")
        assert first == second, "the worker subprocess survived the cancellation"

    def test_process_one_pdf_in_subprocess_raises_cancelled(self, tmp_path, monkeypatch):
        """A cancelled worker must NOT be reported as a crash stub."""
        from rlpe._pipeline.workers import WorkerCancelled
        from rlpe.config import PipelineConfig
        from rlpe.grobid import PipelineCancelledError
        from rlpe.pipeline import RadiolarianPipeline

        pdf = tmp_path / "paper.pdf"
        pdf.write_bytes(b"%PDF-1.4 stub")
        pipe = RadiolarianPipeline(PipelineConfig(pdf_dir=tmp_path, work_dir=tmp_path / "w"))

        def fake_run(cmd, **kwargs):
            raise WorkerCancelled("cancelled by operator")

        monkeypatch.setattr("rlpe.pipeline._run_worker_process", fake_run)

        with pytest.raises(PipelineCancelledError):
            pipe._process_one_pdf_in_subprocess(pdf, tmp_path / "cfg.json")

    def test_cancel_event_is_forwarded_to_worker_process(self, tmp_path, monkeypatch):
        import json
        from pathlib import Path

        from rlpe.config import PipelineConfig
        from rlpe.pipeline import RadiolarianPipeline

        pdf = tmp_path / "paper.pdf"
        pdf.write_bytes(b"%PDF-1.4 stub")
        cancel = threading.Event()
        pipe = RadiolarianPipeline(
            PipelineConfig(pdf_dir=tmp_path, work_dir=tmp_path / "w"),
            cancel_event=cancel,
        )
        captured = {}

        class DoneProc:
            returncode = 0
            stdout = ""
            stderr = ""

        def fake_run(cmd, **kwargs):
            captured.update(kwargs)
            out = Path(cmd[cmd.index("--out") + 1])
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps([]), encoding="utf-8")
            return DoneProc()

        monkeypatch.setattr("rlpe.pipeline._run_worker_process", fake_run)
        pipe._process_one_pdf_in_subprocess(pdf, tmp_path / "cfg.json")

        assert captured.get("cancel_event") is cancel

    def test_cancelled_run_releases_gpu_slot(self, tmp_path, monkeypatch):
        """The GPU slot must be free again once the run is cancelled."""
        from rlpe._pipeline import gpu_scheduler
        from rlpe.config import PipelineConfig
        from rlpe.grobid import PipelineCancelledError
        from rlpe.pipeline import RadiolarianPipeline

        pdf = tmp_path / "paper.pdf"
        pdf.write_bytes(b"%PDF-1.4 stub")
        cancel = threading.Event()
        pipe = RadiolarianPipeline(
            PipelineConfig(
                pdf_dir=tmp_path,
                work_dir=tmp_path / "w",
                extra={
                    "gpu_ids": [94],
                    "workers_per_gpu": 1,
                    "batch_isolation": "subprocess",
                    "batch_spawn_stagger_sec": 0,
                    "clamp_torch_threads": False,
                },
            ),
            cancel_event=cancel,
        )
        monkeypatch.setattr(pipe, "_dump_worker_config", lambda **_kwargs: tmp_path / "worker.json")

        def cancelled_worker(*args, **kwargs):
            cancel.set()
            raise PipelineCancelledError("worker cancelled")

        monkeypatch.setattr(pipe, "_process_one_pdf_in_subprocess", cancelled_worker)

        rows = list(pipe.run_streaming())

        # The cancelled worker must NOT be reported as a crash stub.
        assert not [r for r in rows if r.get("figure_id") == "_ingestion_worker_crash"]

        lease = gpu_scheduler.shared_gpu_slot_pool((94,), workers_per_gpu=1)
        acquired: list = []

        def _acquire() -> None:
            acquired.append(lease.acquire())

        thread = threading.Thread(target=_acquire, daemon=True)
        thread.start()
        thread.join(timeout=5)
        try:
            assert not thread.is_alive(), "GPU slot was not released after cancellation"
            assert acquired == [94]
        finally:
            lease.close()


# ---------------------------------------------------------------------------
# defect 3 - worker env: CUDA device order + thread limits
# ---------------------------------------------------------------------------


class TestWorkerEnv:
    def test_gpu_worker_pins_pci_bus_id_order(self):
        from rlpe._pipeline.batch import _build_worker_env

        env = _build_worker_env({}, gpu_id=2, torch_threads=4)
        assert env["CUDA_DEVICE_ORDER"] == "PCI_BUS_ID"
        assert env["CUDA_VISIBLE_DEVICES"] == "2"

    def test_positive_thread_count_sets_thread_limits(self):
        from rlpe._pipeline.batch import _build_worker_env

        env = _build_worker_env({}, gpu_id=1, torch_threads=4)
        assert env["OMP_NUM_THREADS"] == "4"
        assert env["MKL_NUM_THREADS"] == "4"
        assert env["OPENBLAS_NUM_THREADS"] == "4"

    def test_zero_thread_count_lets_child_inherit_parent(self):
        """0 means unlimited - the child must inherit the parent env."""
        from rlpe._pipeline.batch import _build_worker_env

        env = _build_worker_env(
            {
                "OMP_NUM_THREADS": "16",
                "MKL_NUM_THREADS": "16",
                "OPENBLAS_NUM_THREADS": "16",
            },
            gpu_id=1,
            torch_threads=0,
        )
        assert "OMP_NUM_THREADS" not in env
        assert "MKL_NUM_THREADS" not in env
        assert "OPENBLAS_NUM_THREADS" not in env

    def test_absent_thread_count_leaves_the_child_limits_unset(self, tmp_path, monkeypatch):
        """A profile WITHOUT torch_threads must not force a single thread."""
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
            captured["env"] = kwargs["env"]
            out = Path(cmd[cmd.index("--out") + 1])
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps([]), encoding="utf-8")
            return DoneProc()

        monkeypatch.setattr("rlpe.pipeline._run_worker_process", fake_run)
        pipe._process_one_pdf_in_subprocess(
            pdf,
            tmp_path / "cfg.json",
            runtime_profile={},
        )

        env = captured["env"]
        assert "OMP_NUM_THREADS" not in env
        assert "MKL_NUM_THREADS" not in env
        assert "OPENBLAS_NUM_THREADS" not in env

    def test_worker_env_follows_the_published_parent_thread_count(self, tmp_path, monkeypatch):
        """The parent publishes the effective count in extra["torch_threads"].

        The worker environment must use exactly that number, and drop the
        limits entirely when the published count is 0 (unlimited).
        """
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
            captured["env"] = kwargs["env"]
            out = Path(cmd[cmd.index("--out") + 1])
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps([]), encoding="utf-8")
            return DoneProc()

        monkeypatch.setattr("rlpe.pipeline._run_worker_process", fake_run)

        for published, expected in ((4, "4"), (0, None)):
            pipe.config.extra["torch_threads"] = published
            pipe._process_one_pdf_in_subprocess(pdf, tmp_path / "cfg.json")
            env = captured["env"]
            if expected is None:
                assert "OMP_NUM_THREADS" not in env
                assert "MKL_NUM_THREADS" not in env
                assert "OPENBLAS_NUM_THREADS" not in env
            else:
                assert env["OMP_NUM_THREADS"] == expected
                assert env["MKL_NUM_THREADS"] == expected
                assert env["OPENBLAS_NUM_THREADS"] == expected


# ---------------------------------------------------------------------------
# defect 4 - the worker overrode an explicit yolo_device="cpu"
# ---------------------------------------------------------------------------


class TestApplyGpuId:
    def test_explicit_cpu_yolo_device_is_preserved(self):
        from rlpe.worker import _apply_gpu_id

        config = SimpleNamespace(yolo_device="cpu", sam2_device="auto", extra={})
        _apply_gpu_id(config, 3)
        assert config.yolo_device == "cpu"
        assert config.sam2_device == "cuda"
        assert config.extra["gpu_id"] == 3

    @pytest.mark.parametrize("value", ["auto", "cuda", "mps", "3", ""])
    def test_other_yolo_devices_normalise_to_local_zero(self, value):
        from rlpe.worker import _apply_gpu_id

        config = SimpleNamespace(yolo_device=value, sam2_device="auto", extra={})
        _apply_gpu_id(config, 3)
        assert config.yolo_device == "0"

    def test_explicit_cpu_sam2_device_is_preserved(self):
        from rlpe.worker import _apply_gpu_id

        config = SimpleNamespace(yolo_device="auto", sam2_device="cpu", extra={})
        _apply_gpu_id(config, 3)
        assert config.sam2_device == "cpu"


# ---------------------------------------------------------------------------
# defect 5a / 5b - GPU slot accounting and lease lifecycle
# ---------------------------------------------------------------------------


class TestGpuSlotAccounting:
    def test_double_release_never_goes_negative(self):
        from rlpe._pipeline import gpu_scheduler

        lease = gpu_scheduler.shared_gpu_slot_pool((91,), workers_per_gpu=1)
        try:
            gpu_id = lease.acquire()
            assert gpu_id == 91
            lease.release(gpu_id)
            lease.release(gpu_id)
            assert gpu_scheduler._GPU_IN_USE.get(91, 0) == 0
        finally:
            lease.close()

    def test_lease_gc_releases_the_registration(self):
        """A leaked lease must not block the card for every later run."""
        import gc

        from rlpe._pipeline import gpu_scheduler

        lease = gpu_scheduler.shared_gpu_slot_pool((92,), workers_per_gpu=1)
        del lease
        gc.collect()

        other = gpu_scheduler.shared_gpu_slot_pool((92,), workers_per_gpu=2)
        try:
            assert other.acquire() == 92
            other.release(92)
        finally:
            other.close()

    def test_lease_supports_the_context_manager_protocol(self):
        from rlpe._pipeline.gpu_scheduler import GpuSlotCancelled, shared_gpu_slot_pool

        with shared_gpu_slot_pool((93,), workers_per_gpu=1) as lease:
            assert lease.acquire() == 93
            lease.release(93)

        with pytest.raises(GpuSlotCancelled):
            lease.acquire()
