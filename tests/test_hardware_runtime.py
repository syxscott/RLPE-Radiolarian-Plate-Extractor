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
