"""Regression tests for the 2026-12-26 runtime thread-resolution review fixes.

Three defects in ``rlpe/_pipeline/runtime_init.py`` are covered here:

1. The effective torch thread count resolved during init was never written
   back to ``config.extra``, so the subprocess batch workers
   (``batch._build_worker_env``) fell back to their hard-coded default of
   1 thread while the parent process ran with N threads.
2. Applying the torch thread limit was completely silent - no INFO on
   success and no WARNING on failure - so operators could not tell from the
   log whether the multi-core optimisation was actually in effect.
3. ``int(...)`` on the configured thread counts ran outside the ``try``
   block, so a non-numeric ``extra`` value (``"torch_threads": "four"``)
   crashed the pipeline during init.
"""

from __future__ import annotations

import sys
from unittest.mock import patch

from rlpe.config import PipelineConfig


def _cfg(tmp_path, extra):
    """Build a pipeline config carrying the given ``extra`` overrides."""
    return PipelineConfig(
        pdf_dir=tmp_path,
        work_dir=tmp_path / "w",
        hardware_profile="off",
        extra=extra,
    )


def _thread_info_calls(mock):
    """INFO calls that talk about the torch thread limit."""
    calls = []
    for call in mock.call_args_list:
        message = str(call.args[0]).lower()
        if "torch" in message and "threads" in message:
            calls.append(call)
    return calls


# --- defect 1: the resolved thread count must reach config.extra ----------


def test_runtime_writes_legacy_clamp_value_back_into_extra(tmp_path):
    """A clamp-derived count was applied locally but never published."""
    cfg = _cfg(tmp_path, {"clamp_torch_threads": 4})
    with patch("torch.set_num_threads") as setter:
        from rlpe.pipeline import RadiolarianPipeline

        RadiolarianPipeline(cfg)
    setter.assert_called_once_with(4)
    assert cfg.extra["torch_threads"] == 4


def test_runtime_writes_default_legacy_clamp_back_into_extra(tmp_path):
    """The default clamp (1 thread) must be published too."""
    cfg = _cfg(tmp_path, {})
    with patch("torch.set_num_threads") as setter:
        from rlpe.pipeline import RadiolarianPipeline

        RadiolarianPipeline(cfg)
    setter.assert_called_once_with(1)
    assert cfg.extra["torch_threads"] == 1


def test_runtime_writes_zero_when_legacy_clamp_is_disabled(tmp_path):
    """A disabled clamp means "unlimited" and is published as 0."""
    cfg = _cfg(tmp_path, {"clamp_torch_threads": False})
    with patch("torch.set_num_threads") as setter:
        from rlpe.pipeline import RadiolarianPipeline

        RadiolarianPipeline(cfg)
    setter.assert_not_called()
    assert cfg.extra["torch_threads"] == 0


def test_runtime_keeps_explicit_zero_torch_threads(tmp_path):
    """Guard: an explicit 0 means unlimited - no setter, no legacy clamp."""
    cfg = _cfg(tmp_path, {"torch_threads": 0})
    with patch("torch.set_num_threads") as setter:
        from rlpe.pipeline import RadiolarianPipeline

        RadiolarianPipeline(cfg)
    setter.assert_not_called()
    assert cfg.extra["torch_threads"] == 0


def test_runtime_writes_explicit_cv2_threads_back_into_extra(tmp_path):
    cfg = _cfg(tmp_path, {"torch_threads": 3, "cv2_threads": 2})
    with patch("torch.set_num_threads"), patch("cv2.setNumThreads") as cv2_setter:
        from rlpe.pipeline import RadiolarianPipeline

        RadiolarianPipeline(cfg)
    cv2_setter.assert_called_once_with(2)
    assert cfg.extra["cv2_threads"] == 2
    assert cfg.extra["torch_threads"] == 3


def test_runtime_does_not_invent_a_cv2_threads_key(tmp_path):
    """An unset cv2 limit keeps its "not configured" meaning."""
    cfg = _cfg(tmp_path, {})
    with patch("torch.set_num_threads"), patch("cv2.setNumThreads"):
        from rlpe.pipeline import RadiolarianPipeline

        RadiolarianPipeline(cfg)
    assert "cv2_threads" not in cfg.extra


def test_runtime_write_back_matches_hardware_profile_resolution(tmp_path):
    """A profile-resolved count must survive the write-back unchanged."""
    from rlpe.hardware import apply_hardware_profile

    cfg = _cfg(tmp_path, {})
    apply_hardware_profile(cfg, mode="cpu", torch_threads=6, cv2_threads=3)
    assert cfg.extra["torch_threads"] == 6
    with patch("torch.set_num_threads") as setter, patch("cv2.setNumThreads"):
        from rlpe.pipeline import RadiolarianPipeline

        RadiolarianPipeline(cfg)
    setter.assert_called_once_with(6)
    assert cfg.extra["torch_threads"] == 6
    assert cfg.extra["cv2_threads"] == 3


def test_worker_env_inherits_resolved_torch_threads(tmp_path):
    """End-to-end: the subprocess worker must not fall back to 1 thread."""
    from rlpe._pipeline.batch import _build_worker_env

    cfg = _cfg(tmp_path, {"clamp_torch_threads": 4})
    with patch("torch.set_num_threads"):
        from rlpe.pipeline import RadiolarianPipeline

        RadiolarianPipeline(cfg)
    env = _build_worker_env(
        {},
        gpu_id=None,
        torch_threads=int(cfg.extra.get("torch_threads", 1)),
    )
    assert env["OMP_NUM_THREADS"] == "4"
    assert env["MKL_NUM_THREADS"] == "4"
    assert env["OPENBLAS_NUM_THREADS"] == "4"


# --- defect 2: applying the torch limit must be observable ----------------


def test_runtime_logs_info_with_thread_count_and_source(tmp_path):
    cfg = _cfg(tmp_path, {"torch_threads": 4})
    with (
        patch("torch.set_num_threads"),
        patch("rlpe._pipeline.runtime_init._compat.logger.info") as info,
    ):
        from rlpe.pipeline import RadiolarianPipeline

        RadiolarianPipeline(cfg)
    calls = _thread_info_calls(info)
    assert calls, "expected an INFO log about the torch thread limit"
    assert calls[0].args[1] == 4
    assert "resolved" in str(calls[0].args[2]).lower()


def test_runtime_logs_info_for_legacy_clamp_source(tmp_path):
    cfg = _cfg(tmp_path, {"clamp_torch_threads": 3})
    with (
        patch("torch.set_num_threads"),
        patch("rlpe._pipeline.runtime_init._compat.logger.info") as info,
    ):
        from rlpe.pipeline import RadiolarianPipeline

        RadiolarianPipeline(cfg)
    calls = _thread_info_calls(info)
    assert calls, "expected an INFO log about the torch thread limit"
    assert calls[0].args[1] == 3
    assert "legacy" in str(calls[0].args[2]).lower()


def test_runtime_warns_when_torch_setter_fails(tmp_path):
    cfg = _cfg(tmp_path, {"torch_threads": 4})
    with (
        patch("torch.set_num_threads", side_effect=RuntimeError("setter failed")),
        patch("rlpe._pipeline.runtime_init._compat.logger.warning") as warning,
    ):
        from rlpe.pipeline import RadiolarianPipeline

        RadiolarianPipeline(cfg)
    assert any(
        "Torch thread limit not applied" in str(call) and "setter failed" in str(call)
        for call in warning.call_args_list
    )


def test_runtime_warns_when_torch_import_fails(tmp_path):
    cfg = _cfg(tmp_path, {"torch_threads": 4})
    with (
        patch.dict(sys.modules, {"torch": None}),
        patch("rlpe._pipeline.runtime_init._compat.logger.warning") as warning,
    ):
        from rlpe.pipeline import RadiolarianPipeline

        RadiolarianPipeline(cfg)
    assert any("Torch thread limit not applied" in str(call) for call in warning.call_args_list)


def test_runtime_never_sets_torch_interop_threads(tmp_path):
    """Guard: set_num_interop_threads may only be called once per process."""
    cfg = _cfg(tmp_path, {"torch_threads": 4})
    with (
        patch("torch.set_num_threads"),
        patch("torch.set_num_interop_threads") as interop,
    ):
        from rlpe.pipeline import RadiolarianPipeline

        RadiolarianPipeline(cfg)
    interop.assert_not_called()


# --- defect 3: a non-numeric thread count must not crash the pipeline -----


def test_runtime_ignores_non_numeric_torch_threads(tmp_path):
    cfg = _cfg(tmp_path, {"torch_threads": "four"})
    with (
        patch("torch.set_num_threads") as setter,
        patch("rlpe._pipeline.runtime_init._compat.logger.warning") as warning,
    ):
        from rlpe.pipeline import RadiolarianPipeline

        RadiolarianPipeline(cfg)
    assert any(
        "torch_threads" in str(call) and "four" in str(call) for call in warning.call_args_list
    )
    setter.assert_called_once_with(1)
    assert cfg.extra["torch_threads"] == 1


def test_runtime_ignores_non_numeric_cv2_threads(tmp_path):
    cfg = _cfg(tmp_path, {"cv2_threads": "auto"})
    with (
        patch("torch.set_num_threads"),
        patch("cv2.setNumThreads") as cv2_setter,
        patch("rlpe._pipeline.runtime_init._compat.logger.warning") as warning,
    ):
        from rlpe.pipeline import RadiolarianPipeline

        RadiolarianPipeline(cfg)
    assert any(
        "cv2_threads" in str(call) and "auto" in str(call) for call in warning.call_args_list
    )
    cv2_setter.assert_not_called()
    assert "cv2_threads" not in cfg.extra
