import sys
import types
from unittest.mock import MagicMock, patch

import pytest

from rlpe._segmentation.config import SegmentationConfig
from rlpe._segmentation.segmenter import PanelSegmenter
from rlpe.config import PipelineConfig
from rlpe.worker import _apply_gpu_id


def _install_fake_sam2(monkeypatch):
    sam2 = types.ModuleType("sam2")
    sam2.__path__ = []
    build_module = types.ModuleType("sam2.build_sam")
    build_module.build_sam2 = MagicMock()
    predictor_module = types.ModuleType("sam2.sam2_image_predictor")
    predictor_module.SAM2ImagePredictor = MagicMock()
    monkeypatch.setitem(sys.modules, "sam2", sam2)
    monkeypatch.setitem(sys.modules, "sam2.build_sam", build_module)
    monkeypatch.setitem(sys.modules, "sam2.sam2_image_predictor", predictor_module)
    return build_module.build_sam2


def test_segmentation_config_preserves_legacy_positional_arguments():
    cfg = SegmentationConfig(1000, 0.9, False, 4, 12, 8, 0.6)

    assert cfg.grid_size == 4
    assert cfg.max_point_prompts == 12
    assert cfg.max_box_prompts == 8
    assert cfg.dedup_iou_threshold == 0.6
    assert cfg.sam2_device == "auto"


def test_sam2_explicit_cpu_device(monkeypatch):
    build = _install_fake_sam2(monkeypatch)
    seg = PanelSegmenter(config=SegmentationConfig(use_sam2=True, sam2_device="cpu"))
    seg._lazy_init_sam2()
    assert build.call_args.kwargs["device"] == "cpu"


def test_sam2_auto_uses_cuda_when_available(monkeypatch):
    build = _install_fake_sam2(monkeypatch)
    fake_torch = types.ModuleType("torch")
    fake_torch.cuda = types.SimpleNamespace(is_available=lambda: True)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    seg = PanelSegmenter(config=SegmentationConfig(use_sam2=True, sam2_device="auto"))
    seg._lazy_init_sam2()
    assert build.call_args.kwargs["device"] == "cuda"


def test_sam2_explicit_cuda_device_wins_over_auto_detection(monkeypatch):
    build = _install_fake_sam2(monkeypatch)
    fake_torch = types.ModuleType("torch")
    fake_torch.cuda = types.SimpleNamespace(is_available=lambda: False)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    seg = PanelSegmenter(config=SegmentationConfig(use_sam2=True, sam2_device="cuda"))
    seg._lazy_init_sam2()
    assert build.call_args.kwargs["device"] == "cuda"


def test_sam2_auto_uses_cpu_when_cuda_unavailable(monkeypatch):
    build = _install_fake_sam2(monkeypatch)
    fake_torch = types.ModuleType("torch")
    fake_torch.cuda = types.SimpleNamespace(is_available=lambda: False)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    seg = PanelSegmenter(config=SegmentationConfig(use_sam2=True, sam2_device="auto"))
    seg._lazy_init_sam2()
    assert build.call_args.kwargs["device"] == "cpu"


def test_sam2_auto_uses_cpu_when_cuda_detection_raises(monkeypatch):
    build = _install_fake_sam2(monkeypatch)
    fake_torch = types.ModuleType("torch")
    fake_torch.cuda = types.SimpleNamespace(
        is_available=MagicMock(side_effect=RuntimeError("CUDA driver unavailable"))
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    seg = PanelSegmenter(config=SegmentationConfig(use_sam2=True, sam2_device="auto"))
    seg._lazy_init_sam2()
    assert build.call_args.kwargs["device"] == "cpu"


def test_sam2_auto_uses_cpu_when_torch_import_fails(monkeypatch):
    build = _install_fake_sam2(monkeypatch)
    monkeypatch.setitem(sys.modules, "torch", None)
    seg = PanelSegmenter(config=SegmentationConfig(use_sam2=True, sam2_device="auto"))
    seg._lazy_init_sam2()
    assert build.call_args.kwargs["device"] == "cpu"


def test_runtime_forwards_sam2_device_to_segmenter(tmp_path):
    from rlpe.config import PipelineConfig
    from rlpe.pipeline import RadiolarianPipeline

    cfg = PipelineConfig(pdf_dir=tmp_path, work_dir=tmp_path / "work", sam2_device="cpu")
    cfg.extra["clamp_torch_threads"] = False
    with (
        patch("rlpe.pipeline.GrobidClient"),
        patch("rlpe.pipeline.OCRBackend"),
        patch("rlpe.pipeline.TaxonRecognizer"),
        patch("rlpe.pipeline.PanelSegmenter") as segmenter_cls,
        patch.object(RadiolarianPipeline, "_try_init_gemma"),
    ):
        RadiolarianPipeline(cfg)

    seg_config = segmenter_cls.call_args.kwargs["config"]
    assert seg_config.sam2_device == "cpu"


def test_worker_gpu_id_normalizes_devices(tmp_path):
    cfg = PipelineConfig(pdf_dir=tmp_path, work_dir=tmp_path / "work")
    _apply_gpu_id(cfg, 2)
    assert cfg.yolo_device == "0"
    assert cfg.sam2_device == "cuda"
    assert cfg.extra["gpu_id"] == 2


def test_worker_gpu_id_preserves_explicit_sam2_cpu(tmp_path):
    cfg = PipelineConfig(pdf_dir=tmp_path, work_dir=tmp_path / "work", sam2_device="cpu")
    _apply_gpu_id(cfg, 2)
    assert cfg.yolo_device == "0"
    assert cfg.sam2_device == "cpu"
    assert cfg.extra["gpu_id"] == 2


def test_segmentation_config_rejects_invalid_sam2_device():
    with pytest.raises(ValueError, match="sam2_device must be auto, cpu, or cuda"):
        SegmentationConfig(sam2_device="gpu")
