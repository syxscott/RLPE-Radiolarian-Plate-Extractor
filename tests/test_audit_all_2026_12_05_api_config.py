"""Regression coverage for config parsing fixes dated 2026-12-05."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from rlpe.config import PipelineConfig  # noqa: E402


def _config(tmp_path: Path, **overrides) -> PipelineConfig:
    kwargs = {
        "pdf_dir": tmp_path,
        "work_dir": tmp_path,
        "save_intermediate": False,
        "min_panel_score": 0.0,
    }
    kwargs.update(overrides)
    return PipelineConfig(**kwargs)


def test_empty_yolo_device_is_valid(tmp_path: Path) -> None:
    assert _config(tmp_path, yolo_device="").yolo_device == ""


@pytest.mark.parametrize(
    ("value", "expected"),
    [("false", False), ("0", False), ("no", False), ("off", False), ("true", True), ("1", True)],
)
def test_llm_stage_6_extra_string_booleans_are_parsed(
    tmp_path: Path, value: str, expected: bool
) -> None:
    cfg = _config(tmp_path, extra={"llm_stage_6": value})
    assert cfg.llm_stage_6 is expected


def test_llm_stage_6_typed_string_false_is_parsed(tmp_path: Path) -> None:
    cfg = _config(tmp_path, llm_stage_6="false")
    assert cfg.llm_stage_6 is False
