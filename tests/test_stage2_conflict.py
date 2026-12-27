"""Regression tests for Stage-2 image/caption conflict handling."""

from __future__ import annotations

from types import SimpleNamespace

from rlpe._pipeline.semantic_region import _stage2_override_allowed


def test_stage2_caption_override_is_off_by_default():
    config = SimpleNamespace(extra={})
    assert _stage2_override_allowed(config, 12) is False


def test_stage2_caption_override_requires_explicit_opt_in():
    config = SimpleNamespace(extra={"stage2_caption_override": True})
    assert _stage2_override_allowed(config, 12) is True
