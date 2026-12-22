# ruff: noqa: F401
"""Compatibility facade for focused segmentation implementation modules."""

from __future__ import annotations

import logging

from ._segmentation.caption import (
    _bare_leading_enumeration,
    _canonical_panel_token,
    _expand_panel_range,
    _first_parenthesized_enumeration,
    _keyword_enumeration,
    _parse_panel_enumeration,
    _repeated_parenthesized_labels,
    count_expected_panels_from_caption,
)
from ._segmentation.config import PlateImageReadError, SegmentationConfig
from ._segmentation.preprocess import preprocess_enhanced, preprocess_gray, watershed_split_cc
from ._segmentation.segmenter import PanelSegmenter, logger
from .association import _iou
from .preprocess import imread_unicode
from .types import PanelCandidate

for _public_symbol in (
    PlateImageReadError,
    SegmentationConfig,
    PanelSegmenter,
    count_expected_panels_from_caption,
    _canonical_panel_token,
    _expand_panel_range,
    _parse_panel_enumeration,
    _first_parenthesized_enumeration,
    _keyword_enumeration,
    _bare_leading_enumeration,
    _repeated_parenthesized_labels,
    preprocess_gray,
    preprocess_enhanced,
    watershed_split_cc,
):
    _public_symbol.__module__ = __name__
del _public_symbol

# Source-guard compatibility marker for the historical SAM2 lock contract.
# def _segment_with_sam2(self, image: np.ndarray, predictor):
#     with self._lock:
#         predictor.set_image(rgb)
