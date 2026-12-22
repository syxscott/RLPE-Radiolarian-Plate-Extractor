# ruff: noqa: F401
"""
Compatibility facade for focused association modules.

Implementation lives in ``rlpe._association``; moved functions resolve patched
symbols through ``rlpe._association._compat`` so existing monkeypatch targets on
``rlpe.association`` keep working.
"""

from __future__ import annotations

import functools
import logging
import re
from dataclasses import dataclass
from typing import Any

import numpy as np

try:
    import torch
    import torch.nn as nn
except Exception:  # pragma: no cover
    torch = None
    nn = None

from .ocr import OCRToken
from .taxon import TaxonEntity, sanitize_species_for_writer
from .text_filters import looks_like_placeholder_caption as _looks_like_placeholder_caption
from .types import CaptionRecord, MatchResult, PanelCandidate, PaperMetadata

logger = logging.getLogger(__name__)

from ._association.caption import (
    _extract_author_initial,
    extract_panel_labels,
    extract_taxa_from_caption,
    is_placeholder_caption,
)
from ._association.constants import (
    _ASSOC_PLACEHOLDER_PREFIX_PATTERNS,
    _AUTHOR_INITIAL_RE,
    _COMPOUND_PANEL_LABEL_RE,
    _FIG_CAPTION_HEADER_RE,
    _PANEL_LETTER_RANGE_RE,
    _SINGLE_DIGITS,
    _SINGLE_UPPER,
    _SPECIES_QUAL,
    _TAXON_STOP_WORDS,
    SUBPANEL_LABEL_PATTERN,
    TAXON_CF_COMPARE_PATTERN,
    TAXON_LIKE_PATTERN,
)
from ._association.features import (
    _bipartite_assign,
    _label_features,
    _label_to_scalar,
    _panel_bbox_corners,
    _panel_features,
    _species_features,
    _token_in_panel,
)
from ._association.labels import (
    _LABEL_SHAPE_FOR_STRIP,
    _LOOKS_LIKE_LABEL,
    _PANEL_LABEL_SHAPE,
    _PANEL_METADATA_KEYS,
    _add_label_base_aliases,
    _iou,
    _label_in_pair_lookup,
    _label_sort_key,
    _normalize_panel_label,
    _panel_metadata,
    assign_panels_to_labels,
    deduplicate_panels_nms,
    is_valid_panel_label,
    label_tokens_from_ocr,
)
from ._association.matching import (
    _gate_species_candidate,
    match_panels,
)
from ._association.models import (
    MatchBundle,
    NeuralGraphMatcher,
    PanelLabelSpeciesMatcher,
)

MatchBundle.__module__ = __name__
PanelLabelSpeciesMatcher.__module__ = __name__
NeuralGraphMatcher.__module__ = __name__
