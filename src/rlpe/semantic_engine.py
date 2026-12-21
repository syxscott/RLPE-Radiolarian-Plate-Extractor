# ruff: noqa: F401


from __future__ import annotations

import json
import logging
import math
import re
import sys
import threading
import time
import unicodedata
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from dataclasses import replace as _dc_replace
from datetime import UTC, datetime
from functools import lru_cache
from threading import Condition, RLock, get_ident
from typing import Any

from PIL import Image

from .grobid import PipelineCancelledError  # noqa: E402

# Import FallbackRecommendedError to detect when backend recommends switching
from .llm_backends import (  # noqa: E402
    _CACHE_PREFIX_MARKER,
    FallbackRecommendedError,
    LLMAuthenticationError,
    LLMRateLimitError,
    _apply_geo_whitelist,
    _json_loads_lenient,
    _normalize_panel_dict,
)
from .ocr_corrections import _normalize_ocr_chars  # noqa: E402
from .taxon import HIGHER_RANK_NAMES  # noqa: E402

# ---------------------------------------------------------------------------
# LLM error classification (Phase 4E Task 1)
# ---------------------------------------------------------------------------
#
# Before Phase 4E, the engine caught every LLM exception in one bucket
# (`except Exception`) and only logged "infer_panel failed" — operators
# had no way to distinguish an auth failure (which requires a key rotation)
# from a rate-limit (which is transient) from a timeout (which is
# load-related) from a parse error (which is a model-quality issue).
# The fix adds a typed ``except`` chain in ``_infer_text`` /
# ``_infer_vision`` that maps each stub exception class to a short
# string code stored on ``_telemetry.llm_error``:
#
#   * ``"auth"``        → 401 / 403 → key rotation
#   * ``"rate_limit"``  → 429 → back off
#   * ``"timeout"``     → call timed out → server load
#   * ``"parse"``       → JSON decode / schema violation → model quality
#   * ``"other"``       → unclassified (catch-all)
#
# ``LLMAuthenticationError`` / ``LLMRateLimitError`` live in
# ``llm_backends`` (Phase 4B M-23 introduced them as a hierarchy under
# ``LLMHTTPError``). ``TimeoutError`` is the Python built-in (covers
# socket-read timeouts). The engine-specific ``LLMSchemaError`` covers
# schema violations after a successful JSON parse so audit can tell
# the two parse-stage failure modes apart.


class LLMSchemaError(Exception):
    """LLM output failed schema validation (after a successful parse).

    Phase 4E Task 1: maps to ``_telemetry.llm_error == "parse"``.
    Distinguished from a raw JSONDecodeError so the audit can tell the
    two parse-stage failure modes apart.
    """



@dataclass(slots=True)
class CaptionPair:
    """A parsed (label-set -> species) clause from a caption."""

    labels: list[str]  # e.g. ["A", "B"] or ["3", "4"]
    species: str  # canonical Latin name
    modifier: str = ""  # "sp.", "cf.", "aff.", "?", "n. sp."
    confidence: float = 0.9  # LLM's self-assessed parse confidence
    notes: str = ""  # optional parsing notes
    raw_text: str = ""  # original caption span that produced this pair

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)



@dataclass(slots=True)
class PlateClassification:
    """LLM's view of the entire plate."""

    is_radiolarian_plate: bool = True
    image_type: str = (
        "micrograph"  # "micrograph" | "SEM" | "photomicrograph" | "diagram" | "photo" | "other"
    )
    panel_count_estimate: int | None = None
    specimen_count_estimate: int | None = None
    quality: str = "ok"  # "good" | "ok" | "poor"
    dominant_taxa: list[str] = field(default_factory=list)
    reasoning: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)



@dataclass(slots=True)
class PanelBox:
    """LLM's view of an individual panel within the plate."""

    panel_id: str
    bbox: tuple[int, int, int, int]  # (x, y, w, h) in plate pixel coordinates
    visible_label: str | None = None  # e.g. "A" if LLM sees the letter on the panel
    morphology: str = ""  # one-line morphology hint
    confidence: float = 0.85

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["bbox"] = list(self.bbox)
        return d



@dataclass(slots=True)
class PanelMatch:
    """LLM's per-panel species assignment."""

    panel_id: str
    label: str | None
    species: str | None
    confidence: float
    reasoning: str
    alternative: str | None = None
    is_radiolarian: bool = True
    # 2026-10-24 (audit): the match-panel prompt asks the model for
    # open_nomenclature_strength ("none" | "cf." | "aff." | "ex gr." |
    # "subgen." | "?") but the field was dropped at parse time — an
    # open-nomenclature determination was exported as a plain binomial.
    # Persisted onto row metadata by the stage-4 merge.
    open_nomenclature_strength: str = "none"
    raw: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)



@dataclass(slots=True)
class Critique:
    """LLM self-critique of an existing per-panel match."""

    panel_id: str
    verdict: str  # "agree" | "disagree" | "uncertain"
    suggested_species: str | None = None
    confidence: float = 0.0
    reasoning: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


logger = logging.getLogger(__name__)

from ._semantic_engine.caption_regex import (
    _BAUMGARTNER_CLAUSE_RE,
    _CAPTION_CLAUSE_RE,
    _COMPOSITE_GROUP_RE,
    _COMPOSITE_NON_SPECIES,
    _DANELIAN_CLAUSE_RE,
    _HYPHEN_BREAK_RE,
    _NOMENCLATURE_STRENGTH_BY_MODIFIER,
    _PAIRS_JSON_CACHE,
    _PAIRS_JSON_CACHE_MAX,
    _PAIRS_JSON_LOCK,
    _PAREN_DIGIT_GROUP_RE,
    _PAREN_LETTER_GROUP_RE,
    _POUILE_CLAUSE_RE,
    _caption_pairs_json_cached,
    _expand_letter_labels,
    _parse_composite_caption,
    _parse_paren_digit_caption,
    _parse_paren_letter_caption,
    _regex_expand_label_list,
    _regex_parse_caption,
    _regex_parse_caption_cached,
    caption_nomenclature_strength_for_label,
)
from ._semantic_engine.caption_text import (
    _LIGATURE_MAP,
    SECTION_TYPE_BY_FIGURE,
    _clean_llm_species,
    _normalize_caption_text,
    _redact_enrichment_caption,
)
from ._semantic_engine.coercion import (
    _LABEL_RANGE_RE,
    _coerce_bbox,
    _coerce_label,
    _expand_label_range,
    _safe_bool,
    _safe_conf,
    _safe_float,
    _safe_int,
)
from ._semantic_engine.engine_core import EngineCoreMixin
from ._semantic_engine.engine_enrichment import EngineEnrichmentMixin
from ._semantic_engine.engine_stages import EngineStagesMixin
from ._semantic_engine.engine_utils import (
    _normalize_ma_pair,
    _ThinkingFlagGate,
    _validate_ma_range,
)
from ._semantic_engine.errors import (
    _classify_llm_error,
)
from ._semantic_engine.json_utils import (
    _JSON_ARRAY_RE,
    _JSON_OBJECT_RE,
    _TELEMETRY_KEYS,
    _extract_balanced_objects,
    _safe_json_loads,
    _telemetry_subset,
)
from ._semantic_engine.prompts import (
    _CLASSIFY_PLATE_SYSTEM,
    _CRITIQUE_SYSTEM,
    _MATCH_PANEL_SYSTEM,
    _MATCH_PANEL_SYSTEM_VISUAL_ONLY,
    _PARSE_CAPTION_SYSTEM,
    _PARSE_CAPTION_SYSTEM_JA,
    _SEGMENT_PANELS_SYSTEM,
    PROMPT_REGISTRY,
    PROMPT_REGISTRY_VERSION,
    _detect_caption_lang,
    get_prompt_registry,
    get_prompt_registry_version,
)
from ._semantic_engine.species import (
    _HIGHER_RANK_NAMES,
    _norm_for_support,
    _normalize_species,
    _reject_non_taxon_pairs,
    _species_candidate_rejected,
    complete_truncated_epithet,
    epithet_supported_by_text,
    species_supported_by_text,
    stamp_epithet_attestation,
)


class SemanticEngine(EngineCoreMixin, EngineStagesMixin, EngineEnrichmentMixin):
    'LLM-Centric 5-stage engine.\n\n    Usage\n    -----\n    >>> engine = SemanticEngine(backend, config={"llm_stage_1": True, ...})\n    >>> pairs = engine.parse_caption(caption_text)\n    >>> cls = engine.classify_plate(plate_image)\n    >>> if not cls.is_radiolarian_plate:\n    ...     return []\n    >>> panels = engine.segment_panels(plate_image)\n    >>> matches = [engine.match_panel(p.image, pairs, p.visible_label) for p in panels]\n    >>> critiques = engine.critique_matches(plate_image, matches, caption_text)\n    >>> final = engine.apply_critiques(matches, critiques)\n    '
