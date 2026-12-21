# ruff: noqa: F401

from __future__ import annotations

import json
import logging
import math
import os
import re
import sys
import threading
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from ._pipeline.batch import BatchMixin
from ._pipeline.bbox import (
        _bbox_read_window,
        _normalize_bbox_xywh,
        _page_from_filename,
        _sort_od_images_numerically,
        normalize_bbox,
        stage3_rescale_bbox,
)
from ._pipeline.caption import (
        _add_unmatched_llm_panels,
        _classify_paper_scope,
        _dedup_plate_figures,
        _extract_taxon_entities_from_text,
        _merge_panel_hints,
        _norm_plate_no,
        _panel_level_captions,
        _rescued_caption_is_plate_like,
        _resolve_llm_prompt_lang,
        _text_has_taxon_captions,
)
from ._pipeline.context import ContextMixin, PaperContext
from ._pipeline.detection import DetectionMixin
from ._pipeline.finalize import FinalizeMixin
from ._pipeline.geology import GeologyMixin
from ._pipeline.ingestion import IngestionMixin
from ._pipeline.io import (
        _append_figure_checkpoint,
        _figure_checkpoint_path,
        _json_safe_payload,
        _load_figure_checkpoint,
        _pdf_page_count,
        _pdf_title_fingerprint,
        _safe_write_json,
        _short_sha256_file,
)
from ._pipeline.metadata import MetadataMixin
from ._pipeline.range_chart import RangeChartMixin
from ._pipeline.review import (
        _correction_basename,
        flag_review,
        is_non_species_stub_row,
)
from ._pipeline.runtime import RuntimeMixin
from ._pipeline.semantic import SemanticMixin
from ._pipeline.services import PipelineServices
from ._pipeline.workers import (
        _drain_pool_writers,
        _effective_spawn_stagger,
        _memory_capped_workers,
        _pending_futures,
        _run_worker_process,
        _total_physical_memory_mb,
        _worker_timeout_for,
)

# --- Pre-filters for non-specimen content ----------------------------------
# ``_looks_like_placeholder_caption`` lives in ``text_filters`` so the
# evaluation harness and unit tests can import it without dragging in
# the torch/gemma/paddleocr chain pulled by the full pipeline.
from .association import (
        _TAXON_STOP_WORDS,
        _iou,
        _label_in_pair_lookup,
        _normalize_panel_label,
        is_valid_panel_label,
        match_panels,
)
from .config import PipelineConfig, data_outbound_policy_of
from .converters import match_result_from_dict
from .engine_mix import engine_mix
from .gemma_postprocess import apply_gemma_to_matches, build_gemma_backend_from_config
from .geology_extraction import (
        ages_consistent,
        build_knowledge_graph,
        extract_geology_from_sections,
        filter_links_consistent_with_anchor,
        link_species_to_geology,
)
from .grobid import GrobidClient, PipelineCancelledError, parse_paper_metadata_from_tei
from .layout import (
        choose_best_page,
        detect_figure_regions,
        detect_figure_regions_yolo,
        extract_figure_number,
        find_plate_pages,
        render_pdf_pages,
)
from .llm_backends import (
        _normalize_panel_dict,
        resolve_llm_api_key,
        resolve_llm_base_url,
        resolve_llm_model,
)
from .ocr import OCRBackend, normalize_ocr_tokens
from .paper_metadata_cleanup import looks_like_garbage_title
from .preprocess import imread_unicode, imwrite_unicode, set_decode_cache_limit_mb
from .provenance.stamp import build_provenance, config_hash, stamp_row
from .range_chart_extractor import (
        build_geology_links_for_panels,
        classify_figure_type,
        extract_range_chart,
)
from .review import compute_confidence_profile, compute_review_tier
from .review_match import correction_basename, row_matches_correction
from .scale_bar import (
        detect_scale_bar_length_px,
        extract_scale_from_caption,
        extract_scale_from_ocr_text,
        merge_scale_info,
)
from .schema_models import ProvenanceRecord
from .segmentation import (
        PanelSegmenter,
        SegmentationConfig,
        count_expected_panels_from_caption,
)
from .semantic_engine import (
        _MATCH_PANEL_SYSTEM,
        CaptionPair,
        PanelBox,
        PanelMatch,
        SemanticEngine,
        get_prompt_registry_version,
        species_supported_by_text,
)
from .taxon import TaxonRecognizer, sanitize_species_for_writer, sanitize_species_value
from .taxon_groups import NON_RADIOLARIAN_GENERA, taxon_group_for_species
from .text_filters import (
        looks_like_placeholder_caption as _looks_like_placeholder_caption,
)
from .types import (
        CaptionEntity,
        CaptionRecord,
        FigureRegion,
        MatchResult,
        PanelCandidate,
        PaperMetadata,
)
from .utils import (
        _append_jsonl,
        _exclusive_file_lock,  # noqa: F401  (re-export: tests import from here)
        ensure_dir,
        slugify,
        stable_id,
        write_json,
        write_jsonl,
)

logger = logging.getLogger(__name__)



# audit 2026-08-01 (D2): module-level lock serialising the
# "switch to local fallback backend" path. ``_switch_to_fallback_backend``
# builds a new local model runtime and reassigns it onto
# ``self.gemma_runtime`` + ``self.semantic_engine.backend``. Without a lock
# N worker threads can each catch a ``FallbackRecommendedError`` at
# once and each spin up their own copy of the model — a fast path
# to OOM on a single-GPU box. A plain ``threading.Lock`` is enough
# (the critical section is a few attribute assignments, no IO to
# block on for long).
_BACKEND_SWITCH_LOCK = threading.Lock()



# Backward-compat alias. The previous name was imported by callers
# outside this module (e.g. the audit log code), so keep it as an
# explicit alias with a deprecation note rather than renaming
# silently. New callers should use ``_short_sha256_file`` directly.
_sha256_file = _short_sha256_file  # noqa: F811  (legacy alias for backward compat)



# 2026-09-17 (2019-corpus false dedup): ResearchGate / publisher cover
# sheets ("See discussions, stats, and author profiles…", journal covers,
# "Downloaded from" banners) are IDENTICAL across unrelated papers and made
# the old first-400-chars-of-pages-1+2 hash collide — 7 distinct papers in
# the 2019 corpus were "deduplicated" into one. The fingerprint now strips
# known cover boilerplate and hashes per-page chunks from the first three
# pages, so a shared cover no longer matches.
_PDF_COVER_BOILERPLATE = (
    "see discussions stats and author profiles",
    "researchgate",
    "join for free",
    "downloaded from",
    "citation on researchgate",
    "this content has been downloaded",
)



_WORKER_TIMEOUT_BASE_SEC = 3600

_WORKER_TIMEOUT_PER_PAGE_SEC = 120

_WORKER_TIMEOUT_MAX_SEC = 14400



# 2026-09-17 (W2.1, v4 67-paper visual audit): ~20 of 67 audited papers
# (modern oceanography, genomics, methods, art history) have no
# specimen-plate structure, yet the pipeline minted rows from their charts
# and maps. Classified from title+abstract that every row already carries.
# Conservative: papers default to "paleo" unless a strong modern/methods
# signal is present AND no taxonomy signal is.
_PAPER_PALEO_SIGNALS = (
    "radiolarian",
    "radiolaria",
    "polycystin",
    "taxonom",
    "new species",
    "biostratigraph",
    "stratigraph",
    "assemblage",
    "formation",
    "siliceous",
    "chert",
)

# Weak signals alone never win, but they put papers under suspicion when
# no taxonomy signal is present.
_PAPER_NON_PALEO_SIGNALS = (
    "metabarcoding",
    "genomic",
    "genome",
    "dna",
    "satellite",
    "machine learning",
    "deep learning",
    "automated identification",
    "art design",
    "outreach",
    "google trend",
    "autoencoder",
    "phaeodaria",
    "acantharia",
)

# Strong signals: these papers are about databases / software / outreach /
# art even when the word "radiolarian" appears in the title — they have no
# specimen-plate structure regardless.
_PAPER_STRONG_NON_PALEO = (
    "art design",
    "outreach",
    "google trend",
    "database",
    "laboratory education",
    "transfer function",
    "sea surface temperature",
    "sea-surface temperature",
    # 2026-12-20 live-test fix (Zhang 2021): bare "phylogen" flagged a
    # palaeontological radiolarian paper ("... and phylogenetic analysis")
    # as non_paleo. Only molecular-phylogeny signals are decisive.
    "rdna",
    "18s rdna",
    "18s ribosomal",
    "molecular phylogen",
    "ribosomal dna",
    "dna barcod",
    "metabarcod",
)



_ROMAN_MAP = {
    "i": 1,
    "ii": 2,
    "iii": 3,
    "iv": 4,
    "v": 5,
    "vi": 6,
    "vii": 7,
    "viii": 8,
    "ix": 9,
    "x": 10,
    "xi": 11,
    "xii": 12,
}

_PANEL_LABEL_SPAN_RE = re.compile(r"\(\s*([0-9]{1,3})\s*\)|\b([0-9]{1,3})\s*[.)]\s")



# 2026-12-14 (audit pipeline_a P1-1): after a Cancel we still want to write
# matches.jsonl/manifest/run_output.json so the returned rows and the file
# agree, but only once no worker can append to matches.jsonl anymore. This
# is how long we are willing to wait for in-flight LLM calls to unwind.
_CANCEL_DRAIN_TIMEOUT = 5.0



_PLATE_NO_RE = re.compile(r"_pl([IVXivx0-9]+)")

_PLATE_HEAD_RE = re.compile(
    # A plate capture's caption head must declare what it is. Many
    # journals caption radiolarian PLATES as "Fig. 3." (Bo Xu 2019:
    # five "Fig. N. Fossil radiolarians from Sample … (1, 2) Species"
    # pages) — so Fig.-heads count too. 2026-09-17 (review): also accept
    # the "Pl. 4" abbreviation and the spelled-out "Figure 4" form.
    # What we're rejecting is a capture whose head declares NEITHER
    # (Baumgartner p009: a body page whose prose references "(Plate 4)"
    # minted a fake plate).
    # 2026-12-14 (audit pipeline_a P1-4): the paragraph above promises the
    # "Pl. 4" abbreviation, but the pattern only accepted "plate(s) 4" — a
    # capture whose OD id came from _pl04 and whose caption reads
    # "Pl. 4. Radiolarians from ..." was dropped as a fake plate and its
    # whole specimen set disappeared.
    r"^\s*(?:explanation\s+of\s+)?"
    r"(?:pl(?:ate)?s?\.?\s*[IVX0-9]+|fig(?:ure)?s?\.?\s*\d+)\b",
    re.IGNORECASE,
)



_TAXON_CAPTION_SHAPE_RE = re.compile(
    r"(?:\(\s*\d{1,3}(?:\s*[,–—-]\s*\d{1,3})*\s*\)|\b\d{1,3}\s*[).–-])\s+"
    r"[A-Z][a-z]{3,}\s+[a-z]{4,}"
)



# ``metadata.extraction_source`` values produced by the non-plate vision paths.
# Such a row describes a whole figure (a map, a stratigraphic column, a
# schematic, a range chart) and never a specimen panel.
_NON_SPECIES_SOURCES = frozenset({"geo_vision", "schematic_vision", "range_chart", "map"})

_NON_SPECIES_PANEL_PREFIXES = (
    "GEO_VISION_",
    "SCHEMATIC_",
    "RANGE_CHART",
    "_RANGE_CHART_SKIPPED",
    "MAP_CONTEXT",
)



# ---------------------------------------------------------------------------
# 2026-12-20 (live-test fix Task 11): per-figure checkpoint
# ---------------------------------------------------------------------------
# Ito 2021 took ~31 min / 175 panels in one run; when the worker crashed
# mid-paper, the retry re-ran every figure's LLM chain from scratch. Each
# completed plate figure now appends one JSON line to
# ``<work_dir>/_checkpoints/<paper_id>.figures.jsonl``
# (``{"figure_id": ..., "rows": [...]}``); a retried run replays cached
# figures and only recomputes the missing ones. The file is removed when
# the paper finishes (the .done marker is written), so a later
# deliberate re-run starts clean.
_FIGURE_CHECKPOINT_WRITE_LOCK = threading.Lock()

class RadiolarianPipeline(RuntimeMixin, BatchMixin, IngestionMixin, RangeChartMixin, DetectionMixin, ContextMixin, GeologyMixin, SemanticMixin, FinalizeMixin, MetadataMixin):

        # 2026-09-17 (speed fix D): guards the lazy-created plate-OCR token
        # cache; class-level so bare instances (tests) still serialize.
        _PLATE_OCR_CACHE_LOCK = threading.Lock()


        # ----- Round 11 post-processing -------------------------------------------------
        # ----- Round 12 post-processing -------------------------------------------------
        # Stub panel_ids that are NOT real panels — they're container rows
        # carrying paper-level context (location coordinates for maps,
        # stratigraphic ranges for range charts, ingestion errors). They
        # have done their job by the time we reach the end of
        # ``_process_one_pdf`` (cross-link / range-chart linking pass has
        # already copied their content to other rows), so we strip them.
        _STUB_PANEL_IDS = frozenset(
            {
                "MAP_CONTEXT",
                "RANGE_CHART",
                "_ingestion_od_failed",
                "_ingestion_grobid_failed",
                # 2026-09-17 (v4 audit): worker-crash stub rows must never
                # survive finalize into matches.jsonl — they previously leaked
                # into the aggregate journal as paper "rows".
                "_WORKER_CRASH",
            }
        )


        # Higher-rank / non-radiolarian genera observed shipping as species in
        # the v4 run (67-paper visual audit, 2026-09-16). Keyed by genus →
        # taxon_group label. Deliberately a SMALL curated list: classic,
        # unambiguous non-radiolarian taxa; anything ambiguous stays unmarked.
        # 2026-12-20 (D): curated companion-genus table shared with converters
        # and exporters via rlpe.taxon_groups.
        _NON_RADIOLARIAN_GENERA: dict[str, str] = dict(NON_RADIOLARIAN_GENERA)


        # ---- LLM-first extraction (new architecture) --------------------------------
        # When an LLM backend is available, try to extract ALL panel→species mappings
        # from the full figure image in a single LLM call. If this succeeds with
        # sufficient confidence, skip the classical segmentation→OCR→matching pipeline
        # entirely. This produces much higher accuracy because:
        #   - The LLM sees the full plate and understands spatial relationships
        #   - No error amplification from segmentation→OCR→matching cascade
        #   - One call per figure instead of per-panel calls for stage 4

        # A lone panel from the LLM is accepted only at/above this confidence.
        # Below it, the classical CV path may segment better (the LLM may have
        # collapsed a multi-specimen plate into one). Tuned conservatively so a
        # high-confidence single-panel micrograph is kept without retrying.
        _LLM_FIRST_SINGLE_PANEL_MIN_CONF: float = 0.75


        # Phase 61 Plan 4 (Bug 4.1): token budget for the LLM-first caption
        # prompt. The historical hard-truncate at 2000 chars dropped the
        # tail of long captions (Bandini 2011 pl09 = ~3500 chars). The
        # runtime helper ``_truncate_caption_for_llm`` honours this cap
        # when the active backend exposes a tokenizer; otherwise it falls
        # back to ``DEFAULT_MAX_CHARS`` (4000). Kept on the class so
        # tests can verify the budget is in a sensible range without
        # instantiating the pipeline.
        _LLM_FIRST_MAX_TOKENS: int = 4000


        _LLM_FIRST_SYSTEM_PROMPT = """You are an expert paleontologist specializing in radiolarian microfossils. You will see an image of a radiolarian plate (figure) from a scientific publication, along with its caption text.

    Your task: identify every distinct specimen panel (sub-figure) in this plate and determine its label (A, B, C... or 1, 2, 3... as printed on the image) and the Latin binomial species name.

    Return ONLY valid JSON (no markdown fences). The JSON must be an object with a single key "panels" whose value is an array of objects, each with:
    - "label": the panel label as printed (string, e.g. "1", "A", "14b")
    - "species": the Latin binomial name (string, e.g. "Actinomma leptodermum"), or null if unknown
    - "confidence": your confidence 0.0-1.0 in this panel-species mapping
    - "open_nomenclature_strength": one of "none", "cf.", "aff.", "ex gr.", "?" — copy the caption's qualifier for this panel (e.g. caption "Genus sp. cf. G. species" → "cf." and the species string must keep the "sp. cf." marker as printed)

    Rules:
    - Include ALL visible specimen panels, even partially visible ones
    - FIRST: use the caption text to determine species for each label
    - If the caption uses ranges like "1-4. Species name", expand to individual entries
    - SECOND: if the caption does NOT mention species for a panel, set
      ``species: null`` and confidence to a low value (<0.3). Do NOT
      guess the species from image morphology — radiolarian taxonomy
      identification requires expert reference that an LLM does not
      have. Set the panel's ``species`` field to null in this case.
    - If a panel has no identifiable label, use your best spatial inference
    - If the caption is a placeholder (auto-generated), return {"panels": []}
    - Do NOT include non-specimen elements (scale bars, maps, diagrams)
    - NEVER invent species names that don't exist in radiolarian taxonomy
    - If the caption prints an open-nomenclature marker ("sp. cf. X", "cf. X", "aff. X", "ex gr. X", "X?"), keep that marker in "species" verbatim and set "open_nomenclature_strength"; confidence must not exceed 0.55 (0.50 for ex gr.)"""
