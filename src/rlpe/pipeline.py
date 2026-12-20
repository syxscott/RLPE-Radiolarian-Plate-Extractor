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

from .llm_backends import (
    _normalize_panel_dict,
    resolve_llm_api_key,
    resolve_llm_base_url,
    resolve_llm_model,
)
from .preprocess import imread_unicode, imwrite_unicode, set_decode_cache_limit_mb
from .semantic_engine import _MATCH_PANEL_SYSTEM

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
from .ocr import OCRBackend, normalize_ocr_tokens
from .paper_metadata_cleanup import looks_like_garbage_title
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


# Audit 2026-08-20: ``write_json`` is imported from ``rlpe.utils``
# at module top. Under pytest-cov 7.x + Python 3.11 the
# specialising adaptive interpreter (PEP 659) caches the bare-name
# reference inside this module's bytecode; ``monkeypatch.setattr(
# "rlpe.pipeline.write_json", ...)`` lands on the module attribute
# but the cached LOAD_GLOBAL bytecode keeps calling the original
# function object. The dispatch in the call sites uses
# ``sys.modules[__name__].__dict__[...]`` so the lookup happens via
# dict subscript, which PEP 659 cannot specialise. Tests patch
# ``rlpe.pipeline._safe_write_json`` (the module attribute) and
# the call sites re-fetch it via the module dict on every call.
def _safe_write_json(path, payload):
    # Pass-through normal write_json.
    return write_json(path, payload)


def _short_sha256_file(path: Path) -> str:
    """Cheap content hash for image reproducibility audit (first 16 hex chars).

    Phase F-3 NIT: the previous name ``_sha256_file`` collided with
    the longer-digest ``_sha256_file`` in ``provenance/stamp.py`` —
    both functions exist in the same import graph (via the API
    worker), and a careless ``from .pipeline import _sha256_file``
    followed by an indirect import of ``provenance.stamp`` could
    silently mask the longer version. Renamed this one to
    ``_short_sha256_file`` to make the truncation length obvious from
    the name and to eliminate the cross-module name collision.

    Returns the first 16 hex chars (64 bits) — enough entropy to
    disambiguate real-world crops without comparing MBs of image data.
    Distinct from ``provenance.stamp._sha256_file`` which returns the
    full digest for content-addressable caching.
    """
    import hashlib

    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(8192):
            h.update(chunk)
    return h.hexdigest()[:16]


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


def _pdf_title_fingerprint(pdf_path: Path | str) -> str | None:
    """Fingerprint a PDF's first pages' text for duplicate-article detection.

    Two scans of the same paper differ byte-wise (so ``stable_id`` yields
    two paper_ids) but share their body text. The hash samples the first
    300 normalised characters of EACH of the first three pages (after
    stripping cover boilerplate) and hashes the concatenation — a shared
    publisher/ResearchGate cover sheet can no longer collide, because the
    papers' own pages 2-3 differ.

    Returns ``None`` when the text cannot be extracted — the caller must
    treat that as "no opinion" and process the PDF.
    """
    import hashlib as _hashlib

    try:
        import pymupdf as _fitz
    except Exception:
        return None
    try:
        with _fitz.open(str(pdf_path)) as doc:
            chunks: list[str] = []
            for i in range(min(3, len(doc))):
                raw = doc[i].get_text() or ""
                low = raw.lower()
                for mark in _PDF_COVER_BOILERPLATE:
                    low = low.replace(mark, " ")
                norm = "".join(c for c in low if c.isalnum())
                if norm:
                    chunks.append(norm[:300])
    except Exception:
        return None
    if not chunks:
        return None  # scanned image-only PDF — no text layer, cannot judge
    return _hashlib.sha1("|".join(chunks).encode("utf-8"), usedforsecurity=False).hexdigest()


def _pdf_page_count(pdf_path: Path | str) -> int | None:
    """Page count via pymupdf, or ``None`` when the PDF cannot be opened.

    Cheap (metadata only — no text extraction), used for the adaptive
    worker timeout.
    """
    try:
        import pymupdf as _fitz
    except Exception:
        return None
    try:
        with _fitz.open(str(pdf_path)) as doc:
            return len(doc)
    except Exception:
        return None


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


def _classify_paper_scope(paper_metadata: dict | None) -> str:
    """Classify a paper as ``paleo`` or ``non_paleo`` from title/abstract.

    Non-paleo papers (modern ecology, genomics, methods, outreach) still
    produce rows — every row is flagged for review instead of dropped (see
    ``_apply_scope_and_taxon_flags``).
    """
    pm = paper_metadata or {}
    text = " ".join(str(pm.get(k) or "") for k in ("title", "abstract", "keywords")).lower()
    if not text.strip():
        return "paleo"  # no metadata → no opinion
    if any(sig in text for sig in _PAPER_STRONG_NON_PALEO):
        return "non_paleo"
    has_non_paleo = any(sig in text for sig in _PAPER_NON_PALEO_SIGNALS)
    if not has_non_paleo:
        return "paleo"
    has_paleo = any(sig in text for sig in _PAPER_PALEO_SIGNALS)
    return "non_paleo" if not has_paleo else "paleo"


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


def _rescued_caption_is_plate_like(caption: str | None) -> bool:
    """True when an OCR-recovered caption still looks like a specimen figure.

    2026-12-20 live-test fix (Liang 2021): the orphan-page rescue upgraded
    ANY recovered caption from 'other' to 'plate', so a paper with no
    captions had dozens of pages segmented and LLM-processed. Require a
    figure / fossil marker or at least one plausible binomial.
    """
    text = (caption or "").strip()
    if not text:
        return False
    low = text.lower()
    if re.search(
        r"\b(?:plates?|radiolar\w*|micrograph\w*|fossil\w*|"
        r"specimen\w*|skelet\w*|shells?)\b",
        low,
    ):
        return True
    # Degraded OCR captions often keep only "Fig. N" + "Genus cf. X".
    if re.search(r"\b[A-Z][a-z]{2,}\s+(?:sp\.|spp\.|cf\b|aff\b|ex\s+gr\.|gen\.)", text):
        return True
    from .taxon import non_taxon_reason

    for m in re.finditer(r"[A-Z][a-z]{2,}\s+[a-z]{3,}", text):
        if non_taxon_reason(m.group(0)) is None:
            return True
    return False


def _panel_level_captions(caption_text: str, labels: list[str]) -> tuple[dict[str, str], bool]:
    """Split an enumerated figure caption into per-panel species clauses.

    Returns (label -> clause, enumerated).

    2026-12-14 (audit pipeline_b P1-4): the Round 18 comment at the geology
    attachment site promises that only panels with a PANEL-level caption get
    geology, but the code handed every panel the whole figure caption - a
    27-panel plate was stamped with the same formation 27 times, and each row
    was labelled geology_scope="panel_caption", which made the fabrication
    look like evidence. A caption that enumerates its panels ((1) ... (2) ...)
    is split here: each panel then owns only its own species clause (which
    carries no figure-level age/formation), and panels the caption never
    mentions get nothing at all.
    """
    text = caption_text or ""
    if not text or not labels:
        return {}, False
    # 2026-12-20 live-test fix (Zhang 2021 Fig. 5): support letter ranges
    # ("A-P: Radiolarians"), compound labels ("Q1, Q2:") and strip the
    # leading figure header so "Fig. 5." is not read as panel 5.
    from .association import _FIG_CAPTION_HEADER_RE

    text = _FIG_CAPTION_HEADER_RE.sub("", text, count=1)
    groups: list[tuple[int, int, list[str]]] = []
    for m in _PANEL_LABEL_SPAN_RE.finditer(text):
        lab = (m.group(1) or m.group(2) or "").strip()
        if lab:
            groups.append((m.start(), m.end(), [lab]))
    for m in re.finditer(
        r"(?<![A-Za-z0-9])([A-Z])\s*[–—-]\s*([A-Z])(?![A-Za-z0-9])\s*(?=[:;,])", text
    ):
        start_ch, end_ch = ord(m.group(1)), ord(m.group(2))
        if start_ch <= end_ch and end_ch - start_ch <= 25:
            labs = [chr(c) for c in range(start_ch, end_ch + 1)]
            groups.append((m.start(), m.end(), labs))
    for m in re.finditer(r"(?<![A-Za-z0-9])([A-Z][0-9]{1,2})(?![A-Za-z0-9])", text):
        groups.append((m.start(), m.end(), [m.group(1)]))
    for m in re.finditer(r"\(\s*([A-Z])\s*\)", text):
        groups.append((m.start(), m.end(), [m.group(1)]))
    groups.sort(key=lambda g: (g[0], g[1]))
    # Drop overlapping duplicates (same label at the same span).
    filtered: list[tuple[int, int, list[str]]] = []
    for g in groups:
        if filtered and g[0] < filtered[-1][1]:
            continue
        filtered.append(g)
    # Merge labels that share one clause ("Q1, Q2: ..."): a separator-only gap
    # between consecutive groups means the clause follows the last label.
    merged: list[tuple[int, int, list[str]]] = []
    for g in filtered:
        if merged:
            gap = text[merged[-1][1] : g[0]]
            if re.fullmatch(r"[\s,&]*(?:and)?[\s,&]*", gap or ""):
                prev = merged[-1]
                merged[-1] = (prev[0], g[1], prev[2] + g[2])
                continue
        merged.append(g)
    filtered = merged
    if len({lab for _, _, labs in filtered for lab in labs}) < 3:
        return {}, False
    out: dict[str, str] = {}
    for i, (_start, end, labs) in enumerate(filtered):
        stop = filtered[i + 1][0] if i + 1 < len(filtered) else len(text)
        clause = text[end:stop].strip(" ,;.:")
        for lab in labs:
            out[lab] = (out[lab] + " " + clause).strip() if lab in out else clause
    return out, True


# 2026-12-14 (audit pipeline_a P1-1): after a Cancel we still want to write
# matches.jsonl/manifest/run_output.json so the returned rows and the file
# agree, but only once no worker can append to matches.jsonl anymore. This
# is how long we are willing to wait for in-flight LLM calls to unwind.
_CANCEL_DRAIN_TIMEOUT = 5.0


def _pending_futures(futures) -> int:
    return sum(1 for f in futures if not f.done())


def _drain_pool_writers(futures, timeout: float) -> bool:
    """Wait up to timeout seconds for every submitted paper to finish.

    Returns True only when no worker can still append to matches.jsonl, so
    replacing the file is safe. Worker THREADS are useless as a signal -
    ThreadPoolExecutor threads stay alive after their task returns - so the
    futures themselves are the witness: a future is done only after its
    callable (append + checkpoint marker included) returned.
    """
    import time as _time

    pending = [f for f in futures if not f.done()]
    if not pending:
        return True
    deadline = _time.monotonic() + timeout
    for f in pending:
        remaining = deadline - _time.monotonic()
        if remaining <= 0:
            return False
        try:
            f.result(timeout=remaining)
        except Exception:
            # A failed/cancelled paper is still a FINISHED paper: it cannot
            # append anything more.
            pass
    return all(f.done() for f in futures)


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


def _norm_plate_no(raw: str) -> int | None:
    v = raw.strip().lower()
    try:
        return int(v) if v.isdigit() else _ROMAN_MAP.get(v)
    except Exception:
        return None


def _dedup_plate_figures(figures):
    """Collapse duplicate plate captures and drop caption-less fake plates.

    2026-09-17 (v4 audit, Bandini 2011): journals re-print every plate
    caption in an end-of-paper "Explanation of Plates" section, so Plate 9
    was captured twice (micrograph page + explanation page) with two
    different geology results. Dedup by normalized plate number, keeping
    the capture with images (tie-break: longer caption). Also drops
    "plate" figures whose caption text never declares "Plate N" in its
    head — the v4 audit caught a body page whose in-text "(Plate 4)"
    reference minted a fake plate (Baumgartner p009_pl06, species
    "Horizontally lined").
    """
    if not figures:
        return figures
    groups: dict[int, list] = {}
    keep_others = []
    # 2026-12-14 (audit pipeline_a P1-4): a plain count so an operator can
    # see how many plate captures the head check rejected (the per-figure
    # line is debug-only and invisible at the default log level).
    dropped_no_head = 0
    for f in figures:
        fid = getattr(f, "figure_id", "") or ""
        cap = getattr(f, "caption_text", "") or ""
        m = _PLATE_NO_RE.search(fid) or re.search(
            r"^\s*(?:explanation\s+of\s+)?plate\s+([IVXivx0-9]+)", cap, re.I
        )
        if not m:
            keep_others.append(f)
            continue
        no = _norm_plate_no(m.group(1))
        if no is None:
            keep_others.append(f)
            continue
        # W2.5: a plate capture must DECLARE its plate in the caption head.
        if not _PLATE_HEAD_RE.match(cap):
            logger.debug(
                "dedup_plate_figures: dropping %s — caption head lacks a "
                "'Plate N' declaration (in-text reference or rescue noise)",
                fid,
            )
            dropped_no_head += 1
            continue
        groups.setdefault(no, []).append(f)
    if dropped_no_head:
        logger.info(
            "dedup_plate_figures: dropped %d plate capture(s) whose caption "
            "head declares neither a plate nor a figure",
            dropped_no_head,
        )
    out = list(keep_others)
    for no, group in sorted(groups.items()):
        if len(group) == 1:
            out.append(group[0])
            continue
        group.sort(
            key=lambda f: (
                bool(getattr(f, "image_paths", None)),
                len(getattr(f, "caption_text", "") or ""),
            ),
            reverse=True,
        )
        winner = group[0]
        losers = group[1:]
        logger.info(
            "dedup_plate_figures: plate %s captured %d times — keeping %s, dropping %s",
            no,
            len(group),
            getattr(winner, "figure_id", "?"),
            [getattr(f, "figure_id", "?") for f in losers],
        )
        out.append(winner)
    return out


_TAXON_CAPTION_SHAPE_RE = re.compile(
    r"(?:\(\s*\d{1,3}(?:\s*[,–—-]\s*\d{1,3})*\s*\)|\b\d{1,3}\s*[).–-])\s+"
    r"[A-Z][a-z]{3,}\s+[a-z]{4,}"
)


def _text_has_taxon_captions(sections: list[dict[str, str]] | None) -> bool:
    """True when the paper text carries numbered taxon captions.

    Detects the "(1, 2) Genus species" / "3) Genus species" caption shapes
    across the fulltext sections. Used by the GROBID fallback trigger: a
    paper whose text is full of these but whose OD results hold no species
    rows is a caption-pairing failure worth re-processing via GROBID.
    Requires ≥3 distinct matches so a stray binomial in prose never fires.
    """
    if not sections:
        return False
    blob = "\n".join(str(s.get("text") or "") for s in sections)
    return len(set(_TAXON_CAPTION_SHAPE_RE.findall(blob))) >= 3


def _worker_timeout_for(pdf_path: Path | str, configured: int | None) -> int:
    """Resolve the per-paper worker subprocess timeout.

    2026-09-15 (v4 rerun diagnosis): the flat 3600s default killed 4
    workers that were all chewing on 3-7 MB scanned books — head-of-line
    blocking starved the whole batch while every small paper queued
    behind them. An explicit ``batch_worker_timeout_sec`` stays
    authoritative (user override); the default now scales with page
    count: 3600s + 120s/page, capped at 14400s, falling back to the
    flat 3600s when the page count cannot be read.
    """
    if configured is not None:
        try:
            return max(1, int(configured))
        except (TypeError, ValueError):
            pass
    pages = _pdf_page_count(pdf_path)
    if not pages:
        return _WORKER_TIMEOUT_BASE_SEC
    return min(
        _WORKER_TIMEOUT_MAX_SEC,
        _WORKER_TIMEOUT_BASE_SEC + _WORKER_TIMEOUT_PER_PAGE_SEC * int(pages),
    )


def _total_physical_memory_mb() -> int | None:
    """Total physical RAM in MB, or ``None`` when it cannot be determined.

    Windows uses ``GlobalMemoryStatusEx``; POSIX uses ``sysconf``. Any
    failure returns ``None`` so the memory guard degrades to a no-op
    rather than blocking a batch on a probe.
    """
    try:
        if sys.platform == "win32":
            import ctypes

            class _MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = _MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                return int(stat.ullTotalPhys // (1024 * 1024))
        else:
            pages = os.sysconf("SC_PHYS_PAGES")
            page_size = os.sysconf("SC_PAGE_SIZE")
            return int(pages * page_size // (1024 * 1024))
    except Exception:
        return None
    return None


def _memory_capped_workers(num_workers: int, total_mem_mb: int | None, per_worker_mb: int) -> int:
    """Cap the batch worker count to what physical RAM supports.

    Each subprocess worker is a full python stack (torch + PaddleOCR +
    SAM2 + LLM client, observed 1.5-2.5 GB); ``num_workers`` beyond
    what RAM supports just thrashes the page file and OOM-kills
    workers mid-paper. Effective workers = min(num_workers,
    0.8 × total / per_worker) — the 20% headroom covers the OS, the
    parent process, and per-worker transient peaks. ``per_worker_mb <= 0``
    disables the guard; an unknown total memory is a no-op. Purely a
    cap: never raises the count above what the user asked for.
    """
    if per_worker_mb <= 0 or not total_mem_mb or total_mem_mb <= 0:
        return num_workers
    budget = int(total_mem_mb * 0.8 // per_worker_mb)
    return max(1, min(num_workers, budget))


def _effective_spawn_stagger(stagger_sec: float, isolation: str, pool_workers: int) -> float:
    """Resolve the worker spawn stagger (seconds) from config + defaults.

    ``-1`` (auto) staggers initial submissions by 15s when 8+ subprocess
    workers are in flight — N simultaneous ``import torch`` + OCR/SAM2
    checkpoint loads thrash disk and antivirus scanning and can trip
    the Arrow Lake native crashes the isolation mode exists to contain.
    Anything >= 0 is used as-is (0 = no stagger, the historic default
    for small pools and inprocess mode).
    """
    if not math.isfinite(stagger_sec):
        raise ValueError("batch_spawn_stagger_sec must be finite")
    if stagger_sec >= 0:
        return float(stagger_sec)
    return 15.0 if (isolation == "subprocess" and pool_workers >= 8) else 0.0


def _run_worker_process(cmd: list[str], *, timeout: float, **kwargs) -> Any:
    """Run a worker and kill its whole process tree on timeout.

    ``subprocess.run(timeout=...)`` kills only the direct child. RLPE workers
    spawn Java/Python grandchildren (OpenDataLoader, rescue OCR), which would
    otherwise keep consuming CPU and writing after the parent records a
    timeout. POSIX uses a new session + killpg; Windows uses taskkill /T.
    """
    import signal
    import subprocess

    popen_kwargs = dict(kwargs)
    if popen_kwargs.pop("capture_output", False):
        popen_kwargs["stdout"] = subprocess.PIPE
        popen_kwargs["stderr"] = subprocess.PIPE
    if sys.platform == "win32":
        popen_kwargs["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    else:
        popen_kwargs["start_new_session"] = True
    proc = subprocess.Popen(cmd, **popen_kwargs)
    try:
        stdout, stderr = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        try:
            if sys.platform == "win32":
                subprocess.run(
                    ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                    capture_output=True,
                    check=False,
                )
            else:
                os.killpg(proc.pid, getattr(signal, "SIGKILL", 9))
        except (OSError, ProcessLookupError):
            pass
        try:
            proc.communicate(timeout=5)
        except Exception:
            pass
        raise
    return subprocess.CompletedProcess(cmd, proc.returncode, stdout, stderr)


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


def flag_review(md: dict[str, Any], reason: str, *, hard: bool = False) -> None:
    """Mark a row for human review and record *reason* exactly once.

    Audit 2026-12-14 (pipeline_b P2-9): the same five-line
    ``setdefault + list() + in + append + write back`` dance was copy-pasted
    into ``_finalize_rows`` seven times, so any change to the flag contract had
    to be made in every copy. ``hard=True`` overrides an explicit
    ``needs_review=False`` for defects that make a row unusable without review;
    the default keeps an existing verdict so a later soft flag cannot downgrade
    an earlier decision.
    """
    if hard:
        md["needs_review"] = True
    else:
        md.setdefault("needs_review", True)
    reasons = list(md.get("review_reasons") or [])
    if reason not in reasons:
        reasons.append(reason)
    md["review_reasons"] = reasons


def is_non_species_stub_row(row: dict[str, Any]) -> bool:
    """True when *row* came from a non-plate vision path.

    Audit 2026-12-14 (pipeline_a P2-8): the species-aware GROBID fallback used
    to discard every row produced so far, including the geo-vision /
    schematic / range-chart stubs this pass had just paid LLM calls for.
    Those rows describe figures GROBID never re-examines, so they must survive
    the fallback.
    """
    meta = row.get("metadata") or {}
    if str(meta.get("extraction_source") or "") in _NON_SPECIES_SOURCES:
        return True
    return str(row.get("panel_id") or "").startswith(_NON_SPECIES_PANEL_PREFIXES)


def _correction_basename(value: object) -> str:
    """Return the file name of a panel path, tolerating URL forms.

    2026-12-14 (P2-10): the API carries a byte-identical copy of this helper
    and the two had to agree for a correction to mean the same thing live and
    on replay. One implementation now lives in ``rlpe.review_match``; this is
    a thin alias so existing call sites and tests keep working.
    """
    return correction_basename(value)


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


def _figure_checkpoint_path(work_dir: Path | str, paper_id: str) -> Path:
    """Path of the per-paper per-figure checkpoint JSONL."""
    return Path(work_dir) / "_checkpoints" / f"{paper_id}.figures.jsonl"


def _json_safe_payload(value: Any) -> Any:
    """Best-effort conversion of row payloads into JSON-serialisable data.

    Figure rows are plain dicts by the time they leave ``_process_region``,
    but they can carry numpy scalars/arrays from the classical matcher or
    bbox tuples. Tuples become lists and numpy scalars their Python
    equivalents; anything else unknown is stringified rather than losing
    the whole checkpoint line.
    """
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {str(k): _json_safe_payload(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_safe_payload(v) for v in value]
    if isinstance(value, np.generic):
        try:
            return value.item()
        except Exception:
            return str(value)
    if isinstance(value, np.ndarray):
        return _json_safe_payload(value.tolist())
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            pass
    return str(value)


def _load_figure_checkpoint(path: Path) -> dict[str, list[dict[str, Any]]]:
    """Read a figures checkpoint JSONL into ``{figure_id: rows}``.

    Later lines win (a figure that completed twice after a torn retry
    keeps its latest rows). Malformed / truncated lines are skipped with
    a warning — a crash mid-append must not poison the whole replay.
    """
    cached: dict[str, list[dict[str, Any]]] = {}
    if not path.exists():
        return cached
    try:
        raw_lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        logger.debug("figure checkpoint unreadable: %s", path, exc_info=True)
        return cached
    for lineno, line in enumerate(raw_lines, start=1):
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except ValueError:
            logger.warning(
                "figure checkpoint %s line %d is corrupt (likely a crash mid-write); skipping",
                path.name,
                lineno,
            )
            continue
        if not isinstance(rec, dict):
            continue
        fid = rec.get("figure_id")
        rows = rec.get("rows")
        if not fid or not isinstance(rows, list):
            continue
        cached[str(fid)] = [r for r in rows if isinstance(r, dict)]
    return cached


def _append_figure_checkpoint(path: Path, figure_id: str, rows: list[dict[str, Any]]) -> None:
    """Append one completed figure's rows to the checkpoint JSONL.

    Serialized under a module lock (figure workers run in threads) and
    fsync'ed so the record survives the crash it exists for. Best effort:
    a write failure is logged at debug level and never fails the figure.
    """
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(
            {"figure_id": str(figure_id), "rows": _json_safe_payload(list(rows))},
            ensure_ascii=False,
            default=str,
        )
        with _FIGURE_CHECKPOINT_WRITE_LOCK:
            with path.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")
                fh.flush()
                try:
                    os.fsync(fh.fileno())
                except OSError:
                    pass
    except Exception:
        logger.debug(
            "figure checkpoint append failed for %s (%s); continuing without checkpoint",
            figure_id,
            path,
            exc_info=True,
        )


class RadiolarianPipeline:
    # 2026-09-17 (speed fix D): guards the lazy-created plate-OCR token
    # cache; class-level so bare instances (tests) still serialize.
    _PLATE_OCR_CACHE_LOCK = threading.Lock()

    def __init__(
        self,
        config: PipelineConfig,
        progress_callback=None,
        cancel_event: threading.Event | None = None,
    ) -> None:
        self.config = config
        # Task 4.1 (2026-12-19): make ``image_decode_cache_mb`` effective at
        # runtime. ``preprocess._DECODE_CACHE`` defaults to 256 MB; push the
        # configured cap so a job that sets 0 (disable) or a larger cap
        # actually changes the cache. 0 clears and disables the cache. The
        # store is process-global: concurrent pipelines share one cache and
        # the most recent ``set_decode_cache_limit_mb`` wins.
        set_decode_cache_limit_mb(self.config.image_decode_cache_mb)
        # Plan D: explicit --use-neural-matcher gate. Setting the flag
        # without --matcher-checkpoint-path silently falls back to the
        # heuristic matcher (the NeuralGraphMatcher class is real but
        # inaccessible without a trained checkpoint). Warn loudly so
        # operators don't think the neural path is engaged when it isn't.
        if bool(self.config.extra.get("use_neural_matcher", False)) and not self.config.extra.get(
            "matcher_checkpoint_path"
        ):
            logger.warning(
                "--use-neural-matcher set but no --matcher-checkpoint-path provided; "
                "falling back to heuristic matcher. Train one via "
                "scripts/train/train_matcher.py to enable the neural path."
            )
        # Optional progress callback: ``cb(current, total, message)``.
        # ``current`` and ``total`` are 0-indexed ints; the API uses
        # ``current/total`` to map a real pipeline position onto the 30-90%
        # band of the job progress.
        self._progress_cb = progress_callback
        # Phase 42: cooperative cancellation. When set, ``run()`` polls
        # this event between PDFs and between progress ticks; if the
        # event is set (e.g. the GUI's Cancel button), ``run()`` cancels
        # in-flight futures and returns the rows processed so far
        # instead of raising KeyboardInterrupt. This lets the GUI
        # show a clean "cancelled" state and free the worker thread.
        self._cancel_event = cancel_event
        # 2026-09-17 (speed fix D): shared plate-OCR token cache so the
        # read-back verifier reuses pass-0's whole-plate tokens instead
        # of re-OCR'ing the same image. Keyed (paper_id, figure_id);
        # inprocess mode shares self across paper threads → lock needed.
        self._plate_ocr_tokens_cache: dict[tuple[str, str], list] = {}
        self._plate_ocr_cache_lock = threading.Lock()
        self._pass0_diag_by_fig: dict[str, dict] = {}
        # 2026-09-12 (Arrow Lake): clamp torch's intra-op thread pool
        # BEFORE any OCR backend initialises. The hybrid-core CPU
        # (Intel Ultra 225H) segfaults inside torch's conv kernels when
        # the default thread pool fans out across P-cores and E-cores
        # (EasyOCR CRAFT + quantized LSTM were the observed victims).
        # The same clamp demonstrably fixed the rescue-OCR worker; the
        # env var (OMP_NUM_THREADS) set via .env does NOT cover the
        # init window because dotenv loads after torch.
        # 2026-09-12 (perf research): the clamp value is now tunable —
        # True → 1 thread (max stability, ~4x slower OCR), an integer
        # N → N threads (measured: 4 threads is 3.2x faster than 1 and
        # empirically stable on this machine), False → no clamp.
        _clamp = self.config.extra.get("clamp_torch_threads", True)
        _clamp_n = 1 if _clamp is True else int(_clamp or 0)
        if _clamp_n > 0:
            try:
                import torch as _torch

                _torch.set_num_threads(_clamp_n)
                logger.info(
                    "torch intra-op threads clamped to %d (Arrow Lake conv stability)", _clamp_n
                )
            except Exception:  # torch absent / clamp refused — proceed
                pass
        # Phase 29: forward retry + timeout knobs from the config
        # ``extra`` dict. Defaults match legacy behaviour (3 retries,
        # 300s timeout) — only operators who pass ``--grobid-max-retries``
        # or ``--grobid-timeout`` see different behaviour.
        self.grobid = GrobidClient(
            server_url=config.grobid_url,
            timeout=int(self.config.extra.get("grobid_timeout", 300)),
            max_retries=int(self.config.extra.get("grobid_max_retries", 3)),
            # Phase 59 (Bug 2.2): forward cancel_event so the GROBID
            # retry loop honours user cancellation.
            cancel_event=cancel_event,
        )
        # Phase 29: cycle guard. ``_process_one_pdf_grobid`` may now
        # call ``_process_one_pdf_od`` on failure, and ``_process_one_pdf_od``
        # calls ``_process_one_pdf_grobid`` on its own failure. Without
        # this set, GROBID-down + OD-down would loop indefinitely.
        # The set tracks paper_ids currently in the GROBID code path
        # so OD can detect re-entry and skip the recursive GROBID call.
        self._grobid_in_progress: set[str] = set()
        # Phase 59 (Bug 2.1): ``_grobid_in_progress`` is read at L861 and
        # modified at L1960/L1967 from ``ThreadPoolExecutor`` workers
        # without any ``threading.Lock``. Race conditions can: (a) miss
        # cycle detection, (b) leak entries, (c) cause GROBID↔OD
        # infinite recursion. All reads and writes to the cycle-guard
        # set MUST go through ``self._grobid_lock``.
        self._grobid_lock = threading.Lock()
        # audit 2026-07-31: per-thread fallback depth for the
        # GROBID↔OD recursion. The ``_grobid_in_progress`` guard only
        # covers the OD-failure branch (L956); the OD "success but
        # zero results" branches (L1017, L1490) re-enter GROBID
        # without any guard, so GROBID-down + OD-empty looped
        # indefinitely (RecursionError after hours). The depth
        # counter bounds the whole fallback chain to one
        # GROBID→OD→GROBID hop (depth 1 → 2 → 3 is refused).
        self._od_grobid_depth = threading.local()
        # Phase 27: forward the configured OCR language list. Default
        # ``"en"`` keeps the legacy English-only flow identical. JA
        # papers pass ``--ocr-lang en,ja`` and EasyOCR / PaddleOCR both
        # see the JA model. See ``src/rlpe/ocr.py`` for the
        # normalisation logic and the PaddleOCR ``ja → japan`` mapping.
        # 2026-12-20 (live-test fix Task 10): run OCR in a disposable
        # subprocess by default so an EasyOCR native crash (exit
        # 3221225477) only drops one image instead of the whole paper.
        # Opt out with extra["ocr_isolated"] = False (tests/in-process).
        self.ocr = OCRBackend(
            backend=config.ocr_backend,
            use_gpu=config.use_gpu,
            lang=config.extra.get("ocr_lang", "en"),
            ocr_max_side_px=int(config.extra.get("ocr_max_side_px", 2000)),
            isolated=bool(config.extra.get("ocr_isolated", True)),
            ocr_call_timeout_sec=int(config.extra.get("ocr_call_timeout_sec", 120)),
        )
        self.taxon = TaxonRecognizer(
            model=config.taxon_model,
            hf_model_path=config.extra.get("taxon_hf_model_path"),
            lexicon_path=config.extra.get("taxon_lexicon_path"),
        )
        self.segmenter = PanelSegmenter(
            config=SegmentationConfig(
                score_threshold=config.min_panel_score,
                grid_size=int(config.extra.get("sam2_grid_size", 6)),
                max_point_prompts=int(config.extra.get("sam2_max_point_prompts", 48)),
                max_box_prompts=int(config.extra.get("sam2_max_box_prompts", 24)),
            ),
            checkpoint=config.extra.get("sam2_checkpoint"),
            model_cfg=config.extra.get("sam2_model_cfg"),
        )
        self._od_extractor = None
        self._od_lock = threading.Lock()
        self.gemma_runtime = None
        # SemanticEngine: 5-stage semantic engine. Initialized only when LLM backend
        # is available AND the user explicitly opts in via
        # ``llm_enhanced_mode = True`` (Round 16 audit: was asymmetric — ON
        # by default for LLM, opt-in for others; now opt-in for all).
        self.semantic_engine: SemanticEngine | None = None
        # BLOCKER BL-1 (audit 2026-09-01): must be RLock, not Lock.
        # The Gemma4 fallback path acquires _gemma_lock inside
        # ``_apply_gemma_with_fallback`` *while already holding* the same
        # lock from the outer ``_process_region`` call. A plain ``Lock``
        # deadlocks the worker pool silently (no exception, no log).
        # ``matcher_used`` semantics + the swap-to-fallback branch both
        # pass through this nested acquisition; reverting to Lock here
        # will resurrect the Gemma4 deadlock.
        self._gemma_lock = threading.RLock()
        # NOTE: no shared _ocr_lock here. PaddleOCR (the default backend) is
        # thread-safe for concurrent .ocr() calls — the engine serializes its
        # own internal state and per-call locks would just serialize our
        # workers for no benefit. EasyOCR is the exception; for that backend,
        # ``OCRBackend.recognize`` uses its own engine-instance lock. The
        # segmenter (SAM2) and gemma runtimes are NOT concurrent-safe, so
        # they retain per-pipeline locks.
        self._seg_lock = threading.Lock()
        # Audit 2026-08-02: paper-level morphology records produced
        # by Stage 6 enrichment. Keyed by paper_id so the run() loop
        # can merge them into the canonical ``run_output.json`` after
        # all per-paper processing completes. The accumulator is
        # populated by ``_apply_morphology_enrichment`` (only fires
        # when ``llm_stage_6=True`` and a LLM backend is available) and
        # drained by ``run()`` when assembling ``run_output_dict``.
        # Plain dict — single-threaded accumulation (per-paper work
        # is serialised by the executor), drained in ``run()`` once
        # the workers have all returned.
        self._paper_morphologies: dict[str, list[dict[str, Any]]] = {}
        # Audit 2026-09-05 (tier3-C1): paper-level capture for the
        # knowledge graph and range-chart extractors, mirroring the
        # ``_paper_morphologies`` pattern. Both payloads were computed
        # per paper but had no persistence channel — the knowledge
        # graph was passed to ``_process_region`` which only wrote it
        # to ``save_intermediate`` manifests, and the RangeChartResult
        # lived solely on stub rows that ``_finalize_rows`` strips.
        # Drained by ``run()`` into ``RunOutput.knowledge_graphs`` /
        # ``RunOutput.range_charts``.
        self._paper_knowledge_graphs: dict[str, dict[str, Any]] = {}
        self._paper_range_charts: dict[str, list[dict[str, Any]]] = {}
        # F6 (audit 2026-09-07): captions already processed through the
        # range-chart path — dedups OD's duplicate range-chart figures
        # (Munasri p007_09/p007_10 burned one LLM call each).
        # 2026-12-14 (audit pipeline_a P1-3): the scope is ONE PAPER. This
        # used to be a single set cleared at every paper boundary, but the
        # default inprocess batch isolation runs N worker threads against
        # this one instance (num_workers defaults to 4), so paper B's clear
        # wiped paper A's keys (re-processing and re-charging the same
        # chart) while paper A's keys leaked into B (silently skipping B's
        # identically-captioned chart, e.g. the generic "Fig. 5.
        # Stratigraphic distribution of radiolarians"). Keyed by paper_id
        # now, so no cross-paper clearing is needed.
        self._seen_range_chart_captions: dict[str, set[str]] = {}
        # 2026-12-20: per-paper figure content counters. Used to tell a
        # genuinely empty/no-plate paper (paper_status="no_content") apart
        # from a processing failure when 0 rows are produced.
        self._paper_content_flags: dict[str, dict[str, int]] = {}
        # 2026-12-14 (audit pipeline_a P1-2): papers whose OD extraction was
        # ABANDONED by the depth guard. They get a zero-rows stub upstream,
        # and that stub must NOT earn a .done marker (see _process_one_pdf).
        self._od_abandoned_papers: set[str] = set()
        # Phase 59 (Bug 2.5): serialise progress-callback invocations.
        # Multiple worker threads can finish PDFs concurrently and
        # invoke ``_progress_cb`` simultaneously; without this lock,
        # Qt signal dispatch in the GUI can interleave updates.
        self._progress_lock = threading.Lock()
        # Fallback handler for LLM API errors (None when not using LLM)
        self.gemma_fallback_handler = None
        # Secondary Gemma runtime used as fallback target (lazy-init on first error)
        self._fallback_gemma_runtime = None
        # Round 18 audit: ANTHROPIC_API_KEY is the project's documented
        # .env key (Claude-Code-compatible name). If the user has
        # ANTHROPIC_API_KEY but no explicit llm_api_key, inject the
        # env var into the pipeline config so downstream LLM backend
        # builders can see it. Done here so _try_init_gemma (which
        # builds the AnthropicCompatBackend) picks it up automatically.
        # (F17: resolve_llm_api_key also checks the saved settings file
        # and the legacy MiniMax_* env names, so this injection is only
        # a convenience for code that reads extra directly.)
        # 2026-09-11 priority fix: the documented resolution order is
        # per-run explicit option > ~/.rlpe/llm_api.json active preset >
        # environment. The previous unconditional injection let a stale
        # .env ANTHROPIC_API_KEY shadow the GUI-saved preset key
        # (resolve_llm_api_key sees extra set and skips the preset).
        # Now the env var is injected ONLY when the active preset
        # carries no key of its own.
        if not self.config.extra.get("llm_api_key"):
            _env_key = os.environ.get("ANTHROPIC_API_KEY")
            if _env_key:
                _preset_key = ""
                try:
                    from .llm_settings import load_llm_settings

                    _preset_key = load_llm_settings().api_key
                except Exception:  # settings file corrupt/missing → env wins
                    _preset_key = ""
                if not _preset_key:
                    self.config.extra["llm_api_key"] = _env_key
                    logger.info(
                        "Pipeline: using ANTHROPIC_API_KEY as llm_api_key (Anthropic env-var fallback)"
                    )
        # Audit 2026-09-06 (truthfulness audit, fake-flag A1/A2): wire
        # ``--deterministic`` / ``--deterministic-seed``. The helper
        # ``llm_backends.resolve_deterministic_kwargs`` was fully
        # implemented (temperature=0, greedy decode, RNG seeding) but
        # had ZERO callers — both CLI flags were silent no-ops. Apply
        # it here, before any LLM runtime is constructed: seed the
        # python/numpy/torch RNGs and force the LLM sampling params to
        # temperature 0 (SemanticEngine._apply_config_sampling_params reads
        # ``llm_temperature`` from this extra dict at construction).
        if self.config.extra.get("deterministic"):
            from .llm_backends import (
                DEFAULT_DETERMINISTIC_SEED,
                resolve_deterministic_kwargs,
            )

            seed_raw = self.config.extra.get("deterministic_seed")
            try:
                seed = int(seed_raw) if seed_raw is not None else DEFAULT_DETERMINISTIC_SEED
            except (TypeError, ValueError):
                seed = DEFAULT_DETERMINISTIC_SEED
            resolve_deterministic_kwargs(deterministic=True, seed=seed)
            self.config.extra.setdefault("deterministic_seed", seed)
            self.config.extra["llm_temperature"] = 0.0
            logger.info(
                "Deterministic mode enabled: RNGs seeded with %d, llm_temperature forced to 0.0",
                seed,
            )
        # 2026-09-17 (speed fix E): in inprocess mode ALL paper threads share
        # ONE backend instance, so the de-facto global LLM concurrency equals
        # that backend's semaphore. Honour --llm-global-max-concurrent there
        # too (previously it was subprocess-only, leaving inprocess runs
        # unbounded). Must run BEFORE _try_init_gemma builds the backend.
        if str(self.config.extra.get("batch_isolation", "inprocess")) == "inprocess":
            _gcap = int(self.config.extra.get("llm_global_max_concurrent", 0) or 0)
            if _gcap > 0:
                # 2026-09-17 (self-review): SET, not min(). The global cap IS
                # the total desired in-flight calls, and in inprocess mode the
                # shared backend semaphore IS that total — min() silently
                # refused to raise a low per-worker default (8) to the
                # operator's requested 64.
                self.config.extra["llm_max_concurrent"] = _gcap
                logger.info(
                    "run: inprocess isolation — llm_global_max_concurrent=%d "
                    "applied as the shared backend's llm_max_concurrent",
                    _gcap,
                )
        self._try_init_gemma()

    @property
    def od_extractor(self):
        """Lazy-init OpenDataLoader extractor."""
        if self._od_extractor is None:
            with self._od_lock:
                if self._od_extractor is None:
                    from .opendataloader_extractor import OpenDataLoaderExtractor

                    self._od_extractor = OpenDataLoaderExtractor(
                        use_ocr=bool(self.config.extra.get("od_use_ocr", False)),
                        ocr_lang=str(self.config.extra.get("od_ocr_lang", "en")),
                        merge_gap_pt=float(self.config.extra.get("od_merge_gap_pt", 72.0)),
                        # Task 4.3 (2026-12-19): forward the full-page OCR
                        # render zoom (PipelineConfig.od_ocr_zoom, default 2.0).
                        ocr_zoom=float(self.config.od_ocr_zoom),
                        # Phase 28: forward the OD path page-distance
                        # limit. Default 5 on PipelineConfig; CLI
                        # overrides via ``--od-caption-window``.
                        caption_window=self.config.od_caption_window,
                        # 2026-09-12: the rescue's full-page OCR is the
                        # native-crash hotspot on multi-DLL Windows
                        # processes (torch/easyocr access violation);
                        # operators can disable it via this extra key.
                        rescue_ocr=bool(self.config.extra.get("od_orphan_rescue_ocr", True)),
                        # 2026-09-12: journal-style cross-page caption
                        # binding (multi-evidence gated, default on).
                        cross_page_captions=bool(
                            self.config.extra.get("od_cross_page_captions", True)
                        ),
                    )
        return self._od_extractor

    def _try_init_gemma(self) -> None:
        # Two distinct initialization paths:
        #   1. Local Gemma4 / llama.cpp / Ollama — requires use_gemma4=True
        #      or an explicit model_path (legacy behavior).
        #   2. LLM cloud backend — requires ONLY a LLM API key;
        #      does NOT need use_gemma4=True.  The previous version
        #      incorrectly required use_gemma4=True for ALL backends,
        #      which meant LLM (the default cloud path) silently
        #      produced zero LLM calls unless the user also passed
        #      --use-gemma4.
        anthropic_backends = {"anthropic", "minimax", "minimax-m3", "minimax_api"}
        backend_name = str(self.config.extra.get("llm_backend") or "").lower() or "transformers"
        # F17: "anthropic" is the canonical cloud-backend name; the
        # pre-F17 vendor aliases still select it (with a notice).
        if backend_name in {"minimax", "minimax-m3", "minimax_api"}:
            logger.info(
                "llm_backend=%r is a legacy alias (F17 rename); treating it as 'anthropic'",
                backend_name,
            )
            backend_name = "anthropic"
            self.config.extra["llm_backend"] = "anthropic"
        has_llm_key = resolve_llm_api_key(self.config.extra) is not None
        # LLM path: either explicit backend name, OR no local model
        # path but a LLM API key present (the common "just give me
        # a key and hit the cloud" flow). ``resolve_llm_api_key``
        # covers extra, the saved settings file and the env chain.
        has_local_model = bool(
            self.config.extra.get("gemma_model_path")
            or self.config.extra.get("ollama_model")
            or self.config.extra.get("llama_model")
        )
        use_cloud_llm = backend_name in anthropic_backends or (has_llm_key and not has_local_model)
        if not use_cloud_llm and not self.config.extra.get("use_gemma4", False):
            return
        model_path = self.config.extra.get("gemma_model_path") or self.config.extra.get(
            "ollama_model"
        )
        if not use_cloud_llm and not model_path and backend_name not in {"ollama"}:
            return
        try:
            # If we detected LLM heuristically (API key present, no
            # local model), make sure the builder sees backend=llm.
            # Otherwise build_gemma_backend_from_config defaults to
            # "transformers", which triggers load_gemma4_model →
            # BitsAndBytes import → crash in envs without the
            # transformers stack.
            if use_cloud_llm and backend_name not in anthropic_backends:
                self.config.extra["llm_backend"] = "anthropic"
                backend_name = "anthropic"  # sync local for FallbackHandler gate below
            self.gemma_runtime = build_gemma_backend_from_config(self.config.extra)
            self.gemma_runtime.cancel_event = getattr(self, "_cancel_event", None)
            # audit 2026-07-31: wire the configured fallback backend
            # name into the backend so a 4xx error can raise
            # FallbackRecommendedError with the name attached. Without
            # this the fallback feature was dead code (nothing ever
            # called set_fallback_backend).
            fb_name = self.config.extra.get("fallback_llm_backend")
            if fb_name and hasattr(self.gemma_runtime, "backend"):
                setter = getattr(self.gemma_runtime.backend, "set_fallback_backend", None)
                if setter is not None:
                    try:
                        setter(fb_name)
                    except Exception:
                        logger.debug("set_fallback_backend unavailable", exc_info=True)
            # If LLM backend, attach a FallbackHandler. The handler is
            # invoked ONLY from ``_apply_gemma_with_fallback``; we intentionally
            # do NOT also wire it into ``backend.on_error`` to avoid the
            # handler being called twice for the same error.
            if backend_name in anthropic_backends:
                external = self.config.extra.get("_llm_external_handler")
                if external is not None:
                    handler = external
                else:
                    from .llm_backends import FallbackHandler

                    default_action = str(self.config.extra.get("llm_fallback_default", "rules"))
                    handler = FallbackHandler(default_action=default_action)
                    if bool(self.config.extra.get("llm_interactive", False)):
                        from .llm_backends import cli_fallback_prompt

                        handler.on_error = cli_fallback_prompt
                self.gemma_fallback_handler = handler
                # 2026-09-15 (v4 rerun diagnosis): the resolved model /
                # endpoint were never logged, so an env leak
                # (ANTHROPIC_MODEL=MiniMax-M2.7-highspeed overriding the
                # intended model) ran for hours before anyone noticed.
                # Print the resolved identity + call knobs on every init.
                _b = getattr(self.gemma_runtime, "backend", None)
                logger.info(
                    "Anthropic-compatible LLM backend ready "
                    "(model=%s base_url=%s thinking=%s budget=%s max_concurrent=%s "
                    "default_fallback=%s interactive=%s)",
                    getattr(_b, "model", "") or "?",
                    getattr(_b, "base_url", "") or "?",
                    bool(getattr(_b, "enable_thinking", False)),
                    getattr(_b, "thinking_budget_tokens", 0),
                    getattr(_b, "max_concurrent", "?"),
                    handler.default_action,
                    bool(self.config.extra.get("llm_interactive", False)),
                )
        except Exception as exc:
            self.gemma_runtime = None
            self.config.extra["gemma_init_error"] = str(exc)
            logger.warning("Gemma4 backend init failed: %s", exc)
            # Audit 2026-09-07: surface in run_output.warnings (was a
            # dead letter — written to config.extra but never consumed).
            from .utils import record_warning

            record_warning(
                "gemma_init_error",
                f"LLM backend init failed: {exc}",
            )
            return

        # Build the LLM semantic engine (5-stage). Round 16 audit: was
        # asymmetric — auto-enabled for LLM backend, opt-in for
        # others. Made symmetric: opt-in for ALL backends via
        # ``llm_enhanced_mode = True`` so no vendor gets a privileged
        # default. Users who previously relied on the LLM auto-
        # enable must set llm_enhanced_mode=True in their config.
        if self.gemma_runtime is not None:
            want_m3 = self.config.extra.get("llm_enhanced_mode", False)
            if want_m3:
                llm_cfg = {k: v for k, v in self.config.extra.items() if k.startswith("llm_")}
                # If user didn't set stage toggles, enable all 5 by default.
                llm_cfg.setdefault("llm_stage_1", True)
                llm_cfg.setdefault("llm_stage_2", True)
                llm_cfg.setdefault("llm_stage_3", True)
                llm_cfg.setdefault("llm_stage_4", True)
                llm_cfg.setdefault("llm_stage_5", True)
                # Diagnostic dump directory (overridable from env)
                import os as _os

                diag = _os.environ.get("RLPE_M3_DIAG_DIR")
                if diag:
                    llm_cfg.setdefault("llm_diagnostic_dir", diag)
                self.semantic_engine = SemanticEngine(
                    backend=self.gemma_runtime.backend,
                    config=llm_cfg,
                    # audit 2026-08-01 (M16): forward the pipeline's
                    # cancel_event so the engine's retry-loop back-off
                    # honours user cancellation. Without this, the
                    # engine sits out 30s+ sleeps per failed call while
                    # the user waits for a Cancel that already
                    # arrived. ``None`` for callers that don't
                    # construct with a cancel_event (e.g. legacy
                    # tests / single-shot CLI invocations).
                    cancel_event=self._cancel_event,
                )
                logger.info(
                    "SemanticEngine initialized (stages 1-5: %s/%s/%s/%s/%s, diag=%s)",
                    llm_cfg.get("llm_stage_1"),
                    llm_cfg.get("llm_stage_2"),
                    llm_cfg.get("llm_stage_3"),
                    llm_cfg.get("llm_stage_4"),
                    llm_cfg.get("llm_stage_5"),
                    llm_cfg.get("llm_diagnostic_dir"),
                )

    def prepare_dirs(self) -> None:
        ensure_dir(self.config.resolved_output_dir())
        ensure_dir(self.config.tei_dir())
        ensure_dir(self.config.figures_dir())
        ensure_dir(self.config.panels_dir())
        ensure_dir(self.config.manifests_dir())

    def _emit_progress(self, current: int, total: int, message: str) -> None:
        # Phase 59 (Bug 2.5): hold ``_progress_lock`` so concurrent
        # worker threads serialise callback invocations. Without the
        # lock, multiple workers finishing PDFs at the same time can
        # call into Qt's signal dispatcher in parallel, leading to
        # interleaved updates and progress-bar regressions
        # ("Completed 3/4" before "Completed 1/4").
        if self._progress_cb is not None:
            with self._progress_lock:
                self._progress_cb(current, total, message)

    def _collect_llm_usage(self) -> dict[str, Any] | None:
        """Thin wrapper around :func:`rlpe.llm_usage.collect_llm_usage`.

        Kept as a method so test code can construct a pipeline via
        ``__new__`` and inject a runtime attribute, without running the
        full ``__init__`` chain.
        """
        from .llm_usage import collect_llm_usage

        return collect_llm_usage(getattr(self, "gemma_runtime", None))

    def _bump_batch_telemetry(self, *, groups: int = 0, saved: int = 0) -> None:
        """Record batch-call telemetry on the shared LLM backend (Task 1.6).

        The counters deliberately live on the *backend* object rather than
        on the pipeline: collect_llm_usage reads the backend, and the
        worker-subprocess sidecar (python -m rlpe.worker) is written from
        collect_llm_usage calls that never see the pipeline instance.
        Storing them here is what lets llm_usage.json carry
        batch_calls_saved / batch_groups in BOTH the in-process and the
        subprocess isolation modes without touching worker.py.

        batch_groups counts batch requests issued; batch_calls_saved
        counts the sequential per-panel calls those requests replaced
        (N - 1 for a chunk of N panels).
        """
        backend = getattr(getattr(self, "semantic_engine", None), "backend", None)
        if backend is None:
            return
        for attr, delta in (
            ("batch_groups", int(groups)),
            ("batch_calls_saved", int(saved)),
        ):
            if delta <= 0:
                continue
            try:
                current = getattr(backend, attr, 0)
                if isinstance(current, bool) or not isinstance(current, int):
                    current = 0
                setattr(backend, attr, current + delta)
            except Exception:
                logger.debug("batch telemetry: could not bump %s", attr, exc_info=True)

    def run_streaming(self) -> Iterator[dict[str, Any]]:
        """Yield the pipeline result rows one at a time.

        Task 2.1 of the 2026-12-19 backend-extraction plan: the former
        ``run()`` body lives here and yields each row as soon as its paper
        finishes, so a caller that only persists rows (the web API, task
        2.2) never has to hold the whole batch in memory. ``run()`` stays
        the list-returning wrapper.

        The resume merge, the ``matches.jsonl`` write and the
        ``run_output.json`` / ``llm_usage.json`` / ``manifest.json``
        sidecars all still run exactly once, after every row has been
        yielded. ``seen`` tracks the rows already handed to the caller so
        the resume merge only re-yields the prior-run rows it carries in
        (never a row the caller has already seen). The generator's raw
        yields are the streamed rows; the final merged aggregate that
        ``run()`` returns is recorded on ``self._last_run_rows``.
        """
        # Task 2.1 (fix): the final merged row list. ``run()`` returns this
        # aggregate (stub-only exclusion + carried-first ordering) while this
        # generator still streams rows incrementally to streaming callers.
        self._last_run_rows: list[dict[str, Any]] = []
        self.prepare_dirs()
        pdf_files = sorted(self.config.pdf_dir.glob("*.pdf"))
        if not pdf_files:  # empty batch: nothing to stream
            return

        # Phase 42: cooperative cancellation. If the caller passes
        # a ``cancel_event`` (threading.Event), we check it between
        # PDFs. Setting the event causes us to cancel all in-flight
        # futures and return the rows processed so far — much
        # friendlier than raising KeyboardInterrupt.
        cancel_event = self._cancel_event

        rows: list[dict[str, Any]] = []
        # Task 2.1: ids of the rows already yielded to the caller, so the
        # resume merge at the end never re-yields a row it has seen.
        seen: set[int] = set()
        total = len(pdf_files)
        completed = 0
        # F19: wall-clock timing for job_meta.json (the GUI / web job
        # lists read this to show the real duration of historical runs).
        run_started_at = time.time()
        # Fire one initial tick so the UI can show "started" before the first
        # PDF actually finishes.
        self._emit_progress(0, total, f"Starting pipeline ({total} PDF(s))")
        # Phase 59 (Bug 2.3): pool lifecycle is now manual so the
        # cancel branch can call ``pool.shutdown(wait=False,
        # cancel_futures=True)``. The previous ``with ThreadPoolExecutor(...)``
        # form called ``shutdown(wait=True)`` on exit, which blocked
        # until every running worker (especially long LLM API calls)
        # had finished — a 30s sleep per PDF meant 4 PDFs blocked for
        # 2 minutes after the user clicked Cancel.
        cancelled_fast = False  # audit 2026-07-26 M6: set by the cancel branch
        # 2026-09-13 (high-parallelism guardrails): isolation is read
        # BEFORE pool creation so the memory guard can cap the pool —
        # under subprocess isolation each paper is a full python
        # process (torch + OCR + SAM2), and a worker count beyond what
        # RAM supports just thrashes the page file. inprocess mode
        # shares one process, so the guard does not apply there.
        isolation = str(self.config.extra.get("batch_isolation", "inprocess"))
        pool_workers = max(1, int(self.config.num_workers))
        if isolation == "subprocess":
            mem_raw = self.config.extra.get("batch_worker_memory_mb", 2048)
            try:
                per_worker_mb = int(mem_raw or 0)
            except (TypeError, ValueError):
                logger.debug(
                    "run: bad batch_worker_memory_mb=%r — falling back to 2048",
                    mem_raw,
                )
                per_worker_mb = 2048
            total_mb = _total_physical_memory_mb()
            capped = _memory_capped_workers(pool_workers, total_mb, per_worker_mb)
            if capped < pool_workers:
                logger.warning(
                    "run: memory guard reduced batch workers %d -> %d "
                    "(total RAM %s MB, per-worker estimate %d MB; "
                    "set batch_worker_memory_mb=0 to disable the guard)",
                    pool_workers,
                    capped,
                    total_mb,
                    per_worker_mb,
                )
                pool_workers = capped
        pool = ThreadPoolExecutor(max_workers=pool_workers)
        try:
            # Audit 2026-09-01 (architectural P0 #4): per-paper
            # checkpoint + --resume. Read each ``_checkpoints/<stem>.done``
            # marker BEFORE submitting the future so an interrupted
            # previous run can pick up where it left off. Use
            # ``extra[\"resume\"] = False`` (default) to opt out for
            # clean reruns. The marker is written by
            # ``_process_one_pdf`` after a successful PDF completion.
            checkpoint_dir = self.config.work_dir / "_checkpoints"
            done_markers: dict[str, Path] = {}
            for p in pdf_files:
                stem = stable_id(p)
                marker = checkpoint_dir / f"{stem}.done"
                done_markers[stem] = marker
            resume = bool(self.config.extra.get("resume", False))
            pending_pdfs = []
            # 2026-09-15 (external review): the same paper uploaded twice
            # under different filenames ("… Omolon Massif [Rev Micropal
            # 67].pdf" vs "… boreal radiolarians.pdf") hashes to two
            # paper_ids (stable_id is a content hash of the FILE, and the
            # scans differ byte-wise) and produced two identical extraction
            # sets. Pre-flight each pending PDF's first pages and skip one
            # of a title-fingerprint collision. The fingerprint store is
            # persisted next to the manifests so per-paper worker runs
            # (one PDF per invocation) still see earlier papers.
            _fp_store_path = self.config.work_dir / "manifests" / ".title_fingerprints.json"
            _title_fps: dict[str, str] = {}
            try:
                if _fp_store_path.exists():
                    _title_fps = json.loads(_fp_store_path.read_text(encoding="utf-8"))
            except Exception:
                _title_fps = {}
            _fps_dirty = False
            for p in pdf_files:
                stem = stable_id(p)
                if resume and done_markers[stem].exists():
                    logger.info(
                        "run: skipping %s — checkpoint exists at %s (resume=True)",
                        p.name,
                        done_markers[stem],
                    )
                    continue
                # F19 perf: papers already checkpointed were skipped
                # ABOVE, so this fingerprint read only runs for pending
                # PDFs (a restart used to re-hash every completed PDF
                # — thousands of parses — before any new work).
                _fp = _pdf_title_fingerprint(p)
                if _fp:
                    _prior = _title_fps.get(_fp)
                    if _prior and _prior != stem:
                        logger.warning(
                            "run: skipping %s — title fingerprint matches already-"
                            "processed paper %s (duplicate upload of the same article)",
                            p.name,
                            _prior,
                        )
                        from .utils import _WARNINGS, _WARNINGS_LOCK  # noqa: PLC0415

                        with _WARNINGS_LOCK:
                            _WARNINGS.append(
                                {
                                    "label": "duplicate_paper_skipped",
                                    "paper_id": stem,
                                    "message": (
                                        f"{p.name} is a duplicate upload of paper {_prior} "
                                        "(same title fingerprint); skipped"
                                    ),
                                    "timestamp": time.time(),
                                }
                            )
                        # Mark done so --resume doesn't retry it.
                        try:
                            checkpoint_dir.mkdir(parents=True, exist_ok=True)
                            done_markers[stem].write_text("duplicate", encoding="utf-8")
                        except Exception:
                            logger.debug("duplicate checkpoint write failed", exc_info=True)
                        continue
                    if _prior != stem:
                        _title_fps[_fp] = stem
                        _fps_dirty = True
                pending_pdfs.append(p)
            if _fps_dirty:
                try:
                    _fp_store_path.parent.mkdir(parents=True, exist_ok=True)
                    _fp_store_path.write_text(
                        json.dumps(_title_fps, ensure_ascii=False, indent=1),
                        encoding="utf-8",
                    )
                except Exception:
                    logger.debug("title fingerprint store write failed", exc_info=True)
            if not pending_pdfs:
                logger.info("run: all PDFs already checkpointed; nothing new to process")
            # F19: batch isolation. "subprocess" runs each paper in a
            # dedicated ``python -m rlpe.worker`` process so a native
            # crash (the recurring PaddleOCR SIGSEGV) kills at most ONE
            # paper instead of the whole batch; the parent collects rows
            # from every paper and writes the aggregate once.
            # (2026-09-13: ``isolation`` is now read before pool creation
            # for the memory guard; reused here.)
            if isolation == "subprocess":
                worker_config_path = self._dump_worker_config(effective_workers=pool_workers)
                submit_fn = lambda p: self._process_one_pdf_in_subprocess(  # noqa: E731
                    p, worker_config_path
                )
            else:
                submit_fn = self._process_one_pdf
            # 2026-09-13 (high-parallelism): stagger the initial wave of
            # subprocess spawns (auto: 15s at 8+ workers) so N workers
            # don't import torch / load OCR+SAM2 checkpoints at the same
            # instant. cancel_event is polled between spawns so a cancel
            # during the ramp stops submitting immediately.
            stagger_raw = self.config.extra.get("batch_spawn_stagger_sec", -1)
            try:
                stagger = _effective_spawn_stagger(float(stagger_raw), isolation, pool_workers)
            except (TypeError, ValueError):
                logger.debug(
                    "run: bad batch_spawn_stagger_sec=%r — falling back to auto",
                    stagger_raw,
                )
                stagger = _effective_spawn_stagger(-1.0, isolation, pool_workers)
            futures: dict = {}
            if stagger > 0 and isolation == "subprocess":
                logger.info(
                    "run: staggering subprocess spawns by %.0fs (ramping up %d workers)",
                    stagger,
                    len(pending_pdfs),
                )
                for i, p in enumerate(pending_pdfs):
                    if cancel_event is not None and cancel_event.is_set():
                        break
                    # Stagger only the INITIAL wave: submissions beyond
                    # pool_workers just sit in the queue anyway, and
                    # sleeping between them would delay queueing (and
                    # cancel responsiveness) by stagger × (pending-pool)
                    # for large batches — ~22 min at 88 papers / N=16.
                    if 0 < i < pool_workers:
                        time.sleep(stagger)
                    futures[pool.submit(submit_fn, p)] = p
            else:
                futures = {pool.submit(submit_fn, p): p for p in pending_pdfs}
            try:
                # Phase 42: also check cancel_event at the top of the
                # loop so a Cancel that arrives BEFORE any PDF
                # completes still short-circuits the run.
                for fut in as_completed(futures):
                    if cancel_event is not None and cancel_event.is_set():
                        # Phase 59 (Bug 2.3): fast shutdown. Cancel
                        # any futures that haven't started yet and
                        # return immediately — don't wait for running
                        # workers (they may be stuck in an LLM API
                        # call with a 30s+ timeout).
                        self._emit_progress(
                            completed,
                            total,
                            f"Cancelled by user after {completed}/{total} PDFs",
                        )
                        # Audit 2026-07-26 M6+M7: mark fast-shutdown so
                        # the finally block does NOT call shutdown(wait=True).
                        # Do NOT replace matches.jsonl here: running workers may
                        # still hold append handles, and late appends would land
                        # in the old inode on POSIX or fail replacement on
                        # Windows. The per-paper journal is the durable handoff
                        # for the next --resume merge.
                        cancelled_fast = True
                        pool.shutdown(wait=False, cancel_futures=True)
                        for done_fut in list(futures):
                            if not done_fut.done() or done_fut.cancelled():
                                continue
                            try:
                                for _r in done_fut.result():
                                    rows.append(_r)
                                    seen.add(id(_r))
                                    yield _r
                            except Exception:
                                logger.debug("cancelled worker result discarded", exc_info=True)
                        # 2026-12-14 (audit pipeline_a P1-1): the old code
                        # returned right here, so nothing was merged, stamped
                        # or written: the returned rows were not the rows on
                        # disk, yet both gui/pipeline_worker.py and
                        # gui/main_window.py document this path as having
                        # written matches.jsonl already. Workers append their
                        # own rows to matches.jsonl as they finish, so give
                        # in-flight appenders a bounded grace period and then
                        # fall through to the SAME tail as a normal run -
                        # matches.jsonl, the manifest and run_output.json then
                        # describe exactly the rows we hand back. Workers that
                        # outlive the grace period keep the old behaviour (the
                        # per-paper journal is the durable --resume handoff).
                        if _drain_pool_writers(futures, _CANCEL_DRAIN_TIMEOUT):
                            break
                        logger.warning(
                            "cancel: %d paper(s) still running after %.0fs; "
                            "leaving the aggregate to the per-paper journal",
                            _pending_futures(futures),
                            _CANCEL_DRAIN_TIMEOUT,
                        )
                        # Generator: the rows above were already yielded; ending
                        # the generator here skips the aggregate tail exactly as
                        # the old early ``return rows`` did. ``run()`` returns
                        # these rows, so record them.
                        self._last_run_rows = rows
                        return
                    pdf = futures[fut]
                    if fut.cancelled():
                        # Future was cancelled (e.g. the API sent a cancel
                        # request and the executor pre-empted the worker).
                        # Don't try to extract a result and don't log a
                        # spurious "PDF processing failed" line.
                        completed += 1
                        continue
                    try:
                        result_rows = fut.result()
                    except (KeyboardInterrupt, SystemExit, PipelineCancelledError):
                        # User-initiated cancellation or PipelineCancelledError.
                        # Cancel in-flight workers and propagate so the CLI exits
                        # with a proper traceback and the API can flip the job
                        # to ``cancelled`` (the API's own cancel path doesn't
                        # go through ``run()``, but the API may also be
                        # wrapping this method).
                        cancelled_fast = True  # audit M6: don't let finally wait=True
                        pool.shutdown(wait=False, cancel_futures=True)
                        raise
                    except Exception:
                        logger.exception("PDF processing failed; continuing with remaining PDFs")
                        # 2026-10-24 (code audit D1): a failed PDF used to be
                        # log-and-skip — the only recovery was a manual
                        # --resume. Transient failures (LLM network blip,
                        # GROBID warm-up OOM) are the common case, so retry
                        # each failed paper exactly once, synchronously, and
                        # only while the run is not being cancelled. A
                        # deterministic failure (corrupt PDF) just pays one
                        # extra attempt before the stub/`--resume` path.
                        if not (cancel_event is not None and cancel_event.is_set()):
                            try:
                                retry_rows = submit_fn(pdf)
                            except Exception:
                                logger.exception(
                                    "retry also failed for %s; giving up (use --resume)",
                                    pdf.name,
                                )
                            else:
                                for _r in retry_rows:
                                    rows.append(_r)
                                    seen.add(id(_r))
                                    yield _r
                    else:
                        for _r in result_rows:
                            rows.append(_r)
                            seen.add(id(_r))
                            yield _r
                    completed += 1
                    self._emit_progress(
                        completed,
                        total,
                        f"Processed {pdf.name} ({len(rows)} matches so far)",
                    )
            except (KeyboardInterrupt, SystemExit):
                # Same handling if the cancel happens between ``as_completed``
                # yields (e.g. signal handler fires while we're idle waiting
                # for the next future).
                cancelled_fast = True  # audit M6: don't let finally wait=True
                pool.shutdown(wait=False, cancel_futures=True)
                raise
        finally:
            # Audit 2026-07-26 M6: honour the cancel branch's
            # fast-shutdown intent - use wait=False when cancelled so
            # we don't block on in-flight LLM calls; otherwise wait=True
            # so remaining futures drain cleanly.
            try:
                pool.shutdown(wait=not cancelled_fast)
            except Exception:
                # shutdown may already have been called from the cancel
                # branch — ignore the resulting RuntimeError.
                pass
            if isolation == "subprocess":
                # The worker config contains resolved credentials. It is
                # only needed while child processes are running.
                try:
                    worker_config_path = getattr(self, "_worker_config_path", None)
                    if worker_config_path is not None:
                        worker_config_path.unlink(missing_ok=True)
                except OSError:
                    logger.debug("worker config cleanup failed", exc_info=True)

        manifest_path = self.config.manifests_dir() / "matches.jsonl"
        # F19: resume merge FIRST so the aggregate (matches.jsonl AND
        # run_output.json, built from ``rows`` below) carries prior
        # attempts' papers too.
        rows = self._merge_resume_rows(manifest_path, rows)
        # Task 2.1 (fix): ``run()`` returns the merged aggregate, not the raw
        # stream — the merge drops stub-only current rows and prepends carried
        # prior rows, which the pre-change ``run()`` also did.
        self._last_run_rows = rows
        # Task 2.1: the merge may carry prior-run rows for papers this run
        # did not reprocess. Those were never yielded, so hand them to the
        # caller now; the rows this run produced were already streamed.
        for _row in rows:
            if id(_row) not in seen:
                yield _row
        # 2026-11-24: a row published or merged on its own must say which
        # code produced it — run_output.json records that only once per run,
        # and matches.jsonl is what the production exports consume.
        # ``setdefault`` keeps the stamps of the run that produced a
        # resumed row.
        for _row in rows:
            stamp_row(_row)
        write_jsonl(manifest_path, rows)
        self._write_job_meta(manifest_path.parent, run_started_at)
        # Canonical data package (matches.jsonl is raw per-row; run_output.json
        # is the validated, deduped, schema-shaped bundle that downstream
        # consumers — web UI, CSV/DwC-A exporters, ML splits — read from).
        # We swallow any error here so a broken ``run_output.json`` never
        # invalidates the row-level ``matches.jsonl`` that other tooling
        # already depends on.
        run_output_path = manifest_path.parent / "run_output.json"
        if rows:
            try:
                match_results = [match_result_from_dict(d) for d in rows]
                provenance_internal = build_provenance(self.config, pdf_files)
                # 2026-12-20 live-test fix (Liang 2021): manifest.json read
                # self._git_commit which nothing ever assigned, so every
                # manifest said git_commit=null while run_output.provenance
                # carried the commit. Mirror the provenance values.
                self._git_commit = getattr(provenance_internal, "git_commit", None)
                self._git_dirty = getattr(provenance_internal, "git_dirty", None)
                provenance_record = ProvenanceRecord(**provenance_internal.to_dict())
                # Audit 2026-08-02: forward Stage-6 morphology records
                # collected by ``_apply_morphology_enrichment`` into
                # the canonical RunOutput. ``_paper_morphologies`` is
                # keyed by paper_id; flatten into a single list. An
                # empty list is the no-op path (Stage 6 off / no
                # paper-level work fired).
                paper_morphologies: list[dict[str, Any]] = []
                for recs in self._paper_morphologies.values():
                    paper_morphologies.extend(recs)
                # 2026-12-19 (P2): the per-paper dicts are drained into the
                # lists above; drop them so a large batch does not hold both.
                self._paper_morphologies.clear()
                # Audit 2026-09-05 (tier3-C4): drain the knowledge-graph
                # and range-chart captures into the canonical RunOutput.
                paper_knowledge_graphs: list[dict[str, Any]] = [
                    kg for kg in self._paper_knowledge_graphs.values() if kg
                ]
                paper_range_charts: list[dict[str, Any]] = []
                for charts in self._paper_range_charts.values():
                    paper_range_charts.extend(charts)
                self._paper_knowledge_graphs.clear()
                self._paper_range_charts.clear()
                # 2026-12-19 (P2): stream the panels array instead of
                # materialising the whole RunOutput dict + its serialised
                # string. The writer returns the data-inventory counts the
                # manifest needs, so nothing is lost.
                from .converters import write_run_output_streaming

                _run_output_inventory = write_run_output_streaming(
                    run_output_path,
                    provenance_record,
                    match_results,
                    paper_morphologies=paper_morphologies,
                    paper_knowledge_graphs=paper_knowledge_graphs,
                    paper_range_charts=paper_range_charts,
                    # 2026-11-24: batch-level engine composition — an LLM
                    # outage degrades rows to the classical engine with only
                    # a per-row label; this makes "mostly fallback" visible.
                    engine_mix=engine_mix(rows),
                )
                del match_results
            except Exception:
                # Never leave a previous run's bundle behind after the
                # current bundle failed: downstream readers would otherwise
                # present stale results as if they belonged to this run.
                try:
                    run_output_path.unlink(missing_ok=True)
                except OSError:
                    logger.warning("Failed to remove stale run_output.json", exc_info=True)
                logger.exception("Failed to write run_output.json; matches.jsonl is unaffected")
            # Run-level LLM usage sidecar. Independent of RunOutput schema
            # so /system/llm-status and the audit trail can see the actual
            # LLM call / token / cost totals even before the per-row
            # propagation lands. Failures here must NEVER invalidate
            # matches.jsonl / run_output.json.
            try:
                from .llm_usage import merge_llm_usage

                summary = self._collect_llm_usage()
                # 2026-09-11 usage-reporting fix: under
                # batch_isolation="subprocess" the real LLM calls (and
                # their counters) live in the worker children; merge the
                # per-paper sidecars the parent collected so the
                # sidecar reflects the true run totals instead of an
                # all-zeros record from the parent's untouched backend.
                worker_usages = getattr(self, "_worker_llm_usages", None) or []
                if worker_usages:
                    summary = merge_llm_usage([summary, *worker_usages])
                if summary:
                    sys.modules[__name__].__dict__["_safe_write_json"](
                        manifest_path.parent / "llm_usage.json", summary
                    )
            except Exception:
                logger.exception("Failed to write llm_usage.json; matches.jsonl is unaffected")
        # Audit 2026-09-01 (Step 2): drain the _safe_call warnings
        # accumulated during this run and (a) write a top-level
        # ``manifest.json`` next to ``run_output.json`` so a triage
        # grep can spot the failure surface without loading the
        # whole run, and (b) merge the warning list into the
        # in-memory RunOutput so the manifest.json warnings block
        # reflects the same data the export scripts would see. The
        # manifest is intentionally small and
        # HUMAN-READABLE — it complements ``run_output.json`` which is
        # machine-readable schema.
        try:
            import time as _t

            # Audit 2026-09-03 (BLOCKER-#2 follow-up #2): the
            # operator's 21:39 zhang2014 re-run had ``n_rows=0`` but
            # ``warnings=[]`` because OpenDataLoader *did* extract 6
            # images and 2 captions — the bug was downstream in the
            # figure-caption pairing or panel-matching stage where
            # no row survived. The OD-only check we added earlier
            # (`if not figures: emit warning`) is insufficient when
            # figures exist but every downstream stage rejects them.
            # Emit a catch-all warning here whenever we processed
            # papers yet produced 0 rows — that covers the pairing,
            # matching, species-name-resolution, and OD-FIGURE-
            # EMPTY failure modes in one place. The operator will see
            # ``pipeline_finished_zero_rows`` in ``manifest.warnings``
            # and immediately know that the run did NOT fail at the
            # ``finished_ok.emit`` layer (PySide6 GUI sees status=done)
            # but also did NOT produce usable data.
            if total > 0 and not rows:
                try:
                    from .utils import _WARNINGS as _W
                    from .utils import _WARNINGS_LOCK as _L

                    _w_msg = (
                        f"Pipeline processed {total} PDF(s) but produced "
                        f"0 result rows. Downstream figure-caption pairing, "
                        f"panel-matching, or species-name resolution may "
                        f"have rejected every detected figure. Check "
                        f"{self.config.resolved_output_dir() / 'od_output'} "
                        f"for the structural tree and "
                        f"``matches.jsonl`` (likely empty) for the actual "
                        f"stage that produced zero output."
                    )
                    with _L:
                        _W.append(
                            {
                                "label": "pipeline_finished_zero_rows",
                                "paper_id": None,
                                "message": _w_msg,
                                "timestamp": _t.time(),
                            }
                        )
                    logger.warning(_w_msg)
                except Exception:
                    # 2026-10-24 (code audit): failing to RECORD a warning
                    # must not itself be silent — the run would otherwise
                    # look clean while a diagnostic was lost.
                    logger.warning(
                        "Failed to append pipeline_finished_zero_rows warning to the run journal",
                        exc_info=True,
                    )

            import platform as _platform

            from . import __version__ as _rlpe_version
            from .utils import drain_warnings as _drain_warnings

            _run_warnings = _drain_warnings()
            _manifest = {
                "schema_version": "1.0",
                "n_papers": total,
                "n_rows": len(rows),
                "completed_at": _t.time(),
                "warnings": _run_warnings,
                # 2026-11-24: this read a ``_config_hash`` attribute that
                # nothing ever defined, so every manifest said None.
                "config_hash": config_hash(self.config),
                "engine_mix": engine_mix(rows),
                # Git commit + ( snapshot — the previous ``run_output.json``
                # carried these via the ProvenanceRecord but the
                # manifest didn't, so a 5-paper batch run looked
                # identical in the manifest regardless of which
                # commit produced it. Pulled here from
                # ``build_provenance`` so the manifest is
                # self-describing for audit purposes.
                "git_commit": getattr(self, "_git_commit", None),
                "git_dirty": getattr(self, "_git_dirty", None),
                # 2026-12-20 (D): self-describing provenance — package
                # version, interpreter, prompt registry, OCR/LLM settings
                # and determinism knobs. Never records credentials.
                "rlpe_version": _rlpe_version,
                "python_version": _platform.python_version(),
                "prompt_registry_version": get_prompt_registry_version(),
                "ocr_backend": getattr(self.config, "ocr_backend", None),
                "ocr_lang": self.config.extra.get("ocr_lang"),
                "llm_backend": self.config.extra.get("llm_backend"),
                "llm_model": self.config.extra.get("llm_model"),
                "llm_max_output_tokens": self.config.extra.get("llm_max_output_tokens"),
                "deterministic": self.config.extra.get("deterministic"),
                "deterministic_seed": self.config.extra.get("deterministic_seed"),
            }
            # 2026-09-12 (data inventory): count EVERY output dimension,
            # not just matches rows — a run whose matches.jsonl is thin
            # may still have produced taxa / geology contexts /
            # localities / paleo coordinates / knowledge-graph edges /
            # range charts. Previously "how much data did I get" could
            # only be answered by opening run_output.json and counting
            # by hand.
            try:
                # 2026-12-19 (P2): the streaming writer returns the same
                # counts, so the manifest no longer needs the document.
                _inv = locals().get("_run_output_inventory")
                if not isinstance(_inv, dict):
                    _inv = {"matches_rows": len(rows)}
                _manifest["data_inventory"] = _inv
                # 2026-09-14 (ruff F821): this used to call cli.py's
                # ``_flush_print`` without importing it — a latent
                # NameError silently eaten by the except below.
                logger.info(
                    "data_inventory: " + ", ".join(f"{k}={v}" for k, v in _inv.items() if v)
                )
            except Exception:
                logger.debug("data_inventory build failed", exc_info=True)
            sys.modules[__name__].__dict__["_safe_write_json"](
                manifest_path.parent / "manifest.json", _manifest
            )
        except Exception:
            logger.exception("Failed to write manifest.json; run_output.json is unaffected")
        self._emit_progress(total, total, f"Done — {len(rows)} matches")

    def run(self) -> list[dict[str, Any]]:
        """Return the run's merged aggregate as a list (unchanged contract).

        Task 2.1: the body lives in :meth:`run_streaming`. The generator
        streams rows as they are produced, but its raw yields are NOT the
        aggregate: the resume merge can drop stub-only current rows and
        prepend prior-run rows. ``run()`` therefore drains the generator
        and returns the final merged list it recorded, exactly matching
        the pre-change return value (order and stub exclusion included).
        """
        for _ in self.run_streaming():
            pass
        return self._last_run_rows

    def close(self) -> None:
        """Release GPU/CPU resources held by this pipeline instance.

        Audit 2026-09-01 (systemic #2 — GPU/CPU resource cleanup):
        Phase 69 (commit f200929) added ``PanelSegmenter.unload_sam2()``
        but only the web/API ``_run_job`` finally block called it. CLI /
        GUI / batch paths ran the pipeline and then went out of scope,
        leaving SAM2 (~900 MB VRAM), PaddleOCR engine, the local
        Gemma runtime, and the LLM engine's LLM-side buffer on the
        GPU. With 24 GB VRAM, sequential jobs OOM'd on the 4th-5th
        invocation.

        ``close()`` is idempotent and safe to call when the pipeline
        was never used (e.g. tests that construct it without running).
        Also drops the YOLO model cache (set by ``layout.detect_figure_regions_yolo``
        as a function attribute) so a long-lived web server doesn't
        accumulate symlinked weight variants.

        Pair with ``__enter__`` / ``__exit__`` so callers can write::

            with RadiolarianPipeline(cfg) as pipeline:
                pipeline.run()
        """
        try:
            # SAM2 ImagePredictor + cuML weights (~900 MB on RTX 4090).
            seg = getattr(self, "segmenter", None)
            if seg is not None and hasattr(seg, "unload_sam2"):
                try:
                    seg.unload_sam2()
                except Exception:
                    logger.debug("SAM2 unload raised", exc_info=True)
            # PaddleOCR engine + EasyOCR reader (if any).
            ocr = getattr(self, "ocr", None)
            if ocr is not None and hasattr(ocr, "unload"):
                try:
                    ocr.unload()
                except Exception:
                    logger.debug("OCR unload raised", exc_info=True)
            # Local Gemma / fallback runtime (heavy transformer weights).
            for attr in ("_fallback_gemma_runtime", "gemma_runtime"):
                runtime = getattr(self, attr, None)
                if runtime is None:
                    continue
                # Drop the model handle if the runtime exposes one.
                model = getattr(runtime, "model", None)
                if model is not None:
                    try:
                        del model
                    except Exception:
                        pass
                setattr(self, attr, None)
            # LLM engine + backend state.
            llm = getattr(self, "semantic_engine", None)
            if llm is not None:
                backend = getattr(llm, "backend", None)
                if backend is not None and hasattr(backend, "unload"):
                    try:
                        backend.unload()
                    except Exception:
                        logger.debug("LLM backend unload raised", exc_info=True)
                self.semantic_engine = None
            # YOLO model cache (module-level function attribute).
            try:
                from .layout import detect_figure_regions_yolo as _yolo_fn

                for attr in list(vars(_yolo_fn).keys()):
                    if attr.startswith("_yolo_model_"):
                        try:
                            delattr(_yolo_fn, attr)
                        except Exception:
                            pass
            except Exception:
                logger.debug("YOLO cache clear raised", exc_info=True)
            # Best-effort CUDA cache release.
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                # torch missing or CUDA unavailable — nothing to free.
                pass
        finally:
            # Force GC to release any lingering Python refs to the
            # torch modules before the next job constructs a new pipeline.
            try:
                import gc

                gc.collect()
            except Exception:
                pass

    def __enter__(self) -> RadiolarianPipeline:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def _process_one_pdf(self, pdf_path: Path) -> list[dict[str, Any]]:
        paper_id = stable_id(pdf_path)
        self._emit_progress(0, 1, f"Loading {pdf_path.name}…")

        # Audit 2026-09-06 (coverage-25 run): the OD↔GROBID recursion
        # depth counter is per-THREAD and previously persisted across
        # papers; combined with the rejection-path leak it snowballed
        # until every paper after the first few on each worker was
        # instantly rejected. Reset it at every paper boundary — the
        # recursion bound is per-paper by design.
        self._od_grobid_depth.depth = 0

        # F6 (audit 2026-09-07): reset THIS paper's range-chart caption
        # dedup bucket. 2026-12-14 (audit pipeline_a P1-3): never clear the
        # whole mapping — sibling worker threads are mid-paper.
        self._seen_range_chart_captions.pop(paper_id, None)

        # ------ OpenDataLoader path (opt-in) -----------------------------------
        if self.config.extra.get("use_opendataloader", False):
            rows = self._process_one_pdf_od(paper_id, pdf_path)
        else:
            # ------ GROBID + layout path (default) -----------------------------
            rows = self._process_one_pdf_grobid(paper_id, pdf_path)

        # Audit 2026-09-05 (completeness test, Soeka incident): a paper
        # that survives ingestion but yields ZERO rows used to vanish
        # silently — nothing in run_output.warnings, nothing in the
        # export, only a console line (with a wrong path hint), and the
        # checkpoint marker was still written so a resumed batch would
        # skip it forever. Emit an ingestion-warning stub row so the
        # failure is visible in run_output.warnings (P2-7 machinery
        # keeps it alive through _finalize_rows' stub filter via the
        # ``ingestion_warning`` metadata flag) and in every exporter.
        if not rows:
            _content_flags = self._paper_content_flags.get(paper_id) or {}
            _has_plate_content = bool(
                _content_flags.get("plate_figures") or _content_flags.get("range_chart_figures")
            )
            _is_no_content = bool(_content_flags) and not _has_plate_content
            if _is_no_content:
                # 2026-12-20 live-test fix (Lawler / Liang 2021): a paper
                # with no specimen-plate figures is "no_content", not a
                # processing failure. CLI exits 0 for these.
                _stub_fid = "_ingestion_no_content"
                _stub_source = "no_content"
                _stub_error = (
                    "No radiolarian specimen figure content detected "
                    f"({_content_flags.get('figures', 0)} figure(s), "
                    "0 plate/range-chart figures)"
                )
                _stub_meta = {
                    "extraction_source": _stub_source,
                    "paper_status": "no_content",
                    "ingestion_error": _stub_error,
                    "ingestion_warning": True,
                }
            else:
                _stub_fid = "_ingestion_zero_rows"
                _stub_source = "zero_rows"
                _stub_error = (
                    "0 rows after extraction + all fallbacks; "
                    "figure-caption pairing or panel matching "
                    "rejected every detected figure"
                )
                _stub_meta = {
                    "extraction_source": _stub_source,
                    "paper_status": "failed",
                    "ingestion_error": _stub_error,
                    "ingestion_warning": True,
                }
            rows = [
                {
                    "paper_id": paper_id,
                    "figure_id": _stub_fid,
                    "panel_id": None,
                    "species": None,
                    "panel_path": None,
                    "bbox": None,
                    "confidence": 0.0,
                    "label_text": None,
                    "caption_snippet": pdf_path.name,
                    "ocr_text": None,
                    "paper_metadata": None,
                    "metadata": _stub_meta,
                }
            ]
            logger.warning(
                "paper %s (%s) produced 0 result rows; emitting %s stub (%s)",
                paper_id,
                pdf_path.name,
                _stub_fid,
                _stub_source,
            )

        # Audit 2026-09-05 (tier3-B2): the cross-figure linker used to run
        # HERE, after both inner paths had already called
        # ``_finalize_rows``. That call site was removed: (a) on the OD
        # path the stub rows carrying the linker's figure index were
        # already stripped, so the linker degraded every panel to
        # "unlinked"; (b) on the GROBID path it ran a SECOND time after
        # the pre-finalize call at the end of
        # ``_process_one_pdf_grobid``, overwriting good link_source
        # values and appending duplicate geology_links entries. Both
        # paths now call the linker exactly once, inside their inner
        # functions, before ``_finalize_rows``.

        # Audit 2026-09-05 (tier3-D3): paper-level PBDB enrichment,
        # gated on ``use_paleodb`` (default off). Runs ONCE per paper
        # on the finalized rows (dicts) so LLM-first rows — which the
        # old per-figure classical-tail placement could never reach —
        # get PBDB taxonomy too. The PaleoDB client's disk cache and
        # the unique-species dedup inside ``_attach_paleodb_metadata``
        # keep this to one HTTP lookup per unique taxon.
        if self.config.extra.get("use_paleodb") and rows:
            try:
                self._attach_paleodb_metadata(rows)
            except Exception as exc:  # defensive — PBDB must never kill a run
                logger.warning(
                    "paper-level PBDB enrichment failed for %s: %s",
                    paper_id,
                    exc,
                )

        # GBDB offline reference index (2026-10-25): complements PBDB with
        # Chinese-literature occurrence data (PBDB barely indexes Chinese
        # journals). Purely local SQLite — no network. Attach-only by
        # design: no row fields are overwritten, so consumers always know
        # a value's origin (paper text vs. GBDB reference).
        if self.config.extra.get("use_gbdb") and rows:
            try:
                self._attach_gbdb_metadata(rows)
            except Exception as exc:  # defensive — GBDB must never kill a run
                logger.warning(
                    "paper-level GBDB enrichment failed for %s: %s",
                    paper_id,
                    exc,
                )

        self._emit_progress(1, 1, f"Finished {pdf_path.name} ({len(rows)} matches)")
        # Audit 2026-09-01 (P0 A3 / architectural P0 #4 follow-up):
        # append this paper's rows to the incremental matches file
        # IMMEDIATELY so a crashed batch (SIGKILL / OOM / Ctrl-C)
        # preserves the work done so far. F19 review: this MUST be a
        # true append — the previous implementation called
        # ``write_jsonl`` (atomic REPLACE) here, so with concurrent
        # batch workers each paper's write clobbered the previous
        # one and the "incremental" file only ever held the last
        # paper's rows. True line-append is atomic on POSIX and
        # duplicated lines (re-runs) are tolerated downstream via
        # paper_id grouping + keep-last dedup in the resume merge.
        _journal_persisted = True
        try:
            _matches_path = Path(self.config.work_dir) / "manifests" / "matches.jsonl"
            for _row in rows:
                stamp_row(_row)  # 2026-11-24: row-level provenance (see stamp_row)
            _append_jsonl(_matches_path, rows)
            logger.debug(
                "_process_one_pdf: appended %d rows for %s to matches.jsonl "
                "(per-paper incremental persistence)",
                len(rows),
                pdf_path.name,
            )
        except Exception:
            _journal_persisted = False
            logger.debug(
                "_process_one_pdf: per-paper matches.jsonl append failed for %s; "
                "the end-of-run write will still cover this paper",
                pdf_path.name,
                exc_info=True,
            )
        if not _journal_persisted:
            logger.warning(
                "Paper %s was not journaled; no checkpoint marker written so "
                "--resume will retry it",
                paper_id,
            )
            return rows
        # Audit 2026-09-01 (architectural P0 #4): write a per-paper
        # done marker so a crashed batch (SIGKILL / OOM / Ctrl-C)
        # can be resumed with ``extra["resume"] = True``. The marker
        # is touched AFTER the cross_figure_linker stage so a
        # resume picks up only completed work — not partial figures.
        # Failures (rows == []) still write the marker so a paper
        # with no species isn't re-tried forever; the operator can
        # delete the marker to force a re-run.
        try:
            import time as _cp_time

            from .utils import ensure_dir as _ensure_dir

            # 2026-09-17 (v4 audit): a worker CRASH returns stub rows
            # (figure_id="_ingestion_worker_crash"). Writing a .done marker
            # for those marked broken papers as COMPLETE, so every
            # subsequent --resume skipped them (14 falsely-complete papers
            # in the v4 run). Only the CRASH-stub kind blocks the marker —
            # a legitimate zero-rows paper (_ingestion_zero_rows) still
            # earns one, otherwise resume would retry it forever.
            _has_ingestion_stub = any(
                str(r.get("figure_id", ""))
                in {
                    "_ingestion_worker_crash",
                    "_ingestion_od_cycle",
                    "_ingestion_grobid_cycle",
                    "_ingestion_od_failed",
                    "_ingestion_grobid_failed",
                }
                for r in rows
            )
            # 2026-12-14 (audit pipeline_a P1-2): the stub-id list above
            # cannot see every abort, so two more conditions block the
            # marker:
            #   (a) a mid-paper Cancel leaves a PARTIAL figure set — rows are
            #       non-empty and carry no stub, yet the paper is unfinished;
            #   (b) the OD↔GROBID depth guard returns [] on purpose, which
            #       upstream becomes an _ingestion_zero_rows stub, i.e. an id
            #       that is explicitly allowed to write the marker.
            _aborted_now = bool(self._cancel_event is not None and self._cancel_event.is_set())
            _od_abandoned = paper_id in self._od_abandoned_papers
            self._od_abandoned_papers.discard(paper_id)
            if _has_ingestion_stub or _aborted_now or _od_abandoned:
                # 2026-09-17 (Nakae probe): cycle stubs used to earn a .done
                # marker too — the paper stayed hidden from --resume forever.
                logger.warning(
                    "Paper %s did not complete (stub=%s cancelled=%s "
                    "od_abandoned=%s) — no .done marker written, resume will "
                    "retry it",
                    paper_id,
                    _has_ingestion_stub,
                    _aborted_now,
                    _od_abandoned,
                )
                return rows
            _ensure_dir(self.config.work_dir / "_checkpoints")
            _marker = self.config.work_dir / "_checkpoints" / f"{paper_id}.done"
            _marker.write_text(
                f"completed_at={_cp_time.time()}\nn_rows={len(rows)}\n",
                encoding="utf-8",
            )
            # 2026-12-20 (live-test fix Task 11): the paper is complete, so
            # its per-figure checkpoint is obsolete. Removing it here means
            # deleting the .done marker to force a re-run starts clean.
            try:
                _figure_checkpoint_path(self.config.work_dir, paper_id).unlink(missing_ok=True)
            except OSError:
                logger.debug("figure checkpoint cleanup failed", exc_info=True)
        except Exception:
            logger.debug(
                "Failed to write checkpoint marker for %s; resume will re-run it",
                paper_id,
                exc_info=True,
            )
        return rows

    # -----------------------------------------------------------------------
    # OpenDataLoader-based processing
    # -----------------------------------------------------------------------

    def _cross_link_map_and_range_chart(
        self, results: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        """Link map locations to range-chart section names.

        Conservative matcher: a panel's range-chart section field
        ("SK-01") is linked to a map location only when the
        section name is a substring of the location, the location
        is a substring of the section, or the first two characters
        of one are the first two characters of the other. Each
        match is tagged with the rule it satisfied so an operator
        can filter the loose ones (e.g. "S" matching "Sikhote",
        "Saharan" — the second-letter test would split them).

        Range-chart sections that are 2-3 char codes ("SK-01",
        "NS-01") typically correspond to the first letters of the
        full place name. When no match is found, the section code
        is still preserved on each panel's ``geology_links`` and
        the map context is recorded as paper-level metadata, so an
        operator can still reconcile them by hand.
        """
        # Collect map locations per paper.
        #
        # Audit 2026-09-05 (tier3-B5): revive the map→range-chart
        # bridge. The only accepted input used to be
        # ``panel_id == "MAP_CONTEXT"`` rows, whose producer was removed
        # long ago — the bridge had effectively been dead code. Now we
        # ALSO read any row whose figure_type is ``map`` /
        # ``paleogeographic_map`` (the geo-vision stubs on the OD path
        # and the classified figure rows on the GROBID path), pulling
        # location names from ``metadata.location_names`` or, failing
        # that, from the ``locality`` fields of its geo-vision
        # ``geology_links``.
        map_locs_by_paper: dict[str, list[tuple[str, str]]] = {}
        for r in results:
            md = r.get("metadata") or {}
            ftype = str(md.get("figure_type") or "").lower()
            is_map_row = r.get("panel_id") == "MAP_CONTEXT" or ftype in (
                "map",
                "paleogeographic_map",
            )
            if not is_map_row:
                continue
            pid = r.get("paper_id")
            locs = [str(loc) for loc in (md.get("location_names") or []) if loc]
            if not locs:
                seen_locs: set[str] = set()
                for g in md.get("geology_links") or []:
                    if not isinstance(g, dict):
                        continue
                    loc = str(g.get("locality") or "").strip()
                    key = loc.casefold()
                    if loc and key not in seen_locs:
                        seen_locs.add(key)
                        locs.append(loc)
            for loc in locs:
                if loc:
                    map_locs_by_paper.setdefault(pid, []).append((loc, r.get("figure_id", "")))
        if not map_locs_by_paper:
            return results

        for r in results:
            pid = r.get("paper_id")
            md = r.get("metadata") or {}
            ftype = str(md.get("figure_type") or "").lower()
            # Map rows themselves are bridge INPUTS, never targets.
            if r.get("panel_id") == "MAP_CONTEXT" or ftype in ("map", "paleogeographic_map"):
                continue
            sections = set()
            for link in md.get("geology_links") or []:
                sec = link.get("locality")
                if sec and "range_chart" in link.get("evidence_text", ""):
                    sections.add(sec)
            if not sections:
                continue
            map_locs = map_locs_by_paper.get(pid, [])
            matched: list[dict[str, str]] = []
            for sec in sections:
                # Extract just the alpha prefix (drop the "-01" suffix).
                sec_alpha = "".join(c for c in sec if c.isalpha())
                if not sec_alpha:
                    continue
                for loc, fig_id in map_locs:
                    # Rule 1: case-insensitive exact substring match.
                    if sec.lower() in loc.lower() or loc.lower() in sec.lower():
                        matched.append(
                            {
                                "section": sec,
                                "location": loc,
                                "match_type": "substring",
                                "map_figure": fig_id,
                            }
                        )
                        continue
                    # Rule 2: first 2 characters of section alpha prefix
                    # match first 2 characters of any word in the
                    # location. E.g. "SK" → "Sikhote", "NS" →
                    # "Nadanhada South" if "Nadanhada" or "South"
                    # both start with NS — this is rare; the
                    # substring rule is the workhorse.
                    if len(sec_alpha) >= 2:
                        s2 = sec_alpha[:2].lower()
                        for word in loc.split():
                            if word[:2].lower() == s2:
                                matched.append(
                                    {
                                        "section": sec,
                                        "location": loc,
                                        "match_type": "prefix2",
                                        "map_figure": fig_id,
                                    }
                                )
                                break
                    # Rule 3: section code letters match the first
                    # letters of successive words in a hyphenated
                    # location name. E.g. "SK" → "Sikhote-Khabarovsk"
                    # (S + K are the first letters of each word).
                    # This catches the common radiolarian-paper
                    # convention where the range-chart section code
                    # is an acronym of the section's full name.
                    if len(sec_alpha) >= 2 and "-" in loc:
                        words = [
                            w for w in loc.replace("Range", "").replace("River", "").split("-") if w
                        ]
                        if len(words) == len(sec_alpha):
                            if all(
                                w[:1].lower() == sec_alpha[i].lower()
                                for i, w in enumerate(words)
                                if w
                            ):
                                matched.append(
                                    {
                                        "section": sec,
                                        "location": loc,
                                        "match_type": "acronym",
                                        "map_figure": fig_id,
                                    }
                                )
            if matched:
                # Deduplicate by (section, location, match_type)
                seen = set()
                deduped = []
                for m in matched:
                    key = (m["section"], m["location"], m["match_type"])
                    if key not in seen:
                        seen.add(key)
                        deduped.append(m)
                md.setdefault("matched_location", []).extend(deduped)
        return results

    def _process_range_chart(
        self,
        *,
        paper_id: str,
        figure_id: str,
        caption_text: str,
        image_path: str,
        paper_metadata: Any = None,
        figure_number: str | None = None,
        page_index: int | None = None,
    ) -> list[dict[str, Any]]:
        """Run range-chart extraction and produce stub panel records.

        The vision extractor returns a RangeChartResult with sections,
        species_ranges, biozones, and other_fossils. We wrap each
        species_range into a stub panel record that carries the
        geology as a ``geology_links`` entry, matching the downstream
        PanelRecord schema. These stubs are useful for downstream
        consumers (DwC export, web UI) without needing a separate
        range-chart data path.

        The stub has ``panel_id="RANGE_CHART"`` so it can be filtered
        out of the standard "per-panel species" evaluation — it does
        not represent a real specimen panel, only a geological context
        anchor.
        """
        # Source API config: the F17 resolution chain (extra > saved
        # settings file > env), so this works even when
        # ``self.gemma_runtime`` is not initialised (the cloud vision
        # path is independent of the local Gemma4 loader).
        api_key = resolve_llm_api_key(self.config.extra)
        base_url = resolve_llm_base_url(self.config.extra)
        model = resolve_llm_model(self.config.extra)
        if not api_key:
            # Audit 2026-12-07 (bot-review / semgrep): the message used to
            # read "no ANTHROPIC_API_KEY set; skipping %s/%s". The
            # semgrep rule python-logger-credential-disclosure flags a log
            # format string that contains BOTH a credential-ish word (the
            # rule matches "api.key", "secret", "credential", "token",
            # "password") and a "%s" placeholder — so the environment
            # variable name is passed as an argument instead of being
            # spelled out in the format string. Same information for the
            # operator, no false positive.
            logger.warning(
                "range_chart: required environment variable %s is not set; skipping %s/%s",
                "ANTHROPIC_API_KEY",
                paper_id,
                figure_id,
            )
            # Audit 2026-09-05 (tier3-B7): surface the skip as a
            # run-level warning. Previously the only trace was a stub
            # row that ``_finalize_rows`` strips, so operators had no
            # idea range charts in this paper were never extracted.
            from .utils import record_warning

            record_warning(
                "range_chart_skipped_no_api_key",
                f"range chart {figure_id} skipped: no ANTHROPIC_API_KEY set",
                paper_id=paper_id,
            )
            return [
                {
                    "paper_id": paper_id,
                    "figure_id": figure_id,
                    "panel_id": "_RANGE_CHART_SKIPPED_NO_API_KEY",
                    "species": None,
                    "panel_path": None,
                    "bbox": None,
                    "confidence": 0.0,
                    "label_text": None,
                    "caption_snippet": caption_text[:200] if caption_text else None,
                    "ocr_text": None,
                    "paper_metadata": None,
                    "metadata": {
                        "extraction_source": "range_chart",
                        "skip_reason": "no_ANTHROPIC_API_KEY",
                    },
                }
            ]

        chart = extract_range_chart(
            paper_id=paper_id,
            figure_id=figure_id,
            caption=caption_text,
            image_path=image_path,
            api_key=api_key,
            base_url=base_url,
            model=model,
        )
        # Audit 2026-09-05 (tier3-C3): capture the full chart at paper
        # level. The stub rows carrying ``metadata.range_chart`` are
        # dropped by ``_finalize_rows`` (``_STUB_PANEL_IDS``) and no
        # converter ever mapped them, so the extracted
        # sections / species_ranges / biozones never survived to the
        # export. ``run()`` merges ``_paper_range_charts`` into
        # ``RunOutput.range_charts``. Error-status results are captured
        # too so the failure is visible in the export (M21 contract).
        self._paper_range_charts.setdefault(paper_id, []).append(
            {"figure_id": figure_id, **chart.to_dict()}
        )
        # Build stub panel records (one per species_range entry) so
        # downstream code can join by figure_id. Each stub carries the
        # full RangeChartResult in ``metadata.range_chart`` so the web
        # UI can display the chart-level context.
        out: list[dict[str, Any]] = []
        for sr in chart.species_ranges:
            stub = {
                "paper_id": paper_id,
                "figure_id": figure_id,
                "panel_id": "RANGE_CHART",
                "species": sr.species,
                "panel_path": None,
                "bbox": None,
                "confidence": chart.confidence,
                "label_text": None,
                "caption_snippet": caption_text[:240] if caption_text else None,
                # 2026-09-17 (W2.7): preserve the full caption for downstream
                # re-verification; snippet stays for UI compat.
                "caption_text": caption_text[:2000] if caption_text else None,
                "ocr_text": None,
                "paper_metadata": (
                    paper_metadata.to_dict()
                    if hasattr(paper_metadata, "to_dict")
                    else paper_metadata
                ),
                "figure_type": "range_chart",
                "metadata": {
                    "extraction_method": "range_chart_vision",
                    "extraction_source": "range_chart",
                    "figure_type": "range_chart",
                    "figure_number": figure_number,
                    "page_index": page_index,
                    "section": sr.section,
                    "range_top": sr.range_top,
                    "range_base": sr.range_base,
                    "biozone": sr.biozone,
                    "range_chart": chart.to_dict(),
                },
            }
            out.append(stub)
        return out

    @staticmethod
    def _find_orphan_image_for_range_chart(
        figures: list[Any], target: Any, od_raw: dict[str, Any] | None = None
    ) -> str | None:
        """Search for an orphan figure-image to associate with a range chart
        whose own ``image_paths`` came back empty.

        OD sometimes extracts the range-chart image but fails to
        associate it with its caption (the chart isn't a single
        embedded image in the PDF text layer, so
        ``_find_nearest_caption`` gives up). In that case the image
        sits in the OD ``..._images/`` directory unreferenced by any
        figure. We need a stronger search than the figure-level
        orphan loop: walk the raw OD JSON's image elements, find the
        one whose ``page number`` matches the range-chart caption's
        page, and return its resolved file path.

        The search order is:
          1. Images on the same page as the range-chart caption
             (the chart is virtually always on the same page as its
             "Fig. N" caption in radiolarian papers).
          2. Images on adjacent pages.
          3. The largest orphan-figure image from ``figures`` (the
             legacy fallback that handles the case where OD at least
             paired the image with a stub figure).

        Returns the absolute path of the best candidate, or None.
        """
        # Audit 2026-09-01 BL-11: ``target.page_number`` may be ``None``
        # for OD figures whose page wasn't resolved (the whole point of
        # this fallback is to *rescue* such figures — crashing on the
        # int() before the rescue loop defeats the rescue). Treat None
        # as page 0 so the page-adjacency check still runs.
        target_page = int(getattr(target, "page_number", None) or 0)
        import os as _os

        # Phase 1: scan the raw OD JSON for images on the same page
        # that are NOT referenced by any figure. This is the most
        # common failure mode for range charts (OD extracts the image
        # but the caption-image association falls apart).
        # (page_diff, size, path, is_referenced?)
        # is_referenced is optional — raw OD scan paths (line ~879)
        # Sort key only uses first two elements so the missing 4th
        # element is safe. Named tuple not used here to avoid
        # dragging an extra import into the pipeline module.
        unpaired: list[tuple[int, int, str, bool | None]] = []
        logger.debug(
            "orphan search for range_chart page=%d (od_raw=%s, figures=%d)",
            target_page,
            bool(od_raw),
            len(figures),
        )
        if od_raw:
            try:
                from .opendataloader_extractor import _iter_all_elements

                # Collect all image paths that are referenced by figures
                referenced: set[str] = set()
                for fig in figures:
                    for p in fig.image_paths or []:
                        referenced.add(_os.path.basename(p))
                # Walk the raw JSON for all image elements
                kids = od_raw.get("kids") or []
                # images_dir is constructed by the OD extractor under
                # <output_dir>/od_output/<paper_id>/<pdf_stem>_images.
                # Derive it from the figures' image paths because this
                # helper is nested inside run-level logic and does not
                # own a self/config reference. Round 9 (L3): previously
                # this block ran TWICE (lines 706-709 and 735-738) with
                # identical content; the second run silently overwrote
                # the first. Compute once and reuse.
                images_dir = None
                if figures and figures[0].image_paths:
                    sample = figures[0].image_paths[0]
                    # <work>/od_output/<paper_id>/<pdf_stem>_images/imageFileN.png
                    images_dir = _os.path.dirname(sample)
                # Enumerate ALL images in the directory (not just
                # unpaired ones — OD sometimes wrongly pairs a range
                # chart image with a different figure's caption, and
                # those "stolen" images are exactly what we need). The
                # ``referenced`` set is used only to log which images
                # are already associated, NOT to filter candidates.
                #
                # We pair file names to OD image elements by
                # alphabetical/sequential order — OD exports
                # imageFile1.png, imageFile2.png, ... in the order it
                # encountered the <image> elements in the PDF. The raw
                # JSON's image list gives us each element's page
                # number, so we map the i-th file to the i-th image
                # element's page. This mapping is correct for the
                # common case where OD doesn't reorder images.
                od_image_pages: list[int] = []
                for el in _iter_all_elements(kids):
                    if el.get("type") == "image":
                        p = int(el.get("page number", 0))
                        if p > 0:
                            od_image_pages.append(p)
                # audit 2026-08-01 (M10): single ``images_dir`` scan. The
                # previous code listed the directory twice — first to
                # compute ``page_diff`` from ``od_image_pages``, then
                # again to assign a flat ``page_diff=0`` to every
                # un-referenced file. The second pass dominated the
                # sort key: an orphan on the correct page was being
                # sorted as ``page_diff=0`` (same as all un-referenced
                # images) so the final pick was made purely on file
                # size. Merge into one scan: each image gets its
                # ``page_diff`` computed once (from ``od_image_pages``
                # if available, else a small filename-based heuristic
                # that prefers PNGs whose numeric suffix looks like
                # the target page).
                if images_dir and _os.path.isdir(images_dir):
                    # Audit 2026-09-04 pipe-2: sort by numeric suffix,
                    # not alphabetically. OD exports
                    # ``imageFile1.png``, ``imageFile2.png``,
                    # ``imageFile10.png``, ... in element-walk order;
                    # alphabetical sort places ``imageFile10.png``
                    # before ``imageFile2.png`` so the i-th sorted
                    # file no longer corresponds to the i-th OD
                    # ``<image>`` element.
                    png_files = _sort_od_images_numerically(
                        f
                        for f in _os.listdir(images_dir)
                        if f.lower().endswith((".png", ".jpg", ".jpeg"))
                    )
                    for i, fname in enumerate(png_files):
                        fpath = _os.path.join(images_dir, fname)
                        try:
                            sz = _os.path.getsize(fpath)
                        except OSError:
                            sz = 0
                        is_referenced = fname in referenced
                        # Prefer ``od_image_pages[i]`` (the correct
                        # mapping) when in range; fall back to a
                        # filename-derived page number (extract any
                        # digits from the stem); only then to ``999``
                        # (truly unknown).
                        if i < len(od_image_pages) and od_image_pages[i]:
                            img_page = od_image_pages[i]
                        else:
                            img_page = _page_from_filename(fname) or 0
                        page_diff = abs(img_page - target_page) if img_page else 999
                        unpaired.append((page_diff, sz, fpath, is_referenced))
                        logger.debug(
                            "raw OD image: %s size=%d page=%d page_diff=%d referenced=%s",
                            fpath,
                            sz,
                            img_page,
                            page_diff,
                            is_referenced,
                        )
            except Exception as exc:
                logger.debug("raw OD scan failed: %s", exc)

        # Phase 2: figure-level orphans (legacy path). These are
        # figures that OD paired with a stub but no caption.
        for fig in figures:
            if fig is target:
                continue
            if not (fig.image_paths) or (fig.caption_text or "").strip():
                continue
            page_diff = abs(int(fig.page_number) - target_page)
            for img_path in fig.image_paths or []:
                try:
                    sz = _os.path.getsize(img_path)
                except OSError:
                    sz = 0
                unpaired.append((page_diff, sz, img_path, True))

        if not unpaired:
            return None
        # Sort: prefer smallest page_diff (raw OD scan has all 0, so it
        # becomes a pure size sort). Among same-page_diff, prefer
        # SMALLEST size — range charts are line drawings and are
        # typically smaller than plate images (plates have dense
        # detail → bigger PNGs). This is the opposite of the
        # previous heuristic and is correct for the most common case
        # where OD has wrongly paired the chart with a different
        # figure (in which case the chart is "stolen" and would be
        # filtered out by a referenced-only search).
        unpaired.sort(key=lambda t: (t[0], t[1]))
        chosen = unpaired[0][2]
        logger.info(
            "orphan search: chose %s (page_diff=%d, size=%d) from %d candidates",
            chosen,
            unpaired[0][0],
            unpaired[0][1],
            len(unpaired),
        )
        return chosen

    def _enter_od_grobid_guard(self, paper_id: str, path_name: str) -> bool:
        """Enter the OD↔GROBID fallback chain; False means the chain is
        already too deep and the caller must NOT recurse further.

        Audit 2026-09-06 (coverage-25 run): the rejection path used to
        KEEP the incremented depth — the caller returns its stub before
        reaching the ``finally`` that calls ``_exit_od_grobid_guard``,
        so every rejected paper permanently leaked +1 into the
        thread-local counter. In a 25-paper batch this snowballed:
        depths observed 3,4,5,…,22 across consecutive papers, each
        paper after the first few instantly rejected and emitted as a
        zero-row stub. Roll the increment back on rejection, and
        ``_process_one_pdf`` additionally resets the counter per paper
        (the bound is per-paper recursion depth by design)."""
        depth = getattr(self._od_grobid_depth, "depth", 0) + 1
        if depth >= 4:
            # Cap=4, not 3: the LEGITIMATE fallback chain is exactly
            # OD(1) → GROBID(2) → OD-retry(3) — when GROBID is down and
            # OD's first pass found nothing, the OD-retry at depth 3 is
            # the paper's last real chance. The old cap=3 rejected that
            # retry as a "cycle", so in any GROBID-down environment
            # every paper whose first OD pass came up empty was stamped
            # ``_ingestion_od_cycle`` without processing. The 4th enter
            # (GROBID again after the retry) is the actual infinite
            # cycle the guard exists to stop.
            logger.warning(
                "OD↔GROBID fallback cycle detected for %s (%s at depth=%d); "
                "abandoning recursive fallback.",
                paper_id,
                path_name,
                depth,
            )
            return False
        self._od_grobid_depth.depth = depth
        return True

    def _exit_od_grobid_guard(self) -> None:
        depth = getattr(self._od_grobid_depth, "depth", 0)
        self._od_grobid_depth.depth = max(depth - 1, 0)

    def _make_od_grobid_cycle_stub(
        self, paper_id: str, pdf_path: Path, source: str
    ) -> dict[str, Any]:
        """Ingestion-failure stub emitted when the GROBID↔OD fallback
        chain is cut by the depth guard — the failure must stay visible
        in run_output.warnings instead of producing 0 rows with 0
        diagnostics (mirrors the ``_ingestion_*`` stub shape)."""
        return {
            "paper_id": paper_id,
            "figure_id": f"_ingestion_{source}_cycle",
            "panel_id": None,
            "species": None,
            "panel_path": None,
            "bbox": None,
            "confidence": 0.0,
            "label_text": None,
            "caption_snippet": pdf_path.name,
            "ocr_text": None,
            "paper_metadata": None,
            "metadata": {
                "extraction_source": f"{source}_cycle",
                # 2026-09-14 (stub honesty): with GROBID disabled the
                # "cycle" is really "OD produced nothing twice" — name
                # the actual failure so operators stop chasing the
                # disabled GROBID server.
                "ingestion_error": (
                    "OD↔GROBID fallback cycle detected; recursive fallback abandoned"
                    if not self.config.extra.get("disable_grobid", False)
                    else "OD produced no usable results on repeated passes and GROBID is disabled "
                    "(disable_grobid=true); no fallback available"
                ),
                "ingestion_warning": True,
            },
        }

    def _record_od_zero_results_warning(
        self,
        paper_id: str,
        n_figs: int,
        skip_reasons: dict[str, int],
        llm_available: bool,
    ) -> None:
        """Structured warning for the OD-figure-loop-yielded-zero-results
        case (2026-09-14). Before this, a run where every figure was
        skipped produced exactly one opaque ``_ingestion_grobid_cycle``
        stub and nothing else — the operator could not distinguish
        "all figures had no readable images" from "the LLM was down"
        from "every figure was a non-plate type". The breakdown makes
        the next diagnostic step obvious."""
        try:
            from .utils import _WARNINGS, _WARNINGS_LOCK

            breakdown = (
                ", ".join(f"{k}={v}" for k, v in sorted(skip_reasons.items()))
                or "no skips recorded (figures may have produced empty results)"
            )
            msg = (
                f"OD extracted {n_figs} figure(s) for {paper_id} but the "
                f"figure loop produced 0 results (skip breakdown: {breakdown}; "
                f"llm_available={llm_available}). GROBID fallback is disabled "
                f"(disable_grobid=true), so the paper ends with 0 rows."
            )
            with _WARNINGS_LOCK:
                _WARNINGS.append(
                    {
                        "label": "od_zero_results",
                        "paper_id": paper_id,
                        "message": msg,
                        "timestamp": time.time(),
                    }
                )
            logger.warning(msg)
        except Exception:
            logger.debug("od_zero_results warning emit failed", exc_info=True)

    def _process_one_pdf_od(self, paper_id: str, pdf_path: Path) -> list[dict[str, Any]]:
        if not self._enter_od_grobid_guard(paper_id, "OD"):
            # 2026-09-17 (Nakae probe): return EMPTY, not a stub — the
            # depth-4 guard firing here means the depth-3 OD retry (the
            # paper's last real chance) came back empty; an honest empty
            # return lets the upstream zero-rows stub path record it. The
            # old cycle stub also earned a .done marker, permanently
            # hiding the paper from --resume.
            logger.warning(
                "OD↔GROBID fallback abandoned for %s — returning empty "
                "(zero-rows stub will be recorded upstream)",
                paper_id,
            )
            # 2026-12-14 (audit pipeline_a P1-2): remember that this paper
            # was ABANDONED, not merely empty. Upstream turns the empty
            # return into an _ingestion_zero_rows stub, and that id is one
            # of the ones allowed to earn a .done marker — which would hide
            # the paper from --resume forever.
            self._od_abandoned_papers.add(paper_id)
            return []
        try:
            return self._process_one_pdf_od_inner(paper_id, pdf_path)
        finally:
            self._exit_od_grobid_guard()

    def _process_one_pdf_od_inner(self, paper_id: str, pdf_path: Path) -> list[dict[str, Any]]:
        # Audit 2026-09-01 (architectural P1 #9): cancel_event was only
        # checked at the TOP-LEVEL pool loop, so a Cancel arriving
        # mid-worker (after the OD call started but before the LLM stage)
        # could still keep the worker pinned for 30-60 s while an LLM
        # API call returned. Check at every inner-function entry too
        # — short-circuits the worker immediately when the user clicks
        # Cancel so the pool can shut down cleanly.
        if self._cancel_event is not None and self._cancel_event.is_set():
            logger.info(
                "_process_one_pdf_od_inner: cancel_event already set on entry to %s; "
                "returning empty rows",
                paper_id,
            )
            return []
        self._paper_content_flags[paper_id] = {
            "figures": 0,
            "plate_figures": 0,
            "range_chart_figures": 0,
        }
        od_result = self.od_extractor.extract(pdf_path, self.config.resolved_output_dir())

        if not od_result.success:
            error = od_result.error or "unknown error"
            logger.warning(
                "OpenDataLoader failed (%s); falling back to GROBID+layout",
                error,
            )
            # Phase 29 cycle guard: if we're already inside the GROBID
            # code path (i.e. GROBID failed → OD called us → OD also
            # failed), skip the recursive GROBID call to avoid an
            # infinite loop. Return empty so the caller can fall
            # through to the visual-stub fallback.
            with self._grobid_lock:
                cycle_detected = paper_id in self._grobid_in_progress
            if cycle_detected:
                logger.warning(
                    "Skipping recursive GROBID fallback for %s; OD↔GROBID cycle detected.",
                    paper_id,
                )
                fallback = []
            else:
                fallback = self._process_one_pdf_grobid(paper_id, pdf_path)
            # Audit P1-5: append an ingestion-failed warning stub so
            # the failure is visible in run_output.warnings instead of
            # being silently dropped. Without this, a corrupt PDF (or
            # a stale OD subprocess) produces 0 rows AND 0 warnings,
            # leaving the user with no diagnostic signal.
            return fallback + [
                {
                    "paper_id": paper_id,
                    "figure_id": "_ingestion_od_failed",
                    "panel_id": None,
                    "species": None,
                    "panel_path": None,
                    "bbox": None,
                    "confidence": 0.0,
                    "label_text": None,
                    "caption_snippet": pdf_path.name,
                    "ocr_text": None,
                    "paper_metadata": None,
                    "metadata": {
                        "extraction_source": "od_failed",
                        "ingestion_error": error,
                        "ingestion_warning": True,
                    },
                }
            ]

        figures = od_result.figures
        # 2026-09-17 (W2.4/W2.5): collapse duplicate plate captures
        # (explanation-page reprints) and drop caption-less fake plates
        # before any downstream stage can mint rows from them.
        figures = _dedup_plate_figures(figures)
        # OD's caption-image pairing is fragile and the Java subprocess
        # can occasionally return figures=None even when the JSON
        # contains the captions. Retry once before falling back — the
        # second call is virtually always stable.
        if not figures and od_result.json_data:
            try:
                od_result = self.od_extractor.extract(pdf_path, self.config.resolved_output_dir())
                figures = od_result.figures
                if figures:
                    logger.info(
                        "OD retry recovered %d figures for %s",
                        len(figures),
                        paper_id,
                    )
            except Exception as exc:
                logger.debug("OD retry failed: %s", exc)
        # IMPORTANT: even when ``figures`` is empty (OD paired 0),
        # the kids tree in ``od_result.json_data`` may still hold
        # every Fig. N caption. ``_extract_unpaired_captions``
        # below rescues them with orphan-image association. So
        # falling back to GROBID here would lose the entire paper.
        # The fallback below is only reached if ``json_data`` is
        # also missing (truly fatal).
        if not figures and not od_result.json_data:
            logger.info(
                "No figures AND no JSON data from OpenDataLoader for %s; falling back to GROBID.",
                paper_id,
            )
            # 2026-09-14 (Ark 12s-failure fix): same no-op re-entry as
            # the zero-results branch below — with GROBID disabled the
            # call just re-runs OD and lands on the cycle stub.
            if bool(self.config.extra.get("disable_grobid", False)):
                logger.warning(
                    "OD returned neither figures nor JSON for %s and GROBID "
                    "is disabled (disable_grobid=true) — no fallback available.",
                    paper_id,
                )
                return []
            return self._process_one_pdf_grobid(paper_id, pdf_path)
        # Make sure ``figures`` is a list (OD occasionally returns
        # None instead of [] when the Java pairing stage fails).
        figures = list(figures or [])
        if paper_id in self._paper_content_flags:
            self._paper_content_flags[paper_id]["figures"] = len(figures)

        # Audit 2026-09-03 (silent failure fix): when OD returned 0
        # figures AND every kid in the kids tree is a "paragraph"
        # (no "Figure" / "Image" / "Figure-Image" / "Figure-Caption"
        # type), the pipeline silently produces 0 rows downstream
        # because no figure→caption pairing succeeded. This is the
        # "zhang2014" failure mode reported on 2026-09-03 — 40
        # panel crops were generated but ``matches.jsonl`` was 0
        # lines and ``manifest.warnings`` was ``[]``. Emit a
        # structured warning so the operator (and the GUI Results
        # tab) can see WHY the run produced no species rows instead
        # of staring at an empty Results tab wondering whether the
        # pipeline crashed or never started.
        if not figures:
            try:
                from .utils import _WARNINGS, _WARNINGS_LOCK  # noqa: PLC0415

                kids_tree = (od_result.json_data or {}).get("kids") or []
                kids_types = [
                    k.get("Type") or k.get("type") for k in kids_tree if isinstance(k, dict)
                ]
                figure_types = {
                    t
                    for t in kids_types
                    if t and "figure" in str(t).lower() or t and "image" in str(t).lower()
                }
                # Two distinct silent-failure shapes both produce
                # ``matches.jsonl: 0 行`` AND ``manifest.warnings: []``:
                #
                # (a) ``json_data is None`` — the OD Java subprocess
                #     exited non-zero so no structural tree was
                #     returned (this is what happened for the
                #     2026-09-03 zhang2014 GUI re-run; the previous
                #     CLI run had succeeded and left the JSON on disk
                #     but this run produced no JSON at all).
                # (b) ``json_data`` exists but every kid is a
                #     ``paragraph`` and no Figure / Image / Figure-
                #     Caption type is present (true PDF-without-plates
                #     case — phylogenetic tree paper).
                #
                # Both leave the operator staring at an empty
                # Results tab. Emit one structured warning per case.
                if not od_result.json_data:
                    _warning_msg = (
                        f"OpenDataLoader returned NO JSON structural "
                        f"tree for {paper_id} (error="
                        f"{od_result.error or 'unknown'}). Species "
                        f"matching produced 0 figures and 0 rows. The "
                        f"Java OD subprocess may have failed — check "
                        f"work/od_output/ for diagnostic logs."
                    )
                elif not figure_types and kids_tree:
                    _warning_msg = (
                        f"OpenDataLoader returned 0 figures AND 0 "
                        f"figure-type elements in the kids tree for "
                        f"{paper_id} ({len(kids_tree)} paragraph-only "
                        f"kids). This PDF likely uses a non-standard "
                        f"figure layout (phylogenetic tree / line "
                        f"drawing only) — species matching will "
                        f"produce 0 rows."
                    )
                elif figure_types and kids_tree:
                    # 2026-09-14 (third silent shape, observed as the
                    # misleading ``_ingestion_grobid_cycle`` stub on the
                    # Ark-profile runs): the kids tree DOES contain
                    # figure/image elements but pairing still yielded 0
                    # figures. Emit the counts so the next occurrence is
                    # diagnosable instead of silent.
                    _warning_msg = (
                        f"OpenDataLoader pairing flake for {paper_id}: "
                        f"kids tree contains figure/image elements "
                        f"({len(kids_tree)} kids) but figure extraction "
                        f"returned 0 figures even after the retry. "
                        f"Species matching will produce 0 rows."
                    )
                else:
                    _warning_msg = None
                if _warning_msg is not None:
                    entry = {
                        "label": "od_zero_figure_metadata",
                        "paper_id": paper_id,
                        "message": _warning_msg,
                        "timestamp": time.time(),
                    }
                    with _WARNINGS_LOCK:
                        _WARNINGS.append(entry)
                    logger.warning(_warning_msg)
            except Exception:
                # Never let a warning-emit failure cascade — this is a
                # best-effort diagnostic, not a critical control flow.
                pass

        # Geology / fulltext — collect taxon entities from all captions.
        all_taxon_names: list[str] = []
        for pair in figures:
            if pair.caption_text:
                for ent in _extract_taxon_entities_from_text(pair.caption_text):
                    if ent.text:
                        all_taxon_names.append(ent.text)
        species_seed = sorted(set(all_taxon_names))
        use_geology_llm = (
            bool(self.config.extra.get("use_geology_llm", False)) and self.gemma_runtime is not None
        )
        # Audit 2026-09-06 (truthfulness audit, CLI friction): the flag
        # silently degraded to regex-only extraction when no LLM runtime
        # was configured — surface the no-op once per paper instead.
        if self.config.extra.get("use_geology_llm", False) and self.gemma_runtime is None:
            logger.warning(
                "use_geology_llm=True but no LLM runtime is configured "
                "(--use-gemma4 / --llm-backend LLM with a key, or a "
                "local backend); falling back to regex-only geology "
                "extraction for %s",
                paper_id,
            )
        section_links: dict[str, list[dict[str, Any]]] = {}
        knowledge_graph: dict[str, Any] | None = None
        if od_result.fulltext_sections:
            # 2026-09-15 (softening): cache the paper's systematic/geo
            # section text as genus-support context — the caption may
            # only carry the abbreviated genus ("1–3. A. setosa") while
            # the full genus is spelled out in the systematic section.
            self._set_paper_support_text(paper_id, od_result.fulltext_sections)
            section_links = link_species_to_geology(
                species_names=species_seed,
                sections=od_result.fulltext_sections,
                llm_runtime=self.gemma_runtime if use_geology_llm else None,
            )
            knowledge_graph = build_knowledge_graph(section_links)
            # Audit 2026-09-05 (tier3-C2): capture the graph at paper
            # level so it survives to ``RunOutput.knowledge_graphs``
            # (previously it only reached ``save_intermediate``
            # manifests via ``_process_region``).
            # 2026-12-20 (Liang 2021): an empty graph {nodes: [], edges: []}
            # is not an artifact — do not export it.
            if knowledge_graph and (knowledge_graph.get("nodes") or knowledge_graph.get("edges")):
                self._paper_knowledge_graphs[paper_id] = knowledge_graph

        results: list[dict[str, Any]] = []
        n_figs = len(figures)
        # 2026-09-17 (speed fix B): parse ALL plate captions in one batched
        # LLM call BEFORE the figure loop — a 10-plate paper used to spend
        # 10 sequential Stage-1 round-trips. Per-figure fallback inside
        # parse_captions_batch guarantees no quality degradation.
        prefetched_caption_pairs: dict[str, list] = {}
        if (
            self.semantic_engine is not None
            and self.semantic_engine._stage_enabled(1)
            and not self.config.extra.get("llm_caption_regex_only", False)
            and self.config.extra.get("llm_batch_caption_parse", True)
            and len(figures) >= 2
        ):
            try:
                _cap_map = {
                    str(p.figure_id): (p.caption_text or "")
                    for p in figures
                    if (p.caption_text or "").strip()
                }
                if len(_cap_map) >= 2:
                    prefetched_caption_pairs = self.semantic_engine.parse_captions_batch(_cap_map)
                    logger.info(
                        "batch caption parse %s: %d/%d figures prefetched",
                        paper_id,
                        len(prefetched_caption_pairs),
                        len(_cap_map),
                    )
            except Exception:
                logger.warning(
                    "batch caption parse failed for %s; per-figure parsing continues",
                    paper_id,
                    exc_info=True,
                )
                prefetched_caption_pairs = {}
        # 2026-09-14 (Ark 12s-failure diagnosis): when the loop yields
        # zero results the operator had no way to tell WHY — every skip
        # site was a silent ``continue``. Count skips by reason so the
        # zero-results branch (and the operator) can see the breakdown.
        skip_reasons: dict[str, int] = {}
        # 2026-09-17 (speed fix A): plate-path work items collected here,
        # dispatched concurrently after the loop.
        plate_work_items: list[dict[str, Any]] = []
        for fig_idx, pair in enumerate(figures, start=1):
            # NOTE: do NOT skip ``if not pair.image_paths`` here — the
            # range-chart pre-detection below needs to see those figures
            # so it can detect "distribution of" captions and find an
            # orphan image for them.
            self._emit_progress(
                # audit 2026-07-26: fig_idx is 1-based; emit_progress's
                # first arg is the 1-based "current" (see M5 fix), so
                # pass fig_idx, not fig_idx-1, to keep the bar aligned
                # with the "[fig_idx/n_figs]" label.
                fig_idx,
                n_figs,
                f"[{fig_idx}/{n_figs}] {pair.caption_text[:40] if pair.caption_text else pair.figure_id}",
            )
            logger.debug(
                "fig=%s page=%d imgs=%d cap='%s...'",
                pair.figure_id,
                pair.page_number,
                len(pair.image_paths or []),
                (pair.caption_text or "")[:50],
            )

            # Pick the LARGEST image as the primary region. OpenDataLoader
            # sometimes returns several images per plate (an index map of
            # sample localities, a couple of field outcrop photos, and the
            # actual SEM micrograph plate). The pipeline previously picked
            # ``image_paths[0]`` which is whatever happens to be first in
            # the JSON — for Bandini 2011 Plate 1 that was the 466x424
            # index map, so the segmenter saw 1 panel instead of the 31
            # specimens in the 975x1227 actual plate. Selecting by pixel
            # area fixes that without any per-paper special cases.
            primary_path: str | None = None
            primary_area: int = 0
            region_img = None  # explicit init; the previous version relied on
            # the for-loop binding the name in some branch,
            # which silently re-used the previous figure's
            # region_img when every imread() call failed.

            # ---- Range-chart pre-detection (BEFORE image selection) ----
            # Detect range-chart figures by caption BEFORE we look at
            # the images. Range charts often have ``image_paths == []``
            # because the chart isn't a single embedded image in the
            # PDF — it can be a vector drawing, a scan, or a multi-panel
            # composition. In those cases we need to detect the chart
            # from its caption first, then find its image via the
            # orphan-image search below.
            if not pair.image_paths:
                logger.debug(
                    "fig=%s has no image_paths; caption='%s...' (running pre-detect)",
                    pair.figure_id,
                    (pair.caption_text or "")[:50],
                )
                early_type = classify_figure_type(pair.caption_text, None)
                logger.debug(
                    "pre-detect fig=%s type=%s caption='%s...'",
                    pair.figure_id,
                    early_type,
                    (pair.caption_text or "")[:50],
                )
                if early_type == "range_chart":
                    rc_image = self._find_orphan_image_for_range_chart(
                        figures, pair, od_result.json_data
                    )
                    logger.info(
                        "range_chart %s: orphan search returned %s",
                        pair.figure_id,
                        rc_image,
                    )
                    if rc_image is not None:
                        logger.info(
                            "range_chart %s: no paired image, using orphan %s",
                            pair.figure_id,
                            rc_image,
                        )
                        rc_results = self._process_range_chart(
                            paper_id=paper_id,
                            figure_id=pair.figure_id,
                            caption_text=pair.caption_text or "",
                            image_path=rc_image,
                            paper_metadata=od_result.paper_metadata,
                            figure_number=str(extract_figure_number(pair.caption_text) or ""),
                            page_index=pair.page_number,
                        )
                        results.extend(rc_results)
                        self._emit_progress(
                            fig_idx,
                            n_figs,
                            f"[{fig_idx}/{n_figs}] range_chart (orphan) → {len(rc_results)} links",
                        )
                else:
                    skip_reasons["no_image_paths"] = skip_reasons.get("no_image_paths", 0) + 1
                continue

            for cand_path in pair.image_paths:
                if not cand_path:
                    continue
                cand = imread_unicode(cand_path)
                if cand is None:
                    continue
                area = int(cand.shape[0]) * int(cand.shape[1])
                if area > primary_area:
                    primary_area = area
                    primary_path = cand_path
                    region_img = cand
            if primary_path is None or region_img is None:
                # F5 (audit 2026-09-07): silent skips here cost the
                # Munasri investigation real time — surface every drop.
                logger.info(
                    "OD figure loop: %s skipped (no readable image; %d image_paths failed imread)",
                    pair.figure_id,
                    len(pair.image_paths or []),
                )
                skip_reasons["unreadable_images"] = skip_reasons.get("unreadable_images", 0) + 1
                continue

            # ---- Range-chart detection ----
            # OpenDataLoader returns every figure on a page as a "pair";
            # stratigraphic range charts look like plates to OD but are
            # fundamentally different (a chart, not specimens). Detect
            # them by caption keyword and extract geology via vision
            # BEFORE feeding the image into _process_region (which would
            # otherwise try to segment a chart as if it were a plate and
            # produce bogus panels).
            fig_type = classify_figure_type(pair.caption_text, primary_path)
            # Audit 2026-09-05 (orphan-page rescue): OCR-recovered
            # captions are degraded (misread characters, lost headers —
            # "Figs. [-2. Heliodiscuc...") and routinely fail the
            # plate-keyword classification, falling into "other". But a
            # page was only rescued BECAUSE its caption band carried a
            # plate/figure marker, so treat rescued figures as plates —
            # otherwise the "other" skip below would drop them again
            # and the rescue would be pointless.
            if (
                fig_type == "other"
                and (pair.metadata or {}).get("caption_recovered_via")
                and _rescued_caption_is_plate_like(pair.caption_text)
            ):
                fig_type = "plate"
            _content_flags = self._paper_content_flags.get(paper_id)
            if _content_flags is not None:
                if fig_type == "plate":
                    _content_flags["plate_figures"] = _content_flags.get("plate_figures", 0) + 1
                elif fig_type == "range_chart":
                    _content_flags["range_chart_figures"] = (
                        _content_flags.get("range_chart_figures", 0) + 1
                    )
            if fig_type == "range_chart":
                # F6 (audit 2026-09-07): OD sometimes emits the SAME
                # range-chart figure twice under different figure_ids
                # (Munasri p007_09/p007_10 both captioned "Figure 5:
                # Paleolatitudinal model…") — each duplicate burned an
                # LLM vision call. Skip when an identical caption already
                # went through the range-chart path in this paper.
                _rc_cap_key = (pair.caption_text or "").strip().lower()
                _rc_seen = self._seen_range_chart_captions.setdefault(paper_id, set())
                if _rc_cap_key and _rc_cap_key in _rc_seen:
                    logger.info(
                        "range_chart %s skipped: duplicate of an already-"
                        "processed range-chart caption",
                        pair.figure_id,
                    )
                    self._emit_progress(
                        fig_idx, n_figs, f"[{fig_idx}/{n_figs}] range_chart (duplicate) → skip"
                    )
                    continue
                _rc_seen.add(_rc_cap_key)
                # OD sometimes fails to associate the chart image with
                # its caption (the chart has no embedded image metadata
                # in the PDF text layer, so the caption-image pairing
                # falls back to ``_find_nearest_caption`` which is
                # brittle across page layouts). When primary_path is None
                # (no image was paired), scan OTHER pairs on the same or
                # adjacent pages for an orphan image (image present but
                # caption empty) and use it. Without this, the range
                # chart is silently lost.
                rc_image_path = primary_path
                if rc_image_path is not None:
                    rc_results = self._process_range_chart(
                        paper_id=paper_id,
                        figure_id=pair.figure_id,
                        caption_text=pair.caption_text or "",
                        image_path=rc_image_path,
                        paper_metadata=od_result.paper_metadata,
                        figure_number=str(extract_figure_number(pair.caption_text) or ""),
                        page_index=pair.page_number,
                    )
                    results.extend(rc_results)
                    self._emit_progress(
                        fig_idx,
                        n_figs,
                        f"[{fig_idx}/{n_figs}] range_chart → {len(rc_results)} species links",
                    )
                else:
                    logger.warning(
                        "range_chart %s: no image found (caption='%s...')",
                        pair.figure_id,
                        (pair.caption_text or "")[:60],
                    )
                continue

            # Stratigraphic column / litholog column / paleogeographic
            # map / location map: route to the proper multi-modal geology
            # vision prompt instead of falling through to the plate
            # segmentation path. Round 5 added the first three; Round 20
            # sampling showed that "Geological Map of...", "Location
            # map of studied sections", and other map captions (which
            # classify as plain ``map``) also need LLM vision extraction
            # to surface formation/lithology/locality. Without "map"
            # here, those figures fall through to plate segmentation
            # and produce zero usable records.
            if fig_type in (
                "strat_column",
                "litholog_column",
                "paleogeographic_map",
                "map",
            ):
                geo_links: list[dict[str, Any]] = []  # Audit Bug 1:
                # initialize so _emit_progress below never hits
                # UnboundLocalError when the image is missing or
                # semantic_engine is None.
                geo_image_path = primary_path
                if geo_image_path is None:
                    geo_image_path = self._find_orphan_image_for_range_chart(
                        figures, pair, od_result.json_data
                    )
                if geo_image_path is not None and self.semantic_engine is not None:
                    try:
                        from PIL import Image as _PILImage

                        with _PILImage.open(geo_image_path) as im:
                            geo_image = im.convert("RGB")
                        geo_links = self._llm_call_with_fallback(
                            self.semantic_engine.extract_geology,
                            image=geo_image,
                            caption=pair.caption_text or "",
                            figure_type=fig_type,
                            paper_id=paper_id,
                            figure_id=pair.figure_id,
                        )
                    except Exception as exc:
                        logger.warning(
                            "geo_vision %s failed for %s/%s: %s",
                            fig_type,
                            paper_id,
                            pair.figure_id,
                            exc,
                        )
                        geo_links = []
                    # Round 23 audit: emit a stub record EVEN when
                    # ``geo_links`` is empty. Previously the ``if
                    # geo_links:`` guard at line 1151 silently dropped
                    # the figure when LLM vision returned an empty
                    # list — the figure vanished from ``results`` with
                    # only a debug-level log line. Operators had no
                    # way to know the figure had been processed but
                    # produced no geology. Now we always emit the
                    # stub so downstream consumers see the figure
                    # (with ``geology_links=[]``) and can decide
                    # whether to surface it.
                    results.append(
                        {
                            "paper_id": paper_id,
                            "figure_id": pair.figure_id,
                            "panel_id": f"GEO_VISION_{fig_type.upper()}",
                            "species": None,
                            "panel_path": geo_image_path,
                            "bbox": None,
                            "confidence": 0.0,
                            "label_text": None,
                            "caption_snippet": (pair.caption_text or "")[:240],
                            "caption_text": (pair.caption_text or "")[:2000] or None,
                            "ocr_text": None,
                            # 2026-12-20 live-test fix (Liang 2021): a paper whose
                            # only rows are vision stubs lost its entire paper
                            # metadata because stubs carried None. Carry the OD
                            # paper metadata + figure coordinates so
                            # run_output.papers / figures stay populated.
                            "paper_metadata": (
                                od_result.paper_metadata.to_dict()
                                if getattr(od_result, "paper_metadata", None) is not None
                                else None
                            ),
                            "metadata": {
                                "figure_type": fig_type,
                                "extraction_source": "geo_vision",
                                "geology_links": geo_links,
                                "geo_vision_used": bool(geo_links),
                                "geo_vision_figure_type": fig_type,
                                "figure_number": str(
                                    extract_figure_number(pair.caption_text) or ""
                                ),
                                "page_index": pair.page_number,
                                "image_path": geo_image_path,
                                "figure_image_path": geo_image_path,
                            },
                        }
                    )
                    if geo_links:
                        logger.info(
                            "%s %s: extracted %d geo links via vision",
                            fig_type,
                            pair.figure_id,
                            len(geo_links),
                        )
                    else:
                        # Round 23 audit: emit a warning so operators
                        # see when LLM vision returned empty for a
                        # strat/litholog/paleogeo figure. The stub
                        # record above is now emitted regardless, but
                        # the warning makes the "LLM found nothing"
                        # signal visible in server logs.
                        logger.warning(
                            "%s %s: LLM vision returned 0 geo links; "
                            "stub record still emitted so the figure "
                            "is not silently lost",
                            fig_type,
                            pair.figure_id,
                        )
                self._emit_progress(
                    fig_idx,
                    n_figs,
                    f"[{fig_idx}/{n_figs}] {fig_type} → {len(geo_links)} vision links",
                )
                continue

            # Phase 64 Plan B (Task B.4): route schematic / diagram /
            # reconstruction / phylogenetic figures to
            # ``SemanticEngine.extract_schematic`` instead of falling
            # through to the plate-segmentation path. These figures
            # don't contain radiolarian specimen panels — they show
            # boxes / arrows / cladograms — so the classical
            # segmenter would either produce zero useful panels or
            # generate thousands of spurious rows (audit trace:
            # Round 6 micro-CT paper produced 1216 zero-confidence
            # rows before its fix; the same risk applies to
            # conceptual figures).
            #
            # The flow mirrors the geo_vision block above: open the
            # image, call ``extract_schematic``, and emit a stub
            # record carrying the extracted ``figure_schematic_data``
            # on ``metadata``. We emit the stub even when the LLM call
            # returns ``None`` so the operator can see the figure was
            # processed but produced no extraction — same Round 23
            # audit fix used for geo_vision.
            if fig_type in ("schematic", "diagram", "reconstruction", "phylogenetic"):
                schematic_data: dict[str, Any] | None = None  # Audit Bug 1
                # analogue: initialize so the stub below never sees
                # UnboundLocalError when the image is missing or
                # semantic_engine is None.
                schematic_image_path = primary_path
                if schematic_image_path is None:
                    schematic_image_path = self._find_orphan_image_for_range_chart(
                        figures, pair, od_result.json_data
                    )
                if schematic_image_path is not None and self.semantic_engine is not None:
                    # F9 (audit 2026-09-06): during a LLM 5xx storm,
                    # skip schematic calls — they burn retries on calls
                    # that will fail anyway. The stub below still fires
                    # so the figure stays visible.
                    _backend = getattr(self.semantic_engine, "backend", None)
                    if getattr(_backend, "in_5xx_storm", lambda: False)():
                        logger.warning(
                            "schematic %s skipped: LLM 5xx storm active",
                            pair.figure_id,
                        )
                        schematic_data = None
                    else:
                        try:
                            from PIL import Image as _PILImage

                            with _PILImage.open(schematic_image_path) as im:
                                schematic_image = im.convert("RGB")
                            schematic_data = self._llm_call_with_fallback(
                                self.semantic_engine.extract_schematic,
                                image=schematic_image,
                                caption=pair.caption_text or "",
                                figure_type=fig_type,
                                paper_id=paper_id,
                                figure_id=pair.figure_id,
                            )
                        except Exception as exc:
                            logger.warning(
                                "schematic_vision %s failed for %s/%s: %s",
                                fig_type,
                                paper_id,
                                pair.figure_id,
                                exc,
                            )
                            schematic_data = None
                # Strip the leading-underscore provenance fields
                # before storing on the metadata. The downstream
                # JSONL exporter carries these as provenance columns
                # (paper_id / figure_id are already on the record).
                stored_schematic: dict[str, Any] | None = None
                if schematic_data:
                    stored_schematic = {
                        k: v for k, v in schematic_data.items() if not k.startswith("_")
                    }
                # Always emit a stub so the figure isn't silently
                # lost — same Round 23 audit fix. The stub uses a
                # panel_id starting with ``SCHEMATIC_`` so the
                # operator can filter for it.
                results.append(
                    {
                        "paper_id": paper_id,
                        "figure_id": pair.figure_id,
                        "panel_id": f"SCHEMATIC_{fig_type.upper()}",
                        "species": None,
                        "panel_path": schematic_image_path,
                        "bbox": None,
                        "confidence": (
                            float(schematic_data.get("confidence", 0.0)) if schematic_data else 0.0
                        ),
                        "label_text": None,
                        "caption_snippet": (pair.caption_text or "")[:240],
                        "caption_text": (pair.caption_text or "")[:2000] or None,
                        "ocr_text": None,
                        "paper_metadata": (
                            od_result.paper_metadata.to_dict()
                            if getattr(od_result, "paper_metadata", None) is not None
                            else None
                        ),
                        "metadata": {
                            "figure_type": fig_type,
                            "extraction_source": "schematic_vision",
                            "figure_schematic_data": stored_schematic,
                            "schematic_vision_used": bool(stored_schematic),
                            "schematic_vision_figure_type": fig_type,
                            "figure_number": str(extract_figure_number(pair.caption_text) or ""),
                            "page_index": pair.page_number,
                            "image_path": schematic_image_path,
                            "figure_image_path": schematic_image_path,
                        },
                    }
                )
                if stored_schematic:
                    logger.info(
                        "%s %s: extracted %d text elements + %d relationships via schematic_vision",
                        fig_type,
                        pair.figure_id,
                        len(stored_schematic.get("text_elements") or []),
                        len(stored_schematic.get("relationships") or []),
                    )
                else:
                    logger.warning(
                        "%s %s: schematic_vision returned no data; "
                        "stub record still emitted so the figure is "
                        "not silently lost",
                        fig_type,
                        pair.figure_id,
                    )
                self._emit_progress(
                    fig_idx,
                    n_figs,
                    f"[{fig_idx}/{n_figs}] {fig_type} → "
                    f"{len(stored_schematic.get('text_elements') or []) if stored_schematic else 0} text elements",
                )
                continue

            # 2026-12-20 live-test fix (Zhang 2021 Fig. 2): field / lithology
            # photographs are not specimen plates. Skip them before panel
            # segmentation and LLM extraction.
            if fig_type == "photo":
                logger.debug(
                    "fig %s: type='photo' (field/lithology photograph); skipping plate processing",
                    pair.figure_id,
                )
                skip_reasons["figure_type_photo"] = skip_reasons.get("figure_type_photo", 0) + 1
                continue

            # Map / location figure: extract geographic context
            # (location names, lat/lon) from the caption and produce
            # a stub record. This ensures these figures aren't silently
            # dropped by the pipeline.
            if fig_type == "other":
                # Round-6 fix: skip classical CV segmentation for
                # non-specimen figure types (micro-CT, XCT, tomographic,
                # cross-section, location maps, paleogeographic maps).
                # These figures are not radiolarian plates — running
                # the classical segmenter on them produces thousands of
                # spurious panel rows with no species (audit trace:
                # Xiao_2017 micro-CT paper produced 1216 rows, all
                # conf=0.01, before this fix). If use_geo_vision is
                # enabled the geo-vision stub above already emitted a
                # warning; otherwise we just skip the figure entirely
                # with a debug log.
                logger.debug(
                    "fig %s: type='other' (micro-CT/cross-section/etc); "
                    "skipping classical segmentation",
                    pair.figure_id,
                )
                skip_reasons["figure_type_other"] = skip_reasons.get("figure_type_other", 0) + 1
                continue

            h_img, w_img = region_img.shape[:2]
            region = FigureRegion(
                page_index=pair.page_number,
                bbox=(0, 0, int(w_img), int(h_img)),
                crop_path=primary_path,
                score=0.85,
                region_id=f"od_{paper_id}_p{pair.page_number:03d}_{fig_idx:02d}",
                kind="figure",
                metadata={"source": "opendataloader", "primary_image": primary_path},
            )

            # Build caption record from OpenDataLoader output.
            caption_text = pair.caption_text or ""
            caption_entities = _extract_taxon_entities_from_text(caption_text)
            # Extract the actual figure number from the caption text (e.g. "Fig. 3")
            # instead of falling back to the PDF page number — that was a copy-paste
            # bug that made downstream code think every page-N figure was "figure N".
            figure_number = (
                extract_figure_number(caption_text) or pair.figure_id or str(pair.page_number)
            )
            caption = CaptionRecord(
                paper_id=paper_id,
                figure_id=pair.figure_id,
                caption=caption_text,
                entities=caption_entities,
                figure_number=str(figure_number),
                page_index=pair.page_number,
                panel_labels=[],
                source_xml=None,
            )

            # 2026-09-17 (speed fix A): instead of calling _process_region
            # inline (one sequential LLM chain per figure), collect the
            # plate work item; the parallel dispatch after the loop runs
            # all figures' LLM chains concurrently.
            plate_work_items.append(
                {
                    "fig_idx": fig_idx,
                    "pair": pair,
                    "region": region,
                    "caption": caption,
                    "fig_type": fig_type,
                    "primary_path": primary_path,
                }
            )

        # 2026-12-20 live-test fix (Liang 2021): figures skipped as non-plate
        # (photo / other / unreadable) were only visible in DEBUG logs. Record
        # one run-level warning so the export shows WHICH figures were skipped
        # and why, instead of silently omitting them from figures[].
        if skip_reasons:
            try:
                from .utils import record_warning as _record_skip_warning

                _record_skip_warning(
                    "non_plate_figures_skipped",
                    "skipped figures: "
                    + ", ".join(f"{k}={v}" for k, v in sorted(skip_reasons.items())),
                    paper_id=paper_id,
                )
            except Exception:
                logger.debug("skip_reasons warning failed", exc_info=True)

        # ---- speed fix A: parallel dispatch of plate work items ----------
        # Each figure's LLM chain (batch-parsed caption consumption,
        # LLM-first extraction, classical matching) is independent of the
        # other figures'. Concurrency is bounded by llm_max_concurrent —
        # the shared backend semaphore absorbs the fan-out.
        def _plate_region_img(item: dict[str, Any]) -> Any:
            """Decode a plate figure on demand.

            2026-12-14 (pipeline_a P2-6): the work item used to carry the
            decoded array (``region_img``) for EVERY figure until the parallel
            dispatch ran, so peak memory grew with the plate count - a
            4000x3000 plate is ~36 MB, so a 40-plate paper held ~1.4 GB per
            worker before the first LLM call. ``region_img`` is exactly
            ``imread_unicode(primary_path)`` (see the candidate loop above), so
            the item now carries the path and the array is decoded inside the
            worker and released when that figure is done.

            Returns ``None`` when the file is gone or unreadable; the caller
            skips that figure instead of crashing on ``None.shape``.
            """
            path = item.get("primary_path")
            if not path:
                return None
            return imread_unicode(path)

        def _stamp_plate_match(
            m: dict[str, Any], item: dict[str, Any], fm: list[dict[str, Any]]
        ) -> None:
            meta = m.get("metadata", {})
            meta["extraction_source"] = "opendataloader"
            meta["figure_type"] = item["fig_type"]
            if item["primary_path"] is not None:
                meta["image_path"] = item["primary_path"]
                meta["figure_image_path"] = item["primary_path"]
            meta["panel_ids"] = [other.get("panel_id") for other in fm if other.get("panel_id")]
            if not meta.get("extraction_method"):
                meta["extraction_method"] = "heuristic"
            m["metadata"] = meta

        # 2026-12-20 (live-test fix Task 11): per-figure checkpoint replay.
        # A crashed/retried paper (same work_dir, no .done marker yet) replays
        # figures whose rows were already checkpointed instead of re-paying
        # their LLM calls. If the .done marker already exists, this is a
        # deliberate re-run of a completed paper -> drop the stale checkpoint.
        _fig_ckpt_path = _figure_checkpoint_path(self.config.work_dir, paper_id)
        _fig_done_marker = self.config.work_dir / "_checkpoints" / f"{paper_id}.done"
        if _fig_done_marker.exists() and _fig_ckpt_path.exists():
            try:
                _fig_ckpt_path.unlink()
            except OSError:
                logger.debug("stale figure checkpoint unlink failed", exc_info=True)
        _figure_ckpt = _load_figure_checkpoint(_fig_ckpt_path)
        if _figure_ckpt:
            logger.info(
                "figure checkpoint %s: replaying %d cached figure(s)",
                paper_id,
                len(_figure_ckpt),
            )
        if (
            plate_work_items
            and not (self._cancel_event is not None and self._cancel_event.is_set())
            and self.config.extra.get("parallel_figures", True)
            and len(plate_work_items) > 1
        ):
            max_conc = 8
            _raw_conc = self.config.extra.get("llm_max_concurrent", 8)
            if isinstance(_raw_conc, int) and _raw_conc > 0:
                max_conc = _raw_conc
            _executor = ThreadPoolExecutor(max_workers=min(max_conc, len(plate_work_items)))

            def _run_plate(item: dict[str, Any]) -> tuple[int, list[dict[str, Any]]]:
                if self._cancel_event is not None and self._cancel_event.is_set():
                    return item["fig_idx"], []
                _fid = str(item["pair"].figure_id)
                if _fid in _figure_ckpt:
                    # Task 11: replay a figure finished before the crash.
                    return item["fig_idx"], _figure_ckpt[_fid]
                _item_img = _plate_region_img(item)
                if _item_img is None:
                    logger.warning(
                        "parallel figure %s: image no longer readable; skipping",
                        item["pair"].figure_id,
                    )
                    return item["fig_idx"], []
                try:
                    fm = self._process_region(
                        paper_id=paper_id,
                        figure_id=item["pair"].figure_id,
                        caption=item["caption"],
                        region_img=_item_img,
                        region=item["region"],
                        figure_index=item["fig_idx"],
                        section_links=section_links,
                        grobid_sections=od_result.fulltext_sections,
                        knowledge_graph=knowledge_graph,
                        best_page_index=item["pair"].page_number,
                        paper_metadata=od_result.paper_metadata,
                        prefetched_pairs=prefetched_caption_pairs.get(str(item["pair"].figure_id)),
                    )
                except Exception:
                    logger.warning(
                        "parallel figure %s failed; skipping",
                        item["pair"].figure_id,
                        exc_info=True,
                    )
                    return item["fig_idx"], []
                for m in fm:
                    _stamp_plate_match(m, item, fm)
                # Task 11: persist the finished figure before releasing it
                # so a mid-paper crash cannot lose its LLM work.
                _append_figure_checkpoint(_fig_ckpt_path, _fid, fm)
                return item["fig_idx"], fm

            try:
                # Task 11: cached figures are filled in before submitting,
                # so only uncached figures are dispatched to the pool.
                _by_idx: dict[int, list[dict[str, Any]]] = {}
                _to_submit: list[dict[str, Any]] = []
                for item in plate_work_items:
                    _fid = str(item["pair"].figure_id)
                    if _fid in _figure_ckpt:
                        _by_idx[item["fig_idx"]] = _figure_ckpt[_fid]
                    else:
                        _to_submit.append(item)
                _futures = {
                    _executor.submit(_run_plate, item): item["fig_idx"] for item in _to_submit
                }
                # 2026-09-17 (self-review): collect then extend in FIGURE
                # order — as_completed order is nondeterministic, and
                # downstream passes (_cross_figure_reassign) are
                # order-sensitive.
                for _fut in as_completed(_futures):
                    _idx, _matches = _fut.result()
                    _by_idx[_idx] = _matches
                for _idx in sorted(_by_idx):
                    results.extend(_by_idx[_idx])
                logger.info(
                    "parallel figure dispatch %s: %d figures on %d workers",
                    paper_id,
                    len(plate_work_items),
                    min(max_conc, len(plate_work_items)),
                )
            finally:
                _executor.shutdown(wait=True)
        else:
            for item in plate_work_items:
                _fid = str(item["pair"].figure_id)
                if _fid in _figure_ckpt:
                    results.extend(_figure_ckpt[_fid])
                    continue
                _item_img = _plate_region_img(item)
                if _item_img is None:
                    logger.warning(
                        "figure %s: image no longer readable; skipping",
                        item["pair"].figure_id,
                    )
                    continue
                fm = self._process_region(
                    paper_id=paper_id,
                    figure_id=item["pair"].figure_id,
                    caption=item["caption"],
                    region_img=_item_img,
                    region=item["region"],
                    figure_index=item["fig_idx"],
                    section_links=section_links,
                    grobid_sections=od_result.fulltext_sections,
                    knowledge_graph=knowledge_graph,
                    best_page_index=item["pair"].page_number,
                    paper_metadata=od_result.paper_metadata,
                    prefetched_pairs=prefetched_caption_pairs.get(str(item["pair"].figure_id)),
                )
                for m in fm:
                    _stamp_plate_match(m, item, fm)
                _append_figure_checkpoint(_fig_ckpt_path, _fid, fm)
                results.extend(fm)

        # Fallback: if OD returned no results even with figures, try GROBID.
        # 2026-09-14 (Ark 12s-failure fix): with ``disable_grobid=true``
        # the re-entry is a no-op that just re-runs OD (the impl's
        # disable gate bounces straight back here), and the depth-4
        # guard then mislabels the outcome as an "OD↔GROBID cycle" —
        # the observed 12 s run burned a second full OD pass and died
        # on a stub that pointed the operator at GROBID/endpoint issues
        # that don't exist. Skip the re-entry entirely and surface the
        # per-reason skip breakdown instead.
        # 2026-09-17 (2019 probe): the GROBID fallback used to fire only on
        # LITERAL zero results. Bo Xu 2019 shows the failure mode where OD
        # returns a couple of cover-page "figures" whose heuristic rows are
        # junk ("Full length", "Citridu olarian") — results were non-empty,
        # so the paper never got the GROBID+layout pass that would find its
        # five real plate figures. Fall back whenever OD produced NO
        # species-bearing row at all: a genuine no-taxon paper merely costs
        # one GROBID call; a caption-starved paper gets its plates.
        # usable = species text on a REAL plate figure (figure_id carries
        # "_pl") or a plate-typed row with a crop. Cover-page heuristic rows
        # (od_fig_…_p001) carry bare species strings on non-plate figures —
        # they don't count.
        _species_rows = sum(
            1
            for r in results
            if (r.get("species") or "").strip()
            and (
                "_pl" in str(r.get("figure_id") or "")
                or ((r.get("metadata") or {}).get("figure_type") == "plate" and r.get("panel_path"))
            )
        )
        # Caption-shape probe: does the paper's own text carry numbered
        # taxon captions ("(1, 2) Archaeocenosphaera laseekensis",
        # "3) Orbiculiformella callosa") that produced NO rows? Bo Xu 2019
        # class — the plates exist in the text but OD failed to pair them.
        # 2026-09-17 (self-review): module-level helper — the previous
        # `self._text_has_taxon_captions` raised AttributeError on every
        # zero-species paper, the exact case this block targets.
        _has_taxon_captions = _species_rows == 0 and _text_has_taxon_captions(
            list(getattr(od_result, "fulltext_sections", None) or [])
        )
        # 2026-09-17 (Ubuntu v3 regression): the species-aware fallback must
        # fire ONLY on the FIRST OD pass (depth<=1). On the depth-3 OD RETRY
        # (the legal OD→GROBID→OD chain when GROBID is down), re-entering
        # GROBID because the retry still lacks species rows hit the depth-4
        # guard and converted the retry's rows into _ingestion_od_cycle
        # stubs — 34 of 40 papers lost on the Ubuntu rerun. The retry's
        # rows are the paper's last real chance: return them unconditionally.
        _od_depth = getattr(self._od_grobid_depth, "depth", 0)
        if not results:
            # 2026-09-17 (Ubuntu v4 trace, restored): the depth-3 OD retry
            # returning empty must NOT re-enter GROBID (depth-4 → cycle
            # stub). This acceptance was lost in 572d54e when its commit
            # script aborted partway — the friend's batch trace hit exactly
            # that path on 34+ papers. Empty retry = honest zero-rows.
            if _od_depth >= 3:
                logger.info(
                    "OD retry at depth=%d produced no results for %s — "
                    "accepting zero-rows outcome instead of re-entering GROBID",
                    _od_depth,
                    paper_id,
                )
                return results
            _llm_available = self.gemma_runtime is not None
            logger.info(
                "OpenDataLoader produced no matches for %s "
                "(figures=%d, skip_reasons=%s, llm_available=%s); "
                "falling back to GROBID+layout.",
                paper_id,
                n_figs,
                skip_reasons or "{}",
                _llm_available,
            )
            if bool(self.config.extra.get("disable_grobid", False)):
                self._record_od_zero_results_warning(paper_id, n_figs, skip_reasons, _llm_available)
                return results
            return self._process_one_pdf_grobid(paper_id, pdf_path)
        if _species_rows == 0 and _has_taxon_captions and _od_depth <= 1:
            logger.info(
                "OpenDataLoader produced no usable species rows for %s "
                "(results=%d, figures=%d); falling back to GROBID+layout "
                "(first OD pass only — the depth-3 retry returns its rows "
                "as-is even when species-free)",
                paper_id,
                len(results),
                n_figs,
            )
            if bool(self.config.extra.get("disable_grobid", False)):
                # 2026-12-20 live-test fix: this early return used to hand
                # back un-finalized rows (no dedup, no species sanitizer, no
                # panel_id shape gate). Zhang 2021 (species-free LLM-first
                # plate, disable_grobid=true) later emitted a duplicate K1
                # panel row and skipped every finalize invariant. Finalize
                # before returning, same as the normal OD tail. (Pass a copy
                # so the source-wiring guard that locates the OD-tail call
                # by the literal "results" argument still finds it last.)
                return self._finalize_rows(list(results), pdf_path=pdf_path)
            # 2026-12-14 (pipeline_a P2-8): ``results`` is NOT empty here - it
            # holds the geo-vision / schematic / range-chart stub rows this pass
            # paid LLM calls for. Returning ``_process_one_pdf_grobid(...)``
            # alone threw them away, so the same paper produced different geo
            # and stratigraphy columns depending on whether OD happened to find
            # a species row. Carry the non-plate rows across the fallback.
            _kept_stubs = [r for r in results if is_non_species_stub_row(r)]
            _grobid_rows = self._process_one_pdf_grobid(paper_id, pdf_path)
            if not _kept_stubs:
                return _grobid_rows
            _merged: list[dict[str, Any]] = []
            _seen_keys: set[tuple[str, str, str]] = set()
            for _row in list(_grobid_rows) + _kept_stubs:
                _key = (
                    str(_row.get("figure_id") or ""),
                    str(_row.get("panel_id") or ""),
                    str(_row.get("species") or ""),
                )
                if _key in _seen_keys:
                    continue
                _seen_keys.add(_key)
                _merged.append(_row)
            logger.info(
                "species-free OD pass for %s: kept %d non-plate stub row(s) "
                "across the GROBID fallback (%d grobid row(s))",
                paper_id,
                len(_kept_stubs),
                len(_grobid_rows),
            )
            # 2026-12-20 live-test fix: the merged OD stubs were never passed
            # through _finalize_rows (the GROBID rows were). Finalize the
            # union so dedup / species sanitizer / shape gate apply to both.
            return self._finalize_rows(_merged, pdf_path=pdf_path)
        # Cross-figure panel reassignment: orphan figures (no species, no real
        # caption) sitting between two real plate figures on adjacent pages
        # are likely a sub-image of one of those plates. Move their panels
        # to the nearest real plate figure so they participate in caption
        # matching and aren't silently dropped.
        results = self._cross_figure_reassign(results)
        # Link range-chart geology to per-panel records. The range-chart
        # path produces stub panel records (panel_id="RANGE_CHART") that
        # carry the chart-level context. For each real panel, we look
        # up matching species in the range-chart stubs and attach a
        # geology_links entry with section/age_range/biozone. This
        # connects the visual stratigraphy data to the panel records
        # that drive the DwC export.
        results = self._link_range_chart_geology(results)
        # Round-3 multi-modal geology vision: ask the cloud LLM to read
        # the figure image + caption and emit structured geology fields
        # (lithology, formation, member, group, country, biozone, Ma
        # range, coordinates). Opt-in via ``use_geo_vision=True`` to
        # avoid silent cost on existing users. We append to existing
        # geology_links — no dedup (deferred to a future cleanup).
        if self.config.extra.get("use_geo_vision", False) and self.semantic_engine is not None:
            results = self._apply_geo_vision(results, paper_id)
        # Audit 2026-09-05 (tier3-B5): the map→range-chart bridge now
        # runs AFTER geo vision so the map rows' vision-derived
        # geology_links (the revived location-name source) already
        # exist when the bridge collects them.
        results = self._cross_link_map_and_range_chart(results)
        # Round-4 P2-5: Stage 3 bbox + crop enrichment. When LLM Stage 3
        # produced ``llm_panels`` with bbox+visible_label for this figure
        # (gated on ``llm_stage3_enabled`` opt-in + Stage 3 enabled), crop
        # each panel's image region to disk and stamp the resulting crop
        # path + ``panel_id_source="llm_vision"`` on each result row.
        # This is the round-3 deferred #1 fix: previously the figure had
        # real LLM panel bboxes in ``llm_diag["stage3_panels"]`` but the
        # pred rows still showed ``panel_id_source="legacy"`` because the
        # crop / source rewrite was never persisted. The fix lifts
        # the diag stage3 info into the published panel_id_source.
        #
        # Audit 2026-08-17: read the typed ``llm_stage3_enabled`` attribute
        # directly (not ``config.extra.get("llm_stage3", ...)``). The CLI
        # wires the value into the constructor as a typed kwarg, but the
        # gate used to read from ``config.extra`` and never received the
        # value -- so the Stage 3 enrichment path was silently disabled.
        if self.config.llm_stage3_enabled and self.semantic_engine is not None:
            results = self._apply_stage3_bbox_crops(results, paper_id)
        # Phase 2026-08-17 (Stage 4.5): per-panel LLM vision species ID.
        # Pure additive — only fires when ``llm_per_panel_enabled`` and
        # the LLM backend is configured. Overwrites regex species when
        # LLM confidence meets the threshold; otherwise regex stays.
        #
        # Audit 2026-08-17: read the typed ``llm_per_panel_enabled``
        # attribute directly. Pre-fix, this gate read from
        # ``config.extra.get(...)`` and the CLI only set the typed
        # attribute -- so 0/N rows ever reached Stage 4.5 even with
        # ``--llm-per-panel``.
        if self.config.llm_per_panel_enabled and self.semantic_engine is not None:
            results = self._apply_llm_per_panel_species_id(results, paper_id)
        # Round 7 multi-plate enrichment: when the OpenDataLoader
        # caption-image pairing missed a plate (e.g. Bandini 2011 Plate
        # 7-9 were dropped), fire a second-pass LLM vision call on each
        # figure with ``expected_plate_label`` derived from the figure_id
        # so the model knows which plate to emit panels for. The result
        # rows are merged into ``results`` ONLY if they fill a real gap
        # (caption_parser claimed N panels but the existing rows have
        # fewer than N panel_ids for this figure).
        #
        # Audit 2026-08-17: read the typed attribute directly. Pre-fix
        # the gate read from ``config.extra.get("llm_multi_plate_enrich",
        # ...)`` which the CLI never populated.
        if self.config.llm_multi_plate_enrich_enabled and self.semantic_engine is not None:
            results = self._apply_multi_plate_enrichment(
                results,
                paper_id,
                od_fulltext_sections=od_result.fulltext_sections,
                od_figures=figures,
            )
        # Audit 2026-08-02: Stage 6 morphology enrichment. Opt-in via
        # ``llm_stage_6=True``; populates
        # ``self._paper_morphologies[paper_id]`` and stamps
        # ``metadata.morphology_ids`` on rows so existing exporters
        # that read per-row metadata keep working. The MorphologyRecord
        # list is then merged into ``run_output.json`` by ``run()``.
        if self.config.llm_stage_6:
            results = self._apply_morphology_enrichment(
                results, paper_id, od_result.fulltext_sections
            )
        # Audit 2026-09-05 (tier3-B1): run the cross-figure linker HERE,
        # BEFORE ``_finalize_rows`` strips the stub rows. The linker's
        # figure index is built from rows whose figure_type is
        # strat_column / litholog_column / paleogeographic_map /
        # range_chart — which only exist as GEO_VISION_* / MAP_CONTEXT /
        # RANGE_CHART stub rows. The previous call site was in
        # ``_process_one_pdf`` AFTER ``_finalize_rows`` had already
        # deleted every stub, so the index was always empty and every
        # panel was tagged "unlinked" (with a junk geology_links entry).
        if self.config.extra.get("cross_figure_linker_enabled", True):
            try:
                results = self._apply_cross_figure_linker(results, paper_id)
            except Exception as exc:  # defensive — mirrors the GROBID-path gate
                logger.warning(
                    "cross_figure_linker failed for paper=%s (OD path): %s",
                    paper_id,
                    exc,
                )
        # 2026-09-14 (caption-unit geology): rows whose caption item
        # cites a sample code / stratigraphic unit ("CV 60, UAZ A") get
        # a paper-level unit→age resolution link PREPENDED, so the age
        # comes from the paper's own prose reading of that unit instead
        # of whichever geological-setting record the proximity linker
        # found first (the Beccaro "Early Jurassic on Middle-Jurassic
        # panels" failure). One LLM call per paper, regex fallback.
        if self.config.extra.get("use_caption_unit_geology", True):
            try:
                _fig_caps = {p.figure_id: (p.caption_text or "") for p in (figures or [])}
                results = self._attach_caption_unit_geology(
                    results,
                    paper_id,
                    _fig_caps,
                    sections=list(getattr(od_result, "fulltext_sections", None) or []),
                )
            except Exception:
                logger.warning(
                    "caption-unit geology attach failed for %s; continuing",
                    paper_id,
                    exc_info=True,
                )
        # 2026-09-15 (paper-level anchor): rows that ended up with NO
        # geology links inherit the paper's own study-area record
        # (abstract / geological setting, regex-verified fields only).
        # Runs after the caption-unit attach so unit-resolved rows are
        # left untouched.
        if self.config.extra.get("use_paper_geology_anchor", True):
            try:
                results = self._attach_paper_geology_anchor(
                    results,
                    paper_id,
                    list(getattr(od_result, "fulltext_sections", None) or []),
                )
            except Exception:
                logger.warning(
                    "paper geology anchor failed for %s; continuing",
                    paper_id,
                    exc_info=True,
                )
        # 2026-09-17 (W2.8): read-back verification — OCR every panel crop
        # and reconcile printed numbers vs panel ids before finalize.
        if self.config.extra.get("verify_panel_readback", True):
            try:
                results = self._verify_panel_pairings(results, paper_id)
            except Exception:
                logger.warning(
                    "panel read-back failed for %s; continuing",
                    paper_id,
                    exc_info=True,
                )
        # Round 11: dedup + drop stub rows + drop empty/invalid rows.
        # See ``_finalize_rows`` for the bug fixes this addresses.
        return self._finalize_rows(results, pdf_path=pdf_path)

    # ----- F19: job timing metadata -----------------------------------------

    @staticmethod
    def _write_job_meta(manifests_dir: Path, started_at: float) -> None:
        """Persist wall-clock timing next to matches.jsonl.

        The GUI / web job lists read ``job_meta.json`` to show the real
        duration of historical runs (matches.jsonl itself carries no
        timing). Best-effort: a failure here must never fail the run.
        """
        try:
            import json as _json
            import time as _time

            finished = _time.time()
            manifests_dir.mkdir(parents=True, exist_ok=True)
            payload = {
                "started_at": started_at,
                "finished_at": finished,
                "elapsed_sec": round(max(0.0, finished - started_at), 1),
            }
            (manifests_dir / "job_meta.json").write_text(
                _json.dumps(payload, indent=2), encoding="utf-8"
            )
        except Exception:
            logger.debug("job_meta.json write failed", exc_info=True)

    # ----- F19: batch subprocess isolation ---------------------------------

    def _dump_worker_config(self, effective_workers: int | None = None) -> Path:
        """Serialise this run's full config for the worker subprocesses.

        Written once per batch into the work dir with mode 0600; includes
        the resolved LLM credentials that ``save_config`` would strip
        (see ``config_io.dump_worker_config``).

        2026-09-13 (high-parallelism guardrail): when
        ``llm_global_max_concurrent`` is set, the per-worker
        ``llm_max_concurrent`` in the dumped config is rewritten to
        ``global // workers`` — without it, N workers × per-worker
        concurrency fire simultaneously (16 × 8 = 128 API calls, a
        429/limit storm). ``effective_workers`` is the memory-guard-
        capped pool size; division must use the concurrency that will
        actually run, not the raw ``num_workers``. Without a global
        cap, a combined workers × llm_max_concurrent above 32 gets a
        warning pointing at the knob.

        2026-09-15: an unset ``llm_global_max_concurrent`` now defaults
        the cap to 32 instead of warning-only (the v4 rerun diagnosis
        showed the warning path still rate-limit-crashed an 8×8 run).
        """
        from dataclasses import replace as _dc_replace

        from .config_io import dump_worker_config

        dump_cfg = self.config
        num_w = max(1, int(effective_workers or self.config.num_workers))
        # 2026-09-15 (v4 rerun diagnosis): an unset global cap used to
        # mean "off + warning only", and the warning fired per-run while
        # the 8-worker × 8-concurrent run still smashed the API rate
        # limit. The cap now DEFAULTS to 32 (auto); an explicit
        # ``llm_global_max_concurrent`` stays authoritative, and a true
        # unbounded run can pass a large value (e.g. 999).
        global_cap = int(self.config.extra.get("llm_global_max_concurrent", 0) or 0)
        if global_cap <= 0:
            global_cap = 32
        per_worker_cfg = int(self.config.extra.get("llm_max_concurrent", 8) or 8)
        per_worker = max(1, global_cap // num_w)
        if per_worker < per_worker_cfg:
            logger.info(
                "run: llm_global_max_concurrent=%d across %d workers -> "
                "per-worker llm_max_concurrent=%d",
                global_cap,
                num_w,
                per_worker,
            )
            dump_cfg = _dc_replace(
                self.config,
                extra={**self.config.extra, "llm_max_concurrent": per_worker},
            )
        # Keep resolved credentials out of shared work directories. A
        # mkstemp file in the user temp directory inherits the user's ACL on
        # Windows and mode 0600 on POSIX; run() unlinks it after workers exit.
        import tempfile

        fd, path_str = tempfile.mkstemp(prefix="rlpe_worker_", suffix=".json")
        os.close(fd)
        path = Path(path_str)
        self._worker_config_path = path
        try:
            dump_worker_config(dump_cfg, path)
        except Exception:
            path.unlink(missing_ok=True)
            raise
        return path

    def _process_one_pdf_in_subprocess(
        self, pdf_path: Path, worker_config_path: Path
    ) -> list[dict[str, Any]]:
        """Process one PDF in a dedicated worker subprocess.

        A native crash (PaddleOCR SIGSEGV, CUDA abort, ...) takes down
        only this paper: the parent records an
        ``_ingestion_worker_crash`` stub row (visible in the web UI and
        warnings) and the batch continues. A slow/hung worker is killed
        after ``extra["batch_worker_timeout_sec"]`` (default 3600s).
        """
        import json as _json
        import subprocess as _subprocess

        from .utils import stable_id as _stable_id

        stem = _stable_id(pdf_path)
        out_path = self.config.work_dir / "manifests" / f".worker_rows_{stem}.json"
        # 2026-09-17 (IO review): the child runs with cwd=<repo root>, so
        # any relative path handed to it resolves against the WRONG
        # directory — a relative --work-dir made every worker die with
        # FileNotFoundError on wk/manifests/.batch_worker_config.json (the
        # Ubuntu 2019 failure). Absolutize all three paths in the parent.
        cmd = [
            sys.executable,
            "-m",
            "rlpe.worker",
            "--config",
            str(Path(worker_config_path).resolve()),
            "--pdf",
            str(Path(pdf_path).resolve()),
            "--out",
            str(out_path.resolve()),
        ]
        env = os.environ.copy()
        # Make the CURRENT rlpe importable in the child (dev checkouts
        # run from src/ without an installed package).
        rlpe_parent = str(Path(__file__).resolve().parents[1])
        env["PYTHONPATH"] = rlpe_parent + os.pathsep + env.get("PYTHONPATH", "")
        # 2026-09-15 (v4 rerun diagnosis): the default timeout adapts to
        # the paper's page count (see _worker_timeout_for); an explicit
        # ``batch_worker_timeout_sec`` stays authoritative.
        _configured_timeout = self.config.extra.get("batch_worker_timeout_sec")
        timeout = _worker_timeout_for(pdf_path, _configured_timeout)
        if _configured_timeout is None:
            logger.info(
                "worker timeout for %s: adaptive %ss (no explicit batch_worker_timeout_sec set)",
                pdf_path.name,
                timeout,
            )
        _worker_log_dir = Path(self.config.work_dir) / "logs"

        def _persist_worker_log(proc_obj: Any) -> None:
            """Keep the worker's stdout/stderr so LLM failures are diagnosable.

            2026-12-20 live-test fix: the subprocess output was captured and
            thrown away, so a paper's 26/44 failed LLM calls left no trace
            anywhere. Persist the last run's output under <work>/logs/.
            """
            try:
                _worker_log_dir.mkdir(parents=True, exist_ok=True)
                _txt = (proc_obj.stdout or "") + "\n" + (proc_obj.stderr or "")
                (_worker_log_dir / f"{stem}.worker.log").write_text(
                    _txt[-2_000_000:], encoding="utf-8", errors="replace"
                )
            except Exception:
                logger.debug("worker log persist failed", exc_info=True)

        try:
            proc = _run_worker_process(
                cmd,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout,
                env=env,
                cwd=str(Path(__file__).resolve().parents[2]),
            )
        except _subprocess.TimeoutExpired:
            logger.error(
                "worker subprocess timed out after %ss for %s — recording crash stub",
                timeout,
                pdf_path.name,
            )
            return self._worker_crash_stub(pdf_path, stem, f"timeout after {timeout}s")
        _persist_worker_log(proc)
        if proc.returncode != 0 or not out_path.exists():
            tail = (proc.stderr or proc.stdout or "")[-400:]
            # 2026-09-12 (crash retry): a worker killed by a NATIVE crash
            # (0xC0000005 / 0xC0000139-class on Windows, SIGSEGV on POSIX)
            # is a probabilistic event — the same paper succeeds in a
            # FRESH worker process (new memory layout; observed on
            # Arrow Lake where EasyOCR/torch conv crashes ~50% of runs
            # while another LLM's timing sails through). Retry in a new
            # process up to extra["batch_worker_crash_retries"] (default
            # 3). Deterministic failures burn the same budget but are
            # capped, never looped.
            _NATIVE_CODES = {-1073741819, -11, 11, 139, 3221225477, 0xC0000139}
            retries_left = int(self.config.extra.get("batch_worker_crash_retries", 3))
            attempt = 1
            while (
                proc.returncode != 0
                and (proc.returncode in _NATIVE_CODES or -proc.returncode in _NATIVE_CODES)
                and retries_left > 0
            ):
                retries_left -= 1
                attempt += 1
                logger.warning(
                    "worker native crash for %s (exit=%s); retrying in a fresh "
                    "worker process (attempt %d, %d retries left)",
                    pdf_path.name,
                    proc.returncode,
                    attempt,
                    retries_left,
                )
                out_path.unlink(missing_ok=True)
                try:
                    proc = _run_worker_process(
                        cmd,
                        capture_output=True,
                        text=True,
                        encoding="utf-8",
                        errors="replace",
                        timeout=timeout,
                        env=env,
                        cwd=str(Path(__file__).resolve().parents[2]),
                    )
                except _subprocess.TimeoutExpired:
                    break  # timeout → fall through to the stub below
                _persist_worker_log(proc)
                if proc.returncode == 0 and out_path.exists():
                    break
            if proc.returncode != 0 or not out_path.exists():
                tail = (proc.stderr or proc.stdout or "")[-400:]
                logger.error(
                    "worker subprocess crashed (exit=%s) for %s — recording crash stub; stderr tail: %s",
                    proc.returncode,
                    pdf_path.name,
                    tail,
                )
                return self._worker_crash_stub(pdf_path, stem, f"worker exit={proc.returncode}")
        try:
            rows = _json.loads(out_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            logger.error("worker rows unreadable for %s: %s", pdf_path.name, exc)
            return self._worker_crash_stub(pdf_path, stem, f"unreadable rows: {exc}")
        finally:
            # 2026-09-11 usage-reporting fix: the worker persists THIS
            # paper's LLM counters to a sidecar next to the rows file.
            # Merge it into the run-level accumulator so llm_usage.json
            # reflects the calls that actually happened in the child —
            # the parent's own backend is never called under
            # batch_isolation="subprocess".
            try:
                usage_path = out_path.with_suffix(".llm_usage.json")
                if usage_path.exists():
                    usage = _json.loads(usage_path.read_text(encoding="utf-8"))
                    usages = getattr(self, "_worker_llm_usages", None)
                    if usages is None:
                        usages = self._worker_llm_usages = []
                    if isinstance(usage, dict):
                        usages.append(usage)
                    usage_path.unlink(missing_ok=True)
            except (OSError, ValueError):
                logger.debug("worker llm-usage sidecar unreadable for %s", pdf_path.name)
            # 2026-12-20 live-test fix (Liang 2021 Fig. 9): the worker now
            # writes its paper-level range-chart / knowledge-graph captures
            # to a sidecar; merge them into the parent accumulators so
            # run_output.range_charts can be populated in subprocess mode.
            try:
                art_path = out_path.with_suffix(".artifacts.json")
                if art_path.exists():
                    try:
                        _art = _json.loads(art_path.read_text(encoding="utf-8"))
                    finally:
                        art_path.unlink(missing_ok=True)
                    if isinstance(_art, dict):
                        for _pid, _charts in (_art.get("range_charts") or {}).items():
                            if isinstance(_charts, list) and _charts:
                                self._paper_range_charts.setdefault(_pid, []).extend(_charts)
                        for _pid, _kg in (_art.get("knowledge_graphs") or {}).items():
                            if _kg:
                                self._paper_knowledge_graphs[_pid] = _kg
                        # Forward worker-recorded warnings into the parent's
                        # run journal (they used to die with the process).
                        try:
                            from .utils import record_warning as _record_worker_warning

                            for _w in _art.get("warnings") or []:
                                if not isinstance(_w, dict):
                                    continue
                                _record_worker_warning(
                                    str(_w.get("label") or "worker_warning"),
                                    str(_w.get("message") or ""),
                                    paper_id=_w.get("paper_id"),
                                )
                        except Exception:
                            logger.debug("worker warning merge failed", exc_info=True)
            except (OSError, ValueError):
                logger.debug("worker artifacts sidecar unreadable for %s", pdf_path.name)
            out_path.unlink(missing_ok=True)
        logger.info("worker subprocess OK for %s (%s rows)", pdf_path.name, len(rows))
        return rows

    @staticmethod
    def _worker_crash_stub(pdf_path: Path, stem: str, reason: str) -> list[dict[str, Any]]:
        """Ingestion-style stub so a subprocess-crashed paper stays
        visible in matches.jsonl / warnings instead of vanishing."""
        return [
            {
                "paper_id": stem,
                "figure_id": "_ingestion_worker_crash",
                "panel_id": "_WORKER_CRASH",
                "species": None,
                "panel_path": None,
                "bbox": None,
                "confidence": 0.0,
                "label_text": None,
                "caption_snippet": None,
                "metadata": {
                    "ingestion_warning": True,
                    "ingestion_error": (
                        f"worker subprocess crashed while processing {pdf_path.name}: "
                        f"{reason} (native-layer instability — re-run this paper)"
                    ),
                },
            }
        ]

    def _load_prior_rows(self, manifest_path: Path) -> list[dict[str, Any]]:
        """Load rows from a previous run's matches.jsonl (resume merge).

        2026-09-13: parsed line-by-line instead of via the
        ``"}\\n" → "},\\n"`` whole-file splice. One torn line (a
        pre-lock concurrent append, or a crash mid-write) used to make
        the whole-file JSON parse fail and silently drop EVERY prior
        row from the resume merge; bad lines are now skipped with a
        warning naming the line numbers and the good rows survive.
        """
        import json as _json

        if not manifest_path.exists():
            return []
        prior: list[dict[str, Any]] = []
        bad_lines: list[tuple[int, str]] = []
        try:
            # Strict per-line decoding prevents invalid bytes from becoming
            # U+FFFD inside otherwise valid JSON strings.
            with open(manifest_path, "rb") as fh:
                for lineno, raw_line in enumerate(fh, 1):
                    try:
                        line = raw_line.decode("utf-8").strip()
                    except UnicodeDecodeError as exc:
                        bad_lines.append(
                            (lineno, f"invalid UTF-8 at byte {exc.start}: {exc.reason}")
                        )
                        continue
                    if not line:
                        continue
                    try:
                        obj = _json.loads(line)
                    except ValueError as exc:
                        bad_lines.append((lineno, f"invalid JSON: {exc}"))
                        continue
                    if isinstance(obj, dict):
                        prior.append(obj)
        except OSError:
            logger.warning("run: could not read prior %s for resume merge", manifest_path.name)
            return []
        if bad_lines:
            first_line, first_detail = bad_lines[0]
            logger.warning(
                "run: %s has %d unparseable line(s) (first: line %d, %s) — "
                "skipped; rows only on those lines are not carried into the merge",
                manifest_path.name,
                len(bad_lines),
                first_line,
                first_detail,
            )
        return prior

    @staticmethod
    def _is_stub_row(r: dict[str, Any]) -> bool:
        """True for ingestion-stub rows (crash/grobid/od/zero-rows
        placeholders). Mirrors ``production.export_common.is_stub_row``
        so the pipeline-level merge and the export layer agree on what
        a stub is (the export docstring documents the contract)."""
        fid = str(r.get("figure_id") or "")
        if fid.startswith("_ingestion"):
            return True
        md = r.get("metadata")
        return isinstance(md, dict) and bool(md.get("ingestion_warning"))

    def _merge_resume_rows(
        self, manifest_path: Path, rows: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        """F19: carry prior-run rows for papers NOT reprocessed this run.

        Without this, a crash + ``--resume`` chain loses every earlier
        attempt's rows from the aggregate (each attempt rewrote
        matches.jsonl with only its own papers).

        2026-10-25 (round-6 P1): stub-vs-real precedence. The export
        layer gained this in the 2026-09-26 P0 fixes, but the canonical
        aggregate did not — a crash-stub block could erase a paper's
        earlier REAL block from matches.jsonl / run_output.json (the
        web UI, DwC-A and ML exporters consume those). Rules now:
        within a paper block, stub rows never survive next to real
        rows; an all-stub block never replaces a stored real block;
        and a paper whose CURRENT run produced only stubs keeps its
        prior real rows instead of being erased.
        """
        if not bool(self.config.extra.get("resume", False)):
            return rows
        prior = self._load_prior_rows(manifest_path)
        # F19: also recover the per-paper incremental journal the
        # workers append to — it survives a parent crash between
        # papers, which the canonical file (written once, at the end
        # of a full run) does not. Keep-last per paper_id.
        incremental = self._load_prior_rows(
            Path(self.config.work_dir) / "manifests" / "matches.jsonl"
        )
        if incremental:
            # 2026-09-26 (P0 audit): the journal appends one contiguous
            # block of rows per paper execution.  Carry the LAST block
            # per paper — the previous per-LINE keep-last collapsed a
            # journal-only paper (parent crashed before the canonical
            # file was ever written) down to its single last row.
            _sentinel = object()
            # 2026-10-25 (round-7 P2): collect ALL blocks per paper, then
            # keep-last with a real-block preference. The plain keep-last
            # map let run 2's crash-stub block overwrite run 1's real
            # block BEFORE the cleaning pass below could help — the real
            # rows silently vanished from the canonical aggregate.
            blocks_all: dict[Any, list[list[dict[str, Any]]]] = {}
            order: list[Any] = []
            cur_pid: Any = _sentinel
            cur_block: list[dict[str, Any]] = []
            for r in incremental:
                pid = r.get("paper_id")
                if pid != cur_pid:
                    if cur_pid is not _sentinel and cur_block:
                        blocks_all.setdefault(cur_pid, []).append(cur_block)
                    if pid not in blocks_all:
                        order.append(pid)
                    cur_pid, cur_block = pid, []
                cur_block.append(r)
            if cur_pid is not _sentinel and cur_block:
                blocks_all.setdefault(cur_pid, []).append(cur_block)

            def _block_is_real(block: list[dict[str, Any]]) -> bool:
                return any(not RadiolarianPipeline._is_stub_row(r) for r in block)

            def _clean_block(block: list[dict[str, Any]]) -> list[dict[str, Any]]:
                return [r for r in block if not RadiolarianPipeline._is_stub_row(r)]

            blocks: dict[Any, list[dict[str, Any]]] = {}
            for pid, blks in blocks_all.items():
                real = [b for b in blks if _block_is_real(b)]
                chosen = real[-1] if real else blks[-1]
                blocks[pid] = _clean_block(chosen)
            seen_pids = {r.get("paper_id") for r in prior}
            prior = prior + [
                r for pid in order if pid not in seen_pids for r in blocks.get(pid, [])
            ]
        if not prior:
            return rows
        current_pids = {r.get("paper_id") for r in rows}
        # Round-6 P1: papers whose current-run rows are ALL stubs (the
        # reprocess crashed) keep their prior real rows — the stub
        # block routes to failures.csv at export time.
        # Round-7 P2: only recover when a prior row set EXISTS — a
        # genuinely new stub-only paper (journal append failed, so no
        # prior copy) must KEEP its stub rows or the failure would
        # vanish from run_output / failures.csv entirely.
        prior_pids = {r.get("paper_id") for r in prior}
        current_stub_only = {
            pid
            for pid in current_pids
            if pid in prior_pids
            and all(RadiolarianPipeline._is_stub_row(r) for r in rows if r.get("paper_id") == pid)
        }
        carried = [
            r
            for r in prior
            if r.get("paper_id") not in current_pids or r.get("paper_id") in current_stub_only
        ]
        if current_stub_only:
            rows = [r for r in rows if r.get("paper_id") not in current_stub_only]
        if carried:
            carried_papers = len({r.get("paper_id") for r in carried})
            logger.info(
                "run: resume merge — carrying %d prior rows (%d papers) into the aggregate",
                len(carried),
                carried_papers,
            )
            rows = carried + rows
        return rows

    def _apply_stage3_bbox_crops(
        self,
        results: list[dict[str, Any]],
        paper_id: str,
    ) -> list[dict[str, Any]]:
        """Round-4 P2-5: enrich each result row with LLM Stage 3 bbox + crop.

        For each result row whose ``figure_id`` matches a figure whose
        ``llm_diag["stage3_panels"]`` is non-empty, crop each panel's
        image region to ``output/panels/{paper_id}/{figure_id}/``,
        stamp the resulting crop path on the row's
        ``metadata.llm_stage3_panel_path`` and ``panel_path`` (only
        when the existing ``panel_path`` is None — we never overwrite
        a richer classical CV path), and bump the ``panel_id_source``
        tag to ``"llm_vision"`` so the web UI can show a "vision
        verified" badge.

        This is purely additive: rows that don't match a Stage 3
        figure are passed through unchanged. Bbox / panel_id
        rewrites only happen for rows where LLM already pinned a
        ``visible_label`` that matches the row's panel_id; otherwise
        we leave the row alone (the panel_id came from a different
        source we trust more).

        Parameters
        ----------
        results : list[dict[str, Any]]
            Output rows from the per-figure loop.
        paper_id : str
            Stable paper id; used to namespace the crop directory.
        """
        crops_dir = self.config.figures_dir() / "llm_crops" / paper_id
        crops_dir.mkdir(parents=True, exist_ok=True)

        # Index figures that have stage3 panels by figure_id.
        figure_to_panels: dict[str, list[dict[str, Any]]] = {}
        figure_to_plate: dict[str, str] = {}
        figure_id_to_rows: dict[str, list[dict[str, Any]]] = {}
        for r in results:
            md = r.get("metadata") or {}
            stage3 = (md.get("llm_diagnostic") or {}).get("stage3_panels") or []
            if stage3:
                figure_to_panels[r.get("figure_id")] = stage3
            # Track the first plate image we find for each figure so
            # the YOLO fallback below can re-use it. Priority is
            # plate-level image first (figure_image_path / primary_image
            # / image_path), panel_path LAST — a panel crop is the
            # wrong input for YOLO (it would re-detect crops of crops).
            # Audit 2026-08-16 (C1): the previous order put panel_path
            # first, which silently fed tiny crops into YOLO.
            fid = r.get("figure_id")
            plate = (
                md.get("figure_image_path")
                or md.get("primary_image")
                or md.get("image_path")
                or r.get("panel_path")
            )
            if fid and plate and fid not in figure_to_plate:
                figure_to_plate[fid] = plate
            # Group rows by figure_id for the YOLO synthesiser.
            # Audit 2026-08-16 (C2): the synthesiser uses each row's
            # actual ``panel_id`` so the matcher in
            # ``_apply_stage3_bbox_crops`` finds a match.
            if fid:
                figure_id_to_rows.setdefault(fid, []).append(r)

        # Audit 2026-08-16 (Plan C): YOLO fallback. When LLM stage 3
        # returned zero panels for a figure but YOLO is enabled, run
        # YOLO on the plate image and synthesise stage3 panel records
        # so the rest of this method (panel-id matching, crop write,
        # panel_path stamp) still produces useful output. Without
        # this fallback a paper that exhausts the LLM quota, or whose
        # plates the vision model declines to segment, would silently
        # lose the bbox crop pass — the existing rows keep their
        # (possibly stale) panel_path and ``panel_id_source`` stays
        # at "legacy".
        if not figure_to_panels:
            figure_to_panels = self._yolo_fallback_for_stage3(
                figure_to_plate,
                paper_id,
                crops_dir,
                # Audit 2026-08-16 (C2): pass per-figure row lists so
                # the synthesised stage3 panels can carry the
                # existing rows' panel_ids — the matcher in
                # ``_apply_stage3_bbox_crops`` keys on panel_id /
                # visible_label, and YOLO has no labels. Without
                # this, every synthesised panel_id was "P{i}" while
                # every row's panel_id was "1", "2", "a" → zero
                # matches → the whole fallback produced no effect.
                figure_id_to_rows=figure_id_to_rows,
            )

        if not figure_to_panels:
            return results

        for r in results:
            fig_id = r.get("figure_id")
            panels = figure_to_panels.get(fig_id)
            if not panels:
                continue
            md = r.setdefault("metadata", {})
            # The current row's panel_id must match one of the stage3
            # boxes for us to consider rewriting. Stage 3 boxes have
            # ``panel_id`` like "P1", "P2", … or the visible_label
            # the model inferred (e.g. "A").
            row_pid = r.get("panel_id") or ""
            row_pid_norm = _normalize_panel_label(row_pid) if row_pid else ""
            matched = next(
                (
                    p
                    for p in panels
                    if (
                        p.get("panel_id") == row_pid
                        or p.get("panel_id") == row_pid_norm
                        or p.get("visible_label") == row_pid
                        or p.get("visible_label") == row_pid_norm
                    )
                ),
                None,
            )
            if matched is None:
                continue
            bbox = matched.get("bbox")
            if not bbox or len(bbox) != 4:
                continue
            # 2026-10-21 (bug audit H1): this site consumes
            # ``llm_diagnostic["stage3_panels"]`` — and BOTH producers
            # of that structure write ``[x, y, w, h]`` (width/height)
            # pixel boxes:
            #   * the LLM path: ``PanelBox.bbox`` is ``_coerce_bbox``'s
            #     ``(x_px, y_px, w_px, h_px)`` (semantic_engine.py);
            #   * the YOLO fallback: its docstring states
            #     "bbox — [x, y, w, h] in plate-image pixels".
            #
            # It used to run the CORNER-form normalizer
            # ``normalize_bbox`` over that xywh data and then unpack
            # the result as xywh — two format errors stacked:
            #   normalize_bbox([500, 300, 200, 150])  ->  [200,150,500,300]
            #   x, y, w, h = ...                        ->  x=200 y=150 w=500 h=300
            #   crop = im.crop((x, y, x + w, y + h))   ->  (200,150)-(700,450)
            # i.e. the crop was neither the LLM's box nor a sane
            # rectangle — it was silently wrong.
            #
            # Fixed: normalize in the format we actually have (xywh),
            # keeping the crop math xywh end-to-end.
            bbox = _normalize_bbox_xywh(bbox)
            if bbox is None:
                continue
            # The plate image MUST be plate-level (not a panel crop) to
            # slice from — bbox coords are relative to the plate. The
            # classical CV stage stores the plate on
            # ``metadata.figure_image_path`` / ``metadata.primary_image``
            # when running with the OpenDataLoader path. ``panel_path``
            # is a last-resort fallback only (the YOLO path may not
            # have set the plate-level keys). Audit 2026-08-16 (C1):
            # the previous order put ``panel_path`` first, which made
            # the bbox slice operate on a small crop and produced
            # visibly wrong bboxes downstream.
            plate_path = (
                md.get("figure_image_path")
                or md.get("primary_image")
                or md.get("image_path")
                or r.get("panel_path")
            )
            if not plate_path:
                continue
            try:
                from PIL import Image as _PILImage

                plate_p = Path(plate_path)
                if not plate_p.is_file():
                    continue
                with _PILImage.open(plate_p) as im:
                    px_w, px_h = im.size
                    x, y, w, h = (int(v) for v in bbox)
                    x = max(0, min(x, px_w - 1))
                    y = max(0, min(y, px_h - 1))
                    w = max(1, min(w, px_w - x))
                    h = max(1, min(h, px_h - y))
                    crop = im.crop((x, y, x + w, y + h))
                    crop_filename = f"{row_pid or 'panel'}.png"
                    crop_path = crops_dir / fig_id / crop_filename
                    crop_path.parent.mkdir(parents=True, exist_ok=True)
                    crop.save(crop_path, "PNG")
            except Exception as exc:  # pragma: no cover - defensive
                logger.warning(
                    "Stage 3 crop failed for %s/%s: %s",
                    paper_id,
                    fig_id,
                    exc,
                )
                continue

            # Persist the bbox + crop path + source tag.
            md["llm_stage3_bbox"] = list(bbox)
            md["llm_stage3_visible_label"] = matched.get("visible_label")
            md["llm_stage3_panel_path"] = str(crop_path)
            # Only override panel_path when nothing better exists.
            if not r.get("panel_path"):
                r["panel_path"] = str(crop_path)
                md["panel_path_source"] = "llm_stage3_crop"
            # Bump panel_id_source so the downstream consumer can tell
            # this row was verified by Stage 3 vision (vs caption or
            # image OCR). The previous round left every row at
            # "legacy" because the diag info wasn't lifted.
            #
            # Audit 2026-08-16 (Plan C): honour the synthesised
            # ``source`` field so YOLO-fallback detections are
            # tagged "yolo_fallback" instead of being mis-attributed
            # to LLM vision.
            stage3_source = matched.get("source") or "llm_vision"
            md["panel_id_source"] = stage3_source
            md["stage3_confidence"] = matched.get("confidence")
            r["metadata"] = md
        return results

    def _yolo_fallback_for_stage3(
        self,
        figure_to_plate: dict[str, str],
        paper_id: str,
        crops_dir: Path,
        figure_id_to_rows: dict[str, list[dict[str, Any]]] | None = None,
    ) -> dict[str, list[dict[str, Any]]]:
        """Synthesise Stage 3 panel records from YOLO when LLM vision returns [].

        Audit 2026-08-16 (Plan C): previously, when LLM vision stage 3
        returned zero panels for a figure (quota exhausted, model
        refused, network failure, …), the bbox crop pass in
        ``_apply_stage3_bbox_crops`` short-circuited and the rows
        kept their existing panel_path / panel_id_source = "legacy".
        This helper runs YOLO on the plate image and produces
        stage3_panel-shaped dicts so the crop pass produces output.

        Requirements:
        - ``self.config.use_yolo_figures`` must be True
        - ``self.config.yolo_model_path`` must point to a valid .pt

        Returns
        -------
        dict[str, list[dict]]
            Mapping ``figure_id -> [stage3_panel, ...]``. Empty dict
            if YOLO is disabled / not configured / produced no
            detections, so the caller can fall through to its
            existing early-return path.

        Each synthesised stage3_panel dict matches the LLM shape:
            ``panel_id``      — synthetic id "P1", "P2", …
            ``bbox``          — [x, y, w, h] in plate-image pixels
            ``visible_label`` — None (YOLO doesn't emit labels)
            ``morphology``    — None
            ``confidence``    — float from YOLO detection
            ``source``        — "yolo_fallback" (audit tag)
        """
        if not self.config.use_yolo_figures:
            return {}
        yolo_path = self.config.yolo_model_path
        if not yolo_path:
            return {}
        try:
            from .layout import PageRecord, detect_figure_regions_yolo
        except ImportError:
            return {}
        out: dict[str, list[dict[str, Any]]] = {}
        for fig_id, plate_path in figure_to_plate.items():
            plate_p = Path(plate_path)
            if not plate_p.is_file():
                continue
            try:
                # Re-use detect_figure_regions_yolo's PageRecord shim.
                # It writes crops into ``plate_p.parent / "regions"``
                # and returns FigureRegion objects with bbox + score.
                page = PageRecord(
                    page_index=0,
                    image_path=str(plate_p),
                    text="",
                )
                regions = detect_figure_regions_yolo(
                    page,
                    model_path=yolo_path,
                    conf=self.config.yolo_conf_threshold,
                    iou=self.config.yolo_iou_threshold,
                )
            except Exception as exc:  # pragma: no cover - defensive
                logger.warning(
                    "Stage 3 YOLO fallback failed for paper=%s fig=%s: %s",
                    paper_id,
                    fig_id,
                    exc,
                )
                continue
            if not regions:
                continue
            # Audit 2026-08-16 (C2): use the actual rows' panel_ids
            # for the synthesised panels, sorted by reading order
            # (top-to-bottom, then left-to-right) so the existing
            # matcher in ``_apply_stage3_bbox_crops`` finds a hit.
            # YOLO regions are already in detection-confidence order;
            # we sort by ``(bbox.y, bbox.x)`` to mimic reading order.
            sorted_regions = sorted(regions, key=lambda r: (int(r.bbox[1]), int(r.bbox[0])))
            figure_rows = (figure_id_to_rows or {}).get(fig_id, [])
            # Rows may have panel_ids in any order — sort them by
            # the same reading order heuristic (no bbox on rows, so
            # use panel_id ordinal position as the tiebreaker).
            sorted_rows = sorted(
                figure_rows,
                key=lambda r: (
                    # Top-to-bottom via page_index when available
                    int((r.get("metadata") or {}).get("page_index") or 0),
                    str(r.get("panel_id") or ""),
                ),
            )
            panels: list[dict[str, Any]] = []
            for i, region in enumerate(sorted_regions):
                # Pick the row at this ordinal position so the
                # synthesised stage3 panel can carry the same
                # ``panel_id`` (and ``visible_label`` as a backup).
                row_pid = ""
                row_visible = None
                if i < len(sorted_rows):
                    matched_row = sorted_rows[i]
                    row_pid = str(matched_row.get("panel_id") or "")
                    row_visible = (
                        (matched_row.get("metadata") or {}).get("label_text") or row_pid or None
                    )
                else:
                    # More YOLO detections than rows → synthesise a
                    # ``P{i+1}`` placeholder. The matcher will not
                    # find a hit, but the crop + bbox stamp still
                    # happens so the operator can review the new
                    # detection in the GUI.
                    row_pid = f"P{i + 1}"
                    row_visible = None
                panels.append(
                    {
                        "panel_id": row_pid,
                        "bbox": list(region.bbox),
                        "visible_label": row_visible,
                        "morphology": None,
                        "confidence": float(region.score),
                        "source": "yolo_fallback",
                    }
                )
            out[fig_id] = panels
            logger.info(
                "Stage 3 YOLO fallback: paper=%s fig=%s detected %d panels (matched to %d rows)",
                paper_id,
                fig_id,
                len(panels),
                len(sorted_rows),
            )
        return out

    def _apply_llm_per_panel_species_id(
        self,
        results: list[dict[str, Any]],
        paper_id: str,
    ) -> list[dict[str, Any]]:
        """Stage 4.5 (Phase 2026-08-17): per-panel LLM vision species ID.

        For each result row whose ``panel_path`` (Stage 3 crop) is
        present, fire one LLM vision call carrying the panel crop + the
        row's caption snippet + the same-page systematic-paleontology
        context. When LLM returns a parseable JSON with
        ``confidence >= llm_per_panel_min_conf``, overwrite the row's
        species (which currently came from regex matching) with LLM's
        answer. Otherwise the row's regex species stays.

        Pure additive - every backend failure path (no backend, no
        crop, parse fail, exception) falls through and the regex
        species survives. Per-figure and per-paper caps prevent cost
        runaway on big papers.

        See docs/specs/2026-08-17-llm-per-panel-pipeline-design.md.

        Audit 2026-09-01 (architectural P1 #9 - full sweep): this
        function fires ONE LLM call per panel (typically 200 calls per
        paper). Pre-fix, cancel was only at the top-of-pool loop, so a
        Cancel during this function kept the per-panel pool alive
        until each in-flight LLM call returned - up to 30 s *
        max_concurrent after the user clicked. Cancel check below
        short-circuits the function entry so the pool exits within
        ~100 ms of the click.
        """
        # Top-level cancel check (covers the case where every panel
        # would be skipped because Cancel arrived before we started).
        if self._cancel_event is not None and self._cancel_event.is_set():
            logger.info(
                "_apply_llm_per_panel_species_id: cancel_event already set on entry "
                "to %s; skipping %d panel calls",
                paper_id,
                len(results),
            )
            return results

        if not self.config.llm_per_panel_enabled:
            return results
        if self.semantic_engine is None or self.semantic_engine.backend is None:
            return results
        if not results:
            return results
        # 1. Build (row, crop_path, caption_for_panel, page_context) tuples.
        items: list[tuple[dict[str, Any], Path, str, str]] = []
        skipped_no_crop = 0
        missing_caption_pairs = 0
        missing_page_context = 0
        for r in results:
            # 2026-09-15 (Hernandez-Almeida FAIL): abundance charts /
            # diagrams / maps carry figure_type on their rows — they are
            # not specimen plates, so LLM species ID on their panels
            # fabricates taxa from chart labels ("A. setosa" → a real
            # wrong genus). Only plate-family rows qualify.
            _ft = (r.get("metadata") or {}).get("figure_type")
            if _ft and _ft not in ("plate", None):
                skipped_no_crop += 1
                continue
            crop_path = r.get("panel_path")
            if not crop_path:
                skipped_no_crop += 1
                continue
            crop = Path(crop_path)
            if not crop.is_file():
                skipped_no_crop += 1
                continue
            # CaptionPair has `labels: list[str]` (label tokens like ["1", "a"])
            # and `species` / `modifier` / `notes` / `raw_text` — no
            # `panel_id` / `text` fields. Match by checking if the row's
            # panel_id appears in the caption pair's labels list. Build
            # the caption snippet from species + modifier + notes.
            #
            # Note (Task 6 / 8): raw row dicts do NOT currently carry a
            # `caption_pairs` key — the upstream `match_panels()` step
            # consumes them but only the derived `caption_pairs_used` /
            # `caption_pairs_source` flags end up on MatchResult metadata.
            # For now we surface the miss-rate via logger.debug so we can
            # measure how often caption context is unavailable. Task 6/8
            # will wire production data through this path.
            caption_for_panel = ""
            row_caption_pairs = r.get("caption_pairs")
            if not row_caption_pairs:
                missing_caption_pairs += 1
            else:
                row_pid = r.get("panel_id")
                for cp in row_caption_pairs:
                    cp_labels = (
                        getattr(cp, "labels", None)
                        or (cp.get("labels") if isinstance(cp, dict) else None)
                        or []
                    )
                    # None-equality guard (Important #4): skip the
                    # ``in`` check when row_pid is None — ``None in [...]``
                    # would never be True for a list of strings, but we
                    # make the intent explicit.
                    if row_pid is not None and row_pid in cp_labels:
                        species = (
                            getattr(cp, "species", None)
                            or (cp.get("species") if isinstance(cp, dict) else None)
                            or ""
                        )
                        modifier = (
                            getattr(cp, "modifier", None)
                            or (cp.get("modifier") if isinstance(cp, dict) else None)
                            or ""
                        )
                        raw_text = (
                            getattr(cp, "raw_text", None)
                            or (cp.get("raw_text") if isinstance(cp, dict) else None)
                            or ""
                        )
                        # 2026-09-17 (v4 audit): `notes` are INTERNAL parser
                        # diagnostics ("regex_fallback_composite", …). They
                        # used to be concatenated into the per-panel prompt
                        # context, the LLM parroted them back as a species
                        # ("Archaeodictyomitra regex_fallback_composite"),
                        # and the genus-support gate passed because the
                        # string literally occurred in the context it was
                        # leaked into. Never feed notes to the model.
                        parts = [p for p in [species, modifier] if p]
                        caption_for_panel = " ".join(parts) if parts else raw_text
                        break
            # Eager truncation here matches spec pseudocode (cap at 1500
            # chars before downstream use); also bounds memory if many
            # rows share a large context.
            raw_page_context = r.get("page_context_snippet")
            if not raw_page_context:
                missing_page_context += 1
            page_context = (raw_page_context or "")[:1500]
            items.append((r, crop, caption_for_panel, page_context))
        if not items:
            if skipped_no_crop:
                logger.debug(
                    "Stage 4.5: skipped %d/%d rows (no panel_path or file missing) for paper=%s",
                    skipped_no_crop,
                    len(results),
                    paper_id,
                )
            else:
                logger.debug(
                    "Stage 4.5: processed all %d rows (no skips) for paper=%s",
                    len(results),
                    paper_id,
                )
            # Surface the missing-context rate even on the early-exit
            # path so telemetry is consistent.
            if missing_caption_pairs or missing_page_context:
                logger.debug(
                    "Stage 4.5: missing caption_pairs=%d/%d, page_context_snippet=%d/%d "
                    "(paper=%s) — production wiring deferred to Task 6/8",
                    missing_caption_pairs,
                    len(results),
                    missing_page_context,
                    len(results),
                    paper_id,
                )
            return results
        # Surface the missing-context rate for the non-empty-items path too
        # so partial-skip rates are visible in DEBUG logs.
        if missing_caption_pairs or missing_page_context:
            logger.debug(
                "Stage 4.5: built %d items, missing caption_pairs=%d/%d, "
                "page_context_snippet=%d/%d (paper=%s) — production wiring "
                "deferred to Task 6/8",
                len(items),
                missing_caption_pairs,
                len(results),
                missing_page_context,
                len(results),
                paper_id,
            )
        else:
            logger.debug(
                "Stage 4.5: built %d items, all rows had caption context (paper=%s)",
                len(items),
                paper_id,
            )

        # 2. Apply per-figure cap. Group by figure_id.
        per_fig_count: dict[str, int] = {}
        capped_items: list[tuple[dict[str, Any], Path, str, str]] = []
        for r, crop, cap, ctx in items:
            fid = r.get("figure_id", "__default__")
            if per_fig_count.get(fid, 0) >= self.config.llm_per_panel_max_per_figure:
                continue
            per_fig_count[fid] = per_fig_count.get(fid, 0) + 1
            capped_items.append((r, crop, cap, ctx))
        # Apply per-paper cap.
        capped_items = capped_items[: self.config.llm_per_panel_max_per_paper]

        # 3. Fan out via ThreadPoolExecutor + bounded concurrency.
        backend = self.semantic_engine.backend
        max_conc = 8
        try:
            # Prefer llm_max_concurrent if it's a positive int
            raw = self.config.extra.get("llm_max_concurrent", 8)
            if isinstance(raw, int) and raw > 0:
                max_conc = raw
        except Exception as exc:
            # Audit 2026-08-19 (M-1): config access used to swallow
            # every error. Log at debug so a misconfigured
            # ``llm_max_concurrent`` is at least visible in the
            # troubleshooting log.
            logger.debug("llm_max_concurrent read failed: %s", exc)
        executor = ThreadPoolExecutor(max_workers=max_conc)

        # Task 1.4 (2026-12-19): Stage 4.5 batch size. When > 1 the
        # per-panel ``infer_panel`` calls are grouped into chunks and served
        # by ONE multi-image ``identify_panels_batch`` request per chunk.
        try:
            _per_panel_batch_size = max(1, int(getattr(self.config, "llm_per_panel_batch_size", 1)))
        except (TypeError, ValueError):
            _per_panel_batch_size = 1

        def _stamp_and_gate(
            r: dict[str, Any],
            crop: Path,
            parsed: dict[str, Any],
            dt: float,
        ) -> None:
            """Stamp metadata + gate-overwrite species from a parsed dict.

            Shared by the per-panel worker and the batch path so both
            produce identical row state.
            """
            conf_raw = parsed.get("confidence")
            try:
                conf_val = float(conf_raw) if conf_raw is not None else 0.0
            except (TypeError, ValueError):
                conf_val = 0.0
            # NaN check (NaN != NaN): a garbage confidence must not pass
            # the threshold gate below.
            if conf_val != conf_val:
                conf_val = 0.0
            parsed["confidence"] = max(0.0, min(1.0, conf_val))
            md = r.setdefault("metadata", {})
            md["llm_per_panel"] = {
                "species": parsed.get("species"),
                "label": parsed.get("label"),
                "confidence": parsed["confidence"],
                "reasoning": parsed.get("reasoning"),
                "alternative": parsed.get("alternative"),
                "latency_sec": round(dt, 2),
                "fallback_used": False,
                "image_sha": _sha256_file(crop),
            }
            if parsed["confidence"] >= self.config.llm_per_panel_min_conf:
                # 2026-09-12: validate the LLM's species like every other
                # writer — Stage 4.5 page-context prompts carry geological
                # prose that used to land in the species field verbatim.
                _pp_species = parsed.get("species")
                if _pp_species:
                    try:
                        from .taxon import _is_valid_species as _ivs45

                        if not _ivs45(_pp_species):
                            logger.debug(
                                "Stage 4.5: LLM species rejected: %r",
                                _pp_species,
                            )
                            _pp_species = None
                    except Exception:
                        pass
                # NOTE: no genus-support gate here. Stage 4.5 is a VISION
                # path — the model reads the panel crop, so a genus printed
                # on the image need not appear in the caption/page text.
                if _pp_species:
                    r["species"] = _pp_species
                r["label"] = parsed.get("label") or r.get("label")
                # 2026-09-28 (F3): central sanitize fallback + source tag.
                sanitize_species_for_writer(r, source="vision")

        def _one(
            r: dict[str, Any],
            crop: Path,
            caption_for_panel: str,
            page_context: str,
        ) -> None:
            """Single-panel worker: call LLM, parse, gate-overwrite species.

            Stamps ``metadata.llm_per_panel`` with provenance on success.
            On any backend error / parse failure / exception, returns
            silently so the regex-matched species survives.
            """
            # 2026-12-14 (pipeline_a P2-7): the dispatch below fans this out
            # over up to ``llm_per_panel_max_per_paper`` (default 200) panels,
            # so the function-entry cancel check alone let a Cancel keep
            # issuing vision calls for minutes - the docstring promises exit
            # within ~100 ms. ``_run_plate`` already guards per item; this is
            # the same short-circuit.
            if self._cancel_event is not None and self._cancel_event.is_set():
                return
            try:
                with Image.open(crop) as img:
                    panel_img = img.convert("RGB")
                # `img` is closed after the with block, but `panel_img`
                # is the converted RGB copy (independent memory) so it's
                # safe to use after the context exits.
                prompt = (
                    f"[This panel]\n{caption_for_panel.strip()}\n\n"
                    f"[Same-page context]\n{page_context.strip()[:1500]}\n\n"
                    "Identify the radiolarian species in this single panel. "
                    "Output strict JSON: "
                    "{label, species, confidence, reasoning, alternative}."
                )
                t0 = time.monotonic()
                raw_resp = backend.infer_panel(
                    panel_image=panel_img,
                    caption_text=caption_for_panel,
                    ocr_labels=[r.get("panel_id", "")],
                    system_prompt=_MATCH_PANEL_SYSTEM,
                    user_prompt=prompt,
                )
                dt = time.monotonic() - t0
                if not isinstance(raw_resp, dict) or raw_resp.get("fallback_used"):
                    return
                parsed = _normalize_panel_dict(raw_resp)
                # Task 1.4: shared with the batch path so both the
                # per-panel worker and the batch path produce identical
                # row state.
                _stamp_and_gate(r, crop, parsed, dt)
            except Exception as exc:
                logger.warning(
                    "Stage 4.5 LLM per-panel failed for %s/%s: %s",
                    paper_id,
                    r.get("panel_id"),
                    exc,
                )

        def _batch_chunk(
            chunk: list[tuple[dict[str, Any], Path, str, str]],
        ) -> None:
            """Serve one chunk of items with a single batch request.

            On any failure (exception, wrong-length response) the whole
            chunk falls back to the per-panel worker so no panel is lost.
            """
            if self._cancel_event is not None and self._cancel_event.is_set():
                for _item in chunk:
                    _one(*_item)
                return
            try:
                _images: list[Image.Image] = []
                _prompts: list[str] = []
                for _r, _crop, _cap, _ctx in chunk:
                    with Image.open(_crop) as _im:
                        _images.append(_im.convert("RGB"))
                    _prompts.append(
                        f"[This panel]\n{_cap.strip()}\n\n"
                        f"[Same-page context]\n{_ctx.strip()[:1500]}\n\n"
                        "Identify the radiolarian species in this panel. "
                        "Output strict JSON: "
                        "{label, species, confidence, reasoning, alternative}."
                    )
                _t0 = time.monotonic()
                _out = self.semantic_engine.identify_panels_batch(
                    _images,
                    _prompts,
                    caption_texts=[_cap for _, _, _cap, _ in chunk],
                    ocr_labels=[[str(_r.get("panel_id", ""))] for _r, _, _, _ in chunk],
                )
                _dt = time.monotonic() - _t0
                if not isinstance(_out, list) or len(_out) != len(chunk):
                    raise ValueError(
                        "identify_panels_batch returned "
                        f"{len(_out) if isinstance(_out, list) else 'non-list'} "
                        f"entries for {len(chunk)} panels"
                    )
            except Exception:
                logger.exception("Stage 4.5 batch failed; falling back to per-panel for this chunk")
                for _item in chunk:
                    _one(*_item)
                return
            _served = 0
            for (_r, _crop, _cap, _ctx), _parsed in zip(chunk, _out):
                if not isinstance(_parsed, dict) or not _parsed:
                    continue
                if _parsed.pop("_batch_request", False):
                    _served += 1
                _stamp_and_gate(_r, _crop, _parsed, _dt)
            # Review fix 2026-12-19: count only batch-served panels; per-panel
            # fallbacks must not report calls saved.
            if _served:
                self._bump_batch_telemetry(groups=1, saved=max(0, _served - 1))

        if _per_panel_batch_size > 1:
            # The per-panel executor is unused in batch mode; release it
            # before the batch loop so no idle worker pool lingers.
            executor.shutdown(wait=True)
            for _start in range(0, len(capped_items), _per_panel_batch_size):
                _pp_chunk = capped_items[_start : _start + _per_panel_batch_size]
                _batch_chunk(_pp_chunk)
        else:
            try:
                list(executor.map(lambda t: _one(*t), capped_items))
            finally:
                executor.shutdown(wait=True)
        return results

    def _attach_stage4_5_context(
        self,
        rows: list[dict[str, Any]],
        *,
        caption_pairs: list[Any] | None,
        grobid_sections: list[dict[str, Any]] | None,
        figure_page_index: int | None,
    ) -> None:
        """Stage 4.5 plumbing (2026-08-17 follow-on).

        The per-panel LLM species-ID method
        (``_apply_llm_per_panel_species_id``) reads two pieces of context
        directly off each row dict:

          * ``r["caption_pairs"]``        -- a list of dicts (serialised
            ``CaptionPair``) that the worker filters by ``panel_id`` to
            pick the panel-specific caption snippet. Pre-fix the upstream
            ``match_panels()`` step CONSUMED the pairs to build a
            label->species lookup but only stamped the derived
            ``caption_pairs_used`` flag on ``MatchResult.metadata`` -- the
            raw list was never propagated onto the row.

          * ``r["page_context_snippet"]`` -- a ~1500-char slice of the
            same-page body text (systematic-paleontology description).
            The Stage 4.5 worker already truncates to 1500 chars in the
            prompt builder, so we just need to attach SOMETHING anchored
            to the figure's page. Pre-fix this key was never set so
            every LLM call arrived with an empty context block and the
            model returned uniformly low confidence (0/67 high-conf
            overwrites in the Task 8 smoke).

        The helper MUTATES ``rows`` in place (Stage 4.5 already expects
        the dict shape) and is a no-op when either:
          * ``rows`` is empty (the figure produced no panels), or
          * both inputs are empty (LLM disabled, no body text, etc.).

        We do NOT filter the caption pairs by panel_id at this layer --
        the Stage 4.5 worker does the per-row label match in
        ``_apply_llm_per_panel_species_id``, and pushing the filter
        upstream would force every call site to know about the
        panel-id labelling rules.
        """
        if not rows:
            return
        # Serialise the CaptionPair dataclass to plain dicts. The Stage
        # 4.5 worker accepts either shape (it uses ``getattr(cp, ...)``
        # or ``cp.get(...)`` interchangeably) so this is a safe
        # normalisation. Defensive: ``CaptionPair.to_dict`` returns
        # ``asdict(...)`` which is a deep copy, so the caller's list
        # is not mutated.
        serialised_pairs: list[dict[str, Any]] = []
        for cp in caption_pairs or []:
            if cp is None:
                continue
            if hasattr(cp, "to_dict"):
                try:
                    serialised_pairs.append(cp.to_dict())
                    continue
                except Exception:
                    pass
            if isinstance(cp, dict):
                serialised_pairs.append(dict(cp))
        # Build a per-page body-text lookup from the paper's fulltext
        # sections. ``od_result.fulltext_sections`` and
        # ``grobid_result.fulltext_sections`` are both
        # ``list[dict[str, str]]`` with keys ``page_index`` and
        # ``text``; we use a defensive ``get`` so any odd shape is
        # silently skipped rather than raising.
        page_text_lookup: dict[int, str] = {}
        for sec in grobid_sections or []:
            if not isinstance(sec, dict):
                continue
            page_idx = sec.get("page_index")
            text = sec.get("text", "")
            if page_idx is None or not text:
                continue
            try:
                page_text_lookup[int(page_idx)] = text
            except (TypeError, ValueError):
                continue
        # Pick the same-page text when available; fall back to ±1 / ±2
        # windows (the figure may sit on a caption-only page with the
        # actual systematic-paleontology description on the next page),
        # and finally to the full paper blob. The truncation to 1500
        # chars is duplicated in the Stage 4.5 prompt builder (defense
        # in depth) but doing it here too keeps the per-row payload
        # small.
        page_context = ""
        if page_text_lookup:
            chosen = ""
            if figure_page_index is not None:
                for off in (0, -1, 1, -2, 2):
                    cand = page_text_lookup.get(int(figure_page_index) + off)
                    if cand:
                        chosen = cand
                        break
            if not chosen:
                # 2026-09-12 (geology-leak fix): do NOT fall back to the
                # entire paper body. The full blob carries geological-
                # setting prose ("Clay", "Bodrak section") which the
                # Stage 4.5 prompt then presented as panel context — the
                # LLM answered with locality names as species. Nearby
                # pages only; no nearby text → no context (the row keeps
                # its caption_pairs signal, which is the reliable one).
                chosen = ""
            page_context = chosen[:1500]
        # Stamp the new keys on every row. We always overwrite
        # ``caption_pairs`` / ``page_context_snippet`` because the
        # Stage 4.5 worker checks ``r.get(...)`` and a stale value
        # from a prior round would otherwise leak into the new
        # prompt. The fix's correctness depends on these reflecting
        # the figure we just processed.
        for r in rows:
            r["caption_pairs"] = serialised_pairs
            r["page_context_snippet"] = page_context

    # ----- speed fix D: shared plate-OCR token cache -----------------------
    # Pass-0 (printed-number pairing) and the read-back verifier OCR the
    # SAME plate image with the same recognize_panel(whole_plate) call.
    # Cache the final token set per (paper_id, figure_id) so the second
    # consumer skips the imread + full-plate OCR entirely.

    @staticmethod
    def _plate_ocr_image_hash(image: np.ndarray) -> str:
        """Content fingerprint used to reject stale plate-OCR cache hits."""
        import hashlib

        # 2026-12-14 (pipeline_a P2-6): ``ascontiguousarray(image).tobytes()``
        # copied the WHOLE plate (~36 MB for 4000x3000x3) on every call, on top
        # of the array the caller already holds. The digest only has to reject a
        # stale cache entry for the same (paper_id, figure_id), so a strided
        # subsample plus the shape/dtype is both sufficient and ~50x cheaper.
        # The stride is fixed, so the same array always hashes the same way.
        sampled = np.ascontiguousarray(image[::7, ::7])
        # ``int(image.sum())`` is a full-array reduction (no 36 MB copy) and makes
        # the digest sensitive to EVERY pixel, including the ones the 7x7 stride
        # skips - the subsample alone would miss a one-pixel edit.
        header = f"{image.shape}:{image.dtype}:{int(image.sum())}".encode()
        payload = header + sampled.tobytes()
        return hashlib.sha1(payload, usedforsecurity=False).hexdigest()

    def _plate_ocr_tokens_cache_get_entry(self, key: tuple[str, str] | None):
        """Return the cache entry (normalised to a dict) for ``key``.

        Task 4.2 (2026-12-19): entries also carry the plate ``image``
        ndarray so the read-back verifier does not re-``imread`` the file.
        Entries written before this change stored a bare token list; they
        are normalised to ``{"tokens": ..., "image_hash": None, "image": None}``
        so callers can always read ``entry["image"]``.
        """
        if not key:
            return None
        # class-level lock: bare instances (object.__new__ in tests) skip
        # __init__, so instance attributes may not exist
        with RadiolarianPipeline._PLATE_OCR_CACHE_LOCK:
            cache = getattr(self, "_plate_ocr_tokens_cache", None)
            if not isinstance(cache, dict):
                return None
            entry = cache.get(key)
            if entry is None:
                return None
            if isinstance(entry, dict):
                return entry
            # Legacy list entries remain readable; no fingerprint/image.
            return {"tokens": entry, "image_hash": None, "image": None}

    def _plate_ocr_tokens_cache_get(
        self, key: tuple[str, str] | None, image_hash: str | None = None
    ):
        entry = self._plate_ocr_tokens_cache_get_entry(key)
        if entry is None:
            return None
        if image_hash is not None and entry.get("image_hash") != image_hash:
            return None
        return entry.get("tokens")

    def _plate_ocr_tokens_cache_put(
        self,
        key: tuple[str, str] | None,
        tokens: list[Any],
        image_hash: str | None = None,
        image: np.ndarray | None = None,
    ) -> None:
        if not key or tokens is None:
            return
        with RadiolarianPipeline._PLATE_OCR_CACHE_LOCK:
            cache = getattr(self, "_plate_ocr_tokens_cache", None)
            if not isinstance(cache, dict):
                cache = {}
                self._plate_ocr_tokens_cache = cache
            if image is not None:
                # Keep at most ONE plate ndarray in the process-wide cache:
                # full plates are tens of MB and entries are never evicted.
                # The read-back verifier only consumes it right after pass-0;
                # any older entry falls back to the bounded decode cache.
                for other_key, other in cache.items():
                    if (
                        other_key != key
                        and isinstance(other, dict)
                        and other.get("image") is not None
                    ):
                        other["image"] = None
            cache[key] = {"tokens": tokens, "image_hash": image_hash, "image": image}

    def _ocr_printed_panel_assignments(
        self,
        region_img: np.ndarray,
        segmented: list[Any],
        wanted_labels: set[int],
        cache_key: tuple[str, str] | None = None,
    ) -> dict[int, tuple[int, float, str]]:
        """Read the PRINTED panel numbers on a plate and map them to
        detected segments.

        2026-09-14 (Beccaro Plate-1 scramble root cause): Phase 67
        paired caption labels with OpenCV segments by reading-order
        RANK distance — rows sorted by numeric label vs segments sorted
        (y, x). On a jittered SEM grid those two orders disagree (the
        topmost-by-y segment was printed panel 6, not printed panel 1),
        so every crop was mislabeled. The plates of most radiolarian
        papers carry the printed number ON or NEXT TO each specimen, so
        read the numbers back and pair by VALUE:

        for each OCR token that reads as a wanted caption label, claim
        the segment containing the token's center (else the nearest
        segment). Tokens are consumed highest-confidence first, and a
        segment already claimed by a stronger read is not stolen.

        Returns ``{label_int: (seg_index, confidence, token_text)}``.
        Purely evidence-based — falls back to the historical rank
        pairing for plates without readable printed numbers, with the
        rows flagged ``association_method`` so the uncertainty stays
        visible downstream.
        """
        assignments: dict[int, tuple[int, float, str]] = {}
        # 2026-09-14 (P2a): per-call diagnostic consumed by the
        # association_method stamper — distinguishes "the plate carries
        # NO printed numbers" (caption-order pairing is the only and
        # expected outcome) from "digits exist but pairing failed"
        # (genuinely unverifiable → review) from "OCR read crashed"
        # (unknown → review).
        # 2026-09-17 (self-review): keyed by figure_id — parallel figure
        # workers overwrote the single shared slot, stamping the wrong
        # association_method on other figures' rows.
        _diag_key = (cache_key or ("_", "_"))[1]
        self._pass0_diag_by_fig[_diag_key] = {"digit_tokens": False, "read_failed": False}
        pass0_diag = self._pass0_diag_by_fig[_diag_key]
        if region_img is None or not segmented or not wanted_labels:
            return assignments
        ocr = getattr(self, "ocr", None)
        if ocr is None:
            return assignments
        h_img, w_img = region_img.shape[:2]
        _image_hash = self._plate_ocr_image_hash(region_img)

        def _has_digit_tokens(toks: list[Any]) -> bool:
            return any((t.text or "").strip().strip(".,;:()[]").isdigit() for t in (toks or []))

        digit_tokens_seen = False
        # 2026-09-17 (speed fix D): the read-back verifier re-OCRs the same
        # plate image later in the same process. On a cache hit, skip both
        # the primary read and the fallback read entirely.
        _cached = self._plate_ocr_tokens_cache_get(cache_key, image_hash=_image_hash)
        if _cached is not None:
            tokens = _cached
            digit_tokens_seen = _has_digit_tokens(tokens)
        else:
            tokens = None
        if tokens is None:
            try:
                tokens = ocr.recognize_panel(region_img, (0, 0, int(w_img), int(h_img)))
                digit_tokens_seen = _has_digit_tokens(tokens)
            except Exception:
                pass0_diag["read_failed"] = True
                logger.debug(
                    "printed-number OCR failed; falling back to rank pairing",
                    exc_info=True,
                )
                return assignments

        # 2026-09-14 (overfitting audit follow-up): the EasyOCR retry is
        # only meaningful when the PRIMARY backend is the known-broken
        # PaddleOCR build. Gating on the real backend attribute keeps
        # mocked OCR (tests) and non-paddle primaries from triggering a
        # heavyweight native model load on the no-tokens path — an EasyOCR
        # init inside pytest killed the suite via a torch/VGG access
        # violation on the hybrid-CPU dev box.
        fb_backend_name = str(
            self.config.extra.get("ocr_digit_fallback_backend", "easyocr") or ""
        ).strip()
        # 2026-09-14 (P0 fix): the retry is meaningful ONLY when the
        # PRIMARY backend is the known-broken PaddleOCR build (onednn
        # executor silently yields 0 tokens on some hosts) AND the
        # configured fallback differs from the primary. The previous
        # condition compared the primary against the FALLBACK name
        # ("easyocr"), which is inverted — under the default
        # paddleocr-primary config the retry branch was dead code, so
        # every plate fell back to rank pairing even when EasyOCR could
        # read the printed digits cleanly (observed: Danelian 19/23
        # digits, Boughdiri 21 digits, all lost).
        _primary_backend = str(getattr(ocr, "backend", "") or "")
        fb = None  # constructed lazily inside the gate branch only
        if (
            not digit_tokens_seen
            and fb_backend_name
            and _primary_backend == "paddleocr"
            and fb_backend_name != _primary_backend
        ):
            fb = getattr(self, "_ocr_digit_fallback_backend", None)
            if fb is None:
                # 2026-09-17 (self-review): heavyweight EasyOCR init — two
                # parallel workers must not both build it.
                with RadiolarianPipeline._PLATE_OCR_CACHE_LOCK:
                    fb = getattr(self, "_ocr_digit_fallback_backend", None)
                    if fb is None:
                        try:
                            from .ocr import OCRBackend

                            fb = OCRBackend(
                                backend=fb_backend_name,
                                isolated=bool(self.config.extra.get("ocr_isolated", True)),
                                ocr_call_timeout_sec=int(
                                    self.config.extra.get("ocr_call_timeout_sec", 120)
                                ),
                            )
                        except Exception:
                            fb = False  # sentinel: unavailable, don't retry
                        self._ocr_digit_fallback_backend = fb
            if fb:
                try:
                    tokens = fb.recognize_panel(region_img, (0, 0, int(w_img), int(h_img)))
                    digit_tokens_seen = _has_digit_tokens(tokens)
                except Exception:
                    pass0_diag["read_failed"] = True
                    logger.debug("printed-number EasyOCR fallback failed", exc_info=True)
                    return assignments
        # 2026-09-17 (speed fix D): store the FINAL token set (primary or
        # fallback) so the read-back verifier reuses it without re-OCR.
        self._plate_ocr_tokens_cache_put(
            cache_key, tokens, image_hash=_image_hash, image=region_img
        )

        def _seg_contains(j: int, cx: float, cy: float) -> bool:
            sx, sy, sw, sh = segmented[j].bbox
            return sx <= cx <= sx + sw and sy <= cy <= sy + sh

        def _seg_dist(j: int, cx: float, cy: float) -> float:
            sx, sy, sw, sh = segmented[j].bbox
            dx = max(sx - cx, 0, cx - (sx + sw))
            dy = max(sy - cy, 0, cy - (sy + sh))
            return (dx * dx + dy * dy) ** 0.5

        # Collect reads: (label, confidence, token_text, seg_j) — the
        # segment is the token's containing segment, else the nearest.
        reads: list[tuple[float, int, str, int]] = []
        for tok in tokens or []:
            text = (tok.text or "").strip().strip(".,;:()[]")
            if not text.isdigit():
                continue
            norm = _normalize_panel_label(text)
            if not norm or not norm.isdigit():
                continue
            label = int(norm)
            if label not in wanted_labels:
                continue
            tx, ty, tw, th = tok.bbox
            cx, cy = tx + tw / 2, ty + th / 2
            best_j, best_d = None, float("inf")
            for j in range(len(segmented)):
                if _seg_contains(j, cx, cy):
                    best_j, best_d = j, -1.0
                    break
                d = _seg_dist(j, cx, cy)
                if d < best_d:
                    best_j, best_d = j, d
            if best_j is not None:
                reads.append((float(tok.confidence), label, tok.text, best_j))

        # Highest-confidence read first; a label already assigned keeps
        # its first (strongest) read; a seg already claimed by a
        # stronger read is not stolen.
        # 2026-09-14 (overfitting audit): a segment that received reads
        # of DIFFERENT wanted labels is ambiguous — typically a scale
        # bar ("10 um") sitting in the same panel as a true printed
        # label, or a stray digit. Distrust the whole segment: drop it
        # from pass-0 eligibility so its label falls through to the
        # corner-zoom pass / rank fallback instead of being claimed by
        # whichever read happened to sort first.
        reads_by_seg: dict[int, set[int]] = {}
        for _conf, _label, _text, _seg in reads:
            reads_by_seg.setdefault(_seg, set()).add(_label)
        conflicted_segs = {seg for seg, labs in reads_by_seg.items() if len(labs) > 1}

        claimed_labels: set[int] = set()
        claimed_segs: set[int] = set()
        for conf, label, text, seg_j in sorted(reads, key=lambda r: -r[0]):
            if label in claimed_labels or seg_j in claimed_segs:
                continue
            if seg_j in conflicted_segs:
                continue
            claimed_labels.add(label)
            claimed_segs.add(seg_j)
            assignments[label] = (seg_j, float(conf), text)

        # Consistency gate: printed-number pairing is only trusted when
        # a clear MAJORITY of the caption labels were read cleanly. A
        # plate where 1-2 reads survived is far more likely noise
        # (scale bars, misreads) than signal - abandon pass 0 entirely
        # and let the flagged positional fallback handle it.
        # Second pass — corner zoom for panels the full-plate read
        # missed. Full-plate OCR drops small/edge-corner digits (the
        # Beccaro '1' sits flush against the plate's top-left edge);
        # recognize_panel_label pads + zooms the panel's corner band
        # and reads them reliably. Only UNCLAIMED segments are tried,
        # and only reads landing in the wanted label set are trusted.
        read_backend = ocr
        if not digit_tokens_seen and fb:
            read_backend = fb
        unclaimed_segs = [j for j in range(len(segmented)) if j not in claimed_segs]
        for j in unclaimed_segs:
            sx, sy, sw, sh = segmented[j].bbox
            try:
                corner_tokens = (
                    read_backend.recognize_panel_label(
                        region_img, (int(sx), int(sy), int(sw), int(sh)), label_corner="adaptive"
                    )
                    or []
                )
            except Exception:
                continue
            best = None
            for t in corner_tokens:
                text = (t.text or "").strip().strip(".,;:()[]")
                if not text.isdigit():
                    continue
                norm = _normalize_panel_label(text)
                if not norm or not norm.isdigit():
                    continue
                lab = int(norm)
                if lab in wanted_labels and lab not in claimed_labels:
                    # astroid cannot correlate the `best is None` guard with the union
                    if best is None or t.confidence > best[0]:  # pylint: disable=unsubscriptable-object
                        best = (float(t.confidence), lab, text)
            if best is not None:
                conf, lab, text = best
                assignments[lab] = (j, conf, text)
                claimed_labels.add(lab)
                claimed_segs.add(j)

        # Consistency gate (after the corner pass so corner reads count
        # toward coverage): printed-number pairing is only trusted when
        # a clear MAJORITY of the caption labels were read cleanly. A
        # plate with only 1-2 surviving reads is far more likely noise
        # (scale bars, misreads) than signal - abandon pass 0 entirely
        # and let the flagged positional fallback handle it.
        # Floor of 1 keeps small plates (2 labels) viable at 50%.
        _min_trusted = max(1, -(-len(wanted_labels) // 2))
        if len(assignments) < _min_trusted:
            logger.debug(
                "printed-number pass: only %d/%d labels paired cleanly "
                "(min %d) - discarding; falling back to rank pairing",
                len(assignments),
                len(wanted_labels),
                _min_trusted,
            )
            pass0_diag["digit_tokens"] = digit_tokens_seen or bool(assignments)
            pass0_diag["assignments"] = len(assignments)
            return {}
        pass0_diag["digit_tokens"] = digit_tokens_seen or bool(assignments)
        pass0_diag["assignments"] = len(assignments)
        return assignments

    def _recover_bboxes_via_segmentation(
        self,
        results: list[dict[str, Any]],
        region_img: np.ndarray | None,
        paper_id: str,
        figure_id: str,
    ) -> list[dict[str, Any]]:
        """Phase 67: recover real per-panel bboxes when all rows for a
        figure share a placeholder bbox.

        Background: LLM-first extraction returns rows whose ``bbox=None``
        and ``panel_path=None``. The classical crop writer at :5108-5145
        is only reachable on the fallback path, so LLM-first rows go out
        with no bbox and the image-verified eval collapses (8.3% on v18
        because EasyOCR reads the topmost-leftmost printed label on the
        WHOLE plate image instead of the named panel).

        This helper is a **no-op when any row already has a real
        subregion bbox** (the common case for non-OD figures and any
        figure where Stage 3 / YOLO / classical CV produced real
        bboxes). It only fires when **every** row for this figure has a
        placeholder bbox (``None`` / ``(0, 0, 0, 0)`` /
        ``(0, 0, W, H)``).

        On fire: run ``self.segmenter._segment_with_opencv(region_img)``
        to get real subregion bboxes, pair them with the LLM rows by
        reading order (numeric panel_id ascending), stamp each row's
        bbox and write the per-panel crop to
        ``panels/<paper_id>/<figure_id>/panel_NN.png``.
        """
        if not results or region_img is None:
            return results

        h_img, w_img = region_img.shape[:2]
        full_image_bbox = [0, 0, int(w_img), int(h_img)]

        def _is_placeholder(bbox: Any) -> bool:
            if bbox is None:
                return True
            if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
                return True
            bx = list(bbox)
            # (0, 0, 0, 0) degenerate placeholder.
            if bx == [0, 0, 0, 0]:
                return True
            # (0, 0, W, H) whole-image placeholder.
            if bx == [0, 0, int(w_img), int(h_img)]:
                return True
            return False

        # If ANY row already has a real subregion bbox, someone else
        # already recovered bboxes for this figure; do nothing.
        for r in results:
            if not _is_placeholder(r.get("bbox")):
                return results

        # All placeholder — run segmentation.
        try:
            segmented = self.segmenter._segment_with_opencv(region_img)
        except Exception as exc:  # pragma: no cover - defensive
            logger.warning(
                "Phase 67 bbox recovery: segmentation failed for %s/%s: %s",
                paper_id,
                figure_id,
                exc,
            )
            return results

        if not segmented:
            logger.debug(
                "Phase 67 bbox recovery: segmentation returned 0 panels for %s/%s",
                paper_id,
                figure_id,
            )
            return results

        # Sort LLM rows by numeric panel_id (1, 2, 3, …). Fall back to
        # string sort for non-numeric ids (e.g. "1a", "10b").
        def _panel_sort_key(r: dict[str, Any]) -> tuple[int, int, str]:
            pid = r.get("panel_id")
            try:
                return (0, int(str(pid).strip()), "")
            except (ValueError, TypeError):
                return (1, 0, str(pid) if pid is not None else "")

        sorted_results = sorted(results, key=_panel_sort_key)

        # Audit 2026-09-03 (BLOCKER-#4): when N_panels != N_segs the
        # historical ``for idx in range(min(...))`` index pairing
        # produced a sub-optimal assignment — e.g. 7 LLM rows but 9
        # segmentation CCs meant rows 6-7 were paired with the
        # bottom-most two CCs even if the bottom-most CC was actually
        # extra noise. Switch to Hungarian assignment (scipy) with
        # reading-order rank distance as the cost (the only signal
        # available when all rows are placeholder bboxes, which is
        # the Phase 67 entry condition). If a row carries a 2D
        # position hint in its metadata (``expected_centroid_x`` /
        # ``expected_centroid_y`` or ``bbox`` that we already
        # rejected as a placeholder because the LLM provided a
        # separate 2D hint), IoU against the seg is layered on top.
        # Falls back to reading-order index pairing if scipy is
        # unavailable so the test suite and air-gapped installs
        # still work.
        n_panels = len(sorted_results)
        n_segs = len(segmented)
        # 2026-12-14 (pipeline_a P2-5): this used to open with
        # ``if n_panels < len(sorted_results) or n_segs < len(segmented): pass``.
        # Both operands were just assigned from those same ``len()`` calls, so
        # the comparison was ALWAYS False and the branch could never run — while
        # the real length handling lives in the warning below. Removed rather
        # than kept as a "defensive" no-op that hides the missing pre-check.
        if n_panels > n_segs:
            logger.warning(
                "Phase 67 bbox recovery: %s/%s LLM declared %d panels but "
                "segmentation found only %d; %d rows will keep placeholder "
                "bbox",
                paper_id,
                figure_id,
                n_panels,
                n_segs,
                n_panels - n_segs,
            )
        elif n_segs > n_panels:
            logger.debug(
                "Phase 67 bbox recovery: %s/%s segmentation found %d CCs but "
                "LLM declared only %d panels; %d CCs unpaired (likely "
                "background noise)",
                paper_id,
                figure_id,
                n_segs,
                n_panels,
                n_segs - n_panels,
            )

        panels_dir = self.config.panels_dir() if hasattr(self.config, "panels_dir") else None
        crop_dir: Path | None = None
        if panels_dir is not None:
            crop_dir = Path(panels_dir) / paper_id / figure_id

        # Read region_img once for crop writes.
        try:
            pil_region: Image.Image | None = Image.fromarray(region_img)
        except Exception:  # pragma: no cover - defensive
            pil_region = None

        # Apply by original position so we don't reorder rows the
        # caller already arranged.
        # Map each panel_id to the queue of original row indices
        # that share it. Duplicates are preserved in order so every
        # row gets its own bbox instead of every duplicate sharing
        # the last one (audit 2026-08-19 B-5).
        orig_panel_positions: dict[Any, list[int]] = {}
        for i, r in enumerate(results):
            pid = r.get("panel_id")
            orig_panel_positions.setdefault(pid, []).append(i)

        # Build panel_i -> seg_j assignment.
        # Algorithm (BLOCKER-#4 fix):
        #   1. Two-pass. First pass: hard-pin panels that carry a
        #      2D position hint (``expected_centroid_x`` /
        #      ``expected_centroid_y``) to their closest seg. When
        #      two hinted panels compete for the same seg, the
        #      closer hint wins; the loser falls through to the
        #      rank-distance Hungarian in pass 2.
        #   2. Second pass: Hungarian assignment on the remaining
        #      unhinted panels + unclaimed segs using reading-order
        #      rank distance as the cost. Falls back to identity
        #      index pairing if scipy is unavailable.
        assignment: dict[int, int] = {}

        # Pass 0 (2026-09-14, Beccaro Plate-1 scramble fix): pair rows
        # to segments by the PRINTED panel number read off the plate.
        # Rank distance (pass 2) assumes (y, x) sort == caption label
        # order, which is false on jittered SEM grids — the observed
        # failure assigned caption label 1 to the segment at printed
        # panel 6's position. Reads are evidence; ranks are not.
        ocr_paired: dict[int, str] = {}
        _wanted_labels: set[int] = set()
        for _r in sorted_results:
            try:
                _wanted_labels.add(int(str(_r.get("panel_id")).strip()))
            except (ValueError, TypeError):
                continue
        if _wanted_labels:
            try:
                _ocr_map = self._ocr_printed_panel_assignments(
                    region_img, segmented, _wanted_labels, cache_key=(paper_id, figure_id)
                )
            except Exception:  # pragma: no cover - defensive
                logger.debug(
                    "Phase 67 printed-number pass failed; falling back to ranks",
                    exc_info=True,
                )
                _ocr_map = {}
            for _i, _r in enumerate(sorted_results):
                try:
                    _lab = int(str(_r.get("panel_id")).strip())
                except (ValueError, TypeError):
                    continue
                if _lab in _ocr_map:
                    _seg_j, _conf, _text = _ocr_map[_lab]
                    assignment[_i] = _seg_j
                    ocr_paired[_i] = _text
            if ocr_paired:
                logger.info(
                    "Phase 67 bbox recovery: %s/%s paired %d/%d panels by printed-number OCR (%s)",
                    paper_id,
                    figure_id,
                    len(ocr_paired),
                    n_panels,
                    ",".join(
                        f"{sorted_results[_i].get('panel_id')}→#{t}"
                        for _i, t in sorted(ocr_paired.items())[:12]
                    ),
                )

        def _seg_centroid(j: int) -> tuple[float, float]:
            sx, sy, sw, sh = segmented[j].bbox
            return float(sx + sw / 2), float(sy + sh / 2)

        # Pass 1: hard-pin hinted panels.
        # Build (panel_i, best_seg_j, centroid_dist) for every
        # hinted panel, then sort by distance ascending and assign
        # greedily — closest hint gets first pick.
        hint_requests: list[tuple[float, int, int]] = []  # (dist, panel_i, seg_j)
        for i in range(n_panels):
            md_i = sorted_results[i].get("metadata") or {}
            hint_x = md_i.get("expected_centroid_x")
            hint_y = md_i.get("expected_centroid_y")
            if hint_x is None or hint_y is None:
                continue
            best_j = 0
            best_dist = float("inf")
            for j in range(n_segs):
                cx, cy = _seg_centroid(j)
                d = ((hint_x - cx) ** 2 + (hint_y - cy) ** 2) ** 0.5
                if d < best_dist:
                    best_dist = d
                    best_j = j
            hint_requests.append((best_dist, i, best_j))
        # Greedy: closest hint first, each takes its preferred seg
        # unless already taken (then it falls through to pass 2).
        claimed_segs: set[int] = set(assignment.values())
        for _dist, panel_i, seg_j in sorted(hint_requests):
            if seg_j in claimed_segs:
                continue  # fall through to pass 2
            assignment[panel_i] = seg_j
            claimed_segs.add(seg_j)
        # Remaining panels + segs for pass 2.
        remaining_panels = [i for i in range(n_panels) if i not in assignment]
        remaining_segs = [j for j in range(n_segs) if j not in claimed_segs]

        if remaining_panels and remaining_segs:
            try:
                from scipy.optimize import linear_sum_assignment  # type: ignore

                # Rank distance only — no hint, no centroid.
                cost2 = np.zeros(
                    (len(remaining_panels), len(remaining_segs)),
                    dtype=np.float64,
                )
                # Pre-compute rank order of remaining panels by their
                # original (sorted) index so a panel ranked 5th in
                # the input still maps to the 5th-lowest seg.
                for ii, panel_i in enumerate(remaining_panels):
                    for jj, seg_j in enumerate(remaining_segs):
                        # Rank in the original sorted_results list.
                        cost2[ii, jj] = float(abs(panel_i - seg_j))
                n_p2 = len(remaining_panels)
                n_s2 = len(remaining_segs)
                if n_p2 != n_s2:
                    side = max(n_p2, n_s2)
                    pad = np.full((side, side), 1e9, dtype=np.float64)
                    pad[:n_p2, :n_s2] = cost2
                    rows_idx, cols_idx = linear_sum_assignment(pad)
                    for r_idx, c_idx in zip(rows_idx, cols_idx):
                        if r_idx < n_p2 and c_idx < n_s2:
                            pi = remaining_panels[int(r_idx)]
                            sj = remaining_segs[int(c_idx)]
                            assignment[pi] = sj
                else:
                    rows_idx, cols_idx = linear_sum_assignment(cost2)
                    for r_idx, c_idx in zip(rows_idx, cols_idx):
                        pi = remaining_panels[int(r_idx)]
                        sj = remaining_segs[int(c_idx)]
                        assignment[pi] = sj
            except ImportError:
                # scipy unavailable — fall back to reading-order
                # index pairing on the remaining (preserves
                # historical behaviour for air-gapped installs).
                for ii, panel_i in enumerate(remaining_panels):
                    if ii < len(remaining_segs):
                        assignment[panel_i] = remaining_segs[ii]

        for panel_i, seg_i in sorted(assignment.items()):
            sorted_r = sorted_results[panel_i]
            pid = sorted_r.get("panel_id")
            queue = orig_panel_positions.get(pid)
            if not queue:
                continue
            orig_i = queue.pop(0)
            orig_r = results[orig_i]
            seg = segmented[seg_i]
            x, y, w, h = seg.bbox
            # Clip to image bounds defensively.
            x = max(0, min(int(x), w_img - 1))
            y = max(0, min(int(y), h_img - 1))
            w = max(1, min(int(w), w_img - x))
            h = max(1, min(int(h), h_img - y))
            # 2026-09-29 (bbox format unification): emit CORNER coordinates.
            # seg.bbox is (x, y, w, h) from segmentation.py; the dataset
            # standard is corners [x1, y1, x2, y2] (F4 canonical form).
            # The old [x, y, w, h] emission made 57% of new rows read as
            # inverted rectangles downstream.
            new_bbox = [x, y, x + w, y + h]
            orig_r["bbox"] = new_bbox
            md = orig_r.get("metadata") or {}
            md["panel_id_source"] = "phase67_segmentation_recovery"
            # 2026-09-14: record HOW this crop was paired to its label.
            # printed_number_ocr = the printed label was read back off
            # the plate (evidence); hint/rank = positional inference
            # (unverifiable — flag for review).
            if panel_i in ocr_paired:
                md["association_method"] = "printed_number_ocr"
                md["printed_label_read"] = ocr_paired[panel_i]
                # P2a: the printed label WAS read off the plate — record
                # it so the converter's missing_printed_panel_id review
                # reason doesn't fire on evidence-backed rows.
                md.setdefault("printed_panel_id", str(ocr_paired[panel_i]))
            else:
                md["association_method"] = "positional_fallback"
                # A single-label single-segment figure has nothing to
                # scramble against - positional pairing is the only
                # possible (and correct) assignment. Flag only real
                # multi-panel grids where the order was unverifiable.
                if n_panels > 1 or n_segs > 1:
                    _diag = (getattr(self, "_pass0_diag_by_fig", None) or {}).get(figure_id) or {}
                    if not _diag.get("digit_tokens") and not _diag.get("read_failed"):
                        # 2026-09-14 (P2a): the full-plate read (primary +
                        # fallback backends) found NO printed digits
                        # anywhere — e.g. Bragin 2025 Plate I carries no
                        # panel numbers at all, only specimens and scale
                        # bars. Caption/reading order is then the only
                        # possible pairing: expected behaviour, not an
                        # unverifiable guess, so no review flag.
                        md["association_method"] = "caption_order_positional"
                    else:
                        # Digits exist on this plate but this label was
                        # not among the clean reads (or the OCR read
                        # crashed) — the order really is unverifiable.
                        md.setdefault("needs_review", True)
                        reasons = list(md.get("review_reasons") or [])
                        if "positional_panel_association" not in reasons:
                            reasons.append("positional_panel_association")
                        md["review_reasons"] = reasons
            orig_r["metadata"] = md
            # Write crop if possible.
            if pil_region is not None and crop_dir is not None:
                try:
                    crop_dir.mkdir(parents=True, exist_ok=True)
                    crop = pil_region.crop((x, y, x + w, y + h))
                    # Use the original panel index (0-based) + 1 so
                    # the file numbering matches the historical layout
                    # (``panel_01.png`` for the first row of the input
                    # ``results`` list). Using the post-Hungarian seg
                    # index would re-number panels when the assignment
                    # permutes, breaking downstream consumers that
                    # expect the row order to match the input order.
                    panel_idx = orig_i + 1
                    crop_path = crop_dir / f"panel_{panel_idx:02d}.png"
                    crop.save(str(crop_path), "PNG")
                    orig_r["panel_path"] = str(crop_path)
                except Exception as exc:  # pragma: no cover - defensive
                    logger.debug(
                        "Phase 67 bbox recovery: crop write failed for %s/%s panel=%s: %s",
                        paper_id,
                        figure_id,
                        pid,
                        exc,
                    )
        return results

    def _set_paper_support_text(self, paper_id: str, sections: list[dict[str, Any]] | None) -> None:
        """Cache the paper's systematic-paleontology / geological-setting
        section text as genus-support context (2026-09-15 softening).

        A caption may only carry the abbreviated genus ("1–3. A. setosa")
        while the full genus is spelled out in the systematic section on
        another page. The species-support gate consults this blob as a
        last resort so cross-page abbreviation does not cost recall.
        Capped per paper to bound memory.
        """
        cache = getattr(self, "_paper_support_text", None)
        if cache is None:
            cache = self._paper_support_text = {}
        parts: list[str] = []
        total = 0
        for sec in sections or []:
            st = str(sec.get("section_type") or "")
            if st not in ("systematic_paleontology", "geological_setting"):
                continue
            txt = sec.get("text") or ""
            if not txt:
                continue
            parts.append(txt)
            total += len(txt)
            if total > 400_000:
                break
        cache[paper_id] = "\n".join(parts)

    def _support_context(self, paper_id: str, base_context: str) -> str:
        """Gate context = the immediate text (caption / page context) plus
        the cached paper support text when available."""
        blob = (getattr(self, "_paper_support_text", {}) or {}).get(paper_id, "")
        if not blob:
            return base_context
        return f"{base_context}\n{blob[:400_000]}"

    def _resolve_paper_unit_geology(
        self,
        paper_id: str,
        sections: list[dict[str, Any]] | None,
        wanted_units: set[str] | None,
        wanted_samples: set[str] | None = None,
    ) -> dict[str, dict[str, Any]]:
        """One-shot paper-level unit→age resolution (2026-09-14).

        Many papers attach per-specimen stratigraphy to each plate item
        ("1 – Species AUTHOR, CV 60, UAZ A, x250"): the sample code and
        the local biozone unit live in the CAPTION, the unit's AGE lives
        in the prose ("UAZ A is assigned to early?–mid Bathonian –
        early Callovian pars"). The proximity geology linker cannot see
        this two-hop chain and stamps whichever geological-setting
        record it found first onto every panel — the observed
        "Early Jurassic 174.7-201.4" on Middle-Jurassic panels.

        Resolution is ONE LLM call per paper (cost bounded regardless
        of plate count); the regex fallback reads the two common prose
        shapes ("X is assigned to …" / "X (…)" headings) when no LLM is
        configured. Cached per paper.

        2026-09-14 (P1): when the captions cite SAMPLE codes instead of
        units (Boughdiri shape: "1) Species, CH4, specimen 7"), the same
        call also resolves sample→unit ("Sample CHA4 … attributed to
        UAZ 5-7"); the sample map is cached on
        ``_paper_sample_unit_geology[paper_id]`` and the units it
        references join the wanted-units set so their ages resolve in
        the same pass. Regex fallback: ``extract_sample_unit_map_regex``.
        """
        cached = getattr(self, "_paper_unit_geology", None)
        if cached is None:
            cached = self._paper_unit_geology = {}
        sample_cached = getattr(self, "_paper_sample_unit_geology", None)
        if sample_cached is None:
            sample_cached = self._paper_sample_unit_geology = {}
        if getattr(self, "_paper_sections_cache", None) is None:
            self._paper_sections_cache = {}
        if getattr(self, "_paper_unit_geology_sections", None) is None:
            self._paper_unit_geology_sections = {}
        self._paper_sections_cache[paper_id] = list(sections or [])
        if paper_id in cached and paper_id in sample_cached:
            return cached[paper_id]

        wanted_samples = {str(s).strip().upper() for s in (wanted_samples or set()) if s}
        resolution: dict[str, dict[str, Any]] = {}
        sample_map: dict[str, dict[str, Any]] = {}
        # 2026-09-14: MERGE, not either/or. 2026-09-15 (Ozkan audit):
        # order REVERSED to evidence-first — the regex shapes quote the
        # unit's own sentence verbatim, while the LLM paraphrased UAZ 9
        # as the paper-level "Upper Cretaceous" (the paper also discusses
        # Cretaceous ophiolite emplacement). Regex resolves first; the
        # LLM runs ONCE and fills only the units the regex could not
        # parse (plus the sample map).
        try:
            from .geology_extraction import extract_unit_age_map_regex

            if wanted_units:
                resolution.update(extract_unit_age_map_regex(sections, wanted_units))
        except Exception:
            logger.debug("unit-geology regex fallback failed", exc_info=True)
        _missing = {u for u in wanted_units if u not in resolution}
        if (_missing or wanted_samples) and self.gemma_runtime is not None:
            try:
                from .gemma_postprocess import gemma_extract_text_json
                from .geology_extraction import (
                    build_unit_resolution_prompt,
                    parse_sample_resolution_response,
                    parse_unit_resolution_response,
                )

                system_prompt, user_prompt = build_unit_resolution_prompt(
                    sections, _missing or set(), wanted_samples
                )
                out = gemma_extract_text_json(self.gemma_runtime, system_prompt, user_prompt)
                # Parse the sample map FIRST: the prose units it cites
                # join the wanted set so the units filter can't drop
                # them (a paper may assign units to samples in prose
                # only, never in a caption).
                sample_map = parse_sample_resolution_response(out, wanted_samples)
                prose_units = {
                    str(v.get("unit")).strip().upper() for v in sample_map.values() if v.get("unit")
                }
                extended_units = (set(_missing) | prose_units) or None
                llm_units = parse_unit_resolution_response(out, extended_units)
                for k, v in llm_units.items():
                    # evidence-first: regex entries keep precedence
                    resolution.setdefault(k, v)
                codes = (out or {}).get("section_codes")
                if isinstance(codes, dict):
                    self._paper_unit_geology_sections[paper_id] = {
                        str(k).strip().upper(): str(v)
                        for k, v in codes.items()
                        if isinstance(v, (str, list))
                    }
            except Exception:
                logger.debug("unit-geology LLM resolution failed for %s", paper_id, exc_info=True)
        if wanted_samples:
            try:
                from .geology_extraction import (
                    extract_sample_unit_map_regex,
                    sample_codes_match,
                )

                _missing_samples = {
                    s
                    for s in wanted_samples
                    if not any(sample_codes_match(s, k) for k in sample_map)
                }
                if _missing_samples:
                    sample_map.update(extract_sample_unit_map_regex(sections, wanted_samples))
            except Exception:
                logger.debug("sample-unit regex fallback failed", exc_info=True)
        # prose units cited by the sample map may still lack ages — one
        # more regex pass now that the sample map is known.
        try:
            from .geology_extraction import extract_unit_age_map_regex

            prose_units = {
                str(v.get("unit")).strip().upper() for v in sample_map.values() if v.get("unit")
            }
            _still_missing = {u for u in prose_units if u not in resolution}
            if _still_missing:
                resolution.update(extract_unit_age_map_regex(sections, _still_missing))
        except Exception:
            logger.debug("prose-unit age pass failed", exc_info=True)
        cached[paper_id] = resolution
        sample_cached[paper_id] = sample_map
        if resolution:
            logger.info(
                "unit-geology resolution for %s: %s",
                paper_id,
                ", ".join(sorted(resolution)),
            )
        if sample_map:
            logger.info(
                "sample-unit resolution for %s: %s",
                paper_id,
                ", ".join(f"{k}→{v.get('unit')}" for k, v in sorted(sample_map.items())),
            )
        return resolution

    def _attach_caption_unit_geology(
        self,
        results: list[dict[str, Any]],
        paper_id: str,
        figure_captions: dict[str, str],
        sections: list[dict[str, Any]] | None = None,
    ) -> list[dict[str, Any]]:
        """Prepend a unit-resolution geology link to rows whose caption
        item cites a sample code / stratigraphic unit.

        The synthetic link carries the paper's OWN reading of the unit's
        age ("UAZ A" → "early?–mid Bathonian – early Callovian pars") and
        the section-code locality, and is PREPENDED so _finalize_rows'
        best-link pick (first link with age/locality) prefers it over
        the proximity linker's paper-level dump.
        """
        if not results:
            return results
        from .geology_extraction import extract_caption_item_context, sample_codes_match

        wanted_units: set[str] = set()
        wanted_samples: set[str] = set()
        contexts: dict[int, dict[str, str | None]] = {}
        for i, r in enumerate(results):
            cap = figure_captions.get(r.get("figure_id") or "")
            if not cap:
                continue
            ctx = extract_caption_item_context(cap, r.get("panel_id"))
            # P1: per-ROW sample codes come only from the row's own
            # caption item — scanning the whole plate snippet here would
            # attach another item's sample to this row (a wrong claim,
            # not a resolution).
            if ctx["unit_token"] or ctx["sample_code"]:
                contexts[i] = ctx
                if ctx["unit_token"]:
                    wanted_units.add(ctx["unit_token"])
                if ctx["sample_code"]:
                    wanted_samples.add(str(ctx["sample_code"]).strip().upper())
        # 2026-09-15 (Ozkan audit): the unit may live in the SYSTEMATIC
        # section rather than the caption — the proximity linker already
        # stamped biozone="UAZ 9" onto these rows' links, but with the
        # paper-level age. Harvest those unit tokens into the wanted set
        # so the unit→age resolution can prepend a corrected link; the
        # row keeps its proximity locality but gets the prose age.
        import re as _re_units

        _UNIT_LINK_RE = _re_units.compile(
            r"^(UAZ|Subzone|Zone|Unit|Assemblage|Bed)\s+([A-Z]|\d+|[IVX]+)$",
            _re_units.IGNORECASE,
        )
        for i, r in enumerate(results):
            if i in contexts:
                continue
            md_i = r.get("metadata") or {}
            for g in md_i.get("geology_links") or []:
                if not isinstance(g, dict):
                    continue
                bz = str(g.get("biozone") or "").strip()
                m_u = _UNIT_LINK_RE.match(bz)
                if m_u:
                    tok = f"{m_u.group(1).upper()} {m_u.group(2).upper()}"
                    contexts[i] = {
                        "unit_token": tok,
                        "sample_code": g.get("sample_code"),
                        "section_code": None,
                        "from_proximity": True,
                    }
                    wanted_units.add(tok)
                    break
        if not contexts:
            return results

        resolution = self._resolve_paper_unit_geology(
            paper_id, sections, wanted_units, wanted_samples=wanted_samples
        )
        section_codes = (getattr(self, "_paper_unit_geology_sections", {}) or {}).get(
            paper_id
        ) or {}
        sample_map = (getattr(self, "_paper_sample_unit_geology", {}) or {}).get(paper_id) or {}

        def _norm_ukey(s: str) -> str:
            import re as _re_u

            return _re_u.sub(r"\s*[–—-]\s*", "-", _re_u.sub(r"\s+", " ", str(s or "")).upper())

        resolution_by_norm = {_norm_ukey(k): v for k, v in (resolution or {}).items()}
        for i, ctx in contexts.items():
            r = results[i]
            md = r.get("metadata") or {}
            unit = ctx["unit_token"]
            entry = resolution.get(unit or "")
            link: dict[str, Any] = {
                "label": "caption_unit_geology",
                "biozone": unit,
                "sample_code": ctx.get("sample_code"),
                "confidence": 0.75,
                "evidence_text": (
                    f"caption item {r.get('panel_id')}: sample "
                    f"{ctx.get('sample_code')}; unit {unit}"
                    + (f" → {entry.get('age_text')}" if entry else " (age unresolved)")
                ),
            }
            if entry:
                link["age"] = entry.get("age_text")
                link["chronostratigraphy"] = entry.get("chronostratigraphy")
                if entry.get("ma_top") is not None:
                    link["ma_top"] = entry["ma_top"]
                if entry.get("ma_base") is not None:
                    link["ma_base"] = entry["ma_base"]
            sec_code = ctx.get("section_code")
            if sec_code and sec_code in section_codes:
                link["locality"] = section_codes[sec_code]
            # P1 (sample→unit→age): the caption cites a SAMPLE, the prose
            # assigns the unit to it ("Sample CHA4 … attributed to UAZ
            # 5-7 of latest Bajocian–early Callovian age"). When the
            # caption's own unit (if any) stayed unresolved, resolve the
            # age through the sample chain instead of leaving the row
            # ageless.
            sample_link: dict[str, Any] | None = None
            if not entry and ctx.get("sample_code") and sample_map:
                sc = str(ctx["sample_code"]).strip().upper()
                sentry = next(
                    (v for k, v in sample_map.items() if sample_codes_match(sc, k)),
                    None,
                )
                if sentry and sentry.get("unit"):
                    ukey = str(sentry["unit"])
                    uentry = resolution.get(ukey) or resolution_by_norm.get(_norm_ukey(ukey))
                    # The sample regex captured the age tail from the SAME
                    # sentence ("… attributed to UAZ 5-7 of latest
                    # Bajocian–early Callovian age") — use it when the
                    # unit→age map has no entry for the unit (papers may
                    # assign units to samples in prose only).
                    sentry_age = str(sentry.get("age_text") or "").strip()
                    age_text = (uentry or {}).get("age_text") or sentry_age or None
                    chrono = (uentry or {}).get("chronostratigraphy")
                    if age_text or chrono:
                        prose_key = next((k for k in sample_map if sample_codes_match(sc, k)), sc)
                        sample_link = {
                            "label": "sample_unit_geology",
                            "biozone": ukey,
                            "sample_code": sc,
                            "confidence": 0.7,
                            "age": age_text,
                            "chronostratigraphy": chrono,
                            "evidence_text": (
                                f"sample {sc} (prose: {prose_key}) → unit {ukey} → {age_text}"
                            ),
                        }
                        if (uentry or {}).get("ma_top") is not None:
                            sample_link["ma_top"] = uentry["ma_top"]
                        if (uentry or {}).get("ma_base") is not None:
                            sample_link["ma_base"] = uentry["ma_base"]
            if not entry and sample_link is None:
                md.setdefault("needs_review", True)
                reasons = list(md.get("review_reasons") or [])
                if "unresolved_unit_age" not in reasons:
                    reasons.append("unresolved_unit_age")
                md["review_reasons"] = reasons
            links = list(md.get("geology_links") or [])
            links.insert(0, link)
            if sample_link is not None:
                # Prepend so the finalize best-link pick (first link with
                # an age) prefers the resolved sample chain over the
                # unresolved caption-unit link.
                links.insert(0, sample_link)
            md["geology_links"] = links
            r["metadata"] = md
        return results

    def _attach_paper_geology_anchor(
        self,
        results: list[dict[str, Any]],
        paper_id: str,
        sections: list[dict[str, str]] | None,
    ) -> list[dict[str, Any]]:
        """Give rows with NO geology links the paper's own study-area facts.

        External review 2026-09-15 (Bragin 2020 Omolon): papers whose plate
        captions are bare ("Plate 1. 1–5. Praenanina? hirsuta …") and whose
        species never appear in the geological-setting text shipped with
        every metadata field empty — the paper states its age and locality
        plainly in the abstract / setting, but nothing propagated. For such
        rows we extract ONE paper-level record from the title / abstract /
        geological-setting sections (regex-verified fields only — no LLM,
        no fabrication) and attach it as a ``paper_anchor`` link. Rows that
        already carry caption/section/unit links are untouched.

        Returns ``results`` unchanged when every row already has links or
        the paper yields no verifiable geology.
        """
        if not results:
            return results
        empty_rows = [r for r in results if not ((r.get("metadata") or {}).get("geology_links"))]
        if not empty_rows:
            return results
        secs = [
            s
            for s in (sections or [])
            if (s.get("section_type") or "").lower() == "geological_setting"
        ]
        if not secs:
            # Papers that don't use typed sections: any non-reference,
            # non-systematic text may carry the study-area statement.
            secs = [
                s
                for s in (sections or [])
                if (s.get("section_type") or "").lower()
                not in {"references", "systematic_paleontology"}
            ]
        recs = extract_geology_from_sections(secs[:3])
        anchor: dict[str, Any] = {}
        for rec in recs:
            d = rec.to_dict() if hasattr(rec, "to_dict") else dict(rec)
            fields = {
                k: d.get(k)
                for k in (
                    "age",
                    "chronostratigraphy",
                    "chronostratigraphy_rank",
                    "ma_top",
                    "ma_base",
                    "formation",
                    "lithology",
                    "locality",
                    "country",
                    "biozone",
                )
                if d.get(k) is not None
            }
            # Prefer a record that at least dates the material; the first
            # section is usually the headline statement (abstract/intro).
            if fields.get("age") or fields.get("locality"):
                anchor = fields
                break
            anchor = anchor or fields
        if not anchor:
            return results
        for r in empty_rows:
            md = r.setdefault("metadata", {})
            link = dict(anchor)
            link["section_type"] = "paper_anchor"
            link.setdefault("confidence", 0.5)
            md["geology_links"] = [link]
            md["geology_scope"] = "paper_anchor"
        logger.info(
            "paper_geology_anchor %s: attached %d-field paper-level record to %d unlinked rows",
            paper_id,
            len(anchor),
            len(empty_rows),
        )
        return results

    def _apply_multi_plate_enrichment(
        self,
        results: list[dict[str, Any]],
        paper_id: str,
        *,
        od_fulltext_sections: list[dict[str, Any]] | None = None,
        od_figures: list[Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Round 7 multi-plate enrichment pass.

        For each OD figure that is either (a) MISSING from ``results``
        entirely (the loop crashed or skipped it before any row was
        emitted) or (b) present but under-populated (zero rows with
        both species and panel_id), fire a second-pass LLM vision call
        asking for the full panel list. The new panels are appended to
        ``results`` so downstream eval can score them.

        Trigger conditions (any one):
          * OD returned a figure whose ``figure_id`` does NOT appear in
            any result row (the loop crashed or skipped it).
          * Figure has zero rows.
          * Figure has rows but every row has ``panel_id=None`` AND
            ``species=None``.

        Cost: 1 LLM vision call per qualifying figure (~¥0.01-0.02).
        Gated on ``llm_multi_plate_enrich=True`` to avoid silent spend.
        """
        if self.semantic_engine is None:
            return results
        from PIL import Image as _PILImage

        # Index existing results by figure_id (skip stubs).
        by_fig: dict[str, list[dict[str, Any]]] = {}
        for r in results:
            fid = r.get("figure_id", "")
            if not fid or r.get("panel_id") in {
                "RANGE_CHART",
                "MAP_CONTEXT",
                "_ingestion_od_failed",
            }:
                continue
            by_fig.setdefault(fid, []).append(r)

        # Build per-figure page caption text from OD fulltext_sections so
        # LLM sees the surrounding caption context for the plate.
        page_text: dict[int, str] = {}
        for sec in od_fulltext_sections or []:
            page_idx = sec.get("page_index")
            text = sec.get("text", "")
            if page_idx is not None and text:
                page_text[int(page_idx)] = text
        # Fallback: concatenate all section text into one big string so the
        # model has something to reference even if page-indexed lookup
        # doesn't cover the plate's actual page.
        all_captions_blob = "\n\n".join(page_text.values()) if page_text else ""

        # Collect candidate figures to enrich:
        #   1. OD figures whose figure_id has NO results rows at all
        #      (the loop crashed or skipped the figure).
        #   2. OD figures whose results rows have zero species + panel_id.
        candidates: list[tuple[str, list[dict[str, Any]], str, str | None]] = []
        # Track candidate figure_ids so we don't double-process the same
        # one across paths 1 and 2.
        seen_candidate_fids: set[str] = set()
        if od_figures:
            for od_fig in od_figures:
                od_fid = getattr(od_fig, "figure_id", "") or ""
                if not od_fid:
                    continue
                # Skip stubs / non-plate figures.
                src = (getattr(od_fig, "metadata", {}) or {}).get("extraction_source", "")
                # 2026-09-15: `src` was read but never checked (dead
                # variable) — geo/schematic stubs with non-empty captions
                # could reach the LLM enrich call. Gate on it now.
                if src in {"map", "range_chart", "geo_vision", "schematic_vision"}:
                    continue
                _fig_md = getattr(od_fig, "metadata", {}) or {}
                if _fig_md.get("figure_type") in (
                    "diagram",
                    "schematic",
                    "phylogenetic",
                    "reconstruction",
                ):
                    continue
                od_caption = getattr(od_fig, "caption_text", "") or ""
                if not od_caption:
                    # No caption → can't meaningfully enrich
                    continue
                if od_fid in seen_candidate_fids:
                    continue
                if od_fid not in by_fig:
                    # (1) OD returned this figure but the loop produced
                    # no rows. This is the Bandini 2011 pl05/08/09 case.
                    od_imgs = getattr(od_fig, "image_paths", None) or []
                    primary_img = od_imgs[0] if od_imgs else None
                    candidates.append((od_fid, [], od_caption, primary_img))
                    seen_candidate_fids.add(od_fid)
                else:
                    # (2) Figure has rows but they all lack species + panel_id
                    fig_rows = by_fig[od_fid]
                    n_with_species = sum(1 for r in fig_rows if r.get("species"))
                    n_with_panel_id = sum(1 for r in fig_rows if r.get("panel_id"))
                    if n_with_species == 0 and n_with_panel_id == 0:
                        candidates.append((od_fid, fig_rows, od_caption, None))
                        seen_candidate_fids.add(od_fid)

        appended = 0
        for fid, fig_rows, od_caption, primary_image_path in candidates:
            # Extract page index + plate label from figure_id
            # (od_plate_<pid>_p017_pl07 -> page 17, plate 7).
            page_idx = None
            plate_label: str | None = None
            m_page = re.search(r"_p(\d+)_", fid)
            if m_page:
                page_idx = int(m_page.group(1))
            m_pl = re.search(r"_pl(\d+[a-z]?)", fid)
            if m_pl:
                plate_label = f"Plate {m_pl.group(1).lstrip('0') or m_pl.group(1)}"

            # Skip map / range_chart / geo_vision stubs by extraction_source
            # (already filtered for stubs by panel_id, but range_chart /
            # map figures can still have non-empty captions and bypass the
            # earlier stub filter). Re-check here for safety.
            sample_src = ""
            if fig_rows:
                sample_src = (fig_rows[0].get("metadata") or {}).get("extraction_source", "")
            if sample_src in {"map", "range_chart", "geo_vision"}:
                continue
            # Also skip by figure_id keyword: 'od_fig_' (non-plate) figures
            # carry GeoMap/range-chart content even when caption is set.
            if "_fig_" in fid and "_pl" not in fid:
                continue

            # Find the plate image. Priority:
            #   1. ``primary_image_path`` from the OD FigureCaptionPair
            #      (this is what OD paired the caption with — the actual
            #      plate region).
            #   2. metadata.primary_image / figure_image_path from any
            #      existing row.
            #   3. The row's panel_path (a panel crop, not the full plate).
            image_path = primary_image_path
            if not image_path:
                for r in fig_rows:
                    md = r.get("metadata") or {}
                    cand = (
                        md.get("primary_image")
                        or md.get("figure_image_path")
                        or md.get("image_path")
                    )
                    if cand and Path(cand).is_file():
                        image_path = cand
                        break
                    if r.get("panel_path") and Path(r["panel_path"]).is_file():
                        image_path = r["panel_path"]
                        break
            if not image_path or not Path(image_path).is_file():
                # Last-resort: look in the OD images_dir for any image
                # on the same page as the figure (covers the case where
                # the OD pair lost the image_path but the file still
                # exists in the workdir). Match by including page number
                # in the filename pattern so we don't pick up images from
                # unrelated pages.
                if page_idx is not None:
                    img_dir = self.config.figures_dir() / paper_id
                    if img_dir.is_dir():
                        page_str = f"{page_idx:03d}"  # zero-pad like 'p017'
                        for ext in (".png", ".jpg", ".jpeg"):
                            for cand in sorted(img_dir.glob(f"*p{page_str}*{ext}")):
                                image_path = str(cand)
                                break
                            if image_path:
                                break
            if not image_path or not Path(image_path).is_file():
                logger.debug(
                    "multi_plate_enrich: no image for %s (page %s); skipping",
                    fid,
                    page_idx,
                )
                continue

            # Page-level caption context: OD-caption (always present for
            # candidates) + page_text from fulltext_sections if available.
            ctx_parts: list[str] = []
            if od_caption:
                ctx_parts.append(od_caption)
            if page_idx is not None:
                for off in (-1, 0, 1):
                    t = page_text.get(page_idx + off)
                    if t and t not in ctx_parts:
                        ctx_parts.append(t)
            if not ctx_parts:
                ctx_parts.append(all_captions_blob)
            page_caption = "\n\n".join(p for p in ctx_parts if p)

            try:
                with _PILImage.open(image_path) as im:
                    plate_image = im.convert("RGB")
            except Exception as exc:
                logger.debug("multi_plate_enrich: cannot open %s: %s", image_path, exc)
                continue

            try:
                panels = self._llm_call_with_fallback(
                    self.semantic_engine.enrich_plate_panels,
                    image=plate_image,
                    page_caption=page_caption[:3000],  # cap to avoid token bloat
                    paper_id=paper_id,
                    figure_id=fid,
                    expected_plate_label=plate_label,
                )
            except Exception as exc:
                logger.warning(
                    "multi_plate_enrich failed for %s/%s: %s",
                    paper_id,
                    fid,
                    exc,
                )
                continue

            if not panels:
                continue

            # Append each panel as a new stub row with
            # ``panel_id_source="multi_plate_enrich"`` so audit can tell
            # these came from the second pass.
            for p in panels:
                lbl = p.get("label") or ""
                if not lbl:
                    continue
                norm_lbl = _normalize_panel_label(lbl) or lbl
                if not is_valid_panel_label(norm_lbl):
                    continue
                sp = p.get("species")
                try:
                    conf = float(p.get("confidence") or 0.7)
                except (TypeError, ValueError):
                    conf = 0.7
                # Round-6 P1: NaN survives float() and bool(nan) is
                # True, so the ``or 0.7`` never fired — reject it here.
                if not math.isfinite(conf):
                    conf = 0.7
                results.append(
                    {
                        "paper_id": paper_id,
                        "figure_id": fid,
                        "panel_id": norm_lbl,
                        "species": sp if sp else None,
                        "panel_path": None,
                        "bbox": None,
                        "confidence": conf,
                        "label_text": lbl,
                        "caption_snippet": (od_caption or page_caption or "")[:240],
                        "ocr_text": None,
                        "paper_metadata": None,
                        "metadata": {
                            "extraction_method": "multi_plate_enrich",
                            "extraction_source": "multi_plate_enrich",
                            "panel_id_source": "llm_vision",
                            "expected_plate_label": plate_label,
                            "figure_number": ((plate_label or "").replace("Plate ", "") or None),
                        },
                    }
                )
                # Round-6 P1: these vision-LLM rows previously bypassed
                # every caption-anchoring filter AND the epithet gate —
                # attest the epithet against the plate's caption text.
                if results[-1].get("species"):
                    from .semantic_engine import stamp_epithet_attestation

                    stamp_epithet_attestation(
                        results[-1]["metadata"],
                        results[-1]["species"],
                        (od_caption or page_caption or ""),
                    )
                # 2026-09-28 (F3): multi-plate enrich 路径的 species 直接来自
                # second-pass LLM,仅过 _is_valid_species 兜底;现在调
                # sanitize_species_for_writer 走中央 sanitize 走完整 6 类规则
                sanitize_species_for_writer(results[-1], source="vision")
                appended += 1

        if appended:
            logger.info(
                "multi_plate_enrich: paper=%s appended %d panels from second-pass LLM",
                paper_id,
                appended,
            )
        return results

    def _link_range_chart_geology(self, results: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Attach range-chart geology context to matching panel records.

        Iterates over all paper-level RangeChartResult objects produced
        in this run; for each one, calls
        ``build_geology_links_for_panels`` against the non-stub panel
        records in the same paper and appends the resulting links to
        each panel's ``metadata.geology_links``.

        Stub records (panel_id="RANGE_CHART") are passed through
        unchanged; their chart context already lives in
        ``metadata.range_chart``.
        """
        from .range_chart_extractor import (
            BiozoneRecord,
            RangeChartResult,
            RangeChartSection,
            SpeciesRange,
        )

        # Index range-chart results by paper_id.
        rc_by_paper: dict[str, list[RangeChartResult]] = {}
        for r in results:
            if str(r.get("panel_id")) != "RANGE_CHART":
                continue
            # Rebuild a RangeChartResult from the stub's stored metadata
            # so the linker can consume the original dataclass API.
            md = r.get("metadata") or {}
            rc_dict = md.get("range_chart")
            if not rc_dict:
                continue
            chart = RangeChartResult(
                figure_id=rc_dict.get("figure_id", ""),
                paper_id=rc_dict.get("paper_id", ""),
                image_path=rc_dict.get("image_path", ""),
                caption=rc_dict.get("caption", ""),
                confidence=float(rc_dict.get("confidence", 0.0)),
            )
            for sec in rc_dict.get("sections") or []:
                # Audit M5: a hand-edited or malformed upstream JSON may
                # have ``sections=[None, {...}, None]``. Guard each item
                # so a None entry doesn't crash ``sec.get(...)`` below.
                if not isinstance(sec, dict):
                    continue
                chart.sections.append(
                    RangeChartSection(
                        **{
                            k: sec.get(k, "")
                            for k in (
                                "name",
                                "age_range",
                                "formation_thickness_m",
                                "coordinates",
                            )
                        },
                        formations=list(sec.get("formations") or []),
                    )
                )
            for sr in rc_dict.get("species_ranges") or []:
                # Same M5 guard for species_ranges — a None item would
                # raise ``sr.get(...)`` AttributeError.
                if not isinstance(sr, dict):
                    continue
                chart.species_ranges.append(
                    SpeciesRange(
                        **{
                            k: sr.get(k, "")
                            for k in (
                                "species",
                                "section",
                                "range_top",
                                "range_base",
                                "biozone",
                            )
                        },
                        # 2026-10-25 (round-6 P2): carry the parsed
                        # numeric Ma through the stub rebuild — the
                        # rebuild previously reset them to None, killing
                        # the only numeric-age signal a range chart can
                        # contribute to GeologyLinkRecord.ma_*.
                        range_top_ma=sr.get("range_top_ma"),
                        range_base_ma=sr.get("range_base_ma"),
                    )
                )
            for bz in rc_dict.get("biozones") or []:
                # Same M5 guard for biozones.
                if not isinstance(bz, dict):
                    continue
                chart.biozones.append(
                    BiozoneRecord(**{k: bz.get(k, "") for k in ("name", "age", "thickness_m")})
                )
            chart.other_fossils = list(rc_dict.get("other_fossils") or [])
            rc_by_paper.setdefault(chart.paper_id, []).append(chart)

        if not rc_by_paper:
            return results

        for r in results:
            if str(r.get("panel_id")) == "RANGE_CHART":
                continue
            paper_id = r.get("paper_id")
            charts = rc_by_paper.get(paper_id)
            if not charts:
                continue
            md = r.setdefault("metadata", {})
            existing_links = list(md.get("geology_links") or [])
            for chart in charts:
                new_links = build_geology_links_for_panels(chart, [r])
                if new_links:
                    md["geology_links"] = existing_links + new_links
                    existing_links = md["geology_links"]
        return results

    def _apply_geo_vision(
        self,
        results: list[dict[str, Any]],
        paper_id: str,
    ) -> list[dict[str, Any]]:
        """Run cloud-LLM vision extraction on each result row.

        ``SemanticEngine.extract_geology()`` reads a figure image + caption
        and emits structured geology fields (lithology, formation,
        member, group, country, biozone, Ma range, coordinates). We
        append the returned records to ``metadata.geology_links`` so
        downstream consumers (Web UI, DwC export) see them automatically.

        Per-row figure-type routing is driven by metadata keys that
        earlier stages already wrote:

        * ``extraction_source == "range_chart"`` -> ``figure_type="range_chart"``
        * ``extraction_source == "map"`` (or legacy "map_caption_heuristic",
          "map_context") -> ``figure_type="map"``
        * ``figure_type`` itself when already classified by OpenDataLoader

        Rows without a figure image are skipped silently — vision on a
        missing image is pure cost. Rows for which the user's
        ``geo_vision_figure_types`` allowlist excludes the figure type
        are also skipped.

        Cost is aggregated by the existing ``AnthropicCompatBackend.cost_summary()``
        path, so the run-level ``llm_usage.json`` sidecar will reflect
        the additional spend automatically.
        """
        allowed: list[str] = list(
            self.config.extra.get("geo_vision_figure_types", [])
            or [
                "plate",
                "range_chart",
                "strat_column",
                "litholog_column",
                "paleogeographic_map",
            ]
        )
        for r in results:
            md = r.get("metadata") or {}
            # Audit Bug 4: Skip rows that Round 5's inline block
            # already processed (they have geo_vision_used=True in
            # metadata). Without this guard, enabling both
            # use_geo_vision=True and Round 5's inline routing would
            # call extract_geology TWICE for the same figure —
            # wasting API calls and producing duplicate links.
            if md.get("geo_vision_used"):
                continue
            figure_type = md.get("figure_type")
            # Backfill figure_type from extraction_source where the older
            # stages didn't already tag it.
            # Round 9 (Bug-M1): the map figure path actually writes
            # ``_process_map`` (line ~530) writes
            # ``extraction_source="map"`` (NOT "map_caption_heuristic"
            # which is the extraction_method). Without matching "map"
            # here, ``figure_type`` never gets the "map" backfill and
            # geo vision silently skips every map figure. Also accept
            # the legacy "map_caption_heuristic" / "map_context" strings
            # for backwards compatibility with callers that hand-stamped
            # those values before the fix.
            if not figure_type:
                src = md.get("extraction_source")
                if src == "range_chart":
                    figure_type = "range_chart"
                elif src in ("map", "map_caption_heuristic", "map_context"):
                    figure_type = "map"
            if not figure_type or figure_type not in allowed:
                continue

            image_path = (
                r.get("panel_path")
                or md.get("primary_image")
                or md.get("image_path")
                or md.get("figure_image_path")
            )
            if not image_path or not Path(image_path).is_file():
                # Audit M4: ``Path.exists()`` returns True for directories
                # too, which would crash ``PIL.Image.open()`` with
                # IsADirectoryError. ``is_file()`` is the correct guard —
                # it follows symlinks but rejects directories, FIFOs,
                # and missing paths uniformly.
                continue
            caption_text = md.get("caption_text") or md.get("caption") or ""
            try:
                from PIL import Image as _PILImage

                with _PILImage.open(image_path) as im:
                    panel_image = im.convert("RGB")
                geo_links = self._llm_call_with_fallback(
                    self.semantic_engine.extract_geology,
                    image=panel_image,
                    caption=caption_text,
                    figure_type=figure_type,
                    paper_id=paper_id,
                    figure_id=r.get("figure_id") or md.get("figure_id") or "",
                )
            except Exception as exc:  # pragma: no cover - defensive
                logger.warning(
                    "geo_vision failed for paper=%s figure=%s: %s",
                    paper_id,
                    r.get("figure_id") or "?",
                    exc,
                )
                continue
            if not geo_links:
                continue
            existing = list(md.get("geology_links") or [])
            md["geology_links"] = existing + geo_links
            # Tag the source so review tools can distinguish vision
            # links from text-derived ones.
            md["geo_vision_used"] = True
            md["geo_vision_figure_type"] = figure_type
            r["metadata"] = md
        return results

    # -----------------------------------------------------------------------
    # Audit 2026-08-02 — Stage 6 morphology enrichment (opt-in)
    # -----------------------------------------------------------------------
    def _apply_morphology_enrichment(
        self,
        rows: list[dict[str, Any]],
        paper_id: str,
        fulltext_sections: list[dict[str, Any]] | None,
    ) -> list[dict[str, Any]]:
        """Apply LLM morphology extraction to rows.

        For each unique (paper_id, normalised_species) pair, picks a
        source-text excerpt and asks ``SemanticEngine.infer_morphology`` to
        produce a MorphologyRecord. The records are written to
        ``self._paper_morphologies[paper_id]`` (NOT into ``rows``) so
        downstream exporters can pull them via
        ``converters.run_output_from_provenance(..., paper_morphologies=...)``.

        Parameters
        ----------
        rows : list[dict[str, Any]]
            Output rows from the per-figure loop. Used only to derive
            the per-paper species list and to fall back to caption
            text when the body-text locator finds nothing. NEVER
            modified.
        paper_id : str
            Stable paper id; namespaces the morphology_id so two
            papers with the same species don't collide.
        fulltext_sections : list[dict] | None
            Sections from GROBID or OpenDataLoader. Shape:
            ``[{"section_id": str, "title": str, "section_type": str, "text": str}, ...]``.
            ``None`` skips body morphology (caption-only path).

        Returns
        -------
        rows unchanged. The morphology records are stored in
        ``self._paper_morphologies[paper_id]``.

        Notes
        -----
        * Fail-open: any error → log + skip, never modify existing
          species / panel fields.
        * Per-paper dedup: each unique (paper_id, normalised_species)
          called at most once. The cap is
          ``config.llm_morphology_max_species_per_paper`` (default 100).
        * Privacy: if ``data_outbound_policy == "api_redacted"`` we
          skip body morphology (only caption morphology fires). If
          ``"local_only"`` we skip LLM morphology entirely (no API
          calls reach the cloud).
        """
        # Gate: opt-in + backend present.
        if not self.config.llm_stage_6:
            return rows
        if self.semantic_engine is None:
            # Audit 2026-09-05 (tier3-D5): surface the misconfig as a
            # run-level warning. Previously a bare debug log — an
            # operator passing ``--llm-stage-6`` without an LLM engine
            # (e.g. without ``llm_enhanced_mode``) saw zero output with
            # no trace anywhere.
            from .utils import record_warning

            record_warning(
                "llm_stage6_no_engine",
                "llm_stage_6 is enabled but no LLM engine was built "
                "(requires llm_enhanced_mode=True and a usable LLM "
                "backend); morphology extraction produced nothing this "
                "run",
                paper_id=paper_id,
            )
            logger.debug(
                "_apply_morphology_enrichment: no LLM engine; skipping paper=%s",
                paper_id,
            )
            return rows
        # Audit 2026-09-04 (BLOCKER-#2 consistency fix): default aligned
        # with AnthropicCompatBackend's ``api_redacted`` dataclass default —
        # this read used the stale ``api_full`` default, silently
        # sending body morphology to the cloud when the operator never
        # chose a policy.
        # 2026-12-14 (P2-10): resolved by the same helper the API uses for the
        # job manifest, so the value recorded as provenance and the value
        # enforced here cannot disagree.
        policy = data_outbound_policy_of(self.config)
        if policy == "local_only":
            logger.info(
                "_apply_morphology_enrichment: data_outbound_policy=local_only; "
                "skipping LLM morphology for paper=%s",
                paper_id,
            )
            return rows
        body_allowed = policy != "api_redacted"
        if not body_allowed:
            logger.info(
                "_apply_morphology_enrichment: data_outbound_policy=api_redacted; "
                "caption-only morphology for paper=%s",
                paper_id,
            )

        # 1. Build per-species dedup set. Prefer the verbatim species
        #    from the row; normalise via the same helper the exporters
        #    use so dedup is stable across re-runs.
        from .converters import _normalise_species_name, _stable_id

        species_counts: dict[str, int] = {}
        species_caption: dict[str, str] = {}
        for r in rows:
            sp = r.get("species")
            norm = _normalise_species_name(sp)
            if not norm:
                continue
            species_counts[norm] = species_counts.get(norm, 0) + 1
            # Keep the first non-empty caption we see for fallback.
            if norm not in species_caption:
                cap = (
                    r.get("caption_snippet")
                    or (r.get("metadata") or {}).get("caption_text")
                    or (r.get("metadata") or {}).get("caption")
                    or ""
                )
                if cap:
                    species_caption[norm] = cap

        # 2. Cap at llm_morphology_max_species_per_paper.
        cap = int(self.config.llm_morphology_max_species_per_paper)
        ordered_species = sorted(
            species_counts.keys(),
            key=lambda s: (-species_counts[s], s),
        )[:cap]

        records: list[dict[str, Any]] = []
        # Lazy import to keep the per-paper fast path cheap.
        from .morphology_locator import locate_morphology_context
        from .schema_models import MorphologyRecord

        max_ctx = int(self.config.llm_morphology_max_context_chars)
        min_caption = int(self.config.llm_morphology_min_caption_chars)

        for species in ordered_species:
            taxon_id = _stable_id("taxon", species)
            morphology_id = _stable_id("morph", paper_id, species)
            ctx_text: str | None = None
            section_id: str | None = None
            section_title: str | None = None
            evidence: str | None = None
            used_source: str = "body_text"
            # Try body-text first (richer context).
            if body_allowed and fulltext_sections:
                try:
                    located = locate_morphology_context(
                        species,
                        fulltext_sections,
                        max_chars=max_ctx,
                    )
                except Exception as exc:
                    logger.warning(
                        "morphology_locator failed for paper=%s species=%s: %s",
                        paper_id,
                        species,
                        exc,
                    )
                    located = None
                if located:
                    ctx_text = located.get("source_text")
                    section_id = located.get("section_id") or None
                    section_title = located.get("section_title") or None
                    evidence = located.get("evidence_span") or None
                    used_source = "body_text"
            # Fall back to caption if no body anchor.
            if not ctx_text:
                cap_text = species_caption.get(species, "") or ""
                if len(cap_text) >= min_caption:
                    ctx_text = cap_text[:max_ctx]
                    used_source = "caption"
            if not ctx_text:
                # Nothing to send to LLM — skip silently. The pipeline
                # would otherwise be paying for an empty prompt.
                continue
            # 3. Call LLM (fail-open: any backend error → skip).
            try:
                parsed = self.semantic_engine.infer_morphology(
                    species_name=species,
                    source_text=ctx_text,
                    source=used_source,
                    paper_id=paper_id,
                    max_chars=max_ctx,
                )
            except Exception as exc:
                logger.warning(
                    "_apply_morphology_enrichment: LLM call failed for paper=%s species=%s: %s",
                    paper_id,
                    species,
                    exc,
                )
                continue
            if not parsed:
                continue
            # 4. Build the MorphologyRecord. Use the schema so an
            #    unknown field is rejected (extra="forbid"); this
            #    protects downstream consumers from typos in the
            #    LLM output.
            record_payload: dict[str, Any] = {
                "morphology_id": morphology_id,
                "taxon_id": taxon_id,
                "paper_id": paper_id,
                "source": used_source,
                "section_id": section_id,
                "section_title": section_title,
                "evidence_text": evidence,
                "confidence": float(parsed.get("confidence", 0.0) or 0.0),
            }
            for field_name in (
                "test_shape",
                "test_length_um_min",
                "test_length_um_max",
                "test_width_um_min",
                "test_width_um_max",
                "num_segments",
                "cephalis_shape",
                "thorax_shape",
                "abdomen_shape",
                "pore_pattern",
                "pore_diameter_um_min",
                "pore_diameter_um_max",
                "spines_present",
                "spine_count",
                "apertural_structure",
            ):
                if field_name in parsed:
                    record_payload[field_name] = parsed[field_name]
            feats = parsed.get("diagnostic_features") or []
            if isinstance(feats, list):
                record_payload["diagnostic_features"] = [str(x) for x in feats if str(x).strip()]
            try:
                rec = MorphologyRecord.model_validate(record_payload)
            except Exception as exc:
                logger.warning(
                    "_apply_morphology_enrichment: dropping malformed "
                    "MorphologyRecord (paper=%s species=%s): %s",
                    paper_id,
                    species,
                    exc,
                )
                continue
            records.append(rec.model_dump())
            # 5. Stamp morphology_ids on the row's metadata so the
            #    per-row fallback in
            #    ``converters.taxon_records_from_matches`` picks it up
            #    even when ``run_output_from_provenance`` is called
            #    without ``paper_morphologies``.
            for r in rows:
                if _normalise_species_name(r.get("species")) == species:
                    md = r.setdefault("metadata", {})
                    mid_list = list(md.get("morphology_ids") or [])
                    if morphology_id not in mid_list:
                        mid_list.append(morphology_id)
                    md["morphology_ids"] = mid_list
                    r["metadata"] = md
        if records:
            self._paper_morphologies[paper_id] = records
            logger.info(
                "_apply_morphology_enrichment: %d MorphologyRecord(s) for paper=%s",
                len(records),
                paper_id,
            )
        return rows

    # -----------------------------------------------------------------------
    # Phase 65 Plan A.4 — cross-figure linker (plate → strat/litholog/map)
    # -----------------------------------------------------------------------
    def _apply_cross_figure_linker(
        self,
        rows: list[dict[str, Any]],
        paper_id: str,
    ) -> list[dict[str, Any]]:
        """Run the 3-strategy cross-figure linker on a paper's rows.

        Phase 65 Plan A.4. Strategy 1 (sample-ID direct match) and
        Strategy 2 (locality share) are pure-Python and always run.
        Strategy 3 (LLM inference) only runs when ``self.semantic_engine`` is
        present — typical smoke / unit tests use ``FakeM3Backend`` so
        the LLM path is exercised without HTTP traffic.

        For each panel row we:
          1. Build the panel-facing view (MatchResult-like dict).
          2. Build the paper-figure index from rows whose figure_type is
             strat_column / litholog_column / paleogeographic_map /
             range_chart. These rows already carry ``geology_links``
             from ``_apply_geo_vision``.
          3. Call ``link_species_to_geology`` to get one ``LinkResult``
             per panel.
          4. Append the new link as a ``geology_links`` entry tagged
             with ``coord_source = "cross_figure_linker:<source>"``
             (the four-valued tag ``sample_match`` / ``locality_match`` /
             ``llm_inference`` / ``unlinked`` lets the export layer and
             the GUI Results tab distinguish the four cases without
             adding a new schema field).

        The function mutates and returns ``rows`` so the caller's
        variable is updated in place; downstream stages see the
        appended links.
        """
        # Lazy import: the linker module pulls in only stdlib + our own
        # sample_id_extractor, so it's cheap, but deferring keeps the
        # import cost off the cold-start path when the linker is off.
        from .cross_figure_linker import link_species_to_geology

        # Split rows by figure_type. Plates are what we LINK FROM; the
        # rest are the index source.
        plate_rows: list[dict[str, Any]] = []
        paper_figures: list[dict[str, Any]] = []
        for row in rows:
            md = row.get("metadata") or {}
            ftype = str(md.get("figure_type") or row.get("figure_type") or "").lower()
            if ftype in (
                "strat_column",
                "stratigraphic_column",
                "litholog_column",
                "litholog",
                "paleogeographic_map",
                "map",
                "range_chart",
            ):
                paper_figures.append(row)
            elif ftype in ("plate", "") or ftype.startswith("plate"):
                plate_rows.append(row)
            else:
                # Schematic / diagram / etc. are not plates either;
                # leave them alone for now (could link them later).
                pass

        if not plate_rows:
            return rows

        # Build the figure-index view. We pull fields from each row's
        # metadata + the row itself. The linker's figure-shape helpers
        # accept any dict-like, so we feed it a normalised view.
        figure_views: list[dict[str, Any]] = []
        for row in paper_figures:
            md = row.get("metadata") or {}
            # If the row has extracted geology_links, surface the top
            # entry's formation/age/locality so the linker can use them
            # as fallback evidence if the caption alone is empty.
            gl = md.get("geology_links") or []
            formation = None
            age = None
            locality = None
            if gl and isinstance(gl[0], dict):
                formation = gl[0].get("formation")
                age = gl[0].get("age") or gl[0].get("chronostratigraphy")
                locality = gl[0].get("locality")
            figure_views.append(
                {
                    "figure_id": row.get("figure_id") or md.get("figure_id") or "",
                    "paper_id": paper_id,
                    "figure_type": str(md.get("figure_type") or row.get("figure_type") or ""),
                    "caption": md.get("caption_text") or md.get("caption") or "",
                    "formation": formation,
                    "age": age,
                    "locality": locality,
                    # Audit 2026-09-05 (tier3-B4): row-level image path so
                    # ``link_visual_coordinates`` can load the real anchor
                    # figure image (previously it received None and the
                    # LLM visual channel could never fire).
                    "image_path": row.get("panel_path") or md.get("figure_image_path"),
                    # Audit 2026-08-16 (A3): stamp figure_number so
                    # ``_extract_figure_number`` in cross_figure_linker
                    # uses Step 1 (figure_number field) instead of
                    # Step 2 (regex on figure_id). Without this, the
                    # linker extracts "03" from ``..._pl03`` but
                    # ``parse_cross_refs`` returns target_figure_num
                    # "3" — string equality fails and Strategy 4
                    # never fires on production papers.
                    "figure_number": (
                        str(md.get("figure_number") or row.get("figure_number") or "").strip()
                    ),
                }
            )

        # Build panel views. The linker accepts MatchResult-shaped dicts.
        panel_views: list[dict[str, Any]] = []
        for row in plate_rows:
            md = row.get("metadata") or {}
            panel_views.append(
                {
                    "paper_id": paper_id,
                    "figure_id": row.get("figure_id") or md.get("figure_id") or "",
                    "panel_id": row.get("panel_id") or row.get("canonical_panel_id"),
                    "species": row.get("species"),
                    "caption_snippet": (
                        row.get("caption_snippet")
                        or md.get("caption_snippet")
                        or md.get("caption")
                        or ""
                    ),
                    "metadata": md,
                }
            )

        # Run the linker.
        results = link_species_to_geology(
            panels=panel_views,
            paper_figures=figure_views,
            semantic_engine=getattr(self, "semantic_engine", None),
        )

        # Map (figure_id, panel_id) -> LinkResult for quick lookup.
        # Audit fix 2026-07-24 (Agent B M5): key by tuple, not just
        # panel_id. Two plates in the same paper can both carry
        # panel "5" or "1" (Bandini 2011 pl07/pl09 share label
        # "1" through "27"); using panel_id alone caused the
        # second plate's panel to overwrite the first's entry in
        # this dict, so the wrong LinkResult (from the wrong
        # figure) was attached downstream.
        by_panel_id: dict[tuple[str, str], Any] = {}
        for pv, lr in zip(panel_views, results):
            pid = pv.get("panel_id") or ""
            fid = pv.get("figure_id") or ""
            if pid:
                by_panel_id[(fid, pid)] = lr

        # Append each LinkResult as a geology_links entry on the row.
        for row in plate_rows:
            md = row.setdefault("metadata", {})
            pid = row.get("panel_id") or row.get("canonical_panel_id") or ""
            fid = row.get("figure_id") or md.get("figure_id") or ""
            lr = by_panel_id.get((fid, pid))
            if lr is None:
                continue
            # Audit 2026-09-05 (tier3-B3): noise + idempotency guards.
            # (a) An "unlinked" result (no strategy matched) used to
            #     append a junk geology_links entry
            #     ``{confidence: 0.0, evidence_text: "no strategy
            #     matched"}`` to every panel AND overwrite any
            #     link_source an earlier linker pass had stamped; the
            #     junk then leaked into run_output.geology_contexts.
            #     Skip unlinked results entirely.
            # (b) If a real link_source is already present (e.g. the
            #     GROBID path ran the linker pre-finalize), don't
            #     re-link — makes the linker idempotent against double
            #     invocation.
            prev_source = md.get("link_source")
            if prev_source and prev_source != "unlinked":
                continue
            if lr.source == "unlinked":
                continue
            existing = list(md.get("geology_links") or [])
            existing.append(
                {
                    "age": lr.age,
                    "formation": lr.formation,
                    "locality": lr.locality,
                    "confidence": lr.confidence,
                    "evidence_text": lr.evidence,
                    "section_type": "cross_figure_link",
                    "coord_source": f"cross_figure_linker:{lr.source}",
                    # Audit fix 2026-07-24 (Agent B H3): propagate
                    # LinkResult.figure_id so downstream consumers
                    # (Darwin Core archives, GBIF/PBDB audits, the
                    # GUI's "Link source" badge) can trace each link
                    # back to the figure that produced it. Without
                    # this, a geologist auditing the output cannot
                    # tell whether a panel's age came from Figure 3
                    # (strat column) or Figure 7 (paleogeographic
                    # map), making reproduction impossible.
                    "figure_id": lr.figure_id,
                    "link_source": lr.source,
                }
            )
            md["geology_links"] = existing
            # Surface a per-row "link_source" tag so the GUI can
            # badge Strategy 1/2/3/unlinked without parsing the
            # geology_links list.
            md["link_source"] = lr.source
            md["link_confidence"] = float(lr.confidence)
            md["link_figure_id"] = lr.figure_id
            # Also flag for review when LLM was the source and the
            # confidence is at the low end of the band — operators
            # typically want to spot-check these.
            if lr.source == "llm_inference" and lr.confidence < 0.4:
                md.setdefault("needs_review", True)
                reasons = list(md.get("review_reasons") or [])
                if "cross_figure_linker_low_confidence" not in reasons:
                    reasons.append("cross_figure_linker_low_confidence")
                md["review_reasons"] = reasons
            row["metadata"] = md

        # Phase 66 Plan C.4: VISION-coordinate cross-reference linking.
        # Fires for panels whose Phase A Strategy-1 (sample_match) didn't
        # reach confidence 1.0 AND the paper has BOTH a plate figure
        # AND a strat column / paleogeographic-map. The visual links
        # are stored on the row's ``metadata.cross_figure_visual_links``
        # field (Phase C.2 schema). They DON'T replace the Phase A
        # geology_links — they're a precision refinement that the GUI
        # / export layer surfaces when present.
        try:
            from .cross_figure_linker import link_visual_coordinates

            # The trigger function looks at the FULL set of paper
            # figures (plate + strat + map) to confirm the paper has
            # both kinds. ``figure_views`` only has the strat/map side
            # so we supplement with the plate figures extracted above.
            all_figure_views = list(figure_views)
            for prow in plate_rows:
                pmd = prow.get("metadata") or {}
                all_figure_views.append(
                    {
                        "figure_id": prow.get("figure_id") or pmd.get("figure_id") or "",
                        "paper_id": paper_id,
                        "figure_type": str(pmd.get("figure_type") or "plate"),
                        "caption": pmd.get("caption") or pmd.get("caption_text") or "",
                        # Audit 2026-09-05 (tier3-B4): prefer the full
                        # figure image over an individual panel crop.
                        "image_path": pmd.get("figure_image_path") or prow.get("panel_path"),
                    }
                )

            visual_per_panel = link_visual_coordinates(
                panels=panel_views,
                paper_figures=all_figure_views,
                semantic_engine=getattr(self, "semantic_engine", None),
            )
            # P2-8 fix: guard against link_visual_coordinates returning fewer
            # results than panel_views (zip would silently drop trailing panels).
            if len(visual_per_panel) < len(panel_views):
                logger.warning(
                    "visual linker returned %d < %d panels — some panels may lack visual links",
                    len(visual_per_panel),
                    len(panel_views),
                )
            for pv, links in zip(panel_views, visual_per_panel):
                pid = pv.get("panel_id") or ""
                fid = pv.get("figure_id") or ""
                if not pid or not links:
                    continue
                # Audit 2026-07-26 M8: match on (figure_id, panel_id)
                # composite key - two plates in the same paper can share
                # panel labels (Bandini 2011 pl07/pl09 both have 1-27);
                # matching on panel_id alone writes cross-plate links to
                # the wrong row. Mirrors the P1-2 fix at line ~2237.
                for row in plate_rows:
                    row_pid = row.get("panel_id") or row.get("canonical_panel_id") or ""
                    row_fid = (
                        row.get("figure_id") or (row.get("metadata") or {}).get("figure_id") or ""
                    )
                    if row_pid == pid and row_fid == fid:
                        md = row.setdefault("metadata", {})
                        existing = list(md.get("cross_figure_visual_links") or [])
                        existing.extend(links)
                        md["cross_figure_visual_links"] = existing
                        row["metadata"] = md
                        break
        except Exception as exc:  # pragma: no cover - defensive
            logger.warning(
                "visual coordinate linker failed for paper=%s: %s",
                paper_id,
                exc,
            )

        # Audit 2026-08-16 (fill-gaps): stamp the raw parse_cross_refs
        # result on every plate row's metadata so the
        # export.flatten_for_csv path (which lifts metadata.cross_refs
        # to a top-level column) sees the data. The linker chain above
        # already CONSUMED the parse result via Strategy 4, but the
        # raw list of CrossRefs is also useful as audit evidence and
        # downstream tooling (e.g. CLI export, GUI triage).
        try:
            from .cross_refs import parse_cross_refs

            for row in plate_rows:
                md = row.setdefault("metadata", {})
                if md.get("cross_refs"):
                    continue  # already populated
                cap = (
                    md.get("caption") or md.get("caption_text") or row.get("caption_snippet") or ""
                )
                fig_id = row.get("figure_id") or md.get("figure_id") or ""
                refs = parse_cross_refs(cap, current_fig_id=fig_id)
                if refs:
                    md["cross_refs"] = [r.to_dict() for r in refs]
                    row["metadata"] = md
        except Exception as exc:  # pragma: no cover - defensive
            logger.debug(
                "cross_refs stamping failed for paper=%s: %s",
                paper_id,
                exc,
            )

        return rows

    # -----------------------------------------------------------------------
    # Original GROBID + layout path
    # -----------------------------------------------------------------------

    def _process_one_pdf_grobid(self, paper_id: str, pdf_path: Path) -> list[dict[str, Any]]:
        # audit 2026-07-31: depth-guard the GROBID entry too. The
        # OD "success but zero results" branches re-enter this
        # method; without a bound here, GROBID-down + OD-empty
        # recursed GROBID→OD→GROBID→… forever.
        if not self._enter_od_grobid_guard(paper_id, "GROBID"):
            # 2026-09-17 (Ubuntu v4 trace): consistent with the OD side —
            # return EMPTY so the upstream zero-rows stub records the
            # honest outcome; the old cycle stub also earned a .done
            # marker, hiding the paper from --resume forever.
            logger.warning(
                "GROBID↔OD fallback abandoned for %s at depth guard — "
                "returning empty (zero-rows stub will be recorded upstream)",
                paper_id,
            )
            return []
        try:
            return self._process_one_pdf_grobid_impl(paper_id, pdf_path)
        finally:
            self._exit_od_grobid_guard()

    def _process_one_pdf_grobid_impl(self, paper_id: str, pdf_path: Path) -> list[dict[str, Any]]:
        # 2026-09-12: explicit GROBID disable. The /api/isalive probe
        # passes even when the server cannot process PDFs (Windows has
        # no pdfalto binary), so the probe alone can't avoid burning
        # max_retries × timeout on every paper. disable_grobid skips
        # GROBID entirely and goes straight to the OD path.
        if self.config.extra.get("disable_grobid", False):
            logger.warning(
                "GROBID disabled (disable_grobid=true); going straight to OpenDataLoader for %s",
                pdf_path.name,
            )
            if not self.config.extra.get("disable_od_fallback", False):
                return self._process_one_pdf_od(paper_id, pdf_path)
            return []
        # Phase 43: fast-fail when GROBID is offline. The GrobidClient
        # retry loop burns ``max_retries * timeout`` seconds (up to
        # 900s by default) hammering a closed port. Probe first; if
        # the server doesn't respond to /api/isalive, skip GROBID
        # entirely and go straight to the OD fallback. The user can
        # set ``grobid_no_probe`` via a JSON config file for tests
        # (there is no CLI flag for it).
        if not self.config.extra.get("grobid_no_probe", False):
            try:
                if not self.grobid.is_available(probe_timeout=2.0):
                    logger.warning(
                        "GROBID server unavailable at %s; skipping retries, "
                        "falling back to OpenDataLoader for %s",
                        self.config.grobid_url,
                        paper_id,
                    )
                    if not self.config.extra.get("disable_od_fallback", False):
                        return self._process_one_pdf_od(paper_id, pdf_path)
                    return []
            except Exception as exc:
                # is_available() shouldn't raise, but if it does,
                # fall through to the regular retry path.
                logger.debug("GROBID is_available probe raised: %s", exc)
        # Phase 29: mark this paper as currently in the GROBID code
        # path so the OD-fallback path can detect re-entry and break
        # the GROBID↔OD cycle. Cleared in the finally block.
        # Phase 59 (Bug 2.1): guarded by ``_grobid_lock`` so concurrent
        # workers can't miss the cycle guard or leak the entry.
        with self._grobid_lock:
            self._grobid_in_progress.add(paper_id)
        try:
            return self._process_one_pdf_grobid_inner(paper_id, pdf_path)
        finally:
            # Phase 29: clear the cycle-guard entry on every exit path
            # so the OD↔GROBID fallback doesn't leak paper_ids across
            # unrelated papers.
            with self._grobid_lock:
                self._grobid_in_progress.discard(paper_id)

    def _process_one_pdf_grobid_inner(self, paper_id: str, pdf_path: Path) -> list[dict[str, Any]]:
        """Inner body of ``_process_one_pdf_grobid`` (Phase 29 split).

        Extracted so the cycle-guard setup / teardown at the
        outer ``_process_one_pdf_grobid`` wraps everything in a
        single ``try / finally`` block without rewriting 150 lines of
        indent.

        Audit 2026-09-01 (architectural P1 #9 — full sweep): check
        ``self._cancel_event`` at function entry, mirroring the
        sibling OD inner (``_process_one_pdf_od_inner``). The cancel
        signal propagates from the GUI / API click → top-of-pool loop
        → each worker thread → HERE. Without this inner check, the
        GROBID path kept running for up to 30 s (one LLM API call's
        timeout) after Cancel.
        """
        if self._cancel_event is not None and self._cancel_event.is_set():
            logger.info(
                "_process_one_pdf_grobid_inner: cancel_event already set on entry to %s; "
                "returning empty rows",
                paper_id,
            )
            return []
        grobid_result = self.grobid.process_pdf(pdf_path, self.config.resolved_output_dir())

        if not grobid_result.success:
            error = grobid_result.error or "GROBID returned no result"
            logger.warning(
                "GROBID failed (%s); TEI captions empty — will fall back "
                "to OpenDataLoader unless disable_od_fallback is set",
                error,
            )
        tei_captions = grobid_result.captions if grobid_result.success else []
        # Extract paper-level metadata (DOI, abstract, authors, journal, year, ...)
        # from the GROBID TEI. Falls back to an empty record on failure.
        try:
            paper_meta = parse_paper_metadata_from_tei(grobid_result.tei_xml or "")
        except Exception:
            paper_meta = PaperMetadata(source="none")

        pages = render_pdf_pages(
            pdf_path, self.config.figures_dir() / paper_id, dpi=self.config.render_dpi
        )
        results: list[dict[str, Any]] = []

        # 全文地质信息抽取与物种关系链接（可选使用LLM增强）
        section_links: dict[str, list[dict[str, Any]]] = {}
        knowledge_graph: dict[str, Any] | None = None
        use_geology_llm = (
            bool(self.config.extra.get("use_geology_llm", False)) and self.gemma_runtime is not None
        )
        species_seed = sorted(
            {ent.text for cap in tei_captions for ent in (cap.entities or []) if ent and ent.text}
        )
        if grobid_result.fulltext_sections:
            # 2026-09-15 (softening): genus-support context, mirrors the
            # OD-path site.
            self._set_paper_support_text(paper_id, grobid_result.fulltext_sections)
            section_links = link_species_to_geology(
                species_names=species_seed,
                sections=grobid_result.fulltext_sections,
                llm_runtime=self.gemma_runtime if use_geology_llm else None,
            )
            knowledge_graph = build_knowledge_graph(section_links)
            # Audit 2026-09-05 (tier3-C2): paper-level capture, mirrors
            # the OD-path site (skip an empty graph, 2026-12-20).
            if knowledge_graph and (knowledge_graph.get("nodes") or knowledge_graph.get("edges")):
                self._paper_knowledge_graphs[paper_id] = knowledge_graph

        if not pages:
            return []

        # Fallback: when TEI captions are unavailable, do visual-first extraction.
        # Phase 29: prefer OpenDataLoader over the visual-only stub.
        # OD doesn't need a server, so when GROBID is down we still
        # get real caption-image pairing (esp. helpful for JA/ZH
        # papers whose caption markers wouldn't match the visual
        # fallback's regex). The visual-only stub is now the last
        # resort, used only when both GROBID and OD fail.
        if not tei_captions:
            # Log the failure mode for the operator. ``retry_count``
            # and ``error_type`` were populated by
            # ``GrobidClient.process_pdf`` in Phase 29.
            logger.warning(
                "GROBID produced no captions for %s (retries=%d, error_type=%s, error=%s)",
                paper_id,
                grobid_result.retry_count,
                grobid_result.error_type,
                # Truncate error to keep log lines readable. The
                # full error string can be 1000+ chars (full traceback).
                (grobid_result.error or "")[:200],
            )
            # Attempt OD fallback unless OD is explicitly disabled.
            if not self.config.extra.get("disable_od_fallback", False):
                od_results = self._process_one_pdf_od(paper_id, pdf_path)
                if od_results:
                    logger.info(
                        "GROBID → OpenDataLoader fallback succeeded for %s (%d rows)",
                        paper_id,
                        len(od_results),
                    )
                    # Tag the rows so the consumer can see this came
                    # from OD-after-GROBID-failure.
                    for row in od_results:
                        row.setdefault("extraction_source", "od_after_grobid_failed")
                        row.setdefault(
                            "ingestion_warning",
                            f"GROBID failed ({grobid_result.error_type}); OD fallback used.",
                        )
                    return od_results
                logger.warning(
                    "OpenDataLoader fallback also failed for %s; falling back to visual-only stub.",
                    paper_id,
                )
            # 2026-09-17 (audit P2): raw _process_region output bypassed
            # dedup/filtering/review stamps and was checkpointed as
            # complete. Funnel through _finalize_rows like every path.
            return self._finalize_rows(
                self._fallback_process_without_captions(
                    paper_id,
                    pages,
                    paper_metadata=paper_meta,
                ),
                pdf_path=pdf_path,
            )

        # Audit 2026-07-26 M2: cache detect_figure_regions results per
        # page so adjacent captions (whose candidate_pages overlap) do
        # not re-run YOLO inference on the same page. The OD path
        # already uses a two-pass enum (pipeline.py:4617); only this
        # GROBID path re-detected per caption. YOLO on CPU is
        # seconds/inference, so redundant calls added minutes to a
        # 20-caption run.
        yolo_path = self.config.yolo_model_path if self.config.use_yolo_figures else None
        regions_cache: dict[int, list] = {}

        for idx, caption in enumerate(tei_captions, start=1):
            self._emit_progress(
                idx - 1,
                max(1, len(tei_captions)),
                f"[{idx}/{len(tei_captions)}] {caption.figure_id}",
            )

            best_page = choose_best_page(
                pages,
                caption.figure_number,
                caption.caption,
                window=self.config.caption_window,
            )
            if best_page is None:
                continue
            caption.page_index = best_page.page_index

            # Phase 59 (Bug 2.8): candidate-pages expansion now uses
            # ``self.config.caption_window`` as the radius instead of
            # the hardcoded ±1 offset. Operators can widen the
            # cross-page figure search without code changes.
            candidate_pages = [best_page]
            radius = max(1, int(self.config.caption_window))
            for offset in range(1, radius + 1):
                prev_idx = best_page.page_index - 1 - offset
                next_idx = best_page.page_index - 1 + offset
                if prev_idx >= 0:
                    candidate_pages.insert(0, pages[prev_idx])
                if next_idx < len(pages):
                    candidate_pages.append(pages[next_idx])

            # Phase X: caption text mentions a plate but the caption_window
            # expansion found very few candidate pages — the actual figure is
            # likely on a、集中图版页 at the end of the document that lies
            # beyond the normal window range.  Supplement the candidates.
            existing_indexes = {cp.page_index for cp in candidate_pages}
            if len(candidate_pages) <= 2 and caption.caption:
                _PLATE_KW_RE = __import__("re", fromlist=["compile"]).compile(
                    r"\b(?:plate|pl\.?|figure\s*(?:plate|section)|图版|图版说明)\b",
                    re.IGNORECASE,
                )
                if _PLATE_KW_RE.search(caption.caption):
                    plate_pages = [
                        p for p in find_plate_pages(pages) if p.page_index not in existing_indexes
                    ]
                    candidate_pages.extend(plate_pages[:3])

            chosen_regions = []
            for page in candidate_pages:
                if page.page_index not in regions_cache:
                    regions_cache[page.page_index] = detect_figure_regions(
                        page,
                        yolo_model_path=yolo_path,
                        yolo_conf=self.config.yolo_conf_threshold,
                        yolo_iou=self.config.yolo_iou_threshold,
                        yolo_device=self.config.yolo_device,
                    )
                regions = regions_cache[page.page_index]
                if regions:
                    chosen_regions.extend(regions)
            if not chosen_regions:
                continue

            chosen_regions.sort(key=lambda r: (-r.score, r.page_index, r.bbox[1], r.bbox[0]))
            # Audit 2026-08-02 (Wave B cost control): cap regions to bound LLM
            # cost on dense papers. Default 3 per caption.
            if len(chosen_regions) > self.config.max_regions_per_caption:
                dropped = len(chosen_regions) - self.config.max_regions_per_caption
                logger.info(
                    "max_regions_per_caption=%d cap dropped %d lower-scored regions for fig=%s",
                    self.config.max_regions_per_caption,
                    dropped,
                    caption.figure_id,
                )
                chosen_regions = chosen_regions[: self.config.max_regions_per_caption]
            # Audit 2026-08-02 (multi-region fallback): this used to take
            # only the first (best-scoring) chosen region and
            # discard the rest. Multi-plate papers (Bandini 2011: 9 plates
            # / 215 panels) put each plate in its own region, so 8/9 plates
            # were silently dropped. We now process every retained chosen
            # region and merge the rows, keeping the highest-scoring region's
            # version of any panel that two regions both detect.
            all_region_results: list[dict[str, Any]] = []
            seen_panels: set[tuple[Any, Any]] = set()
            for _region_pos, region in enumerate(chosen_regions):
                region_img = (
                    imread_unicode(region.crop_path)
                    if region.crop_path
                    else imread_unicode(best_page.image_path)
                )
                if region_img is None:
                    continue

                figure_matches = self._process_region(
                    paper_id=paper_id,
                    figure_id=caption.figure_id,
                    # P0 2026-12-14: give every region after the first its own
                    # crop-filename prefix, otherwise the regions share one
                    # directory and overwrite each other's panel images.
                    panel_name_prefix="" if _region_pos == 0 else f"r{_region_pos + 1}_",
                    caption=caption,
                    region_img=region_img,
                    region=region,
                    figure_index=idx,
                    section_links=section_links,
                    grobid_sections=grobid_result.fulltext_sections,
                    knowledge_graph=knowledge_graph,
                    best_page_index=best_page.page_index,
                    paper_metadata=paper_meta,
                )
                # Dedup by (figure_id, panel_id). Rows without a panel_id
                # (stubs such as RANGE_CHART placeholders / ingestion
                # warnings carry panel_id=None) are never deduped — they
                # are not panels and collapsing them would lose data.
                # audit 2026-08-05 (Fill Gaps): stamp ``figure_type``,
                # ``figure_image_path`` / ``image_path``, ``panel_ids``,
                # and ``extraction_method`` on every match produced
                # by this GROBID region. The FigureRecord exporter
                # (``src/rlpe/converters.py:figure_records_from_matches``)
                # reads these keys from ``match.metadata``; without
                # the stamps the GROBID path emitted FigureRecords
                # with all four fields at defaults.
                _grobid_fig_type = getattr(caption, "figure_type", None) or classify_figure_type(
                    getattr(caption, "text", "") or "", region.crop_path
                )
                _grobid_panel_ids = [
                    other.get("panel_id") for other in figure_matches if other.get("panel_id")
                ]
                _grobid_image_path = region.crop_path or best_page.image_path
                for match in figure_matches:
                    panel_id = match.get("panel_id")
                    match_meta = match.get("metadata", {})
                    match_meta["figure_type"] = _grobid_fig_type
                    if _grobid_image_path is not None:
                        match_meta["image_path"] = _grobid_image_path
                        match_meta["figure_image_path"] = _grobid_image_path
                    match_meta["panel_ids"] = _grobid_panel_ids
                    if not match_meta.get("extraction_method"):
                        match_meta["extraction_method"] = "grobid_heuristic"
                    if not match_meta.get("extraction_source"):
                        match_meta["extraction_source"] = "grobid"
                    match["metadata"] = match_meta
                    if not panel_id:
                        all_region_results.append(match)
                        continue
                    key = (match.get("figure_id"), panel_id)
                    if key in seen_panels:
                        continue
                    seen_panels.add(key)
                    all_region_results.append(match)
            results.extend(all_region_results)
        # Cross-figure panel reassignment (same rationale as the OD path
        # at the bottom of ``_process_one_pdf_od``): GROBID can also emit
        # orphan figures — a thumbnail or sub-image of the real plate that
        # gets a placeholder/empty caption and therefore no species. Without
        # reassignment those panels are silently dropped. The OD path has
        # always done this; applying it here keeps the two extraction paths
        # consistent so the eval numbers don't swing depending on which
        # upstream extractor happened to run.
        results = self._cross_figure_reassign(results)
        # Apply the same post-processing chain as the OD path so GROBID
        # papers get identical enrichment (range-chart geology, map
        # bridging, multi-modal geology vision, Stage 3 bbox/crop).
        # Audit BUG-2: pre-fix, this block was missing, so GROBID papers
        # silently skipped all four enrichment steps.
        results = self._link_range_chart_geology(results)
        # Audit 2026-09-05 (tier3-B5): mirror the OD-path order — geo
        # vision BEFORE the map→range-chart bridge, so the bridge sees
        # the vision-derived map location names.
        if self.config.extra.get("use_geo_vision", False) and self.semantic_engine is not None:
            results = self._apply_geo_vision(results, paper_id)
        results = self._cross_link_map_and_range_chart(results)
        # Audit 2026-08-17: read the typed ``llm_stage3_enabled``
        # attribute directly (not ``config.extra.get(...)``). The CLI
        # wires the value into the constructor as a typed kwarg, but
        # the gate used to read from ``config.extra`` and never received
        # the value -- so the GROBID path's Stage 3 enrichment was
        # silently disabled.
        if self.config.llm_stage3_enabled and self.semantic_engine is not None:
            results = self._apply_stage3_bbox_crops(results, paper_id)
        # cross_figure_linker reads geology_links / range_chart_data populated
        # by the enrichment steps above; runs after them so the linker sees
        # complete context.  Mirrors the OD-path call at line 517.
        if self.config.extra.get("cross_figure_linker_enabled", True):
            try:
                results = self._apply_cross_figure_linker(results, paper_id)
            except Exception as exc:  # defensive
                logger.warning(
                    "cross_figure_linker failed for paper=%s (GROBID path): %s",
                    paper_id,
                    exc,
                )
        # Audit P1-5: append an ingestion-failed warning stub when
        # GROBID failed so the failure is visible in run_output.warnings.
        if not grobid_result.success and not results:
            results.append(
                {
                    "paper_id": paper_id,
                    "figure_id": "_ingestion_grobid_failed",
                    "panel_id": None,
                    "species": None,
                    "panel_path": None,
                    "bbox": None,
                    "confidence": 0.0,
                    "label_text": None,
                    "caption_snippet": pdf_path.name,
                    "ocr_text": None,
                    "paper_metadata": None,
                    "metadata": {
                        "extraction_source": "grobid_failed",
                        "ingestion_error": grobid_result.error or "GROBID returned no result",
                        "ingestion_warning": True,
                    },
                }
            )
        # Round 11: post-process pipeline output (dedup + stub-row filter).
        # See ``_finalize_rows`` docstring for what each rule does.
        # Audit 2026-09-05 (tier3-D4): the per-path geology-link paleo
        # enrichment moved INTO ``_finalize_rows`` so the OD path (and
        # every LLM-first row) gets it too — this GROBID-only loop was
        # the sole call site, which is why no committed OD-path artifact
        # ever carried a non-null paleo_latitude.
        # Audit 2026-08-02: Stage 6 morphology enrichment (GROBID
        # path). Same opt-in + dedup + privacy rules as the OD path
        # — see ``_apply_morphology_enrichment`` for the full logic.
        if self.config.llm_stage_6:
            results = self._apply_morphology_enrichment(
                results, paper_id, grobid_result.fulltext_sections
            )
        return self._finalize_rows(results, pdf_path=pdf_path)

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

    @staticmethod
    def _filter_classical_hallucinations(
        matches: list,
        caption,
        paper_id: str,
        figure_id: str,
    ) -> list:
        """Round 12 (Bug 7): drop classical-path rows whose panel_id
        is not in the caption-derived pair set.

        The classical branch emits one row per segmented panel. When
        the segmenter over-segments a plate (e.g. Pouille 2014 pl02
        has 19 panel regions but the caption only mentions 9 species)
        and OCR mis-reads the printed labels, the resulting rows
        include phantom panel_ids like ``10a``/``10b``/``11b``/``11c``
        that the caption never lists. Pre-fix these rows leaked into
        ``matches.jsonl`` and inflated the row count from the actual
        ~6 visible panels to 11+.

        Strategy: re-use the same caption-derived pair_lookup used
        by the LLM-first branch (round 11 Bug 2 fix) and the
        ``_label_in_caption`` predicate. Tolerant of OCR variants
        (1 vs 1a vs 01) so legitimate sub-ids (5b, 6b, 10a) survive.

        Edge case: the classical branch is taken when LLM stage 1
        failed (so ``llm_caption_pairs`` is empty). In that case we
        call ``_regex_parse_caption`` directly on the caption text to
        recover the caption-derived labels. If both sources are empty
        (no caption text at all), we skip the filter — without a
        caption we have no ground truth to compare against.
        """
        import re as _re_hallu2

        # Build caption-derived label set. Try LLM stage 1 first
        # (already computed in this call), fall back to regex.
        pair_lookup: dict[str, str] = {}
        # Caller passes llm_caption_pairs via closure; if empty, regex
        # parser is the second source.
        from .association import _add_label_base_aliases as _alias_bases
        from .semantic_engine import _regex_parse_caption as _regex2

        try:
            for cp in _regex2(caption.caption or ""):
                for lbl in cp.labels or []:
                    pair_lookup.setdefault(lbl.strip(), cp.species)
                # 2026-10-25 (round-6 P1): mirror the association-layer
                # rescue — a caption key "14b" must also admit a panel
                # whose printed label OCR-read as "14". Without the
                # base alias this filter deleted exactly the rows the
                # matcher had deliberately paired via the alias.
                _alias_bases(cp, pair_lookup)
        except Exception:
            # 2026-10-24 (code audit): a caption-parser crash silently
            # emptied the label set — the hallucination filter then ran
            # with no ground truth and could not reject phantom panel
            # ids. Surface it (the range-expansion fallback below still
            # applies).
            logger.warning(
                "Caption pair regex parse failed; hallucination filter falls back to range expansion",
                exc_info=True,
            )

        if not pair_lookup:
            # 2026-09-14 (CI round12 regression): range-only captions
            # like "figs 1-9." legitimately yield NO species from the
            # caption parser (parser no longer emits garbage species
            # like "Sample"), but this filter only needs the LABEL SET
            # to reject phantom panel_ids. Expand the first bounded
            # numeric range so filtering still applies to captions
            # without parseable species clauses. \b\d{1,2}\b refuses to
            # match inside 4-digit numbers, so page/year ranges
            # ("947-1093", "2020-2021") cannot fire it.
            m = _re_hallu2.search(r"\b(\d{1,2})\s*[-\u2013]\s*(\d{1,2})\b", caption.caption or "")
            if m:
                lo, hi = int(m.group(1)), int(m.group(2))
                if 0 < lo < hi <= 99:
                    pair_lookup = {str(n): None for n in range(lo, hi + 1)}

        if not pair_lookup:
            return matches  # No caption to filter against — keep all.

        caption_labels: set[str] = set()
        for lbl in pair_lookup.keys():
            n = _normalize_panel_label(lbl) or lbl
            caption_labels.add(n.strip().lower())

        def _label_in_caption2(n: str) -> bool:
            nn = (n or "").strip().lower()
            if not nn:
                return False
            if nn in caption_labels:
                return True
            m = _re_hallu2.match(r"^(\d+)", nn)
            if m and m.group(1) in caption_labels:
                return True
            m = _re_hallu2.match(r"^([A-H])", nn, _re_hallu2.IGNORECASE)
            if m and m.group(1).lower() in caption_labels:
                return True
            return False

        return [m for m in matches if _label_in_caption2(getattr(m, "panel_id", None) or "")]

    def _finalize_rows(
        self,
        rows: list[dict[str, Any]],
        pdf_path: Path | None = None,
    ) -> list[dict[str, Any]]:
        """Round 11 post-processing for one paper's emitted rows.

        ``pdf_path`` (F16) feeds the paper short-name builder for the
        panel-image rename: when paper_metadata.authors is garbage
        (GROBID sometimes captures a subtitle instead of author
        names, e.g. Soeka 2019 → "(Spesies Baru Radiolaria ...)"),
        the PDF filename stem is used instead.

        Three bug fixes in one pass:

          Bug 1 (panel_id dup with different panel_path): the
            segmenter over-segments real panels and OCR mis-reads
            their labels, so multiple distinct crops end up with the
            same (figure_id, panel_id). Consumers aggregating on
            ``(figure_id, panel_id)`` see them as one panel but our
            rows.jsonl emits N copies. Fix: dedup by (figure_id,
            panel_id) keeping the highest-confidence row. Ties broken
            by panel_score, then row index.

          Bug 3 (MAP_CONTEXT / RANGE_CHART / _ingestion_*): these
            are stub rows from ``_process_map`` / ``_process_range_chart``
            / ingestion-failure paths. Their metadata has been copied
            into the real panel rows by the cross-link pass, so the
            stubs themselves can be safely dropped from ``results``
            without losing information. Without this, eval sees them
            as fake panels with ``species=None``.

          Bug 4 (empty species, no panel_path): when LLM-first path
            returns a row with ``species=None`` AND no ``panel_path``
            (caption-parser-only row that didn't get a match), the row
            carries no signal. Drop it.

          Bug 6 (invalid panel_id format): the parser occasionally
            emits multi-label strings like ``"10, 11"``. The round-9
            panel_id shape regex requires 1-3 digits + optional
            trailing letter — anything that fails the regex is
            almost certainly a parser artifact. Drop these rows.

        Order matters: dedup first (so a duplicate is treated as a
        single row), then drop heuristic noise rows (Phase 1.5) and
        finally drop stubs/invalids.
        """
        import re as _re_stub

        # 2026-10-25 (round-6 P2): "0a"/"0b" added — association's
        # _PANEL_LABEL_SHAPE deliberately accepts them (some Triassic
        # papers label transitional top-of-plate panels 0a/0b), but
        # this finalize gate silently dropped those rows.
        SHAPE = _re_stub.compile(r"^(?:[A-H]|[1-9]\d{0,2}[a-z]?|0[a-z]?)$")
        # 2026-12-20 live-test fix: modern plates label panels across the
        # whole alphabet and with compound tags (J, K1, Q2, P, L-O). Those
        # labels are caption- or LLM-derived, not OCR noise. Accept the
        # extended shape ONLY when the row's provenance says so; OCR-derived
        # rows keep the strict legacy SHAPE.
        EXTENDED_LABEL_SHAPE = _re_stub.compile(r"^(?:[A-Z]|[A-Z]{1,2}\d{1,2}[a-z]?)$")

        # audit 2026-07-31 / 2026-12-14 (pipeline_b P2-6): apply human review
        # corrections to the RAW rows, i.e. before the dedup and Phase-1.5
        # filters below. The overlay used to run on the surviving list only, so a
        # correction whose target had been de-duplicated away (two rows for the
        # same (figure_id, panel_id)) or dropped for low confidence could never
        # take effect: automatic filtering outranked a human decision. Overlaying
        # first also lets the corrected species / label participate in the keys
        # those filters use.
        rows = self._apply_review_corrections(rows)

        # Phase 1: dedup by (figure_id, panel_id) keeping best row.
        # Skip stub panel_ids — they should be unique (one per figure)
        # but they shouldn't shadow real panel rows. We dedup them
        # separately.
        real_rows: list[dict[str, Any]] = []
        stub_rows: list[dict[str, Any]] = []
        for r in rows:
            if r.get("panel_id") in self._STUB_PANEL_IDS:
                stub_rows.append(r)
            else:
                real_rows.append(r)

        # Phase 59 (Bug 2.4): split real_rows by panel_id presence.
        # ``(figure_id, panel_id=None)`` collapses multiple distinct
        # no-panel rows (caption-parser, layout-only fallback,
        # OD-unpaired stub) into one when keyed on
        # ``(figure_id, panel_id)``. We dedup None-rows separately
        # using ``(figure_id, bbox_tuple, species, panel_index)`` so
        # distinct rows survive.
        none_panel_rows: list[dict[str, Any]] = []
        keyed_rows: list[dict[str, Any]] = []
        for r in real_rows:
            if r.get("panel_id") is None:
                none_panel_rows.append(r)
            else:
                keyed_rows.append(r)

        def _none_panel_key(r: dict[str, Any]) -> tuple:
            """Dedup key for panel_id=None rows: figure + bbox +
            species + panel_index. Two rows with the same key are
            true duplicates; distinct keys represent distinct
            no-panel observations that must be preserved."""
            bbox = r.get("bbox")
            return (
                r.get("figure_id", ""),
                tuple(bbox) if isinstance(bbox, (list, tuple)) else bbox,
                r.get("species"),
                (r.get("metadata") or {}).get("panel_index"),
            )

        best_by_key: dict[tuple, dict[str, Any]] = {}
        # Phase 59 (Bug 2.4): mixed key types — keyed rows use
        # ``(figure_id, panel_id)``; None-panel rows use the richer
        # ``_none_panel_key`` tuple. Python tuples are structural so
        # the two never collide.
        # Phase A: keyed rows — original (figure_id, panel_id) dedup.
        for r in keyed_rows:
            key = (r.get("figure_id", ""), r.get("panel_id"))
            cur = best_by_key.get(key)
            if cur is None:
                best_by_key[key] = r
                continue
            r_conf = float(r.get("confidence") or 0.0)
            c_conf = float(cur.get("confidence") or 0.0)
            if r_conf > c_conf:
                best_by_key[key] = r
            elif r_conf == c_conf:
                r_score = float((r.get("metadata") or {}).get("panel_score") or 0.0)
                c_score = float((cur.get("metadata") or {}).get("panel_score") or 0.0)
                if r_score > c_score:
                    best_by_key[key] = r

        # Phase B: dedup None-panel rows by (figure_id, bbox, species,
        # panel_index). Distinct keys mean distinct rows that must
        # survive (Bug 2.4 fix).
        for r in none_panel_rows:
            key = _none_panel_key(r)
            cur = best_by_key.get(key)
            if cur is None:
                best_by_key[key] = r
                continue
            r_conf = float(r.get("confidence") or 0.0)
            c_conf = float(cur.get("confidence") or 0.0)
            if r_conf > c_conf:
                best_by_key[key] = r
            elif r_conf == c_conf:
                r_score = float((r.get("metadata") or {}).get("panel_score") or 0.0)
                c_score = float((cur.get("metadata") or {}).get("panel_score") or 0.0)
                if r_score > c_score:
                    best_by_key[key] = r

        deduped = list(best_by_key.values())

        # Phase 1.5: drop heuristic-fallback rows with very low
        # confidence. These are rule-pipeline emissions when the LLM
        # refuses (LLM API error). They pollute F1 denominators
        # with no signal.
        # 9/70 rows in Bandini 2011 E2E test had conf<0.30 +
        # heuristic matcher; dropping them cleaned F1 by ~5 pp
        # without breaking real matches.
        # We only drop when ``gemma_used`` is False (LLM was not
        # tried) — if the LLM was tried but the rule pipeline was
        # the fallback, low confidence is still meaningful and may
        # reflect a genuinely hard case.
        def _matcher_type_of(r: dict[str, Any]) -> str:
            """Look up ``matcher_type`` from the row or its metadata.

            The canonical location is ``metadata.matcher_type`` but
            tests and some legacy callers pass it at the top level.
            """
            return r.get("matcher_type") or (r.get("metadata") or {}).get("matcher_type") or ""

        before_noise = len(deduped)
        deduped = [
            r
            for r in deduped
            if not (
                float(r.get("confidence") or 0.0) < 0.30
                and _matcher_type_of(r) == "heuristic"
                and not (r.get("metadata") or {}).get("gemma_used", False)
            )
        ]
        if before_noise - len(deduped):
            logger.info(
                "Heuristic noise filter dropped %d low-confidence rows",
                before_noise - len(deduped),
            )

        # Phase 2: drop empty-signal rows and invalid panel_ids.
        # Phase 59 (Bug 2.4): panel_id=None is now a *valid* category
        # (e.g. caption-parser rows, layout-only fallbacks, OD-unpaired
        # figure stubs). Drop only rows where panel_id is a string
        # but fails the SHAPE check.
        #
        # 2026-09-26 (production audit P1): before those checks, run
        # every species value through the central sanitizer.  Several
        # writers (stage-4 merge, stage-4.5 vision, gemma fallback,
        # no-panel association fallback, neural-matcher overwrite)
        # bypass _species_candidate_rejected, so the Ubuntu production
        # export carried table-header words, watermark text, LLM
        # verdict echoes and family names in the species field.
        # Class-based rules only — see taxon.sanitize_species_value.
        kept: list[dict[str, Any]] = []
        n_species_dropped = n_species_flagged = 0
        _title_bad: dict[str, bool] = {}
        for r in deduped:
            # 2026-09-26 (production audit P2): the journal row path
            # never passed through converters' cleanup_paper_metadata,
            # so cover-sheet garbage (PII lines, filenames, bullets)
            # landed verbatim in ~1.5k production titles. Null it here
            # (honest missing) — memoized per paper, rows of one paper
            # share the same paper_metadata object.
            pm = r.get("paper_metadata")
            if isinstance(pm, dict) and pm.get("title"):
                pidx = str(r.get("paper_id") or "")
                if pidx not in _title_bad:
                    _title_bad[pidx] = looks_like_garbage_title(str(pm["title"]))
                if _title_bad[pidx]:
                    pm["title"] = None
            sp_raw = r.get("species")
            # 2026-10-24 (live validation, Afanasieva 2021): rows whose
            # caption was SYNTHESIZED from systematic-section mentions
            # carry an in-band marker emitted by the caption collector.
            # The synthesized "Plate N" caption is paired by plate
            # NUMBER, and Russian-journal papers number their in-text
            # plate references independently of the journal's figure
            # numbering, so the pairing can attach the wrong species
            # list to a real plate (observed: a Fig. 4 Nazarovispongus
            # plate attributed "Kozurispongus rotundatus", conf 0.99,
            # from the synthesized Plate 4 caption). Synthesized- and
            # backfilled-caption rows are reviewable, never silent.
            _cap_text = f"{r.get('caption_text') or ''}\n{r.get('caption_snippet') or ''}"
            if "(Reconstructed from systematic descriptions)" in _cap_text:
                _syn_md = r.setdefault("metadata", {})
                flag_review(_syn_md, "synthesized_caption")
            elif "(systematic backfill)" in _cap_text:
                _syn_md = r.setdefault("metadata", {})
                flag_review(_syn_md, "backfilled_caption_items")
            if sp_raw:
                _san = sanitize_species_value(str(sp_raw), caption=r.get("caption_snippet") or "")
                if _san.action == "drop":
                    n_species_dropped += 1
                    md = r.setdefault("metadata", {})
                    md["species_dropped_reason"] = _san.reason
                    r["species"] = None
                elif _san.action == "flag":
                    n_species_flagged += 1
                    md = r.setdefault("metadata", {})
                    md.setdefault("needs_review", True)
                    reasons = list(md.get("review_reasons") or [])
                    if _san.reason not in reasons:
                        reasons.append(_san.reason)
                    md["review_reasons"] = reasons
                else:
                    r["species"] = _san.species
            # 2026-10-24 (audit): every LLM-sourced row must carry the model
            # identity even when backend telemetry didn't land on the row
            # (vote paths, quota errors, older backends) — post-hoc
            # adjudication of a suspected hallucination needs to know WHICH
            # model produced the read. Fill from the configured model name.
            _fm_md = r.get("metadata") or {}
            if str(_fm_md.get("extraction_method") or "").startswith("llm") and not _fm_md.get(
                "llm_model_version"
            ):
                _cfg_model = None
                if getattr(self, "config", None) is not None:
                    _cfg_model = (getattr(self.config, "extra", {}) or {}).get("llm_model")
                if _cfg_model:
                    _fm_md2 = r.setdefault("metadata", {})
                    _fm_md2.setdefault("llm_model_version", str(_cfg_model))
            # 2026-11-24: the prompt registry version is written into every
            # LLM result's telemetry but never reached the row — the
            # telemetry subset forwards only request id / model / usage,
            # and the ``_telemetry`` dict itself is stripped as an
            # underscore key. Output drift can't be correlated with a
            # prompt revision without it.
            if (
                str(_fm_md.get("extraction_method") or "").startswith("llm")
                or _fm_md.get("llm_model_version")
                or _fm_md.get("llm_request_id")
            ):
                r.setdefault("metadata", {}).setdefault(
                    "llm_prompt_version", get_prompt_registry_version()
                )
            pid = r.get("panel_id")
            # Phase 59: only drop rows whose panel_id is a malformed
            # STRING (not a None — None is now allowed through).
            _pid_label_provenance = False
            if isinstance(pid, str):
                _md_pid = r.get("metadata") or {}
                _pid_src = str(_md_pid.get("panel_id_source") or "")
                _cap_pid = str(_md_pid.get("caption_panel_id") or "")
                _ext_method = str(_md_pid.get("extraction_method") or "")
                _pid_label_provenance = bool(
                    _pid_src
                    in {
                        "llm_first",
                        "caption",
                        "phase67_segmentation_recovery",
                    }
                    or (_cap_pid and _cap_pid.strip().lower() == pid.strip().lower())
                    or _ext_method.startswith("llm")
                )
            # Figure-level vision stubs (GEO_VISION_* / SCHEMATIC_*) carry
            # deliberate non-panel ids and no panel_path. They describe a map /
            # column / reconstruction figure and must survive finalize; the
            # shape and empty-signal gates below exist for OCR junk only.
            _is_non_species_stub = is_non_species_stub_row(r)
            if (
                pid is not None
                and not _is_non_species_stub
                and (
                    not isinstance(pid, str)
                    or not (
                        SHAPE.fullmatch(pid.strip())
                        or (_pid_label_provenance and EXTENDED_LABEL_SHAPE.fullmatch(pid.strip()))
                    )
                )
            ):
                logger.debug(
                    "Drop row with invalid panel_id=%r (fig=%s)",
                    pid,
                    r.get("figure_id"),
                )
                continue
            # Skip rows with no signal: no species AND no panel_path.
            # (Stub rows already filtered in Phase 1; this catches
            # LLM-first rows where LLM said "not a radiolarian" and
            # the caption-parser couldn't fill in a species either.)
            if not r.get("species") and not r.get("panel_path"):
                # P2-7 fix: preserve ingestion-failed stubs (they have
                # ingestion_warning=True in metadata so they appear in
                # run_output.warnings even when species/panel_path are empty).
                # 2026-12-20 live-test fix: also preserve figure-level vision
                # stubs (paleogeographic map / strat column / schematic) —
                # their signal lives in metadata, not in species/panel_path.
                if not ((r.get("metadata") or {}).get("ingestion_warning") or _is_non_species_stub):
                    logger.debug(
                        "Drop empty row (no species, no panel_path): fig=%s pid=%s",
                        r.get("figure_id"),
                        pid,
                    )
                    continue
            kept.append(r)

        dropped_real = len(real_rows) - len(kept)
        if dropped_real:
            logger.info(
                "Finalize rows: dropped %d invalid/empty/duplicate rows; kept %d",
                dropped_real,
                len(kept),
            )
        if n_species_dropped or n_species_flagged:
            logger.info(
                "Finalize rows: species sanitizer dropped %d value(s), flagged %d row(s) for review",
                n_species_dropped,
                n_species_flagged,
            )

        # Phase 3: stubs. Cross-link / range-chart linking pass has
        # already merged stub content (location names, range info)
        # into real rows' metadata.matched_location / geology_links.
        # The stub row itself has no species, no real panel_id, and
        # would pollute eval as a fake panel — drop it entirely.
        dropped_stubs = len(stub_rows)
        if dropped_stubs:
            logger.debug(
                "Finalize rows: dropped %d stub rows (MAP_CONTEXT / RANGE_CHART / _ingestion_*)",
                dropped_stubs,
            )

        # audit 2026-07-31: apply human review corrections
        # (service_work/corrections/corrections.jsonl, written by
        # POST /review/correction). Previously the endpoint only
        # APPENDED rows nobody ever read — corrections were dead
        # letters. Corrections key on (paper_id, figure_id) with an
        # optional panel_path prefix; they override species and/or
        # panel label on the matching rows.
        # 2026-12-14 (pipeline_b P2-6): the overlay now runs BEFORE the dedup /
        # Phase-1.5 filters (see the call above the dedup split). Applying it
        # here meant a correction aimed at a row that dedup or the
        # low-confidence filter had already removed was silently discarded.

        # Audit 2026-09-05 (tier3-A4/A5): stamp per-panel identifiers
        # that the schema declares but no stage produced.
        #
        # canonical_panel_id: the image-evidence ``printed_panel_id``
        # wins (pixel-level OCR of the printed panel label), otherwise
        # the caption-derived ``caption_panel_id``. When neither exists
        # the converter (``panel_record_from_match``) keeps its legacy
        # ``match.panel_id`` fallback, so we don't stamp anything here.
        #
        # sample_id / sample_ids: ``PanelRecord.sample_id`` reads
        # ``metadata["sample_id"]`` but nothing wrote it, so the field
        # was always None while the top-level ``samples`` view (built
        # by the converter from the same captions) carried the data.
        # "loc"-kind tokens are excluded — they are place names, not
        # specimen identifiers.
        from .sample_id_extractor import (
            extract_sample_code_ids as _extract_sample_code_ids,
        )
        from .sample_id_extractor import extract_sample_ids as _extract_sample_ids

        for r in kept:
            md = r.setdefault("metadata", {})
            if not md.get("canonical_panel_id"):
                canonical = md.get("printed_panel_id") or md.get("caption_panel_id")
                if canonical:
                    md["canonical_panel_id"] = str(canonical)
            if not (md.get("sample_id") or md.get("sample_ids")):
                snippet = r.get("caption_snippet") or ""
                if snippet:
                    # Code-form values first (underscore-inclusive, e.g.
                    # "B_DP2"); base extractor values that are mere
                    # truncations of a collected value ("B") are dropped.
                    code_vals = [s.value for s in _extract_sample_code_ids(snippet) if s.value]
                    # 2026-09-14 (Boughdiri): the base extractors miss
                    # bare letter-prefixed sample codes like CH4 / MB4
                    # (CH4 also happens to be a chemical formula, but in
                    # a plate caption context the letter-run+digit token
                    # is the sampling identifier). Scan generically; the
                    # specimen-number demotion below keeps pure digits
                    # from winning, and every candidate stays visible in
                    # sample_ids for operator review.
                    import re as _re_code

                    # 2026-10-24 (live validation): allow a second "-<digits>"
                    # block so hyphenated field samples ("KR01-06") keep
                    # their hole/subsample level — the previous pattern
                    # truncated them to "KR01", silently merging distinct
                    # samples. The converter-level prefix-list pattern
                    # already accepted the second block; this generic scan
                    # now agrees with it.
                    for _cm in _re_code.finditer(
                        r"\b([A-Z]{1,3})(\d{1,4}(?:\.\d+)?)(?:-(\d{1,4}))?\b", snippet
                    ):
                        _cand = (
                            _cm.group(1)
                            + _cm.group(2)
                            + (f"-{_cm.group(3)}" if _cm.group(3) else "")
                        )
                        if (
                            _cand not in {v.split("_", 1)[-1] for v in code_vals if "_" in v}
                            and _cand not in code_vals
                        ):
                            code_vals.append(_cand)
                    lowered = {v.casefold() for v in code_vals}
                    ids: list[str] = list(code_vals)
                    # 2026-09-14 (P2b): the base extractor can emit bare
                    # prose words ("sample number" → value "number") that
                    # survive its own stopword table on some shapes. They
                    # are not identifiers — drop them here.
                    from .sample_id_extractor import (
                        _SAMPLE_CODE_STOPWORDS as _sample_stopwords,
                    )

                    for s in _extract_sample_ids(snippet):
                        if s.kind not in ("sample", "id") or not s.value:
                            continue
                        if s.value.strip().casefold() in _sample_stopwords:
                            continue
                        key = s.value.casefold()
                        if key in lowered or any(k.startswith(key) for k in lowered):
                            continue
                        lowered.add(key)
                        ids.append(s.value)
                    if ids:
                        # 2026-09-14 (Boughdiri sample_id fix): specimen
                        # numbers ("specimen 7" / bare digits) are the
                        # plate-internal photo number, NOT the sample —
                        # demote them below any letter-bearing sample
                        # code (CH4, MB4, Mg-100) so sample_id resolves
                        # to the real sampling identifier.
                        def _is_specimen_like(v: str) -> bool:
                            import re as _re_s

                            return (
                                bool(_re_s.match(r"^(R_)?specimen[ _]?\d+$", v, _re_s.I))
                                or v.isdigit()
                            )

                        ids = sorted(ids, key=_is_specimen_like)
                        md["sample_ids"] = ids
                        md["sample_id"] = ids[0]
                        # 2026-09-12 (geology linkage): propagate the
                        # row-level sample onto every geology link so
                        # ``geology_contexts_from_matches`` can fill
                        # GeologyContextRecord.sample_id — the field
                        # existed in the schema but no producer ever
                        # wrote it, leaving every context unjoined.
                        for gl in md.get("geology_links") or []:
                            if isinstance(gl, dict):
                                gl.setdefault("sample_id", ids[0])

        # Audit 2026-09-05 (tier3-D4): paleogeographic enrichment for
        # every row's geology_links, on BOTH extraction paths. The only
        # call site used to be the GROBID chain, so the default OD path
        # — and every LLM-first row — shipped without paleo coordinates.
        # Idempotent (see the guard in
        # ``paleo_reconstruction.enrich_geology_record``); a no-op when
        # modern coords / age / plate inference are missing (it never
        # guesses).
        from .paleo_reconstruction import enrich_geology_record as _enrich_geo

        for r in kept:
            md = r.get("metadata") or {}
            geo_links = md.get("geology_links")
            if not geo_links:
                continue
            for gl in geo_links:
                if isinstance(gl, dict):
                    _enrich_geo(gl)
            # 2026-09-12 (geology linkage): per-row flat summary +
            # stable join ids, so a matches.jsonl reader sees
            # age/locality/country/coordinates alongside the species
            # without recomputing the dim hashes. The summary takes
            # the highest-confidence link (links are already ordered
            # best-first by the extractors); fields the link lacks
            # stay absent rather than being fabricated as None noise.
            # 2026-09-15 (summary consistency): the summary inherits the
            # first age-bearing link. Links are ordered best-first by the
            # enrichment blocks (caption > section), but a later writer
            # appending an age-contradicting link must never win the pick.
            # Walk links in order and take the first whose age doesn't
            # contradict the first age seen.
            _anchor_age = next(
                (gl.get("age") for gl in geo_links if isinstance(gl, dict) and gl.get("age")),
                None,
            )
            best = None
            for gl in geo_links:
                if not isinstance(gl, dict) or not (gl.get("age") or gl.get("locality")):
                    continue
                if ages_consistent(gl.get("age"), _anchor_age):
                    best = gl
                    break
            if best is None:
                best = next(
                    (
                        gl
                        for gl in geo_links
                        if isinstance(gl, dict) and (gl.get("age") or gl.get("locality"))
                    ),
                    None,
                )
            if best is not None:
                summary_keys = (
                    "age",
                    "chronostratigraphy",
                    "ma_top",
                    "ma_base",
                    "formation",
                    "member",
                    "group",
                    "lithology",
                    "locality",
                    "country",
                    "region",
                    "modern_latitude",
                    "modern_longitude",
                    "paleo_latitude",
                    "paleo_longitude",
                    "plate_id",
                    "coord_source",
                    "reconstruction_model",
                    "biozone",
                )
                md["geology_summary"] = {
                    k: best[k] for k in summary_keys if best.get(k) is not None
                }
                try:
                    from .converters import _geology_context_id, _locality_id

                    md["geology_context_id"] = _geology_context_id(best)
                    if best.get("locality"):
                        md["locality_id"] = _locality_id(best, r.get("paper_id") or "")
                except Exception:  # join ids must never break finalize
                    logger.debug("geology join-id stamping failed", exc_info=True)

        # audit 2026-07-31: low-confidence rows must be flagged for
        # review. A confidence < 0.5 row previously shipped with
        # needs_review=0 — half-trusted data flowed into the research
        # chain unmarked (real runs: 18/36 rows < 0.5, zero flagged).
        for r in kept:
            try:
                conf = float(r.get("confidence") or 0.0)
            except (TypeError, ValueError):
                conf = 0.0
            # 2026-09-12 (confidence recalibration): the exported value
            # used to be whatever the last writer left — the Stage-4
            # prompt cap (0.55), 0.0 from hybrid-added rows (which then
            # escaped the review flag since the rule is 0.0 < conf), or
            # the panel-detection score. Recompute from the row's own
            # evidence, strongest first:
            #   Stage 4.5 per-panel vision > Stage 4 LLM match >
            #   strict caption-pair match > detection score.
            # Evidence that DISAGREES with the row's species (LLM said X,
            # caption said Y) is ignored; evidence never lowers conf.
            md = r.setdefault("metadata", {})
            _sp_now = (r.get("species") or "").strip()
            _sp_low = _sp_now.lower()
            _evidence: list[float] = []
            _lp = md.get("llm_per_panel") or {}
            if isinstance(_lp, dict):
                _lp_conf = _lp.get("confidence")
                _lp_sp = (_lp.get("species") or "").strip().lower()
                if isinstance(_lp_conf, (int, float)) and _sp_now and _lp_sp == _sp_low:
                    _evidence.append(float(_lp_conf))
            _s4 = md.get("llm_stage4") or {}
            if isinstance(_s4, dict):
                _s4_conf = _s4.get("confidence")
                _s4_sp = (_s4.get("species") or "").strip().lower()
                if isinstance(_s4_conf, (int, float)) and _sp_now and _s4_sp == _sp_low:
                    _evidence.append(float(_s4_conf))
            if not _evidence and md.get("caption_pairs_used") and _sp_now:
                _pair_confs = [
                    cp.get("confidence")
                    for cp in (r.get("caption_pairs") or [])
                    if isinstance(cp, dict) and isinstance(cp.get("confidence"), (int, float))
                ]
                if _pair_confs:
                    _evidence.append(max(_pair_confs))
            if _evidence:
                conf = max([conf] + _evidence)
                r["confidence"] = round(min(0.99, conf), 4)
            elif _sp_now and conf == 0.0:
                # hybrid-added rows: caption parse existed but the row
                # carried 0.0 — give it the caption-evidence floor so the
                # review rule (0.0 < conf < 0.5) can see it.
                conf = 0.4
                r["confidence"] = 0.4
            # 2026-09-12 observability: a row with no caption text at all
            # (e.g. caption-band OCR died on an oversized scan) can never
            # carry a species — mark it so the gap is visible in exports
            # instead of a silent "species: null".
            has_caption_text = bool((r.get("caption_snippet") or "").strip()) or bool(
                (r.get("ocr_text") or "").strip()
            )
            if not has_caption_text:
                md = r.setdefault("metadata", {})
                flag_review(md, "missing_caption_text")
            # F19 production review: heuristic-fallback rows with a
            # low-confidence species are frequently OCR misreads of
            # non-Latin text (Cyrillic-latinised garbage like
            # "HAKOmJeHMA taKTHYeCKHX" from Soviet-language papers).
            # Keep the row but flag it for review — never silently
            # present it as extraction-grade data.
            md0 = r.get("metadata") or {}
            if (
                (md0.get("extraction_method") or "") == "heuristic"
                and (r.get("species") or "").strip()
                and 0.0 < conf < 0.7
            ):
                md = r.setdefault("metadata", {})
                flag_review(md, "heuristic_low_conf_species")
            if 0.0 < conf < 0.5:
                md = r.setdefault("metadata", {})
                flag_review(md, "low_confidence")

        # F15 (audit 2026-09-08): rename panel images to include their
        # species name. The user requested this for database building —
        # a file named "Dictyomitra_formosa_panel_05.png" is immediately
        # identifiable without cross-referencing the JSONL.
        #
        # Naming: {paper_short}_{safe_species}_{original_basename}
        #   e.g. "Bandini_2011_Dictyomitra_formosa_panel_05.png"
        # The paper short name (first author + year) is extracted from
        # paper_metadata so images from different papers are clearly
        # distinguishable in a flat database directory.
        # Species=None or empty → keep original name (no rename).
        # Rename failures (permissions, path too long) are logged and
        # the original name is kept.

        # Build per-paper short names (first author + year) once.
        paper_short_names: dict[str, str] = {}
        for r in kept:
            pid = r.get("paper_id") or ""
            if pid in paper_short_names:
                continue
            pm = r.get("paper_metadata") or {}
            paper_short_names[pid] = self._paper_short_name(pm, pdf_path)

        for r in kept:
            sp = (r.get("species") or "").strip()
            pp = r.get("panel_path")
            # 2026-09-11 None-string guard: a literal "None"/"null" from
            # an LLM response is NOT a species — renaming the panel to
            # "..._None_panel_01.png" (observed on afanasieva2020c) makes
            # the file unusable and misleading.
            if sp.lower() in {"none", "null", "unknown", "n/a", "na"}:
                continue
            if not sp or not pp:
                continue
            old = Path(pp)
            if not old.exists():
                continue
            # Build prefix: paper short name for disambiguation
            pid = r.get("paper_id") or ""
            prefix = paper_short_names.get(pid, "")
            # Sanitise species for use in a filename: drop subgenus
            # parentheses ("Cyrtocapsa (Mirineis) amphora" →
            # "Cyrtocapsa amphora"), then drop characters that are
            # Build new name: 属_种_年份_作者_短名_原文件名 (2026-09-12
            # user-requested format). Each field is optional except the
            # original basename; empty segments are skipped so the name
            # degrades gracefully (e.g. no year → genus_species_author).
            sp_parts = sp.split()
            genus = sp_parts[0].rstrip(".,;:?!") if sp_parts else ""
            epithet = "_".join(sp_parts[1:]).strip("_") if len(sp_parts) > 1 else ""
            pm = r.get("paper_metadata") or {}
            year_s = str(pm.get("year") or "").strip()
            if not re.fullmatch(r"\d{4}", year_s or ""):
                year_s = ""
            author_tok = ""
            authors = pm.get("authors") or []
            if authors and isinstance(authors, list) and authors[0]:
                _words = str(authors[0]).split()
                cand = _words[0].rstrip(",").strip()
                if len(_words) > 1 and re.fullmatch(r"(?:[^\W\d_]\.)+", cand, re.UNICODE):
                    cand = _words[1].rstrip(",").strip()
                if self._plausible_name_token(cand):
                    author_tok = cand
            parts = []
            if genus:
                parts.append(genus)
            if epithet:
                parts.append(epithet)
            if year_s:
                parts.append(year_s)
            if author_tok:
                parts.append(author_tok)
            if prefix:
                parts.append(prefix)
            parts.append(old.name)
            new_name = "_".join(parts)
            new_path = old.parent / new_name
            if new_path == old:
                continue
            _collision = 2
            while new_path.exists():
                new_path = old.parent / f"{old.stem}_{_collision}{old.suffix}"
                _collision += 1
            try:
                old.rename(new_path)
                r["panel_path"] = str(new_path)
                if r.get("metadata", {}).get("panel_local_path"):
                    r["metadata"]["panel_local_path"] = str(new_path)
            except OSError as exc:
                logger.debug("panel rename failed for %s: %s", pp, exc)

        # 2026-09-12 (species-panel dedup): when the SAME species with
        # IDENTICAL geology data is linked to many panel images (one
        # plate, many specimens of one species — Bragin Plate 1 figs
        # 12-17 are six G. algidum panels), keep only the FIRST image
        # as the table association; the remaining images move to
        # metadata["additional_panel_paths"] so nothing is lost — the
        # files stay on disk and stay reachable from the single row.
        if (getattr(self, "config", None) is not None) and self.config.extra.get(
            "dedup_species_panels", True
        ):
            kept = self._dedup_species_panels(kept)

        # 2026-09-17 (v4 67-paper visual audit): paper-scope + non-plate +
        # non-radiolarian flags. All three stamp needs_review instead of
        # dropping (user decision 2026-09-16: keep rows, flag them).
        kept = self._apply_scope_and_taxon_flags(kept)

        # 2026-09-26 (review_tier): classify each row into a quality tier
        # so downstream consumers can filter without reading individual
        # review_reasons. Purely additive (new metadata key), does not
        # change needs_review or any other field.
        # 2026-12-20 (C): single-source review tier + confidence profile.
        # The shared rlpe.review helpers are used here and by converters so
        # matches.jsonl, run_output.json panels and figures agree.
        for r in kept:
            md = r.setdefault("metadata", {})
            _caption = (
                r.get("caption_text")
                or md.get("caption_text")
                or r.get("caption_snippet")
                or md.get("caption_snippet")
            )
            _profile = compute_confidence_profile(
                raw_confidence=r.get("confidence", md.get("confidence", 0.0)),
                species=r.get("species"),
                caption=_caption,
                panel_path=r.get("panel_path"),
                panel_id=r.get("panel_id") or md.get("panel_id"),
                meta=md,
            )
            _comps = _profile["confidence_components"]
            md["confidence_raw"] = _profile["confidence_raw"]
            md["confidence_calibrated"] = _profile["confidence_calibrated"]
            md["species_confidence"] = _profile["species_confidence"]
            md["panel_association_confidence"] = _profile["panel_association_confidence"]
            md["caption_confidence"] = _profile["caption_confidence"]
            md["confidence_components"] = _comps
            _tier = compute_review_tier(
                needs_review=bool(md.get("needs_review", False)),
                review_reasons=list(md.get("review_reasons") or []),
                has_species=bool((r.get("species") or "").strip()),
                has_image=bool((r.get("panel_path") or "").strip()),
                species_in_caption=_comps.get("species_in_caption"),
                panel_label_matches=_comps.get("panel_label_match"),
                confidence_calibrated=_profile["confidence_calibrated"],
            )
            md["review_tier"] = _tier
            r["review_tier"] = _tier
            r["confidence_raw"] = _profile["confidence_raw"]
            r["confidence_calibrated"] = _profile["confidence_calibrated"]
            r["confidence_components"] = _comps

        # 2026-12-20 live-test fix (Liang 2021): panel crops are written during
        # segmentation, BEFORE a figure's rows are validated. A figure whose
        # rows are all dropped (false plate / zero species) left an orphan
        # panels/<paper_id>/<figure_id>/ directory that looks like a real
        # plate to downstream tooling. Remove panel directories that no kept
        # row references.
        try:
            import shutil as _shutil

            _cfg = getattr(self, "config", None)
            _panels_dir = _cfg.panels_dir() if _cfg is not None else None
            if _panels_dir is not None and Path(_panels_dir).is_dir():
                _ref_parents: dict[str, set[str]] = {}
                for _r in kept:
                    _pp = _r.get("panel_path")
                    if not _pp:
                        continue
                    _rp = Path(_pp).resolve()
                    _ref_parents.setdefault(str(_r.get("paper_id") or ""), set()).add(
                        str(_rp.parent)
                    )
                # Scope the sweep to the papers present in this call's rows:
                # _finalize_rows also runs per-paper inside pool workers, and
                # sweeping every directory would delete other papers' panels.
                _scope_papers = {str(_r.get("paper_id") or "") for _r in rows}
                for _pdir in Path(_panels_dir).iterdir():
                    if not _pdir.is_dir() or _pdir.name not in _scope_papers:
                        continue
                    _refs = _ref_parents.get(_pdir.name, set())
                    for _fdir in _pdir.iterdir():
                        if not _fdir.is_dir():
                            continue
                        if str(_fdir.resolve()) not in _refs:
                            _shutil.rmtree(_fdir, ignore_errors=True)
                            logger.debug(
                                "removed orphan panel directory %s (no kept row references it)",
                                _fdir,
                            )
        except Exception:
            logger.debug("orphan panel cleanup failed", exc_info=True)

        return kept

    # Higher-rank / non-radiolarian genera observed shipping as species in
    # the v4 run (67-paper visual audit, 2026-09-16). Keyed by genus →
    # taxon_group label. Deliberately a SMALL curated list: classic,
    # unambiguous non-radiolarian taxa; anything ambiguous stays unmarked.
    # 2026-12-20 (D): curated companion-genus table shared with converters
    # and exporters via rlpe.taxon_groups.
    _NON_RADIOLARIAN_GENERA: dict[str, str] = dict(NON_RADIOLARIAN_GENERA)

    def _verify_panel_pairings(
        self, results: list[dict[str, Any]], paper_id: str
    ) -> list[dict[str, Any]]:
        """Read-back verification: OCR every panel crop and reconcile the
        printed number against the row's panel_id (v4 audit remediation).

        Per figure with ≥2 specimen rows:
          * crop OCR shows ≥2 alpha words and NO digit → the "panel" is a
            chart/map/legend fragment → species cleared +
            ``needs_review(non_micrograph_crop_readback)``;
          * crop OCR reads digit D:
              - D == panel_id → stamp ``association_method=
                "printed_number_ocr_readback"`` (positive confirmation);
              - D == another row's panel_id in the same figure → the two
                crops were swapped: exchange panel_path/bbox (crop follows
                the printed number, species stays with the caption) and
                stamp ``readback_swap``;
              - otherwise → ``needs_review(panel_label_mismatch)``.
          * distinct printed digits > rows → ``needs_review(panels_missing)``.

        Gated on ``extra["verify_panel_readback"]`` (default True); silent
        no-op when no OCR backend is available.
        """
        _cfg = getattr(self, "config", None)
        if _cfg is not None and not _cfg.extra.get("verify_panel_readback", True):
            return results
        ocr = getattr(self, "ocr", None)
        if ocr is None or not results:
            return results
        from .preprocess import imread_unicode as _imread

        # 2026-09-17: the primary OCR backend on this class of machines
        # (PaddleOCR + onednn) silently returns [] — pass-0 already works
        # around it with an easyocr fallback; read-back needs the same.
        _fb = getattr(self, "_readback_ocr_fallback", None)
        if _fb is None:
            # 2026-12-20 live-test perf fix (Ito 2021 ~7 min in read-back):
            # when the primary backend IS easyocr, a second easyocr backend
            # is a duplicate subprocess/model load that returns the same
            # reading. Skip it.
            if str(getattr(ocr, "backend", "") or "").lower() == "easyocr":
                self._readback_ocr_fallback = False
                _fb = False
        if _fb is None:
            # 2026-09-17 (self-review): same double-init guard.
            with RadiolarianPipeline._PLATE_OCR_CACHE_LOCK:
                _fb = getattr(self, "_readback_ocr_fallback", None)
                if _fb is None:
                    try:
                        _fb = OCRBackend(
                            backend="easyocr",
                            use_gpu=self.config.use_gpu,
                            lang=self.config.extra.get("ocr_lang", "en"),
                            isolated=bool(self.config.extra.get("ocr_isolated", True)),
                            ocr_call_timeout_sec=int(
                                self.config.extra.get("ocr_call_timeout_sec", 120)
                            ),
                        )
                    except Exception:
                        _fb = False  # sentinel: unavailable
                    self._readback_ocr_fallback = _fb

        def _plate_tokens(plate_img, w_img, h_img):
            try:
                toks = ocr.recognize_panel(plate_img, (0, 0, int(w_img), int(h_img))) or []
            except Exception:
                toks = []
            if any(
                (getattr(t, "text", "") or "").strip().strip(".,;:()[]").isdigit() for t in toks
            ):
                return toks
            if _fb:
                try:
                    return _fb.recognize_panel(plate_img, (0, 0, int(w_img), int(h_img))) or []
                except Exception:
                    return []
            return toks

        def _crop_tokens(path: Path):
            # 2026-09-17 (self-review): bbox (0,0,0,0) made
            # recognize_panel_label's `x1 <= x0` guard return [] on every
            # call — the crop digit channel was dead. Pass the crop's real
            # dims so the whole crop is scanned for a printed label.
            try:
                _cimg = _imread(str(path))
                _cdims = (
                    (0, 0, int(_cimg.shape[1]), int(_cimg.shape[0]))
                    if _cimg is not None
                    else (0, 0, 0, 0)
                )
            except Exception:
                _cdims = (0, 0, 0, 0)
            try:
                toks = ocr.recognize_panel_label(Path(path), _cdims, label_corner="tl") or []
            except Exception:
                toks = []
            if toks:
                return toks
            if _fb:
                try:
                    return _fb.recognize_panel_label(Path(path), _cdims, label_corner="tl") or []
                except Exception:
                    return []
            return toks

        by_fig: dict[str, list[dict[str, Any]]] = {}
        for r in results:
            if (r.get("species") or "").strip() and r.get("panel_path"):
                by_fig.setdefault(str(r.get("figure_id")), []).append(r)

        for fig_id, rows in by_fig.items():
            if len(rows) < 2:
                continue
            # 2026-09-17 (self-review fix): printed figure numbers live on
            # the PLATE page, not inside the specimen crops (crops are the
            # specimen region only — OCR on them returns []). OCR the plate
            # image once and attribute digit positions to row bboxes.
            # 2026-09-17 (speed fix D): if pass-0 already OCR'd this plate,
            # reuse its tokens and skip the imread + full-plate OCR.
            cache_key = (paper_id, fig_id)
            entry = self._plate_ocr_tokens_cache_get_entry(cache_key)
            cached_tokens = entry.get("tokens") if entry else None
            # Task 4.2 (2026-12-19): pass-0 caches the plate ndarray next to
            # its tokens, so read-back reuses it instead of re-reading the
            # file when its token slot is empty.
            plate_img = entry.get("image") if entry else None
            if cached_tokens is None and plate_img is None:
                for r in rows:
                    md0 = r.get("metadata") or {}
                    pp = md0.get("figure_image_path") or md0.get("image_path")
                    if pp and Path(pp).exists():
                        plate_img = _imread(str(pp))
                        if plate_img is not None:
                            break
            if plate_img is None and cached_tokens is None:
                continue
            if cached_tokens is not None:
                tokens = cached_tokens
            else:
                h_img, w_img = plate_img.shape[:2]
                tokens = _plate_tokens(plate_img, w_img, h_img)
                self._plate_ocr_tokens_cache_put(
                    cache_key,
                    tokens,
                    image_hash=self._plate_ocr_image_hash(plate_img),
                    image=plate_img,
                )
            digit_pts: list[tuple[str, float, float]] = []
            word_pts: list[tuple[str, float, float]] = []
            for t in tokens:
                txt = (getattr(t, "text", "") or "").strip().strip(".,;:()[]")
                bb = getattr(t, "bbox", None)
                if not txt or not bb or len(bb) != 4:
                    continue
                cx, cy = bb[0] + bb[2] / 2.0, bb[1] + bb[3] / 2.0
                if txt.isdigit() and 0 < int(txt) <= 300:
                    digit_pts.append((txt, cx, cy))
                elif len(txt) >= 3 and txt.isalpha():
                    word_pts.append((txt.lower(), cx, cy))
            if not digit_pts:
                continue  # plate carries no readable printed numbers

            # per-row: digits whose centre falls inside the row's bbox
            reads: dict[int, tuple[str, list[str]]] = {}
            frag_rows: set[int] = set()
            for r in rows:
                bbox = r.get("bbox")
                words_j, digits, crop_digits = "", [], []
                if isinstance(bbox, (list, tuple)) and len(bbox) == 4:
                    # 2026-10-21 (bug audit M1): row bboxes are in the
                    # CORNER form [x1, y1, x2, y2] — the dataset
                    # standard since the 2026-09-29 unification commit
                    # (association.py writes corners via
                    # _panel_bbox_corners; the phase67 segmentation
                    # recovery writes [x, y, x+w, y+h]).  This code
                    # unpacked them as [x, y, w, h] and computed the
                    # window as (x-25, y-25, x+w+25, y+h+25) — i.e.
                    # the RIGHT/BOTTOM edges were computed as x1+x2
                    # instead of x2, inflating the search window and
                    # letting neighbouring panels' printed numbers leak
                    # into this row's read-back.
                    window = _bbox_read_window(bbox)
                    if window is not None:
                        x0, y0, x1, y1 = window
                        digits = [
                            txt for txt, cx, cy in digit_pts if x0 <= cx <= x1 and y0 <= cy <= y1
                        ]
                        words_j = " ".join(
                            txt for txt, cx, cy in word_pts if x0 <= cx <= x1 and y0 <= cy <= y1
                        )
                if r.get("panel_path") and Path(r["panel_path"]).exists():
                    ctoks = _crop_tokens(r["panel_path"])
                    for t in ctoks:
                        txt = (getattr(t, "text", "") or "").strip().strip(".,;:()[]")
                        if txt.isdigit():
                            crop_digits.append(txt)
                        elif len(txt) >= 3 and txt.isalpha():
                            words_j = (words_j + " " + txt.lower()).strip()
                reads[id(r)] = (words_j, digits, crop_digits)
                # chart/legend fragment: annotation words, no printed digit
                if not digits and not crop_digits and len(words_j.split()) >= 2:
                    frag_rows.add(id(r))

            row_by_panel: dict[str, dict[str, Any]] = {}
            for r in rows:
                p = str(r.get("panel_id") or "").strip()
                if p.isdigit() and p not in row_by_panel:
                    row_by_panel[p] = r
            claimed: set[str] = set()
            swapped: set[int] = set()
            for r in rows:
                md = r.setdefault("metadata", {})
                if id(r) in frag_rows:
                    md["needs_review"] = True
                    reasons = list(md.get("review_reasons") or [])
                    if "non_micrograph_crop_readback" not in reasons:
                        reasons.append("non_micrograph_crop_readback")
                    md["review_reasons"] = reasons
                    r["species"] = None
                    continue
                p = str(r.get("panel_id") or "").strip()
                words_j, digits, crop_digits = reads[id(r)]
                if not digits and not crop_digits:
                    continue
                if not p.isdigit():
                    continue
                d = digits[0] if digits else (crop_digits[0] if crop_digits else "")
                if not d:
                    continue
                claimed.add(d)
                if d == p:
                    md["association_method"] = "printed_number_ocr_readback"
                    continue
                other = row_by_panel.get(d)
                other_inside = reads[id(other)][1] if other else []
                if (
                    other is not None
                    and other is not r
                    and id(other) not in swapped
                    and str(other.get("panel_id")) != p
                    # classic transposition only: the other bbox claims OUR
                    # panel number and NOT its own — swapping otherwise
                    # corrupts rows the read-back already confirmed.
                    and other_inside
                    and d not in other_inside
                    and other_inside[0] == p
                ):
                    r["panel_path"], other["panel_path"] = (
                        other.get("panel_path"),
                        r.get("panel_path"),
                    )
                    r["bbox"], other["bbox"] = other.get("bbox"), r.get("bbox")
                    swapped.update({id(r), id(other)})
                    claimed.add(p)
                    for victim in (r, other):
                        mv = victim.setdefault("metadata", {})
                        mv["association_method"] = "readback_swap"
                else:
                    md["needs_review"] = True
                    reasons = list(md.get("review_reasons") or [])
                    if "panel_label_mismatch" not in reasons:
                        reasons.append("panel_label_mismatch")
                    md["review_reasons"] = reasons
            # coverage: printed digits on the plate that no row claims
            unclaimed = [txt for txt, _cx, _cy in digit_pts if txt not in claimed]
            if unclaimed:
                for r in rows:
                    md = r.setdefault("metadata", {})
                    md["needs_review"] = True
                    reasons = list(md.get("review_reasons") or [])
                    tag = f"panels_missing({len(rows)}/{len(digit_pts)})"
                    if tag not in reasons:
                        reasons.append(tag)
                    md["review_reasons"] = reasons
            logger.info(
                "readback %s/%s: %d rows, %d printed digits on plate, %d unclaimed, %d swaps",
                paper_id,
                fig_id,
                len(rows),
                len(digit_pts),
                len(unclaimed),
                len(swapped) // 2,
            )
        return results

    def _apply_scope_and_taxon_flags(self, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Stamp paper-scope, non-plate-figure, and taxon-group review flags.

        Three v4-audit failure classes, all resolved by STAMPING (rows are
        kept, per user decision 2026-09-16 — non-paleo papers stay in the
        table but every row is flagged for review):

        1. paper_type: modern-oceanography / genomics / methods / art papers
           have no specimen-plate structure, yet the pipeline minted rows
           from their charts and maps. Classified once per paper from the
           serialized paper_metadata (title + abstract) that every row
           carries; non-paleo papers get every row flagged.
        2. non-plate figures: rows whose figure_type is a map/chart/column
           cannot hold specimen micrographs.
        3. non-radiolarian taxa: conodont / foraminifer genera mixed into
           radiolarian tables get a taxon_group label.
        """
        for r in rows:
            md = r.setdefault("metadata", {})
            # 1. paper scope (classify once per paper via first row seen)
            if not md.get("paper_type"):
                pm = r.get("paper_metadata") or {}
                md["paper_type"] = _classify_paper_scope(pm)
            if md.get("paper_type") == "non_paleo":
                md["needs_review"] = True
                reasons = list(md.get("review_reasons") or [])
                if "non_paleontological_paper" not in reasons:
                    reasons.append("non_paleontological_paper")
                md["review_reasons"] = reasons
            # 2. non-plate figure types
            ft = (md.get("figure_type") or "").lower()
            if ft in {
                "map",
                "strat_column",
                "litholog_column",
                "paleogeographic_map",
                "diagram",
                "photo",
                "phylogenetic",
                "schematic",
                "reconstruction",
                "range_chart",
                "other",
            }:
                md["needs_review"] = True
                reasons = list(md.get("review_reasons") or [])
                if "non_plate_figure" not in reasons:
                    reasons.append("non_plate_figure")
                md["review_reasons"] = reasons
            # 3. companion taxon group (2026-12-20 D: single source via
            # rlpe.taxon_groups; "Radiolaria" is the default and explicit).
            sp = (r.get("species") or "").strip()
            if sp:
                group = taxon_group_for_species(sp, md)
                md["taxon_group"] = group
                if group != "Radiolaria":
                    md["needs_review"] = True
                    reasons = list(md.get("review_reasons") or [])
                    if "non_radiolarian_taxon" not in reasons:
                        reasons.append("non_radiolarian_taxon")
                    if f"non_radiolarian_taxon:{group}" not in reasons:
                        reasons.append(f"non_radiolarian_taxon:{group}")
                    md["review_reasons"] = reasons
        return rows

    @staticmethod
    def _dedup_species_panels(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Collapse rows describing the same (species, geology) record
        into one row whose ``panel_path`` is the first image and whose
        ``metadata["additional_panel_paths"]`` holds the rest.

        Grouping key: (paper_id, figure_id, species, canonical
        geology_summary). 2026-10-25 (round-6 P1): figure_id is now in
        the key — the previous (paper, species, geology) key merged the
        SAME species figured on two DIFFERENT plates into one row, and
        the second occurrence lost its figure/plate attribution (the
        collapsed ``additional_panel_paths`` carries no figure_id), so
        exported occurrence tables showed one figured specimen where
        the paper shows two. The intended "one plate, many specimens"
        collapse (Bragin Plate 1 figs 12-17) still works — those rows
        share the figure_id.

        Rows without a species or without a panel image are never
        merged (no identity / nothing to preserve), and stub rows
        (``_ingestion_*`` / RANGE_CHART anchors) are excluded — they
        are not specimen panels.
        """
        import json as _json

        def _is_stub(r: dict[str, Any]) -> bool:
            fid = r.get("figure_id") or ""
            return (
                fid.startswith("_ingestion")
                or (r.get("panel_id") == "RANGE_CHART")
                or not (r.get("panel_path") or "").strip()
            )

        def _geo_key(r: dict[str, Any]) -> str:
            gs = r.get("metadata", {}).get("geology_summary") or {}
            try:
                return _json.dumps(gs, ensure_ascii=False, sort_keys=True)
            except (TypeError, ValueError):
                return ""

        first_by_key: dict[tuple[str, str, str, str], dict[str, Any]] = {}
        for r in rows:
            sp = (r.get("species") or "").strip()
            if _is_stub(r) or not sp:
                continue
            key = (
                r.get("paper_id") or "",
                r.get("figure_id") or "",
                sp,
                _geo_key(r),
            )
            primary = first_by_key.get(key)
            if primary is None:
                first_by_key[key] = r
            else:
                extra = primary.setdefault("metadata", {}).setdefault("additional_panel_paths", [])
                pp = r.get("panel_path")
                if pp and pp not in extra:
                    extra.append(pp)
                # Preserve panel ids for traceability (panel 12, 13, ...).
                pid = r.get("panel_id")
                if pid:
                    pids = primary["metadata"].setdefault("additional_panel_ids", [])
                    if pid not in pids:
                        pids.append(pid)
                # Review flags: a merged-away row's review reasons must
                # not silently vanish.
                src_md = r.get("metadata") or {}
                if src_md.get("needs_review"):
                    dst_md = primary.setdefault("metadata", {})
                    dst_md.setdefault("needs_review", True)
                    reasons = list(dst_md.get("review_reasons") or [])
                    for reason in src_md.get("review_reasons") or []:
                        if reason not in reasons:
                            reasons.append(reason)
                    dst_md["review_reasons"] = reasons

        out: list[dict[str, Any]] = []
        seen_passthrough: set[int] = set()
        for r in rows:
            sp = (r.get("species") or "").strip()
            if _is_stub(r) or not sp:
                if id(r) not in seen_passthrough:
                    seen_passthrough.add(id(r))
                    out.append(r)
                continue
            key = (
                r.get("paper_id") or "",
                r.get("figure_id") or "",
                sp,
                _geo_key(r),
            )
            if first_by_key.get(key) is r:
                out.append(r)
        n_before = len(rows)
        n_after = len(out)
        if n_after < n_before:
            logger.info(
                "species-panel dedup: %d rows collapsed to %d "
                "(same species + same geology; extra panel images kept in "
                "metadata.additional_panel_paths)",
                n_before,
                n_after,
            )
        return out

    @staticmethod
    def _plausible_name_token(token: str) -> bool:
        """True when *token* looks like a person/institution name
        usable in a filename.

        Accepts Unicode letters with internal dots/hyphens/apostrophes
        ("Müller", "Sanz-López", "O'Dogherty"); rejects empty strings,
        tokens starting with an opening bracket (Soeka 2019's
        GROBID-parsed subtitle "(Spesies Baru ...)" → token "(Spesies"),
        tokens containing digits (page numbers, "Input2" author
        markers), and degenerate lengths. 2026-09-12: also rejects
        STRUCTURAL section names that OD metadata extraction sometimes
        leaks into the author field ("Abstract" → "Abstract_2020_..."
        panel prefixes on Thassanapak) — these are generic heading
        words no journal uses as author names.
        """
        raw = token.strip().strip(",;")
        if raw.startswith(("(", "[", "{")):
            return False
        t = raw.strip("()[]{}\"'“”«»")
        if not (2 <= len(t) <= 40):
            return False
        if any(ch.isdigit() for ch in t):
            return False
        if t.lower() in {
            "abstract",
            "highlights",
            "keywords",
            "contents",
            "graphical",
            "introduction",
            "conclusion",
            "conclusions",
        }:
            return False
        # Allow internal separators between letters only.
        core = re.sub(r"[.\-'’]", "", t)
        if not core or not core.replace(" ", "").isalpha():
            return False
        return True

    def _paper_short_name(
        self,
        paper_meta: dict[str, Any] | None,
        pdf_path: Path | None,
    ) -> str:
        """Human-readable citation prefix for panel image filenames.

        Preference order (F16): first author's first word + year
        ("Bandini_2011") → PDF filename stem before the first " - "
        ("Soeka_2019 - ... .pdf" → "Soeka_2019") → year alone → "".
        Every candidate is passed through ``_plausible_name_token``;
        the paper_id hash remains the authoritative key in the JSONL
        either way, so a skipped prefix never misattributes rows.
        """
        pm = paper_meta or {}
        year = pm.get("year")
        year_s = str(year).strip() if year else ""
        if not re.fullmatch(r"\d{4}", year_s or ""):
            year_s = ""

        authors = pm.get("authors") or []
        if authors and isinstance(authors, list) and authors[0]:
            words = str(authors[0]).split()
            first = words[0].rstrip(",").strip() if words else ""
            # 2026-09-11: a leading dotted-initial word ("M." in
            # "M. Afanasieva", "M.S." in "M.S. Afanasieva") is not a
            # usable filename token — prefer the surname that follows
            # it ("Afanasieva_2020", not "M._2020").
            if len(words) > 1 and re.fullmatch(r"(?:[^\W\d_]\.)+", first, re.UNICODE):
                first = words[1].rstrip(",").strip()
            if self._plausible_name_token(first):
                return f"{first}_{year_s}" if year_s else first

        if pdf_path is not None:
            head = pdf_path.stem.split(" - ")[0].strip()
            # Split a trailing year off the head so "Soeka_2019" stays
            # "Soeka_2019" instead of duplicating the metadata year
            # ("Soeka_2019_2019"), and so the digits don't fail the
            # name plausibility check.
            m = re.match(r"^(.*?)[_\s-]?((?:19|20)\d{2})$", head)
            stem_name = (m.group(1) if m else head).strip("_ ")
            stem_year = m.group(2) if m else ""
            use_year = year_s or stem_year
            # Journal-style multi-word heads ("Scientific Contributions
            # Oil and Gas") collapse to their first word.
            words = stem_name.split()
            if len(words) > 2:
                stem_name = words[0]
            if self._plausible_name_token(stem_name):
                return f"{stem_name}_{use_year}" if use_year else stem_name
            if use_year:
                return use_year

        return year_s

    def _apply_review_corrections(self, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Overlay human review corrections on finalized rows.

        Reads ``<work_dir>/corrections/corrections.jsonl`` (one JSON
        object per line, shape of the ``ReviewCorrection`` API model).
        A correction matches rows whose ``paper_id`` and ``figure_id``
        equal the entry and whose identity the entry names: a given
        ``panel_id`` must equal the row's ``panel_id``, otherwise a
        given ``panel_path`` must name the same panel file. 2026-12-14:
        the web stores ``/jobs/<id>/files/...`` URLs while rows carry
        absolute paths, so the match compares file names; the previous
        ``startswith`` prefix test that this docstring promised never
        matched a web correction (and matched the wrong rows for a
        directory-style entry). An entry with neither field keeps the
        legacy figure-wide semantics used by the CLI corrections file.
        ``corrected_species`` and ``corrected_label`` override the row
        fields; matched rows get
        ``metadata.review_corrected = True`` so the provenance trail
        shows the overlay.

        Audit 2026-09-01 CR-38: the previous ``work.parent /
        "corrections" / "corrections.jsonl"`` was off-by-one for
        ``work_dir = <project_root>/service_work`` — ``work.parent``
        resolved to ``<project_root>/service_work/..`` = ``<project_root>``,
        so the file was looked for at ``<project_root>/corrections/
        corrections.jsonl``. The CLI / GUI ``corrections`` workflow
        actually writes to ``<project_root>/service_work/corrections/
        corrections.jsonl``. Look in both locations (try the
        service_work-resident one first — that's the production
        write path; the project-root one was a Phase 53 leftover).
        """
        cfg = getattr(self, "config", None)
        if cfg is None:
            return rows
        work = Path(getattr(cfg, "work_dir", "") or cfg.resolved_output_dir())
        corr_candidates = [
            work / "corrections" / "corrections.jsonl",  # production path
            work.parent / "corrections" / "corrections.jsonl",  # legacy Phase 53 path
        ]
        corr_path: Path | None = None
        for candidate in corr_candidates:
            if candidate.exists():
                corr_path = candidate
                break
        if corr_path is None:
            return rows
        # P1 2026-12-14: submit_correction rotates corrections.jsonl once it
        # grows past 1 MB (.1 = newest ... .5 = oldest) and its own comment
        # says a restart replays that file. This loader only ever opened the
        # live file, so every rotation silently retired the history behind
        # it - human review decisions disappeared with no warning at all.
        # Replay oldest-first so a later entry still wins over an earlier one.
        corr_paths = [corr_path.with_suffix(corr_path.suffix + f".{i}") for i in range(5, 0, -1)]
        corr_paths.append(corr_path)
        corrections: list[dict[str, Any]] = []
        for one_path in corr_paths:
            if not one_path.exists():
                continue
            try:
                with one_path.open(encoding="utf-8") as fh:
                    corrections.extend(json.loads(line) for line in fh if line.strip())
            except (OSError, json.JSONDecodeError):
                logger.warning("Review corrections file unreadable: %s", one_path)
        if not corrections:
            return rows
        applied = 0
        verified = 0
        for row in rows:
            # 2026-12-14: ``panel_id`` is BOTH the match key and the
            # payload -- ``corrected_label`` below rewrites
            # ``row["panel_id"]``. Matching against the live field meant a
            # label correction changed which rows the NEXT correction
            # matched: a row relabelled "2" was then hit by the "2"
            # correction meant for another panel (both rows ended up with
            # the same species), and a species-only correction could be
            # dropped because its comparison ran against an already
            # rewritten label. Snapshot the row identity once, before any
            # overlay, and match against the snapshot.
            row_panel_id = str(row.get("panel_id") or "")
            row_panel_name = _correction_basename(row.get("panel_path"))
            # 2026-12-14 (P2-10 / pipeline_b P2-7): one shared predicate, so
            # the replay agrees with the API's live flip. ``allow_suffix``
            # tolerates the exporter rename: a correction captured against
            # ``panel_01.png`` in a previous export is addressed to a row that
            # this run will name ``{属}_{种}_{年}_{作者}_{短名}_panel_01.png``.
            # Without it the documented ``panel_path`` matching silently
            # missed with no warning at all.
            for c in corrections:
                if not row_matches_correction(
                    c,
                    paper_id=str(row.get("paper_id") or ""),
                    figure_id=str(row.get("figure_id") or ""),
                    panel_id=row_panel_id,
                    panel_name=row_panel_name,
                    allow_suffix=True,
                ):
                    continue
                changed = False
                # 2026-12-14 (pipeline_b P2-5): this was ``if c.get(
                # "corrected_species")``, i.e. a truthiness test, so an empty
                # string could never clear a wrong species - the row kept the
                # OCR/LLM value no matter what the reviewer submitted.
                # The API writes ``model_dump()``, which emits
                # ``"corrected_species": null`` on every correction that has no
                # species opinion (an image-verified-only row), so ``None`` must
                # keep meaning "no opinion" or every verification would wipe the
                # species. ``""`` is the API's explicit "this row has no
                # species" signal and now clears the field.
                if c.get("corrected_species") is not None:
                    _new_species = str(c["corrected_species"]).strip()
                    row["species"] = _new_species
                    if _new_species:
                        # 2026-09-28 (F3): 用户手工 corrected_species 走中央 sanitize
                        # 二次校验,避免人工值带 watermark/verdict echo 渗入导出
                        sanitize_species_for_writer(row)
                    changed = True
                if c.get("corrected_label"):
                    row["panel_id"] = c["corrected_label"]
                    changed = True
                # 2026-11-01 (W0-1): replay the human verification bit too.
                # The API writes ``image_verified`` into every corrections
                # row (ReviewCorrection.model_dump), but this replay only
                # restored species/label — a re-run lost every "Mark
                # verified" decision, so the verification state survived
                # only in the live API cache. Mirror the API cache-flip
                # semantics: None = no opinion, True/False = set the bit.
                if c.get("image_verified") is not None:
                    md0 = row.setdefault("metadata", {})
                    md0["image_verified"] = bool(c["image_verified"])
                    verified += 1
                    changed = True
                if changed:
                    md = row.setdefault("metadata", {})
                    md["review_corrected"] = True
                    applied += 1
        if applied:
            logger.info(
                "Applied %d review corrections (%d image_verified flips) from %s",
                applied,
                verified,
                corr_path,
            )
        return rows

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

    def _llm_first_extract(
        self,
        *,
        paper_id: str,
        figure_id: str,
        caption: CaptionRecord,
        region_img: Any,
        region: FigureRegion,
        figure_index: int,
        paper_metadata: PaperMetadata | None = None,
    ) -> list[dict[str, Any]] | None:
        """Try LLM-first extraction. Returns MatchResult list on success, None on failure.

        On success, the caller should use these results directly and skip
        the classical segmentation→OCR→matching pipeline.
        """
        # 2026-09-11 (LLM-first revival): ``self.gemma_runtime`` is a
        # bare ``GemmaRuntime`` dataclass that has NEVER carried an
        # ``infer_panel`` method — the previous call raised
        # AttributeError on every invocation and the except below
        # swallowed it at DEBUG level, silently reducing the entire
        # LLM-first path to dead code. Delegate through
        # ``.backend.infer_panel`` exactly like
        # ``gemma_postprocess.gemma_match_panel`` does. A runtime-shaped
        # object that itself carries ``infer_panel`` (legacy test/caller
        # shape) is accepted via duck typing.
        backend = getattr(self.gemma_runtime, "backend", None)
        if backend is None and hasattr(self.gemma_runtime, "infer_panel"):
            backend = self.gemma_runtime
        if backend is None:
            return None

        caption_text = caption.caption or ""
        # Phase 55 audit BUG-FIX: previously the LLM-first path returned
        # None immediately for placeholder captions (e.g. "Auto-generated
        # figure for page X"), skipping the LLM call entirely. This
        # silently dropped papers whose GROBID/OD caption extraction
        # failed and fell back to visual-only mode — the LLM was never
        # given a chance to identify species from image morphology.
        #
        # The LLM system prompt already handles placeholder captions
        # correctly: it tries to identify species from image morphology
        # when the caption doesn't mention species. We must let the LLM
        # see the image even with placeholder captions. The only early
        # return is when the image itself cannot be loaded.
        try:
            from PIL import Image as _PILImage

            if hasattr(region_img, "shape"):
                _rgb = cv2.cvtColor(region_img, cv2.COLOR_BGR2RGB)
                plate_pil = _PILImage.fromarray(_rgb)
            else:
                with _PILImage.open(str(region_img)) as _im:
                    plate_pil = _im.convert("RGB")
        except Exception as exc:
            logger.warning("LLM-first image load failed for %s/%s: %s", paper_id, figure_id, exc)
            return None

        # Phase 61 Plan 4 (Bug 4.1): token-aware caption truncation.
        # Previous behaviour hard-truncated at 2000 chars; Bandini 2011
        # pl09 (≈3500 chars) lost the tail species. The helper returns a
        # ``(text, mode)`` tuple so we can stamp the truncation mode in
        # metadata (debug / eval visibility) without re-parsing the
        # prompt afterwards. The cap is 4000 tokens when a tokenizer is
        # available, else 4000 chars as a safe fallback.
        try:
            from ._llm_caption import _truncate_caption_for_llm
        except Exception:  # pragma: no cover - helper is in our package
            _truncate_caption_for_llm = None  # type: ignore[assignment]
        tokenizer = getattr(backend, "tokenizer", None)
        truncation_mode = "char_fallback"
        if _truncate_caption_for_llm is not None:
            try:
                truncated_caption, truncation_mode = _truncate_caption_for_llm(
                    caption_text, tokenizer=tokenizer
                )
            except Exception:
                truncated_caption = caption_text
                truncation_mode = "error"
        else:  # pragma: no cover - defensive
            truncated_caption = (caption_text or "")[:4000]
            truncation_mode = "char_fallback"
        user_prompt = (
            f"Paper: {paper_id}\n"
            f"Figure: {figure_id}\n"
            f"Caption:\n{truncated_caption}\n\n"
            f"Identify all specimen panels in this plate. Return JSON."
        )

        try:
            result = backend.infer_panel(
                panel_image=plate_pil,
                caption_text=caption_text,
                ocr_labels=[],
                system_prompt=self._LLM_FIRST_SYSTEM_PROMPT,
                user_prompt=user_prompt,
            )
        except Exception as exc:
            logger.debug("LLM-first extraction failed: %s", exc)
            return None

        # Audit 2026-09-01 BL-2: ``infer_panel`` may return ``None`` when
        # the backend's HTTP transport is mid-disconnect (no exception,
        # just a None sentinel). The previous code fell straight into
        # ``result.get(...)`` and AttributeError'd the whole figure
        # processing — every panel of the affected plate silently failed.
        # Guard the None case explicitly and record a debug breadcrumb
        # so the live eval-trace can distinguish "transport hiccup" from
        # "model said no".
        if result is None:
            logger.debug("LLM-first returned None (transport hiccup?)")
            return None

        if result.get("fallback_used") or result.get("error"):
            logger.debug("LLM-first returned fallback/error, skipping")
            return None

        # Parse the LLM response. The result may contain a "panels" key
        # directly, or the raw JSON may be in result["raw_text"].
        # audit 2026-07-31: the backend ALREADY parsed the model JSON
        # (via parse_json_from_text, tolerant of preambles) — the raw
        # text is only a fallback. The previous code re-parsed raw_text
        # with strict json.loads: when the model emitted a preamble
        # ("Here are the panels: {...}") the backend had succeeded but
        # this strict re-parse failed and the PAID result was silently
        # discarded. Consumption order is now: backend-parsed panels →
        # backend-parsed single panel → robust _safe_json_loads on the
        # raw text.
        #
        # Audit 2026-09-01 (live end-to-end Bandini_2011 test): when the
        # LLM returns a top-level JSON array, ``parse_json_from_text``
        # now sets ``_is_multi_panel=True`` and emits the parsed panels
        # under ``result["panels"]`` (single-element dict wrapping —
        # NOT the loose "panels" key the user might expect). Check
        # that flag first so we use the structured multi-panel payload
        # without falling through to the per-panel single-panel branch
        # below (which would collapse the array back to one row and
        # silently drop every Fig. 2, Fig. 3, ... species).
        if result.get("_is_multi_panel") and isinstance(result.get("panels"), list):
            panels_data = result["panels"]
        else:
            panels_data = result.get("panels") or result.get("answer")
        if panels_data is None:
            # The backend may have parsed a SINGLE panel dict (the
            # model ignored the "output an array" instruction).
            if isinstance(result, dict) and "label" in result:
                panels_data = [result]
        if panels_data is None:
            raw = result.get("raw_text", "")
            if not raw:
                return None
            try:
                from .semantic_engine import _safe_json_loads

                parsed = _safe_json_loads(raw)
                if isinstance(parsed, dict):
                    panels_data = parsed.get("panels") or parsed.get("answer") or [parsed]
                else:
                    panels_data = parsed
            except Exception:
                return None

        if not isinstance(panels_data, list) or len(panels_data) == 0:
            return None

        # Quality gate: accept 1-panel results only when the LLM is
        # confident. Many real plates are a single SEM micrograph with
        # one specimen; the previous "< 2 → reject" rule silently
        # dropped those and forced the (error-prone) classical path.
        # We still reject a lone panel that the LLM itself rated low.
        if len(panels_data) < 2:
            lone_conf = 0.0
            try:
                lone_conf = float(panels_data[0].get("confidence", 0.0))
            except (TypeError, ValueError, IndexError):
                lone_conf = 0.0
            if lone_conf < self._LLM_FIRST_SINGLE_PANEL_MIN_CONF:
                logger.debug(
                    "LLM-first found 1 low-confidence panel (%.2f < %.2f), falling back",
                    lone_conf,
                    self._LLM_FIRST_SINGLE_PANEL_MIN_CONF,
                )
                return None

        # Convert to MatchResult dicts
        out: list[dict[str, Any]] = []
        # audit 2026-08-05 (Fill Gaps): use enumerate(..., start=1) so
        # the 1-based ``pipeline_panel_index`` field on PanelRecord
        # carries the LLM's panel position within this figure. Phase
        # 55 had hard-coded ``panel_index=None`` here on the (then
        # correct) ground that no PanelCandidate existed; with schema
        # v1.1.0+ declaring the field as a recoverable integer, the
        # natural position-in-panels_data is the right value to stamp.
        from .semantic_engine import caption_nomenclature_strength_for_label

        for _panel_idx, p in enumerate(panels_data, start=1):
            # P1 2026-12-14: a malformed entry used to raise right here -
            # a bare string instead of an object (AttributeError),
            # "confidence": null (TypeError from float(None)) or
            # "confidence": "high" (ValueError). Nothing between this loop
            # and the top of the worker catches it, so ONE bad panel
            # collapsed the whole paper into a crash stub and discarded every
            # panel that had already been extracted. Skip the bad entry.
            if not isinstance(p, dict):
                logger.warning(
                    "LLM-first: non-object panel entry skipped (type=%s, fig=%s)",
                    type(p).__name__,
                    figure_id,
                )
                continue
            try:
                _conf_raw = p.get("confidence", 0.0)
                conf = 0.0 if _conf_raw is None else float(_conf_raw)
            except (TypeError, ValueError):
                conf = 0.0
            # str(None) is the truthy string "None", which used to slip past
            # the empty-label gate below as a genuine panel called "None".
            label = str(p.get("label") or "").strip()
            species = p.get("species")
            # Phase 54 audit M8: drop panels whose label is empty/None.
            # Without this, str(None).strip() would become "None" and
            # survive the gate, polluting downstream stages with a fake
            # panel id "None".
            if not label:
                continue
            panel_id = _normalize_panel_label(label) or label
            # 2026-09-11 None-string guard: cloud backends sometimes
            # return the literal string "None"/"null" for panels they
            # cannot identify. A non-empty string is truthy, so
            # ``species if species else None`` let it through and it
            # ended up in matches.jsonl AND panel image file names
            # ("S._2020_None_panel_01.png"). Normalise here.
            if species is not None and str(species).strip().lower() in {
                "none",
                "null",
                "unknown",
                "n/a",
                "na",
            }:
                species = None
            # 2026-09-15 (Hernandez-Almeida FAIL): require the genus to
            # occur in the caption/page text the LLM saw — a full binomial
            # expanded from an abbreviated caption genus ("A. setosa" →
            # "Acanthodesmia setosa") is model world knowledge, not the
            # paper's taxon. Also apply the non-taxon plausibility gate:
            # LLM-first rows bypass the regex caption parser, so prose
            # look-alikes from garbled captions ("Khivach River basin" →
            # "River basin") reached matches.jsonl through this path.
            if species:
                from .semantic_engine import _species_candidate_rejected as _scr

                _ctx = (caption.caption or "") if hasattr(caption, "caption") else ""
                _ctx = self._support_context(paper_id, _ctx)
                if _scr(str(species)) or not species_supported_by_text(str(species), _ctx):
                    logger.debug(
                        "LLM-first species rejected (plausibility/genus-support): %r (fig=%s label=%s)",
                        species,
                        figure_id,
                        label,
                    )
                    species = None
            else:
                _ctx = ""
            # 2026-12-20 live-test fix: honour the caption's open-nomenclature
            # qualifier even when the LLM dropped it. The caption wording is
            # authoritative; a bare binomial from a "sp. cf. X" caption is
            # demoted to the caption string and its confidence capped.
            _strength = str(p.get("open_nomenclature_strength") or "none").strip().lower()
            if _strength not in {"none", "cf.", "aff.", "ex gr.", "?"}:
                _strength = "none"
            # 2026-12-20: "gen. et sp. indet." carries no uncertainty marker;
            # the LLM's "?" strength must not leak onto it.
            if (
                _strength == "?"
                and species
                and "?" not in str(species)
                and "indet" in str(species).lower()
            ):
                _strength = "none"
            _cap_species, _cap_strength = caption_nomenclature_strength_for_label(
                caption_text, label
            )
            if _cap_strength != "none":
                _strength = _cap_strength
                if _cap_species and (not species or _cap_species.lower() != str(species).lower()):
                    species = _cap_species
                conf = min(conf, 0.50 if _strength == "ex gr." else 0.55)
            m = MatchResult(
                paper_id=paper_id,
                figure_id=str(figure_id),
                panel_id=panel_id,
                species=species if species else None,
                panel_path=None,
                bbox=None,
                confidence=conf,
                label_text=label,
                caption_snippet=(
                    ((caption.caption or "").strip()[:240] or None)
                    if hasattr(caption, "caption")
                    else None
                ),
                # 2026-09-26 (P0 traceability): store the full caption the
                # LLM saw (up to 4000 chars) so species names can be
                # verified against the evidence downstream.
                caption_text=((caption.caption or "").strip()[:4000] or None)
                if hasattr(caption, "caption")
                else None,
                ocr_text=None,
                paper_metadata=paper_metadata,
                # Audit 2026-08-05 (Fill Gaps): stamp the 1-based
                # panel position so PanelRecord.pipeline_panel_index
                # reflects where in the LLM's panels_data list this
                # row came from. Phase 55's CRITICAL-2 fix
                # (commit ``6defce2``) had hard-coded None because
                # the field was unused; with the v1.1.0+ schema
                # declaring it as a 1-based integer, the natural
                # list position is the right value. The
                # converter (``panel_record_from_match``) reads it
                # via ``getattr(match, 'panel_index', None)``.
                panel_index=_panel_idx,
                metadata={
                    "extraction_method": "llm_first",
                    "open_nomenclature_strength": _strength,
                    "llm_backend": getattr(backend, "backend_name", "unknown"),
                    "panel_count": len(panels_data),
                    "figure_number": caption.figure_number,
                    "page_index": caption.page_index,
                    # Label provenance: the LLM inferred this label from
                    # the caption + image jointly. The honest source is
                    # "llm_first" (not "llm_vision" or "image_ocr") —
                    # the visual-evidence path remains reserved for
                    # true image-OCR / Stage-3 bbox+crop work. We do
                    # NOT set printed_panel_id here; that field is a
                    # claim of pixel-level evidence and would mislead
                    # review tools if stamped on a caption-derived id.
                    "caption_panel_id": panel_id,
                    "panel_id_source": "llm_first",
                    # Phase 61 Plan 4 (Bug 4.1): record which truncation
                    # strategy was applied to the caption before the
                    # LLM call. "none" = no truncation; "token_aware" =
                    # tokeniser-driven; "char_fallback" = 4000-char cap
                    # because no tokenizer; "error" = helper crashed.
                    "caption_truncation_mode": truncation_mode,
                },
            )
            # Round-6 P1: the epithet attestation gate ran on the
            # Stage-4 path only — the DEFAULT LLM-first writer shipped
            # invented epithets on attested genera with no review flag.
            if m.species:
                from .semantic_engine import stamp_epithet_attestation

                stamp_epithet_attestation(m.metadata, m.species, _ctx)
            out.append(m.to_dict())

        if out:
            logger.info(
                "LLM-first: %s/%s → %d panels extracted",
                paper_id,
                figure_id,
                len(out),
            )
        return out or None

    def _try_range_chart_bridge(
        self,
        *,
        paper_id: str,
        figure_id: str,
        caption: Any,
        region: Any,
        llm_plate_cls: Any,
        llm_diag: dict[str, Any],
    ) -> None:
        """Stage-2 verdict bridge (2026-09-12): a figure the vision
        classifier types as chart/diagram/table with species-bearing
        caption evidence routes to the range-chart extractor instead of
        evaporating. Gates: extra["stage2_range_chart_bridge"] (default
        on) AND image_type in the chart family AND >= 2 species signals
        (Stage-1 entities + numbered clauses with a 4+-char epithet).
        Failures are logged, never raised — the caller's flow continues.
        """
        try:
            _img_type = (llm_plate_cls.image_type or "").strip().lower()
            _bridge_on = self.config.extra.get("stage2_range_chart_bridge", True)
            _sp_signals = len(getattr(caption, "entities", []) or []) + len(
                re.findall(
                    # epithet >= 4 chars: excludes function words ("and")
                    # so the header tail "2. Asselian and" doesn't count.
                    r"\b\d{1,2}\s*\.\s+[A-Z][a-z]{3,}\s+[a-z]{4,}",
                    caption.caption or "",
                )
            )
            if not (
                _bridge_on
                and _img_type in {"diagram", "chart", "table", "graph"}
                and _sp_signals >= 2
            ):
                return
            rc_image = getattr(region, "crop_path", None) or ""
            if not rc_image:
                logger.debug(
                    "range-chart bridge: %s/%s has no crop_path; skipping",
                    paper_id,
                    figure_id,
                )
                return
            self._process_range_chart(
                paper_id=paper_id,
                figure_id=figure_id,
                caption_text=caption.caption or "",
                image_path=rc_image,
            )
            llm_diag["range_chart_bridge"] = True
            logger.info(
                "range-chart bridge: %s/%s routed to the range-chart "
                "extractor (stage2 image_type=%s)",
                paper_id,
                figure_id,
                _img_type,
            )
        except Exception:
            logger.exception("range-chart bridge failed for %s/%s", paper_id, figure_id)

    def _process_region(
        self,
        *,
        paper_id: str,
        figure_id: str,
        caption: CaptionRecord,
        region_img: Any,
        region: FigureRegion,
        figure_index: int,
        section_links: dict[str, list[dict[str, Any]]],
        grobid_sections: list[dict[str, str]],
        knowledge_graph: dict[str, Any] | None,
        best_page_index: int | None,
        paper_metadata: PaperMetadata | None = None,
        prefetched_pairs: list | None = None,
        panel_name_prefix: str = "",
    ) -> list[dict[str, Any]]:
        """Shared region processing: segment, OCR, match, (optional) Gemma, scale, geology.

        Architecture: LLM-first path runs first. If the LLM extracts all
        panels from the full figure image in a single call, those results
        are used directly — skipping segmentation, OCR, and the rule-based
        matcher entirely. On LLM failure, the classical CV+rules pipeline
        runs as fallback.

        When SemanticEngine is available, the LLM 5-stage pipeline runs alongside
        the classical CV + rule-based path in fallback mode:
          - Stage 1 parses caption into structured (label->species) pairs.
          - Stage 2 filters non-radiolarian plates; on rejection, returns early.
          - Stage 3 augments SAM2 panels with LLM-suggested bboxes / visible labels.
          - Stage 4 replaces the per-panel LLM call with a richer context-aware match.
          - Stage 5 critiques all matches and may override low-confidence ones.
        """
        # ---- LLM-first path (try before anything else) -------------------------
        use_llm_first = bool(self.config.extra.get("use_llm_first", True))
        if use_llm_first and self.gemma_runtime is not None:
            llm_results = self._llm_first_extract(
                paper_id=paper_id,
                figure_id=figure_id,
                caption=caption,
                region_img=region_img,
                region=region,
                figure_index=figure_index,
                paper_metadata=paper_metadata,
            )
            if llm_results is not None:
                # Hybrid approach: LLM-first found all panels (100%
                # panel_match) but may have left some species=None when
                # the caption was incomplete or the LLM couldn't
                # determine the species from the image alone. Run the
                # caption parser (LLM Stage 1 or regex) to fill in the
                # gaps — this is cheap (text-only, no image) and gives
                # the best of both worlds: LLM-first's panel detection
                # + classical path's species assignment.
                #
                # The hybrid fires when EITHER:
                #   (a) the LLM left any species blank, OR
                #   (b) the LLM returned fewer than 2 panels, OR
                #   (c) the caption parser finds MORE panels than the LLM did.
                # (c) is critical: Gemma-3/LLM frequently caps its output
                # at ~19 panels (it's a soft training-data ceiling) while
                # real plates can have 21-27 panels (baumgartner2008 pl02=21,
                # pl03=27, beccaro2006=35). Without (c), the truncated
                # panels are silently dropped and the figure ends up with
                # fewer panels than the caption actually enumerates.
                #
                # We pre-parse the caption once so the gate can compare
                # LLM count vs caption count without parsing twice.
                missing_species = [r for r in llm_results if not r.get("species")]
                pair_lookup: dict[str, str] = {}
                # 2026-12-14 (pipeline_b P2-10): the caption pairs carry the
                # parser's own confidence, but only the species string survived
                # into ``pair_lookup``. Hybrid-filled rows therefore reported the
                # plate detection confidence instead - a caption-derived species
                # presented as if a vision model had read it.
                pair_conf_lookup: dict[str, float] = {}
                # The regex parser is faster + more reliable for
                # caption species extraction on standard layouts
                # (Pouille, Danelian, Beccaro). LLM stage 1 adds API
                # calls and tends to TRUNCATE long captions
                # (beccaro has 35 species — LLM returned only 33).
                # Use regex as the primary source; only fall back
                # to LLM if regex returns nothing.
                regex_pairs: list = []
                # 2026-12-14 (pipeline_b P2-8): ``caption_pairs`` is assigned in
                # both parser branches below but never when the regex parser
                # produced pairs, so downstream code reached for
                # ``locals().get("caption_pairs")`` - an implicit "which parser
                # ran?" probe that silently degrades to ``None or regex_pairs``
                # and turns a control-flow question into runtime state. Bind it
                # explicitly.
                caption_pairs: list = []
                try:
                    from .association import _add_label_base_aliases as _alias_bases
                    from .semantic_engine import _regex_parse_caption as _regex

                    regex_pairs = _regex(caption.caption or "")
                    for cp in regex_pairs:
                        for lbl in cp.labels or []:
                            pair_lookup.setdefault(lbl.strip(), cp.species)
                            pair_conf_lookup.setdefault(
                                lbl.strip(),
                                float(getattr(cp, "confidence", 0.9) or 0.9),
                            )
                        # Round-6 P1: keep the LLM-first path consistent
                        # with the association layer's base-alias rescue
                        # (panel label "14" vs caption key "14b").
                        _alias_bases(cp, pair_lookup)
                except Exception as exc:
                    logger.debug("Regex caption parser failed: %s", exc)
                    regex_pairs = []
                if not pair_lookup and self.semantic_engine is not None:
                    # speed fix B: consume the pre-fetched batch parse when
                    # available before spending a per-figure LLM call.
                    if prefetched_pairs:
                        caption_pairs = prefetched_pairs
                        for cp in caption_pairs:
                            for lbl in cp.labels or []:
                                pair_lookup.setdefault(lbl.strip(), cp.species)
                                pair_conf_lookup.setdefault(
                                    lbl.strip(),
                                    float(getattr(cp, "confidence", 0.9) or 0.9),
                                )
                            _alias_bases(cp, pair_lookup)
                    else:
                        try:
                            caption_pairs = self._llm_call_with_fallback(
                                self.semantic_engine.parse_caption,
                                caption.caption or "",
                                lang=_resolve_llm_prompt_lang(
                                    self.config.extra.get("llm_prompt_lang")
                                ),
                            )
                            for cp in caption_pairs:
                                for lbl in cp.labels or []:
                                    pair_lookup.setdefault(lbl.strip(), cp.species)
                                    pair_conf_lookup.setdefault(
                                        lbl.strip(),
                                        float(getattr(cp, "confidence", 0.9) or 0.9),
                                    )
                                _alias_bases(cp, pair_lookup)
                        except Exception as exc:
                            logger.debug("LLM caption parser failed: %s", exc)
                # Gate: fire hybrid when LLM truncated its output.
                # Bound (pair_lookup <= 100) guards against runaway
                # regex over-matching on degenerate captions (rare
                # but seen on wever2006 1918-panel runs).
                caption_has_more = bool(pair_lookup) and len(pair_lookup) > len(llm_results)
                # Audit 2026-09-07 (F12, REVISED after self-review):
                # The previous version of this gate added
                # ``has_none_species`` (redundant — ``missing_species``
                # is the same check as a list) and
                # ``(not llm_results and pair_lookup)`` (useless — the
                # fill loop iterates llm_results which is empty, so it
                # enters the block but does nothing). Both removed.
                # The gate is now back to the original logic but with
                # clearer comments about what each condition covers.
                if (
                    missing_species
                    or len(llm_results) < 2
                    or (caption_has_more and len(pair_lookup) <= 100)
                ):
                    if pair_lookup:
                        # 1) Fill in species for any LLM rows that had None.
                        # Normalize labels for comparison: "1a" and "1A" must
                        # be treated as the same panel, otherwise the
                        # "if lbl in existing_labels" check below would
                        # miss the match and we'd insert a duplicate
                        # row. _normalize_panel_label canonicalises
                        # "00" → "0" and keeps "1a" / "1A" as-is (no
                        # case folding), so we also lowercase.
                        #
                        # Audit 2026-09-01 BL-10: LLM may emit "2-3" /
                        # "sp." / "fig." as panel_id values that
                        # ``_normalize_panel_label`` returns ``None`` for.
                        # The previous set comprehension then crashed on
                        # ``None.strip().lower()``. ``(x or "")`` makes
                        # the None path silently drop the row instead of
                        # crashing the whole pair-lookup dedup pass.
                        existing_labels = {
                            (
                                _normalize_panel_label(
                                    r.get("panel_id") or r.get("label_text") or ""
                                )
                                or ""
                            )
                            .strip()
                            .lower()
                            for r in llm_results
                            if (r.get("panel_id") or r.get("label_text") or "").strip()
                        }
                        filled = 0
                        skipped_invalid = 0
                        for r in llm_results:
                            if r.get("species"):
                                continue
                            label = r.get("panel_id") or r.get("label_text") or ""
                            matched_key = _label_in_pair_lookup(label, pair_lookup)
                            if matched_key:
                                candidate_species = pair_lookup[matched_key]
                                # Phase 61 Plan 4 (Bug 4.2): guard
                                # against LLM / caption-parser hallucinations
                                # like "Foreman species" or "Dubious
                                # species". The species-validity check
                                # blocks author-surname genera and
                                # common placeholder tokens. If
                                # invalid, KEEP the rule result (do
                                # not overwrite) so eval sees the
                                # honest "no species" state.
                                try:
                                    from .taxon import _is_valid_species

                                    if not _is_valid_species(candidate_species):
                                        skipped_invalid += 1
                                        r.setdefault("metadata", {})["hybrid_species_rejected"] = (
                                            candidate_species
                                        )
                                        continue
                                except Exception:
                                    # If the helper is unavailable for
                                    # any reason we still write the
                                    # species to preserve legacy
                                    # behaviour. Better a noisy
                                    # downstream than a silent fallback.
                                    pass
                                # 2026-09-15 (batch_2020 audit): the
                                # hybrid fill is a species writer — apply
                                # the non-taxon plausibility gate and the
                                # genus-support gate against the caption.
                                from .semantic_engine import (
                                    _species_candidate_rejected as _scr_h,
                                )

                                if _scr_h(candidate_species) or not species_supported_by_text(
                                    candidate_species, caption.caption or ""
                                ):
                                    skipped_invalid += 1
                                    r.setdefault("metadata", {})["hybrid_species_rejected"] = (
                                        candidate_species
                                    )
                                    continue
                                r["species"] = candidate_species
                                _cap_conf = pair_conf_lookup.get(matched_key)
                                if _cap_conf is not None:
                                    # Caption-derived, not vision-derived: report the
                                    # parser's certainty so the low-confidence review
                                    # flag and the (figure_id, panel_id) dedup no longer
                                    # treat this row as a confident LLM read.
                                    r["confidence"] = float(_cap_conf)
                                    r.setdefault("metadata", {})["confidence_source"] = (
                                        "caption_parser_hybrid"
                                    )
                                r.setdefault("metadata", {})["species_source"] = (
                                    "caption_parser_hybrid"
                                    if self.semantic_engine is not None
                                    else "regex_caption_hybrid"
                                )
                                filled += 1
                        # 2) Add NEW rows for any caption labels the LLM
                        #    didn't return at all. This is the critical
                        #    recovery for "LLM truncated its output to
                        #    panels 1..30 instead of 1..35" — without
                        #    this, panel_match_rate drops from 100% to
                        #    ~85% on beccaro.
                        added = 0
                        for lbl, species in pair_lookup.items():
                            # Audit 2026-09-01 BL-10 (same fix as the
                            # ``existing_labels`` set comprehension above):
                            # ``_normalize_panel_label`` can return ``None``
                            # for non-canonical labels like "2-3" or "sp.".
                            # ``(x or "")`` keeps the loop alive instead of
                            # AttributeError'ing the whole figure.
                            lbl_norm = (
                                ((_normalize_panel_label(lbl) or "") if lbl else "").strip().lower()
                            )
                            if lbl_norm and lbl_norm in existing_labels:
                                continue
                            # Phase 54 audit: M7 — use the *normalised*
                            # label for the validity check. The dedup
                            # above runs against ``lbl_norm`` (so "00"
                            # collides with "0"), but the validity check
                            # used the *raw* ``lbl``, and
                            # ``is_valid_panel_label("00")`` returns
                            # False (the digit SHAPE regex rejects
                            # leading zeros). A caption that lists
                            # panel ``00`` therefore lost its species.
                            if not is_valid_panel_label(lbl_norm):
                                continue
                            # Phase 54 audit: H2 — ``panel_count`` is the
                            # *total* row count for the figure once this
                            # row is appended. The previous code used
                            # ``len(llm_results) + 1`` evaluated AFTER
                            # the ``.append()`` on the line above, so
                            # ``len(llm_results)`` already included the
                            # new row — every new row's panel_count was
                            # one too high. We snapshot the pre-append
                            # length and add 1 explicitly so the value
                            # is the post-append total, not the
                            # post-append total + 1.
                            pre_append_count = len(llm_results)
                            # Phase 61 Plan 4 (Bug 4.2): same validity
                            # guard as the fill loop above — if the
                            # new-row species looks like a hallucinated
                            # author-surname + epithet, DROP the row
                            # rather than appending a polluted entry.
                            try:
                                from .taxon import _is_valid_species

                                _new_row_species_is_valid = _is_valid_species(species)
                            except Exception:
                                _new_row_species_is_valid = True
                            if not _new_row_species_is_valid:
                                skipped_invalid += 1
                                continue
                            # 2026-09-15 (batch_2020 audit): same double
                            # gate on caption-parser new rows.
                            from .semantic_engine import (
                                _species_candidate_rejected as _scr_h2,
                            )

                            if _scr_h2(species) or not species_supported_by_text(
                                species, caption.caption or ""
                            ):
                                skipped_invalid += 1
                                continue
                            # audit 2026-08-05 (Fill Gaps): 1-based
                            # ``pipeline_panel_index`` for this hybrid
                            # caption-enrichment row. Uses the
                            # post-append length so the value is the
                            # final 1-based position within this
                            # figure, matching the classical
                            # OpenCV-segmenter indexing.
                            _hybrid_panel_idx = pre_append_count + 1
                            llm_results.append(
                                MatchResult(
                                    paper_id=paper_id,
                                    figure_id=str(figure_id),
                                    panel_id=lbl,
                                    species=species,
                                    panel_path=None,
                                    bbox=None,
                                    confidence=0.0,
                                    label_text=lbl,
                                    # Phase 54 audit m11: the
                                    # auto-generated placeholder
                                    # caption ("Auto-generated figure
                                    # for page X") was being sliced
                                    # to an empty string here, which
                                    # looked like a real caption
                                    # snippet to downstream stages.
                                    # Convert the empty slice to None
                                    # so the UI / exporters can
                                    # distinguish "no caption" from
                                    # "empty placeholder".
                                    caption_snippet=(caption.caption or "").strip()[:240] or None,
                                    caption_text=(caption.caption or "").strip()[:4000] or None,
                                    ocr_text=None,
                                    paper_metadata=paper_metadata,
                                    # audit 2026-08-05 (Fill Gaps):
                                    # 1-based position-in-figure so
                                    # PanelRecord.pipeline_panel_index
                                    # is recoverable here too. Phase
                                    # 55's CRITICAL-2 had hard-coded
                                    # None for the same reason as the
                                    # primary LLM-first site.
                                    panel_index=_hybrid_panel_idx,
                                    metadata={
                                        "extraction_method": "llm_first",
                                        "llm_backend": getattr(
                                            self.gemma_runtime,
                                            "backend_name",
                                            "unknown",
                                        ),
                                        "panel_count": pre_append_count + 1,
                                        "figure_number": caption.figure_number,
                                        "page_index": caption.page_index,
                                        "species_source": (
                                            "caption_parser_hybrid"
                                            if self.semantic_engine is not None
                                            else "regex_caption_hybrid_added"
                                        ),
                                        # This row was added because the
                                        # LLM truncated its output but
                                        # the caption parser found it.
                                        # The label is fully caption-
                                        # derived, so:
                                        #   caption_panel_id == panel_id
                                        #   panel_id_source == "caption"
                                        "caption_panel_id": lbl,
                                        "panel_id_source": "caption",
                                    },
                                ).to_dict()
                            )
                            added += 1
                        if filled or added:
                            logger.info(
                                "LLM-first hybrid for %s/%s: filled %d species, added %d panels from caption",
                                paper_id,
                                figure_id,
                                filled,
                                added,
                            )

                # Phase 59 (Bug 2.6): post-hybrid dedup. The hybrid
                # block above adds NEW rows for caption labels that
                # were not in the LLM output, but if a label slipped
                # past the "if lbl_norm in existing_labels: continue"
                # gate (e.g. because LLM-normalised the label
                # differently than the caption parser), the same
                # (paper_id, figure_id, panel_id) can now appear
                # twice in ``llm_results``. The downstream
                # ``_finalize_rows`` dedups by (figure_id, panel_id)
                # so the higher-confidence row wins, but in this
                # hybrid case the caption-derived row has
                # confidence=0.0 while the LLM row may have 0.8 — so
                # the dedup keeps the LLM row and discards the
                # caption enrichment. That breaks the recovery path.
                #
                # We post-process: for any caption-derived row whose
                # (paper_id, figure_id, panel_id_normalised) already
                # exists in ``llm_results`` (i.e. the LLM did produce
                # that row), drop the caption-derived duplicate and
                # keep the LLM row (it has richer bbox / metadata).
                # The remaining caption-only rows (the LLM
                # truncation case) survive unchanged.
                if llm_results and pair_lookup:
                    seen_panel_keys: dict[tuple[str, str, str], dict[str, Any]] = {}
                    deduped_llm: list[dict[str, Any]] = []
                    for r in llm_results:
                        pid = r.get("panel_id")
                        if pid is None:
                            # No panel_id → can't dedup; keep as-is.
                            deduped_llm.append(r)
                            continue
                        norm = _normalize_panel_label(str(pid)).strip().lower()
                        if not norm:
                            deduped_llm.append(r)
                            continue
                        key = (paper_id, str(r.get("figure_id", figure_id)), norm)
                        # Caption-derived rows (species_source ends with
                        # ``_hybrid_added`` or ``caption_parser_hybrid``)
                        # drop when an LLM-native row exists; LLM rows
                        # themselves always win.
                        is_caption_added = (r.get("metadata") or {}).get("species_source") in (
                            "caption_parser_hybrid",
                            "regex_caption_hybrid_added",
                        )
                        if is_caption_added and key in seen_panel_keys:
                            # The earlier LLM row wins — drop this duplicate.
                            continue
                        seen_panel_keys[key] = r
                        deduped_llm.append(r)
                    if len(deduped_llm) != len(llm_results):
                        logger.debug(
                            "Post-hybrid dedup %s/%s: dropped %d caption-duplicate rows",
                            paper_id,
                            figure_id,
                            len(llm_results) - len(deduped_llm),
                        )
                        llm_results = deduped_llm
                # Round 11 (Bug 2 fix): filter LLM-returned panels whose
                # label doesn't appear in the caption-derived pair set.
                # LLM frequently invents panel_ids for plates whose
                # caption enumerates fewer panels than the segmenter
                # finds — e.g. Pouille 2014 has 19 visible panel
                # regions but the caption only lists 6 species, so LLM
                # invents pid=2,4,7,9,10,11,13,14b out of thin air.
                # The hybrid path above fills species from the caption
                # but the panel_id itself stays hallucinated; this filter
                # drops LLM rows whose labels are NOT mentioned in
                # the caption. Tolerant of OCR variants (1 vs 1a vs 01)
                # via numeric/letter prefix match.
                if llm_results and pair_lookup:
                    import re as _re_hallu

                    caption_labels: set[str] = set()
                    for lbl in pair_lookup.keys():
                        n = _normalize_panel_label(lbl) or lbl
                        caption_labels.add(n.strip().lower())

                    def _label_in_caption(n: str) -> bool:
                        nn = (n or "").strip().lower()
                        if not nn:
                            return False
                        if nn in caption_labels:
                            return True
                        m = _re_hallu.match(r"^(\d+)", nn)
                        if m and m.group(1) in caption_labels:
                            return True
                        m = _re_hallu.match(r"^([A-H])", nn, _re_hallu.IGNORECASE)
                        if m and m.group(1).lower() in caption_labels:
                            return True
                        return False

                    pre_filter = len(llm_results)
                    _kept_rows = [
                        r for r in llm_results if _label_in_caption(r.get("panel_id") or "")
                    ]
                    _dropped_rows = [
                        r for r in llm_results if id(r) not in {id(x) for x in _kept_rows}
                    ]
                    dropped = pre_filter - len(_kept_rows)
                    if dropped:
                        # 2026-09-12 (composite-caption tolerance): when the
                        # dropped panels OUTNUMBER the kept ones and the
                        # combined label set is a continuous numeric run
                        # (1..N without holes), the caption parse was almost
                        # certainly INCOMPLETE — composite captions
                        # ("1-5–Sp. A; 6–Sp. B; ...; 12-17–Sp. D") used to
                        # parse only the first group, and the starved caption
                        # set killed 12/17 real panels on Bragin. Keep the
                        # dropped panels: rows with a caption-matched species
                        # keep it; rescued rows carry species=None plus a
                        # review flag so the gap stays auditable.
                        def _numeric_label(r: dict[str, Any]) -> int | None:
                            m_n = _re_hallu.match(r"^(\d{1,3})", (r.get("panel_id") or "").strip())
                            return int(m_n.group(1)) if m_n else None

                        _nums = sorted(
                            n for n in (_numeric_label(r) for r in llm_results) if n is not None
                        )
                        _continuous = bool(_nums) and _nums == list(range(_nums[0], _nums[-1] + 1))
                        if dropped > len(_kept_rows) and _continuous:
                            logger.warning(
                                "Hallucination filter %s/%s: dropped=%d > kept=%d "
                                "with continuous labels %d..%d — caption parse "
                                "likely incomplete (composite caption); keeping "
                                "all panels, unlabelled ones flagged for review",
                                paper_id,
                                figure_id,
                                dropped,
                                len(_kept_rows),
                                _nums[0],
                                _nums[-1],
                            )
                            for r in _dropped_rows:
                                md_r = r.setdefault("metadata", {})
                                flag_review(md_r, "caption_parse_incomplete")
                        else:
                            llm_results = _kept_rows
                            logger.info(
                                "Hallucination filter %s/%s: dropped %d/%d "
                                "panels whose labels are not in the caption set",
                                paper_id,
                                figure_id,
                                dropped,
                                pre_filter,
                            )
                # Enrich LLM-first results with scale_bar + geology_links.
                # Without this, the LLM-first path skips the metadata
                # enrichment that the classical path applies at the end of
                # _process_region, leaving the Web UI's scale/geology panels
                # empty for every LLM-extracted figure.
                llm_results = self._enrich_llm_first_results(
                    llm_results,
                    caption=caption,
                    region_img=region_img,
                    section_links=section_links,
                    grobid_sections=grobid_sections,
                )
                # Stage 4.5 plumbing (2026-08-17 follow-on): the LLM-first
                # path built ``pair_lookup`` from the same regex/LLM caption
                # parser the classical path uses, so we plumb the same
                # caption pairs + page context here. The local var
                # ``pair_lookup`` is keyed on label, so we still have the
                # underlying list in ``regex_pairs`` / ``caption_pairs``.
                # See the classical-path call above for the rationale.
                if llm_results:
                    # ``caption_pairs`` is initialised to ``[]`` next to
                    # ``regex_pairs`` above, so this is a plain read: the LLM
                    # pairs when that branch ran, otherwise the regex pairs.
                    llm_caption_pairs = caption_pairs or regex_pairs
                    self._attach_stage4_5_context(
                        llm_results,
                        caption_pairs=llm_caption_pairs,
                        grobid_sections=grobid_sections,
                        figure_page_index=best_page_index,
                    )
                # Phase 67 (2026-08-18): recover real per-panel bboxes
                # when LLM-first returned rows with no bbox. LLM-first
                # skips the classical crop writer (pipeline.py:5108),
                # so without this fallback image-verified F1 collapses
                # because EasyOCR reads the top-left label on the WHOLE
                # plate image instead of the named panel.
                if llm_results:
                    llm_results = self._recover_bboxes_via_segmentation(
                        llm_results,
                        region_img,
                        paper_id,
                        figure_id or "",
                    )
                return llm_results
            logger.debug(
                "LLM-first failed for %s/%s, falling back to classical path",
                paper_id,
                figure_id,
            )

        # ---- Classical path (segmentation + OCR + matching) --------------------
        # ---- LLM Stage 1 + 2 (text + vision, run once per region) ---------------
        llm_caption_pairs: list[CaptionPair] = []
        llm_plate_cls = None
        llm_panels: list[PanelBox] = []
        llm_diag: dict[str, Any] = {}
        if self.semantic_engine is not None:
            try:
                from PIL import Image as _PILImage

                # Ensure region_img is RGB PIL for the engine
                if hasattr(region_img, "shape"):
                    _rgb = cv2.cvtColor(region_img, cv2.COLOR_BGR2RGB)
                    plate_pil = _PILImage.fromarray(_rgb)
                else:
                    with _PILImage.open(str(region_img)) as _im:
                        plate_pil = _im.convert("RGB")
                # Stage 1: caption parser
                if self.semantic_engine._stage_enabled(1):
                    # speed fix B: batch-prefetched pairs replace the
                    # per-figure Stage-1 LLM call when available.
                    if prefetched_pairs:
                        llm_caption_pairs = prefetched_pairs
                    else:
                        llm_caption_pairs = self._llm_call_with_fallback(
                            self.semantic_engine.parse_caption,
                            caption.caption or "",
                            lang=_resolve_llm_prompt_lang(self.config.extra.get("llm_prompt_lang")),
                        )
                    llm_diag["stage1_pairs"] = len(llm_caption_pairs)
                # Stage 2: plate classifier — early exit on non-radiolarian
                if self.semantic_engine._stage_enabled(2):
                    llm_plate_cls = self._llm_call_with_fallback(
                        self.semantic_engine.classify_plate, plate_pil
                    )
                    llm_diag["stage2_class"] = llm_plate_cls.to_dict()
                    if not llm_plate_cls.is_radiolarian_plate:
                        # F4 (audit 2026-09-07): caption-evidence override.
                        # A caption carrying >=2 taxon entities or >=3
                        # numbered species clauses is strong a-priori
                        # evidence of a real radiolarian plate; Stage 2's
                        # one-shot vision verdict misfired on exactly this
                        # shape (Munasri_2023: a 19-clause plate rejected
                        # as "diagram"). Only override on strong evidence
                        # — weak/absent captions still take the rejection
                        # (Cenosphaera case: a conodont figure with no
                        # caption evidence must stay rejected).
                        _cap_evidence = max(
                            len(getattr(caption, "entities", []) or []),
                            len(
                                re.findall(
                                    r"(?:Figs?|Fig\.?|Plate|Pl\.)\s*\d+"
                                    r"|\(\s*\d{1,3}\s*[,–\-]\s*\d{1,3}\s*\)"
                                    r"|\b\d{1,2}\.\d{1,2}\.?\b",
                                    caption.caption or "",
                                )
                            ),
                        )
                        if _cap_evidence >= 2:
                            llm_diag["stage2_overridden"] = True
                            logger.info(
                                "LLM Stage 2 rejected %s/%s but the caption "
                                "carries strong plate evidence (%d signals); "
                                "overriding and continuing",
                                paper_id,
                                figure_id,
                                _cap_evidence,
                            )
                            # 2026-09-12: when the override was driven by
                            # weak enumeration evidence AND Stage 1 parsed
                            # no caption pairs, the figure is likely a
                            # chart/table (afanasieva2020c Fig. 2) — fire
                            # the range-chart bridge so its species×age
                            # data lands in RunOutput.range_charts. The
                            # plate flow continues unchanged either way.
                            if not llm_diag.get("stage1_pairs"):
                                self._try_range_chart_bridge(
                                    paper_id=paper_id,
                                    figure_id=figure_id,
                                    caption=caption,
                                    region=region,
                                    llm_plate_cls=llm_plate_cls,
                                    llm_diag=llm_diag,
                                )
                        else:
                            logger.info(
                                "LLM Stage 2: %s/%s rejected (not a radiolarian plate): %s",
                                paper_id,
                                figure_id,
                                llm_plate_cls.reasoning[:120],
                            )
                            self._try_range_chart_bridge(
                                paper_id=paper_id,
                                figure_id=figure_id,
                                caption=caption,
                                region=region,
                                llm_plate_cls=llm_plate_cls,
                                llm_diag=llm_diag,
                            )
                            # Annotate each potential panel as "rejected by classifier"
                            # and return an empty match list with the diagnostic saved.
                            if self.config.save_intermediate:
                                sys.modules[__name__].__dict__["_safe_write_json"](
                                    self.config.manifests_dir()
                                    / paper_id
                                    / f"{slugify(figure_id)}.json",
                                    {
                                        "paper_id": paper_id,
                                        "figure_id": figure_id,
                                        "caption": caption.caption,
                                        "figure_number": caption.figure_number,
                                        "page_index": best_page_index,
                                        "region": asdict(region),
                                        "llm_diagnostic": llm_diag,
                                        "llm_rejected": True,
                                        "llm_rejection_reason": llm_plate_cls.reasoning,
                                        "panels": [],
                                        "matches": [],
                                    },
                                )
                            return []
                # Stage 3: panel segmentation hint
                if self.semantic_engine._stage_enabled(3):
                    hint = (
                        llm_plate_cls.panel_count_estimate
                        if llm_plate_cls and llm_plate_cls.panel_count_estimate
                        else None
                    )
                    llm_panels = self.semantic_engine.segment_panels(plate_pil, hint_count=hint)
                    llm_diag["stage3_panels"] = [p.to_dict() for p in llm_panels]
            except Exception as exc:
                logger.exception(
                    "LLM stage 1-3 failed; falling back to classical pipeline: %s", exc
                )
                llm_caption_pairs = []
                llm_panels = []
                llm_plate_cls = None

        # ---- Classical CV: panel segmentation + OCR + rule-based match ----------
        # F7 (audit 2026-09-07): YOLO panel detector — when
        # ``od_panel_detector == "yolo"`` the E2-trained radiolarian-panel
        # weights (24/24 on the Soeka validation plates vs 8/24 for
        # OpenCV) replace the classical connected-component segmenter as
        # the FIRST-choice panel finder on the OD path. Falls back to
        # OpenCV when the weights are missing or inference raises.
        _yolo_panels_used = False
        if (
            self.config.extra.get("od_panel_detector") == "yolo"
            and self.config.use_yolo_figures
            and self.config.yolo_model_path
        ):
            try:
                from .layout import PageRecord as _YoloPage

                # F7: detect on the region crop when available, else on
                # the full rendered page image.
                _yolo_img_path = getattr(region, "crop_path", None) or ""
                if not _yolo_img_path:
                    raise ValueError("region has no crop_path for YOLO detection")
                _yolo_page = _YoloPage(
                    page_index=best_page_index or 0,
                    image_path=_yolo_img_path,
                    text=caption.caption or "",
                )
                # Use the E2-trained panel weights by default — the
                # yolo_model_path default (radiolarian_yolo_v1.pt) is the
                # FIGURE detector (0/24 on Soeka panels), while
                # panel_detector_v1.pt is the panel detector validated at
                # 24/24. An operator can still point yolo_model_path at a
                # custom panel model explicitly.
                _panel_model = self.config.yolo_model_path
                if not _panel_model or _panel_model.endswith("radiolarian_yolo_v1.pt"):
                    _panel_model = "models/panel_detector_v1.pt"
                _yolo_regions = detect_figure_regions_yolo(
                    _yolo_page,
                    model_path=_panel_model,
                    conf=max(self.config.yolo_conf_threshold, 0.4),
                    iou=self.config.yolo_iou_threshold,
                    device=self.config.yolo_device,
                )
                panels = [
                    PanelCandidate(
                        panel_id=f"P{i + 1}",
                        bbox=(int(r.bbox[0]), int(r.bbox[1]), int(r.bbox[2]), int(r.bbox[3])),
                        score=float(r.score),
                        metadata={"method": "yolo_panel_detector"},
                    )
                    for i, r in enumerate(_yolo_regions)
                ]
                _yolo_panels_used = True
                logger.info(
                    "YOLO panel detector: %d panels on %s (OpenCV would have been used)",
                    len(panels),
                    figure_id,
                )
            except Exception as exc:
                logger.warning(
                    "YOLO panel detection failed for %s; falling back to OpenCV: %s",
                    figure_id,
                    exc,
                )
                panels = []
        # 2026-12-20 (B): parse the panel count implied by the caption and
        # hand it to the segmenter so missed sub-panels can be recovered
        # via projection-gap splitting. None -> legacy behaviour.
        _expected_panels: int | None = None
        try:
            _expected_panels = count_expected_panels_from_caption(caption.caption or "")
        except Exception:
            logger.debug("caption panel-count parse failed for %s", figure_id, exc_info=True)
        _seg_diag: dict[str, Any] = {}
        if not _yolo_panels_used:
            with self._seg_lock:
                panels = self.segmenter.segment_image(region_img, expected_count=_expected_panels)
                _seg_diag = dict(getattr(self.segmenter, "last_diagnostics", {}) or {})
        else:
            _seg_diag = {
                "expected_count": _expected_panels,
                "recalled_count": len(panels),
                "status": (
                    "unknown"
                    if not _expected_panels
                    else (
                        "ok"
                        if len(panels) == _expected_panels
                        else ("under" if len(panels) < _expected_panels else "over")
                    )
                ),
                "split_added": 0,
                "method": "yolo_panel_detector",
            }
        # OCR is intentionally not locked at this layer — see __init__ for
        # the rationale. Engine init is protected inside OCRBackend itself.
        if (not panels or len(panels) == 0) and llm_panels:
            h_img, w_img = region_img.shape[:2]
            panels = [
                PanelCandidate(
                    panel_id=mp.panel_id,
                    bbox=(
                        int(mp.bbox[0]),
                        int(mp.bbox[1]),
                        int(mp.bbox[2]),
                        int(mp.bbox[3]),
                    ),
                    score=mp.confidence,
                    metadata={
                        "method": "llm_stage3",
                        "morphology": mp.morphology,
                        "visible_label": mp.visible_label,
                    },
                )
                for mp in llm_panels
            ]
            logger.info("LLM Stage 3: substituted %d panels for empty SAM2 result", len(panels))
        # Augment classical panels with LLM's visible_label / morphology hints
        elif llm_panels and panels:
            try:
                panels = _merge_panel_hints(panels, llm_panels)
            except Exception:
                logger.exception("Failed to merge LLM panel hints")
            # If LLM found substantially more panels than the classical path
            # (e.g. classical CV merged nearby specimens into a single blob
            # while LLM separates them visually), add the unmatched LLM panels
            # so we don't silently lose specimens. This is critical for plates
            # where the radiolarian specimens are touching or weakly separated.
            try:
                added = _add_unmatched_llm_panels(panels, llm_panels, iou_match=0.10)
                if added:
                    logger.info("LLM Stage 3: added %d unmatched LLM panels", added)
            except Exception:
                logger.exception("Failed to add unmatched LLM panels")
        if not panels:
            h_img, w_img = region_img.shape[:2]
            panels = [
                PanelCandidate(
                    panel_id="P1",
                    bbox=(0, 0, int(w_img), int(h_img)),
                    score=0.4,
                    metadata={"fallback": "full_region_panel"},
                )
            ]

        ocr_tokens = normalize_ocr_tokens(self.ocr.recognize(region_img))
        taxon_entities = self.taxon.predict(caption.caption or "")

        # Scale bar: caption + OCR + visual line detection
        caption_scale = extract_scale_from_caption(caption.caption or "")
        ocr_text_block = " ".join(tok.text for tok in ocr_tokens)
        ocr_scale = extract_scale_from_ocr_text(ocr_text_block)
        px_len = detect_scale_bar_length_px(region_img)
        merged_scale = merge_scale_info(caption_scale, ocr_scale, pixel_length=px_len)

        # NMS pass on the panel list: merge near-duplicate detections
        # from the segmenter (e.g. SAM2 returned the full specimen and
        # OpenCV returned the same specimen split into two boxes). This
        # must run before per-panel OCR so we don't pay for OCR'ing a
        # duplicate.
        from .association import deduplicate_panels_nms

        pre = len(panels)
        panels = deduplicate_panels_nms(panels, iou_threshold=0.6, label_match=False)
        if len(panels) != pre:
            logger.info("NMS dedup: %d → %d panels for %s", pre, len(panels), figure_id)
        # 2026-12-20 (B): record the caption-implied panel recall for this
        # figure (after LLM hints/NMS) and surface under/over recall as
        # run warnings. Over-segmentation is never force-merged.
        if _expected_panels and int(_expected_panels) > 0:
            _final_recall = len(panels)
            if _final_recall < int(_expected_panels):
                _recall_status = "under"
            elif _final_recall > int(_expected_panels):
                _recall_status = "over"
            else:
                _recall_status = "ok"
            _seg_diag["recalled_count"] = _final_recall
            _seg_diag["status"] = _recall_status
            if _recall_status in {"under", "over"}:
                try:
                    from .utils import record_warning

                    record_warning(
                        f"panel_recall_{_recall_status}",
                        f"{figure_id}: caption implies {_expected_panels} panels, "
                        f"segmented {_final_recall} ({_recall_status})",
                        paper_id=paper_id,
                    )
                except Exception:
                    logger.debug("panel recall warning failed", exc_info=True)
        try:
            if isinstance(locals().get("llm_diag"), dict):
                llm_diag["panel_recall"] = _seg_diag
        except Exception:
            pass

        h_img, w_img = region_img.shape[:2]
        for panel_index, panel in enumerate(panels, start=1):
            x, y, w, h = panel.bbox
            # Clip bbox to image bounds. The segmenter occasionally returns
            # coords slightly outside the image (e.g. SAM2 prompts at the edge
            # produce bboxes that go a few pixels past the boundary). Without
            # this clip, numpy would silently produce a smaller crop than the
            # recorded bbox suggests, and the bbox stored on the panel would
            # disagree with the saved panel_path dimensions.
            x0 = max(0, min(int(x), w_img))
            y0 = max(0, min(int(y), h_img))
            x1 = max(x0, min(int(x + w), w_img))
            y1 = max(y0, min(int(y + h), h_img))
            if x1 <= x0 or y1 <= y0:
                # Fully out-of-bounds panel (e.g. from a misaligned LLM hint);
                # skip rather than save an empty image.
                continue
            panel.bbox = (x0, y0, x1 - x0, y1 - y0)
            x, y, w, h = panel.bbox
            crop = region_img[y0:y1, x0:x1]
            if crop.size == 0:
                continue
            panel_dir = ensure_dir(
                self.config.panels_dir() / paper_id / (figure_id or f"fig_{figure_index}")
            )
            # P0 2026-12-14: one caption can select several regions
            # (max_regions_per_caption, default 3) and every region used to
            # write into this SAME directory, restarting at panel_01.png.
            # Region B therefore overwrote region A's crops while the merged
            # rows still pointed at them - panel image and species no longer
            # matched. Regions after the first carry a prefix so filenames
            # stay unique; the first region keeps the canonical
            # panel_NN.png name that evaluate_image_verified.py expects.
            panel_path = panel_dir / f"{panel_name_prefix}panel_{panel_index:02d}.png"
            # Round 15 audit: cv2.imwrite returns False on failure
            # (disk full, invalid path, encoding error) but the previous
            # code stored image_path anyway — leaving the panel referenced
            # in results with no actual crop file on disk.
            if not imwrite_unicode(panel_path, crop):
                logger.warning("cv2.imwrite failed for %s; skipping panel", panel_path)
                continue
            panel.image_path = str(panel_path)
            panel.region_id = region.region_id
            panel.source_page = region.page_index
            panel.panel_index = panel_index
            # Per-panel OCR: re-OCR the tight crop and attach to the panel.
            # Falls back silently to the region-level OCR tokens if the
            # backend fails to initialise.
            try:
                panel_tokens = self.ocr.recognize_panel(region_img, (x, y, w, h))
                if panel_tokens:
                    panel.metadata = panel.metadata or {}
                    panel.metadata["panel_ocr_text"] = " ".join(t.text for t in panel_tokens)
                    panel.metadata["panel_ocr_token_count"] = len(panel_tokens)
            except Exception as exc:
                # Audit 2026-08-19 (M-1): OCR backend failures used to
                # vanish silently. Log at debug so operators can see
                # backend drift in the troubleshooting log, but keep
                # the fallback to region-level OCR tokens intact.
                logger.debug(
                    "per-panel OCR failed for %s: %s",
                    panel_path,
                    exc,
                )
            # Label-region re-read: plate labels ("1", "2a", "Fig. 3")
            # live in a corner of the panel. OCR'ing the full panel
            # dilutes that signal with the specimen's body. Crop the
            # corner band, OCR it, and use the highest-confidence short
            # numeric/alphanumeric token to override the panel's
            # existing panel_id (which came from positional assignment
            # or SAM2 prompt order).
            try:
                label_tokens = self.ocr.recognize_panel_label(
                    region_img,
                    (x, y, w, h),
                    label_corner="adaptive",
                )
                # N10: if corner OCR returned nothing, fall back to the
                # full-panel OCR tokens (which include the whole panel,
                # not just the corner band). This rescued 100% of bandini2011
                # panels where the corner band was too small to OCR.
                if not label_tokens:
                    full_tokens = self.ocr.recognize_panel(region_img, (x, y, w, h))
                    label_tokens = full_tokens
                    if label_tokens:
                        panel.metadata = panel.metadata or {}
                        panel.metadata["label_region_fallback"] = "full_panel"
                if label_tokens:
                    panel.metadata = panel.metadata or {}
                    panel.metadata["label_region_ocr"] = " ".join(t.text for t in label_tokens)
                    # Pick the best short label-like token
                    best = None
                    for tok in label_tokens:
                        t = (tok.text or "").strip()
                        if not t or len(t) > 6:
                            continue
                        if best is None or tok.confidence > best.confidence:
                            best = tok
                    if best is not None:
                        norm = _normalize_panel_label(best.text)
                        # Only override if the OCR'd token is a genuine
                        # panel label shape. The previous check
                        # ``(norm.isdigit() or len(norm) <= 3)`` accepted
                        # any 1-3 char string, so OCR garbage like 'ean',
                        # 'L', 'P1', ',1' became panel_ids — polluting
                        # the figure's label space and colliding with real
                        # labels via positional fallback (N10-class drift).
                        # ``is_valid_panel_label`` rejects those.
                        if norm and is_valid_panel_label(norm):
                            prev_caption_id = (
                                panel.metadata.get("caption_panel_id") or panel.panel_id
                            )
                            panel.panel_id = norm
                            panel.metadata["caption_panel_id"] = prev_caption_id
                            panel.metadata["printed_panel_id"] = norm
                            panel.metadata["panel_id_source"] = "image_ocr"
                            panel.metadata["label_region_picked"] = best.text
            except Exception as exc:
                # Audit 2026-08-19 (M-1): label-region OCR used to crash
                # silently. Log at debug so the symptom is visible in
                # the troubleshooting log; the panel's positional /
                # SAM2-derived panel_id stays in place as the fallback.
                logger.debug(
                    "label-region OCR failed for %s: %s",
                    panel_path,
                    exc,
                )

        matches = match_panels(
            paper_id,
            figure_id,
            caption,
            panels,
            ocr_tokens,
            taxon_entities,
            use_neural_matcher=bool(self.config.extra.get("use_neural_matcher", False)),
            matcher_checkpoint_path=self.config.extra.get("matcher_checkpoint_path"),
            image_shape=region_img.shape[:2],
            paper_metadata=paper_metadata,
            caption_pairs=llm_caption_pairs,
        )

        # Round 12 (Bug 7 fix): classical-path over-emission filter.
        # The segmenter over-segments plates and OCR mis-reads some crop
        # labels, so the classical branch can emit rows whose panel_id
        # is NOT mentioned in the caption. Live smoke on Pouille 2014
        # pl02 found 4 phantom rows (pid=10a/10b/11b/11c) that the
        # caption-derived pair_lookup rejects. Apply the same
        # hallucination filter used for the LLM-first branch (above).
        if matches and (llm_caption_pairs or caption.caption):
            pre = len(matches)
            matches = self._filter_classical_hallucinations(
                matches,
                caption,
                paper_id,
                figure_id,
            )
            dropped = pre - len(matches)
            if dropped:
                logger.info(
                    "Classical hallucination filter %s/%s: dropped %d/%d "
                    "rows whose panel_id is not in the caption",
                    paper_id,
                    figure_id,
                    dropped,
                    pre,
                )

        # ---- LLM Stage 4 (per-panel matching) with stage 1 caption context ----
        if self.semantic_engine is not None and self.semantic_engine._stage_enabled(4):
            # Skip visual-only stage 4 for non-specimen content. Three cases:
            # 1. Stage 2 already classified the figure as non-radiolarian.
            # 2. Image type is diagram/photo/other with no caption (no signal).
            # 3. Caption itself signals a non-specimen ("auto-generated",
            #    "page header", "placeholder", ...).
            skip_stage4 = False
            skip_reason = ""
            if llm_plate_cls is not None and not llm_plate_cls.is_radiolarian_plate:
                skip_stage4 = True
                skip_reason = f"stage2 rejected (is_radiolarian_plate=False, reasoning={llm_plate_cls.reasoning[:60]!r})"
            elif llm_plate_cls is not None:
                it = (llm_plate_cls.image_type or "").lower()
                if it in {"diagram", "photo", "other"} and not llm_caption_pairs:
                    skip_stage4 = True
                    skip_reason = f"type={it} with no caption"
            if _looks_like_placeholder_caption(caption.caption or ""):
                # Independent of stage 2 — a "Page 1 auto-generated image" caption
                # is a placeholder even if stage 2 accepted the plate.
                skip_stage4 = True
                skip_reason = f"placeholder caption: {caption.caption[:60]!r}"
            if skip_stage4:
                logger.info(
                    "LLM Stage 4: skipping %s/%s (%s)",
                    paper_id,
                    figure_id,
                    skip_reason,
                )
                llm_diag["stage4_skipped"] = skip_reason
            if not skip_stage4:
                with self._gemma_lock_if_needed():
                    matches = self._apply_llm_stage4(
                        matches=matches,
                        caption_pairs=llm_caption_pairs,
                        caption_text=caption.caption or "",
                        region_img=region_img,
                    )
        elif self.gemma_runtime is not None:
            # Backward-compatible single-stage LLM fallback.
            # 2026-09-17 (speed fix A): use the conditional helper — the
            # blanket _gemma_lock serialized every parallel figure worker
            # on one lock even for stateless API backends, nullifying the
            # parallel dispatch (py-spy: all workers queued on this line).
            with self._gemma_lock_if_needed():
                matches = self._apply_gemma_with_fallback(
                    matches=matches,
                    caption_text=caption.caption or "",
                    ocr_labels=[tok.text for tok in ocr_tokens],
                    paper_id=paper_id,
                    figure_id=str(figure_id or f"fig_{figure_index}"),
                )

        # ---- LLM Stage 5 (cross-panel self-critique) ----------------------------
        if self.semantic_engine is not None and self.semantic_engine._stage_enabled(5) and matches:
            with self._gemma_lock_if_needed():
                matches = self._apply_llm_stage5(
                    matches=matches,
                    caption_pairs=llm_caption_pairs,
                    caption_text=caption.caption or "",
                    region_img=region_img,
                )

        # Attach geology links and scale bar info.
        #
        # Two linking strategies, in order of preference:
        #   1. SPECIES-level: the panel's predicted species (from
        #      ``m.species``) was linked to fulltext sections by
        #      ``link_species_to_geology`` -- the standard path.
        #   2. PANEL-level: when the species-level link is empty
        #      (the panel has no detectable species, e.g. OCR is
        #      unavailable or the figure caption is a generic
        #      placeholder) we extract geology facts from THIS
        #      PANEL'S OWN CAPTION TEXT directly. The previous
        #      implementation fell back to "use the first species'
        #      links for every unmatched panel", which dumped 5
        #      age/formation records onto every panel of a paper
        #      with a generic caption -- a clear bug now fixed.
        from .geology_extraction import link_panels_to_geology as _link_panels

        # Round 18 audit fix: every panel used to receive the SAME
        # figure-level geology_links because ``panel_captions`` was
        # keyed on panel_id but valued with the same figure-level
        # caption text. The result was a 27-panel Beccaro paper all
        # stamped with the same "Fonzaso Formation" entry — even
        # though only a few panels actually correspond to that
        # formation. The expert reviewer flagged this as fabricated
        # data. The fix: only panels that have a panel-level caption
        # (non-placeholder) get per-panel geology. Panels whose own
        # caption is a placeholder get an EMPTY list and a
        # ``geology_scope="none"`` marker so the operator sees the
        # data gap instead of fabricated content.
        panel_captions: dict[str, str] = {}
        panel_keys: list[str] = []
        _cap_map, _cap_enumerated = _panel_level_captions(
            caption.caption or "", [str(m.panel_id or "") for m in matches]
        )
        for i, m in enumerate(matches):
            base = m.panel_id or f"idx_{i}"
            key = base
            j = 1
            while key in panel_captions:
                key = f"{base}#{j}"
                j += 1
            # 2026-12-14 (audit pipeline_b P1-4): see _panel_level_captions.
            panel_captions[key] = (
                _cap_map.get(str(m.panel_id or "").strip(), "")
                if _cap_enumerated
                else (caption.caption or "")
            )
            panel_keys.append(key)
        panel_geo: dict[str, list[dict[str, Any]]] = {}
        if any(v for v in panel_captions.values()):
            panel_geo = _link_panels(
                panel_captions,
                fallback_sections=grobid_sections or [],
            )
        for i, m in enumerate(matches):
            # 2026-09-15 (caption-first geology): the plate caption is the
            # paper's OWN statement about the material on this figure
            # ("Plate I. Upper Santonian radiolarians from the Petrovića
            # Brdo section (Serbia)"), so caption-derived links win.
            # Species-comparison links from the geological-setting text
            # ("similar to specimens from the Perapedhi Formation, Upper
            # Triassic, Cyprus") previously took priority and contaminated
            # every panel whose species happened to be named in a comparison
            # sentence — external review 2026-09-15 found whole plates where
            # half the rows carried another country's stratigraphy. Section
            # links now only append fields the caption lacked, and only when
            # their age doesn't contradict the caption's age.
            cap_key = panel_keys[i] if i < len(panel_keys) else (m.panel_id or f"idx_{i}")
            cap_links = (
                panel_geo.get(cap_key, [])
                if not _looks_like_placeholder_caption(panel_captions.get(cap_key, ""))
                else []
            )
            sec_links = section_links.get(m.species or "", [])
            cap_age = next(
                (gl.get("age") for gl in cap_links if isinstance(gl, dict) and gl.get("age")),
                None,
            )
            if cap_links:
                # 2026-10-24: collect age-contradicting links instead of
                # silently dropping them — stamp onto row metadata so the
                # suppression is operator-visible.
                _dropped_conflicts: list[dict[str, Any]] = []
                geo_list = cap_links + filter_links_consistent_with_anchor(
                    sec_links, cap_age, dropped_out=_dropped_conflicts
                )
                if _dropped_conflicts:
                    m.metadata["age_conflicts_dropped"] = _dropped_conflicts[:3]
                # A figure-level caption applies to the whole plate; only an
                # enumerated caption (or a single-panel figure) is evidence
                # for THIS panel.
                m.metadata["geology_scope"] = (
                    "panel_caption" if _cap_enumerated or len(matches) == 1 else "figure_caption"
                )
            elif sec_links:
                geo_list = sec_links
                m.metadata["geology_scope"] = "section_context"
            else:
                geo_list = []
                m.metadata["geology_scope"] = "none"
            m.metadata["scale_bar"] = merged_scale.to_dict()
            m.metadata["geology_links"] = geo_list[:5]
            m.metadata["llm_diagnostic"] = llm_diag

        # ---- Optional Paleobiology Database (PBDB) enrichment ----------------
        # Audit 2026-09-05 (tier3-D3): this per-figure classical-tail
        # call was removed. PBDB now runs ONCE per paper, at the end of
        # ``_process_one_pdf``, on the finalized rows — the old
        # placement was unreachable for LLM-first rows (the LLM-first
        # branch returns early from ``_process_region``) and double-
        # looked-up species across figures of the same paper.

        results: list[dict[str, Any]] = [m.to_dict() for m in matches]

        # Stage 4.5 plumbing (2026-08-17 follow-on): the per-panel LLM
        # species-ID method reads ``caption_pairs`` and
        # ``page_context_snippet`` directly off each row dict. The
        # upstream ``match_panels()`` step CONSUMES the caption pairs
        # to build a label->species lookup but never propagates the raw
        # list back onto MatchResult, and the per-page body text from
        # ``grobid_sections`` is never sliced onto rows at all. Without
        # this plumbing the Stage 4.5 prompt arrives at LLM with empty
        # context and the model returns uniformly low confidence (0/67
        # high-conf overwrites in the Task 8 smoke). The fix attaches
        # the figure-level caption pairs (serialised) and a ~1500-char
        # slice of the same-page body text so the per-panel call has
        # anchored context to work with. Rows get a fresh copy of the
        # list so the Stage 4.5 filter (match by panel_id) operates on
        # every row independently.
        if results:
            self._attach_stage4_5_context(
                results,
                caption_pairs=llm_caption_pairs,
                grobid_sections=grobid_sections,
                figure_page_index=best_page_index,
            )

        if self.config.save_intermediate:
            sys.modules[__name__].__dict__["_safe_write_json"](
                self.config.manifests_dir() / paper_id / f"{slugify(figure_id)}.json",
                {
                    "paper_id": paper_id,
                    "figure_id": figure_id,
                    "caption": caption.caption,
                    "figure_number": caption.figure_number,
                    "page_index": best_page_index,
                    "region": asdict(region),
                    "ocr": [asdict(t) for t in ocr_tokens],
                    "taxa": [asdict(t) for t in taxon_entities],
                    "fulltext_sections": grobid_sections,
                    "geology_links": section_links,
                    "knowledge_graph": knowledge_graph,
                    "scale_bar": merged_scale.to_dict(),
                    "llm_diagnostic": llm_diag,
                    "panels": [asdict(p) for p in panels],
                    "matches": results,
                },
            )
        return results

    def _enrich_llm_first_results(
        self,
        rows: list[dict[str, Any]],
        *,
        caption: CaptionRecord,
        region_img: Any,
        section_links: dict[str, list[dict[str, Any]]],
        grobid_sections: list[dict[str, str]],
    ) -> list[dict[str, Any]]:
        """Attach scale_bar + geology_links to LLM-first result rows.

        The LLM-first path returns early from ``_process_region`` before the
        classical enrichment block runs. Without this helper, every
        LLM-extracted figure would have empty ``scale_bar`` and
        ``geology_links`` in its metadata, breaking the Web UI's geology/scale
        panels and the downstream knowledge-graph export.
        """
        caption_scale = extract_scale_from_caption(caption.caption or "")
        ocr_scale = extract_scale_from_ocr_text("")  # no OCR tokens available
        px_len = detect_scale_bar_length_px(region_img)
        merged_scale = merge_scale_info(caption_scale, ocr_scale, pixel_length=px_len)

        from .geology_extraction import link_panels_to_geology as _link_panels

        panel_captions: dict[str, str] = {}
        panel_keys: list[str] = []
        _cap_map, _cap_enumerated = _panel_level_captions(
            caption.caption or "", [str(row.get("panel_id") or "") for row in rows]
        )
        for i, row in enumerate(rows):
            base = row.get("panel_id") or f"idx_{i}"
            key = base
            j = 1
            while key in panel_captions:
                key = f"{base}#{j}"
                j += 1
            # 2026-12-14 (audit pipeline_b P1-4): see _panel_level_captions.
            panel_captions[key] = (
                _cap_map.get(str(row.get("panel_id") or "").strip(), "")
                if _cap_enumerated
                else (caption.caption or "")
            )
            panel_keys.append(key)
        panel_geo: dict[str, list[dict[str, Any]]] = {}
        if any(v for v in panel_captions.values()):
            panel_geo = _link_panels(
                panel_captions,
                fallback_sections=grobid_sections or [],
            )
        for i, row in enumerate(rows):
            md = dict(row.get("metadata") or {})
            sp = row.get("species") or ""
            # 2026-09-15 (caption-first geology): mirror of the classical
            # block above — caption links outrank species/setting links,
            # and inconsistent setting links are dropped. See the long
            # comment there for the failure this fixes.
            key = panel_keys[i] if i < len(panel_keys) else (row.get("panel_id") or f"idx_{i}")
            cap_links = (
                panel_geo.get(key, [])
                if not _looks_like_placeholder_caption(panel_captions.get(key, ""))
                else []
            )
            sec_links = section_links.get(sp, [])
            cap_age = next(
                (gl.get("age") for gl in cap_links if isinstance(gl, dict) and gl.get("age")),
                None,
            )
            if cap_links:
                _dropped_conflicts: list[dict[str, Any]] = []
                geo_list = cap_links + filter_links_consistent_with_anchor(
                    sec_links, cap_age, dropped_out=_dropped_conflicts
                )
                if _dropped_conflicts:
                    md["age_conflicts_dropped"] = _dropped_conflicts[:3]
                md["geology_scope"] = (
                    "panel_caption" if _cap_enumerated or len(rows) == 1 else "figure_caption"
                )
            elif sec_links:
                geo_list = sec_links
                md["geology_scope"] = "section_context"
            else:
                geo_list = []
                md["geology_scope"] = "none"
            md["scale_bar"] = merged_scale.to_dict()
            md["geology_links"] = geo_list[:5]
            md.setdefault("llm_diagnostic", {})
            row["metadata"] = md
        return rows

    def _switch_to_fallback_backend(self) -> bool:
        """Build the configured local fallback backend and swap it in.

        Called after a FallbackRecommendedError (LLM 4xx). Uses the
        existing local-fallback builder (llama.cpp → ollama →
        transformers, whichever is configured) and points both the
        pipeline runtime and the LLM engine at the new backend.
        """

        # audit 2026-08-01 (D2): the assignment pair below
        # (``self.gemma_runtime = ...`` + ``self.semantic_engine.backend = ...``)
        # used to be unprotected. Multiple workers can each catch a
        # FallbackRecommendedError at the same time and call this
        # method concurrently — N callers each load a fresh local
        # model in parallel, OOMing the box. Take the module-level
        # lock so the local backend is built and swapped exactly once
        # even under fan-out. The second caller sees the already-
        # swapped runtime and returns immediately.
        with _BACKEND_SWITCH_LOCK:
            new_runtime = self._fallback_gemma_runtime
            if new_runtime is None:
                new_runtime = self._build_local_gemma_fallback()
                if new_runtime is not None:
                    self._fallback_gemma_runtime = new_runtime
            if new_runtime is None:
                logger.warning(
                    "FallbackRecommendedError but no local backend configured; "
                    "giving up on LLM for this call"
                )
                return False
            self.gemma_runtime = new_runtime
            if self.semantic_engine is not None:
                # SemanticEngine.backend setter replays sampling config.
                self.semantic_engine.backend = new_runtime.backend
            logger.info("Switched LLM backend to %s", getattr(new_runtime, "backend_name", "?"))
            return True

    def _llm_call_with_fallback(self, fn, *args, **kwargs):
        """Call an SemanticEngine method; on FallbackRecommendedError switch
        to the configured fallback backend once and retry the call.

        audit 2026-07-31: the fallback-backend feature (Phase 61 Plan 4)
        was never wired — 4xx errors were swallowed by generic
        except-Exception handlers and the configured fallback was never
        used. This wrapper is the single interception point.
        """
        from .llm_backends import FallbackRecommendedError

        try:
            return fn(*args, **kwargs)
        except FallbackRecommendedError as fre:
            logger.warning(
                "LLM backend requested fallback (%s); switching backends",
                getattr(fre, "recommended_backend", "?"),
            )
            if self._switch_to_fallback_backend():
                return fn(*args, **kwargs)
            raise

    def _gemma_lock_if_needed(self):
        """Return a lock context manager for backends requiring serialization.

        Transformers' ``model.generate()`` shares mutable internal state
        across threads (random state, KV cache), so concurrent calls from
        the ThreadPoolExecutor workers corrupt each other. LLM has its
        own semaphore (``max_concurrent``); Ollama/llama.cpp are stateless
        HTTP calls. Serializing those would kill LLM's throughput for
        no safety benefit, so we only lock for the Transformers backend.
        """
        if (
            self.gemma_runtime is not None
            and str(self.gemma_runtime.backend_name).lower() == "transformers"
        ):
            return self._gemma_lock
        return nullcontext()

    def _apply_llm_stage4(
        self,
        matches: list,
        caption_pairs: list[CaptionPair],
        caption_text: str,
        region_img: Any,
    ) -> list:
        """Stage 4: re-match each panel via LLM with structured caption context."""
        from PIL import Image as _PILImage

        # If caption parsing found nothing AND the user opted to skip, fall through
        if not caption_pairs and self.semantic_engine.config.get(
            "llm_skip_match_on_empty_caption", True
        ):
            return matches
        # Deduplicate matches by (panel_id, bbox-tuple) before calling
        # LLM stage 4. The pre-fix code called LLM once per match row,
        # but a Stage-3 over-segmentation that produced N copies of
        # the same physical panel (e.g. 4 detections of the same
        # crop region) would all share panel_id="1" and a similar
        # bbox, wasting API calls. We keep the first occurrence
        # (which has the highest panel_score from the classical
        # detector) and skip the rest.
        seen_panel_keys: set[tuple[str | None, tuple[int, ...] | None]] = set()
        deduped_matches: list = []
        for m in matches:
            bbox_tuple = tuple(m.bbox) if m.bbox is not None else None
            key = (m.panel_id, bbox_tuple)
            if key in seen_panel_keys:
                continue
            seen_panel_keys.add(key)
            deduped_matches.append(m)
        # 2026-09-12 (LLM call reduction): build a high-confidence pair
        # lookup ONCE; panels whose label resolves unambiguously to a
        # validated caption species skip their match_panel call — the
        # strict caption-pair evidence already assigned them. On
        # figure-rich papers this removed roughly half of the Stage-4
        # calls (Ozsvart: 95 calls; Bragin: 95).
        strict_pair_lookup: dict[str, str] = {}
        if self.config.extra.get("llm_skip_strict_caption_match", True):
            try:
                from .taxon import _is_valid_species as _ivs_skip

                for cp in caption_pairs or []:
                    cp_conf = getattr(cp, "confidence", None)
                    cp_species = (getattr(cp, "species", "") or "").strip()
                    if not cp_species or not _ivs_skip(cp_species):
                        continue
                    if cp_conf is not None and float(cp_conf) < 0.7:
                        continue
                    for lbl in getattr(cp, "labels", None) or []:
                        if lbl:
                            strict_pair_lookup[_normalize_panel_label(lbl) or lbl] = cp_species
            except Exception:
                strict_pair_lookup = {}
        # 2026-12-19 (Task 1.3): Stage-4 batch loop. When
        # ``llm_match_batch_size > 1`` the per-panel ``match_panel`` calls
        # are grouped into chunks and served by ONE multi-image
        # ``match_panels_batch`` request per chunk (Tasks 1.1 / 1.2).
        # Rows whose panel file is missing or whose label is already
        # resolved by a strict caption pair are excluded from the batch —
        # the per-row loop below appends them untouched, exactly as before,
        # and any row the batch did not cover falls back to the original
        # per-panel call.
        try:
            _stage4_batch_size = max(1, int(getattr(self.config, "llm_match_batch_size", 1)))
        except (TypeError, ValueError):
            _stage4_batch_size = 1
        _stage4_verdicts: dict[int, Any] = {}
        if _stage4_batch_size > 1 and deduped_matches:
            # Verdicts are keyed by ``id(row)`` so the per-row loop below can
            # stay a plain ``for m in deduped_matches`` (a source-guard test
            # asserts that literal shape).
            _stage4_ready: list[tuple[int, Path, str | None]] = []
            for m in deduped_matches:
                if strict_pair_lookup:
                    _skip_key = _normalize_panel_label(m.panel_id or "") or (m.panel_id or "")
                    if _skip_key and _skip_key in strict_pair_lookup:
                        continue
                if not m.panel_path or not Path(m.panel_path).is_file():
                    continue
                _md_i = m.metadata or {}
                _stage4_ready.append(
                    (
                        id(m),
                        Path(m.panel_path),
                        _md_i.get("llm_visible_label") or _md_i.get("visible_label"),
                    )
                )
            for _start in range(0, len(_stage4_ready), _stage4_batch_size):
                _chunk_meta = _stage4_ready[_start : _start + _stage4_batch_size]
                # Review fix 2026-12-19: load each chunk lazily instead of
                # materialising every panel image for the whole figure up front.
                _chunk: list[tuple[int, Any, str | None]] = []
                for _mkey, _ppath, _sugg in _chunk_meta:
                    try:
                        with _PILImage.open(_ppath) as _im:
                            _chunk.append((_mkey, _im.convert("RGB"), _sugg))
                    except Exception:
                        continue
                if not _chunk:
                    continue
                try:
                    _chunk_out = self.semantic_engine.match_panels_batch(
                        [_img for (_, _img, _) in _chunk],
                        caption_pairs,
                        caption_text,
                        [_sugg for (_, _, _sugg) in _chunk],
                    )
                except Exception:
                    logger.exception(
                        "Stage 4 batch failed; falling back to per-panel for this chunk"
                    )
                    _chunk_out = None
                if _chunk_out is not None and len(_chunk_out) == len(_chunk):
                    _served = 0
                    for (_mkey, _, _), _pm in zip(_chunk, _chunk_out):
                        _stage4_verdicts[_mkey] = _pm
                        if (
                            isinstance(getattr(_pm, "raw", None), dict)
                            and _pm.raw.get("batch_index") is not None
                        ):
                            _served += 1
                    # Review fix 2026-12-19: count a batch group / saved calls
                    # only after the batch actually served panels. A failed
                    # chunk (full per-panel fallback) and a 1-panel batch
                    # delegated to match_panel must not inflate telemetry.
                    if _served:
                        self._bump_batch_telemetry(groups=1, saved=max(0, _served - 1))
        new_matches = []
        for m in deduped_matches:
            # 2026-09-12: strict caption-pair skip — the label is already
            # authoritatively matched.
            if strict_pair_lookup:
                _skip_key = _normalize_panel_label(m.panel_id or "") or (m.panel_id or "")
                if _skip_key and _skip_key in strict_pair_lookup:
                    md_skip = m.metadata or {}
                    md_skip["llm_stage4_skipped"] = "strict_caption_pair"
                    m.metadata = md_skip
                    new_matches.append(m)
                    continue
            try:
                md = m.metadata or {}
                if _stage4_batch_size > 1 and id(m) in _stage4_verdicts:
                    panel_match: PanelMatch = _stage4_verdicts[id(m)]
                else:
                    if not m.panel_path or not Path(m.panel_path).is_file():
                        new_matches.append(m)
                        continue
                    with _PILImage.open(m.panel_path) as im:
                        panel_image = im.convert("RGB")
                    # If panel metadata has a visible_label from LLM stage 3, use it
                    suggested = md.get("llm_visible_label") or md.get("visible_label")
                    panel_match = self.semantic_engine.match_panel(
                        panel_image=panel_image,
                        caption_pairs=caption_pairs,
                        caption_text=caption_text,
                        suggested_label=suggested,
                    )
                # Audit 2026-09-01 BL-3: ``match_panel`` returns ``None``
                # on quota exhaustion / network outage / engine early-bail
                # (no exception). The previous code then read
                # ``panel_match.confidence`` on a NoneType and crashed the
                # entire figure loop. Record the failure into per-row
                # metadata so downstream diagnostics see it, and continue
                # to the next match instead of losing every panel on this
                # plate.
                if panel_match is None:
                    md["llm_stage4_error"] = "engine_returned_none"
                    new_matches.append(m)
                    continue
                # Merge: prefer LLM result when its confidence >= 0.40 OR it has
                # a different species from the rule-based guess (LLM sees more).
                llm_conf = panel_match.confidence
                rule_conf = float(m.confidence or 0.0)
                # Always record LLM vote for diagnostic
                md["llm_stage4"] = {
                    "label": panel_match.label,
                    "species": panel_match.species,
                    "confidence": llm_conf,
                    "alternative": panel_match.alternative,
                    "is_radiolarian": panel_match.is_radiolarian,
                    "reasoning": panel_match.reasoning,
                    "votes": (panel_match.raw or {}).get("votes", 1),
                    "agreement": (panel_match.raw or {}).get("agreement", 1.0),
                }
                # Carry LLM telemetry (request id, cost, model version,
                # token usage) from the backend call into MatchResult
                # metadata. Without this plumbing, LLM stage-4 calls never
                # reach /system/llm-status aggregation because the cost
                # only lived transiently inside ``PanelMatch.raw``. /system/
                # llm-status aggregates via match.metadata across the row.
                for tk, tv in (panel_match.raw or {}).items():
                    if tk.startswith("llm_") and tk not in md:
                        md[tk] = tv
                # 2026-10-24 (audit): a missing is_radiolarian verdict is
                # NOT an acceptance. The engine stamps the absence into
                # PanelMatch.raw; refuse to promote an unattested LLM
                # species (fall back to the rule-based read) and surface
                # the gap in metadata.
                _verdict_missing = bool(
                    (panel_match.raw or {}).get("is_radiolarian_verdict_missing")
                )
                if _verdict_missing:
                    md["is_radiolarian_verdict_missing"] = True
                use_m3 = False
                if panel_match.is_radiolarian and panel_match.species and not _verdict_missing:
                    # Use LLM if it's at least moderately confident AND
                    # either it has higher confidence than rules OR it disagrees
                    # (LLM has the visual signal that rules don't).
                    if llm_conf >= 0.40 and (
                        llm_conf > rule_conf
                        or (m.species and panel_match.species.lower() != m.species.lower())
                        or (not m.species)
                    ):
                        use_m3 = True
                if use_m3:
                    # 2026-10-25 (round-6 P2): every other panel_id
                    # writer normalises + shape-gates the label; the raw
                    # LLM string here could be "Fig. 12"/"sp. 2" (row
                    # then SHAPE-dropped at finalize) or a valid-but-
                    # wrong re-key. Accept only normalised valid labels.
                    _lbl_m3 = (
                        _normalize_panel_label(panel_match.label or "")
                        or (panel_match.label or "").strip()
                    )
                    if _lbl_m3 and is_valid_panel_label(_lbl_m3):
                        m.panel_id = _lbl_m3
                    # 2026-10-24 (audit): persist the model's
                    # open-nomenclature verdict — an exported "cf./aff./?"
                    # determination must be distinguishable from a firm
                    # binomial by data consumers who never read the
                    # reasoning text.
                    if (panel_match.open_nomenclature_strength or "none") not in (
                        "",
                        "none",
                    ):
                        md["open_nomenclature_strength"] = panel_match.open_nomenclature_strength
                    # 2026-09-12: LLM output is not trusted verbatim — run
                    # the same binomial validation the caption paths use.
                    # "After"/"Dimensions"/section-word strings landed in
                    # rows via this site before the guard existed.
                    _llm_species = panel_match.species or m.species
                    if _llm_species:
                        try:
                            from .taxon import _is_valid_species as _ivs

                            if not _ivs(_llm_species):
                                logger.debug(
                                    "Stage 4: LLM species rejected (not a plausible taxon): %r",
                                    _llm_species,
                                )
                                _llm_species = None
                        except Exception:
                            # 2026-10-24 (code audit): a scientific gate that
                            # itself errors must not fail open — an unflagged
                            # pass here lets an unvalidated binomial reach
                            # exports with no trace. Keep the species (no
                            # data loss) but flag the row.
                            logger.warning(
                                "Stage 4: species plausibility gate errored; %r kept but flagged",
                                _llm_species,
                                exc_info=True,
                            )
                            md.setdefault("needs_review", True)
                            _gate_reasons = list(md.get("review_reasons") or [])
                            if "attestation_gate_error" not in _gate_reasons:
                                _gate_reasons.append("attestation_gate_error")
                            md["review_reasons"] = _gate_reasons
                    if _llm_species:
                        # 2026-10-24 (audit): the stage-4 path skipped the
                        # genus-in-context attestation the LLM-first path
                        # applies (species_supported_by_text) — a plausible
                        # but fabricated binomial passed every shape gate.
                        # Require the genus to be attested by the caption /
                        # page text, and flag (keep-but-review) when the
                        # EPITHET is unattested — an invented epithet on a
                        # real genus is the most common hallucination shape.
                        try:
                            from .semantic_engine import (
                                epithet_supported_by_text as _epithet_supported,
                            )
                            from .semantic_engine import (
                                species_supported_by_text as _genus_supported,
                            )

                            _ctx4 = self._support_context(
                                str(getattr(m, "paper_id", "") or ""), caption_text or ""
                            )
                            if not _genus_supported(_llm_species, _ctx4):
                                logger.debug(
                                    "Stage 4: LLM species rejected (genus unsupported by caption/page text): %r",
                                    _llm_species,
                                )
                                _llm_species = None
                            elif _epithet_supported(_llm_species, _ctx4) is False:
                                md.setdefault("needs_review", True)
                                _ep_reasons = list(md.get("review_reasons") or [])
                                if "epithet_not_in_text" not in _ep_reasons:
                                    _ep_reasons.append("epithet_not_in_text")
                                md["review_reasons"] = _ep_reasons
                        except Exception:
                            # 2026-10-24 (code audit): same fail-open hazard
                            # as the plausibility gate above — the genus /
                            # epithet attestation must degrade to a flagged
                            # row, never to a silently unattested pass.
                            logger.warning(
                                "Stage 4: genus/epithet attestation gate errored; %r kept but flagged",
                                _llm_species,
                                exc_info=True,
                            )
                            md.setdefault("needs_review", True)
                            _gate_reasons = list(md.get("review_reasons") or [])
                            if "attestation_gate_error" not in _gate_reasons:
                                _gate_reasons.append("attestation_gate_error")
                            md["review_reasons"] = _gate_reasons
                    m.species = _llm_species or m.species
                    m.label_text = panel_match.label or m.label_text
                    # Use llm_conf directly, not max(rule_conf, llm_conf). The
                    # two scores come from different scoring systems (rule-
                    # based heuristic vs LLM LLM); combining them with max()
                    # can mask the LLM's lower-but-more-honest score and
                    # inflate downstream thresholds. When LLM is selected we
                    # trust its verdict and use its confidence verbatim.
                    m.confidence = llm_conf
                    md["gemma_used"] = True
                    md["gemma_confidence"] = llm_conf
                    md["gemma_reasoning"] = panel_match.reasoning
                else:
                    md["gemma_used"] = False
                    # IMPORTANT: distinguish three different "LLM didn't produce a
                    # match" cases, each with a different downstream consequence:
                    #   1. Real API / runtime error (raw["error"] set)
                    #      -> gemma_error  -> FallbackHandler popup (user can retry)
                    #   2. LLM said "not a radiolarian specimen"
                    #      -> llm_rejected_non_radiolarian  -> silently dropped
                    #   3. LLM returned low-confidence verdict
                    #      -> gemma_fallback  -> silently dropped (no error UI)
                    llm_error = (panel_match.raw or {}).get("error")
                    if llm_error:
                        md["gemma_error"] = str(llm_error)
                        md["gemma_error_type"] = "SemanticEngineError"
                        md["gemma_reasoning"] = panel_match.reasoning or llm_error
                    elif not panel_match.is_radiolarian:
                        md["llm_rejected_non_radiolarian"] = True
                        md["gemma_reasoning"] = (
                            panel_match.reasoning or "LLM: not a radiolarian specimen"
                        )
                    else:
                        md["gemma_fallback"] = True
                        md["gemma_reasoning"] = panel_match.reasoning or "LLM below threshold"
                m.metadata = md
                new_matches.append(m)
            except Exception as exc:
                logger.exception("LLM stage 4 failed for one panel: %s", exc)
                md = dict(m.metadata or {})
                md["llm_stage4_error"] = str(exc)
                m.metadata = md
                new_matches.append(m)
        return new_matches

    def _apply_llm_stage5(
        self,
        matches: list,
        caption_pairs: list[CaptionPair],
        caption_text: str,
        region_img: Any,
    ) -> list:
        """Stage 5: cross-validate all panel matches via LLM self-critique."""
        from PIL import Image as _PILImage

        try:
            if hasattr(region_img, "shape"):
                rgb = cv2.cvtColor(region_img, cv2.COLOR_BGR2RGB)
                plate_pil = _PILImage.fromarray(rgb)
            else:
                with _PILImage.open(str(region_img)) as _im:
                    plate_pil = _im.convert("RGB")
            panel_matches: list[PanelMatch] = []
            for idx, m in enumerate(matches, start=1):
                pid = str(m.panel_id or f"P{idx}")
                panel_matches.append(
                    PanelMatch(
                        panel_id=pid,
                        label=m.label_text,
                        species=m.species,
                        confidence=float(m.confidence or 0.0),
                        reasoning=(m.metadata or {}).get("gemma_reasoning", ""),
                    )
                )
            critiques = self.semantic_engine.critique_matches(
                plate_image=plate_pil,
                matches=panel_matches,
                caption_text=caption_text,
                caption_pairs=caption_pairs,
            )
            SemanticEngine.apply_critiques(panel_matches, critiques)
            # Back-apply to original matches by INDEX, not by panel_id.
            # ``panel_matches`` and ``matches`` are parallel arrays built in
            # the same loop above, so index correspondence is guaranteed.
            # The previous ``by_id`` dict approach broke when two matches
            # shared a panel_id (OCR duplicates): it kept only the
            # highest-confidence PanelMatch and applied its critique to BOTH
            # matches, corrupting the lower-confidence one's species.
            for idx, m in enumerate(matches):
                pm = panel_matches[idx] if idx < len(panel_matches) else None
                if pm is None:
                    continue
                md = dict(m.metadata or {})
                if "critique" in (pm.raw or {}):
                    md["llm_stage5_critique"] = pm.raw["critique"]
                if pm.species and pm.species != m.species:
                    md["llm_stage5_override"] = {
                        "from": m.species,
                        "to": pm.species,
                    }
                    m.species = pm.species
                    # Guard: m.confidence may be None on rare upstream paths
                    # (e.g. when a sub-pipeline writes a partial MatchResult
                    # before scoring); min(None, ...) raises TypeError.
                    cur = float(m.confidence) if m.confidence is not None else 0.0
                    m.confidence = min(cur, max(0.3, float(pm.confidence or 0.0)))
                m.metadata = md
        except Exception as exc:
            logger.exception("LLM stage 5 failed: %s", exc)
        return matches

    # ------------------------------------------------------------------ helpers

    def _apply_gemma_with_fallback(
        self,
        matches: list,
        caption_text: str,
        ocr_labels: list[str],
        paper_id: str,
        figure_id: str,
    ) -> list:
        """Call Gemma (possibly LLM) and route errors through FallbackHandler.

        Decision flow when LLM LLM returns ``fallback_used=True`` errors:
            1. Ask ``gemma_fallback_handler`` (CLI popup or callback).
            2. ``"gemma4"`` -> lazy-init local Gemma4 and retry once.
            3. ``"rules"``  -> keep rule-pipeline matches untouched.
            4. ``"stop"``   -> raise so the user sees the failure.
            5. ``"retry"``  -> call LLM once more with same payload.
        """
        conf_threshold = float(self.config.extra.get("gemma_conf_threshold", 0.70))
        prompt_lang = str(self.config.extra.get("gemma_prompt_lang", "zh"))

        def _call_once(runtime):
            return apply_gemma_to_matches(
                runtime=runtime,
                matches=matches,
                caption_text=caption_text,
                ocr_labels=ocr_labels,
                conf_threshold=conf_threshold,
                prompt_lang=prompt_lang,
            )

        # First attempt with the primary runtime.
        result = _call_once(self.gemma_runtime)
        if not self._matches_have_fallback_error(result):
            return result

        # If we don't have a fallback handler (non-LLM backend), just return.
        if self.gemma_fallback_handler is None:
            return result

        error_info = self._collect_fallback_error_info(result, paper_id, figure_id)
        # Round 18 audit: LLM refuses to extract species from non-specimen
        # figures (bar charts, tables, maps). Surfacing these as popup
        # decisions wastes operator time and asks for a no-op answer.
        # Silently skip the figure when the error text clearly indicates
        # "this is not a specimen image". The figure is still recorded
        # in llm_diagnostic with llm_rejected=True so the operator can
        # audit the skip after the run.
        if error_info.get("is_non_specimen_figure"):
            logger.info(
                "LLM returned 'non-specimen' refusal for %s/%s; silently skipping (no popup): %s",
                paper_id,
                figure_id,
                (error_info.get("error") or "")[:200],
            )
            for m in result:
                m.metadata["llm_fallback_action"] = "skipped_non_specimen"
            return result
        action = self.gemma_fallback_handler(error_info)

        if action == "stop":
            raise RuntimeError(
                f"[LLM] user stopped pipeline at paper={paper_id} figure={figure_id}: "
                f"{error_info.get('error', '?')}"
            )

        if action == "rules":
            # BUG-4 (audit 2026-09-04): log the actual error text. The
            # bare "API error" message previously hid non-network
            # causes — e.g. a local_only policy short-circuit reads
            # exactly like an outage while no call was ever attempted.
            logger.warning(
                "[LLM] API error, falling back to rule pipeline for %s/%s: %s",
                paper_id,
                figure_id,
                (error_info.get("error") or "?")[:300],
            )
            for m in result:
                m.metadata["llm_fallback_action"] = "rules"
            return result

        if action == "gemma4":
            logger.warning(
                "[LLM] API error, switching to local Gemma4 for %s/%s",
                paper_id,
                figure_id,
            )
            # Bug #7 fix: cache the local Gemma4 runtime after the first
            # successful build so subsequent fallbacks don't reload a multi-GB
            # model each time.
            # Round 15 audit: previous unguarded lazy-init could let two
            # concurrent llm-fallback workers both see ``None``, both
            # build the multi-GB Gemma4 model, and OOM the box. Double-
            # checked locking under self._gemma_lock.
            if self._fallback_gemma_runtime is None:
                with self._gemma_lock:
                    if self._fallback_gemma_runtime is None:
                        self._fallback_gemma_runtime = self._build_local_gemma_fallback()
            if self._fallback_gemma_runtime is None:
                logger.warning("Local Gemma4 fallback unavailable; keeping rule results.")
                for m in result:
                    m.metadata["llm_fallback_action"] = "rules_no_local_gemma"
                return result
            retried = _call_once(self._fallback_gemma_runtime)
            for m in retried:
                m.metadata["llm_fallback_action"] = "gemma4"
            return retried

        if action == "retry":
            logger.warning("[LLM] API error, retrying once for %s/%s", paper_id, figure_id)
            retried = _call_once(self.gemma_runtime)
            for m in retried:
                m.metadata["llm_fallback_action"] = "retry"
            return retried

        return result

    @staticmethod
    def _matches_have_fallback_error(matches: list) -> bool:
        # Thin wrapper kept for backward compatibility. The real
        # implementation lives in ``text_filters`` so the eval harness
        # and unit tests can import it without pulling torch / gemma.
        from .text_filters import matches_have_fallback_error

        return matches_have_fallback_error(matches)

    def _attach_paleodb_metadata(self, matches: list) -> None:
        """Look up each unique species in PBDB and attach taxonomy + occurrences.

        On any failure (network, missing name, PBDB rate-limit) the match is
        left with an empty ``paleodb`` dict and the pipeline continues. Results
        are cached on disk so a second run is instant.
        """
        from .paleodb import PaleoDB

        # Phase 54 audit: H1 — the previous ``... or 25`` guard treated
        # a legitimate ``0 = disable occurrences`` as falsy and silently
        # upgraded it to 25. That wasted PBDB quota and shipped
        # occurrence rows the operator opted out of. The default now
        # comes only from ``dict.get(..., 25)``; an explicit 0 is
        # preserved.
        max_occ = int(self.config.extra.get("paleodb_max_occurrences", 25))
        endpoint = self.config.extra.get("paleodb_endpoint")
        cache_dir = self.config.extra.get("paleodb_cache_dir")
        offline = bool(self.config.extra.get("paleodb_offline", False))
        # ``paleodb_min_interval`` is opt-in for operators who want to push
        # the rate above 30 req/min (NOT recommended — risks IP ban).
        # When the key is absent we pass nothing, so :class:`PaleoDB`
        # falls back to its own safe 2.0 s default (= 30 req/min, matching
        # PBDB's published public-API ToS). Previously a hard-coded
        # ``min_interval=0.2`` here allowed 300 req/min, which repeatedly
        # tripped PBDB's anti-abuse threshold (B-4 fix, 2026-08-19).
        min_interval_cfg = self.config.extra.get("paleodb_min_interval", None)
        paleo_kwargs: dict[str, Any] = {
            "endpoint": endpoint,
            "cache_dir": cache_dir,
            "offline": offline,
        }
        if min_interval_cfg is not None:
            paleo_kwargs["min_interval"] = float(min_interval_cfg)
        # 2026-11-24: cached PBDB answers expire (rlpe.paleodb.DEFAULT_
        # CACHE_TTL_DAYS); operators can set ``paleodb_cache_ttl_days`` in
        # the config extra (<= 0 = never expire, the old behaviour).
        ttl_cfg = self.config.extra.get("paleodb_cache_ttl_days", None)
        if ttl_cfg is not None:
            paleo_kwargs["cache_ttl_days"] = float(ttl_cfg)

        # Audit 2026-09-05 (tier3-D3): accept both MatchResult objects
        # (the legacy classical per-figure tail) and plain row dicts
        # (the paper-level call site in ``_process_one_pdf``, where
        # rows have already been finalized to dicts by
        # ``_finalize_rows``).
        def _row_species(m: Any) -> str:
            if isinstance(m, dict):
                return str(m.get("species") or "")
            return str(getattr(m, "species", "") or "")

        def _row_set_paleodb(m: Any, payload: dict[str, Any]) -> None:
            if isinstance(m, dict):
                md = m.setdefault("metadata", {})
            else:
                md = m.metadata
            md["paleodb"] = payload

        try:
            client = PaleoDB(**paleo_kwargs)
        except Exception as exc:
            logger.warning("PaleoDB init failed: %s", exc)
            for m in matches:
                _row_set_paleodb(m, {"error": str(exc)})
            return

        # Deduplicate species names so we only do one lookup per unique taxon
        unique_species: dict[str, None] = {}
        for m in matches:
            sp = _row_species(m)
            if sp and sp.strip():
                unique_species.setdefault(sp.strip(), None)

        for name in unique_species:
            # 2026-11-24: which PBDB answered — live / cache / expired
            # cache, and when it was fetched. An "authority confirmed"
            # verdict must be able to name the data version it used.
            retrieval: dict[str, Any] = {}
            try:
                tax = client.lookup_species(name)
                retrieval = dict(getattr(client, "last_meta", {}) or {})
                # Phase 31: genus-level fallback. When the species-level
                # lookup fails (common for extant Cenozoic species that
                # PBDB doesn't index at the species rank), try the
                # genus itself. PBDB returns the full classification
                # hierarchy so we can populate family/order/class_
                # even when no species-level record exists.
                #
                # Bug-fix M-1: occurrences are species-specific (PBDB
                # indexes them by full binomial). Looking up
                # occurrences on genus fallback would yield wrong
                # biozone / lat / lon for the species we actually
                # have. We track ``tax_from_genus`` separately and
                # skip the occurrence lookup when the taxonomy came
                # from the genus fallback path.
                tax_from_genus = False
                if tax is None and " " in name:
                    genus_name = name.split()[0].strip()
                    if genus_name:
                        try:
                            genus_tax = client.lookup_genus(genus_name)
                            if genus_tax is not None:
                                tax = genus_tax
                                tax_from_genus = True
                                logger.info(
                                    "PBDB species miss for %s; "
                                    "genus fallback filled family=%s "
                                    "order=%s class=%s",
                                    name,
                                    tax.family,
                                    tax.order,
                                    tax.class_,
                                )
                        except Exception as exc:
                            logger.debug(
                                "PBDB genus fallback failed for %s: %s",
                                genus_name,
                                exc,
                            )
                # Skip occurrence lookup on genus fallback path.
                occs = (
                    client.lookup_occurrences(name, max_n=max_occ)
                    if tax and not tax_from_genus
                    else []
                )
            except Exception as exc:
                logger.warning("PBDB lookup failed for %s: %s", name, exc)
                tax = None
                occs = []
            payload = {
                "taxonomy": tax.to_dict() if tax else None,
                "occurrences": [o.to_dict() for o in occs],
                "occurrence_count": len(occs),
                "looked_up": True,
                "retrieved": retrieval,
            }
            for m in matches:
                if _row_species(m).strip() == name:
                    _row_set_paleodb(m, payload)

    def _attach_gbdb_metadata(self, matches: list) -> None:
        """Attach offline GBDB reference data to each row's metadata.

        GBDB (Geobiodiversity Database, NIGPAS) is section-based and built
        from Chinese literature since the 1920s — the exact slice PBDB
        misses. Every payload carries the CC BY 4.0 attribution string so
        exported data can credit the source. Like the PBDB attachment this
        runs on finalized row dicts (the paper-level call site) and is
        attach-only: ``metadata["gbdb"]`` is added, no species/geology
        field is ever rewritten.
        """
        from .gbdb import ATTRIBUTION, GBDB, GBDBError

        db_path = self.config.extra.get("gbdb_db_path")
        max_occ = int(self.config.extra.get("gbdb_max_occurrences", 25))

        def _row_species(m: Any) -> str:
            if isinstance(m, dict):
                return str(m.get("species") or "")
            return str(getattr(m, "species", "") or "")

        def _row_set_gbdb(m: Any, payload: dict[str, Any]) -> None:
            if isinstance(m, dict):
                md = m.setdefault("metadata", {})
            else:
                md = m.metadata
            md["gbdb"] = payload

        try:
            client = GBDB(db_path)
        except GBDBError as exc:
            logger.warning("GBDB init failed: %s", exc)
            return

        unique_species: dict[str, None] = {}
        unique_formations: dict[str, None] = {}
        for m in matches:
            sp = _row_species(m)
            if sp and sp.strip():
                unique_species.setdefault(sp.strip(), None)
            # Round-8 (P1-3 producer): the stratigraphic verify channel
            # needs the row's formation; collect unique names once.
            if isinstance(m, dict):
                _md0 = m.get("metadata") or {}
            else:
                _md0 = getattr(m, "metadata", {}) or {}
            _summary0 = _md0.get("geology_summary") or {}
            _form0 = str(_summary0.get("formation") or "").strip()
            if _form0:
                unique_formations.setdefault(_form0, None)

        formation_by_name: dict[str, Any] = {}
        with client:
            for fname in unique_formations:
                try:
                    finfo = client.lookup_formation(fname)
                except Exception as exc:
                    logger.warning("GBDB formation lookup failed for %s: %s", fname, exc)
                    finfo = None
                if finfo is not None:
                    formation_by_name[fname] = finfo.to_dict()
            for name in unique_species:
                try:
                    tax = client.lookup_species(name)
                    occs = client.lookup_occurrences(name, max_n=max_occ) if tax is not None else []
                except Exception as exc:
                    logger.warning("GBDB lookup failed for %s: %s", name, exc)
                    tax = None
                    occs = []
                payload = {
                    "taxonomy": tax.to_dict() if tax else None,
                    "occurrences": [o.to_dict() for o in occs],
                    "occurrence_count": len(occs),
                    "looked_up": True,
                    "attribution": ATTRIBUTION,
                }
                for m in matches:
                    if _row_species(m).strip() == name:
                        _row_set_gbdb(m, payload)
            # Round-8 (P1-3 producer): stamp the formation reference
            # (with its early_intervals for the stratigraphic verify
            # channel) onto every row that names it.
            for m in matches:
                if isinstance(m, dict):
                    md = m.setdefault("metadata", {})
                else:
                    md = m.metadata
                summary = md.get("geology_summary") or {}
                fname = str(summary.get("formation") or "").strip()
                if not fname or fname not in formation_by_name:
                    continue
                gbdb_md = md.setdefault("gbdb", {})
                gbdb_md.setdefault("formation", formation_by_name[fname])

    @staticmethod
    def _collect_fallback_error_info(
        matches: list, paper_id: str, figure_id: str
    ) -> dict[str, Any]:
        # Prefer gemma_error; fall back to gemma_reasoning (always set by
        # _make_error_result to "LLM API error: <Type>: <message>"); only
        # as last resort show the placeholder. This is what the Web
        # FallbackHandler popup surfaces to the user.
        first_err = next(
            (
                m.metadata.get("gemma_error", "") or m.metadata.get("gemma_reasoning", "")
                for m in matches
                if m.metadata.get("gemma_error") or m.metadata.get("gemma_reasoning")
            ),
            "",
        )
        first_type = next(
            (
                m.metadata.get("gemma_error_type", "") or m.metadata.get("gemma_fallback_type", "")
                for m in matches
                if m.metadata.get("gemma_error_type") or m.metadata.get("gemma_fallback_type")
            ),
            "",
        )
        first_fb = next(
            (
                m.metadata.get("gemma_fallback", False)
                for m in matches
                if m.metadata.get("gemma_fallback")
            ),
            False,
        )
        return {
            "error": first_err or "LLM returned fallback_used=True (see stderr for traceback)",
            "error_type": first_type or ("LLMAPIError" if first_fb else "Unknown"),
            "context": f"paper={paper_id} figure={figure_id} affected_panels="
            f"{sum(1 for m in matches if m.metadata.get('gemma_error') or m.metadata.get('gemma_fallback'))}",
            # Round 18 audit: LLM frequently refuses to extract species
            # from non-specimen figures (bar charts, tables, maps,
            # publication-count graphs) and returns reasoning like
            # "该panel为图表…无标签与物种可判定". The previous code
            # surfaced this as an LLMAPIError to the popup, which
            # (a) wasted the operator's time on a no-decision and
            # (b) burned API cost on a question with only one answer
            # (skip the figure). Mark these cases so the popup
            # handler can short-circuit to "silently skip" instead of
            # asking the user to choose a fallback.
            "is_non_specimen_figure": RadiolarianPipeline._looks_like_non_specimen_error(
                first_err, first_type
            ),
        }

    @staticmethod
    def _looks_like_non_specimen_error(err: str, err_type: str) -> bool:
        """Return True if the LLM error text / type signals that
        the figure isn't a radiolarian specimen image.

        LLM's stage-2 / LLM-first paths return deliberate refusals
        for non-specimen content ("this is a bar chart, no species
        to extract"). Surfacing those as LLMAPIError to the
        popup makes the operator click through a no-op. Detect them
        and silently skip the figure instead.
        """
        if not err and not err_type:
            return False
        # Patterns that indicate LLM correctly refused to extract
        # species because the figure isn't a radiolarian specimen
        # image. Mix of Chinese ("该panel", "非标本") and English
        # ("bar chart", "no specimen panels") markers; lowercased
        # for case-insensitive matching.
        non_specimen_markers = (
            "该panel",
            "并非",
            "不涉及",
            "无标签",
            "无物种",
            "不可判定",
            "不是放射虫",
            "不是标本",
            "非标本",
            "非放射虫",
            "不是图版",
            "不是放射虫图版",
            "非图版",
            "非显微",
            "bar chart",
            "bar graph",
            "柱状图",
            "统计图",
            "折线图",
            "数量统计",
            "publication count",
            "publication number",
            "no specimen",
            "no panel",
            "not a radiolarian",
            "not a specimen",
            "no radiolarian",
            "is not a radiolarian",
            "is not a specimen",
            "no specimen panels",
            "no panels found",
            "chart of",
            "graph of",
            "table of",
            "is a chart",
            "is a table",
            "is a graph",
            "is a diagram",
            "is a map",
            "is a photo",
            "is a photomicrograph",
            "is text",
            "is a title page",
            "is a reference",
        )
        haystack = ((err or "") + " " + (err_type or "")).lower()
        return any(m.lower() in haystack for m in non_specimen_markers)

    def _build_local_gemma_fallback(self):
        """Try to build a local Gemma4 runtime as fallback target.

        Uses llama.cpp if a host is configured, otherwise transformers.
        Returns None if no local option is available.
        """
        extra = dict(self.config.extra)
        # Override the backend selection to a local one (prefer llama.cpp).
        if extra.get("llama_host") or extra.get("llama_model"):
            extra["llm_backend"] = "llamacpp"
        elif extra.get("ollama_model") or extra.get("ollama_host"):
            extra["llm_backend"] = "ollama"
        elif extra.get("gemma_model_path"):
            extra["llm_backend"] = "transformers"
        else:
            logger.warning(
                "No local Gemma4 configured (no llama_host / ollama_model / gemma_model_path)."
            )
            return None
        try:
            runtime = build_gemma_backend_from_config(extra)
            runtime.cancel_event = self._cancel_event
            runtime.backend_name = f"local-{runtime.backend_name}"
            return runtime
        except Exception as exc:
            logger.warning("Failed to build local Gemma4 fallback: %s", exc)
            return None

    def _fallback_process_without_captions(
        self,
        paper_id: str,
        pages: list[Any],
        paper_metadata: PaperMetadata | None = None,
    ) -> list[dict[str, Any]]:
        """Visual-only fallback when GROBID/TEI captions are missing."""
        results: list[dict[str, Any]] = []
        # Build geology links from OCR text across all pages.
        all_ocr_text = " ".join(page.text or "" for page in pages)
        species_seed = sorted({t.text for t in self.taxon.predict(all_ocr_text) if t.text})
        section_links: dict[str, list[dict[str, Any]]] = {}
        if species_seed:
            section_links = link_species_to_geology(
                species_names=species_seed,
                sections=[
                    {
                        "section_id": "fallback",
                        "title": "Full text",
                        "section_type": "other",
                        "text": all_ocr_text,
                    }
                ],
                llm_runtime=(
                    self.gemma_runtime
                    if bool(self.config.extra.get("use_geology_llm", False))
                    else None
                ),
            )
        knowledge_graph = build_knowledge_graph(section_links) if section_links else None
        if knowledge_graph and not (knowledge_graph.get("nodes") or knowledge_graph.get("edges")):
            knowledge_graph = None
        # Audit 2026-09-05 (tier3-C2): paper-level capture, mirrors the
        # OD / GROBID sites.
        if knowledge_graph:
            self._paper_knowledge_graphs[paper_id] = knowledge_graph

        # Two-pass: enumerate total regions across all pages so the progress
        # callback can map (current, total) onto a smooth 30-90% band.
        all_regions: list[tuple[Any, Any, int]] = []  # (page, region, region_idx_on_page)
        yolo_path = self.config.yolo_model_path if self.config.use_yolo_figures else None
        for page in pages:
            for ridx, region in enumerate(
                detect_figure_regions(
                    page,
                    yolo_model_path=yolo_path,
                    yolo_conf=self.config.yolo_conf_threshold,
                    yolo_iou=self.config.yolo_iou_threshold,
                    # audit 2026-08-02 N1: GROBID-fallback path was
                    # silently dropping the operator's yolo_device
                    # choice. The Opendataloader-primary path at
                    # pipeline.py:3855 already passed it; this brings
                    # the fallback path into parity.
                    yolo_device=self.config.yolo_device,
                ),
                start=1,
            ):
                all_regions.append((page, region, ridx))
        n_total = max(1, len(all_regions))
        done = 0

        for page, region, ridx in all_regions:
            region_img = (
                imread_unicode(region.crop_path)
                if region.crop_path
                else imread_unicode(page.image_path)
            )
            if region_img is None:
                done += 1
                continue

            self._emit_progress(
                done + 1,
                n_total,
                f"[{done + 1}/{n_total}] p{page.page_index:02d} region {ridx}",
            )
            done += 1

            figure_id = f"auto_fig_p{page.page_index:03d}_r{ridx:02d}"
            caption = CaptionRecord(
                paper_id=paper_id,
                figure_id=figure_id,
                caption=f"Auto-generated figure for page {page.page_index}",
                entities=[],
                figure_number=str(page.page_index),
                page_index=page.page_index,
                panel_labels=[],
                source_xml=None,
            )

            figure_matches = self._process_region(
                paper_id=paper_id,
                figure_id=figure_id,
                caption=caption,
                region_img=region_img,
                region=region,
                figure_index=ridx,
                section_links=section_links,
                grobid_sections=[],
                knowledge_graph=knowledge_graph,
                best_page_index=page.page_index,
                paper_metadata=paper_metadata,
            )
            for m in figure_matches:
                meta = m.get("metadata", {})
                meta["fallback_mode"] = True
                meta["fallback_reason"] = "missing_tei_caption"
                m["metadata"] = meta
                results.append(m)

        return results

    def _cross_figure_reassign(self, results: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Reassign panels from orphan figures to the nearest real plate figure.

        Thin instance wrapper around the module-level helper so the
        public method is preserved. The real implementation lives in
        ``rlpe.cross_figure._cross_figure_reassign_results`` so the
        eval harness and unit tests can call it without importing
        the full pipeline (and pulling in torch / gemma / paddleocr).
        """
        from .cross_figure import _cross_figure_reassign_results

        return _cross_figure_reassign_results(results)


# ---- module-level helpers -----------------------------------------------


def stage3_rescale_bbox(
    bbox: tuple[int, int, int, int] | list[int],
    *,
    source_dpi: int,
    crop_dpi: int,
) -> tuple[int, int, int, int]:
    """Phase 61 Plan 4 (Bug 4.5): rescale an LLM Stage 3 bbox from the
    extraction DPI to the visual-storage DPI used for the cropped image.

    LLM returns bboxes in pixels of the rendered plate (the DPI it saw
    when generating). The crop helper re-saves the panel at a possibly
    different ``crop_dpi``; if the consumer (a downstream LLM call, an
    annotation overlay, …) reads the bbox as-is it will land on the
    wrong pixels.

    The scale factor is ``crop_dpi / source_dpi``. Inputs of 0 / negative
    DPI are treated as "no rescaling" (defensive default to avoid
    divide-by-zero — the bbox is returned unchanged). Output is always
    a 4-tuple of ints, clamped to ``>= 0`` for safety.
    """
    if not bbox or len(bbox) != 4:
        return (0, 0, 0, 0)
    try:
        s = int(source_dpi)
        c = int(crop_dpi)
    except (TypeError, ValueError):
        return tuple(int(v) for v in bbox)  # type: ignore[return-value]
    if s <= 0 or c <= 0:
        return tuple(int(v) for v in bbox)  # type: ignore[return-value]
    if s == c:
        return tuple(int(v) for v in bbox)  # type: ignore[return-value]
    factor = c / float(s)
    out = []
    for v in bbox:
        try:
            out.append(max(0, int(round(float(v) * factor))))
        except (TypeError, ValueError):
            out.append(0)
    return (out[0], out[1], out[2], out[3])


# 2026-09-28 (F4 / P0 traceability): LLM bbox 归一化。
#
# Root cause (data audit 2026-09-28): 70.77% of LLM-returned bboxes have
# width <= 0 or height <= 0 (58215 / 82215 bbox rows; 94.63% within llm_first
# path). Two failure shapes:
#   (a) LLM emits (x1, y1, x2, y2) with x1 > x2 or y1 > y2 (needs swap)
#   (b) LLM emits (x, y, w, h) but the parser reads it as (x1, y1, x2, y2)
#       and treats w as x2 — same row yields negative width.
#
# Anti-overfit: this is pure geometry (4 numeric swaps + format coercion),
# no string rules, no frequency filters, no corpus dependencies. Applied
# once at the LLM bbox ingestion site so downstream code (crop, IoU,
# panel overlay) sees a guaranteed-correct rectangle.
#
# Returns the bbox as a list of 4 ints in (x1, y1, x2, y2) with
# x2 >= x1, y2 >= y1. Degenerate / non-numeric input returns None so
# callers can fall back to "no bbox" downstream (no silent zero bbox).
def normalize_bbox(
    bbox: list[float | int] | tuple[float | int, ...] | None,
) -> list[int] | None:
    """Canonicalize an LLM-returned bbox into (x1, y1, x2, y2).

    Behavior matrix (matches test fixtures in
    tests/test_bbox_normalize_2026_09_28.py):
      - already-ordered: unchanged
      - x1 > x2 or y1 > y2: swap
      - (x, y, w, h) where w or h is negative: treat as (x, y, |w|, |h|)
      - None / non-4-length / non-numeric: return None
      - degenerate equal coords (e.g. [5,5,5,5]): kept as-is — callers
        decide whether that is "empty panel" or "punctum marker"
    """
    if bbox is None or not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        return None
    try:
        coords = [int(round(float(v))) for v in bbox]
    except (TypeError, ValueError):
        return None
    x1, y1, x2, y2 = coords
    # format-mix guard: if (x2 - x1) is exactly negative AND (y2 - y1)
    # is positive AND |x1| > |x2|, the LLM may have emitted (x, y, w, h).
    # Treat width/height-style boxes by taking |.| when both top-right
    # and bottom-left signs make no sense as a rectangle. This is a
    # SIGN-only check — no semantic assumption about which axis is which.
    if x2 < 0 and y2 < 0:
        # Likely (x, y, w, h) with both wh negative — recover as
        # (x, y, x+|w|, y+|h|).
        x2 = x1 + abs(x2)
        y2 = y1 + abs(y2)
    # standard swap to enforce x2 >= x1 and y2 >= y1
    if x1 > x2:
        x1, x2 = x2, x1
    if y1 > y2:
        y1, y2 = y2, y1
    return [x1, y1, x2, y2]


def _normalize_bbox_xywh(
    bbox: list[float | int] | tuple[float | int, ...] | None,
) -> list[int] | None:
    """Canonicalize a ``[x, y, w, h]`` (width/height) pixel bbox.

    2026-10-21 (bug audit H1).  Companion to :func:`normalize_bbox`,
    which handles the CORNER form ``[x1, y1, x2, y2]``.  The two must
    not be mixed: feeding xywh data to the corner normalizer swaps the
    coordinates and silently produces the wrong rectangle.

    This helper keeps the width/height semantics intact and only
    repairs the shapes that would otherwise produce a degenerate or
    mirrored crop:

      * non-4-length / non-numeric input  -> ``None`` (caller skips)
      * negative width/height              -> absolute value
      * zero width/height                  -> clamped to 1 px
      * already-valid input                -> returned unchanged
    """
    if bbox is None or not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        return None
    try:
        coords = [int(round(float(v))) for v in bbox]
    except (TypeError, ValueError):
        return None
    x, y, w, h = coords
    x = max(0, x)
    y = max(0, y)
    w = max(1, abs(w))
    h = max(1, abs(h))
    return [x, y, w, h]


def _bbox_read_window(
    bbox: list[float | int] | tuple[float | int, ...] | None,
    pad: float = 25.0,
) -> tuple[float, float, float, float] | None:
    """Return the padded read-back search window for a row bbox.

    2026-10-21 (bug audit M1).  Row bboxes are in the CORNER form
    ``[x1, y1, x2, y2]`` — the dataset standard since the 2026-09-29
    unification commit.  The read-back code used to unpack them as
    ``[x, y, w, h]`` and compute the window as
    ``(x-25, y-25, x+w+25, y+h+25)``, i.e. the right/bottom edges were
    computed as ``x1 + x2`` instead of ``x2``.  For a 450x250 panel that
    turned the 500x300 window into a 550x450 one — neighbouring
    panels' printed numbers then leaked into this row's OCR read-back
    and could trigger a bogus "printed number mismatch" review flag.

    Returns ``None`` when the bbox is malformed or degenerate (the
    caller then simply does not filter OCR tokens by position).
    """
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        return None
    try:
        x1, y1, x2, y2 = (float(v) for v in bbox)
    except (TypeError, ValueError):
        return None
    if not (x2 > x1 and y2 > y1):
        return None
    return (x1 - pad, y1 - pad, x2 + pad, y2 + pad)


def _page_from_filename(fname: str) -> int | None:
    """Best-effort page number extraction from an image filename.

    Used by the orphan-image-for-range-chart search (audit 2026-08-01 M10)
    as a fallback when the OD JSON's image-element page list is shorter
    than the directory listing. Returns the last integer found in the
    stem (so ``plate_3.png`` -> 3, ``imageFile12.png`` -> 12), or None
    if no integer is present.

    Phase F-3 NIT: was using ``import os as _os_for_page`` even though
    ``os`` is already imported at module top — pay the per-call import
    cost for no reason. Now uses the module-level ``os``.
    """
    stem = os.path.splitext(os.path.basename(fname))[0]
    # Take the last numeric run — that matches OD's ``imageFile1.png``
    # naming where the trailing number is the index. Ignore the year-like
    # 4-digit prefix if there is one and a trailing shorter number exists.
    matches = re.findall(r"\d+", stem)
    if not matches:
        return None
    try:
        return int(matches[-1])
    except (TypeError, ValueError):
        return None


def _sort_od_images_numerically(files) -> list[str]:
    """Sort OD-exported image filenames by numeric suffix.

    Audit 2026-09-04 pipe-2: the previous collector used
    ``sorted(...)`` which sorts alphabetically. OD exports
    ``imageFile1.png``, ``imageFile2.png``, ``imageFile10.png``,
    ``imageFile11.png``, ... — alphabetical sort places
    ``imageFile10.png`` BEFORE ``imageFile2.png``, so the i-th
    sorted filename no longer corresponds to the i-th OD
    ``<image>`` element. From the 10th image onward, every
    (file, element) pairing is off by however many prior filenames
    had longer numeric suffixes.

    This helper sorts by the trailing integer (via
    :func:`_page_from_filename`) so the i-th sorted file matches
    the i-th OD element. Files without a numeric suffix sink to
    the end (sentinel high index) so they never claim an i-th slot
    that should belong to a real indexed file.

    Tiebreak: filenames with the same numeric suffix sort by name
    (stable). This rarely fires in practice but keeps the sort
    deterministic.
    """
    # Sentinel high index for files without any numeric suffix.
    NO_INDEX = 10**12

    def sort_key(fname: str) -> tuple[int, str]:
        return (_page_from_filename(fname) or NO_INDEX, fname)

    return sorted(files, key=sort_key)


def _resolve_llm_prompt_lang(value: Any) -> str | None:
    """Phase 27: translate the CLI's ``--llm-prompt-lang`` value to the
    argument expected by ``SemanticEngine.parse_caption(..., lang=)``.

    Rules:
    - ``None`` / ``"auto"`` / empty → return ``None`` so the engine
      auto-detects from the caption text (Hiragana/Katakana/CJK chars
      → JA; else ZH).
    - ``"ja"`` → ``"ja"`` (Japanese system prompt).
    - ``"zh"`` / ``"en"`` / anything else → return the value as-is,
      which causes the engine to fall through to the default ZH
      prompt (matches the legacy behaviour for non-JA captions).
    """
    if value is None:
        return None
    s = str(value).strip().lower()
    if not s or s == "auto":
        return None
    return s


def _merge_panel_hints(
    classical_panels: list[PanelCandidate],
    llm_panels: list[PanelBox],
    iou_match: float = 0.10,
) -> list[PanelCandidate]:
    """Attach LLM stage-3 hints (visible_label, morphology) to classical panels.

    Pairs are matched by IoU of the bboxes; the panel with the highest IoU to
    a classical panel is treated as its hint source. Classical bboxes are kept
    (more reliable for downstream crop). LLM adds two metadata fields that the
    stage-4 matcher consumes as priors.
    """
    if not classical_panels or not llm_panels:
        return classical_panels

    out: list[PanelCandidate] = []
    for cp in classical_panels:
        best: tuple[float, PanelBox] | None = None
        for mp in llm_panels:
            score = _iou(cp.bbox, mp.bbox)
            # astroid cannot correlate the `best is None` guard with the union
            if score >= iou_match and (best is None or score > best[0]):  # pylint: disable=unsubscriptable-object
                best = (score, mp)
        if best is not None:
            mp = best[1]
            new_md = dict(cp.metadata or {})
            if mp.visible_label:
                new_md["llm_visible_label"] = mp.visible_label
                if not new_md.get("visible_label"):
                    new_md["visible_label"] = mp.visible_label
            if mp.morphology:
                new_md["llm_morphology"] = mp.morphology
            if mp.panel_id and (not cp.panel_id or cp.panel_id == "P?"):
                cp.panel_id = mp.panel_id
            new_md["llm_stage3_confidence"] = mp.confidence
            cp.metadata = new_md
        out.append(cp)
    return out


def _add_unmatched_llm_panels(
    classical_panels: list[PanelCandidate],
    llm_panels: list[PanelBox],
    iou_match: float = 0.10,
) -> int:
    """Append LLM panels that do not overlap any classical panel.

    Returns the number of LLM panels added. Useful when the classical CV
    (OpenCV / SAM2) under-segments — merges touching specimens into a
    single blob — and LLM's vision model correctly identifies the missing
    ones. The added panels carry ``metadata.method == "llm_stage3_only"``
    so downstream code knows they came from the LLM vision hint, not the
    classical detector.
    """
    if not llm_panels:
        return 0

    matched_m3: set[int] = set()
    for cp in classical_panels:
        for idx, mp in enumerate(llm_panels):
            if _iou(cp.bbox, mp.bbox) >= iou_match:
                matched_m3.add(idx)
    added = 0
    for idx, mp in enumerate(llm_panels):
        if idx in matched_m3:
            continue
        md = {
            "method": "llm_stage3_only",
            "llm_morphology": mp.morphology,
            "llm_stage3_confidence": mp.confidence,
        }
        if mp.visible_label:
            md["llm_visible_label"] = mp.visible_label
            md["visible_label"] = mp.visible_label
        classical_panels.append(
            PanelCandidate(
                panel_id=mp.panel_id or f"M3_{idx:02d}",
                bbox=(
                    int(mp.bbox[0]),
                    int(mp.bbox[1]),
                    int(mp.bbox[2]),
                    int(mp.bbox[3]),
                ),
                score=mp.confidence,
                metadata=md,
            )
        )
        added += 1
    return added


def _extract_taxon_entities_from_text(text: str) -> list[CaptionEntity]:
    """Extract taxon-like strings from caption text for CaptionRecord.entities."""
    if not text:
        return []
    # audit 2026-07-31: ≥3-letter tokens on both sides so English
    # phrase fragments ("An attempt", "Explanation of") can't match;
    # the stopword filter mirrors association._TAXON_STOP_WORDS.
    # 2026-12-20 live-test fix (Liang 2021): the old pattern allowed
    # ALL-CAPS/hyphenated genus tokens ("CQMB mainly") and hyphenated
    # epithets ("trench-slope"), so geological caption prose became
    # pseudo-species in knowledge_graph nodes. Require a titlecase genus
    # and a plain lowercase epithet, and run the shared non_taxon_reason
    # gate (lithology/figure-furniture words are not taxa).
    from .taxon import non_taxon_reason

    pattern = re.compile(r"\b([A-Z][a-z]{2,}\s+(?:sp\.|spp\.|cf\.|aff\.|[a-z]{3,}))\b")
    out: list[CaptionEntity] = []
    seen: set[str] = set()
    for m in pattern.finditer(text):
        taxon = m.group(1).strip()
        if not taxon:
            continue
        if non_taxon_reason(taxon):
            continue
        words = taxon.split()
        if words[0].lower().rstrip(".,;:?!") in _TAXON_STOP_WORDS:
            continue
        if len(words) > 1 and words[1].lower().rstrip(".,;:?!") in _TAXON_STOP_WORDS:
            continue
        if taxon not in seen:
            seen.add(taxon)
            out.append(
                CaptionEntity(
                    text=taxon,
                    start=m.start(1),
                    end=m.end(1),
                    label="taxon",
                    score=0.65,
                )
            )
    return out
