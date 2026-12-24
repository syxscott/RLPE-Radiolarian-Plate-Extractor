from __future__ import annotations

import logging as _logging
import re as _re
import sys as _sys
from pathlib import Path as _Path
from typing import Any as _Any

try:
    import fitz
except Exception:  # pragma: no cover
    fitz = None  # type: ignore[assignment]

from ._opendataloader.caption_text import (
    _CAPTION_DEDUP_BLANK_LINE_RE,
    _CAPTION_DEDUP_MARKER_RE,
    _CAPTION_DEDUP_TRAILING_PUNCT,
    _CAPTION_LABEL_GROUP_RE,
    _CAPTION_TRAILING_INCOMPLETE_RE,
    _FIG_NUM_TOKEN_RE,
    _FIG_PREFIX_RE,
    _FIG_TOKEN_RE,
    _NEW_CAPTION_START_RE,
    _caption_expects_continuation,
    _caption_marker_key,
    _caption_segments,
    _dedup_caption_text,
    _normalize_caption_for_dedup,
    _normalize_od_caption_text,
    _segments_from_cuts,
    _stitch_caption_blocks,
)
from ._opendataloader.captions import (
    _AUTHOR_CITATION_WORDS,
    _BINOMIAL_CLAUSE_RE,
    _FIG_CAPTION_RE,
    _FIG_HEAD_ACRONYM_ALLOW,
    _FIG_HEAD_AUTHOR_CITE_RE,
    _FIG_NUM_RE,
    _FIGS_CAPTION_RE,
    _ITEM_MARK_RE,
    _PLATE_INLINE_REF_RE,
    _PLATE_REF_RE,
    _ROMAN_TO_INT,
    _SPECIES_NAME_RE,
    _bind_journal_cross_page_captions,
    _collect_following_text,
    _fig_numbers_from_ref,
    _find_plate_captions,
    _harvest_inline_plate_refs,
    _is_running_header_footer,
    _looks_like_author_citation,
    _looks_like_fig_caption,
    _page_text_by_number,
    _plate_number_from_match,
    _roman_numerals_up_to,
    _strip_running_header_lines,
    _try_decode_font_shift,
)
from ._opendataloader.extractor import (
    ExtractorCoreMixin,
)
from ._opendataloader.figures import (
    FigureExtractionMixin,
    _bbox_bottom,
    _bbox_of_element,
    _build_figures_from_plate_captions,
    _collect_images_from_output_dir,
    _find_nearest_caption,
    _images_within_page_range,
    _resolve_image_paths,
    _select_caption_adjacent_image,
)
from ._opendataloader.json_tree import (
    _bbox_distance,
    _bbox_left,
    _bbox_top,
    _collect_images,
    _images_page_index,
    _iter_all_elements,
    _load_json,
    _merge_nearby_images,
    _union_bbox,
)
from ._opendataloader.metadata import (
    _ABSTRACT_MARKERS,
    _AUTHOR_NAME_RE,
    _COORD_RE,
    _DOI_RE,
    _GEO_CONTENT_MIN_CHARS,
    _GEO_CONTENT_MIN_SIGNALS,
    _INTRO_MARKERS,
    _YEAR_RE,
    _extract_fulltext_sections,
    _extract_paper_metadata_from_json,
    _geology_content_signals,
    _infer_section_type,
    _is_plausible_person_name,
    _looks_like_author_block,
    _paragraphs_in_order,
    _parse_od_authors,
    _split_authors,
    _strip_author_affiliation,
)
from ._opendataloader.ocr import (
    _DEFAULT_OCR_FULL_PAGE_ZOOM,
    _OCR_MAX_SIDE_PX,
    OCRCcaptionMixin,
    _downscale_for_ocr,
    _normalise_ocr_lang,
    _ocr_caption_band,
    _ocr_full_page,
    _ocr_full_page_zoom,
)
from ._opendataloader.rescue import (
    _RESCUE_CAPTION_MARKER_RE,
    _RESCUE_CLAUSE_LIST_RE,
    OrphanPlateRescueMixin,
    _rescue_missing_images,
    _rescue_orphan_plate_pages_marker_check,
)
from ._opendataloader.rescue import _rescue_unmatched_captions as _rescue_unmatched_captions_impl
from ._opendataloader.runner import (
    OpenDataLoaderRunnerMixin,
    _rescue_ocr_worker_cli,
    _run_rescue_ocr_batch,
)
from ._opendataloader.types import (
    FigureCaptionPair,
    OpenDataLoaderResult,
)
from .paper_metadata_cleanup import is_cover_boilerplate
from .types import PaperMetadata
from .utils import ensure_dir, stable_id

logger = _logging.getLogger(__name__)

# Preserve the historical qualified names used by reprs and pickles.
FigureCaptionPair.__module__ = __name__
OpenDataLoaderResult.__module__ = __name__

# Caption patterns remain defined here because they are part of the historical
# module surface and several downstream source guards inspect this facade.
_PLATE_CAPTION_RE = _re.compile(
    r"^\s*(?:Explanation\s+of\s+)?Plate\s+"
    # 2026-10-25 (round-6 P2): the Roman group was a fixed alternation
    # capped at XIV — monographs with 15+ Roman-numbered plates (common
    # in the older radiolarian literature) never matched. General I/V/X
    # sequence, resolved (and bounded) by _ROMAN_TO_INT below.
    r"(?:(\d+)|([IVX]{1,6}))\b",
    _re.IGNORECASE,
)


_JA_PLATE_CAPTION_RE = _re.compile(
    # Bug-fix H-4: JA regex no longer accepts 圖版 (traditional ZH).
    # Traditional ZH papers (e.g. Taiwan/Hong Kong) now route
    # through the ZH dispatcher instead of being captured by JA.
    r"^\s*(?:説明\s*)?図版\s*(?:[IVX]+|No\.?\s*)?(\d+)\s*[\.:]?\s*",
)
_JA_FIG_CAPTION_RE = _re.compile(
    r"^\s*図\s*(\d+)([a-z]?)\s*([.\s])\s*(\S)",
)


_ZH_PLATE_CAPTION_RE = _re.compile(
    r"^\s*(?:说明\s*)?(?:图版|圖版)\s*(?:[IVX]+|No\.?\s*)?(\d+)\s*[\.:]?\s*",
)
_ZH_FIG_CAPTION_RE = _re.compile(
    # Bug-fix M-3: capture sub-figure letter (e.g. 圖1a) the same
    # way the JA regex does, so ZH papers with figure sub-letters
    # don't fall through to body-text rejection.
    r"^\s*(?:图|圖)\s*(\d+)([a-z]?)\s*([.\s])\s*(\S)",
)


def _is_caption_kind_marker(low: str) -> bool:
    """Return True if ``low`` (caption text, lowercased) starts with a kind
    marker we route on.

    Phase 27: extended from the original English-only ``startswith("fig.")``
    check to also accept the single-char JA figure marker ``図``. Used in
    both ``_extract_unpaired_captions`` (line 359 area) and
    ``_rescue_unmatched_captions`` (line 706 area) so the two sites
    stay in lockstep when adding new languages.

    Phase 30: also accepts the Chinese figure markers ``图`` (simplified)
    and ``圖`` (traditional). Both are different code points but
    share the fig-marker semantics in their respective papers.
    """
    return (
        low.startswith("fig.")
        or low.startswith("figure ")
        or low.startswith("fig ")
        or low.startswith("図")  # JA figure marker (single kanji)
        or low.startswith("图")  # ZH Simplified figure marker
        or low.startswith("圖")  # ZH Traditional figure marker
    )


def _match_caption_kind(content: str) -> tuple[_re.Match[str] | None, str | None]:
    """Match the first supported caption kind in legacy priority order."""
    m = _PLATE_CAPTION_RE.match(content)
    kind = "plate" if m else None
    if not m:
        m = _FIG_CAPTION_RE.match(content)
        kind = "fig" if m else None
    if not m:
        m = _JA_PLATE_CAPTION_RE.match(content)
        kind = "plate" if m else None
    if not m:
        m = _JA_FIG_CAPTION_RE.match(content)
        kind = "fig" if m else None
    if not m:
        m = _ZH_PLATE_CAPTION_RE.match(content)
        kind = "plate" if m else None
    if not m:
        m = _ZH_FIG_CAPTION_RE.match(content)
        kind = "fig" if m else None
    return m, kind


def _is_plate_list_item(_txt: str) -> bool:
    """Return whether a list item carries a Plate-style caption marker."""
    return bool(
        _txt
        and (
            _PLATE_CAPTION_RE.match(_txt)
            or _JA_PLATE_CAPTION_RE.match(_txt)
            or _ZH_PLATE_CAPTION_RE.match(_txt)
        )
    )


def _represented_caption_snippets(existing_figures: list[_Any]) -> set[str]:
    """Collect 60-character prefixes represented by real caption/image pairs."""
    existing_caption_snippets: set[str] = set()
    for fig in existing_figures:
        if isinstance(fig, dict):
            cap = (fig.get("caption_text") or "").strip()
            imgs = fig.get("image_paths") or []
        else:
            cap = (fig.caption_text or "").strip()
            imgs = list(fig.image_paths or [])
        if cap and imgs:
            existing_caption_snippets.add(cap[:60])
    return existing_caption_snippets


def _caption_lookup(captions: list[dict[str, _Any]]) -> dict[str, str]:
    """Build the legacy string-keyed linked-content caption lookup."""
    caption_for_image: dict[str, str] = {}
    for cap in captions:
        linked = cap.get("linked content id")
        if linked is not None:
            caption_for_image[str(linked)] = cap.get("content") or ""
    return caption_for_image


def _linked_caption(caption_for_image: dict[str, str], img_id: _Any) -> str | None:
    """Return the caption linked to an opaque OD image id."""
    return caption_for_image.get(str(img_id)) if img_id is not None else None


def _caption_page_upper_bound(page_lo: int, caption_window: int) -> int:
    """Return the inclusive forward page bound for caption pairing."""
    return page_lo + int(caption_window)


def _within_rescue_window(page_diff: int, caption_window: int) -> bool:
    """Return whether a page distance fits the rescue hard cap."""
    # Rescue hard cap: caption_window * 4.
    max_page_diff = int(caption_window) * 4
    if page_diff > max_page_diff:
        return False
    return True


def _rescue_unmatched_captions(
    pairs: list[FigureCaptionPair],
    kids: list[dict[str, _Any]],
    output_dir: _Path,
    paper_id: str,
) -> list[FigureCaptionPair]:
    """Compatibility wrapper for caption-only stub rescue."""
    return _rescue_unmatched_captions_impl(pairs, kids, output_dir, paper_id)


class OpenDataLoaderExtractor(
    ExtractorCoreMixin,
    OpenDataLoaderRunnerMixin,
    OCRCcaptionMixin,
    OrphanPlateRescueMixin,
    FigureExtractionMixin,
):
    """Wrap opendataloader-pdf to extract figures, captions, and full text."""


__all__ = [
    "_normalise_ocr_lang",
    "logger",
    "FigureCaptionPair",
    "OpenDataLoaderResult",
    "OpenDataLoaderExtractor",
    "_rescue_unmatched_captions",
    "_rescue_missing_images",
    "_load_json",
    "_iter_all_elements",
    "_collect_images",
    "_images_page_index",
    "_merge_nearby_images",
    "_bbox_distance",
    "_union_bbox",
    "_bbox_left",
    "_bbox_top",
    "_OCR_MAX_SIDE_PX",
    "_downscale_for_ocr",
    "_DEFAULT_OCR_FULL_PAGE_ZOOM",
    "_ocr_full_page_zoom",
    "_ocr_full_page",
    "_ocr_caption_band",
    "_PLATE_CAPTION_RE",
    "_roman_numerals_up_to",
    "_ROMAN_TO_INT",
    "_plate_number_from_match",
    "_FIG_CAPTION_RE",
    "_FIGS_CAPTION_RE",
    "_BINOMIAL_CLAUSE_RE",
    "_PLATE_REF_RE",
    "_RESCUE_CAPTION_MARKER_RE",
    "_RESCUE_CLAUSE_LIST_RE",
    "_rescue_orphan_plate_pages_marker_check",
    "_JA_PLATE_CAPTION_RE",
    "_JA_FIG_CAPTION_RE",
    "_ZH_PLATE_CAPTION_RE",
    "_ZH_FIG_CAPTION_RE",
    "_try_decode_font_shift",
    "_is_caption_kind_marker",
    "_PLATE_INLINE_REF_RE",
    "_SPECIES_NAME_RE",
    "_ITEM_MARK_RE",
    "_FIG_NUM_RE",
    "_fig_numbers_from_ref",
    "_collect_following_text",
    "_is_running_header_footer",
    "_page_text_by_number",
    "_strip_running_header_lines",
    "_bind_journal_cross_page_captions",
    "_CAPTION_TRAILING_INCOMPLETE_RE",
    "_NEW_CAPTION_START_RE",
    "_CAPTION_LABEL_GROUP_RE",
    "_FIG_PREFIX_RE",
    "_FIG_NUM_TOKEN_RE",
    "_FIG_TOKEN_RE",
    "_caption_expects_continuation",
    "_normalize_od_caption_text",
    "_stitch_caption_blocks",
    "_CAPTION_DEDUP_MARKER_RE",
    "_CAPTION_DEDUP_BLANK_LINE_RE",
    "_CAPTION_DEDUP_TRAILING_PUNCT",
    "_caption_marker_key",
    "_normalize_caption_for_dedup",
    "_segments_from_cuts",
    "_caption_segments",
    "_dedup_caption_text",
    "_find_plate_captions",
    "_harvest_inline_plate_refs",
    "_AUTHOR_CITATION_WORDS",
    "_FIG_HEAD_AUTHOR_CITE_RE",
    "_FIG_HEAD_ACRONYM_ALLOW",
    "_looks_like_fig_caption",
    "_looks_like_author_citation",
    "_images_within_page_range",
    "_bbox_of_element",
    "_select_caption_adjacent_image",
    "_build_figures_from_plate_captions",
    "_resolve_image_paths",
    "_collect_images_from_output_dir",
    "_find_nearest_caption",
    "_bbox_bottom",
    "_extract_fulltext_sections",
    "_infer_section_type",
    "_GEO_CONTENT_MIN_CHARS",
    "_GEO_CONTENT_MIN_SIGNALS",
    "_COORD_RE",
    "_geology_content_signals",
    "_DOI_RE",
    "_YEAR_RE",
    "_ABSTRACT_MARKERS",
    "_INTRO_MARKERS",
    "_strip_author_affiliation",
    "_AUTHOR_NAME_RE",
    "_is_plausible_person_name",
    "_looks_like_author_block",
    "_parse_od_authors",
    "_split_authors",
    "_paragraphs_in_order",
    "_extract_paper_metadata_from_json",
    "_rescue_ocr_worker_cli",
    "_run_rescue_ocr_batch",
    "fitz",
    "PaperMetadata",
    "ensure_dir",
    "stable_id",
    "is_cover_boilerplate",
    "_match_caption_kind",
    "_is_plate_list_item",
    "_represented_caption_snippets",
    "_caption_lookup",
    "_linked_caption",
    "_caption_page_upper_bound",
    "_within_rescue_window",
]

if __name__ == "__main__":  # pragma: no cover - manual worker entry
    raise SystemExit(_rescue_ocr_worker_cli(_sys.argv[1:]))
