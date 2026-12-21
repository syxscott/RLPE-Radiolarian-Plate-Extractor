from __future__ import annotations

import importlib as _importlib

_compat = _importlib.import_module("rlpe.semantic_engine")

from typing import Any

SECTION_TYPE_BY_FIGURE: dict[str, str] = {
    "plate": "plate_caption",
    "range_chart": "range_chart",
    "map": "location_map",
    "strat_column": "stratigraphic_column",
    "litholog_column": "litholog_column",
    "paleogeographic_map": "paleogeographic_map",
    # Phase 64 Plan B (Task B.3): the four conceptual figure types
    # route to a single ``schematic_geo`` prompt. The section_type
    # value is what downstream exporters see in
    # ``geology_links[].section_type``; we use distinct values so
    # the operator can filter for "this link came from a
    # schematic / diagram / reconstruction / phylogenetic figure"
    # rather than a regular stratigraphic section.
    "schematic": "schematic_figure",
    "diagram": "schematic_figure",
    "reconstruction": "schematic_figure",
    "phylogenetic": "schematic_figure",
}



# Regex-based caption parser. Handles the convention used in most OA
# radiolarian papers, where each clause is "figs X-Y. Species Name" or
# "fig N. Species Name", separated by periods, semicolons, or newlines.
# Same pattern family as the LLM prompt example, but deterministic.
# Range separator: hyphen-minus (-), en-dash (–), or em-dash (—).
# Handles "Fig. 1 Svinitzium cf. kamoense" (cf./aff. mid-binomial),
# "Fig. 4 Hiscocapsa lugeoni" (plain binomial), and
# "Fig. 6 Praewilliriedellum sp." (genus + sp.).
# Common Unicode ligatures that appear in OCR'd caption text from
# OpenDataLoader/GROBID. Normalised to ASCII before regex matching so the
# patterns below stay ASCII-only. Notable: "ﬁgs" (U+FB01 + gs) is the most
# common form seen on radiolarian plate captions — a single-character
# ligature is the difference between a parse success and a silent failure.
_LIGATURE_MAP: dict[str, str] = {
    "ﬀ": "ff",
    "ﬁ": "fi",
    "ﬂ": "fl",
    "ﬃ": "ffi",
    "ﬄ": "ffl",
    "Ĳ": "IJ",
    "ĳ": "ij",
    # Phase 61 Plan 4 (Bug 4.12): common Latin ligatures that appear
    # in European-language species names ("Cœlacanth", "Archæan",
    # "Ĥirnant"). Without these, regex parses miss the tail word and
    # the caption parser returns zero pairs.
    "œ": "oe",
    "Œ": "Oe",
    "æ": "ae",
    "Æ": "Ae",
    "ĥ": "h",
    # Curly quotes / dashes
    "’": "'",
    "‘": "'",
    "“": '"',
    "”": '"',
    "–": "-",
    "—": "-",
    "…": "...",
    " ": " ",
}



def _redact_enrichment_caption(
    page_caption: str | None,
    current_plate_caption: str | None,
    *,
    unrelated_budget: int = 200,
    pad: int = 32,
) -> str:
    """Phase 61 Plan 4 (Bug 4.9): selectively redact a page-level caption
    for the enrichment second pass.

    The Round 7 ``enrich_plate_panels`` call needs to send LLM the page
    caption (which contains captions for *other* plates on the same
    page) plus the image of just the current plate. The historical
    ``api_redacted`` outbound policy truncated the entire payload to
    200 chars via ``_apply_outbound_policy``, which silently dropped
    the *current* plate's species labels when the page caption was
    large.

    This helper identifies the substring of ``page_caption`` that
    matches ``current_plate_caption`` and:
      * preserves that section verbatim (with a small pad on each side
        for context),
      * redacts the rest of the page to ``unrelated_budget`` chars.

    When ``current_plate_caption`` is empty or not found in the page,
    we fall back to a hard 200-char truncation of the whole thing —
    safe but not ideal.
    """
    # audit 2026-08-01 (M9): the helper is called with whatever the OD
    # caption store held, which is not always a ``str`` (None, or a list
    # for multi-block captions). Coerce defensively so a bad caption type
    # degrades to "no context" instead of raising inside the LLM call path.
    if not isinstance(page_caption, str):
        return ""
    if not page_caption:
        return ""
    unrelated_budget = max(0, unrelated_budget)
    pad = max(0, pad)
    if not isinstance(current_plate_caption, str) or not current_plate_caption:
        return page_caption[:unrelated_budget]
    pc = page_caption
    cc = current_plate_caption.strip()
    if not cc:
        return pc[:unrelated_budget]
    # Find the longest exact (case-sensitive) match. Falling back to
    # lower-cased comparison is too risky because two captions on the
    # same page can differ only by species name.
    idx = pc.find(cc)
    if idx < 0:
        # Try a normalised match (collapse whitespace).
        normalised_cc = _compat.re.sub(r"\s+", " ", cc).strip()
        normalised_pc = _compat.re.sub(r"\s+", " ", pc)
        idx = normalised_pc.find(normalised_cc)
        if idx < 0:
            # Can't locate the current plate's caption → hard truncate.
            return pc[:unrelated_budget]
        # Recompute the matching span in the original pc (approximate —
        # text may have multiple spaces). We use the normalised index
        # and search forward for the original substring; the pad
        # windows cover any whitespace drift.
        match_end = idx + len(normalised_cc)
        # Find a unique anchor in the original text by using the first
        # 16 chars of the match as a fingerprint.
        anchor = normalised_cc[:16]
        a_idx = pc.find(anchor)
        if a_idx < 0:
            return pc[:unrelated_budget]
        idx = a_idx
    start = max(0, idx - pad)
    end = min(len(pc), idx + len(cc) + pad)
    matched = pc[start:end]
    # Build the redacted payload: matched section + a redacted
    # surrounding context. Cap the total unrelated text to
    # ``unrelated_budget`` characters so a 50k-char page can't blow the
    # LLM input budget.
    before = pc[:start]
    after = pc[end:]
    before_budget = unrelated_budget // 2
    after_budget = unrelated_budget - before_budget
    before_truncated = before[-before_budget:] if len(before) > before_budget else before
    after_truncated = after[:after_budget] if len(after) > after_budget else after
    return f"{before_truncated}[…redacted…]{matched}[…redacted…]{after_truncated}"



def _normalize_caption_text(text: str) -> str:
    """Normalise ligatures and curly punctuation in a caption to their ASCII
    equivalents before regex matching. Without this, the U+FB01 ligature in
    "ﬁgs" makes ``_CAPTION_CLAUSE_RE`` miss every clause and the parser
    returns zero pairs."""
    if not text:
        return text
    return "".join(_compat._LIGATURE_MAP.get(ch, ch) for ch in text)



def _clean_llm_species(value: Any) -> str | None:
    """Normalise an LLM-returned species field.

    Cloud models sometimes answer the literal string ``"None"`` /
    ``"unknown"`` for panels they cannot identify (observed on
    deepseek-flash, afanasieva2020c Plate 4: 13 rows). A bare
    ``str(value).strip()`` keeps that as a truthy "species", which then
    propagates into matches.jsonl and panel image file names
    ("..._None_panel_01.png"). Empty and placeholder spellings collapse
    to ``None``.
    """
    s = str(value or "").strip()
    if not s or s.lower() in {"none", "null", "unknown", "n/a", "na"}:
        return None
    return s
