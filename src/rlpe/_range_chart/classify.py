"""Classify helpers for ``rlpe.range_chart_extractor``."""

from __future__ import annotations

from . import _compat


def _looks_like_core_chart(caption: str) -> bool:
    low = caption.lower()
    has_noun = bool(
        _compat.re.search(
            r"\b(?:frequency|variability|abundance|distribution|record|"
            r"reconstruction|flux)\s+of\b",
            low,
        )
    )
    return has_noun and bool(_compat._CORE_SITE_RE.search(caption))


def classify_figure_type(caption: str | None, image_path: str | None = None) -> str:
    """Heuristically classify a figure's type from its caption text.

    Returns one of: ``plate``, ``range_chart``, ``map``,
    ``strat_column``, ``litholog_column``, ``paleogeographic_map``,
    ``photo``, ``schematic``, ``diagram``, ``reconstruction``,
    ``phylogenetic``, ``other``.

    The classifier is caption-only (no vision) and intentionally
    conservative — the default for any caption that doesn't clearly match
    one of the keyword lists is ``other`` (which is treated as ``plate``
    by the downstream pipeline, preserving the existing SEM-image flow).
    The vision-based range-chart extraction only runs when the caption
    explicitly mentions distribution/range/biozone keywords, which is
    the safest gate: false positives are cheap (an extra API call), but
    false negatives silently lose the geological linkage.

    Detection order matters:
      1. plate (with range_chart override)
      2. map (before range_chart to avoid place-name false positives)
      3. strat_column / litholog_column / paleogeographic_map (more
         specific than range_chart, so they take priority)
      4. range_chart (catch-all for distribution/range/biozone)
      5. photo
      6. schematic / diagram / reconstruction / phylogenetic
         (Phase 64 Plan B: conceptual / non-geographic figures)
      7. other (fallback → treated as plate downstream)
    """
    if not caption:
        return "other"
    low = caption.lower()
    # audit 2026-07-31: "plate" is a bare-substring keyword, so
    # "pelagic PLATEau of the Trapanese Domain" / "carbonate
    # PLATform" (both routine in geology texts) routed paleogeographic
    # maps / locality figures into the plate path — their captions
    # then got species-mined ("An attempt of" shipped as a species).
    # Match "plate"/"plates" as a whole word and veto the words that
    # merely contain the substring.
    # 2026-12-20: _PLATE_WORD_RE is a whole-word matcher, so plateau/platform
    # never match it. The old substring veto suppressed genuine "Plate N"
    # captions that merely mentioned a carbonate platform.
    if _compat._PLATE_WORD_RE.search(low):
        # Even if plate-like, check if the caption ALSO mentions
        # range/distribution — that overrides.
        for rc_kw in _compat._FIGURE_TYPE_PROMPT_KEYWORDS["range_chart"]:
            if rc_kw in low:
                return "range_chart"
        return "plate"
    # Other plate-family keywords stay as substring matches.
    for kw in _compat._FIGURE_TYPE_PROMPT_KEYWORDS["plate"][1:]:
        if kw in low:
            return "plate"
    # 2026-12-20 live-test fix (Liang 2021 Fig. 10): petrographic thin-section
    # photomicrographs are photographs, not plates and not range charts.
    # OpenDataLoader sometimes stitches a same-page neighbour's caption onto
    # this caption, injecting a chart keyword (e.g. "biostratigraphic") — the
    # micrograph cue must win over that bleed-through. Runs after the explicit
    # plate-keyword check so "Plate 1. ... photomicrographs" stays a plate.
    # Position matters: OpenDataLoader stitches same-page captions, so a
    # photomicrograph neighbour can be glued onto the tail of a genuine
    # biostratigraphic compilation caption (and vice versa). Only veto when
    # the micrograph cue is the EARLIEST cue in the caption.
    _pm_positions = [
        _idx
        for _idx in (
            low.find(_k)
            for _k in (
                "photomicrograph",
                "microscopic petrology",
                "cross-polarized light",
                "plane-polarized light",
            )
        )
        if _idx >= 0
    ]
    _rc_positions = [
        _idx
        for _idx in (low.find(_k) for _k in _compat._FIGURE_TYPE_PROMPT_KEYWORDS["range_chart"])
        if _idx >= 0
    ]
    if _pm_positions and (not _rc_positions or min(_pm_positions) < min(_rc_positions)):
        return "photo"
    # 2. Check the more specific paleogeographic_map BEFORE the
    # generic map because "paleogeographic map of..." contains the
    # substring "map of" which would otherwise match the map list.
    # The longer, more specific keyword must win.
    for kw in _compat._FIGURE_TYPE_PROMPT_KEYWORDS["paleogeographic_map"]:
        if kw in low:
            return "paleogeographic_map"
    # 3. Check map BEFORE range_chart because map captions frequently
    # contain words like "Range" as geographic place names ("Nadanhada
    # Range", "Great Dividing Range") that have nothing to do with
    # species stratigraphic ranges. A "map" keyword match is a much
    # stronger signal than a bare "Range" in a place name.
    for mk in _compat._FIGURE_TYPE_PROMPT_KEYWORDS["map"]:
        if mk in low:
            return "map"
    # 4. Check the more specific column types BEFORE the generic
    # range_chart catch-all so they route to the right vision prompt.
    for specific in ("strat_column", "litholog_column"):
        for kw in _compat._FIGURE_TYPE_PROMPT_KEYWORDS[specific]:
            if kw in low:
                return specific
    # 4. Generic range_chart catch-all.
    for kw in _compat._FIGURE_TYPE_PROMPT_KEYWORDS["range_chart"]:
        if kw in low:
            return "range_chart"
    # 5. Photo.
    for kw in _compat._FIGURE_TYPE_PROMPT_KEYWORDS["photo"]:
        if kw in low:
            return "photo"
    # 6. Phase 64 Plan B: schematic / diagram / reconstruction /
    # phylogenetic. These are CONCEPTUAL figures — boxes, arrows,
    # cladograms — distinct from the geographic / stratigraphic /
    # photographic types above. We check phylogenetic first because
    # the keyword "phylogeny" is the most specific signal of the
    # group ("a phylogenetic diagram" should still classify as
    # phylogenetic, not diagram). Then reconstruction / schematic /
    # diagram in order of specificity.
    for specific in ("phylogenetic", "schematic", "diagram", "reconstruction"):
        for kw in _compat._FIGURE_TYPE_PROMPT_KEYWORDS[specific]:
            if kw in low:
                return specific
    # 8. Audit 2026-09-07: species-clause override. If the caption
    # contains >=2 species-clause patterns (numbered list, "Genus
    # species" binomial, or "Figs N-M" references), this is very
    # likely a plate even though no explicit keyword matched. This
    # catches the "other" gap that silently dropped Munasri-type
    # papers whose species lists use non-standard numbering.
    # 2026-09-15 (softening): the core-chart rule runs FIRST — a
    # caption citing cores/drilling sites is a downcore data chart
    # even when it also names taxa ("Abundance of A. setosa in cores
    # ... Site U1417").
    if _compat._looks_like_core_chart(caption):
        return "diagram"
    # 2026-12-20 live-test fix (Zhang 2021 Fig. 2/Fig. 4): only count
    # plausible binomials, not prose pairs like "Time calibrated" /
    # "Each node" / "Boundary between".
    _species_clause = _compat.re.compile(
        r"(?:\d{1,2}\s*[.):]\s+([A-Z][a-z]{2,}))"  # "1. Dictyomitra"
        r"|([A-Z][a-z]{3,}\s+[a-z]{3,})"  # "Dictyomitra formosa"
        r"|(?:Figs?\s+\d)",  # "Figs 1" / "Fig 2"
    )
    # 2026-12-20 live-test fix (Liang 2021 Fig. 3/6/7): a real binomial is
    # followed by punctuation, an author-year citation or a taxonomic
    # connector — never by another plain lowercase English word. Caption
    # prose such as "Three measured geological sections", "General
    # lithofacies and sedimentary structures" or "Triassic trench-slope
    # basin" ends the candidate pair in a lowercase continuation word;
    # counting those as species turned every cross-section / outcrop-photo
    # collage caption into a "plate" and burned the whole figure budget on
    # segmenting images that produce zero species rows.
    _TAXON_FOLLOW_WORDS = frozenset(
        {"et", "ex", "sp", "spp", "cf", "aff", "nov", "gen", "indet", "sensu", "emend"}
    )

    def _pair_continues_in_prose(caption_text: str, end: int) -> bool:
        tail = caption_text[end : end + 40]
        follow = _compat.re.match(r"\s*-?\s*([a-z][a-z-]*)", tail)
        if not follow:
            return False
        word = follow.group(1)
        return len(word) >= 2 and word not in _TAXON_FOLLOW_WORDS

    _species_hits = 0
    for _m in _species_clause.finditer(caption):
        _pair = _m.group(2)
        if _pair:
            if _compat.non_taxon_reason(_pair) is None and not _pair_continues_in_prose(
                caption, _m.end()
            ):
                _species_hits += 1
        else:
            _species_hits += 1
    if _species_hits >= 2:
        return "plate"
    # 9. Fallback.
    return "other"
