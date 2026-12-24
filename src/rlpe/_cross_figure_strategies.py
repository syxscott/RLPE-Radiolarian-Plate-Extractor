"""Private implementation helpers moved out of the public module."""

from __future__ import annotations

from typing import TYPE_CHECKING

from .cross_refs import parse_cross_refs
from .sample_id_extractor import extract_locality, extract_sample_ids

if TYPE_CHECKING:
    from .cross_figure_linker import (
        Any,
        Iterable,
        LinkResult,
        LLMInferenceCallable,
        PaperFigureLike,
        _FigureIndex,
    )


def _normalize_figure_number(value: str) -> str:
    """Canonicalise a display number, including an uppercase suffix."""
    value = value.strip()
    if value[-1:].isalpha():
        value = value[:-1] + value[-1].upper()
    return value


def _extract_figure_number(
    figure: PaperFigureLike, *, fid: str = "", ftype: str = ""
) -> str | None:
    """Return the display number of a figure, e.g. "3" for "Fig. 3".

    Looks at three sources in order of preference:

    1. ``figure.figure_number`` / ``figure.figure_num`` (pipeline-stamped)
    2. Regex extraction from the figure_id string
    3. Regex extraction from the caption (delegated to layout)
    """
    from .cross_figure_linker import _FIG_NUM_FROM_ID, _figure_caption, re

    # 1. Explicit field
    for key in ("figure_number", "figure_num"):
        val = figure.get(key)
        if isinstance(val, str) and val.strip():
            return _normalize_figure_number(val)
    # 2. From figure_id
    if fid:
        m = _FIG_NUM_FROM_ID.search(fid)
        if m:
            return _normalize_figure_number(m.group(1))
    # 3. From caption (avoid heavy layout import; use inline regex)
    cap = _figure_caption(figure)
    if cap:
        m = re.search(
            r"\b(?:Fig(?:ure)?|Pl(?:ate)?)\s*\.?\s*(\d+[A-Za-z]?)",
            cap,
            re.IGNORECASE,
        )
        if m:
            return _normalize_figure_number(m.group(1))
    return None


def _build_figure_index(
    paper_figures: Iterable[PaperFigureLike],
) -> _FigureIndex:
    """Build the lookup index from a list of paper-level figures."""
    from .cross_figure_linker import (
        _extract_locality_phrases,
        _figure_age,
        _figure_caption,
        _figure_formation,
        _figure_locality,
        _figure_type,
        _FigureIndex,
    )

    idx = _FigureIndex()
    seen_figure_ids: set[str] = set()

    for fig in paper_figures:
        fig_id = fig.get("figure_id") or ""
        if fig_id and fig_id in seen_figure_ids:
            continue
        if fig_id:
            seen_figure_ids.add(fig_id)

        ftype = _figure_type(fig)
        # We only index the non-plate figures (strat column / litholog /
        # paleogeographic map / range chart). Plates are what we link FROM.
        if ftype not in (
            "strat_column",
            "stratigraphic_column",
            "litholog_column",
            "litholog",
            "paleogeographic_map",
            "map",
            "range_chart",
        ):
            continue

        caption = _figure_caption(fig)
        formation = _figure_formation(fig)
        age = _figure_age(fig)
        locality = _figure_locality(fig)

        def _add_candidate(
            mapping: dict[str, list[PaperFigureLike]], key: str, candidate: PaperFigureLike
        ) -> None:
            candidates = mapping.setdefault(key, [])
            if all(existing is not candidate for existing in candidates):
                candidates.append(candidate)

        # Sample IDs from figure caption. Keep every candidate so a token
        # shared by multiple figures remains visibly ambiguous downstream.
        sample_ids = extract_sample_ids(caption)
        for sid in sample_ids:
            _add_candidate(idx.sample_id_to_figures, sid.value.casefold(), fig)

        # Localities from figure caption. The panel-side extractor
        # requires a ``from/at/in`` prefix to avoid spurious matches in
        # long captions; on the figure side we want any capitalized
        # locality phrase, so we run a broader scan here.
        localities = _extract_locality_phrases(caption)
        for loc in localities:
            key = loc.casefold()
            _add_candidate(idx.locality_to_figures, key, fig)
            # Also add to the sample index so a "Loc. Tunisia" on the
            # plate can match a bare "Tunisia" on the strat column.
            _add_candidate(idx.sample_id_to_figures, key, fig)
        # Also pick up direct locality fields on the figure itself.
        if locality:
            key = locality.casefold()
            _add_candidate(idx.locality_to_figures, key, fig)
            _add_candidate(idx.sample_id_to_figures, key, fig)

        idx.summary.append(
            {
                "figure_id": fig_id,
                "figure_type": ftype,
                "caption": caption,
                "formation": formation,
                "age": age,
                "locality": locality,
                # ``figure_num`` is the display-number extracted from the
                # caption (e.g. "3" from "Fig. 3"). Strategy 4
                # (cross_refs) uses this to map ``CrossRef.target_figure_num``
                # back to the underlying figure.
                "figure_num": _extract_figure_number(fig, fid=fig_id, ftype=ftype),
                "figure": fig,
            }
        )

    return idx


def _strategy1_sample_match(
    panel: Any,
    fig_index: _FigureIndex,
) -> LinkResult | None:
    """Sample ID direct match.

    Confidence 1.0 if exactly one paper figure contains the same
    sample / loc / ID token; 0.9 if multiple figures share the token
    (ambiguous — we still link, but the caller may want to flag for
    review).

    We consider two kinds of matches:

    * Sample-ID tokens (``Sample S1``, ``ID-42``, etc.) — looked up in
      ``fig_index.sample_id_to_figures``.
    * Bare locality tokens that appear on the panel via ``Loc.``
      keyword — also matched against ``fig_index.sample_id_to_figures``
      AND ``fig_index.locality_to_figures`` so the same Tunisia string
      gets linked whether it was on the plate or on the strat column.
    """
    from .cross_figure_linker import (
        LINK_SOURCE_SAMPLE,
        LinkResult,
        _figure_age,
        _figure_formation,
        _figure_locality,
        _panel_caption,
        _panel_panel_id,
        _panel_species,
    )

    caption = _panel_caption(panel)
    if not caption:
        return None
    sample_ids = extract_sample_ids(caption)
    if not sample_ids:
        return None

    # Count hits per figure; pick the figure with the most matches.
    hit_counts: dict[str, int] = {}
    hit_figures: dict[str, PaperFigureLike] = {}
    evidence_tokens: list[str] = []

    for sid in sample_ids:
        key = sid.value.casefold()
        # Try the sample-id index first, then the locality index so a
        # "Loc. Tunisia" on the plate matches a bare "Tunisia" on the
        # strat column. Count each figure at most once for this token.
        candidates = [
            *fig_index.sample_id_to_figures.get(key, []),
            *fig_index.locality_to_figures.get(key, []),
        ]
        token_hit_ids: set[str] = set()
        for fig in candidates:
            fig_id = str(fig.get("figure_id") or "")
            if not fig_id or fig_id in token_hit_ids:
                continue
            token_hit_ids.add(fig_id)
            hit_counts[fig_id] = hit_counts.get(fig_id, 0) + 1
            hit_figures[fig_id] = fig
        if token_hit_ids:
            evidence_tokens.append(sid.value)

    if not hit_figures:
        return None

    # Pick the figure with most hits; tie-break by figure_id for stability.
    best_fig_id = max(sorted(hit_counts), key=lambda k: hit_counts[k])
    fig = hit_figures[best_fig_id]
    confidence = 1.0 if len(hit_figures) == 1 else 0.9
    return LinkResult(
        panel_id=_panel_panel_id(panel),
        species=_panel_species(panel),
        figure_id=best_fig_id,
        formation=_figure_formation(fig),
        age=_figure_age(fig),
        locality=_figure_locality(fig),
        confidence=confidence,
        source=LINK_SOURCE_SAMPLE,
        evidence="sample_id_match: " + ", ".join(evidence_tokens),
    )


def _strategy2_locality_match(
    panel: Any,
    fig_index: _FigureIndex,
) -> LinkResult | None:
    """Locality string share.

    Confidence 0.7. If the panel caption contains a locality phrase
    that also appears in exactly one paper-level figure, link. If the
    same locality maps to multiple figures, abstain rather than
    attributing one arbitrary formation/age context to the panel.
    """
    from .cross_figure_linker import (
        LINK_SOURCE_LOCALITY,
        LinkResult,
        _figure_age,
        _figure_formation,
        _panel_caption,
        _panel_panel_id,
        _panel_species,
    )

    caption = _panel_caption(panel)
    if not caption:
        return None
    localities = extract_locality(caption)
    if not localities:
        return None

    unique_targets: dict[str, tuple[PaperFigureLike, str]] = {}
    for loc in localities:
        key = loc.casefold()
        candidates = fig_index.locality_to_figures.get(key, [])
        if len(candidates) != 1:
            # Missing or ambiguous tokens cannot identify a target. Keep
            # scanning so a later unambiguous locality can still link.
            continue
        fig = candidates[0]
        fig_id = str(fig.get("figure_id") or "")
        if fig_id:
            unique_targets.setdefault(fig_id, (fig, loc))

    if len(unique_targets) != 1:
        return None
    fig, loc = next(iter(unique_targets.values()))
    return LinkResult(
        panel_id=_panel_panel_id(panel),
        species=_panel_species(panel),
        figure_id=str(fig.get("figure_id") or ""),
        formation=_figure_formation(fig),
        age=_figure_age(fig),
        locality=loc,
        confidence=0.7,
        source=LINK_SOURCE_LOCALITY,
        evidence=f"locality_match: {loc}",
    )


def _strategy3_llm_inference(
    panel: Any,
    fig_index: _FigureIndex,
    llm_inference: LLMInferenceCallable | None,
) -> LinkResult | None:
    """LLM cross-figure inference.

    Confidence 0.3-0.6 depending on what LLM returns. If ``llm_inference``
    is None or returns a low-quality answer, returns None so the
    caller falls back to the unlinked row.
    """
    from .cross_figure_linker import (
        LINK_SOURCE_LLM,
        LinkResult,
        _panel_caption,
        _panel_panel_id,
        _panel_species,
    )

    if llm_inference is None:
        return None

    paper_context = {
        "figures": fig_index.summary,
    }
    panel_caption = _panel_caption(panel)
    try:
        result = llm_inference(panel_caption, paper_context)
    except Exception:
        return None

    if not isinstance(result, dict):
        return None

    formation = result.get("formation") or None
    age = result.get("age") or None
    locality = result.get("locality") or None
    figure_id = result.get("figure_id") or None
    confidence = float(result.get("confidence", 0.3) or 0.3)

    # Clamp to spec range.
    confidence = max(0.3, min(0.6, confidence))

    return LinkResult(
        panel_id=_panel_panel_id(panel),
        species=_panel_species(panel),
        figure_id=str(figure_id) if figure_id else None,
        formation=str(formation) if formation else None,
        age=str(age) if age else None,
        locality=str(locality) if locality else None,
        confidence=confidence,
        source=LINK_SOURCE_LLM,
        evidence=f"llm_inference: conf={confidence}",
    )


def _strategy4_cross_refs_match(
    panel: Any,
    fig_index: _FigureIndex,
) -> LinkResult | None:
    """Cross-reference match (Strategy 4).

    When a panel's caption mentions another figure by display name
    ("see Fig. 3", "as in Pl. 2", "compared with Figure 5"), use
    ``rlpe.cross_refs.parse_cross_refs`` to find those mentions and
    map each one back to a paper-level figure (strat / litholog /
    map / range chart) via ``figure_num``.

    Confidence:
    - 0.85 when all resolving cross-refs point to one figure
    - Not fired when references resolve to multiple distinct figures,
      or when one display number maps to multiple indexed figures
    - Not fired if the only mentions are self-references
      (handled by ``current_fig_id`` inside ``parse_cross_refs``)
    - Not fired if no cross-ref resolves to a paper-level figure in
      the index
    - Only "Fig" mentions are considered; "Pl" mentions are filtered
      out because the index contains strat/litholog/map/range figures
      only, not plates (audit 2026-08-16 A4)

    Audit 2026-08-16 (fill-gaps): this strategy was previously dead
    code (``rlpe.cross_refs`` had tests but no caller). Wiring it in
    here gives the linker an explicit-textual-match tier between the
    regex locality match (0.7) and the LLM inference fallback
    (0.3-0.6).
    """
    from .cross_figure_linker import (
        LINK_SOURCE_CROSS_REF,
        LinkResult,
        _figure_age,
        _figure_formation,
        _figure_locality,
        _panel_caption,
        _panel_figure_id,
        _panel_panel_id,
        _panel_species,
    )

    caption = _panel_caption(panel)
    if not caption:
        return None
    panel_fig_id = _panel_figure_id(panel) or ""
    refs = parse_cross_refs(caption, current_fig_id=panel_fig_id)
    if not refs:
        return None

    # Audit 2026-08-16: filter by ``kind``. Only "Fig" mentions should
    # match a strat / litholog / paleogeo / range-chart index entry;
    # a "Pl. N" mention is another plate, not a paper-level figure
    # (the index deliberately excludes plate figures). Without this
    # filter, a panel on Plate 2 mentioning "Pl. 3 for comparison"
    # would falsely link to the strat column with conf 0.85.
    fig_refs = [r for r in refs if r.target_figure.startswith("Fig")]
    if not fig_refs:
        return None

    # Map each CrossRef to a paper figure via ``figure_num``. A single
    # LinkResult cannot represent multiple distinct targets, so abstain
    # rather than arbitrarily attributing the panel to the first mention.
    matched_figs: dict[str, PaperFigureLike] = {}
    evidence_tokens: list[str] = []
    for ref in fig_refs:
        matches = [
            s["figure"]
            for s in fig_index.summary
            if _normalize_figure_number(str(s.get("figure_num") or "")) == ref.target_figure_num
        ]
        if len(matches) > 1:
            return None
        if not matches:
            continue
        fig = matches[0]
        fid = str(fig.get("figure_id") or "")
        if fid and fid not in matched_figs:
            matched_figs[fid] = fig
            evidence_tokens.append(ref.target_figure)

    if len(matched_figs) != 1:
        return None

    best_fid, best_fig = next(iter(matched_figs.items()))
    return LinkResult(
        panel_id=_panel_panel_id(panel),
        species=_panel_species(panel),
        figure_id=best_fid,
        formation=_figure_formation(best_fig),
        age=_figure_age(best_fig),
        locality=_figure_locality(best_fig),
        confidence=0.85,
        source=LINK_SOURCE_CROSS_REF,
        evidence="cross_ref_match: " + ", ".join(evidence_tokens),
    )


def _unlinked_fallback(panel: Any) -> LinkResult:
    """Returned when no strategy matched.

    Always non-None so the exported row carries an explicit "unlinked"
    tag rather than being silently absent.
    """
    from .cross_figure_linker import (
        LINK_SOURCE_UNLINKED,
        LinkResult,
        _panel_panel_id,
        _panel_species,
    )

    return LinkResult(
        panel_id=_panel_panel_id(panel),
        species=_panel_species(panel),
        figure_id=None,
        formation=None,
        age=None,
        locality=None,
        confidence=0.0,
        source=LINK_SOURCE_UNLINKED,
        evidence="no strategy matched",
    )
