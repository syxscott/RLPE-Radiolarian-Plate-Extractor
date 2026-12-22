from __future__ import annotations

from . import _compat


def _parse_caption_clause_pairs(
    text: str,
    pairs: list[_compat.CaptionPair],
    seen_labels: set[str],
) -> None:
    """Parse the primary Fig. N. Species clause convention."""
    for m in _compat._CAPTION_CLAUSE_RE.finditer(text):
        labels_raw = m.group(1)
        species = (m.group(2) or "").strip()
        modifier = (m.group(3) or "").strip()
        # Group 4: trailing identifier after the modifier ("sp. 1" →
        # identifier " 1"). When present, the species is already the
        # gold form ("Entactinia sp. 1"): the modifier is folded into
        # the species string and the modifier field is cleared so the
        # caller doesn't double-count it (e.g. "Entactinia sp. 1 sp.").
        trailing_id = (m.group(4) or "").strip() if m.lastindex and m.lastindex >= 4 else ""
        if trailing_id:
            species = (species + " " + modifier + " " + trailing_id).strip()
            modifier = ""
        if not species:
            continue
        # Drop "Genus & species indet." type names (not a binomial).
        # 2026-09-17 (parse review): keep morphotype forms ("Spumellaria
        # indet. A" — the gold convention); drop only bare indet mentions.
        _is_morphotype = _compat.re.search(r"indet\.?\s*[A-Z]\s*$", species or "")
        if ("indet" in species.lower() and not _is_morphotype) or "& species" in species.lower():
            continue
        labels = _compat._regex_expand_label_list(labels_raw)
        if not labels:
            continue
        # 2026-09-11 header-number fix: a SINGULAR "Fig. N." anchor makes
        # N the figure header number, not a panel label — using it as the
        # pair key collided with panel ids derived from the same header
        # (od_plate_..._p003_pl02 keyed by "2") and mis-tagged panels.
        # When the caption carries an in-text panel enumeration
        # ("... in the Kondurovka (1–3)"), those are the real labels.
        # Plural anchors ("figs 1-3") and bare numbered lists keep the
        # existing behaviour — there the numbers ARE panel labels. A
        # singular caption with no enumeration keeps the header number:
        # single-panel figures legitimately key their only panel by it
        # ("Fig. 1. Entactinia itsukichiensis: ..." pinned test).
        prefix_match = _compat.re.match(r"^[Ff]ig(?:ure)?\.", m.group(0))
        if prefix_match and len(labels) == 1:
            enum_match = _compat.re.search(r"\((\d+[a-z]?(?:\s*[,\-–—]\s*\d+[a-z]?)+)\)", text)
            if enum_match:
                enum_labels = _compat._regex_expand_label_list(enum_match.group(1))
                if enum_labels:
                    labels = enum_labels
        # Phase 64 audit: skip labels already assigned to a previous
        # species, but KEEP the non-conflicting ones so the partial
        # overlap case (e.g. "1,2" followed by "2,3") doesn't silently
        # drop label 3 — the previous "skip entire clause on any conflict"
        # strategy caused valid species-label mappings to be lost.
        new_labels = [lbl for lbl in labels if lbl not in seen_labels]
        if not new_labels:
            continue
        for lbl in new_labels:
            seen_labels.add(lbl)
        pairs.append(
            _compat.CaptionPair(
                labels=new_labels,
                species=species,
                modifier=modifier,
                confidence=0.7,
                notes="regex_fallback",
                raw_text=m.group(0)[:120],
            )
        )
