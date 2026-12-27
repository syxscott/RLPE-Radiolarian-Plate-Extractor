from __future__ import annotations

import re

from . import _compat


def _parse_paren_digit_caption(text: str) -> list[_compat.CaptionPair] | None:
    """Parse paren-wrapped digit-label composite captions —
    "(1) Globotruncana sp. cf. G. bulloides Vogler; (2) ..." with heavy
    cf. open nomenclature (Palaeoworld/Brežđe style). Fires only with
    >= 2 groups; fewer falls through to the existing parsers."""
    if not text:
        return None
    pairs: list[_compat.CaptionPair] = []
    seen: set[str] = set()
    for m in _compat._PAREN_DIGIT_GROUP_RE.finditer(text):
        labels = _compat._regex_expand_label_list(m.group(1))
        species = (m.group(2) or "").strip()
        if not labels or not species:
            continue
        new_labels = [lbl for lbl in labels if lbl not in seen]
        if not new_labels:
            continue
        for lbl in new_labels:
            seen.add(lbl)
        pairs.append(
            _compat.CaptionPair(
                labels=new_labels,
                species=species,
                modifier="",
                confidence=0.7,
                notes="regex_fallback_paren_digit",
                raw_text=m.group(0)[:120],
            )
        )
    if len(pairs) < 2:
        return None
    return pairs


def _parse_paren_letter_caption(text: str) -> list[_compat.CaptionPair] | None:
    """Parse paren-letter composite captions ("(A) Species ... (B, C)
    Species ..."). Fires only when >= 2 well-formed groups exist —
    single groups fall through to the existing parsers. Acronym parens
    ("(SEM)") cannot match because the label grammar requires a SINGLE
    letter."""
    if not text:
        return None
    pairs: list[_compat.CaptionPair] = []
    seen: set[str] = set()
    for m in _compat._PAREN_LETTER_GROUP_RE.finditer(text):
        labels = _compat._expand_letter_labels(m.group(1))
        genus = m.group(2)
        cf_aff = (m.group(3) or "").strip()
        epithet = (m.group(4) or "").strip()
        if cf_aff and not epithet:
            # "P. cf." with the epithet truncated — unusable group.
            continue
        species = " ".join(x for x in (genus, cf_aff, epithet) if x)
        if not labels or not species:
            continue
        new_labels = [lbl for lbl in labels if lbl not in seen]
        if not new_labels:
            continue
        for lbl in new_labels:
            seen.add(lbl)
        pairs.append(
            _compat.CaptionPair(
                labels=new_labels,
                species=species,
                modifier="",
                confidence=0.7,
                notes="regex_fallback_paren_letter",
                raw_text=m.group(0)[:120],
            )
        )
    if len(pairs) < 2:
        return None
    return pairs


def _parse_composite_caption(text: str) -> list[_compat.CaptionPair] | None:
    """Parse a composite plate caption (one plate, many species groups).

    Fires only when the text is anchored by ``Plate N.`` AND at least
    TWO distinct label groups match — single-group captions follow the
    existing clause/reconstruction parsers. Returns None when the
    composite shape is absent, so the caller falls through.
    """
    if not text:
        return None
    m_anchor = re.match(
        r"^\s*(?:Explanation\s+of\s+)?(?:Plate|Fig(?:ure)?\.?)\s*\d+",
        text,
        re.IGNORECASE,
    )
    if not m_anchor:
        return None

    def _repair_collapsed_range(match: re.Match[str]) -> str:
        start, end = int(match.group(1)), int(match.group(2))
        if 10 <= start <= end <= 99 and end - start <= 12:
            return f"{start}-{end}"
        return match.group(0)

    # OCR occasionally drops the dash from a compact label range
    # ("19-21" -> "1921"). Repair only plausible short ascending ranges
    # immediately before a species clause.
    text = re.sub(
        r"(?<!\d)(\d{2})(\d{2})(?!\d)(?=,\s*[A-Z])",
        _repair_collapsed_range,
        text,
    )
    pairs: list[_compat.CaptionPair] = []
    seen: set[str] = set()
    for m in _compat._COMPOSITE_GROUP_RE.finditer(text):
        labels = _compat._regex_expand_label_list(m.group(1))
        open_nom = (m.group(4) or "").strip()
        if open_nom:
            # "4, 5–gen. et sp. indet. A" — an author-assigned
            # morphotype identifier; a real taxa group, kept verbatim.
            species = re.sub(r"\s+", " ", open_nom)
        else:
            # 2026-09-15 (external review): the "?" uncertainty marker is
            # part of the author's taxon concept ("Noritus? sp.",
            # "Plafkerium? sp.", "Savaryella? nikishini") — stripping it
            # silently upgraded an uncertain identification to a certain
            # one. Keep the marker verbatim.
            genus = (m.group(2) or "").strip()
            epithet = (m.group(3) or "").strip()
            # Comma-separated catalogue entries such as "1, DP2/B024"
            # are specimen codes, not species groups. A real genus has a
            # lowercase letter; all-caps tokens without an epithet are
            # rejected before they can shadow the actual composite parse.
            if genus.isupper() and not epithet:
                continue
            if genus.lower() in _compat._COMPOSITE_NON_SPECIES:
                # "2–paratype, GIN no ..." — a specimen-type entry, not
                # a species group.
                continue
            species = f"{genus} {epithet}".strip()
            # Nomenclatural modifier tails: "Savaryella? nikishini nov. sp."
            # / "… nov" (Bragin prints "nov" without the dot). Without this
            # the composite parser cut "nov. sp." off, degrading a new-species
            # designation to a bare binomial.
            tail_consumed = 0
            tail = text[m.end() : m.end() + 24]
            m_nov = re.match(r"\s+(nov\.?\s*(?:sp\.?)?|sp\.\s*nov\.?|n\.\s*sp\.)", tail)
            if m_nov:
                species = f"{species} {m_nov.group(1).strip()}"
                tail_consumed = m_nov.end()
            # Open-nomenclature tail: "3- Williriedellum sp. S; 4- ..."
            # the short-code tail ("sp. S", "sp. cf. W.") sits right
            # after the group match and is part of the species name.
            # (Skipped when the modifier tail above already consumed the
            # " sp." — otherwise "Noritus? sp." would gain a second "sp.".)
            tail = text[m.end() + tail_consumed : m.end() + tail_consumed + 48]
            m_tail = re.match(
                r"\s+((?:sp|spp)\.\s*(?:cf\.\s*|aff\.\s*)?[A-Z](?:\.\s*[A-Za-z][a-zA-Z-]*|\.\s*[A-Z])?|(?:sp|spp)\.)",
                tail,
            )
            if m_tail:
                species = f"{species} {m_tail.group(1).strip()}"
        if not labels or not species:
            continue
        new_labels = [lbl for lbl in labels if lbl not in seen]
        if not new_labels:
            continue
        for lbl in new_labels:
            seen.add(lbl)
        pairs.append(
            _compat.CaptionPair(
                labels=new_labels,
                species=species,
                modifier="",
                confidence=0.7,
                notes="regex_fallback_composite",
                raw_text=m.group(0)[:120],
            )
        )
    if len(pairs) < 2:
        return None
    return pairs
