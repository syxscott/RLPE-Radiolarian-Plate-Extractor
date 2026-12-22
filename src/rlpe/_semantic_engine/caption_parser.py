from __future__ import annotations

from . import _compat
from .caption_baumgartner_parser import _parse_baumgartner_pairs
from .caption_clause_parser import _parse_caption_clause_pairs
from .caption_danelian_parser import _parse_danelian_pairs
from .caption_pouille_parser import _parse_pouille_pairs


def _parse_caption_cached(caption_text: str) -> tuple[_compat.CaptionPair, ...]:
    """Regex-only caption parser used as a fallback when the LLM is unavailable.

    Returns ``CaptionPair`` objects with ``confidence=0.7`` (lower than the
    LLM's typical 0.9) so the caller can prefer LLM results when both are
    present.  Handles:
        "figs 1-3. Entactinia itsukichiensis: ..."
        "fig 1, 4. Trilonche crassispinosa (Sashida & Tonishi): ..."
        "figs 5-8. Provisocyntra densa Feng n. sp.: ..."
        "1. Amphisphaera coronata EHRENBERG gr. ..."  (Hollis 2006
         numbered-list form without a "Fig." prefix — added in Round 8
         with the (?=[A-Z]) lookahead gate so prose like
         "1. Introduction" doesn't match as a panel label)
    """
    if not caption_text:
        return ()
    # Normalise ligatures ("ﬁgs" → "figs") and curly punctuation first;
    # otherwise the U+FB01 ligature in OpenDataLoader output makes
    # _CAPTION_CLAUSE_RE miss every clause and return zero pairs.
    text = _compat._normalize_caption_text(caption_text)
    # 2026-09-15 (external review): join PDF hyphenation so epithets split
    # across line breaks ("perapedien-\nsis") parse as one word.
    text = _compat._HYPHEN_BREAK_RE.sub(r"\1\2", text)
    # 2026-09-12 (composite captions): "Plate 1. 1-5–Species A ...;
    # 6–Species B ...; 12-17–Species D" — one plate, many numbered
    # species groups separated by specimen-catalogue prose. The clause
    # regex fragments on this shape and Stage-1 LLMs return only the
    # first group, so the caption set starved the hallucination filter
    # (Bragin: 12/17 real panels dropped). When the composite shape
    # yields >= 2 groups it IS the correct parse — return it directly.
    composite = _compat._parse_composite_caption(text)
    if composite:
        return tuple(_compat._reject_non_taxon_pairs(composite))
    # 2026-09-12: paren-letter composite captions ("(A) Species ...
    # (B, C) Species ...") — SEM-plate style, letter label family.
    paren_letter = _compat._parse_paren_letter_caption(text)
    if paren_letter:
        return tuple(_compat._reject_non_taxon_pairs(paren_letter))
    # 2026-09-12: paren-digit composite captions ("(1) Genus sp. cf.
    # G. epithet ...; (2) ...") — Brežđe/Palaeoworld style.
    paren_digit = _compat._parse_paren_digit_caption(text)
    if paren_digit:
        return tuple(_compat._reject_non_taxon_pairs(paren_digit))
    # audit 2026-07-31: period-separated DISCRETE labels —
    # "Figs 1-3. 5. 8. 10. 12: Archaespongoprunum sp." — are a real
    # caption convention that the clause regex cannot parse (it stops
    # at the first period). Normalise the trailing "N. N. N." run to
    # the comma form before the clause regex runs. Only fires when a
    # digit follows a period, so "figs 1-2. Entactinia sp." (species
    # after the period) is untouched.
    text = _compat.re.sub(
        r"(\bfigs?\s+(?:\d+[a-z]?(?:\s*[,\-–—]\s*(?:\d+[a-z]?|[a-z]))*))"
        r"\.\s+((?:\d+[a-z]?\.\s*)*(?:\d+[a-z]?))"
        r"(?=[:A-Z])",
        lambda m: m.group(1) + ", " + ", ".join(x.rstrip(".") for x in m.group(2).split()),
        text,
        flags=_compat.re.IGNORECASE,
    )
    # Strip leading "Explanation of Plate N." so the regex doesn't anchor on
    # the word "Explanation" (which is not a real label).
    text = _compat.re.sub(
        r"^\s*Explanation\s+of\s+Plate\s+\d+\s*[\.:,]?\s*",
        "",
        text,
        count=1,
        flags=_compat.re.IGNORECASE,
    )
    pairs: list[_compat.CaptionPair] = []
    seen_labels: set[str] = set()
    _parse_caption_clause_pairs(text, pairs, seen_labels)
    _parse_pouille_pairs(text, pairs, seen_labels)
    _parse_danelian_pairs(text, pairs, seen_labels)
    _parse_baumgartner_pairs(text, pairs, seen_labels)
    # Normalize species strings across all parsers to strip "(?)" markers,
    # "sensu <Author>" tails, and normalize Spumellaria / Nassellaria
    # "gen. et sp. indet." forms to "indet." (the gold convention).
    normalized: list[_compat.CaptionPair] = []
    for p in pairs:
        sp = _compat._normalize_species(p.species)
        if not sp:
            continue
        if sp != p.species:
            p2 = _compat.CaptionPair(
                labels=p.labels,
                species=sp,
                modifier=p.modifier,
                confidence=p.confidence,
                notes=p.notes,
                raw_text=p.raw_text,
            )
            normalized.append(p2)
        else:
            normalized.append(p)
    # 2026-09-11 caption-quality gate: drop regex pairs whose "species"
    # is prose (stopword tokens) or a geologic time term mis-read as a
    # genus — see _species_candidate_rejected.
    return tuple(_compat._reject_non_taxon_pairs(normalized))
