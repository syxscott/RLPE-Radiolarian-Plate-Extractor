"""Caption helpers for ``rlpe.association``."""

from __future__ import annotations

import re

try:
    import torch
    import torch.nn as nn
except Exception:  # pragma: no cover
    torch = None
    nn = None

from . import _compat


def _extract_author_initial(text: str, match: re.Match[str]) -> str | None:
    """Audit 2026-09-04 taxon-7 helper.

    When :data:`TAXON_CF_COMPARE_PATTERN` matched the author-initial
    branch (``S.``), group 1 is None — the literal ``S.`` is NOT
    captured. Recover it from the source text by looking at the
    characters immediately preceding the epithet group.

    Returns the author-initial token (``S.``) as a string, or None if
    no single-letter dotted initial is in range.
    """
    # The epithet group starts at match.start(2); the author initial
    # occupies the ``[A-Z].`` token immediately before it. Search
    # backward up to 6 characters (worst case: "  S.  ").
    start = max(0, match.start(2) - 6)
    pre = text[start : match.start(2)]
    m = _compat._AUTHOR_INITIAL_RE.search(pre)
    return f"{m.group(1)}." if m else None


def is_placeholder_caption(text: str | None) -> bool:
    """Return True if the caption text is a pipeline placeholder rather
    than a real figure description. The pipeline emits "Auto-generated
    figure for page N" when the upstream extractor returns no caption;
    we don't want that to be treated as a taxon source.

    Combines the anchored ``_PLACEHOLDER_CAPTION_PATTERNS`` (strict prefix
    match — fast and unambiguous for the canonical fallback string) with
    the broader ``text_filters.looks_like_placeholder_caption`` (handles
    OpenDataLoader-style ``Page 5 auto-generated image`` where the
    placeholder keyword is not at the start, as well as the Chinese
    forms ``自动生成`` / ``页眉``). Without this OR the association
    matcher would happily call ``extract_taxa_from_caption`` on a
    "Page 5 auto-generated image" caption and tag every panel with a
    bogus species.
    """
    if not text:
        return True
    s = str(text).strip()
    if not s:
        return True
    if any(p.match(s) for p in _compat._ASSOC_PLACEHOLDER_PREFIX_PATTERNS):
        return True
    # Delegate the broader patterns (Page-N prefix, Chinese variants,
    # copyright headers) to the single source of truth in text_filters.
    return _compat._looks_like_placeholder_caption(s)


def extract_panel_labels(caption_text: str) -> list[str]:
    if not caption_text:
        return []
    if _compat.is_placeholder_caption(caption_text):
        return []
    text = _compat._FIG_CAPTION_HEADER_RE.sub("", caption_text, count=1)
    labels: list[str] = []

    def _add(label: str) -> None:
        if label and label not in labels:
            labels.append(label)

    # Letter ranges ("A-P:") — expand only when followed by list punctuation.
    for m in _compat._PANEL_LETTER_RANGE_RE.finditer(text):
        start, end = ord(m.group(1)), ord(m.group(2))
        if start <= end and end - start <= 25:
            for code in range(start, end + 1):
                _add(chr(code))
    # Compound labels ("Q1", "K3").
    for m in _compat._COMPOUND_PANEL_LABEL_RE.finditer(text):
        _add(m.group(1))
    # SUBPANEL_LABEL_PATTERN has two alternatives (parenthesized vs.
    # separator-followed); check both groups to find the captured label.
    for m in _compat.SUBPANEL_LABEL_PATTERN.finditer(text):
        label = (m.group(1) or m.group(2) or "").strip()
        _add(label)
    return labels


def extract_taxa_from_caption(caption_text: str) -> list[str]:
    if not caption_text:
        return []
    if _compat.is_placeholder_caption(caption_text):
        return []
    # Audit 2026-09-04 taxon-2: normalize OCR character noise BEFORE
    # pattern matching, not on the extracted output —
    # ``TAXON_LIKE_PATTERN``'s character class is ASCII-only, so a
    # genus token carrying a stray digit ("Sponguru1") or a macron
    # ("Archaeodictyomitrā") never matched in the first place and
    # post-hoc normalization could not recover it. The digit-one rule
    # only fires after a letter ("Fig 1" / "sp. 1" keep their digit).
    from ..ocr_corrections import _normalize_ocr_chars

    caption_text = _normalize_ocr_chars(caption_text)
    # audit 2026-07-31: strip the "Explanation of Plate N." header the
    # same way taxon.py does — "Explanation of" is not a binomial.
    from ..taxon import TaxonRecognizer, non_taxon_reason

    text = TaxonRecognizer._clean_caption_for_taxon(caption_text)
    taxa: list[str] = []
    for m in _compat.TAXON_LIKE_PATTERN.finditer(text):
        tax = m.group(1).strip()
        words = tax.split()
        if not words:
            continue
        # 2026-12-20 live-test fix (Zhang 2021): a caption pair that is a
        # lithology descriptor or prose fragment is never a taxon.
        if non_taxon_reason(tax):
            continue
        # Word-boundary filter: neither the genus token nor the
        # epithet may be an English function/phrase word ("An
        # attempt of", "Explanation of", "The specimen").
        if words[0].lower().rstrip(".,;:?!") in _compat._TAXON_STOP_WORDS:
            continue
        if len(words) > 1 and words[1].lower().rstrip(".,;:?!") in _compat._TAXON_STOP_WORDS:
            continue
        # 2026-09-12 phrase-level geologic-time rejection: prose captions
        # open with stage/epoch names ("Asselian and Sakmarian
        # radiolarians of the Lower Permian South Urals ...") and
        # TAXON_LIKE_PATTERN happily reads "Sakmarian radiolarians" as
        # genus+epithet. A real genus is never a bare ICS stage/epoch
        # name — classify_age_string pins "Asselian"/"Sakmarian" at 0.95
        # confidence as rank=age.
        try:
            from ..stratigraphy import classify_age_string

            cls = classify_age_string(words[0].rstrip(".,;:?!"))
            if (
                cls is not None
                and cls.rank in {"age", "epoch", "period", "era", "eon"}
                and cls.confidence > 0
            ):
                continue
        except Exception:  # stratigraphy unavailable → skip that guard
            pass
        if tax and tax not in taxa:
            taxa.append(tax)
    # Phase 60 Plan 3 (Bug 3.1): also surface trailing cf./aff.
    # comparison references so the compared species epithet isn't
    # silently dropped (e.g. Bandini 2011 pl08 / pl09 ``cf. S. excelsa``
    # used to disappear from the panel→species mapping).
    #
    # Audit 2026-09-01 BL-23: the previous code scanned the *original*
    # ``caption_text`` for cf./aff. comparison references even though
    # the canonical pattern matching loop above uses ``text`` (the
    # ``_clean_caption_for_taxon`` output) — so the regex could miss
    # the comparison epithet when the cleaner had stripped it. Use the
    # same ``text`` for both passes for audit consistency.
    for m in _compat.TAXON_CF_COMPARE_PATTERN.finditer(text):
        epithet = m.group(2).strip() if m.group(2) else None
        # Audit 2026-09-04 taxon-7: the previous code appended only the
        # epithet (e.g. "excelsa") — losing the genus / author-initial
        # disambiguator (e.g. "S."). Multiple genera have an "excelsa"
        # epithet; without the S. / Stichocapsa prefix the downstream
        # mapping cannot tell which ``excelsa`` the determiner meant.
        # Group 1 carries either the full genus (``Stichocapsa``) or is
        # None when the author-initial branch (``S.``) fired; in the
        # latter case the matched literal ``S.`` lives in the source
        # text immediately before the epithet, so we recover it from
        # the raw match.
        if epithet:
            genus_or_initial = m.group(1) or _compat._extract_author_initial(text, m)
            if genus_or_initial:
                compared = f"{genus_or_initial} {epithet}"
            else:
                # Neither group 1 nor a leading author-initial is
                # present in this match — bare epithet, skip (would
                # fail downstream _is_valid_species).
                continue
            if compared not in taxa:
                taxa.append(compared)
    return taxa
