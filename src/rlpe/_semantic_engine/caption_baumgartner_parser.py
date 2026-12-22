from __future__ import annotations

from . import _compat


def _parse_baumgartner_pairs(
    text: str,
    pairs: list[_compat.CaptionPair],
    seen_labels: set[str],
) -> None:
    """Parse Baumgartner-style semicolon-separated clauses."""
    # Baumgartner-style caption fallback: semicolon-separated clauses
    # shaped like "1, 2- Williriedellum marcucciae; 3- Williriedellum
    # sp. S; ..." — used in Baumgartner 2008 (IRIS) and other Mesozoic
    # papers. _CAPTION_CLAUSE_RE requires "Figs" or ":"/".", neither
    # of which appears in this convention. Run finditer over the full
    # text; the regex's lookbehind boundary already prevents matches
    # inside prose like "100 µm for all illustrations".
    for m in _compat._BAUMGARTNER_CLAUSE_RE.finditer(text):
        labels_raw = m.group(1)
        species = m.group(2).strip()
        if not species:
            continue
        # Filter obvious non-species: location words, lithology, etc.
        # 2026-09-17 (parse review): keep morphotype forms ("Spumellaria
        # indet. A" — the gold convention); drop only bare indet mentions.
        _is_morphotype = _compat.re.search(r"indet\.?\s*[A-Z]\s*$", species or "")
        if ("indet" in species.lower() and not _is_morphotype) or "& species" in species.lower():
            continue
        if species.lower() in {"sample", "plate", "scale"}:
            continue
        # Genus-only matches (no epithet and no "sp.") are accepted if:
        #   1. The species is followed by an author citation in
        #      parentheses — e.g. "Archaeodictyomitra (Mizutani)".
        #   2. The species is followed by an uncertainty marker — e.g.
        #      "Triactoma" followed by ";" (next clause) or
        #      "(?)" / "(?) sp." patterns.
        #   3. The species is preceded by a species-list preamble
        #      (i.e. NOT the "Plate N - <prose>" preamble, which is
        #      already blocked by the regex's lookbehind boundary).
        # The original filter only accepted option (1), which
        # over-rejected real single-word genera like "Triactoma" in
        # the baum pl02 caption ("1, 2- Triactoma; 8-10- ..."). Adding
        # the additional accept paths lifts that without re-enabling
        # the original "Plate 1 - Middle" false positive (the
        # lookbehind `(?<![A-Za-z]\s)` on the regex already blocks
        # that preamble pattern).
        tokens = species.split()
        if len(tokens) == 1 and tokens[0][0].isupper():
            tail = text[m.end() : m.end() + 8].lstrip()
            tail_first = tail[:1]
            # Accept if the next non-space character is one of:
            #   "(" — author citation or "(?)" uncertainty marker
            #   ";" — next clause
            #   "." — sentence end
            #   digit — next label
            #   end-of-text — final clause
            # Reject otherwise (prose continuation like
            # "Middle and Upper..." or "Ferresium in Baumgartner...").
            if tail_first not in ("(", ";", ".", ""):
                # Special case: a digit at the start of the tail is
                # the start of the next label.
                if not (tail_first.isdigit()):
                    continue
        labels = _compat._regex_expand_label_list(labels_raw)
        if not labels:
            continue
        # Phase 64 audit: keep non-conflicting labels (same fix as above).
        new_labels = [lbl for lbl in labels if lbl not in seen_labels]
        if not new_labels:
            continue
        for lbl in new_labels:
            seen_labels.add(lbl)
        # Patch up missing A/B identifier for Spumellaria / Nassellaria
        # "gen. et sp. indet." forms. The regex stops at "gen" (because
        # "et" is 2 chars and doesn't match the epithet shape), so the
        # "A" / "B" suffix at the end of the clause is unreachable.
        # We look ahead up to 30 chars in the caption for a single
        # capital letter identifier; if found we append it to the
        # species so the post-normalize step yields "Spumellaria
        # indet. A" (matching gold). The previous pattern ``\b([A-Z])\b``
        # was too loose — it could grab the leading "P" of "Plate", the
        # "M" of "Mizutani", or any other capital letter that happened
        # to be in the next 30 chars. Tighten the boundary to require
        # the identifier to be at the end of the clause: followed by
        # a clause terminator (``;``, ``.``, or end-of-text), never
        # by a word that would indicate we matched the wrong capital.
        if _compat.re.match(
            r"^(Spumellaria|Nassellaria)\s+gen\.?$", species, flags=_compat.re.IGNORECASE
        ):
            tail_window = text[m.end() : m.end() + 30]
            m_id = _compat.re.search(r"\b([A-Z])\b(?=\s*[;.,]|\s*$)", tail_window)
            if m_id:
                species = species + " " + m_id.group(1)
        pairs.append(
            _compat.CaptionPair(
                labels=new_labels,
                species=species,
                modifier="",
                confidence=0.65,
                notes="regex_fallback_baumgartner",
                raw_text=m.group(0)[:120],
            )
        )
