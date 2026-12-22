from __future__ import annotations

from . import _compat


def _parse_danelian_pairs(
    text: str,
    pairs: list[_compat.CaptionPair],
    seen_labels: set[str],
) -> None:
    """Parse Danelian-style numbered clauses."""
    # Danelian-style caption fallback: each species clause starts a
    # new line with a bare number + ")" (no "Fig." prefix), e.g.
    #   "1) Acastea sp.cf. A. remusa HULL, Mg-100;
    #    2-3) Archaeodictyomitra apiarium (RÜST), Mg-2; ..."
    # _CAPTION_CLAUSE_RE requires a "Fig" anchor which these clauses
    # don't have, and a non-anchored scan matches the wrong "1" in
    # "100 µm for all figures" (line above). Danelian's clauses are
    # all on one long line (separated by ";") so a single finditer
    # pass with MULTILINE only finds the first one — split on ";"
    # and match each clause independently.
    danelian_clauses: list[str] = []
    # The optional leading "Plate N\b" lets the lead regex skip a
    # "Plate I. (1) Species" preamble (Bragin 2025 puts the labels
    # after a "Plate I." heading on the same line). The non-capturing
    # group is consumed by the regex match but does not affect
    # `_DANELIAN_CLAUSE_RE.match` which re-anchors on the captured
    # label.
    danelian_lead_re = _compat.re.compile(
        r"(?:Plate\s+[IVXivx\d]+\.?\s*)?"
        r"(?:\s*\(\d+(?:\s*[,\-–—]\s*\d+)*\s*\)\s+\??[A-Z]"
        r"|"
        r"\d+(?:\s*[,\-–—]\s*\d+)*\s*[)\.:]\s+\??[A-Z])"
    )
    plate_preamble_re = _compat.re.compile(r"^\s*(?:Plate\s+[IVXivx\d]+\.?\s*)?")
    for chunk in _compat.re.split(r"[;\n]", text):
        chunk = chunk.strip()
        if not chunk:
            continue
        # Only consider chunks that contain a label (possibly a
        # range like "2-3" or a list like "2, 3") + ")" / ".)" — the
        # label may be preceded by a long preamble (Bragin 2025's
        # "Plate I. ...prose... (1‒3) family Parvicingulidae: (1)
        # Species, ..." has the first label in the middle of the
        # chunk). Find the first label-anchored position and slice
        # the chunk from there.
        m_lead = danelian_lead_re.search(chunk)
        if not m_lead:
            continue
        chunk = chunk[m_lead.start() :]
        # Strip a leading "Plate I. " preamble so the inner
        # _DANELIAN_CLAUSE_RE.match can anchor on the label.
        chunk = plate_preamble_re.sub("", chunk, count=1)
        danelian_clauses.append(chunk)
    for clause in danelian_clauses:
        # Use finditer (not just .match at the start) so multiple
        # "(N) Species" pairs inside a single chunk (separated by
        # ", ") all get captured. Bragin 2025's "Plate I." preamble
        # has up to 11 such pairs in one chunk; Danelian's
        # "; "-separated chunks usually have just 1. The preamble-
        # word filter below prevents baum-style "(1-7) Sample" prose
        # from being (mis)matched as a (label, species) clause.
        for m in _compat._DANELIAN_CLAUSE_RE.finditer(clause):
            labels_raw = m.group(1)
            # Group 2: optional "?" prefix (uncertainty marker on genus).
            # Group 3: the species itself. Group 4: the sp./cf./aff. modifier.
            # Group 5: trailing specimen identifier (e.g. "Haliomma gr. b",
            # "Corythomelissa sp. A. B-F36/0") — folded into the species
            # string so the caller sees the gold form.
            species = m.group(3).strip()
            modifier = (m.group(4) or "").strip()
            trailing_id = (m.group(5) or "").strip() if m.lastindex and m.lastindex >= 5 else ""
            if modifier:
                # audit 2026-07-31: cf./aff. are comparison qualifiers
                # whose target follows in the text — folding the bare
                # "cf." into the species string produced the dangling
                # pseudo-taxon "Stichocapsa excelsa cf.". Keep the
                # primary species only (gold convention); gr./indet./
                # sp. etc. still fold (hollis "Haliomma gr. b" needs
                # "gr.").
                if modifier.lower() not in ("cf.", "aff."):
                    species = (species + " " + modifier).strip()
                modifier = ""
            if trailing_id:
                species = (species + " " + trailing_id).strip()
            if not species:
                continue
            if "indet" in species.lower() or "& species" in species.lower():
                continue
            # Filter common preamble words that start with a capital
            # letter but are not Latin genera.
            if species.lower() in {
                "sample",
                "plate",
                "scale",
                "figure",
                "section",
                "bar",
                "upper",
                "lower",
                "middle",
                "all",
                "see",
                "cf",
                "aff",
                "et",
                "al",
                "vol",
                "no",
            }:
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
            pairs.append(
                _compat.CaptionPair(
                    labels=new_labels,
                    species=species,
                    modifier=modifier,
                    confidence=0.65,
                    notes="regex_fallback_danelian",
                    raw_text=m.group(0)[:120],
                )
            )
