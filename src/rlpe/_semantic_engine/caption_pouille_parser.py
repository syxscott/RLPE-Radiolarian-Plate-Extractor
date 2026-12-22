from __future__ import annotations

from . import _compat


def _parse_pouille_pairs(
    text: str,
    pairs: list[_compat.CaptionPair],
    seen_labels: set[str],
) -> None:
    """Parse Pouille-style captions where the species precedes the reference."""
    # Pouille-style caption fallback: when the OpenDataLoader pass
    # couldn't find a real "Plate N" header (Pouille 2014 has none) it
    # reconstructs a synthetic caption shaped like
    #   "Plate 1. (Reconstructed from systematic descriptions)
    #    Syntagentactinia biocculosa (Pl. 1, figs 5)
    #    Syntagentactinia? angulata n. sp. (Pl. 1, figs 12–14b) ..."
    # where the species comes BEFORE the "(Pl. N, figs M)" reference.
    # _CAPTION_CLAUSE_RE only matches the inverse "Fig. N. Species" form,
    # so without this pass the regex parser returns zero pairs and the
    # order-based fallback tags every panel with taxa[0].
    seen_lines: set[str] = set()
    for line in text.splitlines():
        line = line.strip()
        if not line or line in seen_lines:
            continue
        seen_lines.add(line)
        m = _compat._POUILE_CLAUSE_RE.match(line)
        if not m:
            continue
        species = m.group(1).strip()
        modifier = (m.group(2) or "").strip()
        labels_raw = m.group(3)
        # Filter: skip the synthetic header line "Plate N. (Reconstructed ...)"
        # (matched by the regex when the only "fig" mention is in the
        # reconstructed-from marker) and obvious non-species rows.
        if "Reconstructed" in species or "Reconstructed" in modifier:
            continue
        # 2026-09-17 (parse review): keep morphotype forms ("Spumellaria
        # indet. A" — the gold convention); drop only bare indet mentions.
        _is_morphotype = _compat.re.search(r"indet\.?\s*[A-Z]\s*$", species or "")
        if ("indet" in species.lower() and not _is_morphotype) or "& species" in species.lower():
            continue
        labels = _compat._regex_expand_label_list(labels_raw)
        if not labels:
            continue
        # Phase 64 audit: filter conflicting base labels instead of
        # skipping the entire clause. "14b" consumes "14" as well so
        # later "fig 14" mentions don't get a new species — but any
        # OTHER base labels in the same clause are still valid.
        base_labels: set[str] = set()
        for lbl in labels:
            base = _compat.re.match(r"(\d+)", lbl)
            if base:
                base_labels.add(base.group(1))
        # Consuming a base label (e.g. "14" from "14b") also blocks
        # bare "fig 14" references from creating a duplicate species.
        conflicting_bases = base_labels & seen_labels
        for lbl in conflicting_bases:
            seen_labels.add(lbl)
        # Filter to only the labels whose base is not yet consumed.
        new_labels = [
            lbl
            for lbl in labels
            if not (
                _compat.re.match(r"(\d+)", lbl)
                and _compat.re.match(r"(\d+)", lbl).group(1) in conflicting_bases
            )
        ]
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
                notes="regex_fallback_pouille",
                raw_text=line[:120],
            )
        )
