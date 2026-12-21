from __future__ import annotations

import importlib as _importlib

_compat = _importlib.import_module("rlpe.pipeline")

from typing import Any

from ..semantic_engine import PanelBox
from ..types import PanelCandidate


def _classify_paper_scope(paper_metadata: dict | None) -> str:
    """Classify a paper as ``paleo`` or ``non_paleo`` from title/abstract.

    Non-paleo papers (modern ecology, genomics, methods, outreach) still
    produce rows — every row is flagged for review instead of dropped (see
    ``_apply_scope_and_taxon_flags``).
    """
    pm = paper_metadata or {}
    text = " ".join(str(pm.get(k) or "") for k in ("title", "abstract", "keywords")).lower()
    if not text.strip():
        return "paleo"  # no metadata → no opinion
    if any(sig in text for sig in _compat._PAPER_STRONG_NON_PALEO):
        return "non_paleo"
    has_non_paleo = any(sig in text for sig in _compat._PAPER_NON_PALEO_SIGNALS)
    if not has_non_paleo:
        return "paleo"
    has_paleo = any(sig in text for sig in _compat._PAPER_PALEO_SIGNALS)
    return "non_paleo" if not has_paleo else "paleo"



def _rescued_caption_is_plate_like(caption: str | None) -> bool:
    """True when an OCR-recovered caption still looks like a specimen figure.

    2026-12-20 live-test fix (Liang 2021): the orphan-page rescue upgraded
    ANY recovered caption from 'other' to 'plate', so a paper with no
    captions had dozens of pages segmented and LLM-processed. Require a
    figure / fossil marker or at least one plausible binomial.
    """
    text = (caption or "").strip()
    if not text:
        return False
    low = text.lower()
    if _compat.re.search(
        r"\b(?:plates?|radiolar\w*|micrograph\w*|fossil\w*|"
        r"specimen\w*|skelet\w*|shells?)\b",
        low,
    ):
        return True
    # Degraded OCR captions often keep only "Fig. N" + "Genus cf. X".
    if _compat.re.search(r"\b[A-Z][a-z]{2,}\s+(?:sp\.|spp\.|cf\b|aff\b|ex\s+gr\.|gen\.)", text):
        return True
    from ..taxon import non_taxon_reason

    for m in _compat.re.finditer(r"[A-Z][a-z]{2,}\s+[a-z]{3,}", text):
        if non_taxon_reason(m.group(0)) is None:
            return True
    return False



def _panel_level_captions(caption_text: str, labels: list[str]) -> tuple[dict[str, str], bool]:
    """Split an enumerated figure caption into per-panel species clauses.

    Returns (label -> clause, enumerated).

    2026-12-14 (audit pipeline_b P1-4): the Round 18 comment at the geology
    attachment site promises that only panels with a PANEL-level caption get
    geology, but the code handed every panel the whole figure caption - a
    27-panel plate was stamped with the same formation 27 times, and each row
    was labelled geology_scope="panel_caption", which made the fabrication
    look like evidence. A caption that enumerates its panels ((1) ... (2) ...)
    is split here: each panel then owns only its own species clause (which
    carries no figure-level age/formation), and panels the caption never
    mentions get nothing at all.
    """
    text = caption_text or ""
    if not text or not labels:
        return {}, False
    # 2026-12-20 live-test fix (Zhang 2021 Fig. 5): support letter ranges
    # ("A-P: Radiolarians"), compound labels ("Q1, Q2:") and strip the
    # leading figure header so "Fig. 5." is not read as panel 5.
    from ..association import _FIG_CAPTION_HEADER_RE

    text = _FIG_CAPTION_HEADER_RE.sub("", text, count=1)
    groups: list[tuple[int, int, list[str]]] = []
    for m in _compat._PANEL_LABEL_SPAN_RE.finditer(text):
        lab = (m.group(1) or m.group(2) or "").strip()
        if lab:
            groups.append((m.start(), m.end(), [lab]))
    for m in _compat.re.finditer(
        r"(?<![A-Za-z0-9])([A-Z])\s*[–—-]\s*([A-Z])(?![A-Za-z0-9])\s*(?=[:;,])", text
    ):
        start_ch, end_ch = ord(m.group(1)), ord(m.group(2))
        if start_ch <= end_ch and end_ch - start_ch <= 25:
            labs = [chr(c) for c in range(start_ch, end_ch + 1)]
            groups.append((m.start(), m.end(), labs))
    for m in _compat.re.finditer(r"(?<![A-Za-z0-9])([A-Z][0-9]{1,2})(?![A-Za-z0-9])", text):
        groups.append((m.start(), m.end(), [m.group(1)]))
    for m in _compat.re.finditer(r"\(\s*([A-Z])\s*\)", text):
        groups.append((m.start(), m.end(), [m.group(1)]))
    groups.sort(key=lambda g: (g[0], g[1]))
    # Drop overlapping duplicates (same label at the same span).
    filtered: list[tuple[int, int, list[str]]] = []
    for g in groups:
        if filtered and g[0] < filtered[-1][1]:
            continue
        filtered.append(g)
    # Merge labels that share one clause ("Q1, Q2: ..."): a separator-only gap
    # between consecutive groups means the clause follows the last label.
    merged: list[tuple[int, int, list[str]]] = []
    for g in filtered:
        if merged:
            gap = text[merged[-1][1] : g[0]]
            if _compat.re.fullmatch(r"[\s,&]*(?:and)?[\s,&]*", gap or ""):
                prev = merged[-1]
                merged[-1] = (prev[0], g[1], prev[2] + g[2])
                continue
        merged.append(g)
    filtered = merged
    if len({lab for _, _, labs in filtered for lab in labs}) < 3:
        return {}, False
    out: dict[str, str] = {}
    for i, (_start, end, labs) in enumerate(filtered):
        stop = filtered[i + 1][0] if i + 1 < len(filtered) else len(text)
        clause = text[end:stop].strip(" ,;.:")
        for lab in labs:
            out[lab] = (out[lab] + " " + clause).strip() if lab in out else clause
    return out, True



def _norm_plate_no(raw: str) -> int | None:
    v = raw.strip().lower()
    try:
        return int(v) if v.isdigit() else _compat._ROMAN_MAP.get(v)
    except Exception:
        return None



def _dedup_plate_figures(figures):
    """Collapse duplicate plate captures and drop caption-less fake plates.

    2026-09-17 (v4 audit, Bandini 2011): journals re-print every plate
    caption in an end-of-paper "Explanation of Plates" section, so Plate 9
    was captured twice (micrograph page + explanation page) with two
    different geology results. Dedup by normalized plate number, keeping
    the capture with images (tie-break: longer caption). Also drops
    "plate" figures whose caption text never declares "Plate N" in its
    head — the v4 audit caught a body page whose in-text "(Plate 4)"
    reference minted a fake plate (Baumgartner p009_pl06, species
    "Horizontally lined").
    """
    if not figures:
        return figures
    groups: dict[int, list] = {}
    keep_others = []
    # 2026-12-14 (audit pipeline_a P1-4): a plain count so an operator can
    # see how many plate captures the head check rejected (the per-figure
    # line is debug-only and invisible at the default log level).
    dropped_no_head = 0
    for f in figures:
        fid = getattr(f, "figure_id", "") or ""
        cap = getattr(f, "caption_text", "") or ""
        m = _compat._PLATE_NO_RE.search(fid) or _compat.re.search(
            r"^\s*(?:explanation\s+of\s+)?plate\s+([IVXivx0-9]+)", cap, _compat.re.I
        )
        if not m:
            keep_others.append(f)
            continue
        no = _compat._norm_plate_no(m.group(1))
        if no is None:
            keep_others.append(f)
            continue
        # W2.5: a plate capture must DECLARE its plate in the caption head.
        if not _compat._PLATE_HEAD_RE.match(cap):
            _compat.logger.debug(
                "dedup_plate_figures: dropping %s — caption head lacks a "
                "'Plate N' declaration (in-text reference or rescue noise)",
                fid,
            )
            dropped_no_head += 1
            continue
        groups.setdefault(no, []).append(f)
    if dropped_no_head:
        _compat.logger.info(
            "dedup_plate_figures: dropped %d plate capture(s) whose caption "
            "head declares neither a plate nor a figure",
            dropped_no_head,
        )
    out = list(keep_others)
    for no, group in sorted(groups.items()):
        if len(group) == 1:
            out.append(group[0])
            continue
        group.sort(
            key=lambda f: (
                bool(getattr(f, "image_paths", None)),
                len(getattr(f, "caption_text", "") or ""),
            ),
            reverse=True,
        )
        winner = group[0]
        losers = group[1:]
        _compat.logger.info(
            "dedup_plate_figures: plate %s captured %d times — keeping %s, dropping %s",
            no,
            len(group),
            getattr(winner, "figure_id", "?"),
            [getattr(f, "figure_id", "?") for f in losers],
        )
        out.append(winner)
    return out



def _text_has_taxon_captions(sections: list[dict[str, str]] | None) -> bool:
    """True when the paper text carries numbered taxon captions.

    Detects the "(1, 2) Genus species" / "3) Genus species" caption shapes
    across the fulltext sections. Used by the GROBID fallback trigger: a
    paper whose text is full of these but whose OD results hold no species
    rows is a caption-pairing failure worth re-processing via GROBID.
    Requires ≥3 distinct matches so a stray binomial in prose never fires.
    """
    if not sections:
        return False
    blob = "\n".join(str(s.get("text") or "") for s in sections)
    return len(set(_compat._TAXON_CAPTION_SHAPE_RE.findall(blob))) >= 3



def _resolve_llm_prompt_lang(value: Any) -> str | None:
    """Phase 27: translate the CLI's ``--llm-prompt-lang`` value to the
    argument expected by ``SemanticEngine.parse_caption(..., lang=)``.

    Rules:
    - ``None`` / ``"auto"`` / empty → return ``None`` so the engine
      auto-detects from the caption text (Hiragana/Katakana/CJK chars
      → JA; else ZH).
    - ``"ja"`` → ``"ja"`` (Japanese system prompt).
    - ``"zh"`` / ``"en"`` / anything else → return the value as-is,
      which causes the engine to fall through to the default ZH
      prompt (matches the legacy behaviour for non-JA captions).
    """
    if value is None:
        return None
    s = str(value).strip().lower()
    if not s or s == "auto":
        return None
    return s



def _merge_panel_hints(
    classical_panels: list[PanelCandidate],
    llm_panels: list[PanelBox],
    iou_match: float = 0.10,
) -> list[PanelCandidate]:
    """Attach LLM stage-3 hints (visible_label, morphology) to classical panels.

    Pairs are matched by IoU of the bboxes; the panel with the highest IoU to
    a classical panel is treated as its hint source. Classical bboxes are kept
    (more reliable for downstream crop). LLM adds two metadata fields that the
    stage-4 matcher consumes as priors.
    """
    if not classical_panels or not llm_panels:
        return classical_panels

    out: list[PanelCandidate] = []
    for cp in classical_panels:
        best: tuple[float, PanelBox] | None = None
        for mp in llm_panels:
            score = _compat._iou(cp.bbox, mp.bbox)
            # astroid cannot correlate the `best is None` guard with the union
            if score >= iou_match and (best is None or score > best[0]):  # pylint: disable=unsubscriptable-object
                best = (score, mp)
        if best is not None:
            mp = best[1]
            new_md = dict(cp.metadata or {})
            if mp.visible_label:
                new_md["llm_visible_label"] = mp.visible_label
                if not new_md.get("visible_label"):
                    new_md["visible_label"] = mp.visible_label
            if mp.morphology:
                new_md["llm_morphology"] = mp.morphology
            if mp.panel_id and (not cp.panel_id or cp.panel_id == "P?"):
                cp.panel_id = mp.panel_id
            new_md["llm_stage3_confidence"] = mp.confidence
            cp.metadata = new_md
        out.append(cp)
    return out



def _add_unmatched_llm_panels(
    classical_panels: list[_compat.PanelCandidate],
    llm_panels: list[PanelBox],
    iou_match: float = 0.10,
) -> int:
    """Append LLM panels that do not overlap any classical panel.

    Returns the number of LLM panels added. Useful when the classical CV
    (OpenCV / SAM2) under-segments — merges touching specimens into a
    single blob — and LLM's vision model correctly identifies the missing
    ones. The added panels carry ``metadata.method == "llm_stage3_only"``
    so downstream code knows they came from the LLM vision hint, not the
    classical detector.
    """
    if not llm_panels:
        return 0

    matched_m3: set[int] = set()
    for cp in classical_panels:
        for idx, mp in enumerate(llm_panels):
            if _compat._iou(cp.bbox, mp.bbox) >= iou_match:
                matched_m3.add(idx)
    added = 0
    for idx, mp in enumerate(llm_panels):
        if idx in matched_m3:
            continue
        md = {
            "method": "llm_stage3_only",
            "llm_morphology": mp.morphology,
            "llm_stage3_confidence": mp.confidence,
        }
        if mp.visible_label:
            md["llm_visible_label"] = mp.visible_label
            md["visible_label"] = mp.visible_label
        classical_panels.append(
            _compat.PanelCandidate(
                panel_id=mp.panel_id or f"M3_{idx:02d}",
                bbox=(
                    int(mp.bbox[0]),
                    int(mp.bbox[1]),
                    int(mp.bbox[2]),
                    int(mp.bbox[3]),
                ),
                score=mp.confidence,
                metadata=md,
            )
        )
        added += 1
    return added



def _extract_taxon_entities_from_text(text: str) -> list[_compat.CaptionEntity]:
    """Extract taxon-like strings from caption text for CaptionRecord.entities."""
    if not text:
        return []
    # audit 2026-07-31: ≥3-letter tokens on both sides so English
    # phrase fragments ("An attempt", "Explanation of") can't match;
    # the stopword filter mirrors association._TAXON_STOP_WORDS.
    # 2026-12-20 live-test fix (Liang 2021): the old pattern allowed
    # ALL-CAPS/hyphenated genus tokens ("CQMB mainly") and hyphenated
    # epithets ("trench-slope"), so geological caption prose became
    # pseudo-species in knowledge_graph nodes. Require a titlecase genus
    # and a plain lowercase epithet, and run the shared non_taxon_reason
    # gate (lithology/figure-furniture words are not taxa).
    from ..taxon import non_taxon_reason

    pattern = _compat.re.compile(r"\b([A-Z][a-z]{2,}\s+(?:sp\.|spp\.|cf\.|aff\.|[a-z]{3,}))\b")
    out: list[_compat.CaptionEntity] = []
    seen: set[str] = set()
    for m in pattern.finditer(text):
        taxon = m.group(1).strip()
        if not taxon:
            continue
        if non_taxon_reason(taxon):
            continue
        words = taxon.split()
        if words[0].lower().rstrip(".,;:?!") in _compat._TAXON_STOP_WORDS:
            continue
        if len(words) > 1 and words[1].lower().rstrip(".,;:?!") in _compat._TAXON_STOP_WORDS:
            continue
        if taxon not in seen:
            seen.add(taxon)
            out.append(
                _compat.CaptionEntity(
                    text=taxon,
                    start=m.start(1),
                    end=m.end(1),
                    label="taxon",
                    score=0.65,
                )
            )
    return out
